"""Read real CPU-native A and D captures through the GPU archive tape reader."""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest
import torch
from safetensors.torch import load_file

from illm.canonical import sha256_bytes, sha256_json
from illm.model.loader import build_weight_manifest, resolve_model
from illm.model.reference import load_reference
from illm.model.spec import ModelError
from illm.policy_cpu_numerical_contract import tensor_id
from illm.policy_tensor_evidence import EvidenceTensor, TensorPack, TensorPackWriter
from illm.sampling import SamplingSpec
from illm.stateful_policy_attention_evidence import AttentionTrace, GQARouting, verify_attention_gqa
from illm.stateful_policy_attention_mask import verify_causal_additive_mask
from illm.stateful_policy_decode_archive_tapes import DecodeArchiveTapes
from illm.stateful_policy_decode_evidence import verify_policy_decode_path
from illm.stateful_policy_gpu_native_oracle import load_native_oracle
from illm.stateful_policy_gpu_native_paths import capture_legacy_path, capture_native_oracle_history


_ROOT = Path(__file__).resolve().parents[2]
_PROMPT = (1, 107, 104, 111, 111, 114)
_CASE_ID = "fixed-greedy-00"


def _finish(writer: TensorPackWriter, root: Path) -> TensorPack:
    writer.finalize()
    return TensorPack.open_native(root, expected_manifest_sha256=sha256_bytes((root / "manifest.json").read_bytes()))


def _run_native_test(test: str, *args: str) -> None:
    # Pytest's other model modules can import the candidate during collection.
    # A/D must exercise the same fresh-process isolation required of the worker.
    code = """
import runpy
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import torch

def reject_cuda(name):
    def fail(*args, **kwargs):
        raise AssertionError("CUDA is deferred: " + name)
    return fail

torch.cuda.is_available = lambda: False
torch.cuda.device_count = lambda: 0
for name in ("init", "_lazy_init", "current_device", "get_device_capability", "get_device_properties", "synchronize"):
    setattr(torch.cuda, name, reject_cuda(name))
torch.set_num_threads(1)
runpy.run_path(sys.argv[2])[sys.argv[3]](*sys.argv[4:])
"""
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code, str(_ROOT / "src"), str(Path(__file__)), test, *args],
        cwd=_ROOT, env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
def test_native_paths_keep_actual_mask_routing_and_full_step_logits(tmp_path: Path, dtype: str) -> None:
    _run_native_test("_capture_native_paths", str(tmp_path), dtype)


def test_finalized_native_oracle_rejects_changed_loaded_storage() -> None:
    _run_native_test("_reject_changed_loaded_storage")


def _reject_changed_loaded_storage() -> None:
    from transformers import Qwen2ForCausalLM

    source = resolve_model("fixture:tiny-decoder", project_root=_ROOT)
    manifest = build_weight_manifest(source.weight_paths, source.spec)
    assert manifest["finalized"]
    pin = manifest["manifest_digest"]
    oracle = load_native_oracle(source, device="cpu", expected_weight_manifest_digest=pin)
    assert oracle.identity["weight_manifest_digest"] == pin

    name = "model.layers.0.input_layernorm.weight"
    load = Qwen2ForCausalLM.load_state_dict

    def load_with_mutation(model: torch.nn.Module, *args: Any, **kwargs: Any) -> object:
        result = load(model, *args, **kwargs)
        with torch.no_grad():
            model.get_parameter(name)[0].add_(1.0)
        return result

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Qwen2ForCausalLM, "load_state_dict", load_with_mutation)
        with pytest.raises(ModelError, match="materialized storage differs from its authority") as rejected:
            load_native_oracle(source, device="cpu", expected_weight_manifest_digest=pin)
    assert rejected.value.code == "INVALID_WEIGHTS"
    assert rejected.value.field == name


def _capture_native_paths(temp_root: str, dtype: str) -> None:
    tmp_path = Path(temp_root)
    source = resolve_model("fixture:tiny-decoder", project_root=_ROOT)
    spec = replace(source.spec, runtime_dtype=dtype)
    source = replace(source, spec=spec)
    base_root, a_ops_root, d_ops_root = (tmp_path / name for name in ("base", "a-ops", "d-ops"))
    base, a_ops, d_ops = (TensorPackWriter(root, schema_version=2) for root in (base_root, a_ops_root, d_ops_root))
    reference = load_reference(spec, source.weight_paths, device="cpu")
    path = capture_legacy_path(
        reference, case_id=_CASE_ID, input_token_ids=_PROMPT, max_new_tokens=3, base_pack=base, compatibility_pack=a_ops,
    )
    assert path["finish_reason"] == "MAX_NEW_TOKENS"
    assert len(path["output_token_ids"]) == 3
    manifest = build_weight_manifest(source.weight_paths, spec)
    fixture_weights = {name: tensor for shard in source.weight_paths for name, tensor in load_file(str(shard)).items()}
    runtime_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[dtype]
    for storage in manifest["storages"]:
        runtime_weight = fixture_weights[storage["canonical_name"]].to(runtime_dtype).contiguous()
        storage["final_storage_checksum"] = sha256_bytes(runtime_weight.view(torch.uint8).numpy().tobytes())
    manifest["finalized"] = True
    manifest.pop("manifest_digest")
    oracle = load_native_oracle(source, device="cpu", expected_weight_manifest_digest=sha256_json(manifest))
    d_steps = capture_native_oracle_history(
        oracle, case_id=_CASE_ID, input_token_ids=_PROMPT, committed_output_token_ids=tuple(path["output_token_ids"]),
        base_pack=base, op_pack=d_ops,
    )
    base_pack = _finish(base, base_root)
    a_pack = _finish(a_ops, a_ops_root)
    d_pack = _finish(d_ops, d_ops_root)
    tapes = DecodeArchiveTapes(spec, a_pack, base_pack)
    a_path = tapes.decode_path(_CASE_ID, "A", path)
    replayed = verify_policy_decode_path(
        spec, case_id=_CASE_ID, input_token_ids=_PROMPT, max_new_tokens=3, capacity_tokens=len(_PROMPT) + 3,
        sampling_spec=SamplingSpec(actual_seed=7), path_id="A", path=a_path,
    )
    assert replayed["output_token_ids"] == path["output_token_ids"]
    d_tape = tapes.native_steps(_CASE_ID, d_steps)
    assert len(d_tape) == 3
    assert all(step.load_ordinary_logits().raw == step.load_adapter_logits().raw for step in d_tape)
    assert len(base_pack.records) == 9

    for role, pack in (("A", a_pack), ("D-native", d_pack)):
        assert {identifier.split("/")[2] for identifier in pack.records} == {"000", "001"}
        for step in range(2):
            context = a_path.steps[step].kv.context_token_ids
            for layer in range(spec.num_layers):
                def read(op: str) -> EvidenceTensor:
                    return pack.tensor(tensor_id(role, _CASE_ID, step, f"layer.{layer}.{op}", None))

                # Read each captured input operand, rather than reconstructing it.
                scores = read("attention_scores")
                probabilities = read("attention_probabilities")
                trace = AttentionTrace(spec, role, layer, context, scores, probabilities, None)
                routing = GQARouting(read("rope_k"), read("v_projection"), read("routed_key"), read("routed_value"))
                verify_attention_gqa(trace, routing)
                if role == "A":
                    verify_causal_additive_mask(scores, read("attention_unmasked_scores"), read("attention_mask"))
