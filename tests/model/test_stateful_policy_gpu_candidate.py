"""CPU coverage for actual candidate tensors and per-path archive histories."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from torch import Tensor

from illm.canonical import sha256_bytes
from illm.model import load_model
from illm.model.policy import PolicyDecoder, PolicyOpHook
from illm.model.reference import ReferenceDecoder
from illm.numerical_policy import candidate_policy
from illm.policy_cpu_numerical_contract import tensor_id
from illm.policy_tensor_evidence import TensorPack, TensorPackWriter
from illm.sampling import SamplingSpec
from illm.stateful_policy_decode_archive_tapes import DecodeArchiveTapes
from illm.stateful_policy_decode_evidence import verify_policy_decode_path
from illm.stateful_policy_gpu_candidate import capture_candidate_case
from illm.stateful_policy_kv_evidence import verify_policy_kv_sequence


_ROOT = Path(__file__).resolve().parents[2]
_PROMPT = (1, 107, 104, 111, 111, 114)
_CASE = "fixed-greedy-00"


def _decoder(dtype: str) -> PolicyDecoder:
    loaded = load_model(project_root=_ROOT)
    weights = {name: loaded.reference.canonical_weight(name) for name in loaded.spec.tensor_shapes()}
    reference = ReferenceDecoder(replace(loaded.spec, runtime_dtype=dtype), weights)
    return PolicyDecoder(reference, candidate_policy(dtype))


def _finish(writer: TensorPackWriter, root: Path) -> TensorPack:
    writer.finalize()
    return TensorPack.open_native(root, expected_manifest_sha256=sha256_bytes((root / "manifest.json").read_bytes()))


@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
def test_candidate_captures_and_replays_full_native_tapes(tmp_path: Path, dtype: str) -> None:
    decoder = _decoder(dtype)
    base, ops = (TensorPackWriter(tmp_path / name, schema_version=2) for name in ("base", "ops"))
    metadata = capture_candidate_case(
        decoder, case_id=_CASE, input_token_ids=_PROMPT, max_new_tokens=3, base_pack=base, op_pack=ops,
    )
    base_pack, op_pack = _finish(base, tmp_path / "base"), _finish(ops, tmp_path / "ops")
    tapes = DecodeArchiveTapes(decoder.spec, base_pack, op_pack)
    b, c = (tapes.decode_path(_CASE, role, metadata[role]) for role in ("B", "C"))
    for role, path in (("B", b), ("C", c)):
        replayed = verify_policy_decode_path(
            decoder.spec, case_id=_CASE, input_token_ids=_PROMPT, max_new_tokens=3,
            capacity_tokens=len(_PROMPT) + 3, sampling_spec=SamplingSpec(actual_seed=7), path_id=role, path=path,
        )
        assert replayed["output_token_ids"] == list(path.output_token_ids)
        assert len(path.steps) == 3
        assert not path.steps[2].kv.layers
    assert tuple(step.kv.query_positions for step in c.steps) == (tuple(range(len(_PROMPT))), (6,), (7,))
    b_logits, c_logits = b.steps[2].load_logits(), c.steps[2].load_logits()
    assert b_logits.shape == (1, 8, decoder.spec.vocab_size)
    assert c_logits.shape == (1, 1, decoder.spec.vocab_size)
    assert b_logits.raw[-len(c_logits.raw):] == c_logits.raw
    kv = verify_policy_kv_sequence(
        decoder.spec, case_id=_CASE, input_token_ids=_PROMPT, max_new_tokens=3, capacity_tokens=len(_PROMPT) + 3,
        b_steps=tuple(step.kv for step in b.steps), c_steps=tuple(step.kv for step in c.steps),
    )
    assert kv["status"] == "pass"
    assert {identifier.split("/")[2] for identifier in op_pack.records} == {"000", "001"}
    route = op_pack.tensor(tensor_id("C", _CASE, 1, "layer.0.routed_key", 6))
    prefix = c.steps[1].kv.layers[0].key_prefix
    assert prefix is not None
    row_size = decoder.spec.head_dim * 2
    assert route.raw[:6 * row_size] == prefix.raw[:6 * row_size]
    assert route.raw[6 * row_size:7 * row_size] == c.steps[1].kv.layers[0].key_rows[0].raw[:row_size]


def test_candidate_uses_own_history_and_separate_forced_history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    decoder = _decoder("bf16")
    original = decoder.forward

    def divergent_prefill(
        input_ids: Tensor, *, op_hook: PolicyOpHook | None = None, route_hook: PolicyOpHook | None = None,
    ) -> Tensor:
        logits = original(input_ids, op_hook=op_hook, route_hook=route_hook)
        if input_ids.shape[1] != len(_PROMPT):
            return logits
        own_token = int(logits[0, -1].argmax().item())
        different = next(token for token in range(decoder.spec.vocab_size)
                         if token not in (own_token, decoder.spec.eos_token_id))
        changed = logits.clone()
        changed[0, -1].fill_(-1)
        changed[0, -1, different] = 1
        return changed

    monkeypatch.setattr(decoder, "forward", divergent_prefill)
    base, ops, forced = (TensorPackWriter(tmp_path / name, schema_version=2) for name in ("base", "ops", "forced"))
    metadata = capture_candidate_case(
        decoder, case_id=_CASE, input_token_ids=_PROMPT, max_new_tokens=3, base_pack=base, op_pack=ops,
    )
    forced_tokens = (3, 4, decoder.spec.eos_token_id)
    forced_metadata = capture_candidate_case(
        decoder, case_id=_CASE, input_token_ids=_PROMPT, max_new_tokens=3, base_pack=forced, op_pack=forced,
        forced_output_token_ids=forced_tokens,
    )
    base_pack, op_pack = _finish(base, tmp_path / "base"), _finish(ops, tmp_path / "ops")
    forced_pack = _finish(forced, tmp_path / "forced")
    tapes = DecodeArchiveTapes(decoder.spec, base_pack, op_pack)
    forced_tapes = DecodeArchiveTapes(decoder.spec, forced_pack, op_pack)
    b, c = (tapes.decode_path(_CASE, role, metadata[role]) for role in ("B", "C"))
    assert b.output_token_ids[0] != c.output_token_ids[0]
    assert {identifier.split("/")[2] for identifier in op_pack.records} == {"000"}
    for role, path in (("B", b), ("C", c)):
        assert path.steps[1].kv.context_token_ids == (*_PROMPT, path.output_token_ids[0])
        assert path.steps[1].kv.layers
        rows = forced_tapes.forced_steps(_CASE, role, forced_metadata[role], forced_tokens)
        assert tuple(row.kv.context_token_ids for row in rows) == (_PROMPT, (*_PROMPT, 3), (*_PROMPT, 3, 4))
        assert tuple(row.kv.output_token_id for row in rows) == forced_tokens
        assert [bool(row.kv.layers) for row in rows] == [True, True, False]
