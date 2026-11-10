"""Independent eager Transformers oracle for native V0.2 tensor capture."""

from __future__ import annotations

import hashlib
import importlib
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from illm.canonical import sha256_bytes, sha256_file, sha256_json
from illm.model.loader import ModelSource, PINNED_REAL_ARTIFACTS, build_weight_manifest
from illm.model.spec import ModelError, SupportedModelSpec
from illm.policy_cpu_numerical_contract import plain_path, strict_json

if TYPE_CHECKING:
    import torch
    from torch import Tensor


_TRANSFORMERS_VERSION = "4.57.1"
_MODELING_MODULE = "transformers.models.qwen2.modeling_qwen2"
_MODEL_CLASS = f"{_MODELING_MODULE}.Qwen2ForCausalLM"
NativeOpHook = Callable[[str, "Tensor"], None]


def _verify_isolation() -> None:
    if "illm.model.policy" in sys.modules:
        raise ModelError("ORACLE_DIVERGED", "native worker has loaded the candidate decoder")


def _read_config(source: ModelSource) -> tuple[dict[str, Any], str]:
    path = plain_path(source.assets_directory / "config.json")
    with path.open("rb") as stream:
        raw = stream.read(64 * 1024 + 1)
    if not 0 < len(raw) <= 64 * 1024:
        raise ModelError("INVALID_MODEL_CONFIG", "native oracle config size is invalid")
    if source.fixture_id is None:
        lock = PINNED_REAL_ARTIFACTS["config.json"]
        blob = b"blob " + str(len(raw)).encode("ascii") + b"\0" + raw
        if len(raw) != lock["bytes"] or hashlib.sha1(blob, usedforsecurity=False).hexdigest() != lock["git_blob_sha1"]:
            raise ModelError("INVALID_MODEL_CONFIG", "native oracle config differs from the pinned real artifact")
    config = strict_json(raw, label="native oracle config")
    spec = source.spec
    if not isinstance(config, dict) or SupportedModelSpec.from_hf_config(
        config, model_revision=spec.model_revision, tokenizer_revision=spec.tokenizer_revision,
        runtime_dtype=spec.runtime_dtype,
    ) != spec:
        raise ModelError("INVALID_MODEL_CONFIG", "native oracle config differs from the resolved model spec")
    return cast(dict[str, Any], config), sha256_bytes(raw)


def _storage_sha256(tensor: Tensor) -> str:
    import torch

    if tensor.device.type != "cpu" or sys.byteorder != "little":
        raise ModelError("INVALID_WEIGHTS", "native oracle storage hashing requires little-endian CPU bytes")
    storage = tensor.detach().contiguous().view(torch.uint8).numpy()
    # NumPy implements the buffer protocol but its stubs do not expose it.
    return hashlib.sha256(memoryview(cast(Any, storage))).hexdigest()


@dataclass(frozen=True, slots=True)
class NativeOracle:
    """A separately loaded Qwen2 model and the identity of its actual storage."""

    spec: SupportedModelSpec
    device: torch.device
    identity: Mapping[str, object]
    _model: Any

    def forward(self, input_ids: Tensor, *, op_hook: NativeOpHook | None = None) -> tuple[Tensor, Tensor]:
        """Return the adapter and ordinary full logits after exact equality.

        The hook observes read-only dense operands in call order. A writer
        must seal its trace only after this call returns successfully.
        """
        import torch

        from illm.model.validation import oracle_forward_logits

        _verify_isolation()
        if (input_ids.ndim != 2 or input_ids.shape[0] != 1 or not 1 <= input_ids.shape[1] <= self.spec.max_position_embeddings
                or input_ids.dtype != torch.int64 or input_ids.device != self.device):
            raise ModelError("INVALID_ARGUMENT", "native oracle expects one nonempty full-context token tape on its own device")
        if self._model.training or self._model.config._attn_implementation != "eager" or self._model.config.use_cache is not False:
            raise ModelError("ORACLE_DIVERGED", "native oracle requires eval, eager attention and no KV cache")
        with torch.inference_mode():
            positions = torch.arange(input_ids.shape[1], device=self.device, dtype=torch.int64)
            adapter = self._trace(input_ids, positions, op_hook)
            ordinary = oracle_forward_logits(
                self._model, input_ids, vocab_size=self.spec.vocab_size, position_ids=positions.unsqueeze(0),
            )
            if adapter.dtype != self._model.lm_head.weight.dtype or adapter.dtype != ordinary.dtype or not torch.equal(adapter, ordinary):
                raise ModelError("ORACLE_DIVERGED", "native oracle adapter logits differ from ordinary Transformers forward")
        return adapter, ordinary

    def _trace(self, input_ids: Tensor, positions: Tensor, hook: NativeOpHook | None) -> Tensor:
        import torch

        qwen2 = importlib.import_module(_MODELING_MODULE)
        spec = self.spec
        length = input_ids.shape[1]
        model = self._model.model

        def record(name: str, tensor: Tensor) -> Tensor:
            if hook is not None:
                hook(name, tensor.detach())
            return tensor

        hidden = record("embedding", model.embed_tokens(input_ids))
        position_ids = positions.unsqueeze(0)
        mask = qwen2.create_causal_mask(
            config=self._model.config, input_embeds=hidden, attention_mask=None,
            cache_position=positions, past_key_values=None, position_ids=position_ids,
        )
        cos, sin = model.rotary_emb(hidden, position_ids)
        for index, layer in enumerate(model.layers):
            prefix = f"layer.{index}"
            residual = hidden
            norm = record(f"{prefix}.input_norm", layer.input_layernorm(hidden))
            attention = layer.self_attn
            q = record(f"{prefix}.q_projection", attention.q_proj(norm).view(1, length, spec.num_attention_heads, spec.head_dim).transpose(1, 2))
            k = record(f"{prefix}.k_projection", attention.k_proj(norm).view(1, length, spec.num_kv_heads, spec.head_dim).transpose(1, 2))
            v = record(f"{prefix}.v_projection", attention.v_proj(norm).view(1, length, spec.num_kv_heads, spec.head_dim).transpose(1, 2))
            q, k = qwen2.apply_rotary_pos_emb(q, k, cos, sin)
            record(f"{prefix}.rope_q", q)
            record(f"{prefix}.rope_k", k)
            k = record(f"{prefix}.routed_key", qwen2.repeat_kv(k, attention.num_key_value_groups))
            v = record(f"{prefix}.routed_value", qwen2.repeat_kv(v, attention.num_key_value_groups))
            scores = torch.matmul(q, k.transpose(2, 3)) * attention.scaling
            if mask is not None:
                scores = scores + mask[:, :, :, : k.shape[-2]]
            record(f"{prefix}.attention_scores", scores)
            probabilities = record(f"{prefix}.attention_probabilities", torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype))
            context = record(f"{prefix}.attention_context", torch.matmul(probabilities, v))
            merged = context.transpose(1, 2).contiguous().reshape(1, length, spec.hidden_size)
            projected = record(f"{prefix}.attention_output", attention.o_proj(merged))
            hidden = record(f"{prefix}.attention_residual", residual + projected)
            residual = hidden
            norm = record(f"{prefix}.post_attention_norm", layer.post_attention_layernorm(hidden))
            gate = record(f"{prefix}.mlp_gate", layer.mlp.gate_proj(norm))
            up = record(f"{prefix}.mlp_up", layer.mlp.up_proj(norm))
            activated = record(f"{prefix}.mlp_silu", layer.mlp.act_fn(gate))
            product = record(f"{prefix}.mlp_product", activated * up)
            mlp = record(f"{prefix}.mlp_output", layer.mlp.down_proj(product))
            hidden = record(f"{prefix}.mlp_residual", residual + mlp)
        final = record("final_norm", model.norm(hidden))
        return record("logits", self._model.lm_head(final))


def load_native_oracle(source: ModelSource, *, device: str, expected_weight_manifest_digest: str) -> NativeOracle:
    """Load verified local safetensors without consuming A, B or C parameters."""
    _verify_isolation()
    if device not in ("cpu", "cuda:0"):
        raise ModelError("INVALID_ARGUMENT", "native oracle requires an explicit CPU or single CUDA device")
    import torch
    from safetensors.torch import load_file

    transformers = importlib.import_module("transformers")
    if transformers.__version__ != _TRANSFORMERS_VERSION or str(torch.__version__).split("+", 1)[0] != "2.8.0":
        raise ModelError("UNSUPPORTED_MODEL", "native oracle requires pinned Torch 2.8.0 and Transformers 4.57.1")
    config_data, config_sha256 = _read_config(source)
    spec = source.spec
    paths = tuple(plain_path(path) for path in source.weight_paths)
    manifest = build_weight_manifest(paths, spec)
    if manifest["finalized"] and manifest["manifest_digest"] != expected_weight_manifest_digest:
        raise ModelError("INVALID_WEIGHTS", "native oracle weight manifest differs from its authority")
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[spec.runtime_dtype]
    config = transformers.Qwen2Config(**config_data)
    config._attn_implementation = "eager"
    config.use_cache = False
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        model = transformers.Qwen2ForCausalLM._from_config(config, dtype=dtype, attn_implementation="eager")

    tensors: dict[str, Tensor] = {}
    for path in paths:
        shard = load_file(str(path), device="cpu")
        if set(shard).intersection(tensors):
            raise ModelError("DUPLICATE_WEIGHT", "native oracle source shards repeat tensor storage")
        tensors.update(shard)
    if set(tensors) != set(spec.tensor_shapes()):
        raise ModelError("INVALID_WEIGHTS", "native oracle loaded storage coverage differs from the resolved model")
    source_dtype = {"F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16}
    for storage in manifest["storages"]:
        name = storage["canonical_name"]
        value = tensors[name]
        if (value.dtype != source_dtype[storage["source_dtype"]] or list(value.shape) != storage["shape"]
                or _storage_sha256(value) != storage["checksum"]):
            raise ModelError("INVALID_WEIGHTS", "native oracle loaded storage differs from its verified source bytes", field=name)
    if spec.tie_word_embeddings:
        tensors["lm_head.weight"] = tensors["model.embed_tokens.weight"]
    model.load_state_dict(tensors, strict=True)
    for storage in manifest["storages"]:
        name = storage["canonical_name"]
        value = model.get_parameter(name)
        if value.dtype != dtype or list(value.shape) != storage["shape"]:
            raise ModelError("INVALID_WEIGHTS", "native oracle loaded parameter has an invalid shape or dtype", field=name)
        checksum = _storage_sha256(value)
        if manifest["finalized"]:
            if checksum != storage["final_storage_checksum"]:
                raise ModelError("INVALID_WEIGHTS", "native oracle materialized storage differs from its authority", field=name)
        else:
            storage["final_storage_checksum"] = checksum
    if not manifest["finalized"]:
        manifest["finalized"] = True
        manifest["manifest_digest"] = sha256_json({key: value for key, value in manifest.items() if key != "manifest_digest"})
        if manifest["manifest_digest"] != expected_weight_manifest_digest:
            raise ModelError("INVALID_WEIGHTS", "native oracle converted storage differs from its authority")
    del tensors, shard

    target = torch.device(device)
    model.to(device=target).eval()
    # A device move may replace Parameter objects. Restore the model's
    # original shared embedding/head relation before any inference.
    if spec.tie_word_embeddings and model.lm_head.weight is not model.model.embed_tokens.weight:
        model.tie_weights()
    if ({parameter.dtype for parameter in model.parameters()} != {dtype}
            or {parameter.device for parameter in model.parameters()} != {target}
            or model.model.rotary_emb.inv_freq.dtype != torch.float32
            or model.model.rotary_emb.inv_freq.device != target):
        raise ModelError("ORACLE_DIVERGED", "native oracle parameter or FP32 RoPE storage differs after device transfer")
    if spec.tie_word_embeddings and model.lm_head.weight is not model.model.embed_tokens.weight:
        raise ModelError("ORACLE_DIVERGED", "native oracle lost the pinned tied output head")
    actual_class = f"{type(model).__module__}.{type(model).__qualname__}"
    if actual_class != _MODEL_CLASS:
        raise ModelError("ORACLE_DIVERGED", "native oracle factory did not return the pinned Qwen2 class")
    modeling = importlib.import_module(_MODELING_MODULE)
    module_path = modeling.__file__
    if not isinstance(module_path, str):
        raise ModelError("ORACLE_DIVERGED", "native oracle has no local Transformers source identity")
    _verify_isolation()
    identity = {
        "implementation": actual_class, "transformers_version": _TRANSFORMERS_VERSION,
        "torch_version": str(torch.__version__), "modeling_sha256": sha256_file(Path(module_path)),
        "device": str(target), "attention_implementation": "eager", "use_cache": False,
        "parameter_storage_dtype": spec.runtime_dtype, "rope_inv_freq_dtype": "fp32",
        "model_spec_id": spec.spec_id, "weight_manifest_digest": manifest["manifest_digest"],
        "weights_digest": manifest["weights_digest"], "config_sha256": config_sha256,
        "source_shards": manifest["source_shards"],
    }
    return NativeOracle(spec, target, identity, model)
