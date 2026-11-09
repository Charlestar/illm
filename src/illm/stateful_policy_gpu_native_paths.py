"""Capture the legacy A and independent D-native forward paths."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor
from torch.overrides import TorchFunctionMode

from illm.model.reference import OpRecord, ReferenceDecoder, canonical_op_names
from illm.model.spec import SupportedModelSpec
from illm.numerical_policy import legacy_policy
from illm.policy_cpu_numerical_contract import tensor_id
from illm.policy_tensor_evidence import EvidenceError, TensorPackWriter
from illm.sampling import SamplingSpec, SamplingState, commit_sample, prepare_sample
from illm.stateful_policy_gpu_tensor import write_native_tensor

if TYPE_CHECKING:
    from illm.stateful_policy_gpu_native_oracle import NativeOracle


_SAMPLING = SamplingSpec(actual_seed=7)


def _check_request(spec: SupportedModelSpec, prompt: tuple[int, ...], maximum: int) -> None:
    if (spec.runtime_dtype not in {"bf16", "fp16"} or type(maximum) is not int or not 1 <= maximum <= 8
            or type(prompt) is not tuple or not prompt or len(prompt) + maximum > min(512, spec.max_position_embeddings)
            or any(type(token) is not int or not 0 <= token < spec.vocab_size for token in prompt)):
        raise EvidenceError("native capture request is outside the archive model or token bounds")


def _state(value: SamplingState) -> dict[str, object]:
    return {"value": value.to_dict(), "digest": value.digest}


class _LegacyAttentionTap(TorchFunctionMode):
    """Observe the actual operands consumed by the frozen A forward."""

    def __init__(self, spec: SupportedModelSpec, save: Callable[[str, Tensor], None]) -> None:
        super().__init__()
        self._spec = spec
        self._save = save
        self._layer: int | None = None
        self._routes: list[Tensor] = []
        self._addition: tuple[Tensor, Tensor, Tensor] | None = None
        self._names: list[str] = []

    def __torch_function__(
        self, func: Callable[..., Any], types: tuple[type[Any], ...], args: tuple[Any, ...] = (),
        kwargs: Mapping[str, Any] | None = None,
    ) -> Any:
        result = func(*args, **(kwargs or {}))
        if self._layer is not None:
            if func is Tensor.repeat_interleave:
                if not isinstance(result, Tensor) or len(self._routes) >= 2 or self._addition is not None:
                    raise EvidenceError("A forward routed operand trace differs from the frozen path")
                self._routes.append(result)
            elif func is Tensor.add:
                if (len(self._routes) != 2 or self._addition is not None or len(args) != 2
                        or not all(isinstance(value, Tensor) for value in (*args, result))):
                    raise EvidenceError("A forward additive mask trace differs from the frozen path")
                self._addition = (args[0], args[1], result)
        return result

    def record(self, record: OpRecord, tensor: Tensor) -> None:
        name = record.name
        self._names.append(name)
        if name.endswith(".rope_k"):
            if self._layer is not None or record.layer is None:
                raise EvidenceError("A forward attention trace overlaps layers")
            self._layer = record.layer
        elif name.endswith(".attention_scores"):
            if self._layer is None or record.layer != self._layer or len(self._routes) != 2 or self._addition is None:
                raise EvidenceError("A forward did not expose its consumed routing and mask operands")
            unmasked, mask, masked = self._addition
            length = tensor.shape[-1]
            route_shape = (1, self._spec.num_attention_heads, length, self._spec.head_dim)
            if (any(tuple(route.shape) != route_shape for route in self._routes)
                    or tuple(mask.shape) != (1, 1, length, length)
                    or unmasked.shape != tensor.shape or not torch.equal(masked, tensor)):
                raise EvidenceError("A forward recorded attention differs from its actual mask addition")
            op = f"layer.{self._layer}"
            key, value = self._routes
            self._layer = None
            self._routes.clear()
            self._addition = None
            self._save(f"{op}.routed_key", key)
            self._save(f"{op}.routed_value", value)
            self._save(f"{op}.attention_unmasked_scores", unmasked)
            self._save(f"{op}.attention_mask", mask)
        if name != "logits":
            self._save(name, tensor)

    def require_complete(self) -> None:
        if self._layer is not None or tuple(self._names) != canonical_op_names(self._spec):
            raise EvidenceError("A forward did not emit the closed canonical operation trace")


def capture_legacy_path(
    reference: ReferenceDecoder, *, case_id: str, input_token_ids: tuple[int, ...], max_new_tokens: int,
    base_pack: TensorPackWriter, compatibility_pack: TensorPackWriter | None = None,
) -> dict[str, Any]:
    """Capture full A logits and sampling, with real additive mask witnesses when requested."""
    spec = reference.spec
    _check_request(spec, input_token_ids, max_new_tokens)
    device = reference.canonical_weight("model.embed_tokens.weight").device
    state = SamplingState.for_request(case_id, _SAMPLING)
    context = input_token_ids
    outputs: list[int] = []
    steps: list[dict[str, Any]] = []
    for index in range(max_new_tokens):
        inputs = torch.tensor([context], dtype=torch.int64, device=device)
        if compatibility_pack is not None and index < 2:
            pack = compatibility_pack

            def save(name: str, tensor: Tensor) -> None:
                write_native_tensor(pack, tensor_id("A", case_id, index, name, None), tensor, spec.runtime_dtype)

            tap = _LegacyAttentionTap(spec, save)
            with tap:
                logits = reference.forward(inputs, op_hook=tap.record)
            tap.require_complete()
        else:
            logits = reference.forward(inputs)
        write_native_tensor(base_pack, tensor_id("A", case_id, index, "logits", None), logits, spec.runtime_dtype)
        row = tuple(float(value) for value in logits[0, -1].tolist())
        before = _state(state)
        sampled = prepare_sample(row, _SAMPLING, state)
        state = commit_sample(state, sampled, spec=_SAMPLING, logits=row)
        token = sampled.token_id
        steps.append({
            "step_index": index, "context_token_ids": list(context), "query_positions": list(range(len(context))),
            "query_tokens": len(context), "kv_before": 0, "kv_after": 0, "fence_complete": None,
            "policy_digest": legacy_policy(spec.runtime_dtype).digest, "output_token_id": token,
            "state_before": before, "state_after": _state(state), "kv_captured": False,
        })
        outputs.append(token)
        if token == spec.eos_token_id:
            break
        context = (*context, token)
    return {"steps": steps, "output_token_ids": outputs,
            "finish_reason": "EOS" if outputs[-1] == spec.eos_token_id else "MAX_NEW_TOKENS"}


def capture_native_oracle_history(
    oracle: NativeOracle, *, case_id: str, input_token_ids: tuple[int, ...],
    committed_output_token_ids: tuple[int, ...], base_pack: TensorPackWriter, op_pack: TensorPackWriter,
) -> list[dict[str, Any]]:
    """Capture both D-native forwards on each supplied B input context."""
    spec = oracle.spec
    _check_request(spec, input_token_ids, len(committed_output_token_ids))
    if (type(committed_output_token_ids) is not tuple or spec.eos_token_id in committed_output_token_ids[:-1]
            or any(type(token) is not int or not 0 <= token < spec.vocab_size for token in committed_output_token_ids)):
        raise EvidenceError("D-native capture requires a valid committed B history")
    names = set(canonical_op_names(spec))
    names.update(f"layer.{layer}.routed_{kind}" for layer in range(spec.num_layers) for kind in ("key", "value"))
    steps = []
    for index in range(len(committed_output_token_ids)):
        context = (*input_token_ids, *committed_output_token_ids[:index])
        inputs = torch.tensor([context], dtype=torch.int64, device=oracle.device)
        observed: set[str] = set()

        def save(name: str, tensor: Tensor) -> None:
            if name not in names or name in observed:
                raise EvidenceError("D-native forward emitted an invalid or duplicate operation")
            observed.add(name)
            if name != "logits":
                write_native_tensor(op_pack, tensor_id("D-native", case_id, index, name, None), tensor, spec.runtime_dtype)

        adapter, ordinary = oracle.forward(inputs, op_hook=save if index < 2 else None)
        if index < 2 and observed != names:
            raise EvidenceError("D-native forward omitted a canonical operation or routed operand")
        write_native_tensor(base_pack, tensor_id("D-native", case_id, index, "logits", None), adapter, spec.runtime_dtype)
        write_native_tensor(base_pack, tensor_id("D-native", case_id, index, "ordinary_logits", None), ordinary, spec.runtime_dtype)
        steps.append({"step_index": index, "context_token_ids": list(context), "query_positions": list(range(len(context)))})
    return steps
