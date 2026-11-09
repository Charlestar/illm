"""Verify captured V0.2 K/V prefix recurrence and same-step B/C parity offline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import re

from illm.canonical import sha256_json
from illm.model.spec import SupportedModelSpec
from illm.numerical_contracts import TensorTolerance, tensor_tolerances
from illm.numerical_policy import candidate_policy
from illm.policy_tensor_evidence import EvidenceError, EvidenceTensor, compare_evidence, slice_position
from illm.stateful_policy_gate_contract import PROTOCOL_SHA256


_CASE_ID = re.compile(r"[a-z0-9][a-z0-9._-]{0,127}")


@dataclass(frozen=True, slots=True)
class KVLayerEvidence:
    """Post-RoPE key and projected value rows in ascending position order."""

    layer: int
    key_rows: tuple[EvidenceTensor, ...]
    value_rows: tuple[EvidenceTensor, ...]
    key_prefix: EvidenceTensor | None = None
    value_prefix: EvidenceTensor | None = None


@dataclass(frozen=True, slots=True)
class KVStepEvidence:
    """Normalized step facts and any captured layer operands."""

    step_index: int
    context_token_ids: tuple[int, ...]
    output_token_id: int
    query_tokens: int
    kv_before: int
    kv_after: int
    fence_complete: bool | None
    policy_digest: str
    query_positions: tuple[int, ...]
    layers: tuple[KVLayerEvidence, ...] = ()


@dataclass(slots=True)
class _Checks:
    comparisons: int = 0
    failures: int = 0
    bitwise_mismatches: int = 0
    max_absolute_error: float = 0.0
    first_failure: dict[str, object] | None = None

    def observe(
        self, expected: EvidenceTensor, actual: EvidenceTensor, *, step: int, layer: int, kind: str,
        position: int, tolerance: TensorTolerance, exact: bool,
    ) -> None:
        self.comparisons += 1
        if expected.raw == actual.raw:
            return
        self.bitwise_mismatches += 1
        metrics = compare_evidence(expected, actual, atol=tolerance.atol, rtol=tolerance.rtol)
        absolute = metrics["max_absolute_error"]
        if isinstance(absolute, float):
            self.max_absolute_error = max(self.max_absolute_error, absolute)
        if not exact and metrics["status"] == "pass":
            return
        self.failures += 1
        if self.first_failure is None:
            first_byte = next(index for index, (left, right) in enumerate(zip(expected.raw, actual.raw, strict=True)) if left != right)
            self.first_failure = {
                "step": step, "layer": layer, "kind": kind, "position": position,
                "reason": "raw_bytes_differ" if exact else metrics["reason"], "first_byte_index": first_byte,
                "comparison": metrics,
            }


def _token(spec: SupportedModelSpec, value: int) -> bool:
    return type(value) is int and 0 <= value < spec.vocab_size


def validate_policy_step_geometry(
    spec: SupportedModelSpec, step: KVStepEvidence, *, index: int, context: tuple[int, ...], policy_digest: str, cached: bool,
) -> None:
    if type(step) is not KVStepEvidence:
        raise EvidenceError("KV step must use validated step evidence fields")
    if (type(step.step_index) is not int or step.step_index != index
            or type(step.context_token_ids) is not tuple or not all(_token(spec, token) for token in step.context_token_ids)
            or step.context_token_ids != context or not _token(spec, step.output_token_id)):
        raise EvidenceError("KV step index, context history or output token differs")
    if step.policy_digest != policy_digest:
        raise EvidenceError("KV step policy differs from the execution path")
    expected_before = len(context) - 1 if cached and index > 0 else 0
    expected_after = len(context) if cached else 0
    expected_query = 1 if cached and index > 0 else len(context)
    if (type(step.query_tokens) is not int or type(step.kv_before) is not int or type(step.kv_after) is not int
            or (step.query_tokens, step.kv_before, step.kv_after) != (expected_query, expected_before, expected_after)):
        raise EvidenceError("KV query or commit lengths differ from the execution path")
    positions = tuple(range(expected_before, expected_before + expected_query))
    if (type(step.query_positions) is not tuple or not all(type(position) is int for position in step.query_positions)
            or step.query_positions != positions):
        raise EvidenceError("KV absolute query positions differ from the execution path")
    if step.fence_complete is not (True if cached else None):
        raise EvidenceError("KV step lacks the required declared fence state")
    if type(step.layers) is not tuple:
        raise EvidenceError("KV layers must be supplied as an immutable sequence")


def _operand(spec: SupportedModelSpec, tensor: EvidenceTensor, width: int) -> None:
    if type(tensor) is not EvidenceTensor:
        raise EvidenceError("K/V operand must be validated tensor evidence")
    if tensor.dtype != spec.runtime_dtype or tensor.shape != (1, spec.num_kv_heads, width, spec.head_dim):
        raise EvidenceError("K/V operand shape or storage dtype differs from the model and position")
    if any(not math.isfinite(value) for value in tensor.values):
        raise EvidenceError("K/V operand contains a non-finite value")


def _check_rows(spec: SupportedModelSpec, rows: tuple[EvidenceTensor, ...], width: int) -> None:
    if type(rows) is not tuple or len(rows) != width:
        raise EvidenceError("K/V operand rows do not cover the required positions")
    for row in rows:
        _operand(spec, row, 1)


def _tensor_pin(tensor: EvidenceTensor | None) -> str | None:
    return tensor.raw_sha256 if tensor is not None else None


def _trace_digest(steps: tuple[KVStepEvidence, ...]) -> str:
    return sha256_json([{
        "step": step.step_index, "context": step.context_token_ids, "output": step.output_token_id,
        "query_tokens": step.query_tokens, "query_positions": step.query_positions,
        "kv_before": step.kv_before, "kv_after": step.kv_after,
        "fence_complete": step.fence_complete, "policy_digest": step.policy_digest,
        "layers": [{"layer": layer.layer, "key_rows": [tensor.raw_sha256 for tensor in layer.key_rows],
                    "value_rows": [tensor.raw_sha256 for tensor in layer.value_rows],
                    "key_prefix": _tensor_pin(layer.key_prefix), "value_prefix": _tensor_pin(layer.value_prefix)}
                   for layer in step.layers],
    } for step in steps])


def validate_policy_request_geometry(
    spec: SupportedModelSpec, *, case_id: str, input_token_ids: tuple[int, ...], max_new_tokens: int, capacity_tokens: int,
) -> None:
    if not isinstance(case_id, str) or _CASE_ID.fullmatch(case_id) is None:
        raise EvidenceError("invalid KV evidence case ID")
    if (type(input_token_ids) is not tuple or not input_token_ids or not all(_token(spec, token) for token in input_token_ids)
            or type(max_new_tokens) is not int or max_new_tokens < 1
            or type(capacity_tokens) is not int or not 1 <= capacity_tokens <= spec.max_position_embeddings
            or len(input_token_ids) + max_new_tokens > capacity_tokens):
        raise EvidenceError("KV request tokens, maximum or capacity differ from the model contract")


def verify_policy_kv_sequence(
    spec: SupportedModelSpec, *, case_id: str, input_token_ids: tuple[int, ...], max_new_tokens: int, capacity_tokens: int,
    b_steps: tuple[KVStepEvidence, ...], c_steps: tuple[KVStepEvidence, ...],
) -> dict[str, object]:
    """Join B/C step geometry and verify the contiguous captured KV steps."""
    validate_policy_request_geometry(spec, case_id=case_id, input_token_ids=input_token_ids,
                                     max_new_tokens=max_new_tokens, capacity_tokens=capacity_tokens)
    if (type(b_steps) is not tuple or type(c_steps) is not tuple or len(b_steps) != len(c_steps)
            or not 1 <= len(b_steps) <= max_new_tokens):
        raise EvidenceError("B/C step inventories differ or exceed the request limit")

    policy_digest = candidate_policy(spec.runtime_dtype).digest
    exact_b_c = spec.runtime_dtype == "fp32"
    tolerance, _ = tensor_tolerances(spec.runtime_dtype)
    exact_tolerance = TensorTolerance(0.0, 0.0, "committed-kv-bytes")
    continuity, prefix, appended = _Checks(), _Checks(), _Checks()
    history: dict[tuple[int, str], list[EvidenceTensor]] = {}
    captured_steps = 0
    output: list[int] = []
    for index, (b, c) in enumerate(zip(b_steps, c_steps, strict=True)):
        context = input_token_ids + tuple(output)
        validate_policy_step_geometry(spec, b, index=index, context=context, policy_digest=policy_digest, cached=False)
        validate_policy_step_geometry(spec, c, index=index, context=context, policy_digest=policy_digest, cached=True)
        if b.output_token_id != c.output_token_id:
            raise EvidenceError(f"B/C committed outputs diverge at step {index}")
        output.append(c.output_token_id)
        if output[-1] == spec.eos_token_id and index + 1 != len(c_steps):
            raise EvidenceError("KV sequence continued after EOS")

        if bool(b.layers) != bool(c.layers) or (not c.layers and (index < 2 or exact_b_c)):
            raise EvidenceError("B/C must both capture every FP32 step or the low-precision prefill and first decode")
        if not c.layers:
            continue
        if index != captured_steps:
            raise EvidenceError("captured KV steps must be contiguous from prefill")
        if len(b.layers) != spec.num_layers or len(c.layers) != spec.num_layers:
            raise EvidenceError("captured KV step does not cover all layers")
        for layer, (left, right) in enumerate(zip(b.layers, c.layers, strict=True)):
            if type(left) is not KVLayerEvidence or type(right) is not KVLayerEvidence:
                raise EvidenceError("K/V layer must use validated layer evidence fields")
            if type(left.layer) is not int or type(right.layer) is not int or (left.layer, right.layer) != (layer, layer):
                raise EvidenceError("K/V layer identities are out of order")
            if left.key_prefix is not None or left.value_prefix is not None:
                raise EvidenceError("B cannot supply a committed KV prefix")
            for kind, b_rows, c_rows, c_prefix in (
                ("key", left.key_rows, right.key_rows, right.key_prefix),
                ("value", left.value_rows, right.value_rows, right.value_prefix),
            ):
                _check_rows(spec, b_rows, b.query_tokens)
                _check_rows(spec, c_rows, c.query_tokens)
                previous = history.setdefault((layer, kind), [])
                if c.kv_before == 0:
                    if c_prefix is not None:
                        raise EvidenceError("C prefill cannot supply a committed prefix")
                else:
                    if c_prefix is None or len(previous) != c.kv_before:
                        raise EvidenceError("C decode is missing its committed prefix or prior writes")
                    _operand(spec, c_prefix, c.kv_before)
                    for position, prior in enumerate(previous):
                        actual = slice_position(c_prefix, f"prefix_{kind}", position)
                        continuity.observe(prior, actual, step=index, layer=layer, kind=kind, position=position,
                                           tolerance=exact_tolerance, exact=True)
                        prefix.observe(b_rows[position], actual, step=index, layer=layer, kind=kind, position=position,
                                       tolerance=tolerance, exact=exact_b_c)
                for position, actual in enumerate(c_rows, start=c.kv_before):
                    appended.observe(b_rows[position], actual, step=index, layer=layer, kind=kind, position=position,
                                     tolerance=tolerance, exact=False)
                previous.extend(c_rows)
        captured_steps += 1

    finish = "EOS" if output[-1] == spec.eos_token_id else "MAX_NEW_TOKENS"
    if finish == "MAX_NEW_TOKENS" and len(output) != max_new_tokens:
        raise EvidenceError("KV sequence stopped before EOS or the output limit")
    failed = any(check.failures for check in (continuity, prefix, appended))
    result: dict[str, object] = {
        "schema_version": 1, "report_kind": "illm-v02-policy-kv-prefix-verification-v1", "protocol_sha256": PROTOCOL_SHA256,
        "scope": "kv-prefix-sequence-evidence-only", "status": "fail" if failed else "pass", "hard_failure": failed,
        "case_id": case_id, "model_spec_id": spec.spec_id, "runtime_dtype": spec.runtime_dtype, "policy_digest": policy_digest,
        "input_digest": sha256_json({"schema_version": 1, "input_token_ids": list(input_token_ids)}),
        "trace_digests": {"B": _trace_digest(b_steps), "C": _trace_digest(c_steps)},
        "step_count": len(output), "captured_step_count": captured_steps, "max_new_tokens": max_new_tokens,
        "capacity_tokens": capacity_tokens,
        "output_token_ids": output, "finish_reason": finish, "final_kv_tokens": c_steps[-1].kv_after,
        "fence_scope": "declared-step-state", "token_scope": "declared-committed-history",
        "b_to_c_prefix_mode": "bitwise" if exact_b_c else "frozen-activation-tolerance",
        "b_to_c_appended_mode": "frozen-activation-tolerance",
        "committed_prefix_continuity": asdict(continuity), "b_to_c_prefix": asdict(prefix), "b_to_c_appended": asdict(appended),
    }
    result["verification_digest"] = sha256_json(result)
    return result
