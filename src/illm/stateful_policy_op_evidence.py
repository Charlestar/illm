"""Compare the captured operations of one native V0.2 case offline."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
import math
import re

from illm.canonical import sha256_json
from illm.model.spec import SupportedModelSpec
from illm.numerical_policy import candidate_policy, legacy_policy
from illm.policy_tensor_evidence import EvidenceError, EvidenceTensor, _tensor_from_raw, compare_evidence, slice_position
from illm.reference_qualification import _canonical_shape, _op_order
from illm.sampling import SamplingSpec, SamplingState
from illm.stateful_policy_attention_evidence import AttentionTrace, GQARouting, verify_attention_gqa
from illm.stateful_policy_attention_mask import verify_causal_additive_mask
from illm.stateful_policy_decode_evidence import DecodePathEvidence, DecodeStepEvidence, NativeOracleLogitsStep, _replay_step
from illm.stateful_policy_gate_contract import PROTOCOL_SHA256
from illm.stateful_policy_kv_evidence import KVLayerEvidence, KVStepEvidence, validate_policy_step_geometry
from illm.stateful_policy_native_comparison import compare_policy_native_pair


_CASE_ID = re.compile(r"[a-z0-9][a-z0-9._-]{0,127}")
_Load = Callable[[str, str, int, str, int | None, tuple[int, ...]], EvidenceTensor]


@dataclass(frozen=True, slots=True)
class TeacherForcedStep:
    """Candidate step whose output token field is the forced A control token."""

    kv: KVStepEvidence
    load_logits: Callable[[], EvidenceTensor]


@dataclass(slots=True)
class _Axis:
    comparisons: int = 0
    failures: int = 0
    first_failure: dict[str, object] | None = None

    def observe(self, comparison: dict[str, object], *, step: int, op: str, position: int | None) -> None:
        self.comparisons += 1
        if comparison["status"] != "pass":
            self.failures += 1
            if self.first_failure is None:
                self.first_failure = {"step": step, "op": op, "position": position, "comparison": comparison}


@dataclass(slots=True)
class _CompatibilityAxis(_Axis):
    element_mismatches: int = 0
    max_absolute_error: float = 0.0
    max_relative_error: float = 0.0
    hard_failure: bool = False

    def observe(self, comparison: dict[str, object], *, step: int, op: str, position: int | None) -> None:
        _Axis.observe(self, comparison, step=step, op=op, position=position)
        mismatches = comparison["mismatch_count"]
        absolute = comparison["max_absolute_error"]
        relative = comparison["max_relative_error"]
        if type(mismatches) is int:
            self.element_mismatches += mismatches
        if type(absolute) is float:
            self.max_absolute_error = max(self.max_absolute_error, absolute)
        if type(relative) is float:
            self.max_relative_error = max(self.max_relative_error, relative)
        self.hard_failure = self.hard_failure or comparison["hard_failure"] is True


def _checked(
    spec: SupportedModelSpec, tensor: EvidenceTensor, shape: tuple[int, ...], label: str, *, allow_mask_sentinel: bool = False,
) -> EvidenceTensor:
    if type(tensor) is not EvidenceTensor or tensor.dtype != spec.runtime_dtype or tensor.shape != shape:
        raise EvidenceError(f"{label} shape or native storage dtype differs")
    if not allow_mask_sentinel and any(not math.isfinite(value) for value in tensor.values):
        raise EvidenceError(f"{label} contains non-finite values")
    return tensor


def _captured_steps(
    spec: SupportedModelSpec, path: DecodePathEvidence, role: str, *, limit: int = 2,
) -> tuple[DecodeStepEvidence, ...]:
    if type(path) is not DecodePathEvidence or type(path.steps) is not tuple or not 1 <= len(path.steps) <= 8:
        raise EvidenceError(f"{role} operation capture needs a bounded decode path")
    steps = path.steps[:limit]
    if any(type(step) is not DecodeStepEvidence or type(step.kv) is not KVStepEvidence for step in steps):
        raise EvidenceError(f"{role} operation capture needs normalized decode steps")
    context = steps[0].kv.context_token_ids
    if type(context) is not tuple or not 1 <= len(context) <= min(512, spec.max_position_embeddings):
        raise EvidenceError(f"{role} operation capture has invalid prefill context length")
    digest = (legacy_policy(spec.runtime_dtype) if role == "A" else candidate_policy(spec.runtime_dtype)).digest
    for index, step in enumerate(steps):
        if len(context) > min(512, spec.max_position_embeddings):
            raise EvidenceError(f"{role} operation capture has invalid decode context length")
        validate_policy_step_geometry(spec, step.kv, index=index, context=context, policy_digest=digest, cached=role == "C")
        context += (step.kv.output_token_id,)
    return steps


def _read_logits(
    spec: SupportedModelSpec, load: Callable[[], EvidenceTensor], queries: int, label: str,
) -> EvidenceTensor:
    if not callable(load):
        raise EvidenceError(f"{label} lacks a tensor loader")
    return _checked(spec, load(), (1, queries, spec.vocab_size), label)


def _check_layers(spec: SupportedModelSpec, step: KVStepEvidence, role: str) -> None:
    if len(step.layers) != spec.num_layers:
        raise EvidenceError(f"{role} step {step.step_index} lacks the captured KV layers")
    for index, layer in enumerate(step.layers):
        if (type(layer) is not KVLayerEvidence or type(layer.layer) is not int or layer.layer != index
                or type(layer.key_rows) is not tuple or type(layer.value_rows) is not tuple
                or len(layer.key_rows) != step.query_tokens or len(layer.value_rows) != step.query_tokens):
            raise EvidenceError(f"{role} step {step.step_index} has an invalid captured KV layer {index}")
        if step.kv_before == 0 and (layer.key_prefix is not None or layer.value_prefix is not None):
            raise EvidenceError(f"{role} step {step.step_index} has an unexpected committed prefix")


def _kv_prefix(
    spec: SupportedModelSpec, step: KVStepEvidence, layer: int, position: int, *, key: bool,
) -> EvidenceTensor:
    evidence = step.layers[layer]
    committed = evidence.key_prefix if key else evidence.value_prefix
    rows = (evidence.key_rows if key else evidence.value_rows)[:position - step.kv_before + 1]
    if step.kv_before:
        if committed is None:
            raise EvidenceError("attention routing is missing the captured committed KV prefix")
        _checked(spec, committed, (1, spec.num_kv_heads, step.kv_before, spec.head_dim), "committed KV prefix")
    row_bytes = spec.head_dim * 2
    prefix_bytes = step.kv_before * row_bytes
    chunks = []
    for head in range(spec.num_kv_heads):
        if committed is not None:
            chunks.append(committed.raw[head * prefix_bytes:(head + 1) * prefix_bytes])
        chunks.extend(row.raw[head * row_bytes:(head + 1) * row_bytes] for row in rows)
    return _tensor_from_raw(spec.runtime_dtype, (1, spec.num_kv_heads, position + 1, spec.head_dim), b"".join(chunks))


class _StepOps:
    def __init__(
        self, spec: SupportedModelSpec, case_id: str, b: DecodeStepEvidence | TeacherForcedStep,
        c: DecodeStepEvidence | TeacherForcedStep, reference_role: str, reference_logits: EvidenceTensor,
        load: _Load, axes: Mapping[str, _Axis],
    ) -> None:
        self.spec, self.case_id, self.b, self.c, self.load, self.axes = spec, case_id, b, c, load, axes
        self.reference_role = reference_role
        self.reference_logits = reference_logits
        self.index = b.kv.step_index
        self.context = b.kv.context_token_ids

    def _companion(self, role: str, op: str, position: int | None, shape: tuple[int, ...]) -> EvidenceTensor:
        label = f"{role} {self.case_id} step {self.index} {op} position {position}"
        return _checked(self.spec, self.load(role, self.case_id, self.index, op, position, shape), shape, label,
                        allow_mask_sentinel=op.endswith((".attention_scores", ".attention_mask")))

    def _native(self, op: str) -> EvidenceTensor:
        return self._companion(self.reference_role, op, None, tuple(_canonical_shape(op, self.spec, len(self.context))))

    def _row(
        self, role: str, step: KVStepEvidence, logits: EvidenceTensor, op: str, position: int, shape: tuple[int, ...],
    ) -> EvidenceTensor:
        local = position - step.kv_before
        if op == "logits":
            return slice_position(logits, op, local)
        suffix = op.rsplit(".", 1)[-1]
        if suffix in {"rope_k", "v_projection"}:
            layer = step.layers[int(op.split(".")[1])]
            rows = layer.key_rows if suffix == "rope_k" else layer.value_rows
            return _checked(self.spec, rows[local], shape, f"{role} step {self.index} {op} position {position}")
        return self._companion(role, op, position, shape)

    def _compare(self, op: str, position: int, b: EvidenceTensor, c: EvidenceTensor, reference: EvidenceTensor) -> None:
        kind = "attention_probability" if op.endswith(".attention_probabilities") else "activation"
        directions = (("a_to_b", "A", "B", reference, b), ("a_to_c", "A", "C", reference, c)) if self.reference_role == "A" else (
            ("b_to_c", "B", "C", b, c), ("d_to_b", "D-native", "B", reference, b), ("d_to_c", "D-native", "C", reference, c),
        )
        for axis, expected_role, actual_role, expected, actual in directions:
            if expected.raw == actual.raw:
                self.axes[axis].comparisons += 1
                continue
            comparison = compare_policy_native_pair(expected, actual, runtime_dtype=self.spec.runtime_dtype,
                                                    expected_path=expected_role, actual_path=actual_role, tensor_kind=kind)
            self.axes[axis].observe(comparison, step=self.index, op=op, position=position)

    def _attention_trace(
        self, role: str, layer: int, position: int | None, key_prefix: EvidenceTensor, value_prefix: EvidenceTensor,
    ) -> AttentionTrace:
        spec = self.spec
        width = len(self.context) if position is None else position + 1
        shape = (1, spec.num_attention_heads, len(self.context) if position is None else 1, width)
        op = f"layer.{layer}"
        scores = self._companion(role, f"{op}.attention_scores", position, shape)
        probabilities = self._companion(role, f"{op}.attention_probabilities", position, shape)
        route_shape = (1, spec.num_attention_heads, width, spec.head_dim)
        routed_key = self._companion(role, f"{op}.routed_key", position, route_shape)
        routed_value = self._companion(role, f"{op}.routed_value", position, route_shape)
        try:
            trace = AttentionTrace(spec, role, layer, self.context, scores, probabilities, position)
            verify_attention_gqa(trace, GQARouting(key_prefix, value_prefix, routed_key, routed_value))
            if role == "A":
                mask = self._companion(role, f"{op}.attention_mask", None, (1, 1, width, width))
                unmasked = self._companion(role, f"{op}.attention_unmasked_scores", None, shape)
                verify_causal_additive_mask(scores, unmasked, mask)
        except EvidenceError as exc:
            raise EvidenceError(f"{role} {self.case_id} step {self.index} {op} position {position}: {exc}") from exc
        return trace

    def _candidate_attention(self, role: str, step: KVStepEvidence, layer: int, position: int) -> AttentionTrace:
        key = _kv_prefix(self.spec, step, layer, position, key=True)
        value = _kv_prefix(self.spec, step, layer, position, key=False)
        return self._attention_trace(role, layer, position, key, value)

    def _attention(self, layer: int, key: EvidenceTensor, value: EvidenceTensor) -> None:
        native = self._attention_trace(self.reference_role, layer, None, key, value)
        positions = self.c.kv.query_positions
        for position in self.b.kv.query_positions:
            b_trace = self._candidate_attention("B", self.b.kv, layer, position)
            if position not in positions:
                continue
            c_trace = self._candidate_attention("C", self.c.kv, layer, position)
            for suffix, b, c, reference in zip(("attention_scores", "attention_probabilities"), b_trace.rows(position),
                                                c_trace.rows(position), native.rows(position), strict=True):
                self._compare(f"layer.{layer}.{suffix}", position, b, c, reference)

    def _rows(self, op: str, native: EvidenceTensor, b_logits: EvidenceTensor, c_logits: EvidenceTensor) -> None:
        shape = (1, native.shape[-1]) if len(native.shape) == 3 else (1, native.shape[1], 1, native.shape[-1])
        positions = self.c.kv.query_positions
        validation_positions = positions if op == "logits" else self.b.kv.query_positions
        for position in validation_positions:
            b = self._row("B", self.b.kv, b_logits, op, position, shape)
            if position in positions:
                c = self._row("C", self.c.kv, c_logits, op, position, shape)
                self._compare(op, position, b, c, slice_position(native, op, position))

    def verify(self, *, captured: bool = True) -> None:
        spec = self.spec
        if captured:
            _check_layers(spec, self.b.kv, "B")
            _check_layers(spec, self.c.kv, "C")
        b_logits = _read_logits(spec, self.b.load_logits, len(self.context), "B full logits")
        c_logits = _read_logits(spec, self.c.load_logits, self.c.kv.query_tokens, "C full logits")
        if not captured:
            self._rows("logits", self.reference_logits, b_logits, c_logits)
            return
        native_kv: dict[str, EvidenceTensor] = {}
        for op in _op_order(spec.num_layers):
            prefix, _, suffix = op.rpartition(".")
            if suffix == "attention_scores":
                self._attention(int(prefix.split(".")[1]), native_kv.pop("rope_k"), native_kv.pop("v_projection"))
                continue
            if suffix == "attention_probabilities":
                continue
            native = self.reference_logits if op == "logits" else self._native(op)
            if suffix in {"rope_k", "v_projection"}:
                native_kv[suffix] = native
            self._rows(op, native, b_logits, c_logits)


def _oracle_logits(spec: SupportedModelSpec, step: NativeOracleLogitsStep, axis: _Axis) -> EvidenceTensor:
    queries = len(step.context_token_ids)
    adapter = _read_logits(spec, step.load_adapter_logits, queries, "D-native adapter logits")
    ordinary = _read_logits(spec, step.load_ordinary_logits, queries, "D-native ordinary logits")
    if ordinary.raw == adapter.raw:
        axis.comparisons += 1
    else:
        axis.observe(compare_evidence(ordinary, adapter, atol=0.0, rtol=0.0),
                     step=step.step_index, op="logits", position=None)
    return ordinary


def verify_policy_op_case(
    spec: SupportedModelSpec, *, case_id: str, b_path: DecodePathEvidence, c_path: DecodePathEvidence,
    d_steps: tuple[NativeOracleLogitsStep, ...], load: _Load,
) -> dict[str, object]:
    """Check prefill and the first aligned decode after independent path replay."""
    if (spec.runtime_dtype not in ("bf16", "fp16") or type(case_id) is not str or _CASE_ID.fullmatch(case_id) is None
            or not callable(load)):
        raise EvidenceError("operation evidence requires a native profile, case ID and tensor loader")
    b, c = _captured_steps(spec, b_path, "B"), _captured_steps(spec, c_path, "C")
    if b[0].kv.context_token_ids != c[0].kv.context_token_ids:
        raise EvidenceError("B/C operation captures need identical prefill input")
    if type(d_steps) is not tuple or len(d_steps) != len(b_path.steps):
        raise EvidenceError("D-native operation evidence needs the complete B input history")
    aligned = len(b) == len(c) and (len(b) == 1 or b[1].kv.context_token_ids == c[1].kv.context_token_ids)
    count = len(b) if aligned else 1
    axes = {name: _Axis() for name in ("b_to_c", "d_to_b", "d_to_c", "ordinary_to_adapter")}
    for index in range(count):
        d = d_steps[index]
        context = b[index].kv.context_token_ids
        if (type(d) is not NativeOracleLogitsStep or type(d.step_index) is not int or d.step_index != index
                or type(d.context_token_ids) is not tuple or any(type(token) is not int for token in d.context_token_ids)
                or d.context_token_ids != context or type(d.query_positions) is not tuple
                or any(type(position) is not int for position in d.query_positions)
                or d.query_positions != tuple(range(len(context)))):
            raise EvidenceError(f"D-native operation input or absolute positions differ at step {index}")
        reference = _oracle_logits(spec, d, axes["ordinary_to_adapter"])
        _StepOps(spec, case_id, b[index], c[index], "D-native", reference, load, axes).verify()
    failed = any(axis.failures for axis in axes.values())
    result: dict[str, object] = {
        "scope": "real-case-per-op-evidence-only", "protocol_sha256": PROTOCOL_SHA256, "case_id": case_id,
        "model_spec_id": spec.spec_id, "runtime_dtype": spec.runtime_dtype,
        "steps": count, "aligned_positions": sum(len(step.kv.query_positions) for step in c[:count]),
        "status": "fail" if failed else "pass" if aligned else "incomplete", "hard_failure": failed or not aligned,
        "alignment_incomplete_reason": None if aligned else "first_decode_histories_diverged",
        **{name: asdict(axis) for name, axis in axes.items()},
    }
    result["verification_digest"] = sha256_json(result)
    return result


def _check_forced_path(
    spec: SupportedModelSpec, role: str, steps: tuple[TeacherForcedStep, ...], a: tuple[DecodeStepEvidence, ...],
) -> None:
    if type(steps) is not tuple or len(steps) != len(a):
        raise EvidenceError(f"{role} teacher-forced tape must cover every A step")
    digest = candidate_policy(spec.runtime_dtype).digest
    for index, (step, anchor) in enumerate(zip(steps, a, strict=True)):
        if type(step) is not TeacherForcedStep:
            raise EvidenceError(f"{role} teacher-forced tape needs normalized steps")
        validate_policy_step_geometry(spec, step.kv, index=index, context=anchor.kv.context_token_ids,
                                      policy_digest=digest, cached=role == "C")
        if step.kv.output_token_id != anchor.kv.output_token_id:
            raise EvidenceError(f"{role} step {index} forced control token differs from A")
        if index >= 2 and step.kv.layers:
            raise EvidenceError(f"{role} step {index} is outside the per-op capture scope")


def _check_forced_prefix(spec: SupportedModelSpec, prefill: KVStepEvidence, decode: KVStepEvidence) -> None:
    _check_layers(spec, decode, "C")
    for index, layer in enumerate(decode.layers):
        for label, actual in (("key", layer.key_prefix), ("value", layer.value_prefix)):
            expected = _kv_prefix(spec, prefill, index, prefill.query_positions[-1], key=label == "key")
            if actual is None or _checked(spec, actual, expected.shape, f"C layer {index} committed {label}").raw != expected.raw:
                raise EvidenceError(f"C layer {index} committed {label} prefix bytes differ from teacher-forced prefill")


def verify_policy_compatibility_case(
    spec: SupportedModelSpec, *, case_id: str, a_path: DecodePathEvidence,
    b_steps: tuple[TeacherForcedStep, ...], c_steps: tuple[TeacherForcedStep, ...], load: _Load,
) -> dict[str, object]:
    """Replay A and compare candidate tapes on its committed input history."""
    if (spec.runtime_dtype not in ("bf16", "fp16") or type(case_id) is not str or _CASE_ID.fullmatch(case_id) is None
            or not callable(load)):
        raise EvidenceError("compatibility evidence requires a native profile, case ID and tensor loader")
    a = _captured_steps(spec, a_path, "A", limit=8)
    outputs = tuple(step.kv.output_token_id for step in a)
    finish = "EOS" if outputs[-1] == spec.eos_token_id else "MAX_NEW_TOKENS"
    if (type(a_path.output_token_ids) is not tuple or any(type(token) is not int for token in a_path.output_token_ids)
            or a_path.output_token_ids != outputs or type(a_path.finish_reason) is not str or a_path.finish_reason != finish
            or spec.eos_token_id in outputs[:-1] or (finish == "MAX_NEW_TOKENS" and len(outputs) != 8)
            or any(step.kv.layers for step in a)):
        raise EvidenceError("A anchor sequence, terminal or KV claims differ from a complete legacy history")
    _check_forced_path(spec, "B", b_steps, a)
    _check_forced_path(spec, "C", c_steps, a)
    axes = {name: _CompatibilityAxis() for name in ("a_to_b", "a_to_c")}
    captured = min(2, len(a))
    sampling = SamplingSpec(actual_seed=7)
    state = SamplingState.for_request(case_id, sampling)
    for index, (anchor, b, c) in enumerate(zip(a, b_steps, c_steps, strict=True)):
        if index == 1:
            _check_forced_prefix(spec, c_steps[0].kv, c.kv)
        reference, state, _ = _replay_step(spec, sampling, state, anchor, "A")
        _StepOps(spec, case_id, b, c, "A", reference, load, axes).verify(captured=index < captured)
    status = "fail" if any(axis.failures for axis in axes.values()) else "pass"
    result: dict[str, object] = {
        "scope": "real-case-a-history-compatibility-only", "protocol_sha256": PROTOCOL_SHA256, "case_id": case_id,
        "model_spec_id": spec.spec_id, "runtime_dtype": spec.runtime_dtype,
        "steps": len(a), "captured_steps": captured,
        "aligned_positions": sum(step.kv.query_tokens for step in c_steps),
        "per_op_aligned_positions": sum(step.kv.query_tokens for step in c_steps[:captured]),
        "status": status, "legacy_elementwise_compatibility": status,
        "hard_failure": any(axis.hard_failure for axis in axes.values()),
        **{name: {**asdict(axis), "status": "fail" if axis.failures else "pass"} for name, axis in axes.items()},
    }
    result["verification_digest"] = sha256_json(result)
    return result
