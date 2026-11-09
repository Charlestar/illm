"""Compare the captured operations of one native V0.2 case offline."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
import math
import re

from illm.canonical import sha256_json
from illm.model.spec import SupportedModelSpec
from illm.numerical_policy import candidate_policy
from illm.policy_tensor_evidence import EvidenceError, EvidenceTensor, _tensor_from_raw, compare_evidence, slice_position
from illm.reference_qualification import _canonical_shape, _op_order
from illm.stateful_policy_attention_evidence import AttentionTrace, GQARouting, verify_attention_gqa
from illm.stateful_policy_decode_evidence import DecodePathEvidence, DecodeStepEvidence, NativeOracleLogitsStep
from illm.stateful_policy_gate_contract import PROTOCOL_SHA256
from illm.stateful_policy_kv_evidence import KVLayerEvidence, KVStepEvidence, validate_policy_step_geometry
from illm.stateful_policy_native_comparison import compare_policy_native_pair


_CASE_ID = re.compile(r"[a-z0-9][a-z0-9._-]{0,127}")
_Load = Callable[[str, str, int, str, int | None, tuple[int, ...]], EvidenceTensor]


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


def _checked(
    spec: SupportedModelSpec, tensor: EvidenceTensor, shape: tuple[int, ...], label: str, *, masked_scores: bool = False,
) -> EvidenceTensor:
    if type(tensor) is not EvidenceTensor or tensor.dtype != spec.runtime_dtype or tensor.shape != shape:
        raise EvidenceError(f"{label} shape or native storage dtype differs")
    if not masked_scores and any(not math.isfinite(value) for value in tensor.values):
        raise EvidenceError(f"{label} contains non-finite values")
    return tensor


def _captured_steps(spec: SupportedModelSpec, path: DecodePathEvidence, role: str) -> tuple[DecodeStepEvidence, ...]:
    if type(path) is not DecodePathEvidence or type(path.steps) is not tuple or not 1 <= len(path.steps) <= 8:
        raise EvidenceError(f"{role} operation capture needs a bounded decode path")
    steps = path.steps[:2]
    if any(type(step) is not DecodeStepEvidence or type(step.kv) is not KVStepEvidence for step in steps):
        raise EvidenceError(f"{role} operation capture needs normalized decode steps")
    context = steps[0].kv.context_token_ids
    if type(context) is not tuple or not 1 <= len(context) <= min(512, spec.max_position_embeddings):
        raise EvidenceError(f"{role} operation capture has invalid prefill context length")
    digest = candidate_policy(spec.runtime_dtype).digest
    for index, step in enumerate(steps):
        if len(context) > min(512, spec.max_position_embeddings):
            raise EvidenceError(f"{role} operation capture has invalid decode context length")
        validate_policy_step_geometry(spec, step.kv, index=index, context=context, policy_digest=digest, cached=role == "C")
        context += (step.kv.output_token_id,)
    return steps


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
        self, spec: SupportedModelSpec, case_id: str, b: DecodeStepEvidence, c: DecodeStepEvidence, d: NativeOracleLogitsStep,
        load: _Load, axes: dict[str, _Axis],
    ) -> None:
        self.spec, self.case_id, self.b, self.c, self.d, self.load, self.axes = spec, case_id, b, c, d, load, axes
        self.index = b.kv.step_index
        self.context = b.kv.context_token_ids

    def _companion(self, role: str, op: str, position: int | None, shape: tuple[int, ...]) -> EvidenceTensor:
        label = f"{role} {self.case_id} step {self.index} {op} position {position}"
        return _checked(self.spec, self.load(role, self.case_id, self.index, op, position, shape), shape, label,
                        masked_scores=op.endswith(".attention_scores"))

    def _native(self, op: str) -> EvidenceTensor:
        return self._companion("D-native", op, None, tuple(_canonical_shape(op, self.spec, len(self.context))))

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

    def _triplet(self, op: str, position: int, b: EvidenceTensor, c: EvidenceTensor, d: EvidenceTensor) -> None:
        kind = "attention_probability" if op.endswith(".attention_probabilities") else "activation"
        for axis, expected_role, actual_role, expected, actual in (
            ("b_to_c", "B", "C", b, c), ("d_to_b", "D-native", "B", d, b), ("d_to_c", "D-native", "C", d, c),
        ):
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
        except EvidenceError as exc:
            raise EvidenceError(f"{role} {self.case_id} step {self.index} {op} position {position}: {exc}") from exc
        return trace

    def _candidate_attention(self, role: str, step: KVStepEvidence, layer: int, position: int) -> AttentionTrace:
        key = _kv_prefix(self.spec, step, layer, position, key=True)
        value = _kv_prefix(self.spec, step, layer, position, key=False)
        return self._attention_trace(role, layer, position, key, value)

    def _attention(self, layer: int, key: EvidenceTensor, value: EvidenceTensor) -> None:
        native = self._attention_trace("D-native", layer, None, key, value)
        positions = self.c.kv.query_positions
        for position in self.b.kv.query_positions:
            b_trace = self._candidate_attention("B", self.b.kv, layer, position)
            if position not in positions:
                continue
            c_trace = self._candidate_attention("C", self.c.kv, layer, position)
            for suffix, b, c, d in zip(("attention_scores", "attention_probabilities"), b_trace.rows(position),
                                        c_trace.rows(position), native.rows(position), strict=True):
                self._triplet(f"layer.{layer}.{suffix}", position, b, c, d)

    def _logits(self) -> tuple[EvidenceTensor, EvidenceTensor, EvidenceTensor]:
        spec = self.spec
        dense_shape = (1, len(self.context), spec.vocab_size)
        d_adapter = _checked(spec, self.d.load_adapter_logits(), dense_shape, "D-native adapter logits")
        d_ordinary = _checked(spec, self.d.load_ordinary_logits(), dense_shape, "D-native ordinary logits")
        axis = self.axes["ordinary_to_adapter"]
        if d_ordinary.raw == d_adapter.raw:
            axis.comparisons += 1
        else:
            axis.observe(compare_evidence(d_ordinary, d_adapter, atol=0.0, rtol=0.0),
                         step=self.index, op="logits", position=None)
        b = _checked(spec, self.b.load_logits(), dense_shape, "B full logits")
        c = _checked(spec, self.c.load_logits(), (1, self.c.kv.query_tokens, spec.vocab_size), "C full logits")
        return b, c, d_ordinary

    def verify(self) -> None:
        spec = self.spec
        for role, step in (("B", self.b.kv), ("C", self.c.kv)):
            _check_layers(spec, step, role)
        b_logits, c_logits, d_logits = self._logits()
        positions = self.c.kv.query_positions
        native_kv: dict[str, EvidenceTensor] = {}
        for op in _op_order(spec.num_layers):
            prefix, _, suffix = op.rpartition(".")
            if suffix == "attention_scores":
                self._attention(int(prefix.split(".")[1]), native_kv.pop("rope_k"), native_kv.pop("v_projection"))
                continue
            if suffix == "attention_probabilities":
                continue
            native = d_logits if op == "logits" else self._native(op)
            if suffix in {"rope_k", "v_projection"}:
                native_kv[suffix] = native
            shape = (1, native.shape[-1]) if len(native.shape) == 3 else (1, native.shape[1], 1, native.shape[-1])
            for position in self.b.kv.query_positions:
                b = self._row("B", self.b.kv, b_logits, op, position, shape)
                if position in positions:
                    c = self._row("C", self.c.kv, c_logits, op, position, shape)
                    self._triplet(op, position, b, c, slice_position(native, op, position))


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
        _StepOps(spec, case_id, b[index], c[index], d, load, axes).verify()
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
