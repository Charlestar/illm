"""Replay native logits and compare aligned candidate and oracle rows offline."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
import math

from illm.canonical import canonical_json_bytes, sha256_json
from illm.model.spec import SupportedModelSpec
from illm.numerical_contracts import TensorTolerance, tensor_tolerances
from illm.numerical_policy import candidate_policy, legacy_policy
from illm.policy_inputs import GREEDY_SAMPLING_DIGEST, SAMPLE_SAMPLING_DIGEST
from illm.policy_tensor_evidence import EvidenceError, EvidenceTensor, compare_evidence, slice_position
from illm.sampling import SamplingError, SamplingSpec, SamplingState, commit_sample, prepare_sample
from illm.stateful_policy_gate_contract import PROTOCOL_SHA256
from illm.stateful_policy_kv_evidence import (
    KVStepEvidence, validate_policy_request_geometry, validate_policy_step_geometry, verify_policy_kv_sequence,
)


@dataclass(frozen=True, slots=True)
class DecodeStepEvidence:
    """A normalized step with a loader for its checked full logits record."""

    kv: KVStepEvidence
    load_logits: Callable[[], EvidenceTensor]
    state_before: Mapping[str, object]
    state_after: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class DecodePathEvidence:
    steps: tuple[DecodeStepEvidence, ...]
    output_token_ids: tuple[int, ...]
    finish_reason: str


@dataclass(frozen=True, slots=True)
class NativeOracleLogitsStep:
    """Two separately captured full-context logits records on the same input."""

    step_index: int
    context_token_ids: tuple[int, ...]
    query_positions: tuple[int, ...]
    load_ordinary_logits: Callable[[], EvidenceTensor]
    load_adapter_logits: Callable[[], EvidenceTensor]


@dataclass(slots=True)
class _LogitChecks:
    comparisons: int = 0
    failures: int = 0
    bitwise_mismatches: int = 0
    first_failure: dict[str, object] | None = None

    def observe(
        self, expected: EvidenceTensor, actual: EvidenceTensor, *, step: int, position: int | None,
        tolerance: TensorTolerance, require_bitwise: bool = False,
    ) -> None:
        self.comparisons += 1
        if expected.raw == actual.raw:
            return
        self.bitwise_mismatches += 1
        metrics = compare_evidence(expected, actual, atol=tolerance.atol, rtol=tolerance.rtol)
        if metrics["status"] != "pass" or require_bitwise:
            self.failures += 1
            if self.first_failure is None:
                self.first_failure = {"step": step, "position": position, "comparison": metrics}
                if require_bitwise and metrics["status"] == "pass":
                    self.first_failure["reason"] = "raw_bytes_differ"


_ORACLE_EXACT = TensorTolerance(0.0, 0.0, "ordinary-adapter-exact")


@dataclass(slots=True)
class _NativeOracleChecks:
    ordinary_to_adapter: _LogitChecks = field(default_factory=_LogitChecks)
    d_to_b: _LogitChecks = field(default_factory=_LogitChecks)
    d_to_c: _LogitChecks = field(default_factory=_LogitChecks)
    ordinary_pins: list[str] = field(default_factory=list)
    adapter_pins: list[str] = field(default_factory=list)

    def read(
        self, spec: SupportedModelSpec, evidence: NativeOracleLogitsStep, *, index: int, context: tuple[int, ...],
    ) -> EvidenceTensor:
        if (type(evidence) is not NativeOracleLogitsStep or type(evidence.step_index) is not int or evidence.step_index != index
                or type(evidence.context_token_ids) is not tuple or any(type(token) is not int for token in evidence.context_token_ids)
                or evidence.context_token_ids != context):
            raise EvidenceError("D-native step index or input history differs from B/C")
        if (type(evidence.query_positions) is not tuple or any(type(position) is not int for position in evidence.query_positions)
                or evidence.query_positions != tuple(range(len(context)))):
            raise EvidenceError("D-native query positions must cover the complete absolute input")
        ordinary = _load_logits(spec, evidence.load_ordinary_logits, len(context), f"D-native ordinary step {index}")
        adapter = _load_logits(spec, evidence.load_adapter_logits, len(context), f"D-native adapter step {index}")
        self.ordinary_pins.append(ordinary.raw_sha256)
        self.adapter_pins.append(adapter.raw_sha256)
        self.ordinary_to_adapter.observe(ordinary, adapter, step=index, position=None,
                                         tolerance=_ORACLE_EXACT, require_bitwise=spec.runtime_dtype == "fp32")
        return ordinary


def _validate_sampling_spec(spec: SupportedModelSpec, sampling: SamplingSpec) -> None:
    if type(sampling) is not SamplingSpec or (
        sampling.digest != GREEDY_SAMPLING_DIGEST
        and (spec.runtime_dtype != "fp32" or sampling.digest != SAMPLE_SAMPLING_DIGEST)
    ):
        raise EvidenceError("sampling spec differs from the approved profile")


def _validate_path(path: DecodePathEvidence) -> None:
    if type(path) is not DecodePathEvidence or type(path.steps) is not tuple or any(
        type(step) is not DecodeStepEvidence for step in path.steps
    ):
        raise EvidenceError("expected a normalized decode path and steps")


def _check_finish(
    spec: SupportedModelSpec, output: list[int], maximum: int, path: DecodePathEvidence, role: str,
) -> str:
    finish = "EOS" if output[-1] == spec.eos_token_id else "MAX_NEW_TOKENS"
    if finish == "MAX_NEW_TOKENS" and len(output) != maximum:
        raise EvidenceError(f"{role} stopped before EOS or the output limit")
    if (type(path.output_token_ids) is not tuple or any(type(token) is not int for token in path.output_token_ids)
            or path.output_token_ids != tuple(output) or type(path.finish_reason) is not str
            or path.finish_reason != finish):
        raise EvidenceError(f"{role} output token list or finish reason differs from replay")
    return finish


def _check_state(claimed: Mapping[str, object], state: SamplingState, label: str) -> None:
    expected = {"digest": state.digest, "value": state.to_dict()}
    try:
        matches = isinstance(claimed, Mapping) and canonical_json_bytes(dict(claimed)) == canonical_json_bytes(expected)
    except (TypeError, ValueError, RecursionError) as exc:
        raise EvidenceError(f"{label} sampling state is not canonical JSON") from exc
    if not matches:
        raise EvidenceError(f"{label} sampling state differs from replay")


def _load_logits(
    spec: SupportedModelSpec, load: Callable[[], EvidenceTensor], query_tokens: int, label: str,
) -> EvidenceTensor:
    if not callable(load):
        raise EvidenceError(f"{label} has no logits loader")
    tensor = load()
    if (type(tensor) is not EvidenceTensor or tensor.dtype != spec.runtime_dtype
            or tensor.shape != (1, query_tokens, spec.vocab_size)):
        raise EvidenceError(f"{label} full logits shape or storage dtype differs")
    if any(not math.isfinite(value) for value in tensor.values):
        raise EvidenceError(f"{label} full logits contain a non-finite value")
    return tensor


def _replay_step(
    spec: SupportedModelSpec, sampling: SamplingSpec, state: SamplingState, step: DecodeStepEvidence, role: str,
) -> tuple[EvidenceTensor, SamplingState, int]:
    label = f"{role} step {step.kv.step_index}"
    _check_state(step.state_before, state, f"{label} before")
    tensor = _load_logits(spec, step.load_logits, step.kv.query_tokens, label)
    row = tensor.values[-spec.vocab_size:]
    try:
        decision = prepare_sample(row, sampling, state)
        committed = commit_sample(state, decision, spec=sampling, logits=row)
    except SamplingError as exc:
        raise EvidenceError(f"{label} sampling replay failed") from exc
    if decision.token_id != step.kv.output_token_id:
        raise EvidenceError(f"{label} replayed token differs from the committed token")
    _check_state(step.state_after, committed, f"{label} after")
    return tensor, committed, decision.token_id


def verify_policy_decode_path(
    spec: SupportedModelSpec, *, case_id: str, input_token_ids: tuple[int, ...], max_new_tokens: int,
    capacity_tokens: int, sampling_spec: SamplingSpec, path_id: str, path: DecodePathEvidence,
) -> dict[str, object]:
    """Recompute one path's entire free-running history from its checked logits."""
    if path_id not in ("A", "B", "C"):
        raise EvidenceError("free-running decode evidence requires an A, B or C path")
    _validate_sampling_spec(spec, sampling_spec)
    _validate_path(path)
    validate_policy_request_geometry(spec, case_id=case_id, input_token_ids=input_token_ids,
                                     max_new_tokens=max_new_tokens, capacity_tokens=capacity_tokens)
    if not 1 <= len(path.steps) <= max_new_tokens:
        raise EvidenceError(f"{path_id} step count is outside the output limit")
    policy = legacy_policy(spec.runtime_dtype) if path_id == "A" else candidate_policy(spec.runtime_dtype)
    state = SamplingState.for_request(case_id, sampling_spec)
    output: list[int] = []
    pins: list[str] = []
    for index, step in enumerate(path.steps):
        validate_policy_step_geometry(spec, step.kv, index=index, context=(*input_token_ids, *output),
                                      policy_digest=policy.digest, cached=path_id == "C")
        if path_id == "A" and step.kv.layers:
            raise EvidenceError("A cannot supply candidate KV capture layers")
        tensor, state, token = _replay_step(spec, sampling_spec, state, step, path_id)
        output.append(token)
        pins.append(tensor.raw_sha256)
        del tensor
        if token == spec.eos_token_id and index + 1 != len(path.steps):
            raise EvidenceError(f"{path_id} continued after EOS")
    finish = _check_finish(spec, output, max_new_tokens, path, path_id)
    result: dict[str, object] = {
        "schema_version": 1, "scope": "free-running-logits-evidence-only", "protocol_sha256": PROTOCOL_SHA256,
        "model_spec_id": spec.spec_id, "runtime_dtype": spec.runtime_dtype, "case_id": case_id,
        "input_digest": sha256_json({"schema_version": 1, "input_token_ids": list(input_token_ids)}),
        "path_id": path_id, "policy_digest": policy.digest, "sampling_spec_digest": sampling_spec.digest,
        "max_new_tokens": max_new_tokens, "capacity_tokens": capacity_tokens,
        "output_token_ids": output, "finish_reason": finish, "full_logits_sha256": pins,
        "final_state_digest": state.digest, "rng_draws_consumed": state.rng_draws_consumed,
    }
    result["verification_digest"] = sha256_json(result)
    return result


def verify_policy_decode_sequence(
    spec: SupportedModelSpec, *, case_id: str, input_token_ids: tuple[int, ...], max_new_tokens: int,
    capacity_tokens: int, sampling_spec: SamplingSpec, b_path: DecodePathEvidence, c_path: DecodePathEvidence,
    d_steps: tuple[NativeOracleLogitsStep, ...] | None = None,
) -> dict[str, object]:
    """Recompute B/C sampling and compare D-native when supplied on the same inputs.

    The caller binds both oracle captures to the declared positions, semantic
    tensor IDs and runtime provenance. D-native follows the verified candidate
    input without sampling. Each loader is called once per step.
    """
    _validate_sampling_spec(spec, sampling_spec)
    for path in (b_path, c_path):
        _validate_path(path)

    kv = verify_policy_kv_sequence(
        spec, case_id=case_id, input_token_ids=input_token_ids, max_new_tokens=max_new_tokens,
        capacity_tokens=capacity_tokens, b_steps=tuple(step.kv for step in b_path.steps),
        c_steps=tuple(step.kv for step in c_path.steps),
    )
    if d_steps is not None and (type(d_steps) is not tuple or len(d_steps) != len(b_path.steps)):
        raise EvidenceError("D-native logits must cover the complete candidate sequence")
    b_state = SamplingState.for_request(case_id, sampling_spec)
    c_state = SamplingState.for_request(case_id, sampling_spec)
    b_pins: list[str] = []
    c_pins: list[str] = []
    output: list[int] = []
    aligned = _LogitChecks()
    native = _NativeOracleChecks()
    tolerance, _ = tensor_tolerances(spec.runtime_dtype)
    for index, (b_step, c_step) in enumerate(zip(b_path.steps, c_path.steps, strict=True)):
        b, b_state, _ = _replay_step(spec, sampling_spec, b_state, b_step, "B")
        c, c_state, token = _replay_step(spec, sampling_spec, c_state, c_step, "C")
        output.append(token)
        b_pins.append(b.raw_sha256)
        c_pins.append(c.raw_sha256)
        d = native.read(spec, d_steps[index], index=index, context=b_step.kv.context_token_ids) if d_steps is not None else None
        for position in c_step.kv.query_positions:
            c_position = position - c_step.kv.kv_before
            b_row = slice_position(b, "logits", position)
            c_row = slice_position(c, "logits", c_position)
            aligned.observe(b_row, c_row, step=index, position=position, tolerance=tolerance)
            if d is not None:
                d_row = slice_position(d, "logits", position)
                native.d_to_b.observe(d_row, b_row, step=index, position=position, tolerance=tolerance)
                native.d_to_c.observe(d_row, c_row, step=index, position=position, tolerance=tolerance)
        del b, c, d

    finish = _check_finish(spec, output, max_new_tokens, b_path, "B")
    _check_finish(spec, output, max_new_tokens, c_path, "C")

    failed = kv["hard_failure"] is True or any(
        axis.failures for axis in (aligned, native.ordinary_to_adapter, native.d_to_b, native.d_to_c)
    )
    result: dict[str, object] = {
        "schema_version": 1, "report_kind": "illm-v02-policy-decode-verification-v1", "protocol_sha256": PROTOCOL_SHA256,
        "scope": "b-c-kv-and-sampling-evidence-only", "status": "fail" if failed else "pass", "hard_failure": failed,
        "sampling_spec_digest": sampling_spec.digest, "output_token_ids": output, "finish_reason": finish,
        "path_evidence": {
            role: {"full_logits_sha256": pins, "final_state_digest": state.digest, "rng_draws_consumed": state.rng_draws_consumed}
            for role, pins, state in (("B", b_pins, b_state), ("C", c_pins, c_state))
        },
        "b_to_c_logits": asdict(aligned),
        "kv": kv,
    }
    if d_steps is not None:
        result["scope"] = "b-c-kv-sampling-and-d-native-logits-evidence-only"
        result["native_oracle"] = {
            "context_scope": "aligned-candidate-history", "expected_logits": "ordinary",
            "query_position_scope": "declared-full-context-absolute",
            "adapter_equality": "fp32-archive-bitwise" if spec.runtime_dtype == "fp32" else "native-numeric-exact",
            "ordinary_to_adapter": asdict(native.ordinary_to_adapter),
            "d_to_b_logits": asdict(native.d_to_b), "d_to_c_logits": asdict(native.d_to_c),
            "full_logits_sha256": {"ordinary": native.ordinary_pins, "adapter": native.adapter_pins},
        }
    result["verification_digest"] = sha256_json(result)
    return result
