"""Replay B/C sampling from captured native logits and verify aligned rows offline."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import math

from illm.canonical import canonical_json_bytes, sha256_json
from illm.model.spec import SupportedModelSpec
from illm.numerical_contracts import tensor_tolerances
from illm.policy_inputs import GREEDY_SAMPLING_DIGEST, SAMPLE_SAMPLING_DIGEST
from illm.policy_tensor_evidence import EvidenceError, EvidenceTensor, compare_evidence, slice_position
from illm.sampling import SamplingError, SamplingSpec, SamplingState, commit_sample, prepare_sample
from illm.stateful_policy_gate_contract import PROTOCOL_SHA256
from illm.stateful_policy_kv_evidence import KVStepEvidence, verify_policy_kv_sequence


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


def _check_state(claimed: Mapping[str, object], state: SamplingState, label: str) -> None:
    expected = {"digest": state.digest, "value": state.to_dict()}
    try:
        matches = isinstance(claimed, Mapping) and canonical_json_bytes(dict(claimed)) == canonical_json_bytes(expected)
    except (TypeError, ValueError, RecursionError) as exc:
        raise EvidenceError(f"{label} sampling state is not canonical JSON") from exc
    if not matches:
        raise EvidenceError(f"{label} sampling state differs from replay")


def _replay_step(
    spec: SupportedModelSpec, sampling: SamplingSpec, state: SamplingState, step: DecodeStepEvidence, role: str,
) -> tuple[EvidenceTensor, SamplingState, int]:
    label = f"{role} step {step.kv.step_index}"
    _check_state(step.state_before, state, f"{label} before")
    if not callable(step.load_logits):
        raise EvidenceError(f"{label} has no logits loader")
    tensor = step.load_logits()
    if (type(tensor) is not EvidenceTensor or tensor.dtype != spec.runtime_dtype
            or tensor.shape != (1, step.kv.query_tokens, spec.vocab_size)):
        raise EvidenceError(f"{label} full logits shape or storage dtype differs")
    if any(not math.isfinite(value) for value in tensor.values):
        raise EvidenceError(f"{label} full logits contain a non-finite value")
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


def verify_policy_decode_sequence(
    spec: SupportedModelSpec, *, case_id: str, input_token_ids: tuple[int, ...], max_new_tokens: int,
    capacity_tokens: int, sampling_spec: SamplingSpec, b_path: DecodePathEvidence, c_path: DecodePathEvidence,
) -> dict[str, object]:
    """Recompute supplied B/C steps using the same logical request ID and native dtype.

    The caller binds tensor IDs and case metadata to their archive. Each loader
    is called once so a verifier can discard full-context logits after each step.
    """
    if type(sampling_spec) is not SamplingSpec or (
        sampling_spec.digest != GREEDY_SAMPLING_DIGEST
        and (spec.runtime_dtype != "fp32" or sampling_spec.digest != SAMPLE_SAMPLING_DIGEST)
    ):
        raise EvidenceError("sampling spec differs from the approved profile")
    for path in (b_path, c_path):
        if type(path) is not DecodePathEvidence or type(path.steps) is not tuple or any(
            type(step) is not DecodeStepEvidence for step in path.steps
        ):
            raise EvidenceError("B/C must supply normalized decode paths and steps")

    kv = verify_policy_kv_sequence(
        spec, case_id=case_id, input_token_ids=input_token_ids, max_new_tokens=max_new_tokens,
        capacity_tokens=capacity_tokens, b_steps=tuple(step.kv for step in b_path.steps),
        c_steps=tuple(step.kv for step in c_path.steps),
    )
    b_state = SamplingState.for_request(case_id, sampling_spec)
    c_state = SamplingState.for_request(case_id, sampling_spec)
    b_pins: list[str] = []
    c_pins: list[str] = []
    output: list[int] = []
    comparisons = failures = bitwise_mismatches = 0
    first_failure = None
    tolerance, _ = tensor_tolerances(spec.runtime_dtype)
    for index, (b_step, c_step) in enumerate(zip(b_path.steps, c_path.steps, strict=True)):
        b, b_state, _ = _replay_step(spec, sampling_spec, b_state, b_step, "B")
        c, c_state, token = _replay_step(spec, sampling_spec, c_state, c_step, "C")
        output.append(token)
        b_pins.append(b.raw_sha256)
        c_pins.append(c.raw_sha256)
        for position in c_step.kv.query_positions:
            c_position = position - c_step.kv.kv_before
            expected = slice_position(b, "logits", position)
            actual = slice_position(c, "logits", c_position)
            comparisons += 1
            if expected.raw == actual.raw:
                continue
            bitwise_mismatches += 1
            metrics = compare_evidence(expected, actual, atol=tolerance.atol, rtol=tolerance.rtol)
            if metrics["status"] != "pass":
                failures += 1
                if first_failure is None:
                    first_failure = {"step": index, "position": position, "comparison": metrics}
        del b, c

    finish = "EOS" if output[-1] == spec.eos_token_id else "MAX_NEW_TOKENS"
    for role, path in (("B", b_path), ("C", c_path)):
        if (type(path.output_token_ids) is not tuple or any(type(token) is not int for token in path.output_token_ids)
                or path.output_token_ids != tuple(output) or type(path.finish_reason) is not str
                or path.finish_reason != finish):
            raise EvidenceError(f"{role} output token list or finish reason differs from replay")

    failed = bool(failures) or kv["hard_failure"] is True
    result: dict[str, object] = {
        "schema_version": 1, "report_kind": "illm-v02-policy-decode-verification-v1", "protocol_sha256": PROTOCOL_SHA256,
        "scope": "b-c-kv-and-sampling-evidence-only", "status": "fail" if failed else "pass", "hard_failure": failed,
        "sampling_spec_digest": sampling_spec.digest, "output_token_ids": output, "finish_reason": finish,
        "path_evidence": {
            role: {"full_logits_sha256": pins, "final_state_digest": state.digest, "rng_draws_consumed": state.rng_draws_consumed}
            for role, pins, state in (("B", b_pins, b_state), ("C", c_pins, c_state))
        },
        "b_to_c_logits": {"comparisons": comparisons, "failures": failures, "bitwise_mismatches": bitwise_mismatches,
                          "first_failure": first_failure},
        "kv": kv,
    }
    result["verification_digest"] = sha256_json(result)
    return result
