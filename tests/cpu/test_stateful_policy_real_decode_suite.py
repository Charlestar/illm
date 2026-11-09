"""Check that the real fixed-20 golden comparison is fed by role-specific raw replay."""

from __future__ import annotations

import struct
from dataclasses import replace
from typing import Any

import pytest

from illm import stateful_policy_real_golden as real_golden
from illm.canonical import sha256_bytes, sha256_json
from illm.model.spec import SupportedModelSpec
from illm.numerical_policy import candidate_policy, legacy_policy
from illm.policy_cpu_numerical_contract import NumericalEvidenceError
from illm.policy_inputs import GREEDY_SAMPLING_DIGEST
from illm.policy_tensor_evidence import EvidenceError, EvidenceTensor
from illm.sampling import SamplingSpec, SamplingState
from illm.stateful_policy_decode_evidence import DecodePathEvidence, DecodeStepEvidence, verify_policy_decode_path
from illm.stateful_policy_gate_contract import PROTOCOL_SHA256, REAL_POLICY_MODEL_AUTHORITIES
from illm.stateful_policy_kv_evidence import KVStepEvidence
from illm.stateful_policy_real_golden import RealDecodeCaseEvidence, verify_policy_real_decode_suite
from test_stateful_policy_attention_evidence import _load_spec
from test_stateful_policy_real_golden import _INPUT, _RELEASE


_ROLES = ("A", "B", "C")


@pytest.fixture(scope="module")
def golden_cases() -> dict[str, list[dict[str, Any]]]:
    authority = real_golden.load_policy_real_golden(_INPUT, _RELEASE)
    return {dtype: profile["cases"] for dtype, profile in authority["cases_by_dtype"].items()}


def _cases(approved: list[dict[str, Any]]) -> list[RealDecodeCaseEvidence]:
    return [RealDecodeCaseEvidence(
        case["case_id"],
        {role: DecodePathEvidence((), tuple(case["output_token_ids"]), case["finish_reason"]) for role in _ROLES},
    ) for case in approved]


def _mock_replay(
    monkeypatch: pytest.MonkeyPatch, *, real_case: str | None = None,
) -> list[tuple[SupportedModelSpec, dict[str, Any], dict[str, object]]]:
    calls: list[tuple[SupportedModelSpec, dict[str, Any], dict[str, object]]] = []

    def replay(spec: SupportedModelSpec, **kwargs: Any) -> dict[str, object]:
        if kwargs["case_id"] == real_case:
            result = verify_policy_decode_path(spec, **kwargs)
        else:
            path = kwargs["path"]
            result = {"output_token_ids": list(path.output_token_ids), "finish_reason": path.finish_reason}
            result["verification_digest"] = sha256_json({
                "case_id": kwargs["case_id"], "path_id": kwargs["path_id"], **result,
            })
        calls.append((spec, kwargs, result))
        return result

    monkeypatch.setattr(real_golden, "verify_policy_decode_path", replay)
    return calls


@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
def test_replays_all_sixty_paths_with_exact_frozen_request_geometry(
    monkeypatch: pytest.MonkeyPatch, golden_cases: dict[str, list[dict[str, Any]]], dtype: str,
) -> None:
    approved = golden_cases[dtype]
    cases = _cases(approved)
    spec = _load_spec(dtype)
    weight_digest = REAL_POLICY_MODEL_AUTHORITIES[dtype][1]
    calls = _mock_replay(monkeypatch)

    report = verify_policy_real_decode_suite(_INPUT, _RELEASE, spec=spec, weight_manifest_digest=weight_digest, cases=iter(cases))

    assert report["scope"] == "real-fixed20-raw-sequence-evidence-only"
    assert report["status"] == "pass" and report["hard_failure"] is False
    assert report["runtime_dtype"] == dtype and report["model_spec_id"] == spec.spec_id
    assert report["weight_manifest_digest"] == weight_digest and report["protocol_sha256"] == PROTOCOL_SHA256
    assert report["gpu_authorized"] is False
    comparison = report["sequence_comparison"]
    assert comparison["scope"] == "real-fixed20-sequence-comparison-only"
    assert comparison["comparisons"] == len(calls) == 60 and comparison["failures"] == 0
    for index, (actual_spec, request, _) in enumerate(calls):
        case_index, role_index = divmod(index, len(_ROLES))
        case, expected = cases[case_index], approved[case_index]
        role = _ROLES[role_index]
        assert actual_spec is spec and request["path"] is case.paths[role]
        assert request["case_id"] == expected["case_id"] and request["path_id"] == role
        assert request["input_token_ids"] == tuple(expected["input_token_ids"])
        assert request["max_new_tokens"] == 8 and request["capacity_tokens"] == 512
        sampling = request["sampling_spec"]
        assert sampling.mode == "greedy" and sampling.actual_seed == 7
        assert sampling.digest == expected["sampling_spec_digest"] == GREEDY_SAMPLING_DIGEST

    assert report["path_verification_digests"] == [
        {"case_id": case.case_id, "paths": {
            role: calls[index * len(_ROLES) + offset][2]["verification_digest"]
            for offset, role in enumerate(_ROLES)
        }}
        for index, case in enumerate(cases)
    ]
    assert report["verification_digest"] == sha256_json({
        key: value for key, value in report.items() if key != "verification_digest"
    })


def test_last_case_drift_in_a_replayed_sequence_is_a_hard_failure(
    monkeypatch: pytest.MonkeyPatch, golden_cases: dict[str, list[dict[str, Any]]],
) -> None:
    cases = _cases(golden_cases["bf16"])
    last = cases[-1]
    original = last.paths["A"]
    changed_token = 1 if original.output_token_ids[-1] == 0 else 0
    changed = replace(original, output_token_ids=(*original.output_token_ids[:-1], changed_token))
    cases[-1] = replace(last, paths={**last.paths, "A": changed})
    calls = _mock_replay(monkeypatch)

    report = verify_policy_real_decode_suite(
        _INPUT, _RELEASE, spec=_load_spec("bf16"), weight_manifest_digest=REAL_POLICY_MODEL_AUTHORITIES["bf16"][1], cases=cases,
    )

    assert len(calls) == 60
    assert report["status"] == "fail" and report["hard_failure"] is True
    comparison = report["sequence_comparison"]
    assert comparison["comparisons"] == 60 and comparison["failures"] == 1
    failure = comparison["first_failure"]
    assert (failure["case_id"], failure["path_id"], failure["first_token_difference"]) == (last.case_id, "A", 7)
    assert failure["actual_token_ids"] == list(changed.output_token_ids)
    assert report["path_verification_digests"][-1]["paths"]["A"] == calls[-3][2]["verification_digest"]


@pytest.mark.parametrize("fault", ["missing", "extra", "reordered", "repeated", "missing-path", "extra-path", "weight", "spec"])
def test_rejects_unapproved_case_role_or_model_inventory(
    monkeypatch: pytest.MonkeyPatch, golden_cases: dict[str, list[dict[str, Any]]], fault: str,
) -> None:
    spec = _load_spec("bf16")
    weight_digest = REAL_POLICY_MODEL_AUTHORITIES["bf16"][1]
    cases = _cases(golden_cases["bf16"])
    if fault == "missing":
        cases.pop()
    elif fault == "extra":
        cases.append(replace(cases[-1], case_id="fixed-greedy-20"))
    elif fault == "reordered":
        cases[0], cases[1] = cases[1], cases[0]
    elif fault == "repeated":
        cases[1] = cases[0]
    elif fault == "missing-path":
        cases[0] = replace(cases[0], paths={role: cases[0].paths[role] for role in ("B", "C")})
    elif fault == "extra-path":
        cases[0] = replace(cases[0], paths={**cases[0].paths, "D-native": cases[0].paths["A"]})
    elif fault == "weight":
        weight_digest = REAL_POLICY_MODEL_AUTHORITIES["fp16"][1]
    else:
        spec = replace(spec, eos_token_id=spec.eos_token_id - 1)
    calls = _mock_replay(monkeypatch)

    with pytest.raises(NumericalEvidenceError):
        verify_policy_real_decode_suite(_INPUT, _RELEASE, spec=spec, weight_manifest_digest=weight_digest, cases=iter(cases))

    if fault in {"reordered", "missing-path", "extra-path", "weight", "spec"}:
        assert calls == []


def test_fp16_first_case_replays_native_eos_before_golden_comparison(
    monkeypatch: pytest.MonkeyPatch, golden_cases: dict[str, list[dict[str, Any]]],
) -> None:
    spec = _load_spec("fp16")
    approved = golden_cases["fp16"]
    cases = _cases(approved)
    case_id = cases[0].case_id
    prompt = tuple(approved[0]["input_token_ids"])
    assert prompt == (14990,)
    raw = bytearray(2 * spec.vocab_size)
    struct.pack_into("<e", raw, 2 * spec.eos_token_id, 1.0)
    values = [0.0] * spec.vocab_size
    values[spec.eos_token_id] = 1.0
    encoded = bytes(raw)
    tensor = EvidenceTensor("fp16", (1, 1, spec.vocab_size), tuple(values), sha256_bytes(encoded), encoded)
    initial = SamplingState.for_request(case_id, SamplingSpec(actual_seed=7))
    committed = replace(initial, next_output_position=1)

    def load_logits() -> EvidenceTensor:
        return tensor

    paths = {}
    for role in _ROLES:
        policy = legacy_policy("fp16") if role == "A" else candidate_policy("fp16")
        cached = role == "C"
        kv = KVStepEvidence(0, prompt, spec.eos_token_id, 1, 0, int(cached), True if cached else None, policy.digest, (0,))
        step = DecodeStepEvidence(kv, load_logits, {"digest": initial.digest, "value": initial.to_dict()},
                                  {"digest": committed.digest, "value": committed.to_dict()})
        paths[role] = DecodePathEvidence((step,), (spec.eos_token_id,), "EOS")
    cases[0] = RealDecodeCaseEvidence(case_id, paths)
    calls = _mock_replay(monkeypatch, real_case=case_id)

    report = verify_policy_real_decode_suite(
        _INPUT, _RELEASE, spec=spec, weight_manifest_digest=REAL_POLICY_MODEL_AUTHORITIES["fp16"][1], cases=cases,
    )

    assert report["status"] == "fail" and report["hard_failure"] is True
    comparison = report["sequence_comparison"]
    assert comparison["comparisons"] == len(calls) == 60 and comparison["failures"] == 3
    assert comparison["first_failure"]["actual_finish_reason"] == "EOS"
    for _, _, replay in calls[:3]:
        assert replay["full_logits_sha256"] == [tensor.raw_sha256]
        assert replay["final_state_digest"] == committed.digest and replay["rng_draws_consumed"] == 0


def test_rejects_a_path_whose_logits_cannot_be_replayed(golden_cases: dict[str, list[dict[str, Any]]]) -> None:
    cases = _cases(golden_cases["bf16"])
    with pytest.raises(EvidenceError, match="A step count"):
        verify_policy_real_decode_suite(
            _INPUT, _RELEASE, spec=_load_spec("bf16"), weight_manifest_digest=REAL_POLICY_MODEL_AUTHORITIES["bf16"][1], cases=cases,
        )
