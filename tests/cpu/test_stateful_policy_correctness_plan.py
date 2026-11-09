"""Check real-input geometry and synthetic pilot timings without running a model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from illm.canonical import canonical_json_bytes, sha256_json
from illm.policy_inputs import APPROVED_INPUT_BYTES_SHA256, GREEDY_SAMPLING_DIGEST, INPUT_MANIFEST_DIGEST, REAL_SUITE_DIGEST
from illm.stateful_policy_correctness_plan import build_policy_correctness_plan, check_correctness_pilot_timing
from illm.stateful_policy_gate_contract import CANDIDATE_POLICY_DIGESTS, INPUT_PATH, LEGACY_POLICY_DIGESTS, PROTOCOL_SHA256


_INPUTS = Path(__file__).resolve().parents[2] / INPUT_PATH
_CASE_DIGEST = "6c3bd508f7ad9c6ab64eda8a824625e858e56955c4793aff111b926899817995"
_SOURCE = {"project_root_digest": "a" * 64, "bootstrap_digest": "b" * 64, "base_lock_digest": "c" * 64}
_ENVIRONMENT = "d" * 64
_PATH_FIELDS = ("runtime_dtype", "path_id", "policy_digest", "model_profile_sha256", "model_spec_id", "weight_manifest_digest")
_AUTHORITIES = {
    "bf16": (
        "1b2b81c473eb0ce75e2a079d2623ffb24977ae38f6e20180130ae4e8d2627aea",
        "5a7536aa81d022f97f0444b8dc62db0a01ee728210b53d0dd8c01d825a8fef2d",
        "28455d81be101e09a14e715c2cd00cc0ba0d896d49d621e33e758e4412ec1788",
    ),
    "fp16": (
        "e9ab221cec9572db8e581d30cdbfe6cdddc109e13e93e91f742aa3c73ec3b7aa",
        "9c59b7f10476a4c1999e18c4a00bb3c39b8fcb1d26eacf85633e7856deef95e5",
        "6c03078d12caf75d2e77fc8bf3899a970886b7d45e9cd6f0f00d0601e522e8c9",
    ),
}


def _volume(rows: int, pairs: int) -> dict[str, int]:
    return {"token_rows": rows, "legal_attention_pairs": pairs}


def _timing() -> dict[str, Any]:
    plan = build_policy_correctness_plan(_INPUTS)
    case = plan["pilot_case"]
    paths = []
    for index, path in enumerate(plan["paths"]):
        dtype_index = index // 4
        first = 101 + dtype_index
        second = (301 if path["path_id"] == "D-native" else 201) + dtype_index
        steps = [
            {**path["pilot_steps"][0], "step_index": 0, "context_token_ids": [14990], "output_token_id": first,
             "draw_count": 0, "elapsed_ns": 2 + 3 * index},
            {**path["pilot_steps"][1], "step_index": 1, "context_token_ids": [14990, first], "output_token_id": second,
             "draw_count": 0, "elapsed_ns": 3},
        ]
        paths.append({**{key: path[key] for key in _PATH_FIELDS}, "execution_id": f"run-{index}",
                      "output_selection": "natural-greedy", "hard_gate_result": "pass", "fence_status": "complete",
                      "resources_released": True, "stop_reason": "pilot_limit", "steps": steps})
    return {
        "schema_version": 1, "report_kind": "illm-v02-policy-correctness-pilot-timing-input-v1",
        "protocol_sha256": PROTOCOL_SHA256, "plan_digest": plan["plan_digest"], "case_id": case["case_id"],
        "input_digest": case["input_digest"], "sampling_spec_digest": case["sampling_spec_digest"],
        "source_identity": dict(_SOURCE), "environment_manifest_digest": _ENVIRONMENT,
        "runtime_profile_id": "py312-linux-x86_64-cu126", "legacy_elementwise_compatibility": "fail", "paths": paths,
    }


def _check(timing: object) -> dict[str, Any]:
    return check_correctness_pilot_timing(_INPUTS, timing, expected_source_identity=_SOURCE,
                                          expected_environment_manifest_digest=_ENVIRONMENT)


def test_approved_manifest_fixes_both_dtype_path_geometry_and_work_maxima() -> None:
    plan = build_policy_correctness_plan(_INPUTS)
    assert plan["protocol_sha256"] == PROTOCOL_SHA256
    assert plan["input_bytes_sha256"] == APPROVED_INPUT_BYTES_SHA256
    assert plan["input_manifest_digest"] == INPUT_MANIFEST_DIGEST
    assert plan["real_suite_digest"] == REAL_SUITE_DIGEST
    assert plan["plan_digest"] == sha256_json({key: value for key, value in plan.items() if key != "plan_digest"})
    assert plan["pilot_case"] == {
        "case_id": "fixed-greedy-00", "input_token_ids": [14990], "input_digest": _CASE_DIGEST,
        "sampling_spec_digest": GREEDY_SAMPLING_DIGEST, "max_new_tokens": 8,
    }
    paths = plan["paths"]
    assert [(path["runtime_dtype"], path["path_id"]) for path in paths] == [
        (dtype, role) for dtype in ("bf16", "fp16") for role in ("A", "B", "C", "D-native")
    ]
    for path in paths:
        dtype, role = path["runtime_dtype"], path["path_id"]
        profile, spec, weights = _AUTHORITIES[dtype]
        assert (path["model_profile_sha256"], path["model_spec_id"], path["weight_manifest_digest"]) == (profile, spec, weights)
        expected_policy = dict(LEGACY_POLICY_DIGESTS)[dtype] if role == "A" else dict(CANDIDATE_POLICY_DIGESTS)[dtype]
        assert path["policy_digest"] == (None if role == "D-native" else expected_policy)
        cached = role == "C"
        assert path["pilot_steps"] == [
            {"query_tokens": 1, "kv_context_tokens": 1 if cached else 0, "legal_attention_pairs": 1},
            {"query_tokens": 1 if cached else 2, "kv_context_tokens": 2 if cached else 0,
             "legal_attention_pairs": 2 if cached else 3},
        ]
        forward = _volume(188, 1001) if cached else _volume(944, 3864)
        assert path["formal_forward_max"] == forward
        assert path["formal_context"] == ("aligned-candidate-history" if role == "D-native" else "own-greedy-history")
        assert path["teacher_force_on_a_max"] == (forward if role in {"B", "C"} else None)
        assert path["per_op_capture_max"] == (_volume(68, 173) if cached else _volume(116, 278))
        assert path["independent_replay_max"] == (_volume(8, 36) if cached else _volume(36, 120))


@pytest.mark.parametrize("mutation", ["reformat-only", "repin-edited-case"])
def test_input_authority_rejects_changed_raw_bytes_even_when_rehashed(tmp_path: Path, mutation: str) -> None:
    raw = _INPUTS.read_bytes()
    alternative = tmp_path / _INPUTS.name
    if mutation == "reformat-only":
        alternative.write_bytes(raw + b"\n")
    else:
        manifest = json.loads(raw)
        real = manifest["suites"][0]
        case = real["cases"][0]
        case["input_token_ids"] = [14991]
        case["input_digest"] = sha256_json({"schema_version": 1, "input_token_ids": [14991]})
        real["suite_digest"] = sha256_json({key: value for key, value in real.items() if key != "suite_digest"})
        manifest["manifest_digest"] = sha256_json({key: value for key, value in manifest.items() if key != "manifest_digest"})
        alternative.write_bytes(canonical_json_bytes(manifest) + b"\n")
    with pytest.raises(ValueError):
        build_policy_correctness_plan(alternative)


def test_forecast_rounds_after_doubling_keeps_legacy_failure_and_does_not_fill_total() -> None:
    forecast = _check(_timing())
    assert forecast["scope"] == "correctness-pilot-timing-only"
    assert forecast["legacy_elementwise_compatibility"] == "fail"
    assert forecast["gpu_authorized"] is False
    assert forecast["observed_forward_subtotal_ns"] == 124
    assert forecast["conditional_formal_forward_total_ns"] == 196_570
    assert forecast["conditional_teacher_force_forward_ns"] == 76_786
    assert forecast["conditional_correctness_total_ns"] is None
    assert forecast["pilot_subtotal_exceeds_cap"] is False
    assert forecast["forecast_digest"] == sha256_json({key: value for key, value in forecast.items() if key != "forecast_digest"})
    paths = forecast["paths"]
    assert [path["pilot_elapsed_ns"] for path in paths] == [5, 8, 11, 14, 17, 20, 23, 26]
    assert [path["conditional_formal_forward_ns"] for path in paths] == [9660, 15456, 7341, 27048, 32844, 38640, 15349, 50232]
    assert [path["conditional_teacher_force_ns"] for path in paths] == [None, 15456, 7341, None, None, 38640, 15349, None]
    assert [path["conditional_independent_replay_ns"] for path in paths] == [300, 480, 264, 840, 1020, 1200, 552, 1560]


def test_natural_eos_at_output_one_is_allowed_and_native_can_differ() -> None:
    timing = _timing()
    for index in (0, 1, 2, 7):
        path = timing["paths"][index]
        path["steps"][1]["output_token_id"] = 151643
        path["stop_reason"] = "eos"
    timing["legacy_elementwise_compatibility"] = "pass"
    assert _check(timing)["legacy_elementwise_compatibility"] == "pass"


def test_pilot_forward_subtotal_cap_reports_exact_boundary_and_one_nanosecond_over() -> None:
    timing = _timing()
    step = timing["paths"][0]["steps"][0]
    step["elapsed_ns"] += 120_000_000_000 - 124
    exact = _check(timing)
    assert exact["observed_forward_subtotal_ns"] == 120_000_000_000
    assert exact["pilot_subtotal_exceeds_cap"] is False
    step["elapsed_ns"] += 1
    over = _check(timing)
    assert over["observed_forward_subtotal_ns"] == 120_000_000_001
    assert over["pilot_subtotal_exceeds_cap"] is True
    assert over["gpu_authorized"] is False


@pytest.mark.parametrize("mutation", ["missing-path", "reorder", "duplicate-execution-id", "wrong-role-policy",
                                      "wrong-profile", "wrong-spec", "wrong-weight-manifest"])
def test_pilot_requires_all_distinct_ordered_bound_paths(mutation: str) -> None:
    timing = _timing()
    paths = timing["paths"]
    if mutation == "missing-path":
        paths.pop()
    elif mutation == "reorder":
        paths[0], paths[4] = paths[4], paths[0]
    elif mutation == "duplicate-execution-id":
        paths[-1]["execution_id"] = paths[0]["execution_id"]
    else:
        field = {"wrong-role-policy": "policy_digest", "wrong-profile": "model_profile_sha256",
                 "wrong-spec": "model_spec_id", "wrong-weight-manifest": "weight_manifest_digest"}[mutation]
        paths[0][field] = paths[4][field]
    with pytest.raises(ValueError):
        _check(timing)


@pytest.mark.parametrize(("field", "value"), [
    ("schema_version", True), ("report_kind", "illm-v02-single-request-baseline"),
    ("protocol_sha256", "0" * 64), ("plan_digest", "0" * 64), ("case_id", "fixed-greedy-01"),
    ("input_digest", "0" * 64), ("sampling_spec_digest", "0" * 64),
    ("source_identity", {**_SOURCE, "project_root_digest": "0" * 64}),
    ("environment_manifest_digest", "0" * 64), ("runtime_profile_id", "py312-linux-x86_64-cpu"),
    ("legacy_elementwise_compatibility", "incomplete"), ("gpu_authorized", True),
])
def test_pilot_rejects_wrong_envelope_and_external_pins(field: str, value: object) -> None:
    timing = _timing()
    timing[field] = value
    with pytest.raises(ValueError):
        _check(timing)


@pytest.mark.parametrize(("field", "value"), [
    ("output_selection", "teacher-forced"), ("hard_gate_result", "fail"), ("fence_status", "unknown"),
    ("resources_released", False), ("resources_released", 1), ("stop_reason", "eos"),
])
def test_rejects_forcing_hard_gate_failure_or_unproven_safe_cleanup(field: str, value: object) -> None:
    timing = _timing()
    timing["paths"][1][field] = value
    with pytest.raises(ValueError):
        _check(timing)


def test_eos_on_output_zero_cannot_be_followed_by_a_synthetic_step() -> None:
    timing = _timing()
    for path in timing["paths"][:4]:
        path["steps"][0]["output_token_id"] = 151643
        path["steps"][1]["context_token_ids"] = [14990, 151643]
    with pytest.raises(ValueError):
        _check(timing)


@pytest.mark.parametrize("mutation", ["native-step-zero-drift", "candidate-step-one-drift", "wrong-committed-history"])
def test_pilot_token_and_history_alignment(mutation: str) -> None:
    timing = _timing()
    if mutation == "native-step-zero-drift":
        timing["paths"][3]["steps"][0]["output_token_id"] = 777
        timing["paths"][3]["steps"][1]["context_token_ids"] = [14990, 777]
    elif mutation == "candidate-step-one-drift":
        timing["paths"][2]["steps"][1]["output_token_id"] = 777
    else:
        timing["paths"][2]["steps"][1]["context_token_ids"] = [14990, 777]
    with pytest.raises(ValueError):
        _check(timing)


@pytest.mark.parametrize(("field", "value"), [
    ("query_tokens", True), ("kv_context_tokens", 0), ("legal_attention_pairs", 3),
    ("step_index", True), ("output_token_id", -1), ("output_token_id", 151936),
    ("draw_count", False), ("draw_count", 1), ("elapsed_ns", True), ("elapsed_ns", 0),
    ("elapsed_ns", 1 << 63),
])
def test_pilot_step_types_ranges_and_geometry_are_exact(field: str, value: object) -> None:
    timing = _timing()
    timing["paths"][2]["steps"][1][field] = value
    with pytest.raises(ValueError):
        _check(timing)
