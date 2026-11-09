"""Synthetic timing records test the frozen matrix and integer arithmetic."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from illm.canonical import canonical_json_bytes, sha256_bytes, sha256_json
from illm.stateful_benchmark import EXPECTED_SUITE_DIGESTS, REAL_MATERIALIZED_INPUT_DIGESTS, REAL_PROFILE_AUTHORITIES
from illm.stateful_policy_benchmark_plan import (
    FORMAL_BENCHMARK,
    TIMING_INPUT_KIND,
    TUNING_COST_PROBE,
    build_policy_benchmark_plan,
    check_policy_benchmark_timing,
    main,
)
from illm.stateful_policy_gate_contract import CANDIDATE_POLICY_DIGESTS, PROTOCOL_SHA256


_GROUP_ORDER = ("none-request", "none-off", "contiguous-request", "contiguous-off")
_PLAN_FIELDS = {"stage", "groups", "request_count", "initialization_count", "token_rows", "protocol_sha256", "plan_digest"}
_GROUP_IDENTITIES = {
    "runtime_dtype", "suite", "group_id", "policy_digest", "model_profile_sha256", "workload_digest", "input_digest", "case_id",
}
_GROUP_FIELDS = _GROUP_IDENTITIES | {"request_slots", "query_tokens", "kv_context_tokens"}
_TIMING_RESULT_FIELDS = {
    "scope", "stage", "request_count", "initialization_count", "token_rows", "plan_digest", "observed_subtotal_ns",
    "timing_input_digest", "conditional_formal_benchmark_ns", "pilot_subtotal_exceeds_cap", "gpu_authorized",
}


def _timing(stage: str) -> dict[str, Any]:
    groups: list[dict[str, Any]] = []
    for index, planned in enumerate(build_policy_benchmark_plan(stage)["groups"]):
        group = {key: planned[key] for key in _GROUP_IDENTITIES}
        output_digest = sha256_bytes(f"{planned['runtime_dtype']}/{planned['suite']}".encode())
        requests = []
        for slot in planned["request_slots"]:
            phase, iteration = slot["phase"], slot["iteration"]
            slow_phase = "warmup" if index % 2 == 0 else "measured"
            requests.append({
                **slot, "request_id": f"request-{index}-{phase}-{iteration}",
                "elapsed_ns": 101 + 7 * index + 3 * iteration + (17 if phase == slow_phase else 0),
                "prompt_tokens": 256, "output_tokens": 64, "stop_reason": "length", "draw_count": 0,
                "query_tokens": list(planned["query_tokens"]), "kv_context_tokens": list(planned["kv_context_tokens"]),
                "output_tokens_sha256": output_digest, "resources_released": True,
            })
        groups.append({**group, "initialization_id": f"init-{index}", "initialization_ns": 70 + 11 * index,
                       "requests": requests})
    return {"schema_version": 1, "report_kind": TIMING_INPUT_KIND, "stage": stage,
            "protocol_sha256": PROTOCOL_SHA256, "groups": groups}


@pytest.mark.parametrize(
    ("stage", "suites", "warmups", "reps", "requests", "initializations", "rows"),
    [
        (TUNING_COST_PROBE, ("tuning",), 1, 1, 16, 8, 149_752),
        (FORMAL_BENCHMARK, ("tuning", "heldout"), 3, 7, 160, 16, 1_497_520),
    ],
)
def test_plan_has_exact_frozen_schedule_and_authorities(
    stage: str, suites: tuple[str, ...], warmups: int, reps: int, requests: int, initializations: int, rows: int,
) -> None:
    plan = build_policy_benchmark_plan(stage)
    assert set(plan) == _PLAN_FIELDS
    assert plan["stage"] == stage
    assert plan["protocol_sha256"] == PROTOCOL_SHA256
    assert plan["request_count"] == requests
    assert plan["initialization_count"] == initializations
    assert plan["token_rows"] == rows
    assert plan["plan_digest"] == sha256_json({key: value for key, value in plan.items() if key != "plan_digest"})
    assert build_policy_benchmark_plan(stage) == plan

    groups = plan["groups"]
    assert [(group["runtime_dtype"], group["suite"], group["group_id"]) for group in groups] == [
        (dtype, suite, group_id) for dtype in ("bf16", "fp16") for suite in suites for group_id in _GROUP_ORDER
    ]
    expected_slots = [{"phase": phase, "iteration": index}
                      for phase, count in (("warmup", warmups), ("measured", reps)) for index in range(count)]
    expected_profiles = {profile["runtime_dtype"]: profile["profile_sha256"] for profile in REAL_PROFILE_AUTHORITIES.values()}
    for group in groups:
        assert set(group) == _GROUP_FIELDS
        dtype, suite = group["runtime_dtype"], group["suite"]
        assert group["policy_digest"] == dict(CANDIDATE_POLICY_DIGESTS)[dtype]
        assert group["model_profile_sha256"] == expected_profiles[dtype]
        assert group["workload_digest"] == EXPECTED_SUITE_DIGESTS[suite]
        assert group["input_digest"] == REAL_MATERIALIZED_INPUT_DIGESTS[suite]
        assert group["case_id"] == f"real-{suite}-256x64-v1"
        assert group["request_slots"] == expected_slots
        if group["group_id"].startswith("none-"):
            assert group["query_tokens"] == list(range(256, 320))
            assert group["kv_context_tokens"] == [0] * 64
        else:
            assert group["query_tokens"] == [256, *([1] * 63)]
            assert group["kv_context_tokens"] == list(range(256, 320))


def test_rejects_unregistered_stage() -> None:
    with pytest.raises(ValueError):
        build_policy_benchmark_plan("legacy-benchmark")


def test_probe_uses_maximum_of_both_request_phases_and_all_initializations() -> None:
    timing = _timing(TUNING_COST_PROBE)
    result = check_policy_benchmark_timing(timing)
    assert set(result) == _TIMING_RESULT_FIELDS
    assert result == {
        "scope": "benchmark-timing-only", "stage": TUNING_COST_PROBE,
        "request_count": 16, "initialization_count": 8, "token_rows": 149_752,
        "plan_digest": build_policy_benchmark_plan(TUNING_COST_PROBE)["plan_digest"],
        "observed_subtotal_ns": 3_012,
        "timing_input_digest": sha256_json(timing),
        # Per-group maxima 118..167 (step 7), each projected to 20 requests.
        # All 16 formal initializations use 2 * 147, the global init maximum.
        "conditional_formal_benchmark_ns": 50_304,
        "pilot_subtotal_exceeds_cap": False, "gpu_authorized": False,
    }


def test_equal_summaries_keep_distinct_timing_input_digests() -> None:
    timing = _timing(TUNING_COST_PROBE)
    original = check_policy_benchmark_timing(timing)
    warmup, measured = timing["groups"][0]["requests"]
    warmup["elapsed_ns"], measured["elapsed_ns"] = measured["elapsed_ns"], warmup["elapsed_ns"]
    swapped = check_policy_benchmark_timing(timing)
    assert original["observed_subtotal_ns"] == swapped["observed_subtotal_ns"]
    assert original["conditional_formal_benchmark_ns"] == swapped["conditional_formal_benchmark_ns"]
    assert original["timing_input_digest"] != swapped["timing_input_digest"]


def test_probe_subtotal_cap_boundary_is_integer_nanoseconds() -> None:
    timing = _timing(TUNING_COST_PROBE)
    first = timing["groups"][0]
    first["initialization_ns"] += 120_000_000_000 - 3_012
    exact = check_policy_benchmark_timing(timing)
    assert exact["observed_subtotal_ns"] == 120_000_000_000
    assert exact["pilot_subtotal_exceeds_cap"] is False
    first["initialization_ns"] += 1
    exceeded = check_policy_benchmark_timing(timing)
    assert exceeded["observed_subtotal_ns"] == 120_000_000_001
    assert exceeded["pilot_subtotal_exceeds_cap"] is True
    assert exceeded["gpu_authorized"] is False


def test_formal_timing_allows_distinct_outputs_by_dtype_and_suite() -> None:
    timing = _timing(FORMAL_BENCHMARK)
    groups = timing["groups"]
    assert len({request["output_tokens_sha256"] for group in groups for request in group["requests"]}) == 4
    result = check_policy_benchmark_timing(timing)
    assert set(result) == _TIMING_RESULT_FIELDS
    assert result["scope"] == "benchmark-timing-only"
    assert result["stage"] == FORMAL_BENCHMARK
    assert result["request_count"] == 160 and result["initialization_count"] == 16
    assert result["token_rows"] == 1_497_520
    assert result["plan_digest"] == build_policy_benchmark_plan(FORMAL_BENCHMARK)["plan_digest"]
    assert result["observed_subtotal_ns"] == sum(
        group["initialization_ns"] + sum(request["elapsed_ns"] for request in group["requests"]) for group in groups
    )
    assert result["conditional_formal_benchmark_ns"] is None
    assert result["pilot_subtotal_exceeds_cap"] is None
    assert result["gpu_authorized"] is False


@pytest.mark.parametrize("mutation", ["missing-group", "group-order", "heldout-in-probe", "missing-request", "request-order"])
def test_refuses_missing_extra_or_reordered_slots(mutation: str) -> None:
    timing = _timing(TUNING_COST_PROBE)
    groups = timing["groups"]
    if mutation == "missing-group":
        groups.pop()
    elif mutation == "group-order":
        groups[0], groups[1] = groups[1], groups[0]
    elif mutation == "heldout-in-probe":
        groups.insert(4, _timing(FORMAL_BENCHMARK)["groups"][4])
    elif mutation == "missing-request":
        groups[0]["requests"].pop()
    else:
        groups[0]["requests"].reverse()
    with pytest.raises(ValueError):
        check_policy_benchmark_timing(timing)


@pytest.mark.parametrize("identity", ["initialization_id", "request_id"])
def test_ids_must_be_unique_across_dtype_and_suite(identity: str) -> None:
    timing = _timing(FORMAL_BENCHMARK)
    first, last = timing["groups"][0], timing["groups"][-1]
    if identity == "initialization_id":
        last[identity] = first[identity]
    else:
        last["requests"][0][identity] = first["requests"][0][identity]
    with pytest.raises(ValueError):
        check_policy_benchmark_timing(timing)


def test_refuses_output_drift_between_groups_within_one_dtype_and_suite() -> None:
    timing = _timing(TUNING_COST_PROBE)
    for request in timing["groups"][1]["requests"]:
        request["output_tokens_sha256"] = "f" * 64
    with pytest.raises(ValueError):
        check_policy_benchmark_timing(timing)


@pytest.mark.parametrize(("key", "value"), [
    ("schema_version", True), ("report_kind", "illm-v02-single-request-baseline"),
    ("protocol_sha256", "0" * 64), ("gpu_authorized", True),
])
def test_refuses_legacy_or_open_timing_envelopes(key: str, value: object) -> None:
    timing = _timing(TUNING_COST_PROBE)
    timing[key] = value
    with pytest.raises(ValueError):
        check_policy_benchmark_timing(timing)


@pytest.mark.parametrize(("key", "value"), [
    ("initialization_ns", True), ("initialization_ns", -1),
    ("policy_digest", "0" * 64), ("model_profile_sha256", "0" * 64),
    ("workload_digest", "0" * 64), ("input_digest", "0" * 64), ("initialization_extra", None),
])
def test_refuses_invalid_group_timing_and_identity(key: str, value: object) -> None:
    timing = _timing(TUNING_COST_PROBE)
    timing["groups"][0][key] = value
    with pytest.raises(ValueError):
        check_policy_benchmark_timing(timing)


@pytest.mark.parametrize(("key", "value"), [
    ("iteration", False), ("elapsed_ns", True), ("elapsed_ns", 8.0), ("elapsed_ns", -1),
    ("prompt_tokens", 255), ("output_tokens", 63), ("stop_reason", "eos"), ("draw_count", False),
    ("draw_count", 1), ("resources_released", 1), ("output_tokens_sha256", "F" * 64),
    ("query_tokens", [256, True, *([1] * 62)]), ("kv_context_tokens", list(range(255, 319))),
    ("unexpected_timing", 10),
])
def test_refuses_malformed_counts_early_eos_and_false_resource_or_sequence_facts(key: str, value: object) -> None:
    timing = _timing(TUNING_COST_PROBE)
    timing["groups"][2]["requests"][0][key] = value
    with pytest.raises(ValueError):
        check_policy_benchmark_timing(timing)


def test_cli_checks_exact_pinned_input_and_emits_conditional_result(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "timing.json"
    raw = canonical_json_bytes(_timing(TUNING_COST_PROBE)) + b"\n"
    path.write_bytes(raw)
    digest = sha256_bytes(raw)
    assert main(["check", str(path), "--timing-sha256", digest]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["conditional_formal_benchmark_ns"] == 50_304
    assert result["timing_input_sha256"] == digest
    assert result["gpu_authorized"] is False
    path.write_bytes(raw + b" ")
    assert main(["check", str(path), "--timing-sha256", digest]) == 1
    error = json.loads(capsys.readouterr().err)
    assert error["status"] == "invalid_input"
    assert error["gpu_authorized"] is False
