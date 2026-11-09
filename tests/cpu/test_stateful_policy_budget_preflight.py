"""Exercise the offline budget join with explicit synthetic history and timings."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from illm.canonical import sha256_bytes, sha256_json
from illm.stateful_policy_benchmark_plan import FORMAL_BENCHMARK, TUNING_COST_PROBE
from illm.stateful_policy_budget_history import CAP_NS
from illm.stateful_policy_budget_preflight import FORMAL_WORK, SCENARIO_KIND, evaluate_policy_budget_preflight
from illm.stateful_policy_gate_contract import PROTOCOL_SHA256
from test_stateful_policy_benchmark_plan import _timing as _benchmark_timing
from test_stateful_policy_budget_history import _archive, _receipt, _unknown
from test_stateful_policy_correctness_plan import _ENVIRONMENT, _INPUTS, _SOURCE, _timing as _correctness_timing


_RESERVES_NS = 240_000_000_000
_PILOT_CAP_NS = 120_000_000_000
_STAGES = {
    "gpu-correctness": (
        "correctness-formal-forward", "correctness-a-history", "correctness-capture-and-adapter",
        "correctness-independent-replay", "correctness-other-occupancy",
    ),
    "gpu-benchmarks": ("formal-benchmark-matrix", "formal-benchmark-other-occupancy"),
    "final-gpu-qualification": (
        "final-same-source-gpu-qualification", "gpu-lifecycle-fault-100-cycle", "gpu-rollback-primary",
    ),
}
_WORK = tuple(bucket for buckets in _STAGES.values() for bucket in buckets)
_DERIVED_FLOORS = {"correctness-formal-forward": 196_570, "correctness-a-history": 76_786,
                   "formal-benchmark-matrix": 50_304}


def _bound(bucket: str, upper_bound_ns: int) -> dict[str, object]:
    return {"upper_bound_ns": upper_bound_ns, "basis_sha256": sha256_bytes(bucket.encode())}


def _scenario(digest: str, *, bounds: int | None = None, timing: bool = False) -> dict[str, Any]:
    return {
        "schema_version": 1, "report_kind": SCENARIO_KIND, "protocol_sha256": PROTOCOL_SHA256,
        "ledger_sha256": digest, "source_identity": dict(_SOURCE), "environment_manifest_digest": _ENVIRONMENT,
        "correctness_timing": _correctness_timing() if timing else None,
        "tuning_timing": _benchmark_timing(TUNING_COST_PROBE) if timing else None,
        "work_bounds": {bucket: None if bounds is None else _bound(bucket, bounds) for bucket in _WORK},
    }


def _evaluate(archive: tuple[Path, Path, str], scenario: object | None = None) -> dict[str, Any]:
    ledger, receipts, digest = archive
    if scenario is None:
        return evaluate_policy_budget_preflight(ledger, receipts, expected_ledger_sha256=digest)
    return evaluate_policy_budget_preflight(
        ledger, receipts, expected_ledger_sha256=digest, scenario=scenario, expected_source_identity=_SOURCE,
        expected_environment_manifest_digest=_ENVIRONMENT, input_manifest=_INPUTS,
    )


def _history_with_conditional_remaining(tmp_path: Path, remaining: int) -> tuple[Path, Path, str]:
    return _archive(tmp_path, _receipt("documented-synthetic-attempt", 0, CAP_NS - remaining))


def _assert_no_go(report: dict[str, Any]) -> None:
    assert report["scope"] == "offline-v02-stage-budget-preflight"
    assert report["result"] == "no_go"
    assert report["remaining_ns"] is None
    assert report["gpu_authorized"] is False
    assert report["preflight_digest"] == sha256_json({key: value for key, value in report.items() if key != "preflight_digest"})


def test_history_only_preserves_nulls_and_explicit_work_requirements(tmp_path: Path) -> None:
    assert list(FORMAL_WORK.items()) == list(_STAGES.items())
    archive = _archive(tmp_path, unknown=(_unknown("unretained-failure"),), coverage="incomplete")
    report = _evaluate(archive)
    _assert_no_go(report)
    assert report["history"]["ledger_sha256"] == archive[2]
    assert report["history"]["conditional_remaining_ns"] is None
    assert report["history"]["unknown_attempts"] == [{"attempt_id": "unretained-failure", "reason": "occupancy_receipt_unavailable"}]
    assert report["pilot"] == {
        "cap_ns": _PILOT_CAP_NS,
        "conditional_initial_window_ns": None, "correctness_forward_subtotal_ns": None,
        "tuning_init_request_subtotal_ns": None, "conditional_subtotal_if_disjoint_ns": None,
        "reported_components_exceed_cap_if_disjoint": None, "full_occupancy_ns": None,
    }
    assert report["first_formal"] == {
        "current_stage": "gpu-correctness", "history_scenario_assumption": "all_prior_occupancy_including_pilot_in_history",
        "current_upper_bound_ns": None, "future_upper_bound_ns": None, "required_with_reserves_ns": None,
        "conditional_margin_ns": None, "conditional_fits_history_scenario": None,
    }
    assert [stage["stage"] for stage in report["stage_bounds"]] == list(_STAGES)
    assert all(stage["upper_bound_ns"] is None for stage in report["stage_bounds"])
    assert set(report["unknown_work"]) == set(_WORK)
    assert report["scenario_context"] is None
    assert report["blockers"]


@pytest.mark.parametrize(("remaining", "window", "margin", "fits"), [
    (_RESERVES_NS, 0, -10, False),
    (_RESERVES_NS + 1, 1, -9, False),
    (_RESERVES_NS + 9, 9, -1, False),
    (_RESERVES_NS + 10, 10, 0, True),
    (_RESERVES_NS + 11, 11, 1, True),
    (_RESERVES_NS + _PILOT_CAP_NS + 1, _PILOT_CAP_NS, _PILOT_CAP_NS - 9, True),
])
def test_conditional_reserve_boundary_does_not_grant_permission(
    tmp_path: Path, remaining: int, window: int, margin: int, fits: bool,
) -> None:
    archive = _history_with_conditional_remaining(tmp_path, remaining)
    report = _evaluate(archive, _scenario(archive[2], bounds=1))
    _assert_no_go(report)
    assert report["history"]["conditional_remaining_ns"] == remaining
    assert report["pilot"]["conditional_initial_window_ns"] == window
    assert report["pilot"]["full_occupancy_ns"] is None
    assert report["first_formal"] == {
        "current_stage": "gpu-correctness", "history_scenario_assumption": "all_prior_occupancy_including_pilot_in_history",
        "current_upper_bound_ns": 5, "future_upper_bound_ns": 5,
        "required_with_reserves_ns": _RESERVES_NS + 10, "conditional_margin_ns": margin,
        "conditional_fits_history_scenario": fits,
    }
    assert [stage["upper_bound_ns"] for stage in report["stage_bounds"]] == [5, 2, 3]
    assert not report["unknown_work"]
    assert report["blockers"]


def test_partial_timing_components_are_joined_without_estimating_full_occupancy(tmp_path: Path) -> None:
    archive = _archive(tmp_path, unknown=(_unknown("unretained-failure"),), coverage="incomplete")
    scenario = _scenario(archive[2], timing=True)
    scenario["work_bounds"].update({bucket: _bound(bucket, value) for bucket, value in _DERIVED_FLOORS.items()})
    report = _evaluate(archive, scenario)
    _assert_no_go(report)
    assert report["derived_work_floors_ns"] == _DERIVED_FLOORS
    assert set(report["unknown_work"]) == set(_WORK) - _DERIVED_FLOORS.keys()
    assert report["pilot"] == {
        "cap_ns": _PILOT_CAP_NS,
        "conditional_initial_window_ns": None, "correctness_forward_subtotal_ns": 124,
        "tuning_init_request_subtotal_ns": 3012, "conditional_subtotal_if_disjoint_ns": 3136,
        "reported_components_exceed_cap_if_disjoint": False, "full_occupancy_ns": None,
    }
    assert report["scenario_context"]["source_identity"] == _SOURCE
    assert report["scenario_context"]["environment_manifest_digest"] == _ENVIRONMENT
    assert report["first_formal"]["current_upper_bound_ns"] is None
    assert report["first_formal"]["required_with_reserves_ns"] is None
    assert report["first_formal"]["conditional_fits_history_scenario"] is None


@pytest.mark.parametrize(("source", "overrun"), [("single", None), ("single-over", True), ("pair-over", True)])
def test_pilot_subtotal_does_not_claim_full_120_second_compliance(tmp_path: Path, source: str, overrun: bool | None) -> None:
    archive = _history_with_conditional_remaining(tmp_path, 500_000_000_000)
    scenario = _scenario(archive[2], timing=True)
    correctness = scenario["correctness_timing"]["paths"][0]["steps"][0]
    if source == "single":
        scenario["tuning_timing"] = None
    elif source == "single-over":
        scenario["tuning_timing"] = None
        correctness["elapsed_ns"] += _PILOT_CAP_NS + 1 - 124
    else:
        correctness["elapsed_ns"] += 60_000_000_000 - 124
        scenario["tuning_timing"]["groups"][0]["initialization_ns"] += 60_000_000_001 - 3012
    report = _evaluate(archive, scenario)
    _assert_no_go(report)
    pilot = report["pilot"]
    assert pilot["reported_components_exceed_cap_if_disjoint"] is overrun
    assert pilot["full_occupancy_ns"] is None
    assert pilot["conditional_subtotal_if_disjoint_ns"] == (_PILOT_CAP_NS + 1 if source == "pair-over" else None)
    assert ("reported_pilot_components_exceed_cap_if_disjoint" in report["blockers"]) is (overrun is True)


@pytest.mark.parametrize("bucket", list(_DERIVED_FLOORS))
def test_declared_bound_cannot_undercut_verified_partial_cost(tmp_path: Path, bucket: str) -> None:
    archive = _history_with_conditional_remaining(tmp_path, 500_000_000_000)
    scenario = _scenario(archive[2], timing=True)
    scenario["work_bounds"][bucket] = _bound(bucket, _DERIVED_FLOORS[bucket] - 1)
    with pytest.raises(ValueError):
        _evaluate(archive, scenario)


@pytest.mark.parametrize("mutation", ["missing-final-work", "extra-work", "bool-bound", "null-bound", "bad-basis", "zero-bound"])
def test_formal_work_inventory_and_declared_bounds_are_closed(tmp_path: Path, mutation: str) -> None:
    archive = _history_with_conditional_remaining(tmp_path, 500_000_000_000)
    scenario = _scenario(archive[2], bounds=1)
    work = scenario["work_bounds"]
    final = "gpu-rollback-primary"
    if mutation == "missing-final-work":
        del work[final]
    elif mutation == "extra-work":
        work["another-release"] = None
    elif mutation == "bad-basis":
        work[final]["basis_sha256"] = "not-a-sha"
    else:
        work[final]["upper_bound_ns"] = {"bool-bound": True, "null-bound": None, "zero-bound": 0}[mutation]
    with pytest.raises(ValueError):
        _evaluate(archive, scenario)


@pytest.mark.parametrize("mutation", ["history-pin", "source", "environment", "incomplete-correctness", "incomplete-tuning",
                                      "correctness-source", "correctness-environment", "formal-instead-of-tuning"])
def test_scenario_pins_both_readers_and_requires_tuning_stage(tmp_path: Path, mutation: str) -> None:
    archive = _history_with_conditional_remaining(tmp_path, 500_000_000_000)
    scenario = _scenario(archive[2], timing=True)
    if mutation == "history-pin":
        scenario["ledger_sha256"] = "0" * 64
    elif mutation == "source":
        scenario["source_identity"]["project_root_digest"] = "0" * 64
    elif mutation == "environment":
        scenario["environment_manifest_digest"] = "0" * 64
    elif mutation == "incomplete-correctness":
        scenario["correctness_timing"]["paths"].pop()
    elif mutation == "incomplete-tuning":
        scenario["tuning_timing"]["groups"].pop()
    elif mutation == "correctness-source":
        scenario["correctness_timing"]["source_identity"]["project_root_digest"] = "0" * 64
    elif mutation == "correctness-environment":
        scenario["correctness_timing"]["environment_manifest_digest"] = "0" * 64
    else:
        scenario["tuning_timing"] = _benchmark_timing(FORMAL_BENCHMARK)
    with pytest.raises(ValueError):
        _evaluate(archive, scenario)


def test_scenario_requires_independent_source_and_environment_pins(tmp_path: Path) -> None:
    ledger, receipts, digest = _history_with_conditional_remaining(tmp_path, 500_000_000_000)
    with pytest.raises(ValueError):
        evaluate_policy_budget_preflight(ledger, receipts, expected_ledger_sha256=digest, scenario=_scenario(digest))
