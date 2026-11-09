"""Audit the initial V0.2 pilot and formal budgets against pinned records offline.

The scenario supplies planning bounds and attributes its normalized timings to
a source and environment. It supplies no live balance, lease, or authorization.
The command exits 2 for a valid no-go report and 1 for invalid input.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from illm.canonical import canonical_json_text, sha256_json
from illm.domain.errors import IllmError
from illm.policy_cpu_numerical_contract import NumericalEvidenceError
from illm.reference_qualification import SOURCE_FIELDS, reference_source_identity
from illm.stateful_policy_benchmark_plan import TUNING_COST_PROBE, check_policy_benchmark_timing, read_pinned_benchmark_input
from illm.stateful_policy_budget_history import MAX_NS, verify_policy_budget_history
from illm.stateful_policy_correctness_plan import check_correctness_pilot_timing
from illm.stateful_policy_gate_contract import (
    GPU_CLEANUP_RESERVE_NS, GPU_MIN_SEAL_RESERVE_NS, GPU_PILOT_CAP_NS, INPUT_PATH, PROTOCOL_SHA256,
)


SCENARIO_KIND = "illm-v02-policy-budget-scenario-v1"
FORMAL_WORK = {
    "gpu-correctness": (
        "correctness-formal-forward", "correctness-a-history", "correctness-capture-and-adapter",
        "correctness-independent-replay", "correctness-other-occupancy",
    ),
    "gpu-benchmarks": ("formal-benchmark-matrix", "formal-benchmark-other-occupancy"),
    # The first bucket is additional work after crediting any execution already
    # charged to another bucket in the same-source release profile.
    "final-gpu-qualification": (
        "final-same-source-gpu-qualification", "gpu-lifecycle-fault-100-cycle", "gpu-rollback-primary",
    ),
}
_FIRST_FORMAL_STAGE = "gpu-correctness"
_WORK_IDS = tuple(work_id for work in FORMAL_WORK.values() for work_id in work)
_MIN_RESERVE_NS = GPU_CLEANUP_RESERVE_NS + GPU_MIN_SEAL_RESERVE_NS
_SHA256 = re.compile(r"[0-9a-f]{64}")
_SCENARIO_FIELDS = {
    "schema_version", "report_kind", "protocol_sha256", "ledger_sha256", "source_identity",
    "environment_manifest_digest", "correctness_timing", "tuning_timing", "work_bounds",
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise NumericalEvidenceError("policy budget preflight: " + message)


def _digest(value: object) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _work_bounds(value: object, floors: Mapping[str, int]) -> dict[str, dict[str, Any] | None]:
    if not isinstance(value, dict) or value.keys() != set(_WORK_IDS):
        raise NumericalEvidenceError("policy budget preflight: work bounds must cover each registered bucket exactly once")
    bounds: dict[str, dict[str, Any] | None] = {}
    for work_id in _WORK_IDS:
        item = value[work_id]
        if item is not None:
            _require(isinstance(item, dict) and item.keys() == {"upper_bound_ns", "basis_sha256"}
                     and type(item["upper_bound_ns"]) is int and 0 < item["upper_bound_ns"] <= MAX_NS
                     and _digest(item["basis_sha256"]), f"invalid bound for {work_id}")
            _require(item["upper_bound_ns"] >= floors.get(work_id, 0), f"bound understates the timing projection for {work_id}")
        bounds[work_id] = None if item is None else dict(item)
    return bounds


def _scenario_timings(
    scenario: dict[str, Any], input_manifest: Path | None, source: Mapping[str, str], environment_digest: str,
) -> tuple[dict[str, int], int | None, int | None]:
    floors: dict[str, int] = {}
    correctness_ns = tuning_ns = None
    if scenario["correctness_timing"] is not None:
        if input_manifest is None:
            raise NumericalEvidenceError("policy budget preflight: correctness timing needs the approved input manifest")
        correctness = check_correctness_pilot_timing(
            input_manifest, scenario["correctness_timing"], expected_source_identity=source,
            expected_environment_manifest_digest=environment_digest,
        )
        correctness_ns = correctness["observed_forward_subtotal_ns"]
        floors["correctness-formal-forward"] = correctness["conditional_formal_forward_total_ns"]
        floors["correctness-a-history"] = correctness["conditional_teacher_force_forward_ns"]
    if scenario["tuning_timing"] is not None:
        tuning = check_policy_benchmark_timing(scenario["tuning_timing"])
        _require(tuning["stage"] == TUNING_COST_PROBE, "formal benchmark timings cannot serve as tuning pilot inputs")
        tuning_ns = tuning["observed_subtotal_ns"]
        floors["formal-benchmark-matrix"] = tuning["conditional_formal_benchmark_ns"]
    return floors, correctness_ns, tuning_ns


def evaluate_policy_budget_preflight(
    ledger: Path, receipts: Path, *, expected_ledger_sha256: str, scenario: object | None = None,
    expected_source_identity: Mapping[str, str] | None = None, expected_environment_manifest_digest: str | None = None,
    input_manifest: Path | None = None,
) -> dict[str, Any]:
    """Reverify the history and derive conditional pilot and first-formal arithmetic."""
    history = verify_policy_budget_history(ledger, receipts, expected_ledger_sha256=expected_ledger_sha256)
    bounds: dict[str, dict[str, Any] | None] = dict.fromkeys(_WORK_IDS)
    floors: dict[str, int] = {}
    correctness_ns = tuning_ns = scenario_digest = None
    scenario_context = None
    if scenario is not None:
        if not isinstance(scenario, dict) or scenario.keys() != _SCENARIO_FIELDS:
            raise NumericalEvidenceError("policy budget preflight: scenario fields differ")
        _require(type(scenario["schema_version"]) is int and scenario["schema_version"] == 1
                 and scenario["report_kind"] == SCENARIO_KIND and scenario["protocol_sha256"] == PROTOCOL_SHA256
                 and scenario["ledger_sha256"] == history["ledger_sha256"], "scenario kind, protocol or ledger binding differs")
        if (expected_source_identity is None or expected_source_identity.keys() != SOURCE_FIELDS
                or not all(_digest(value) for value in expected_source_identity.values())
                or expected_environment_manifest_digest is None or not _digest(expected_environment_manifest_digest)):
            raise NumericalEvidenceError("policy budget preflight: independent source and environment pins are required")
        _require(scenario["source_identity"] == dict(expected_source_identity)
                 and scenario["environment_manifest_digest"] == expected_environment_manifest_digest,
                 "scenario source or environment binding differs")
        floors, correctness_ns, tuning_ns = _scenario_timings(
            scenario, input_manifest, expected_source_identity, expected_environment_manifest_digest,
        )
        bounds = _work_bounds(scenario["work_bounds"], floors)
        scenario_digest = sha256_json(scenario)
        scenario_context = {"source_identity": dict(expected_source_identity),
                            "environment_manifest_digest": expected_environment_manifest_digest}

    stage_bounds: list[dict[str, Any]] = []
    for stage, work in FORMAL_WORK.items():
        declared = {work_id: bounds[work_id] for work_id in work}
        known = [item["upper_bound_ns"] for item in declared.values() if item is not None]
        stage_bounds.append({"stage": stage, "work": declared, "upper_bound_ns": sum(known) if len(known) == len(work) else None})
    current = stage_bounds[0]["upper_bound_ns"]
    future_bounds = [stage["upper_bound_ns"] for stage in stage_bounds[1:] if stage["upper_bound_ns"] is not None]
    future = sum(future_bounds) if len(future_bounds) == len(FORMAL_WORK) - 1 else None
    required = current + future + _MIN_RESERVE_NS if current is not None and future is not None else None
    conditional_remaining = history["conditional_remaining_ns"]
    margin = conditional_remaining - required if conditional_remaining is not None and required is not None else None
    pilot_window = None if conditional_remaining is None else min(GPU_PILOT_CAP_NS, max(0, conditional_remaining - _MIN_RESERVE_NS))
    subtotal = correctness_ns + tuning_ns if correctness_ns is not None and tuning_ns is not None else None
    known_pilot_components = [value for value in (correctness_ns, tuning_ns) if value is not None]
    component_overrun = any(value > GPU_PILOT_CAP_NS for value in known_pilot_components)
    overrun = component_overrun if subtotal is None else subtotal > GPU_PILOT_CAP_NS

    blockers = ["gpu_execution_deferred", "authoritative_remaining_unknown", "pilot_full_occupancy_unknown"]
    unknown = [work_id for work_id in _WORK_IDS if bounds[work_id] is None]
    if unknown:
        blockers.append("formal_work_bounds_incomplete")
    if overrun:
        blockers.append("reported_pilot_components_exceed_cap_if_disjoint")
    if history["overrun_ns_by_domain"]:
        blockers.append("historical_occupancy_overrun")

    result: dict[str, Any] = {
        "scope": "offline-v02-stage-budget-preflight", "result": "no_go", "protocol_sha256": PROTOCOL_SHA256,
        "history": history, "remaining_ns": None, "gpu_authorized": False, "scenario_digest": scenario_digest,
        "scenario_context": scenario_context,
        "cleanup_reserve_ns": GPU_CLEANUP_RESERVE_NS, "minimum_seal_reserve_ns": GPU_MIN_SEAL_RESERVE_NS,
        "pilot": {
            "cap_ns": GPU_PILOT_CAP_NS, "conditional_initial_window_ns": pilot_window,
            "correctness_forward_subtotal_ns": correctness_ns, "tuning_init_request_subtotal_ns": tuning_ns,
            "conditional_subtotal_if_disjoint_ns": subtotal, "full_occupancy_ns": None,
            "reported_components_exceed_cap_if_disjoint": overrun if overrun or subtotal is not None else None,
        },
        "first_formal": {
            "current_stage": _FIRST_FORMAL_STAGE, "current_upper_bound_ns": current, "future_upper_bound_ns": future,
            "history_scenario_assumption": "all_prior_occupancy_including_pilot_in_history",
            "required_with_reserves_ns": required, "conditional_margin_ns": margin,
            "conditional_fits_history_scenario": None if margin is None else margin >= 0,
        },
        "stage_bounds": stage_bounds, "unknown_work": unknown, "derived_work_floors_ns": floors, "blockers": blockers,
    }
    result["preflight_digest"] = sha256_json(result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("--ledger-sha256", required=True)
    parser.add_argument("--scenario", type=Path)
    parser.add_argument("--scenario-sha256")
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--environment-manifest-digest")
    args = parser.parse_args(argv)
    try:
        if args.scenario is None:
            _require(all(value is None for value in (args.scenario_sha256, args.source_root, args.environment_manifest_digest)),
                     "scenario pin arguments require a scenario")
            result = evaluate_policy_budget_preflight(args.ledger, args.receipts, expected_ledger_sha256=args.ledger_sha256)
        else:
            _require(all(value is not None for value in (args.scenario_sha256, args.source_root, args.environment_manifest_digest)),
                     "scenario byte, source and environment pins are required")
            scenario = read_pinned_benchmark_input(args.scenario, args.scenario_sha256, label="budget scenario")
            _require(isinstance(scenario, dict), "budget scenario must be an object")
            result = evaluate_policy_budget_preflight(
                args.ledger, args.receipts, expected_ledger_sha256=args.ledger_sha256, scenario=scenario,
                expected_source_identity=reference_source_identity(args.source_root),
                expected_environment_manifest_digest=args.environment_manifest_digest, input_manifest=args.source_root / INPUT_PATH,
            )
            del result["preflight_digest"]
            result["scenario_sha256"] = args.scenario_sha256
            result["preflight_digest"] = sha256_json(result)
    except (OSError, ValueError, IllmError) as exc:
        print(canonical_json_text({"status": "invalid_input", "error": str(exc), "gpu_authorized": False}), file=sys.stderr)
        return 1
    print(canonical_json_text(result))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
