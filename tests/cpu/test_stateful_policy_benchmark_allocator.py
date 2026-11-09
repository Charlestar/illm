"""Synthetic allocator samples are paired with the actual sealed memory projections."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from typing import Any, cast

import pytest

from illm.canonical import sha256_json
from illm.stateful_policy_benchmark_allocator import PolicyMemoryAuthority, compare_benchmark_allocator
from illm.stateful_policy_benchmark_plan import FORMAL_BENCHMARK, TUNING_COST_PROBE
from illm.stateful_policy_gate_contract import PROTOCOL_SHA256
from illm.stateful_policy_memory_projection import project_policy_memory
from test_stateful_policy_benchmark_plan import _timing
from test_stateful_policy_memory_projection import _inputs


_DEVICE_BYTES = 8 * 1024**3
_ALLOCATOR_KIND = "illm-v02-policy-benchmark-allocator-input-v1"
_TIMESTAMP_FIELDS = (
    "synchronized_before_ns", "peak_reset_ns", "started_ns", "terminal_and_capture_ready_ns",
    "synchronized_after_ns", "ended_ns",
)


@pytest.fixture(scope="session")
def authorities() -> dict[str, PolicyMemoryAuthority]:
    result: dict[str, PolicyMemoryAuthority] = {}
    for dtype in ("bf16", "fp16"):
        profile, metadata, spec_pin, manifest_pin = _inputs(dtype)
        result[dtype] = PolicyMemoryAuthority(
            model_profile=profile, model_metadata=metadata, expected_spec_sha256=spec_pin,
            expected_weight_manifest_sha256=manifest_pin, memory_budget_bytes=6 * 1024**3,
        )
    return result


def _project(authority: PolicyMemoryAuthority) -> dict[str, Any]:
    return project_policy_memory(
        authority.model_profile, authority.model_metadata, expected_spec_sha256=authority.expected_spec_sha256,
        expected_weight_manifest_sha256=authority.expected_weight_manifest_sha256,
        memory_budget_bytes=authority.memory_budget_bytes,
    )


@pytest.fixture(scope="module")
def projections(authorities: dict[str, PolicyMemoryAuthority]) -> dict[str, dict[str, Any]]:
    return {dtype: _project(authority) for dtype, authority in authorities.items()}


def _allocator(timing: dict[str, Any], projections: dict[str, dict[str, Any]]) -> dict[str, Any]:
    groups: list[dict[str, Any]] = []
    clock = 1000
    for group_index, timing_group in enumerate(timing["groups"]):
        kv_mode = timing_group["group_id"].rsplit("-", 1)[0]
        memory = next(item for item in projections[timing_group["runtime_dtype"]]["projections"] if item["kv_mode"] == kv_mode)
        required = memory["required_bytes"]
        requests: list[dict[str, Any]] = []
        for request in timing_group["requests"]:
            start = clock + 2
            end = start + request["elapsed_ns"]
            offset = group_index * 31 + request["iteration"] * 11
            allocated, reserved = (500, 700) if request["phase"] == "warmup" else (-1100, -700)
            requests.append({
                "request_id": request["request_id"],
                "synchronized_before_ns": clock, "peak_reset_ns": clock + 1,
                "started_ns": start, "terminal_and_capture_ready_ns": end - 2,
                "synchronized_after_ns": end - 1, "ended_ns": end,
                "gpu_memory": {
                    "allocated_before_bytes": required - 20_000, "reserved_before_bytes": required - 18_000,
                    "allocated_after_bytes": required - 16_000, "reserved_after_bytes": required - 14_000,
                    "peak_allocated_bytes": required + allocated + offset,
                    "peak_reserved_bytes": required + reserved + offset,
                },
            })
            clock = end + 10
        groups.append({"initialization_id": timing_group["initialization_id"],
                       "monotonic_domain": "host.perf_counter_ns", "requests": requests})
    return {
        "schema_version": 1, "report_kind": _ALLOCATOR_KIND, "protocol_sha256": PROTOCOL_SHA256,
        "timing_input_digest": sha256_json(timing), "device": "cuda:0", "device_total_bytes": _DEVICE_BYTES,
        "projection_digests": {dtype: report["projection_digest"] for dtype, report in projections.items()},
        "groups": groups,
    }


@pytest.mark.parametrize(("stage", "group_count", "warmups", "measured"), [
    (TUNING_COST_PROBE, 8, 1, 1), (FORMAL_BENCHMARK, 16, 3, 7),
])
def test_sealed_plan_is_compared_to_each_phase_without_erasing_over_plan_peak(
    projections: dict[str, dict[str, Any]], authorities: dict[str, PolicyMemoryAuthority],
    stage: str, group_count: int, warmups: int, measured: int,
) -> None:
    timing = _timing(stage)
    allocator = _allocator(timing, projections)
    result = compare_benchmark_allocator(timing, allocator, authorities)
    assert result["scope"] == "benchmark-request-allocator-comparison-only"
    assert result["gpu_authorized"] is False
    assert result["allocator_input_digest"] == sha256_json(allocator)
    assert result["comparison_digest"] == sha256_json({
        key: value for key, value in result.items() if key != "comparison_digest"
    })
    assert len(result["groups"]) == group_count
    for index, (summary, timing_group) in enumerate(zip(result["groups"], timing["groups"], strict=True)):
        for field in ("group_id", "runtime_dtype", "suite", "initialization_id"):
            assert summary[field] == timing_group[field]
        kv_mode = timing_group["group_id"].rsplit("-", 1)[0]
        assert summary["kv_mode"] == kv_mode
        required = 4_170_486_272 if kv_mode == "none" else 4_177_406_976
        assert summary["required_bytes"] == required
        for phase, count, allocated, reserved in (("warmup", warmups, 500, 700), ("measured", measured, -1100, -700)):
            peak_offset = index * 31 + (count - 1) * 11
            assert summary[phase] == {
                "peak_allocated_bytes": required + allocated + peak_offset,
                "peak_reserved_bytes": required + reserved + peak_offset,
                "allocated_minus_plan_bytes": allocated + peak_offset,
                "reserved_minus_plan_bytes": reserved + peak_offset,
            }
        assert summary["warmup"]["allocated_minus_plan_bytes"] > 0
        assert summary["measured"]["reserved_minus_plan_bytes"] < 0


@pytest.mark.parametrize("mutation", ["missing-group", "group-order", "duplicate-group", "missing-request",
                                      "request-order", "duplicate-request"])
def test_allocator_coverage_must_match_timing_matrix(
    projections: dict[str, dict[str, Any]], authorities: dict[str, PolicyMemoryAuthority], mutation: str,
) -> None:
    timing = _timing(TUNING_COST_PROBE)
    allocator = _allocator(timing, projections)
    groups = allocator["groups"]
    if mutation == "missing-group":
        groups.pop()
    elif mutation == "group-order":
        groups[0], groups[1] = groups[1], groups[0]
    elif mutation == "duplicate-group":
        groups[1]["initialization_id"] = groups[0]["initialization_id"]
    elif mutation == "missing-request":
        groups[0]["requests"].pop()
    elif mutation == "request-order":
        groups[0]["requests"].reverse()
    else:
        groups[-1]["requests"][0]["request_id"] = groups[0]["requests"][0]["request_id"]
    with pytest.raises(ValueError):
        compare_benchmark_allocator(timing, allocator, authorities)


@pytest.mark.parametrize("mutation", ["elapsed", "before-reset", "terminal-after-sync", "overlap", "bool"])
def test_synchronized_elapsed_and_nonoverlap_are_checked(
    projections: dict[str, dict[str, Any]], authorities: dict[str, PolicyMemoryAuthority], mutation: str,
) -> None:
    timing = _timing(TUNING_COST_PROBE)
    allocator = _allocator(timing, projections)
    first, second = allocator["groups"][0]["requests"]
    if mutation == "elapsed":
        first["ended_ns"] += 1
    elif mutation == "before-reset":
        first["synchronized_before_ns"] = first["peak_reset_ns"] + 1
    elif mutation == "terminal-after-sync":
        first["terminal_and_capture_ready_ns"] = first["synchronized_after_ns"] + 1
    elif mutation == "overlap":
        shift = second["synchronized_before_ns"] - first["ended_ns"] + 1
        for key in _TIMESTAMP_FIELDS:
            second[key] -= shift
    else:
        first["synchronized_before_ns"] = True
    with pytest.raises(ValueError):
        compare_benchmark_allocator(timing, allocator, authorities)


@pytest.mark.parametrize("mutation", ["allocated-above-reserved", "allocated-peak-below-endpoint",
                                      "reserved-peak-below-allocated", "physical-capacity", "boolean"])
def test_allocator_counters_obey_snapshot_peak_and_capacity_relations(
    projections: dict[str, dict[str, Any]], authorities: dict[str, PolicyMemoryAuthority], mutation: str,
) -> None:
    timing = _timing(TUNING_COST_PROBE)
    allocator = _allocator(timing, projections)
    counters = allocator["groups"][0]["requests"][0]["gpu_memory"]
    if mutation == "allocated-above-reserved":
        counters["allocated_after_bytes"] = counters["reserved_after_bytes"] + 1
    elif mutation == "allocated-peak-below-endpoint":
        counters["peak_allocated_bytes"] = counters["allocated_after_bytes"] - 1
    elif mutation == "reserved-peak-below-allocated":
        counters["peak_reserved_bytes"] = counters["peak_allocated_bytes"] - 1
    elif mutation == "physical-capacity":
        counters["peak_reserved_bytes"] = _DEVICE_BYTES + 1
    else:
        counters["allocated_before_bytes"] = True
    with pytest.raises(ValueError):
        compare_benchmark_allocator(timing, allocator, authorities)


@pytest.mark.parametrize("mutation", ["timing-digest", "projection-digest", "forged-projection", "wrong-spec-pin",
                                      "device", "boolean-capacity", "oversized-capacity"])
def test_allocator_comparison_binds_exact_inputs(
    projections: dict[str, dict[str, Any]], authorities: dict[str, PolicyMemoryAuthority], mutation: str,
) -> None:
    timing = _timing(TUNING_COST_PROBE)
    allocator = _allocator(timing, projections)
    sources = dict(authorities)
    if mutation == "timing-digest":
        allocator["timing_input_digest"] = "0" * 64
    elif mutation == "projection-digest":
        allocator["projection_digests"]["fp16"] = "0" * 64
    elif mutation == "forged-projection":
        report = deepcopy(projections["bf16"])
        report.pop("projection_digest")
        report["projections"][0]["required_bytes"] += 1
        allocator["projection_digests"]["bf16"] = sha256_json(report)
        assert allocator["projection_digests"]["bf16"] != projections["bf16"]["projection_digest"]
    elif mutation == "wrong-spec-pin":
        sources["bf16"] = replace(sources["bf16"], expected_spec_sha256="0" * 64)
    elif mutation == "device":
        allocator["device"] = "cuda:1"
    elif mutation == "boolean-capacity":
        allocator["device_total_bytes"] = True
    else:
        allocator["device_total_bytes"] = 1 << 63
    with pytest.raises(ValueError):
        compare_benchmark_allocator(timing, allocator, sources)


def test_bare_projection_reports_cannot_replace_authorities(projections: dict[str, dict[str, Any]]) -> None:
    timing = _timing(TUNING_COST_PROBE)
    with pytest.raises(ValueError):
        compare_benchmark_allocator(timing, _allocator(timing, projections),
                                    cast(dict[str, PolicyMemoryAuthority], projections))


def test_a_validly_pinned_projection_must_fit_its_configured_budget(
    projections: dict[str, dict[str, Any]], authorities: dict[str, PolicyMemoryAuthority],
) -> None:
    sources = {**authorities, "bf16": replace(authorities["bf16"], memory_budget_bytes=4_177_406_975)}
    reports = {**projections, "bf16": _project(sources["bf16"])}
    assert [plan["fits_configured_budget"] for plan in reports["bf16"]["projections"]] == [True, False]
    timing = _timing(TUNING_COST_PROBE)
    with pytest.raises(ValueError):
        compare_benchmark_allocator(timing, _allocator(timing, reports), sources)
