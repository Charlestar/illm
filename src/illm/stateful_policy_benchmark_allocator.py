"""Compare archived benchmark allocator windows with pinned static V0.2 plans.

The comparison covers recorded request windows. GPU execution provenance,
initialization peaks, occupancy and release qualification require other evidence.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from illm.canonical import canonical_json_text, sha256_json
from illm.policy_cpu_numerical_contract import NumericalEvidenceError
from illm.stateful_benchmark import GROUPS
from illm.stateful_policy_benchmark_plan import check_policy_benchmark_timing, read_pinned_benchmark_input
from illm.stateful_policy_gate_contract import PROTOCOL_SHA256
from illm.stateful_policy_memory_projection import project_policy_memory


ALLOCATOR_INPUT_KIND = "illm-v02-policy-benchmark-allocator-input-v1"
_DTYPES = ("bf16", "fp16")
_MODES = {group_id: mode for group_id, mode, _, _ in GROUPS}
_MAX_INT = (1 << 63) - 1
_DOMAIN = re.compile(r"[a-z0-9][a-z0-9._-]{0,127}")
_CLOCK_FIELDS = (
    "synchronized_before_ns", "peak_reset_ns", "started_ns", "terminal_and_capture_ready_ns",
    "synchronized_after_ns", "ended_ns",
)
_COUNTER_FIELDS = {
    "allocated_before_bytes", "reserved_before_bytes", "allocated_after_bytes", "reserved_after_bytes",
    "peak_allocated_bytes", "peak_reserved_bytes",
}
_ENVELOPE_FIELDS = {
    "schema_version", "report_kind", "protocol_sha256", "timing_input_digest", "projection_digests",
    "device", "device_total_bytes", "groups",
}


@dataclass(frozen=True, slots=True)
class PolicyMemoryAuthority:
    """Files and byte pins used to recompute one static projection."""

    model_profile: Path
    model_metadata: Path
    expected_spec_sha256: str
    expected_weight_manifest_sha256: str
    memory_budget_bytes: int


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise NumericalEvidenceError("policy benchmark allocator: " + message)


def _uint(value: object) -> bool:
    return type(value) is int and 0 <= value <= _MAX_INT


def _projection_required_bytes(projection: dict[str, Any], group: dict[str, Any], mode: str, total_bytes: int) -> int:
    _require(projection.get("runtime_dtype") == group["runtime_dtype"]
             and projection.get("policy_digest") == group["policy_digest"]
             and projection.get("model_profile_sha256") == group["model_profile_sha256"],
             "static projection identity differs from benchmark group")
    plan = next(plan for plan in projection["projections"] if plan["kv_mode"] == mode)
    _require(plan["fits_configured_budget"] and projection["memory_budget_bytes"] <= total_bytes,
             "static plan is outside the recorded device budget")
    return cast(int, plan["required_bytes"])


def _compare_request(
    record: object, timing: dict[str, Any], previous_end: int,
) -> tuple[int, int, int]:
    if not isinstance(record, dict) or record.keys() != {"request_id", "gpu_memory", *_CLOCK_FIELDS}:
        raise NumericalEvidenceError("policy benchmark allocator: request fields differ")
    _require(record["request_id"] == timing["request_id"], "request order or identity differs from timing")
    clocks = [record[key] for key in _CLOCK_FIELDS]
    _require(all(_uint(clock) for clock in clocks), "request timestamps must be nonnegative integers")
    pre_sync, reset, started, terminal, post_sync, ended = clocks
    _require(previous_end <= pre_sync <= reset <= started < terminal <= post_sync <= ended,
             "request sync, reset, terminal or window order is invalid")
    _require(ended - started == timing["elapsed_ns"], "synchronized request elapsed time differs")

    memory = record["gpu_memory"]
    _require(isinstance(memory, dict) and memory.keys() == _COUNTER_FIELDS
             and all(_uint(value) for value in memory.values()), "six nonnegative allocator byte counters are required")
    allocated_peak = memory["peak_allocated_bytes"]
    reserved_peak = memory["peak_reserved_bytes"]
    _require(memory["allocated_before_bytes"] <= memory["reserved_before_bytes"]
             and memory["allocated_after_bytes"] <= memory["reserved_after_bytes"]
             and max(memory["allocated_before_bytes"], memory["allocated_after_bytes"]) <= allocated_peak
             and max(memory["reserved_before_bytes"], memory["reserved_after_bytes"]) <= reserved_peak
             and allocated_peak <= reserved_peak, "allocator endpoints or peaks are inconsistent")
    return ended, allocated_peak, reserved_peak


def compare_benchmark_allocator(
    timing_input: object, allocator_input: object, memory_authorities: Mapping[str, PolicyMemoryAuthority],
) -> dict[str, Any]:
    """Join every timing slot to a request window and report phase-specific peaks."""
    timing = check_policy_benchmark_timing(timing_input)
    timing_groups = cast(dict[str, Any], timing_input)["groups"]
    if not isinstance(allocator_input, dict) or allocator_input.keys() != _ENVELOPE_FIELDS:
        raise NumericalEvidenceError("policy benchmark allocator: input fields differ")
    total_bytes = allocator_input["device_total_bytes"]
    _require(type(allocator_input["schema_version"]) is int and allocator_input["schema_version"] == 1
             and allocator_input["report_kind"] == ALLOCATOR_INPUT_KIND
             and allocator_input["protocol_sha256"] == PROTOCOL_SHA256
             and allocator_input["timing_input_digest"] == timing["timing_input_digest"],
             "kind, protocol or timing input identity differs")
    _require(allocator_input["device"] == "cuda:0" and _uint(total_bytes) and total_bytes > 0,
             "expected one recorded CUDA device and its positive byte capacity")

    _require(memory_authorities.keys() == set(_DTYPES)
             and all(isinstance(authority, PolicyMemoryAuthority) for authority in memory_authorities.values()),
             "both pinned precision authorities are required")
    projections = {
        dtype: project_policy_memory(
            authority.model_profile, authority.model_metadata, expected_spec_sha256=authority.expected_spec_sha256,
            expected_weight_manifest_sha256=authority.expected_weight_manifest_sha256,
            memory_budget_bytes=authority.memory_budget_bytes,
        )
        for dtype, authority in memory_authorities.items()
    }
    projection_digests = {dtype: projection["projection_digest"] for dtype, projection in projections.items()}
    _require(allocator_input["projection_digests"] == projection_digests, "allocator projection identity differs")

    allocator_groups = allocator_input["groups"]
    _require(isinstance(allocator_groups, list) and len(allocator_groups) == len(timing_groups),
             "incomplete allocator group matrix")
    last_end: dict[str, int] = {}
    groups = []
    for group, observed in zip(timing_groups, allocator_groups, strict=True):
        _require(isinstance(observed, dict) and observed.keys() == {"initialization_id", "monotonic_domain", "requests"}
                 and observed["initialization_id"] == group["initialization_id"], "group order or identity differs from timing")
        domain = observed["monotonic_domain"]
        _require(isinstance(domain, str) and _DOMAIN.fullmatch(domain) is not None, "invalid monotonic clock domain")
        requests = observed["requests"]
        _require(isinstance(requests, list) and len(requests) == len(group["requests"]),
                 "incomplete allocator request matrix")
        dtype = group["runtime_dtype"]
        mode = _MODES[group["group_id"]]
        required = _projection_required_bytes(projections[dtype], group, mode, total_bytes)
        peaks: dict[str, list[tuple[int, int]]] = {"warmup": [], "measured": []}
        for request, expected in zip(requests, group["requests"], strict=True):
            ended, allocated, reserved = _compare_request(request, expected, last_end.get(domain, 0))
            _require(reserved <= total_bytes, "allocator peak exceeds recorded device capacity")
            last_end[domain] = ended
            peaks[expected["phase"]].append((allocated, reserved))

        summary: dict[str, Any] = {field: group[field] for field in ("initialization_id", "runtime_dtype", "suite", "group_id")}
        summary.update(kv_mode=mode, required_bytes=required)
        for phase, phase_peaks in peaks.items():
            allocated = max(peak[0] for peak in phase_peaks)
            reserved = max(peak[1] for peak in phase_peaks)
            summary[phase] = {
                "peak_allocated_bytes": allocated, "peak_reserved_bytes": reserved,
                "allocated_minus_plan_bytes": allocated - required, "reserved_minus_plan_bytes": reserved - required,
            }
        groups.append(summary)

    result: dict[str, Any] = {
        "scope": "benchmark-request-allocator-comparison-only", "stage": timing["stage"],
        "protocol_sha256": PROTOCOL_SHA256, "plan_digest": timing["plan_digest"],
        "request_count": timing["request_count"], "device": allocator_input["device"], "device_total_bytes": total_bytes,
        "timing_input_digest": timing["timing_input_digest"], "allocator_input_digest": sha256_json(allocator_input),
        "projection_digests": projection_digests, "groups": groups, "gpu_authorized": False,
    }
    result["comparison_digest"] = sha256_json(result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("timing", "allocator"):
        parser.add_argument(name, type=Path)
        parser.add_argument(f"--{name}-sha256", required=True)
    for dtype in _DTYPES:
        parser.add_argument(f"--{dtype}-authority", nargs=4, metavar=("PROFILE", "METADATA", "SPEC_SHA256", "MANIFEST_SHA256"),
                            required=True)
    parser.add_argument("--memory-budget-bytes", type=int, required=True)
    args = parser.parse_args(argv)
    try:
        timing = read_pinned_benchmark_input(args.timing, args.timing_sha256, label="timing input")
        allocator = read_pinned_benchmark_input(args.allocator, args.allocator_sha256, label="allocator input")
        authorities = {}
        for dtype in _DTYPES:
            profile, metadata, spec_sha256, manifest_sha256 = getattr(args, f"{dtype}_authority")
            authorities[dtype] = PolicyMemoryAuthority(Path(profile), Path(metadata), spec_sha256, manifest_sha256,
                                                      args.memory_budget_bytes)
        result = compare_benchmark_allocator(timing, allocator, authorities)
        del result["comparison_digest"]
        result["input_sha256"] = {"timing": args.timing_sha256, "allocator": args.allocator_sha256}
        result["comparison_digest"] = sha256_json(result)
    except (OSError, ValueError) as exc:
        print(canonical_json_text({"status": "invalid_input", "error": str(exc), "gpu_authorized": False}), file=sys.stderr)
        return 1
    print(canonical_json_text(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
