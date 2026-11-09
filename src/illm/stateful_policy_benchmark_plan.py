"""Plan V0.2 policy benchmark groups and check pinned timing inputs offline.

Timing inputs describe the benchmark substage. The calculated forecast is
conditional on the supplied durations and covers the full benchmark matrix.
Execution evidence, cumulative occupancy and authorization have their own gates.
"""

from __future__ import annotations

import argparse
import os
import re
import stat
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from illm.canonical import canonical_json_text, sha256_bytes, sha256_json
from illm.numerical_policy import candidate_policy
from illm.policy_cpu_numerical_contract import NumericalEvidenceError, plain_path, strict_json
from illm.reference_qualification import _fs
from illm.stateful_benchmark import EXPECTED_SUITE_DIGESTS, GROUPS, REAL_MATERIALIZED_INPUT_DIGESTS, REAL_PROFILE_AUTHORITIES
from illm.stateful_gate_contract import MODEL_PROFILES
from illm.stateful_policy_gate_contract import PROTOCOL_SHA256


TUNING_COST_PROBE = "tuning-cost-probe"
FORMAL_BENCHMARK = "formal-benchmark"
TIMING_INPUT_KIND = "illm-v02-policy-benchmark-timing-input-v1"
_STAGES = (TUNING_COST_PROBE, FORMAL_BENCHMARK)
_GROUP_ORDER = ("none-request", "none-off", "contiguous-request", "contiguous-off")
_CASE_IDS = {"tuning": "real-tuning-256x64-v1", "heldout": "real-heldout-256x64-v1"}
_PROMPT_TOKENS = 256
_OUTPUT_TOKENS = 64
_PILOT_CAP_NS = 120 * 1_000_000_000
_MAX_DURATION_NS = (1 << 63) - 1
_MAX_INPUT_BYTES = 1024**2
_SHA256 = re.compile(r"[0-9a-f]{64}")
_IDENTIFIER = re.compile(r"[a-z0-9][a-z0-9._-]{0,127}")
_GROUP_IDENTITY_FIELDS = frozenset({
    "runtime_dtype", "suite", "group_id", "policy_digest", "model_profile_sha256", "workload_digest", "input_digest", "case_id",
})
_REQUEST_FIELDS = frozenset({
    "phase", "iteration", "request_id", "elapsed_ns", "prompt_tokens", "output_tokens", "stop_reason", "draw_count",
    "query_tokens", "kv_context_tokens", "output_tokens_sha256", "resources_released",
})


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise NumericalEvidenceError("policy benchmark: " + message)


def build_policy_benchmark_plan(stage: str) -> dict[str, Any]:
    """Derive the approved order, workload pins and per-request token rows."""
    _require(stage in _STAGES, "unknown benchmark stage")
    probe = stage == TUNING_COST_PROBE
    suites = ("tuning",) if probe else ("tuning", "heldout")
    warmups, repetitions = (1, 1) if probe else (3, 7)
    kv_modes = {name: kv_mode for name, kv_mode, _, _ in GROUPS}
    full_context = list(range(_PROMPT_TOKENS, _PROMPT_TOKENS + _OUTPUT_TOKENS))
    groups: list[dict[str, Any]] = []
    for dtype in ("bf16", "fp16"):
        policy_digest = candidate_policy(dtype).digest
        profile_name = MODEL_PROFILES[dtype].rsplit("/", 1)[-1]
        for suite in suites:
            for group_id in _GROUP_ORDER:
                cached = kv_modes[group_id] == "contiguous"
                groups.append({
                    "runtime_dtype": dtype, "suite": suite, "group_id": group_id, "policy_digest": policy_digest,
                    "model_profile_sha256": REAL_PROFILE_AUTHORITIES[profile_name]["profile_sha256"],
                    "workload_digest": EXPECTED_SUITE_DIGESTS[suite], "input_digest": REAL_MATERIALIZED_INPUT_DIGESTS[suite],
                    "case_id": _CASE_IDS[suite],
                    "request_slots": [{"phase": phase, "iteration": index}
                                      for phase, count in (("warmup", warmups), ("measured", repetitions))
                                      for index in range(count)],
                    "query_tokens": [_PROMPT_TOKENS] + [1] * (_OUTPUT_TOKENS - 1) if cached else full_context.copy(),
                    "kv_context_tokens": full_context.copy() if cached else [0] * _OUTPUT_TOKENS,
                })
    plan = {
        "stage": stage, "groups": groups, "request_count": len(groups) * (warmups + repetitions),
        "initialization_count": len(groups), "protocol_sha256": PROTOCOL_SHA256,
        "token_rows": sum(sum(group["query_tokens"]) for group in groups) * (warmups + repetitions),
    }
    plan["plan_digest"] = sha256_json(plan)
    return plan


def _positive_duration(value: object) -> int:
    if type(value) is not int or not 1 <= value <= _MAX_DURATION_NS:
        raise NumericalEvidenceError("policy benchmark: elapsed nanoseconds must be positive integers")
    return value


def _unique_identifier(value: object, seen: set[str], label: str) -> None:
    if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value) or value in seen:
        raise NumericalEvidenceError(f"policy benchmark: {label} identifiers must be portable and unique")
    seen.add(value)


def _token_vector(value: object, expected: list[int]) -> bool:
    return isinstance(value, list) and len(value) == len(expected) and all(type(item) is int for item in value) and value == expected


def _check_request(record: Any, slot: dict[str, Any], group: dict[str, Any], request_ids: set[str]) -> tuple[int, str]:
    _require(isinstance(record, dict) and record.keys() == _REQUEST_FIELDS, "request fields differ")
    _require(record["phase"] == slot["phase"] and type(record["iteration"]) is int
             and record["iteration"] == slot["iteration"], "request phase or iteration order differs")
    _unique_identifier(record["request_id"], request_ids, "request")
    _require(type(record["prompt_tokens"]) is int and record["prompt_tokens"] == _PROMPT_TOKENS
             and type(record["output_tokens"]) is int and record["output_tokens"] == _OUTPUT_TOKENS
             and record["stop_reason"] == "length", "request did not complete the exact 256/64 workload")
    _require(type(record["draw_count"]) is int and record["draw_count"] == 0 and record["resources_released"] is True,
             "request must record zero greedy draws and resource release")
    _require(_token_vector(record["query_tokens"], group["query_tokens"])
             and _token_vector(record["kv_context_tokens"], group["kv_context_tokens"]), "query or KV token vector differs")
    digest = record["output_tokens_sha256"]
    if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
        raise NumericalEvidenceError("policy benchmark: request output token digest is invalid")
    return _positive_duration(record["elapsed_ns"]), digest


def check_policy_benchmark_timing(timing: object) -> dict[str, Any]:
    """Check the ordered timing matrix and derive a benchmark-substage estimate."""
    if (not isinstance(timing, dict) or timing.keys() != {"schema_version", "report_kind", "stage", "protocol_sha256", "groups"}
            or type(timing["schema_version"]) is not int or timing["schema_version"] != 1
            or timing["report_kind"] != TIMING_INPUT_KIND or timing["protocol_sha256"] != PROTOCOL_SHA256):
        raise NumericalEvidenceError("policy benchmark: timing input fields, kind or protocol differ")
    stage = timing["stage"]
    plan = build_policy_benchmark_plan(stage)
    measured_groups = timing["groups"]
    _require(isinstance(measured_groups, list) and len(measured_groups) == plan["initialization_count"],
             "incomplete benchmark group matrix")
    initializations: set[str] = set()
    requests: set[str] = set()
    output_digests: dict[tuple[str, str], str] = {}
    init_durations: list[int] = []
    group_bounds: dict[tuple[str, str], int] = {}
    request_subtotal = 0
    for group, measured in zip(plan["groups"], measured_groups, strict=True):
        _require(isinstance(measured, dict) and measured.keys() == _GROUP_IDENTITY_FIELDS | {
            "initialization_id", "initialization_ns", "requests",
        }, "benchmark group fields differ")
        _require(all(measured[field] == group[field] for field in _GROUP_IDENTITY_FIELDS), "benchmark group order or identity differs")
        _unique_identifier(measured["initialization_id"], initializations, "initialization")
        init_durations.append(_positive_duration(measured["initialization_ns"]))
        rows = measured["requests"]
        slots = group["request_slots"]
        _require(isinstance(rows, list) and len(rows) == len(slots), "incomplete benchmark request matrix")
        durations: list[int] = []
        parity_key = (group["runtime_dtype"], group["suite"])
        for row, slot in zip(rows, slots, strict=True):
            duration, digest = _check_request(row, slot, group, requests)
            _require(output_digests.setdefault(parity_key, digest) == digest,
                     "greedy output token digests differ within dtype and suite")
            durations.append(duration)
        request_subtotal += sum(durations)
        group_bounds[(group["runtime_dtype"], group["group_id"])] = 2 * max(durations)

    subtotal = sum(init_durations) + request_subtotal
    formal_estimate = None
    pilot_overrun = None
    if stage == TUNING_COST_PROBE:
        formal = build_policy_benchmark_plan(FORMAL_BENCHMARK)
        formal_estimate = 2 * max(init_durations) * formal["initialization_count"]
        formal_estimate += sum(group_bounds[(group["runtime_dtype"], group["group_id"])] * len(group["request_slots"])
                               for group in formal["groups"])
        pilot_overrun = subtotal > _PILOT_CAP_NS
    return {
        "scope": "benchmark-timing-only", "stage": stage, "request_count": plan["request_count"],
        "initialization_count": plan["initialization_count"], "token_rows": plan["token_rows"],
        "plan_digest": plan["plan_digest"], "observed_subtotal_ns": subtotal,
        "timing_input_digest": sha256_json(timing),
        "conditional_formal_benchmark_ns": formal_estimate, "pilot_subtotal_exceeds_cap": pilot_overrun,
        "gpu_authorized": False,
    }


def read_pinned_benchmark_input(path: Path, digest: str, *, label: str) -> object:
    """Read one bounded, externally pinned input for offline benchmark checks."""
    _require(_SHA256.fullmatch(digest) is not None, "an exact lowercase input SHA-256 pin is required")
    path = plain_path(_fs(Path(os.path.abspath(path))))
    before = path.lstat()
    _require(stat.S_ISREG(before.st_mode) and before.st_nlink == 1 and 0 < before.st_size <= _MAX_INPUT_BYTES,
             f"{label} must be a bounded ordinary file")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        opened = os.fstat(stream.fileno())
        _require(stat.S_ISREG(opened.st_mode) and opened.st_nlink == 1 and os.path.samestat(before, opened),
                 f"{label} changed before reading")
        raw = stream.read(_MAX_INPUT_BYTES + 1)
    _require(len(raw) == before.st_size and sha256_bytes(raw) == digest, f"{label} bytes differ from the pin")
    return strict_json(raw, label=label)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    plan = subcommands.add_parser("plan")
    plan.add_argument("stage", choices=_STAGES)
    check = subcommands.add_parser("check")
    check.add_argument("timing_input", type=Path)
    check.add_argument("--timing-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "plan":
            result = build_policy_benchmark_plan(args.stage)
        else:
            timing = read_pinned_benchmark_input(args.timing_input, args.timing_sha256, label="timing input")
            result = check_policy_benchmark_timing(timing)
            result["timing_input_sha256"] = args.timing_sha256
    except (OSError, ValueError) as exc:
        print(canonical_json_text({"status": "invalid_input", "error": str(exc), "gpu_authorized": False}), file=sys.stderr)
        return 1
    print(canonical_json_text(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
