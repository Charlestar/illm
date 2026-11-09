"""Plan the frozen real correctness work and extrapolate supplied two-step timings.

The timing input is a normalized companion record. Raw oracle comparisons,
runtime provenance, occupancy and the full stage budget have independent gates.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from illm.canonical import canonical_json_text, sha256_json
from illm.domain.errors import IllmError
from illm.numerical_policy import candidate_policy, legacy_policy
from illm.policy_cpu_numerical_contract import NumericalEvidenceError
from illm.policy_inputs import validate_policy_inputs
from illm.reference_qualification import SOURCE_FIELDS, reference_source_identity
from illm.stateful_benchmark import REAL_PROFILE_AUTHORITIES
from illm.stateful_policy_benchmark_plan import read_pinned_benchmark_input
from illm.stateful_policy_gate_contract import (
    GPU_PILOT_CAP_NS, INPUT_BYTES_SHA256, POLICY_GPU_PROFILE_ID, POLICY_PROFILE_RUNTIME_IDS, PROTOCOL_SHA256,
    REAL_POLICY_MODEL_AUTHORITIES,
)
from illm.stateful_policy_real_golden import load_policy_real_golden, verify_policy_real_sequences


TIMING_INPUT_KIND = "illm-v02-policy-correctness-pilot-timing-input-v1"
_PATH_IDS = ("A", "B", "C", "D-native")
_PROFILE_HASHES = {row["runtime_dtype"]: row["profile_sha256"] for row in REAL_PROFILE_AUTHORITIES.values()}
_PILOT_STEPS = 2
_MAX_DURATION_NS = (1 << 63) - 1
# Both locked real ModelSpecs have the same vocabulary and EOS ID.
_VOCAB_SIZE = 151936
_EOS_TOKEN_ID = 151643
_SHA256 = re.compile(r"[0-9a-f]{64}")
_EXECUTION_ID = re.compile(r"[a-z0-9][a-z0-9._-]{0,127}")
_PATH_IDENTITY = (
    "runtime_dtype", "path_id", "policy_digest", "model_profile_sha256", "model_spec_id", "weight_manifest_digest",
)
_CASE_IDENTITY = ("case_id", "input_digest", "sampling_spec_digest")
_TIMING_FIELDS = {
    "schema_version", "report_kind", "protocol_sha256", "plan_digest", "source_identity",
    "environment_manifest_digest", "runtime_profile_id", "legacy_elementwise_compatibility", "paths", *_CASE_IDENTITY,
}
_PATH_FIELDS = {
    "execution_id", "output_selection", "hard_gate_result", "fence_status", "resources_released", "stop_reason", "steps",
    *_PATH_IDENTITY,
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise NumericalEvidenceError("policy correctness: " + message)


def _step_geometry(prompt_tokens: int, step: int, cached: bool) -> dict[str, int]:
    context = prompt_tokens + step
    cached_decode = cached and step > 0
    return {
        "query_tokens": 1 if cached_decode else context,
        "kv_context_tokens": context if cached else 0,
        "legal_attention_pairs": context if cached_decode else context * (context + 1) // 2,
    }


def _work(cases: Sequence[dict[str, Any]], cached: bool, step_limit: int) -> dict[str, int]:
    steps = [
        _step_geometry(len(case["input_token_ids"]), step, cached)
        for case in cases
        for step in range(min(case["max_new_tokens"], step_limit))
    ]
    return {
        "token_rows": sum(step["query_tokens"] for step in steps),
        "legal_attention_pairs": sum(step["legal_attention_pairs"] for step in steps),
    }


def build_policy_correctness_plan(input_path: Path) -> dict[str, Any]:
    """Compute the two-step pilot and formal maxima from the exact approved inputs."""
    raw_manifest = read_pinned_benchmark_input(input_path, INPUT_BYTES_SHA256, label="approved policy inputs")
    manifest = validate_policy_inputs(cast(Mapping[str, object], raw_manifest))
    real, _ = cast(list[dict[str, Any]], manifest.to_dict()["suites"])
    cases = real["cases"]
    first = cases[0]
    max_steps = max(case["max_new_tokens"] for case in cases)
    paths = []
    for dtype, (spec_id, weight_digest) in REAL_POLICY_MODEL_AUTHORITIES.items():
        policies = {"A": legacy_policy(dtype).digest, "B": candidate_policy(dtype).digest}
        for path_id in _PATH_IDS:
            cached = path_id == "C"
            full = _work(cases, cached, max_steps)
            paths.append({
                "runtime_dtype": dtype, "path_id": path_id,
                "policy_digest": policies.get("B" if cached else path_id), "model_profile_sha256": _PROFILE_HASHES[dtype],
                "model_spec_id": spec_id, "weight_manifest_digest": weight_digest,
                "pilot_steps": [_step_geometry(len(first["input_token_ids"]), step, cached) for step in range(_PILOT_STEPS)],
                "formal_context": "aligned-candidate-history" if path_id == "D-native" else "own-greedy-history",
                "formal_forward_max": full,
                "teacher_force_on_a_max": full.copy() if path_id in {"B", "C"} else None,
                # Selected-step forward geometry. This can overlap the full pass.
                "per_op_capture_max": _work(cases, cached, _PILOT_STEPS),
                "independent_replay_max": _work([first], cached, max_steps),
            })
    result: dict[str, Any] = {
        "scope": "correctness-work-plan-only", "protocol_sha256": PROTOCOL_SHA256,
        "input_bytes_sha256": INPUT_BYTES_SHA256, "input_manifest_digest": manifest.manifest_digest,
        "real_suite_digest": real["suite_digest"],
        "pilot_case": {field: first[field] for field in (*_CASE_IDENTITY, "input_token_ids", "max_new_tokens")},
        "real_cases": [{"case_id": case["case_id"], "input_digest": case["input_digest"],
                        "prompt_tokens": len(case["input_token_ids"]), "max_new_tokens": case["max_new_tokens"]}
                       for case in cases],
        "paths": paths, "gpu_authorized": False,
    }
    result["plan_digest"] = sha256_json(result)
    return result


def _check_steps(path: dict[str, Any], shapes: list[dict[str, int]], prompt: list[int]) -> tuple[list[int], int]:
    steps = path["steps"]
    _require(isinstance(steps, list) and len(steps) == _PILOT_STEPS, "pilot path needs two natural steps")
    output: list[int] = []
    elapsed = 0
    for index, (step, shape) in enumerate(zip(steps, shapes, strict=True)):
        _require(isinstance(step, dict) and step.keys() == shape.keys() | {
            "step_index", "context_token_ids", "output_token_id", "draw_count", "elapsed_ns",
        }, "step fields differ")
        _require(type(step["step_index"]) is int and step["step_index"] == index
                 and all(type(step[field]) is int and step[field] == value for field, value in shape.items()),
                 "step index, query, KV or attention geometry differs")
        context = step["context_token_ids"]
        _require(isinstance(context, list) and all(type(token) is int for token in context)
                 and context == prompt + output, "step must use its own committed greedy history")
        token = step["output_token_id"]
        _require(type(token) is int and 0 <= token < _VOCAB_SIZE
                 and type(step["draw_count"]) is int and step["draw_count"] == 0, "invalid greedy token or RNG count")
        _require(index > 0 or token != _EOS_TOKEN_ID, "natural EOS at output0 leaves the pilot incomplete")
        duration = step["elapsed_ns"]
        _require(type(duration) is int and 0 < duration <= _MAX_DURATION_NS, "step duration must be positive integer nanoseconds")
        output.append(token)
        elapsed += duration
    _require(path["stop_reason"] == ("eos" if output[-1] == _EOS_TOKEN_ID else "pilot_limit"), "pilot stop reason differs")
    return output, elapsed


def _scaled_bound(elapsed: int, pilot: dict[str, int], target: dict[str, int]) -> int:
    # The ceiling is applied after the safety factor, without floating point.
    return max((2 * elapsed * target[key] + pilot[key] - 1) // pilot[key] for key in pilot)


def check_correctness_pilot_timing(
    input_path: Path, timing_input: object, *, expected_source_identity: Mapping[str, str],
    expected_environment_manifest_digest: str,
) -> dict[str, Any]:
    """Check declared pilot coverage and derive conditional forward-time bounds."""
    plan = build_policy_correctness_plan(input_path)
    pilot = plan["pilot_case"]
    _require(expected_source_identity.keys() == SOURCE_FIELDS
             and all(isinstance(digest, str) and _SHA256.fullmatch(digest) for digest in expected_source_identity.values())
             and isinstance(expected_environment_manifest_digest, str) and _SHA256.fullmatch(expected_environment_manifest_digest)
             is not None, "externally supplied source and environment pins are required")
    if not isinstance(timing_input, dict) or timing_input.keys() != _TIMING_FIELDS:
        raise NumericalEvidenceError("policy correctness: timing input fields differ")
    _require(type(timing_input["schema_version"]) is int and timing_input["schema_version"] == 1
             and timing_input["report_kind"] == TIMING_INPUT_KIND and timing_input["protocol_sha256"] == PROTOCOL_SHA256
             and timing_input["plan_digest"] == plan["plan_digest"]
             and all(timing_input[key] == pilot[key] for key in _CASE_IDENTITY), "pilot kind, plan or case identity differs")
    _require(timing_input["source_identity"] == dict(expected_source_identity)
             and timing_input["environment_manifest_digest"] == expected_environment_manifest_digest
             and timing_input["runtime_profile_id"] == POLICY_PROFILE_RUNTIME_IDS[POLICY_GPU_PROFILE_ID],
             "pilot source or runtime binding differs")
    compatibility = timing_input["legacy_elementwise_compatibility"]
    _require(compatibility in ("pass", "fail"), "legacy elementwise report is missing")
    observed = timing_input["paths"]
    _require(isinstance(observed, list) and len(observed) == len(plan["paths"]), "incomplete pilot path matrix")

    execution_ids: set[str] = set()
    a_outputs: dict[str, list[int]] = {}
    summaries: list[dict[str, Any]] = []
    for path, expected in zip(observed, plan["paths"], strict=True):
        _require(isinstance(path, dict) and path.keys() == _PATH_FIELDS
                 and all(path[field] == expected[field] for field in _PATH_IDENTITY), "pilot path order or identity differs")
        execution_id = path["execution_id"]
        _require(isinstance(execution_id, str) and _EXECUTION_ID.fullmatch(execution_id) is not None
                 and execution_id not in execution_ids, "pilot execution IDs must be unique and portable")
        execution_ids.add(execution_id)
        _require(path["output_selection"] == "natural-greedy" and path["hard_gate_result"] == "pass"
                 and path["fence_status"] == "complete" and path["resources_released"] is True,
                 "pilot path reports a hard failure, forced output or unsafe cleanup")
        shapes = expected["pilot_steps"]
        outputs, elapsed = _check_steps(path, shapes, pilot["input_token_ids"])
        dtype = path["runtime_dtype"]
        if path["path_id"] == "A":
            a_outputs[dtype] = outputs
        elif path["path_id"] == "D-native":
            _require(outputs[0] == a_outputs[dtype][0], "D-native's second step does not align with the candidate context")
        else:
            _require(outputs == a_outputs[dtype], "A/B/C pilot prefixes differ")

        work = {"token_rows": sum(step["query_tokens"] for step in shapes),
                "legal_attention_pairs": sum(step["legal_attention_pairs"] for step in shapes)}
        teacher = expected["teacher_force_on_a_max"]
        summaries.append({
            **{field: path[field] for field in _PATH_IDENTITY}, "execution_id": execution_id, "pilot_elapsed_ns": elapsed,
            "formal_context": expected["formal_context"],
            "conditional_formal_forward_ns": _scaled_bound(elapsed, work, expected["formal_forward_max"]),
            "conditional_teacher_force_ns": None if teacher is None else _scaled_bound(elapsed, work, teacher),
            "conditional_independent_replay_ns": _scaled_bound(elapsed, work, expected["independent_replay_max"]),
        })

    subtotal = sum(path["pilot_elapsed_ns"] for path in summaries)
    result: dict[str, Any] = {
        "scope": "correctness-pilot-timing-only", "protocol_sha256": PROTOCOL_SHA256, "plan_digest": plan["plan_digest"],
        "timing_input_digest": sha256_json(timing_input), "source_identity": dict(expected_source_identity),
        "environment_manifest_digest": expected_environment_manifest_digest, "legacy_elementwise_compatibility": compatibility,
        "paths": summaries, "observed_forward_subtotal_ns": subtotal,
        "conditional_formal_forward_total_ns": sum(path["conditional_formal_forward_ns"] for path in summaries),
        "conditional_teacher_force_forward_ns": sum(path["conditional_teacher_force_ns"] or 0 for path in summaries),
        "conditional_correctness_total_ns": None, "pilot_subtotal_exceeds_cap": subtotal > GPU_PILOT_CAP_NS,
        "unestimated_costs": ["per-op-capture", "separate-d-native-trace", "independent-replay-selection-and-overhead",
                              "model-load-and-initialization", "transfer-and-export", "safe-teardown"],
        "gpu_authorized": False,
    }
    result["forecast_digest"] = sha256_json(result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    plan = subcommands.add_parser("plan")
    plan.add_argument("input_manifest", type=Path)
    check = subcommands.add_parser("check")
    check.add_argument("input_manifest", type=Path)
    check.add_argument("timing_input", type=Path)
    check.add_argument("--timing-sha256", required=True)
    check.add_argument("--source-root", type=Path, required=True)
    check.add_argument("--environment-manifest-digest", required=True)
    golden = subcommands.add_parser("golden", help="Verify the two released fixed-20 output authorities")
    golden.add_argument("input_manifest", type=Path)
    golden.add_argument("v01_release", type=Path)
    sequence = subcommands.add_parser("check-sequences", help="Compare ordered A/B/C sequence results to one authority")
    sequence.add_argument("input_manifest", type=Path)
    sequence.add_argument("v01_release", type=Path)
    sequence.add_argument("observed", type=Path)
    sequence.add_argument("--observed-sha256", required=True)
    sequence.add_argument("--runtime-dtype", required=True, choices=tuple(REAL_POLICY_MODEL_AUTHORITIES))
    archive = subcommands.add_parser("check-raw-decode", help="Replay one pinned fixed-20 native decode archive")
    archive.add_argument("input_manifest", type=Path)
    archive.add_argument("v01_release", type=Path)
    archive.add_argument("archive", type=Path)
    archive.add_argument("--archive-manifest-sha256", required=True)
    archive.add_argument("--source-root", type=Path)
    archive.add_argument("--reproduction", type=Path, help="Fixed-00 reproduction archive")
    archive.add_argument("--reproduction-manifest-sha256", help="External pin for the reproduction manifest bytes")
    archive.add_argument("--per-op", type=Path, help="Per-op capture archive")
    archive.add_argument("--per-op-manifest-sha256", help="External pin for the per-op manifest bytes")
    archive.add_argument("--per-op-reproduction", type=Path, help="Fixed-00 reproduction of the per-op archive")
    archive.add_argument("--per-op-reproduction-manifest-sha256", help="External pin for the per-op reproduction manifest bytes")
    archive.add_argument("--compatibility", type=Path, help="A-history teacher-forced compatibility archive")
    archive.add_argument("--compatibility-manifest-sha256", help="External pin for the compatibility manifest bytes")
    args = parser.parse_args(argv)
    try:
        if args.command == "plan":
            result = build_policy_correctness_plan(args.input_manifest)
        elif args.command == "check":
            timing = read_pinned_benchmark_input(args.timing_input, args.timing_sha256, label="correctness timing input")
            result = check_correctness_pilot_timing(
                args.input_manifest, timing, expected_source_identity=reference_source_identity(args.source_root),
                expected_environment_manifest_digest=args.environment_manifest_digest,
            )
            del result["forecast_digest"]
            result["timing_input_sha256"] = args.timing_sha256
            result["forecast_digest"] = sha256_json(result)
        elif args.command == "golden":
            result = load_policy_real_golden(args.input_manifest, args.v01_release)
        elif args.command == "check-sequences":
            observed = read_pinned_benchmark_input(args.observed, args.observed_sha256, label="real sequence results")
            _require(isinstance(observed, list), "real sequence results must be an ordered case array")
            result = verify_policy_real_sequences(
                args.input_manifest, args.v01_release, runtime_dtype=args.runtime_dtype,
                observed=cast(list[Mapping[str, object]], observed),
            )
        else:
            from illm.stateful_policy_decode_archive import verify_policy_real_decode_archive

            result = verify_policy_real_decode_archive(
                args.archive, manifest_sha256=args.archive_manifest_sha256, input_path=args.input_manifest,
                v01_release_root=args.v01_release,
                expected_source_identity=reference_source_identity(args.source_root) if args.source_root else None,
                reproduction_root=args.reproduction, reproduction_manifest_sha256=args.reproduction_manifest_sha256,
                per_op_root=args.per_op, per_op_manifest_sha256=args.per_op_manifest_sha256,
                compatibility_root=args.compatibility, compatibility_manifest_sha256=args.compatibility_manifest_sha256,
                per_op_reproduction_root=args.per_op_reproduction,
                per_op_reproduction_manifest_sha256=args.per_op_reproduction_manifest_sha256,
            )
    except (OSError, ValueError, IllmError) as exc:
        print(canonical_json_text({"status": "invalid_input", "error": str(exc), "gpu_authorized": False}), file=sys.stderr)
        return 1
    print(canonical_json_text(result))
    return 2 if result.get("hard_failure") is True else 0


if __name__ == "__main__":
    raise SystemExit(main())
