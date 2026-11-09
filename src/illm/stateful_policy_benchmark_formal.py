"""Derive V0.2 benchmark cells from the complete formal request matrix."""

from __future__ import annotations

import re
from collections.abc import Mapping
from itertools import islice, pairwise
from pathlib import Path
from typing import Any

from illm.canonical import sha256_json
from illm.metrics import RequestObservation, build_streaming_metrics
from illm.numerical_policy import candidate_policy
from illm.policy_cpu_numerical_contract import NumericalEvidenceError, plain_path
from illm.reference_qualification import _fs
from illm.sampling import SamplingSpec
from illm.stateful_benchmark import CLIENT_TIMING_FIELDS, GROUPS, RESOURCE_FIELDS, SERVER_TIMING_FIELDS, _comparison, _group_summary
from illm.stateful_policy_benchmark_allocator import PolicyMemoryAuthority, compare_benchmark_allocator
from illm.stateful_policy_benchmark_capture import replay_policy_benchmark_capture
from illm.stateful_policy_benchmark_plan import FORMAL_BENCHMARK, build_policy_benchmark_plan
from illm.stateful_policy_gate_contract import METRIC_REGISTRY_DIGEST, POLICY_BENCHMARK_REPORT_KIND, PROTOCOL_SHA256
from illm.stateful_policy_memory_projection import _read_pinned_object, project_policy_memory


_GROUPS = {name: (mode, telemetry) for name, mode, telemetry, _ in GROUPS}
_SHA256 = re.compile(r"[0-9a-f]{64}")
_MAX_NS = (1 << 63) - 1
_SCOPED_RESULT = "formal-policy-benchmark-observation-replay"
# Both real V0.1 model profiles carry this canonical tokenizer-spec identity.
_REAL_TOKENIZER_DIGEST = "e14f0b0445b5fa49758860c20a7ad12200f65a1f23d144b6ac0afbab16fc765b"
_SAMPLING = SamplingSpec(actual_seed=7)
_REQUEST_FIELDS = {
    "request_id", "output_token_ids", "resource_status", "server_timings", "client_timing",
    "capture_manifest_digest", "intervals",
}


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise NumericalEvidenceError("formal policy benchmark: " + reason)


def _closed(value: object, fields: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or value.keys() != fields:
        raise NumericalEvidenceError(f"formal policy benchmark: {label} fields differ")
    return value


def _uint(value: object) -> bool:
    return type(value) is int and 0 <= value <= _MAX_NS


def _observation(
    request_id: str, server: dict[str, Any], client: dict[str, Any], telemetry: str,
    allocator: Mapping[str, Any],
) -> RequestObservation:
    accepted = server["accepted_ns"]
    ready = server["token_ready_ns"]
    terminal = server["terminal_ready_ns"]
    forwards = server["per_forward_wall_time_ns"]
    _require(server["clock_domain"] == "host.perf_counter_ns" and server["telemetry"] == telemetry
             and server["evidence_kind"] == "measured" and type(server["critical_capture_event_drop_count"]) is int
             and server["critical_capture_event_drop_count"] == 0, "server clock, telemetry or drop evidence differs")
    _require(_uint(accepted) and _uint(terminal) and isinstance(ready, list)
             and len(ready) == 64 and all(_uint(stamp) for stamp in ready),
             "server timeline requires 64 integer token timestamps")
    _require(allocator["started_ns"] <= accepted and terminal <= allocator["terminal_and_capture_ready_ns"]
             and all(left < right for left, right in pairwise([accepted, *ready, terminal]))
             and _uint(server["server_e2e_wall_time_ns"]) and server["server_e2e_wall_time_ns"] == terminal - accepted,
             "server timeline lies outside its request window or is unordered")
    tokenization = server["tokenization_wall_time_ns"]
    _require(_uint(tokenization) and tokenization <= accepted - allocator["started_ns"]
             and isinstance(forwards, list) and len(forwards) == 64 and all(_uint(duration) for duration in forwards)
             and sum(forwards) <= terminal - accepted, "tokenization or forward duration exceeds its server interval")
    send, received = client["send_ns"], client["terminal_observed_ns"]
    _require(client["clock_domain"] == "benchmark-client.perf_counter_ns"
             and _uint(send) and _uint(received) and send < received
             and _uint(client["elapsed_ns"]) and client["elapsed_ns"] == received - send,
             "client timestamps must form an independent ordered interval")
    return RequestObservation(
        request_id, accepted, tuple(ready), terminal, "FINISHED", send, received, None,
        server["clock_domain"], client["clock_domain"],
    )


def _check_intervals(value: object, allocator: Mapping[str, Any], capture: bool) -> None:
    intervals = _closed(value, {"cuda_event_elapsed_ns", "transfer", "cpu", "export"}, "measurement intervals")
    elapsed = intervals["cuda_event_elapsed_ns"]
    start, end = allocator["started_ns"], allocator["ended_ns"]
    _require(_uint(elapsed) and 0 < elapsed <= end - start, "CUDA event duration lies outside its synchronized window")
    for kind in ("transfer", "cpu", "export"):
        spans = intervals[kind]
        _require(isinstance(spans, list) and len(spans) <= 4096, f"{kind} intervals must be a bounded list")
        _require(kind != "export" or bool(spans) == capture, "export intervals must match capture mode")
        previous_start = start
        latest_end = allocator["terminal_and_capture_ready_ns"] if kind == "export" else end
        for span in spans:
            _require(isinstance(span, list) and len(span) == 2 and all(_uint(stamp) for stamp in span)
                     and previous_start <= span[0] <= span[1] <= latest_end, f"{kind} interval lies outside its request window")
            previous_start = span[0]


def _token_ids(value: object, *, count: int, vocab: int, eos: int | None = None) -> list[int]:
    if (not isinstance(value, list) or len(value) != count
            or any(type(token) is not int or not 0 <= token < vocab or token == eos for token in value)):
        raise NumericalEvidenceError("formal policy benchmark: token IDs violate length, vocabulary or EOS")
    return value


def _model_facts(
    authority: PolicyMemoryAuthority, dtype: str, binding: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    metadata = authority.model_metadata
    spec = _read_pinned_object(metadata / "model-spec.json", authority.expected_spec_sha256)
    weights = _read_pinned_object(metadata / "weight-load-manifest.json", authority.expected_weight_manifest_sha256)
    projection = project_policy_memory(
        authority.model_profile, metadata, expected_spec_sha256=authority.expected_spec_sha256,
        expected_weight_manifest_sha256=authority.expected_weight_manifest_sha256,
        memory_budget_bytes=authority.memory_budget_bytes,
    )
    policy = candidate_policy(dtype)
    plans = {}
    for mode in projection["projections"]:
        plans[mode["kv_mode"]] = {
            **mode["base_plan"], "schema_version": 2, "numerical_policy": policy.to_dict(),
            "numerical_policy_digest": policy.digest, "compute_dtype": "fp32",
            "sidecar_bytes": mode["sidecar_bytes"], "prefix_scratch_bytes": mode["prefix_scratch_bytes"],
            "headroom_bytes": mode["headroom_bytes"], "required_bytes": mode["required_bytes"],
            "execution_binding": dict(binding), "execution_binding_digest": sha256_json(dict(binding)),
            "evidence_kind": "static_conservative_estimate",
        }
    model = {
        "model_spec_id": spec["spec_id"], "weights_digest": weights["weights_digest"],
        "load_manifest_digest": weights["manifest_digest"], "tokenizer_digest": _REAL_TOKENIZER_DIGEST,
        "vocab_size": spec["vocab_size"], "eos_token_id": spec["eos_token_id"],
    }
    return model, plans


def _group_capture_identity(
    identity: Mapping[str, Any], model: Mapping[str, Any], *, mode: str, dtype: str,
) -> dict[str, Any]:
    return {
        "engine_version": identity["engine_version"], "git_commit": identity["git_commit"], "git_dirty": False,
        "toolchain_digest": identity["execution_binding"]["toolchain"]["manifest_digest"], "toolchain_bound": True,
        "device": "cuda:0", "dtype": dtype, "kv_mode": mode, "memory_plan_evidence_kind": "static_conservative_estimate",
        **{key: model[key] for key in ("model_spec_id", "weights_digest", "load_manifest_digest", "tokenizer_digest")},
    }


def _verify_request(
    captures: Path, raw: object, timing: Mapping[str, Any], allocator: Mapping[str, Any],
    *, telemetry: str, model: Mapping[str, Any], capture_identity: Mapping[str, Any],
    memory_plan: Mapping[str, Any], binding: Mapping[str, Any], capture_ids: set[str],
) -> tuple[dict[str, Any], RequestObservation, list[int]]:
    request = _closed(raw, _REQUEST_FIELDS, "raw request")
    request_id = timing["request_id"]
    _require(request["request_id"] == request_id, "raw request order or ID differs from the timing matrix")
    tokens = _token_ids(request["output_token_ids"], count=64, vocab=model["vocab_size"], eos=model["eos_token_id"])
    _require(sha256_json({"token_ids": tokens}) == timing["output_tokens_sha256"], "output token IDs differ from the timing digest")
    resources = _closed(request["resource_status"], RESOURCE_FIELDS, "resource baseline")
    _require(all(type(value) is int and value == 0 for value in resources.values()), "request failed to return resources to baseline")
    server = _closed(request["server_timings"], SERVER_TIMING_FIELDS, "server timing")
    client = _closed(request["client_timing"], CLIENT_TIMING_FIELDS, "client timing")
    observed = _observation(request_id, server, client, telemetry, allocator)
    capture = telemetry == "request"
    _check_intervals(request["intervals"], allocator, capture)
    pin = request["capture_manifest_digest"]
    if capture:
        if not isinstance(pin, str) or _SHA256.fullmatch(pin) is None:
            raise NumericalEvidenceError("formal policy benchmark: request telemetry requires a capture manifest digest")
        capture_ids.add(request_id)
        replayed = replay_policy_benchmark_capture(
            captures / request_id, manifest_digest=pin, request_id=request_id, expected_query=timing["query_tokens"],
            expected_kv=timing["kv_context_tokens"], identity=capture_identity, memory_plan=memory_plan,
            execution_binding=binding, sampling=_SAMPLING, server_timings=server, client_timing=client,
            request_window=(allocator["started_ns"], allocator["terminal_and_capture_ready_ns"]),
        )
        _require(replayed == observed, "capture observation differs from the raw request clocks")
    else:
        _require(pin is None, "telemetry-off request contains a capture claim")
    group_record = {
        "phase": timing["phase"], "client_timing": client, "server_timings": server,
        "query_tokens_per_step": timing["query_tokens"], "gpu_memory": allocator["gpu_memory"],
    }
    return group_record, observed, tokens


def derive_formal_benchmark(
    captures_root: Path, *, timing_input: object, allocator_input: object, request_input: object,
    memory_authorities: Mapping[str, PolicyMemoryAuthority], identity: Mapping[str, Any],
) -> dict[str, Any]:
    """Replay the frozen 160-slot matrix using data captured by a separate producer."""
    if not isinstance(timing_input, dict) or timing_input.get("stage") != FORMAL_BENCHMARK:
        raise NumericalEvidenceError("formal policy benchmark: formal matrix is required")
    allocator = compare_benchmark_allocator(timing_input, allocator_input, memory_authorities)
    assert isinstance(allocator_input, dict)
    plan = build_policy_benchmark_plan(FORMAL_BENCHMARK)
    raw = _closed(request_input, {"schema_version", "groups", "materialized_input_token_ids"}, "raw request matrix")
    raw_groups = raw["groups"]
    _require(type(raw["schema_version"]) is int and raw["schema_version"] == 1 and isinstance(raw_groups, list)
             and len(raw_groups) == plan["initialization_count"], "raw matrix schema or group coverage differs")
    inputs = _closed(raw["materialized_input_token_ids"], {"tuning", "heldout"}, "materialized input")
    captures = plain_path(_fs(captures_root))
    _require(captures.is_dir(), "capture root must be a plain directory")
    binding = identity["execution_binding"]
    model_facts = {dtype: _model_facts(authority, dtype, binding) for dtype, authority in memory_authorities.items()}
    capture_ids: set[str] = set()
    outputs: dict[str, list[int]] = {}
    cells: dict[str, dict[str, Any]] = {}
    for timing, counters, raw_group, peaks in zip(
        timing_input["groups"], allocator_input["groups"], raw_groups, allocator["groups"], strict=True,
    ):
        group = _closed(raw_group, {"initialization_id", "requests"}, "raw request group")
        _require(group["initialization_id"] == timing["initialization_id"] and isinstance(group["requests"], list)
                 and len(group["requests"]) == len(timing["requests"]), "raw group order or request coverage differs")
        _require(counters["monotonic_domain"] == "host.perf_counter_ns", "allocator and server clocks must share the host domain")
        dtype, suite, group_id = timing["runtime_dtype"], timing["suite"], timing["group_id"]
        mode, telemetry = _GROUPS[group_id]
        cell_id = f"{dtype}-{suite}"
        model, plans = model_facts[dtype]
        prompt = _token_ids(inputs[suite], count=256, vocab=model["vocab_size"])
        _require(sha256_json({"token_ids": prompt}) == timing["input_digest"], "materialized input differs from the approved workload")
        capture_identity = _group_capture_identity(identity, model, mode=mode, dtype=dtype)
        group_records: list[dict[str, Any]] = []
        measured: list[RequestObservation] = []
        for request, slot, window in zip(group["requests"], timing["requests"], counters["requests"], strict=True):
            record, observation, tokens = _verify_request(
                captures, request, slot, window, telemetry=telemetry, model=model, capture_identity=capture_identity,
                memory_plan=plans[mode], binding=binding, capture_ids=capture_ids,
            )
            _require(outputs.setdefault(cell_id, tokens) == tokens, "complete output IDs differ within one dtype and suite")
            group_records.append(record)
            if slot["phase"] == "measured":
                measured.append(observation)
        metrics = build_streaming_metrics(measured)
        _require(metrics["registry_digest"] == METRIC_REGISTRY_DIGEST, "metric registry differs")
        summary = _group_summary(group_id, group_records, metrics)
        summary.update(
            initialization_ns=timing["initialization_ns"], allocator=peaks, memory_plan_digest=sha256_json(plans[mode]),
            timing_group_digest=sha256_json(timing), allocator_group_digest=sha256_json(counters),
            raw_group_digest=sha256_json(group),
        )
        if cell_id not in cells:
            cells[cell_id] = {
                "schema_version": 1, "report_kind": POLICY_BENCHMARK_REPORT_KIND, "scope": _SCOPED_RESULT,
                "runtime_dtype": dtype, "suite": suite, "protocol_sha256": PROTOCOL_SHA256,
                "metric_registry_digest": METRIC_REGISTRY_DIGEST, "workload_digest": timing["workload_digest"],
                "input_digest": timing["input_digest"], "policy_digest": timing["policy_digest"],
                "sampling_spec_digest": _SAMPLING.digest, "git_commit": identity["git_commit"],
                "engine_version": identity["engine_version"],
                "model_profile_sha256": timing["model_profile_sha256"], "model": model,
                "execution_binding_digest": sha256_json(dict(binding)), "source_identity": identity["source_identity"],
                "hardware_digest": identity["hardware"]["hardware_digest"],
                "driver_digest": identity["hardware"]["driver_digest"],
                "output_tokens_sha256": sha256_json({"token_ids": outputs[cell_id]}),
                "runtime_provenance_verified": False, "qualification_granted": False, "groups": [],
            }
        cells[cell_id]["groups"].append(summary)

    children = list(islice(captures.iterdir(), len(capture_ids) + 1))
    _require({child.name for child in children} == capture_ids and all(plain_path(child).is_dir() for child in children),
             "capture directory inventory differs from request telemetry slots")
    for cell in cells.values():
        groups = {group["group_id"]: group for group in cell["groups"]}
        pairs = {
            "telemetry_overhead": (("none-off", "none-request"), ("contiguous-off", "contiguous-request")),
            "kv_baseline": (("none-off", "contiguous-off"), ("none-request", "contiguous-request")),
        }
        for kind, pair_ids in pairs.items():
            cell[kind] = _comparison(kind, [(left, groups[left], right, groups[right]) for left, right in pair_ids],
                                     evidence_scope=_SCOPED_RESULT)
        cell["report_digest"] = sha256_json(cell)
    result = {
        "scope": _SCOPED_RESULT, "status": "pass", "stage": FORMAL_BENCHMARK, "plan_digest": plan["plan_digest"],
        "request_count": plan["request_count"], "initialization_count": plan["initialization_count"],
        "token_rows": plan["token_rows"], "capture_count": len(capture_ids), "cell_reports": cells,
        "timing_input_digest": allocator["timing_input_digest"], "allocator_input_digest": allocator["allocator_input_digest"],
        "request_input_digest": sha256_json(raw), "runtime_provenance_verified": False,
        "qualification_granted": False, "gpu_authorized": False,
    }
    result["verification_digest"] = sha256_json(result)
    return result
