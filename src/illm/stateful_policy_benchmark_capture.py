"""Derive formal benchmark observations from archived R0 request events."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from illm.canonical import canonical_json_bytes
from illm.capture.policy_streaming import PolicyStreamingCaptureBundle
from illm.domain.errors import IllmError
from illm.domain.policy_events import PolicyStreamingEvent
from illm.domain.streaming_events import StreamingEventKind as K
from illm.metrics import RequestObservation
from illm.policy_cpu_numerical_contract import NumericalEvidenceError
from illm.reference_qualification import _fs
from illm.sampling import SamplingSpec
from illm.stateful_benchmark import CLIENT_TIMING_FIELDS


_SERVER_CLOCK = "host.perf_counter_ns"
_CLIENT_CLOCK = "benchmark-client.perf_counter_ns"
_FINISH_REASON = "MAX_NEW_TOKENS"


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise NumericalEvidenceError("policy benchmark capture: " + reason)


def _one(events: Sequence[PolicyStreamingEvent], label: str) -> PolicyStreamingEvent:
    _require(len(events) == 1, f"expected exactly one {label} event")
    return events[0]


def _client_pair(client_timing: Mapping[str, Any]) -> tuple[int, int]:
    _require(client_timing.keys() == CLIENT_TIMING_FIELDS and client_timing["clock_domain"] == _CLIENT_CLOCK,
             "client clock or timing fields differ")
    start, end = client_timing["send_ns"], client_timing["terminal_observed_ns"]
    _require(type(start) is int and type(end) is int and 0 <= start < end
             and type(client_timing["elapsed_ns"]) is int and client_timing["elapsed_ns"] == end - start,
             "client timestamps or elapsed time differ")
    return cast(int, start), cast(int, end)


def replay_policy_benchmark_capture(
    path: Path, *, manifest_digest: str, request_id: str, expected_query: Sequence[int], expected_kv: Sequence[int],
    identity: Mapping[str, Any], memory_plan: Mapping[str, Any], execution_binding: Mapping[str, Any],
    sampling: SamplingSpec, server_timings: Mapping[str, Any], client_timing: Mapping[str, Any],
    request_window: tuple[int, int] | None = None,
) -> RequestObservation:
    """Recompute a request-profile sample without inspecting the local device.

    Server times come from the sealed capture. Client times stay in their own
    clock domain and come from the benchmark record, since R0 observes the server.
    """
    try:
        capture = PolicyStreamingCaptureBundle.open_cuda_archive(_fs(path))
    except IllmError as exc:
        raise NumericalEvidenceError(f"policy benchmark capture: schema3 replay failed: {exc}") from exc
    manifest = capture.manifest
    _require(manifest["manifest_digest"] == manifest_digest and manifest["request_id"] == request_id,
             "capture manifest or request identity differs")
    _require(manifest["observation_profile"] == "request" and manifest["logical_terminal_outcome"] == "FINISHED"
             and manifest["terminal_outcome"] == "FINISHED", "capture must be a completed request profile")
    for field, expected in (("identity", identity), ("memory_plan", memory_plan), ("execution_binding", execution_binding),
                            ("sampling_spec", sampling.to_dict())):
        _require(canonical_json_bytes(manifest[field]) == canonical_json_bytes(dict(expected)),
                 f"capture {field} differs from its benchmark binding")
    _require(sampling.mode == "greedy", "formal capture requires greedy sampling")

    events: dict[K, list[PolicyStreamingEvent]] = defaultdict(list)
    for event in capture.events:
        events[event.kind].append(event)
    tokenized = _one(events[K.REQUEST_TOKENIZED], "tokenized")
    accepted = _one(events[K.REQUEST_ACCEPTED], "accepted")
    decided = _one(events[K.REQUEST_TERMINAL_DECIDED], "logical terminal")
    completed = _one(events[K.REQUEST_COMPLETED], "terminal-ready")
    tokens = events[K.REQUEST_OUTPUT_CHUNK]
    forwards = events[K.MODEL_FORWARD]
    forward_starts = events[K.MODEL_FORWARD_STARTED]
    forward_ends = events[K.MODEL_FORWARD_COMPLETED]
    count = len(expected_query)
    _require(count > 0 and len(expected_kv) == len(tokens) == len(forwards) == len(forward_starts) == len(forward_ends) == count,
             "capture does not cover every output and forward")
    _require(accepted.payload["input_tokens"] == expected_query[0] and accepted.payload["max_new_tokens"] == count,
             "accepted input or output length differs from the workload")
    _require(decided.payload.get("reason") == completed.payload["finish_reason"] == _FINISH_REASON
             and not events[K.REQUEST_CANCEL_REQUESTED], "capture finish reason differs from a natural length stop")
    _require(completed.payload.get("physical_cleanup_complete") is True and completed.payload.get("active_leases") == 0
             and completed.payload.get("pending_writes") == 0, "capture lacks terminal resource cleanup")

    accepted_ns = accepted.monotonic_ns
    tokenized_start, tokenized_end = tokenized.payload["started_ns"], tokenized.payload["ended_ns"]
    _require(0 <= tokenized_start <= tokenized_end <= tokenized.monotonic_ns <= accepted_ns,
             "tokenization and acceptance clocks disagree")
    if request_window is not None:
        started, ended = request_window
        _require(type(started) is int and type(ended) is int and 0 <= started <= tokenized_start
                 and completed.monotonic_ns <= ended,
                 "capture events fall outside their synchronized request window")
    token_ready: list[int] = []
    forward_times: list[int] = []
    previous_ready = accepted_ns
    for index, (token, start, end, forward) in enumerate(zip(tokens, forward_starts, forward_ends, forwards, strict=True)):
        payload = token.payload
        _require(payload["kv_valid_token_count"] == expected_kv[index]
                 and payload.get("next_output_position") == index + 1 and payload.get("rng_draws_consumed") == 0
                 and "draw_address" in payload and payload["draw_address"] is None,
                 "capture output KV or committed sampling state differs")
        duration = forward.payload.get("duration_ns")
        ready = payload["server_ready_ns"]
        _require(forward.payload["query_tokens"] == expected_query[index] and forward.payload["output_position"] == index
                 and forward.payload.get("evidence_kind") == "measured" and type(duration) is int
                 and duration == end.payload.get("duration_ns") and 0 <= duration <= end.monotonic_ns - start.monotonic_ns,
                 "capture measured forward does not match the archived launch and completion")
        _require(previous_ready < ready and forward.monotonic_ns <= ready <= token.monotonic_ns,
                 "capture token ready timestamp does not match its event boundary")
        token_ready.append(ready)
        forward_times.append(cast(int, duration))
        previous_ready = ready
    terminal_ns = completed.payload.get("server_terminal_ready_ns")
    _require(type(terminal_ns) is int and previous_ready < terminal_ns
             and decided.monotonic_ns <= terminal_ns <= completed.monotonic_ns,
             "capture terminal ready timestamp does not match its event boundary")
    terminal_ready = cast(int, terminal_ns)
    measured = {
        "clock_domain": _SERVER_CLOCK, "accepted_ns": accepted_ns, "token_ready_ns": token_ready,
        "terminal_ready_ns": terminal_ready, "tokenization_wall_time_ns": tokenized_end - tokenized_start,
        "per_forward_wall_time_ns": forward_times, "server_e2e_wall_time_ns": terminal_ready - accepted_ns,
        "critical_capture_event_drop_count": manifest["critical_event_drop_count"],
        "telemetry": "request", "evidence_kind": "measured",
    }
    _require(canonical_json_bytes(dict(server_timings)) == canonical_json_bytes(measured),
             "server timing record differs from replayed event clocks")
    client_send, client_terminal = _client_pair(client_timing)
    return RequestObservation(request_id, accepted_ns, tuple(token_ready), terminal_ready, "FINISHED", client_send,
                              client_terminal, None, _SERVER_CLOCK, _CLIENT_CLOCK)
