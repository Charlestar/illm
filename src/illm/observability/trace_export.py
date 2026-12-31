"""Pure, torch-free V0.8 R0 trace validator and Chrome Trace JSON exporter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from illm.domain.batched_events import validate_no_forbidden_v07_keys
from illm.domain.errors import ErrorCode, IllmError

__all__ = [
    "R0TraceResult",
    "export_chrome_trace",
    "replay_engine_r0_trace",
]

_FLOW_ANCHOR_DOMAIN_NOTE = "timestamps across distinct clock_domains are never subtracted"


@dataclass(frozen=True, slots=True)
class R0TraceResult:
    mode: str
    replay_capability: str
    events_validated: int
    displayed_events: int
    clock_domains: tuple[str, ...]
    warnings: tuple[str, ...]
    events: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "replay_capability": self.replay_capability,
            "events_validated": self.events_validated,
            "displayed_events": self.displayed_events,
            "clock_domains": list(self.clock_domains),
            "warnings": list(self.warnings),
            "events": list(self.events),
        }


def _event_to_dict(item: Mapping[str, Any] | Any) -> dict[str, Any]:
    if isinstance(item, Mapping):
        raw = {str(k): v for k, v in item.items()}
    elif hasattr(item, "to_dict") and callable(item.to_dict):
        raw_obj = item.to_dict()
        if not isinstance(raw_obj, Mapping):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "event.to_dict() must return a mapping")
        raw = {str(k): v for k, v in raw_obj.items()}
    else:
        raise IllmError(ErrorCode.CAPTURE_CORRUPT, "event item must be a mapping or expose to_dict()")
    validate_no_forbidden_v07_keys(raw, path="event")
    return raw


def _extract_event_envelope(raw: Mapping[str, Any]) -> tuple[str, int, int, str, str, dict[str, Any]]:
    producer = raw.get("producer")
    if not isinstance(producer, str) or not producer:
        raise IllmError(ErrorCode.CAPTURE_CORRUPT, "event producer must be a nonempty string")

    seq_val = raw.get("producer_seq_no", raw.get("seq_no"))
    if type(seq_val) is not int or seq_val < 0:
        raise IllmError(
            ErrorCode.CAPTURE_CORRUPT,
            "event producer_seq_no/seq_no must be a nonnegative integer",
            {"producer": producer},
        )

    monotonic_ns = raw.get("monotonic_ns")
    if type(monotonic_ns) is not int or monotonic_ns < 0:
        raise IllmError(
            ErrorCode.CAPTURE_CORRUPT,
            "event monotonic_ns must be a nonnegative integer",
            {"producer": producer, "seq_no": seq_val},
        )

    clock_domain = raw.get("clock_domain", "host.perf_counter_ns")
    if not isinstance(clock_domain, str) or not clock_domain:
        raise IllmError(
            ErrorCode.CAPTURE_CORRUPT,
            "event clock_domain must be a nonempty string",
            {"producer": producer, "seq_no": seq_val},
        )

    kind = raw.get("kind")
    if not isinstance(kind, str) or not kind:
        raise IllmError(
            ErrorCode.CAPTURE_CORRUPT,
            "event kind must be a nonempty string",
            {"producer": producer, "seq_no": seq_val},
        )

    payload = raw.get("payload")
    if not isinstance(payload, Mapping):
        raise IllmError(
            ErrorCode.CAPTURE_CORRUPT,
            "event payload must be an object",
            {"producer": producer, "seq_no": seq_val},
        )
    return producer, seq_val, monotonic_ns, clock_domain, kind, dict(payload)


def _matches_filters(
    payload: Mapping[str, Any],
    *,
    request_id: str | None,
    step_id: int | None,
) -> bool:
    if request_id is not None:
        req_match = payload.get("request_id") == request_id
        if not req_match:
            for list_key in ("request_ids", "selected_request_ids", "deferred_request_ids", "reserved_request_ids"):
                vals = payload.get(list_key)
                if isinstance(vals, (list, tuple)) and request_id in vals:
                    req_match = True
                    break
        if not req_match:
            return False

    if step_id is not None:
        ev_step = payload.get("step_id", payload.get("arrival_step"))
        if ev_step != step_id:
            return False

    return True


def replay_engine_r0_trace(
    events: Iterable[Mapping[str, Any] | Any],
    *,
    manifest: Mapping[str, Any] | None = None,
    request_id: str | None = None,
    step_id: int | None = None,
    allow_truncated: bool = True,
) -> R0TraceResult:
    """Validate ordered R0 event stream across clock domains and report explicit warnings."""
    if type(allow_truncated) is not bool:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "allow_truncated must be bool")
    if request_id is not None and (not isinstance(request_id, str) or not request_id):
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "request_id filter must be a nonempty string")
    if step_id is not None and (type(step_id) is not int or step_id < 0):
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "step_id filter must be a nonnegative integer")

    warnings: list[str] = []
    declared_cap = "R0"
    truncated = False
    noncritical_drops = 0
    critical_drops = 0
    finalized = True

    if manifest is not None:
        if not isinstance(manifest, Mapping):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "manifest must be a mapping")
        raw_cap = manifest.get("replay_capability")
        if isinstance(raw_cap, str) and raw_cap in {"R0", "R1", "NON_REPLAYABLE"}:
            declared_cap = raw_cap
        truncated = bool(manifest.get("truncated", False))
        finalized = bool(manifest.get("finalized", True))
        raw_noncrit = manifest.get("noncritical_event_drop_count", 0)
        raw_crit = manifest.get("critical_event_drop_count", 0)
        if type(raw_noncrit) is not int or raw_noncrit < 0:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "manifest noncritical_event_drop_count is invalid")
        if type(raw_crit) is not int or raw_crit < 0:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "manifest critical_event_drop_count is invalid")
        noncritical_drops = raw_noncrit
        critical_drops = raw_crit

        if truncated:
            if not allow_truncated:
                raise IllmError(
                    ErrorCode.CAPTURE_INCOMPLETE,
                    "truncated capture rejected when allow_truncated is False",
                    {"truncation_reason": manifest.get("truncation_reason")},
                )
            reason = manifest.get("truncation_reason") or "quota_or_incomplete"
            warnings.append(f"capture truncated ({reason}); R1 state replay unavailable")
        if noncritical_drops > 0:
            warnings.append(f"non-critical telemetry events dropped: {noncritical_drops}")
        if critical_drops > 0:
            warnings.append(f"replay-critical events dropped: {critical_drops}")
        if not finalized:
            warnings.append("capture is unfinalized (quarantine/incomplete inspection only)")

    # Never upgrade replay_capability; downgrade R1 -> R0 if drops/truncation/unfinalized exist.
    effective_cap = declared_cap
    if effective_cap == "R1" and (truncated or noncritical_drops > 0 or critical_drops > 0 or not finalized):
        effective_cap = "R0"

    last_seq_by_producer: dict[str, int] = {}
    last_ns_by_producer_domain: dict[tuple[str, str], int] = {}
    domains_seen: list[str] = []
    domains_set: set[str] = set()
    validated_count = 0
    filtered_events: list[dict[str, Any]] = []

    for item in events:
        raw = _event_to_dict(item)
        producer, seq_no, monotonic_ns, clock_domain, kind, payload = _extract_event_envelope(raw)

        prev_seq = last_seq_by_producer.get(producer)
        if prev_seq is not None:
            if seq_no <= prev_seq:
                raise IllmError(
                    ErrorCode.CAPTURE_CORRUPT,
                    "producer_seq_no regressed or duplicated in R0 event stream",
                    {
                        "anomaly": "duplicate_or_out_of_order",
                        "producer": producer,
                        "expected_seq_no": prev_seq + 1,
                        "actual_seq_no": seq_no,
                    },
                )
            if seq_no > prev_seq + 1:
                replay_critical = bool(raw.get("replay_critical", True))
                gap_msg = f"producer_seq_no gap for {producer}: expected {prev_seq + 1}, got {seq_no}"
                if allow_truncated and (
                    truncated
                    or critical_drops > 0
                    or (noncritical_drops > 0 and not replay_critical)
                ):
                    warnings.append(gap_msg)
                else:
                    raise IllmError(
                        ErrorCode.CAPTURE_CORRUPT,
                        "producer_seq_no gap in R0 event stream",
                        {
                            "anomaly": "gap",
                            "producer": producer,
                            "expected_seq_no": prev_seq + 1,
                            "actual_seq_no": seq_no,
                        },
                    )
        elif seq_no > 0:
            gap_msg = f"producer_seq_no starts at {seq_no} (missing 0..{seq_no - 1}) for {producer}"
            if allow_truncated and (truncated or noncritical_drops > 0 or critical_drops > 0):
                warnings.append(gap_msg)
            else:
                raise IllmError(
                    ErrorCode.CAPTURE_CORRUPT,
                    "producer_seq_no does not start at 0",
                    {"anomaly": "gap", "producer": producer, "expected_seq_no": 0, "actual_seq_no": seq_no},
                )
        last_seq_by_producer[producer] = seq_no

        dom_key = (producer, clock_domain)
        prev_ns = last_ns_by_producer_domain.get(dom_key)
        if prev_ns is not None and monotonic_ns < prev_ns:
            raise IllmError(
                ErrorCode.CAPTURE_CORRUPT,
                "monotonic_ns regressed within clock_domain",
                {
                    "anomaly": "monotonic_ns_regression",
                    "producer": producer,
                    "clock_domain": clock_domain,
                    "prev_ns": prev_ns,
                    "actual_ns": monotonic_ns,
                },
            )
        last_ns_by_producer_domain[dom_key] = monotonic_ns

        if clock_domain not in domains_set:
            domains_set.add(clock_domain)
            domains_seen.append(clock_domain)

        if kind == "capture.truncated" and not truncated:
            warnings.append(
                f"capture.truncated event recorded ({payload.get('reason', 'truncated')})"
            )
            if effective_cap == "R1":
                effective_cap = "R0"

        validated_count += 1
        if _matches_filters(payload, request_id=request_id, step_id=step_id):
            filtered_events.append(raw)

    return R0TraceResult(
        mode="R0",
        replay_capability=effective_cap,
        events_validated=validated_count,
        displayed_events=len(filtered_events),
        clock_domains=tuple(domains_seen),
        warnings=tuple(warnings),
        events=tuple(filtered_events),
    )


def _category_for_kind(kind: str) -> str:
    if "." in kind:
        return kind.split(".", 1)[0]
    return kind


def _track_id_for_event(kind: str, payload: Mapping[str, Any]) -> str:
    req_id = payload.get("request_id")
    if isinstance(req_id, str) and req_id:
        return f"request:{req_id}"
    if kind.startswith("scheduler.") or kind.startswith("attention.") or kind.startswith("queue."):
        return "scheduler"
    if kind.startswith("kv."):
        return "kv_cache"
    return "engine"


def _span_correlation_key(kind: str, payload: Mapping[str, Any]) -> tuple[str, tuple[Any, ...]] | None:
    req_id = payload.get("request_id")
    if kind == "model.forward_started":
        return "end", ("model.forward", req_id, payload.get("output_position"), payload.get("phase"))
    if kind == "model.forward_completed":
        return "match", ("model.forward", req_id, payload.get("output_position"), payload.get("phase"))
    if kind == "kv.write_started":
        return "end", ("kv.write", req_id, payload.get("write_id"))
    if kind in {"kv.write_committed", "kv.write_aborted"}:
        return "match", ("kv.write", req_id, payload.get("write_id"))
    if kind == "kv.inflight_access_started":
        return "end", ("kv.inflight", payload.get("ticket_id"), payload.get("extent_id"))
    if kind == "kv.inflight_access_finished":
        return "match", ("kv.inflight", payload.get("ticket_id"), payload.get("extent_id"))
    if kind == "sampling.started":
        return "end", ("sampling", req_id, payload.get("output_position"))
    if kind in {"sampling.selected", "sampling.failed"}:
        return "match", ("sampling", req_id, payload.get("output_position"))
    return None


def _causal_ids_for_event(
    kind: str,
    payload: Mapping[str, Any],
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Return (source_keys_to_consume, target_keys_to_register) modeling Request -> Step -> Batch -> KV."""
    sources: list[tuple[str, str]] = []
    targets: list[tuple[str, str]] = []

    req_id = payload.get("request_id")
    step_id = payload.get("step_id")
    group_id = payload.get("group_id")
    tx_id = payload.get("transaction_id")
    extent_id = payload.get("extent_id")

    req_ids_list: list[str] = []
    if isinstance(req_id, str) and req_id:
        req_ids_list.append(req_id)
    for key in ("request_ids", "selected_request_ids"):
        vals = payload.get(key)
        if isinstance(vals, (list, tuple)):
            for item in vals:
                if isinstance(item, str) and item and item not in req_ids_list:
                    req_ids_list.append(item)

    extent_ids_list: list[str] = []
    if isinstance(extent_id, str) and extent_id:
        extent_ids_list.append(extent_id)
    ext_vals = payload.get("extent_ids")
    if isinstance(ext_vals, (list, tuple)):
        for item in ext_vals:
            if isinstance(item, str) and item and item not in extent_ids_list:
                extent_ids_list.append(item)

    page_ids_list: list[int] = []
    handles = payload.get("handles")
    if isinstance(handles, (list, tuple)):
        for h in handles:
            if isinstance(h, Mapping) and type(h.get("page_id")) is int:
                page_ids_list.append(h["page_id"])

    if kind.startswith("request."):
        for rid in req_ids_list:
            sources.append(("request", rid))
            targets.append(("request", rid))
    elif kind == "scheduler.step":
        if type(step_id) is int:
            targets.append(("step", str(step_id)))
    elif kind in {"scheduler.request_selected", "scheduler.request_deferred", "scheduler.prefill_chunk_planned"}:
        if type(step_id) is int:
            sources.append(("step", str(step_id)))
        for rid in req_ids_list:
            sources.append(("request", rid))
            targets.append(("request", rid))
        if type(step_id) is int:
            targets.append(("step", str(step_id)))
    elif kind in {"scheduler.batch_formed", "attention.plan_v2_built"}:
        if type(step_id) is int:
            sources.append(("step", str(step_id)))
        for rid in req_ids_list:
            sources.append(("request", rid))
        if isinstance(group_id, str) and group_id:
            sources.append(("group", group_id))
            targets.append(("group", group_id))
    elif kind in {"scheduler.chunk_committed", "scheduler.chunk_aborted"}:
        if type(step_id) is int:
            sources.append(("step", str(step_id)))
        for rid in req_ids_list:
            sources.append(("request", rid))
            targets.append(("request", rid))
    elif kind.startswith("kv."):
        for rid in req_ids_list:
            sources.append(("request", rid))
            targets.append(("request", rid))
        if type(step_id) is int:
            sources.append(("step", str(step_id)))
        if isinstance(group_id, str) and group_id:
            sources.append(("group", group_id))
        if isinstance(tx_id, str) and tx_id:
            sources.append(("transaction", tx_id))
            targets.append(("transaction", tx_id))
        for eid in extent_ids_list:
            sources.append(("extent", eid))
            targets.append(("extent", eid))
        for pid in page_ids_list:
            sources.append(("page", str(pid)))
            targets.append(("page", str(pid)))
    else:
        for rid in req_ids_list:
            sources.append(("request", rid))
            targets.append(("request", rid))
        if type(step_id) is int:
            sources.append(("step", str(step_id)))
            targets.append(("step", str(step_id)))
        if isinstance(group_id, str) and group_id:
            sources.append(("group", group_id))
            targets.append(("group", group_id))

    return sources, targets


def export_chrome_trace(
    events: Iterable[Mapping[str, Any] | Any],
    *,
    metadata: Mapping[str, Any] | None = None,
    clock_snapshots: Iterable[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Export canonical events into Chrome Trace JSON with strict CPU/CUDA clock-domain isolation."""
    clean_metadata: dict[str, Any] = {}
    if metadata is not None:
        if not isinstance(metadata, Mapping):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "metadata must be a mapping")
        clean_metadata = {str(k): v for k, v in metadata.items()}
        validate_no_forbidden_v07_keys(clean_metadata, path="metadata")

    snapshots_list: list[dict[str, Any]] = []
    if clock_snapshots is not None:
        for snap in clock_snapshots:
            if not isinstance(snap, Mapping):
                raise IllmError(ErrorCode.INVALID_ARGUMENT, "clock_snapshot must be a mapping")
            clean_snap = {str(k): v for k, v in snap.items()}
            validate_no_forbidden_v07_keys(clean_snap, path="clock_snapshot")
            snapshots_list.append(clean_snap)

    normalized: list[tuple[str, int, int, str, str, dict[str, Any], dict[str, Any]]] = []
    last_ns_by_producer_domain: dict[tuple[str, str], int] = {}
    domains_in_order: list[str] = ["host.perf_counter_ns"]
    domains_seen = {"host.perf_counter_ns"}

    for item in events:
        raw = _event_to_dict(item)
        producer, seq_no, monotonic_ns, clock_domain, kind, payload = _extract_event_envelope(raw)
        dom_key = (producer, clock_domain)
        prev_ns = last_ns_by_producer_domain.get(dom_key)
        if prev_ns is not None and monotonic_ns < prev_ns:
            raise IllmError(
                ErrorCode.CAPTURE_CORRUPT,
                "monotonic_ns regressed within clock_domain during trace export",
                {
                    "producer": producer,
                    "clock_domain": clock_domain,
                    "prev_ns": prev_ns,
                    "actual_ns": monotonic_ns,
                },
            )
        last_ns_by_producer_domain[dom_key] = monotonic_ns
        if clock_domain not in domains_seen:
            domains_seen.add(clock_domain)
            domains_in_order.append(clock_domain)
        normalized.append((producer, seq_no, monotonic_ns, clock_domain, kind, payload, raw))

    pid_by_domain: dict[str, int] = {
        domain: idx + 1 for idx, domain in enumerate(domains_in_order)
    }
    tid_by_pid_track: dict[tuple[int, str], int] = {}
    next_tid_by_pid: dict[int, int] = {}

    trace_events: list[dict[str, Any]] = []
    for domain, pid in pid_by_domain.items():
        if any(ev[3] == domain for ev in normalized):
            trace_events.append(
                {
                    "name": "process_name",
                    "ph": "M",
                    "pid": pid,
                    "tid": 0,
                    "args": {"name": domain, "clock_domain": domain},
                }
            )

    def _get_tid(pid: int, track: str) -> int:
        key = (pid, track)
        tid = tid_by_pid_track.get(key)
        if tid is None:
            tid = next_tid_by_pid.get(pid, 1)
            next_tid_by_pid[pid] = tid + 1
            tid_by_pid_track[key] = tid
            trace_events.append(
                {
                    "name": "thread_name",
                    "ph": "M",
                    "pid": pid,
                    "tid": tid,
                    "args": {"name": track},
                }
            )
        return tid

    # Open spans keyed by (clock_domain, correlation_key) -> (pid, tid, start_ns, kind, payload, args)
    open_spans: dict[tuple[str, tuple[Any, ...]], tuple[int, int, int, str, dict[str, Any], dict[str, Any]]] = {}
    # Causal anchors keyed by (kind_ns, id_str) -> (pid, tid, ts_us, monotonic_ns, clock_domain)
    causal_anchors: dict[tuple[str, str], tuple[int, int, float, int, str]] = {}
    flow_seq = 0

    def _emit_flow(
        src_anchor: tuple[int, int, float, int, str],
        dst_pid: int,
        dst_tid: int,
        dst_ts_us: float,
        dst_ns: int,
        dst_domain: str,
        *,
        source_key: tuple[str, str],
        target_key: tuple[str, str],
    ) -> None:
        nonlocal flow_seq
        flow_seq += 1
        flow_id = flow_seq
        src_pid, src_tid, src_ts_us, src_ns, src_domain = src_anchor
        cross_domain = src_domain != dst_domain
        flow_args: dict[str, Any] = {
            "source_key": f"{source_key[0]}:{source_key[1]}",
            "target_key": f"{target_key[0]}:{target_key[1]}",
            "source_clock_domain": src_domain,
            "target_clock_domain": dst_domain,
            "cross_domain": cross_domain,
            "source_monotonic_ns": src_ns,
            "target_monotonic_ns": dst_ns,
        }
        if cross_domain:
            flow_args["clock_uncertainty_note"] = _FLOW_ANCHOR_DOMAIN_NOTE
            if snapshots_list:
                flow_args["clock_snapshots"] = snapshots_list
        trace_events.append(
            {
                "name": f"flow:{source_key[0]}->{target_key[0]}",
                "cat": "causality",
                "ph": "s",
                "id": flow_id,
                "ts": src_ts_us,
                "pid": src_pid,
                "tid": src_tid,
                "args": flow_args,
            }
        )
        trace_events.append(
            {
                "name": f"flow:{source_key[0]}->{target_key[0]}",
                "cat": "causality",
                "ph": "f",
                "bp": "e",
                "id": flow_id,
                "ts": dst_ts_us,
                "pid": dst_pid,
                "tid": dst_tid,
                "args": flow_args,
            }
        )

    for producer, seq_no, monotonic_ns, clock_domain, kind, payload, _raw in normalized:
        pid = pid_by_domain[clock_domain]
        track = _track_id_for_event(kind, payload)
        tid = _get_tid(pid, track)
        ts_us = monotonic_ns / 1000.0
        cat = _category_for_kind(kind)

        base_args: dict[str, Any] = {
            "producer": producer,
            "producer_seq_no": seq_no,
            "monotonic_ns": monotonic_ns,
            "clock_domain": clock_domain,
            "payload": payload,
        }

        if kind == "clock_snapshot":
            snapshots_list.append(
                {
                    "clock_domain": clock_domain,
                    "monotonic_ns": monotonic_ns,
                    **payload,
                }
            )

        # Handle span pairing strictly within the same clock_domain
        corr = _span_correlation_key(kind, payload)
        emitted_as_span = False
        if corr is not None:
            role, corr_key = corr
            span_map_key = (clock_domain, corr_key)
            if role == "end":
                open_spans[span_map_key] = (pid, tid, monotonic_ns, kind, payload, base_args)
                emitted_as_span = True
            elif role == "match" and span_map_key in open_spans:
                start_pid, start_tid, start_ns, start_kind, _start_payload, start_args = open_spans.pop(span_map_key)
                if monotonic_ns >= start_ns:
                    dur_ns = monotonic_ns - start_ns
                    span_name = corr_key[0]
                    trace_events.append(
                        {
                            "name": str(span_name),
                            "cat": cat,
                            "ph": "X",
                            "ts": start_ns / 1000.0,
                            "dur": dur_ns / 1000.0,
                            "pid": start_pid,
                            "tid": start_tid,
                            "args": {
                                **base_args,
                                "start_kind": start_kind,
                                "end_kind": kind,
                                "start_monotonic_ns": start_ns,
                                "end_monotonic_ns": monotonic_ns,
                                "duration_ns": dur_ns,
                                "duration_source": "same_clock_domain_pair",
                            },
                        }
                    )
                    emitted_as_span = True
                else:
                    # Fallback to separate instant events if end < start (should be blocked earlier)
                    trace_events.append(
                        {
                            "name": start_kind,
                            "cat": cat,
                            "ph": "i",
                            "s": "t",
                            "ts": start_ns / 1000.0,
                            "pid": start_pid,
                            "tid": start_tid,
                            "args": start_args,
                        }
                    )

        if not emitted_as_span:
            duration_ns = payload.get("duration_ns")
            if type(duration_ns) is int and duration_ns >= 0:
                trace_events.append(
                    {
                        "name": kind,
                        "cat": cat,
                        "ph": "X",
                        "ts": ts_us,
                        "dur": duration_ns / 1000.0,
                        "pid": pid,
                        "tid": tid,
                        "args": {
                            **base_args,
                            "duration_ns": duration_ns,
                            "duration_source": "self_reported_same_domain",
                        },
                    }
                )
            elif (
                kind == "request.tokenized"
                and type(payload.get("started_ns")) is int
                and type(payload.get("ended_ns")) is int
                and payload["ended_ns"] >= payload["started_ns"]
            ):
                dur_ns = payload["ended_ns"] - payload["started_ns"]
                trace_events.append(
                    {
                        "name": kind,
                        "cat": cat,
                        "ph": "X",
                        "ts": payload["started_ns"] / 1000.0,
                        "dur": dur_ns / 1000.0,
                        "pid": pid,
                        "tid": tid,
                        "args": {
                            **base_args,
                            "duration_ns": dur_ns,
                            "duration_source": "same_clock_domain_fields",
                        },
                    }
                )
            else:
                trace_events.append(
                    {
                        "name": kind,
                        "cat": cat,
                        "ph": "i",
                        "s": "t",
                        "ts": ts_us,
                        "pid": pid,
                        "tid": tid,
                        "args": base_args,
                    }
                )

        # Causal flow edges (Request -> Step -> Batch -> KV Page/Extent)
        sources, targets = _causal_ids_for_event(kind, payload)
        linked_pairs: set[tuple[tuple[str, str], tuple[str, str]]] = set()
        for src_key in sources:
            anchor = causal_anchors.get(src_key)
            if anchor is None:
                continue
            target_key = targets[0] if targets else src_key
            pair = (src_key, target_key)
            if pair in linked_pairs:
                continue
            linked_pairs.add(pair)
            if anchor[0] == pid and anchor[1] == tid and anchor[3] == monotonic_ns and src_key == target_key:
                continue
            _emit_flow(
                anchor,
                pid,
                tid,
                ts_us,
                monotonic_ns,
                clock_domain,
                source_key=src_key,
                target_key=target_key,
            )

        for tgt_key in targets:
            causal_anchors[tgt_key] = (pid, tid, ts_us, monotonic_ns, clock_domain)

    # Flush any unpaired open spans (e.g., cross-domain start without same-domain end) as instant events
    for (_dom, _corr), (s_pid, s_tid, s_ns, s_kind, _s_payload, s_args) in open_spans.items():
        trace_events.append(
            {
                "name": s_kind,
                "cat": _category_for_kind(s_kind),
                "ph": "i",
                "s": "t",
                "ts": s_ns / 1000.0,
                "pid": s_pid,
                "tid": s_tid,
                "args": {**s_args, "unpaired_cross_domain_or_incomplete": True},
            }
        )

    out_metadata: dict[str, Any] = {
        **clean_metadata,
        "clock_domains": list(pid_by_domain.keys()),
        "clock_domain_pids": pid_by_domain,
        "cross_domain_subtraction_forbidden": True,
        "clock_snapshots": snapshots_list,
    }
    return {
        "traceEvents": trace_events,
        "displayTimeUnit": "ns",
        "metadata": out_metadata,
    }
