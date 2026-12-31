from __future__ import annotations

from typing import Any

import pytest

from illm.domain.errors import ErrorCode, IllmError
from illm.observability import R0TraceResult, export_chrome_trace, replay_engine_r0_trace


def _ev(
    seq: int,
    ns: int,
    kind: str,
    payload: dict[str, Any],
    *,
    producer: str = "batched-engine",
    clock_domain: str = "host.perf_counter_ns",
    replay_critical: bool = True,
) -> dict[str, Any]:
    return {
        "event_envelope_version": 1,
        "event_catalog": "illm-batched-v03-v1",
        "producer": producer,
        "producer_seq_no": seq,
        "monotonic_ns": ns,
        "clock_domain": clock_domain,
        "kind": kind,
        "kind_code": 3200,
        "replay_critical": replay_critical,
        "payload": payload,
    }


def _sample_multidomain_events() -> list[dict[str, Any]]:
    return [
        _ev(0, 10_000, "request.enqueued", {"request_id": "req-1", "input_tokens": 8, "max_new_tokens": 2, "enqueue_seq_no": 0}),
        _ev(1, 11_000, "scheduler.step", {"step_id": 0, "snapshot_version": 1, "policy": "fcfs_aging_v1", "plan_digest": "a" * 64, "budget_tokens_used": 8}),
        _ev(2, 12_000, "scheduler.request_selected", {"step_id": 0, "request_id": "req-1", "group_kind": "mixed", "reason": "SELECTED_FCFS", "compute_tokens": 8}),
        _ev(3, 13_000, "scheduler.batch_formed", {"step_id": 0, "group_id": "grp-0", "group_kind": "mixed", "request_ids": ["req-1"], "total_compute_tokens": 8}),
        _ev(4, 14_000, "kv.request_lease_acquired", {
            "transaction_id": "tx-1",
            "request_id": "req-1",
            "request_lease_id": "lease-1",
            "extent_id": "ext-1",
            "handles": [{"page_id": 0, "allocation_epoch": 0}],
        }),
        _ev(5, 15_000, "model.forward_started", {"request_id": "req-1", "phase": "PREFILLING", "output_position": 0, "query_tokens": 8, "context_tokens": 8}),
        # CUDA device track with independent clock domain (smaller absolute monotonic_ns than host!)
        _ev(
            0,
            500,
            "cuda.kernel_launch",
            {"request_id": "req-1", "group_id": "grp-0", "extent_id": "ext-1", "duration_ns": 2500},
            producer="cuda-stream",
            clock_domain="cuda.device",
            replay_critical=False,
        ),
        _ev(6, 20_000, "model.forward_completed", {"request_id": "req-1", "phase": "PREFILLING", "output_position": 0, "query_tokens": 8, "context_tokens": 8}),
    ]


def test_r0_trace_validates_per_domain_monotonicity_and_drop_warnings() -> None:
    events = _sample_multidomain_events()
    res = replay_engine_r0_trace(events, manifest={"replay_capability": "R1", "finalized": True})
    assert isinstance(res, R0TraceResult)
    assert res.mode == "R0"
    assert res.replay_capability == "R1"
    assert res.events_validated == len(events)
    assert res.clock_domains == ("host.perf_counter_ns", "cuda.device")
    assert res.warnings == ()

    # Non-critical drops / truncation must warn and NEVER upgrade capability
    res_drops = replay_engine_r0_trace(
        events,
        manifest={
            "replay_capability": "R1",
            "finalized": True,
            "truncated": False,
            "noncritical_event_drop_count": 3,
            "critical_event_drop_count": 0,
        },
    )
    assert res_drops.replay_capability == "R0"
    assert any("non-critical" in w for w in res_drops.warnings)

    res_trunc = replay_engine_r0_trace(
        events,
        manifest={
            "replay_capability": "R0",
            "finalized": True,
            "truncated": True,
            "truncation_reason": "max_bundle_bytes",
            "noncritical_event_drop_count": 0,
            "critical_event_drop_count": 0,
        },
    )
    assert res_trunc.replay_capability == "R0"
    assert any("truncated" in w for w in res_trunc.warnings)

    # Filter by step_id and request_id
    filtered = replay_engine_r0_trace(events, request_id="req-1", step_id=0)
    assert filtered.displayed_events == 2
    assert replay_engine_r0_trace(events, step_id=0).displayed_events == 3


def test_r0_trace_rejects_seq_gap_duplicate_and_same_domain_time_regression() -> None:
    events = _sample_multidomain_events()

    # Duplicate producer_seq_no
    dup_events = [events[0], _ev(0, 10_500, "scheduler.step", {"step_id": 0})]
    with pytest.raises(IllmError) as dup_exc:
        replay_engine_r0_trace(dup_events)
    assert dup_exc.value.code is ErrorCode.CAPTURE_CORRUPT

    # Undeclared gap in producer_seq_no
    gap_events = [events[0], events[2]]
    with pytest.raises(IllmError) as gap_exc:
        replay_engine_r0_trace(gap_events)
    assert gap_exc.value.code is ErrorCode.CAPTURE_CORRUPT

    # Same-domain monotonic_ns regression
    reg_events = [
        events[0],
        _ev(1, 9_000, "scheduler.step", {"step_id": 0}),
    ]
    with pytest.raises(IllmError) as reg_exc:
        replay_engine_r0_trace(reg_events)
    assert reg_exc.value.code is ErrorCode.CAPTURE_CORRUPT


def test_chrome_trace_export_isolates_clock_domains_and_emits_causal_flows() -> None:
    events = _sample_multidomain_events()
    trace = export_chrome_trace(
        events,
        metadata={"bundle_id": "test-bundle"},
        clock_snapshots=[{"host_monotonic_ns": 15_000, "cuda_ns": 450, "uncertainty_ns": 500}],
    )
    assert trace["displayTimeUnit"] == "ns"
    assert trace["metadata"]["cross_domain_subtraction_forbidden"] is True
    assert trace["metadata"]["clock_domains"] == ["host.perf_counter_ns", "cuda.device"]

    trace_events = trace["traceEvents"]
    proc_names = {
        ev["args"]["clock_domain"]: ev["pid"]
        for ev in trace_events
        if ev["ph"] == "M" and ev["name"] == "process_name"
    }
    assert proc_names == {"host.perf_counter_ns": 1, "cuda.device": 2}

    # Same-domain matched pair (model.forward_started -> model.forward_completed) emits "X" duration span
    forward_spans = [
        ev for ev in trace_events if ev["ph"] == "X" and ev["name"] == "model.forward"
    ]
    assert len(forward_spans) == 1
    assert forward_spans[0]["pid"] == 1
    assert forward_spans[0]["args"]["duration_ns"] == 5000
    assert forward_spans[0]["args"]["duration_source"] == "same_clock_domain_pair"

    # CUDA self-reported event lives on pid=2 and never subtracts from host timestamps
    cuda_spans = [ev for ev in trace_events if ev["pid"] == 2 and ev["ph"] == "X"]
    assert len(cuda_spans) == 1
    assert cuda_spans[0]["args"]["clock_domain"] == "cuda.device"
    assert cuda_spans[0]["args"]["duration_ns"] == 2500

    # Causal flow edges ("s" and "f") link Request -> Step -> Batch -> KV Extent and cross-domain CUDA
    flow_starts = [ev for ev in trace_events if ev["ph"] == "s"]
    flow_finishes = [ev for ev in trace_events if ev["ph"] == "f"]
    assert len(flow_starts) == len(flow_finishes)
    assert len(flow_starts) >= 4
    assert any(ev["args"]["cross_domain"] is True for ev in flow_starts)


def test_chrome_trace_never_subtracts_cross_domain_start_end_pair() -> None:
    events = [
        _ev(0, 50_000, "model.forward_started", {"request_id": "req-1", "phase": "PREFILLING", "output_position": 0}, clock_domain="host.perf_counter_ns"),
        _ev(0, 1_000, "model.forward_completed", {"request_id": "req-1", "phase": "PREFILLING", "output_position": 0}, producer="cuda-stream", clock_domain="cuda.device"),
    ]
    trace = export_chrome_trace(events)
    trace_events = trace["traceEvents"]
    # Must NOT produce any "X" duration span across mismatched clock domains
    assert [ev for ev in trace_events if ev["ph"] == "X"] == []
    instants = [ev for ev in trace_events if ev["ph"] == "i"]
    assert {ev["name"] for ev in instants} == {"model.forward_started", "model.forward_completed"}
    assert {ev["pid"] for ev in instants} == {1, 2}

    # Forbidden raw token_ids rejected
    with pytest.raises(IllmError) as exc:
        export_chrome_trace([_ev(0, 100, "request.enqueued", {"request_id": "req-1", "token_ids": [1, 2]})])
    assert exc.value.code is ErrorCode.CAPTURE_CORRUPT
