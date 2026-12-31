"""CPU unit tests for V0.3 HardAdmission, watermarks, batched events, and Engine init checks."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest

from illm.domain.batched_events import (
    BatchedEvent,
    BatchedEventKind as BK,
    EVENT_CATALOG_V03,
    REQUIRED_PAYLOAD_FIELDS_V03,
)
from illm.domain.errors import ErrorCode, IllmError, TERMINAL_OUTCOMES, TerminalOutcome
from illm.engine.admission import AdmissionConfig, HardAdmission
from illm.engine.streaming import Engine
from illm.engine.streaming_contracts import GenerationRequest
from illm.metrics import build_streaming_metrics
from illm.sampling import SamplingSpec


ROOT = Path(__file__).resolve().parents[2]


def test_deadline_exceeded_terminal_constant_and_error_registry_intact() -> None:
    assert TerminalOutcome.DEADLINE_EXCEEDED.value == "DEADLINE_EXCEEDED"
    assert TERMINAL_OUTCOMES == ("FINISHED", "CANCELLED", "FAILED", "DEADLINE_EXCEEDED")
    assert ErrorCode.OVERLOADED.value == "OVERLOADED"
    assert ErrorCode.CONTEXT_LIMIT_EXCEEDED.value == "CONTEXT_LIMIT_EXCEEDED"


def test_admission_config_rejects_invalid_watermarks_and_bounds() -> None:
    with pytest.raises(IllmError) as exc:
        AdmissionConfig(max_queued_requests=4, low_watermark_requests=3, high_watermark_requests=2)
    assert exc.value.code is ErrorCode.INVALID_ARGUMENT

    with pytest.raises(IllmError) as exc:
        AdmissionConfig(max_queued_requests=4, low_watermark_requests=1, high_watermark_requests=5)
    assert exc.value.code is ErrorCode.INVALID_ARGUMENT

    with pytest.raises(IllmError) as exc:
        AdmissionConfig(max_queued_tokens=100, low_watermark_tokens=50, high_watermark_tokens=40)
    assert exc.value.code is ErrorCode.INVALID_ARGUMENT

    with pytest.raises(IllmError) as exc:
        AdmissionConfig(max_step_tokens=16, max_prefill_tokens_per_step=32)
    assert exc.value.code is ErrorCode.INVALID_ARGUMENT


def test_hard_admission_watermark_hysteresis_and_limits() -> None:
    cfg = AdmissionConfig(
        max_active_sequences=2,
        max_queued_requests=5,
        max_queued_tokens=100,
        max_step_tokens=32,
        max_prefill_tokens_per_step=16,
        capacity_tokens=64,
        low_watermark_requests=1,
        high_watermark_requests=3,
        low_watermark_tokens=20,
        high_watermark_tokens=60,
    )
    adm = HardAdmission(cfg)

    # Admit 1 and 2 (below high watermark 3)
    out1 = adm.admit(prompt_tokens=10, max_new_tokens=4, queued_requests=0, queued_tokens=0, active_requests=0, draining=False)
    assert out1.accepted and out1.enqueue_seq_no == 0 and not out1.overloaded_latched
    out2 = adm.admit(prompt_tokens=10, max_new_tokens=4, queued_requests=1, queued_tokens=10, active_requests=1, draining=False)
    assert out2.accepted and out2.enqueue_seq_no == 1 and not out2.overloaded_latched

    # Admit 3rd -> hits high_watermark_requests == 3 and latches
    out3 = adm.admit(prompt_tokens=10, max_new_tokens=4, queued_requests=2, queued_tokens=20, active_requests=2, draining=False)
    assert out3.accepted and out3.latch_changed and out3.overloaded_latched

    # Queue drops to 2 (still > low_watermark_requests=1) -> remains latched & rejects!
    with pytest.raises(IllmError) as latched:
        adm.admit(prompt_tokens=5, max_new_tokens=2, queued_requests=2, queued_tokens=15, active_requests=2, draining=False)
    assert latched.value.code is ErrorCode.OVERLOADED
    assert latched.value.details is not None
    assert "retry_after_ms" in latched.value.details

    # Queue drops to 1 (<= low_watermark_requests=1 and tokens <= 20) -> recovers and admits!
    out4 = adm.admit(prompt_tokens=5, max_new_tokens=2, queued_requests=1, queued_tokens=10, active_requests=2, draining=False)
    assert out4.accepted and not out4.overloaded_latched


def test_hard_admission_rejects_overlong_prompts_and_draining() -> None:
    adm = HardAdmission(
        AdmissionConfig(
            max_active_sequences=2,
            max_queued_requests=4,
            max_queued_tokens=200,
            max_step_tokens=32,
            max_prefill_tokens_per_step=16,
            capacity_tokens=64,
        )
    )
    with pytest.raises(IllmError) as prefill_exc:
        adm.admit(prompt_tokens=17, max_new_tokens=4, queued_requests=0, queued_tokens=0, active_requests=0, draining=False)
    assert prefill_exc.value.code is ErrorCode.CONTEXT_LIMIT_EXCEEDED

    with pytest.raises(IllmError) as ctx_exc:
        adm.admit(prompt_tokens=10, max_new_tokens=55, queued_requests=0, queued_tokens=0, active_requests=0, draining=False)
    assert ctx_exc.value.code is ErrorCode.CONTEXT_LIMIT_EXCEEDED

    with pytest.raises(IllmError) as drain_exc:
        adm.admit(prompt_tokens=4, max_new_tokens=4, queued_requests=0, queued_tokens=0, active_requests=0, draining=True)
    assert drain_exc.value.code is ErrorCode.OVERLOADED
    assert drain_exc.value.details is not None and drain_exc.value.details["reason"] == "ENGINE_DRAINING"


def test_batched_event_envelope_and_privacy_validation() -> None:
    assert set(REQUIRED_PAYLOAD_FIELDS_V03) == set(BK)
    wire_names = [kind.wire_name for kind in BK]
    assert len(wire_names) == len(set(wire_names))
    assert BK.SCHEDULER_PLAN_ROLLED_BACK.wire_name == "scheduler.plan_rolled_back"

    ev = BatchedEvent(
        producer="batched-engine",
        producer_seq_no=0,
        monotonic_ns=100,
        kind=BK.SCHEDULER_STEP,
        payload={
            "step_id": 0,
            "snapshot_version": 1,
            "policy": "fcfs_aging_v1",
            "plan_digest": "a" * 64,
            "budget_tokens_used": 4,
        },
    )
    assert ev.event_catalog == EVENT_CATALOG_V03
    roundtrip = BatchedEvent.from_dict(ev.to_dict())
    assert roundtrip == ev

    with pytest.raises(IllmError) as private_err:
        BatchedEvent(
            producer="batched-engine",
            producer_seq_no=1,
            monotonic_ns=101,
            kind=BK.REQUEST_ENQUEUED,
            payload={"request_id": "r1", "input_tokens": 2, "max_new_tokens": 2, "enqueue_seq_no": 0, "prompt": "secret"},
        )
    assert private_err.value.code is ErrorCode.CAPTURE_CORRUPT


def test_engine_rejects_batched_with_kv_none_and_budget_exceeded() -> None:
    with pytest.raises(IllmError) as unsupported_mode:
        Engine(kv_mode="none", batching_mode="continuous_sync", project_root=ROOT)
    assert unsupported_mode.value.code is ErrorCode.UNSUPPORTED

    with pytest.raises(IllmError) as unsupported_slots:
        Engine(kv_mode="none", max_active_sequences=2, project_root=ROOT)
    assert unsupported_slots.value.code is ErrorCode.UNSUPPORTED

    with pytest.raises(IllmError) as budget_err:
        Engine(
            kv_mode="contiguous",
            batching_mode="continuous_sync",
            max_active_sequences=4,
            memory_budget_bytes=1024,
            project_root=ROOT,
        )
    assert budget_err.value.code is ErrorCode.RESOURCE_EXHAUSTED


def test_preaccept_overlong_rejection_records_zero_accepted_observations() -> None:
    engine = Engine(
        kv_mode="contiguous",
        batching_mode="continuous_sync",
        max_active_sequences=2,
        max_queued_requests=4,
        max_queued_tokens=200,
        max_step_tokens=16,
        max_prefill_tokens_per_step=8,
        project_root=ROOT,
    )
    try:
        req = GenerationRequest(
            model_spec_id=engine.model_spec_id,
            input_token_ids=(1,) * 9,
            max_new_tokens=2,
            sampling=SamplingSpec(),
            request_id="too-long-prefill",
        )
        with pytest.raises(IllmError) as exc:
            engine.generate(req)
        assert exc.value.code is ErrorCode.CONTEXT_LIMIT_EXCEEDED
        metrics = build_streaming_metrics(engine.observations)
        assert metrics["request_totals"] == {"offered": 1, "accepted": 0, "preaccept": 1}
        outcomes = cast(dict[str, int], metrics["terminal_outcomes"])
        assert outcomes["DEADLINE_EXCEEDED"] == 0
    finally:
        assert engine.close()
