"""Gate 2 empirical probes and regression tests for V0.6 chunked prefill."""

from __future__ import annotations

import threading
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
import torch

from illm.capture.schedule import ScheduleCaptureBundle, ScheduleCaptureSession
from illm.domain.batched_events import BatchedEvent, BatchedEventKind as BK
from illm.domain.errors import ErrorCode, IllmError
from illm.engine.streaming import Engine
from illm.engine.streaming_contracts import (
    GenerationRequest,
    GenerationResult,
    TerminalChunk,
    TokenChunk,
)
from illm.executor.fence import CompletionFence
from illm.model.spec import ModelError
from illm.sampling import SamplingSpec
from illm.scheduler.continuous import (
    ChunkPolicyV1,
    ChunkRangeSpec,
    DecisionReasonV1 as R,
    DecisionRecord,
    DecodeReservationV1,
    ExecutionGroupSpec,
    SchedulePlanV1,
)
from illm.scheduler.preemption import PreemptionIntentV1


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module", autouse=True)
def _single_torch_thread() -> Generator[None, None, None]:
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


def _req(
    engine: Engine,
    request_id: str,
    *,
    input_ids: tuple[int, ...],
    max_new_tokens: int = 4,
    sampling: SamplingSpec | None = None,
) -> GenerationRequest:
    return GenerationRequest(
        model_spec_id=engine.model_spec_id,
        input_token_ids=input_ids,
        max_new_tokens=max_new_tokens,
        sampling=sampling or SamplingSpec(),
        request_id=request_id,
        telemetry="off",
    )


def _assert_clean_paged_engine(engine: Engine) -> None:
    status = engine.resource_status
    assert status
    assert set(status.values()) == {0}
    paged = engine.paged_status
    assert paged is not None
    assert paged["free_pages"] == paged["num_pages"]
    assert paged["reserved_pages"] == 0
    assert paged["allocated_pages"] == 0
    assert paged["pending_free_pages"] == 0


class _DelayedFence(CompletionFence):
    def __init__(self, base: CompletionFence) -> None:
        self.base = base
        self.entered = threading.Event()
        self.release = threading.Event()

    def wait(self) -> None:
        self.entered.set()
        if not self.release.wait(timeout=10):
            raise RuntimeError("delayed fence timed out")
        self.base.wait()

    def is_complete(self) -> bool | None:
        return self.base.is_complete() if self.release.is_set() else False

    @property
    def succeeded(self) -> bool | None:
        return self.base.succeeded if self.release.is_set() else None


@pytest.mark.parametrize("chunk_size", [1, 3, 4, 5, 9])  # {1, page_size-1, page_size, page_size+1, 2*page_size+1}
def test_v06_gate2_boundary_chunk_sizes_and_prompt_lengths_parity(chunk_size: int) -> None:
    page_size = 4
    oracle = Engine(kv_mode="contiguous", batching_mode="single_request", project_root=ROOT)
    full_eng = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=2,
        max_queued_requests=4,
        max_queued_tokens=256,
        max_step_tokens=64,
        max_prefill_tokens_per_step=64,
        page_size_tokens=page_size,
        max_kv_pages=16,
        poison_free_slots=True,
        prefill_mode="full",
        project_root=ROOT,
    )
    chunked_eng = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=2,
        max_queued_requests=4,
        max_queued_tokens=256,
        max_step_tokens=32,
        max_prefill_tokens_per_step=16,
        page_size_tokens=page_size,
        max_kv_pages=16,
        poison_free_slots=True,
        prefill_mode="chunked",
        chunk_size_tokens=chunk_size,
        project_root=ROOT,
    )
    try:
        prompts: list[tuple[str, tuple[int, ...], int]] = [
            ("len1", (1,), 1),
            ("len4", (1, 10, 11, 12), 3),
            ("len5", (1, 10, 11, 12, 13), 4),
            ("len17", tuple(1 + i for i in range(17)), 5),
        ]
        samplings: list[tuple[str, SamplingSpec]] = [
            ("greedy", SamplingSpec(actual_seed=0)),
            ("sample", SamplingSpec(mode="sample", temperature=0.9, top_k=16, top_p=0.92, actual_seed=12345)),
        ]
        for p_name, p_ids, max_new in prompts:
            for s_name, samp in samplings:
                rid = f"c{chunk_size}-{p_name}-{s_name}"
                exp_o = oracle.generate(_req(oracle, rid, input_ids=p_ids, max_new_tokens=max_new, sampling=samp))
                exp_f = full_eng.generate(_req(full_eng, rid, input_ids=p_ids, max_new_tokens=max_new, sampling=samp))
                got = chunked_eng.generate(_req(chunked_eng, rid, input_ids=p_ids, max_new_tokens=max_new, sampling=samp))
                assert got.output_token_ids == exp_o.output_token_ids == exp_f.output_token_ids
                assert got.text == exp_o.text == exp_f.text
                assert got.actual_seed == exp_o.actual_seed
                assert got.next_output_position == exp_o.next_output_position
                assert got.rng_draws_consumed == exp_o.rng_draws_consumed
                assert got.committed_draw_addresses == exp_o.committed_draw_addresses
        _assert_clean_paged_engine(chunked_eng)
    finally:
        assert oracle.close()
        assert full_eng.close()
        assert chunked_eng.close()


def test_v06_gate2_active_prefilling_does_not_starve_under_decode_saturation() -> None:
    """Regression: an active PREFILLING request deferred by decode saturation must age and make forward progress."""
    aging_threshold = 2
    engine = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=4,
        max_queued_requests=8,
        max_queued_tokens=256,
        max_step_tokens=2,
        max_prefill_tokens_per_step=2,
        page_size_tokens=4,
        max_kv_pages=16,
        poison_free_slots=True,
        aging_threshold_steps=aging_threshold,
        prefill_mode="chunked",
        chunk_size_tokens=2,
        project_root=ROOT,
    )
    try:
        d0_tok = threading.Event()
        d1_tok = threading.Event()

        def run_decode(rid: str, ev: threading.Event, seed: int) -> GenerationResult:
            term: TerminalChunk | None = None
            for ch in engine.stream(_req(engine, rid, input_ids=(1, 10 + seed), max_new_tokens=16)):
                if isinstance(ch, TokenChunk):
                    ev.set()
                elif isinstance(ch, TerminalChunk):
                    term = ch
            assert term is not None
            return term.result

        with ThreadPoolExecutor(max_workers=3) as pool:
            f0 = pool.submit(run_decode, "d0", d0_tok, 1)
            f1 = pool.submit(run_decode, "d1", d1_tok, 2)
            assert d0_tok.wait(timeout=10) and d1_tok.wait(timeout=10)
            fp = pool.submit(
                engine.generate,
                _req(engine, "p-starve", input_ids=(1, 30, 31, 32, 33, 34, 35), max_new_tokens=2),
            )
            r0, r1, rp = f0.result(), f1.result(), fp.result()

        assert r0.outcome == r1.outcome == rp.outcome == "FINISHED"
        p_trace: list[tuple[int, list[int], str]] = []
        for plan in engine.schedule_plans:
            dec = {d.request_id: d.reason for d in plan.decisions}.get("p-starve")
            if dec is not None:
                ql = [r.query_len for r in plan.mixed_rows if r.request_id == "p-starve"]
                p_trace.append((plan.step_id, ql, dec))

        chunk0_idx = next(i for i, (_, ql, _) in enumerate(p_trace) if ql)
        max_consec_defer = 0
        cur_defer = 0
        for _, ql, dec in p_trace[chunk0_idx + 1 :]:
            if not ql and dec == R.DEFERRED_TOKEN_BUDGET.value:
                cur_defer += 1
                max_consec_defer = max(max_consec_defer, cur_defer)
            else:
                cur_defer = 0

        assert max_consec_defer <= aging_threshold, (
            f"active PREFILLING starved for {max_consec_defer} consecutive steps (> {aging_threshold}): {p_trace}"
        )
        _assert_clean_paged_engine(engine)
    finally:
        assert engine.close()


def test_v06_gate2_multi_prefilling_preemption_churn_oracle_parity_and_capture(tmp_path: Path) -> None:
    oracle = Engine(kv_mode="contiguous", batching_mode="single_request", project_root=ROOT)
    engine = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=4,
        max_queued_requests=8,
        max_queued_tokens=512,
        max_step_tokens=10,
        max_prefill_tokens_per_step=6,
        page_size_tokens=4,
        max_kv_pages=8,
        poison_free_slots=True,
        preemption_mode="recompute",
        max_preemptions_per_request=4,
        min_residency_steps=1,
        aging_threshold_steps=2,
        prefill_mode="chunked",
        chunk_size_tokens=3,
        project_root=ROOT,
    )
    try:
        cases = [
            ("c0", tuple(1 + i for i in range(11)), 6, SamplingSpec(mode="sample", temperature=0.8, top_k=16, top_p=0.9, actual_seed=101)),
            ("c1", tuple(10 + i for i in range(9)), 6, SamplingSpec(mode="sample", temperature=0.85, top_k=20, top_p=0.95, actual_seed=102)),
            ("c2", tuple(20 + i for i in range(7)), 5, SamplingSpec(actual_seed=103)),
            ("c3", tuple(30 + i for i in range(13)), 4, SamplingSpec(mode="sample", temperature=0.7, top_k=12, top_p=0.9, actual_seed=104)),
            ("c4", tuple(40 + i for i in range(5)), 6, SamplingSpec(actual_seed=105)),
            ("c5", tuple(50 + i for i in range(8)), 5, SamplingSpec(mode="sample", temperature=0.9, top_k=24, top_p=0.9, actual_seed=106)),
        ]
        expected = {
            rid: oracle.generate(_req(oracle, rid, input_ids=p, max_new_tokens=n, sampling=s))
            for rid, p, n, s in cases
        }
        with ThreadPoolExecutor(max_workers=6) as pool:
            got = {
                res.request_id: res
                for res in pool.map(
                    lambda c: engine.generate(_req(engine, c[0], input_ids=c[1], max_new_tokens=c[2], sampling=c[3])),
                    cases,
                )
            }
        for rid, _, _, _ in cases:
            assert got[rid].outcome == "FINISHED"
            assert got[rid].output_token_ids == expected[rid].output_token_ids
            assert got[rid].committed_draw_addresses == expected[rid].committed_draw_addresses
            assert got[rid].rng_draws_consumed == expected[rid].rng_draws_consumed
        assert sum(r.timings["preemption_count"] for r in got.values()) > 0
        cap_dir = tmp_path / "churn-sched"
        engine.export_schedule_capture(cap_dir)
        bundle = ScheduleCaptureBundle.open(cap_dir)
        assert bundle.inspection_report()["step_count"] == len(bundle.plans)
        _assert_clean_paged_engine(engine)
    finally:
        assert oracle.close()
        assert engine.close()


def test_v06_gate2_coscheduled_cancel_writer_error_and_capture_truncation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=3,
        max_queued_requests=6,
        max_queued_tokens=256,
        max_step_tokens=16,
        max_prefill_tokens_per_step=8,
        page_size_tokens=4,
        max_kv_pages=12,
        poison_free_slots=True,
        prefill_mode="chunked",
        chunk_size_tokens=4,
        project_root=ROOT,
    )
    try:
        assert engine._batched_executor is not None
        orig_launch = engine._batched_executor.launch_group
        injected = False

        def fail_mixed(group: Any) -> None:
            nonlocal injected
            if (
                not injected
                and group.kind == "mixed"
                and any(s.request_id == "p-err" and s.start_token == 4 for s in group.chunk_specs)
            ):
                injected = True
                raise ModelError("INVALID_ARGUMENT", "injected mixed writer error")
            orig_launch(group)

        monkeypatch.setattr(engine._batched_executor, "launch_group", fail_mixed)
        with ThreadPoolExecutor(max_workers=2) as pool:
            fp = pool.submit(engine.generate, _req(engine, "p-err", input_ids=tuple(1 + i for i in range(12)), max_new_tokens=3))
            fd = pool.submit(engine.generate, _req(engine, "d-co", input_ids=(1, 10, 20), max_new_tokens=6))
            rp, rd = fp.result(), fd.result()
        assert injected
        assert rp.outcome == "FAILED"
        assert rp.error_code == ErrorCode.INVALID_ARGUMENT.value
        assert rd.outcome in {"FINISHED", "FAILED"}
        _assert_clean_paged_engine(engine)

        monkeypatch.setattr(engine._batched_executor, "launch_group", orig_launch)
        orig_wrap = engine._batched_executor._wrap_fence
        fences: list[_DelayedFence] = []

        def wrap_once(fence: CompletionFence) -> CompletionFence:
            if not fences and "p-can" in engine._active_batch:
                rt = engine._active_batch["p-can"]
                if rt.committed_context_tokens == 4:
                    df = _DelayedFence(orig_wrap(fence))
                    fences.append(df)
                    return df
            return orig_wrap(fence)

        monkeypatch.setattr(engine._batched_executor, "_wrap_fence", wrap_once)
        with ThreadPoolExecutor(max_workers=2) as pool:
            fc = pool.submit(engine.generate, _req(engine, "p-can", input_ids=tuple(1 + i for i in range(12)), max_new_tokens=3))
            fd2 = pool.submit(engine.generate, _req(engine, "d-ok", input_ids=(1, 10, 20), max_new_tokens=6))
            while not fences:
                threading.Event().wait(0.005)
            assert fences[0].entered.wait(timeout=5)
            cres = engine.cancel("p-can", "mid-cancel")
            assert cres.won and cres.outcome == "CANCELLED"
            fences[0].release.set()
            rc, rd2 = fc.result(), fd2.result()
        assert rc.outcome == "CANCELLED"
        assert rc.timings["prefill_chunks"] == 1
        assert rd2.outcome == "FINISHED"
        _assert_clean_paged_engine(engine)

        # Truncation / empty plans / forbidden prefix key probes on ScheduleCaptureBundle
        base_cap = tmp_path / "base-cap"
        engine.export_schedule_capture(base_cap)

        trunc_cap = tmp_path / "trunc-cap"
        trunc_cap.mkdir()
        for item in base_cap.iterdir():
            (trunc_cap / item.name).write_bytes(item.read_bytes())
        ev_bytes = (trunc_cap / "events.jsonl").read_bytes()
        (trunc_cap / "events.jsonl").write_bytes(ev_bytes[: len(ev_bytes) // 2])
        with pytest.raises(IllmError) as exc_trunc:
            ScheduleCaptureBundle.open(trunc_cap)
        assert exc_trunc.value.code is ErrorCode.CAPTURE_CORRUPT

        empty_plans_cap = tmp_path / "empty-plans-cap"
        empty_plans_cap.mkdir()
        for item in base_cap.iterdir():
            (empty_plans_cap / item.name).write_bytes(item.read_bytes())
        (empty_plans_cap / "plans.jsonl").write_bytes(b"")
        with pytest.raises(IllmError) as exc_empty:
            ScheduleCaptureBundle.open(empty_plans_cap)
        assert exc_empty.value.code is ErrorCode.CAPTURE_CORRUPT

        prefix_sess = ScheduleCaptureSession(
            tmp_path / "prefix-sess",
            {"model_spec_id": "a" * 64},
            {"prefill_mode": "chunked", "chunk_size_tokens": 4},
        )
        with pytest.raises(IllmError) as exc_prefix:
            prefix_sess.record_event(
                BatchedEvent(
                    producer="p",
                    producer_seq_no=0,
                    monotonic_ns=1,
                    kind=BK.SCHEDULER_STEP,
                    payload={
                        "step_id": 0,
                        "snapshot_version": 0,
                        "policy": "fcfs_aging_v1",
                        "plan_digest": "a" * 64,
                        "budget_tokens_used": 0,
                        "prefix_key": "forbidden",
                    },
                )
            )
        assert exc_prefix.value.code is ErrorCode.CAPTURE_CORRUPT
    finally:
        assert engine.close()


def test_v06_gate2_preemption_before_waiting_mixed_step_schedule_capture_succeeds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression (Bug 1): preemption early-continue when mixed_group holds a WAITING request must not break capture."""
    engine = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=3,
        max_queued_requests=6,
        max_queued_tokens=256,
        max_step_tokens=8,
        max_prefill_tokens_per_step=4,
        page_size_tokens=4,
        max_kv_pages=4,
        poison_free_slots=True,
        preemption_mode="recompute",
        max_preemptions_per_request=2,
        min_residency_steps=1,
        aging_threshold_steps=1,
        prefill_mode="chunked",
        chunk_size_tokens=4,
        project_root=ROOT,
    )
    try:
        assert engine._scheduler is not None
        assert engine._paged_store is not None
        orig_plan = engine._scheduler.plan
        injected = False

        # Trigger the exact preemption + WAITING-in-mixed_rows condition:
        # While d0 (holding 4 pages -> free_pages=0) is DECODING and w0 is WAITING,
        # emit a SchedulePlanV1 that both preempts d0 and selects w0 in mixed_rows.
        def plan_with_preempt_and_waiting(snapshot: Any, budget: Any) -> SchedulePlanV1:
            nonlocal injected
            if (
                not injected
                and snapshot.active_decode
                and snapshot.waiting
                and any(r.request_id == "d0" and r.reclaimable_pages > 0 for r in snapshot.active_decode)
                and any(r.request_id == "w0" for r in snapshot.waiting)
            ):
                injected = True
                d0_snap = next(r for r in snapshot.active_decode if r.request_id == "d0")
                w0_snap = next(r for r in snapshot.waiting if r.request_id == "w0")
                row = ChunkRangeSpec(
                    request_id="w0",
                    row_type="prefill",
                    start_token=0,
                    query_len=min(4, w0_snap.prompt_tokens),
                    end_token=min(4, w0_snap.prompt_tokens),
                    total_prefill_tokens=w0_snap.prompt_tokens,
                    is_final_chunk=(min(4, w0_snap.prompt_tokens) == w0_snap.prompt_tokens),
                    expected_request_generation=0,
                    expected_table_version=0,
                )
                intent = PreemptionIntentV1(
                    request_id="d0",
                    expected_request_generation=d0_snap.request_generation,
                    expected_table_version=d0_snap.expected_table_version,
                    victim_key=(d0_snap.prompt_tokens, -d0_snap.reclaimable_pages, 0, 0, "d0"),
                    required_pages=1,
                    reclaimable_handles=d0_snap.reclaimable_handles,
                    reason="ACTIVE_DECODE_KV_PRESSURE",
                )
                return SchedulePlanV1(
                    schema_version=1,
                    policy=budget.scheduler_policy,
                    snapshot_version=snapshot.snapshot_version,
                    step_id=snapshot.step_id,
                    decode_group=None,
                    prefill_group=None,
                    decisions=(
                        DecisionRecord("d0", False, None, R.PREEMPTED_AS_VICTIM.value, 0),
                        DecisionRecord("w0", True, "mixed", R.SELECTED_PREFILL_CHUNK_AGING.value, row.query_len),
                    ),
                    budget_tokens_used=row.query_len,
                    prefill_tokens_used=row.query_len,
                    active_sequences_planned=1,
                    preemption_intents=(intent,),
                    prefill_mode="chunked",
                    mixed_group=ExecutionGroupSpec(
                        f"step-{snapshot.step_id}-mixed",
                        "mixed",
                        ("w0",),
                        (row.query_len,),
                        row.query_len,
                    ),
                    mixed_rows=(row,),
                    decode_reservation=DecodeReservationV1(
                        policy=budget.decode_reservation_policy,
                        reserved_request_ids=(),
                        reserved_tokens=0,
                    ),
                    chunk_policy=ChunkPolicyV1(
                        prefill_mode="chunked",
                        chunk_size_tokens=budget.chunk_size_tokens,
                        decode_reservation_policy=budget.decode_reservation_policy,
                    ),
                )
            return orig_plan(snapshot, budget)

        monkeypatch.setattr(engine._scheduler, "plan", plan_with_preempt_and_waiting)

        d0_started = threading.Event()

        def run_d0() -> GenerationResult:
            term: TerminalChunk | None = None
            for ch in engine.stream(_req(engine, "d0", input_ids=tuple(1 + i for i in range(13)), max_new_tokens=3)):
                if isinstance(ch, TokenChunk):
                    d0_started.set()
                elif isinstance(ch, TerminalChunk):
                    term = ch
            assert term is not None
            return term.result

        with ThreadPoolExecutor(max_workers=2) as pool:
            f0 = pool.submit(run_d0)
            assert d0_started.wait(timeout=10)
            f1 = pool.submit(engine.generate, _req(engine, "w0", input_ids=(1, 10, 11, 12), max_new_tokens=2))
            r0, r1 = f0.result(), f1.result()

        assert injected is True
        assert r0.outcome == "FINISHED" and r1.outcome == "FINISHED"
        cap_dir = tmp_path / "preempt-waiting-cap"
        engine.export_schedule_capture(cap_dir)
        bundle = ScheduleCaptureBundle.open(cap_dir)
        assert bundle.inspection_report()["step_count"] == len(bundle.plans)
        _assert_clean_paged_engine(engine)
    finally:
        assert engine.close()


def test_v06_gate2_prepare_mixed_group_exception_schedule_capture_succeeds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression (Bug 2): exception in step-4 prepare_mixed_group must record rollback cleanly for R0 capture."""
    engine = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=2,
        max_queued_requests=4,
        max_queued_tokens=128,
        max_step_tokens=16,
        max_prefill_tokens_per_step=8,
        page_size_tokens=4,
        max_kv_pages=8,
        poison_free_slots=True,
        prefill_mode="chunked",
        chunk_size_tokens=4,
        project_root=ROOT,
    )
    try:
        assert engine._batched_executor is not None
        orig_prepare = engine._batched_executor.prepare_mixed_group
        injected = False

        def fail_prepare_once(**kwargs: Any) -> Any:
            nonlocal injected
            if not injected:
                injected = True
                raise ModelError("INVALID_ARGUMENT", "injected step-4 prepare_mixed_group failure")
            return orig_prepare(**kwargs)

        monkeypatch.setattr(engine._batched_executor, "prepare_mixed_group", fail_prepare_once)

        res_fail = engine.generate(_req(engine, "prep-fail", input_ids=tuple(1 + i for i in range(8)), max_new_tokens=2))
        assert injected is True
        assert res_fail.outcome == "FAILED"
        assert res_fail.error_code == ErrorCode.INVALID_ARGUMENT.value
        assert any(ev.kind is BK.SCHEDULER_PLAN_ROLLED_BACK for ev in engine.batched_events)

        res_ok = engine.generate(_req(engine, "after-prep-fail", input_ids=(1, 10, 11, 12), max_new_tokens=2))
        assert res_ok.outcome == "FINISHED"

        cap_dir = tmp_path / "prep-fail-cap"
        engine.export_schedule_capture(cap_dir)
        bundle = ScheduleCaptureBundle.open(cap_dir)
        assert any(plan["rolled_back"] is True for plan in bundle.plans)
        _assert_clean_paged_engine(engine)
    finally:
        assert engine.close()
