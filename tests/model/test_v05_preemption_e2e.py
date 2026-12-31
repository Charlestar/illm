"""Model-backed E2E tests for V0.5 deterministic recompute preemption."""

from __future__ import annotations

import threading
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
import torch

from illm.engine.streaming import Engine
from illm.engine.streaming_contracts import (
    GenerationRequest,
    GenerationResult,
    MetadataChunk,
    TerminalChunk,
    TokenChunk,
)
from illm.executor.fence import CompletionFence
from illm.model.spec import ModelError
from illm.sampling import SamplingSpec
from illm.scheduler.continuous import SchedulePlanV1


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
    input_ids: tuple[int, ...] = (1, 10, 20),
    max_new_tokens: int = 5,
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


def _assert_paged_clean(engine: Engine) -> None:
    status = engine.resource_status
    assert status
    assert set(status.values()) == {0}
    paged = engine.paged_status
    assert paged is not None
    assert paged["free_pages"] == paged["num_pages"]
    assert paged["reserved_pages"] == 0
    assert paged["allocated_pages"] == 0
    assert paged["pending_free_pages"] == 0
    batch = engine.batching_status
    assert batch["queued_requests"] == 0
    assert batch["preempted_requests"] == 0
    assert batch["active_requests"] == 0


class _DelayedFence:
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


def test_v05_preempt_pending_waits_for_unresolved_fence_and_rejects_old_handle_aba(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    oracle = Engine(kv_mode="contiguous", batching_mode="single_request", project_root=ROOT)
    engine = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=2,
        max_queued_requests=4,
        max_queued_tokens=256,
        page_size_tokens=4,
        max_kv_pages=4,
        poison_free_slots=True,
        preemption_mode="recompute",
        max_preemptions_per_request=2,
        min_residency_steps=0,
        project_root=ROOT,
    )
    try:
        samp = SamplingSpec(mode="sample", temperature=0.8, top_k=20, top_p=0.9, actual_seed=515)
        expected = oracle.generate(_req(oracle, "req-delay", input_ids=(1, 10, 20), max_new_tokens=5, sampling=samp))

        assert engine._batched_executor is not None
        assert engine._paged_store is not None
        fences: list[_DelayedFence] = []
        orig_wrap = engine._batched_executor._wrap_fence

        def wrap_second_step(fence: CompletionFence) -> CompletionFence:
            # Delay the 2nd group launch (decode step 1, when request is ACTIVE with committed pages)
            if len(fences) == 0 and engine._step_id >= 1:
                delayed = _DelayedFence(orig_wrap(fence))
                fences.append(delayed)
                return delayed
            return orig_wrap(fence)

        monkeypatch.setattr(engine._batched_executor, "_wrap_fence", wrap_second_step)

        results: list[Any] = []

        def run_req() -> None:
            results.extend(
                engine.stream(_req(engine, "req-delay", input_ids=(1, 10, 20), max_new_tokens=5, sampling=samp))
            )

        t = threading.Thread(target=run_req)
        t.start()

        while not fences:
            threading.Event().wait(0.005)
        assert fences[0].entered.wait(timeout=5)

        # Snapshot pre-preemption handles while fence is unresolved
        table = engine._paged_store.table_for("req-delay")
        old_handles = table.pages
        assert len(old_handles) == 1
        assert old_handles[0].allocation_epoch == 0
        free_before = engine.paged_status["free_pages"] if engine.paged_status else -1

        # Trigger preemption while in-flight writer fence is unresolved -> MUST become PREEMPT_PENDING, NOT detach/free!
        status = engine.request_preemption("req-delay", reason="INFLIGHT_FENCE_TEST")
        assert status == "PREEMPT_PENDING"
        assert engine.preemption_status["preempt_pending_requests"] == 1
        assert table.pages == old_handles
        assert engine.paged_status is not None
        assert engine.paged_status["free_pages"] == free_before
        assert engine.paged_status["pending_free_pages"] == 0

        # Release fence -> transitions PREEMPT_PENDING -> PREEMPTED -> RECOMPUTING -> ACTIVE -> FINISHED
        fences[0].release.set()
        t.join(timeout=10)

        term = [c for c in results if isinstance(c, TerminalChunk)]
        assert len(term) == 1
        got = term[0].result
        assert got.outcome == "FINISHED"
        assert got.output_token_ids == expected.output_token_ids
        assert got.text == expected.text
        assert got.committed_draw_addresses == expected.committed_draw_addresses
        assert got.rng_draws_consumed == expected.rng_draws_consumed
        assert got.timings["preemption_count"] == 1
        assert got.timings["recomputed_prompt_tokens"] == 4  # input(3) + output[0](1)
        assert 0 in got.query_tokens_per_step

        # Old PageHandleV1 from pre-preemption epoch MUST be rejected (ABA protection)
        with pytest.raises(ModelError, match="ABA rejected"):
            engine._paged_store.allocator.validate_handle(old_handles[0], expected_state=None)

        kinds = [ev["kind"] for ev in engine.preemption_events]
        assert "request.preempt_pending" in kinds
        assert "request.preempted" in kinds
        assert "request.resume_started" in kinds
        assert "request.resumed" in kinds
        _assert_paged_clean(engine)
    finally:
        assert oracle.close()
        assert engine.close()


def test_v05_cancel_race_during_preempt_pending_and_recomputing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=2,
        max_queued_requests=4,
        max_queued_tokens=256,
        page_size_tokens=4,
        max_kv_pages=4,
        poison_free_slots=True,
        preemption_mode="recompute",
        max_preemptions_per_request=2,
        min_residency_steps=0,
        project_root=ROOT,
    )
    try:
        assert engine._batched_executor is not None
        assert engine._paged_store is not None

        # 1. Cancel arriving during PREEMPT_PENDING while fence is unresolved
        fences: list[_DelayedFence] = []
        orig_wrap = engine._batched_executor._wrap_fence

        def wrap_once(fence: CompletionFence) -> CompletionFence:
            if not fences and engine._step_id >= 1:
                delayed = _DelayedFence(orig_wrap(fence))
                fences.append(delayed)
                return delayed
            return orig_wrap(fence)

        monkeypatch.setattr(engine._batched_executor, "_wrap_fence", wrap_once)
        chunks_a: list[Any] = []

        def run_a() -> None:
            chunks_a.extend(engine.stream(_req(engine, "race-pending", input_ids=(1, 10, 20), max_new_tokens=5)))

        ta = threading.Thread(target=run_a)
        ta.start()
        while not fences:
            threading.Event().wait(0.005)
        assert fences[0].entered.wait(timeout=5)

        assert engine.request_preemption("race-pending", reason="TEST_CANCEL_RACE") == "PREEMPT_PENDING"
        cancel_res = engine.cancel("race-pending", "c-pending-race")
        assert cancel_res.won and cancel_res.outcome == "CANCELLED"
        assert not cancel_res.terminal_ready
        # Pages must remain allocated until fence resolves
        assert engine.paged_status is not None
        assert engine.paged_status["allocated_pages"] >= 1

        fences[0].release.set()
        ta.join(timeout=10)
        term_a = [c for c in chunks_a if isinstance(c, TerminalChunk)]
        assert len(term_a) == 1 and term_a[0].outcome == "CANCELLED"
        assert not any(ev["kind"] == "request.resume_started" for ev in engine.preemption_events)
        _assert_paged_clean(engine)

        # 2. Cancel arriving during PREEMPTED -> RECOMPUTING before recompute launch
        entered_recompute = threading.Event()
        proceed_recompute = threading.Event()
        fences_b: list[_DelayedFence] = []
        base_step = engine._step_id

        def wrap_step_b(fence: CompletionFence) -> CompletionFence:
            if not fences_b and engine._step_id > base_step:
                delayed = _DelayedFence(orig_wrap(fence))
                fences_b.append(delayed)
                return delayed
            return orig_wrap(fence)

        def hook(plan: SchedulePlanV1) -> None:
            if (
                plan.prefill_group is not None
                and "race-recompute" in plan.prefill_group.request_ids
                and engine._active_batch.get("race-recompute") is not None
                and engine._active_batch["race-recompute"].is_recomputing
                and not entered_recompute.is_set()
            ):
                entered_recompute.set()
                proceed_recompute.wait(timeout=5)

        monkeypatch.setattr(engine, "_before_batch_launch", hook)
        monkeypatch.setattr(engine._batched_executor, "_wrap_fence", wrap_step_b)

        chunks_b: list[Any] = []

        def run_b() -> None:
            chunks_b.extend(engine.stream(_req(engine, "race-recompute", input_ids=(1, 10, 20), max_new_tokens=8)))

        tb = threading.Thread(target=run_b)
        tb.start()
        while not fences_b:
            threading.Event().wait(0.005)
        assert fences_b[0].entered.wait(timeout=5)

        res_p = engine.request_preemption("race-recompute", reason="PREEMPT_BEFORE_RECOMPUTE_CANCEL")
        assert res_p == "PREEMPT_PENDING"
        fences_b[0].release.set()

        assert entered_recompute.wait(timeout=5)
        assert engine.cancel("race-recompute", "c-recompute").won
        proceed_recompute.set()
        tb.join(timeout=10)
        term_b = [c for c in chunks_b if isinstance(c, TerminalChunk)]
        assert len(term_b) == 1 and term_b[0].outcome == "CANCELLED"
        _assert_paged_clean(engine)
    finally:
        assert engine.close()


def test_v05_constrained_page_budget_preemption_resume_and_rng_parity() -> None:
    oracle = Engine(kv_mode="contiguous", batching_mode="single_request", project_root=ROOT)
    unconstrained = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=4,
        max_queued_requests=16,
        max_queued_tokens=512,
        page_size_tokens=4,
        max_kv_pages=32,
        preemption_mode="disabled",
        project_root=ROOT,
    )
    constrained = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=4,
        max_queued_requests=16,
        max_queued_tokens=512,
        max_step_tokens=128,
        max_prefill_tokens_per_step=64,
        page_size_tokens=4,
        max_kv_pages=4,  # 16 total token slots -> forces preemption when 3 requests grow!
        poison_free_slots=True,
        preemption_mode="recompute",
        max_preemptions_per_request=2,
        min_residency_steps=2,
        project_root=ROOT,
    )
    try:
        cases = [
            ("r0", (1, 10, 20), 6, SamplingSpec(actual_seed=0)),
            ("r1", (1, 30, 40), 6, SamplingSpec(mode="sample", temperature=0.85, top_k=20, top_p=0.9, actual_seed=101)),
            ("r2", (1, 50, 60, 70, 80, 90), 6, SamplingSpec(mode="sample", temperature=0.9, top_k=15, top_p=0.95, actual_seed=202)),
        ]
        oracle_results: dict[str, GenerationResult] = {}
        unconstrained_results: dict[str, GenerationResult] = {}
        for rid, prompt, steps, samp in cases:
            oracle_results[rid] = oracle.generate(_req(oracle, rid, input_ids=prompt, max_new_tokens=steps, sampling=samp))
            unconstrained_results[rid] = unconstrained.generate(
                _req(unconstrained, rid, input_ids=prompt, max_new_tokens=steps, sampling=samp)
            )

        def run_one(case: tuple[str, tuple[int, ...], int, SamplingSpec]) -> GenerationResult:
            rid, prompt, steps, samp = case
            return constrained.generate(_req(constrained, rid, input_ids=prompt, max_new_tokens=steps, sampling=samp))

        with ThreadPoolExecutor(max_workers=3) as pool:
            got_results = {res.request_id: res for res in pool.map(run_one, cases)}

        total_preemptions = sum(int(res.timings["preemption_count"]) for res in got_results.values())
        total_recomputed = sum(int(res.timings["recomputed_prompt_tokens"]) for res in got_results.values())
        assert total_preemptions >= 2
        assert total_recomputed > 0

        for rid, prompt, _, _ in cases:
            got = got_results[rid]
            exp = oracle_results[rid]
            unc = unconstrained_results[rid]
            assert got.output_token_ids == exp.output_token_ids == unc.output_token_ids
            assert got.text == exp.text == unc.text
            assert got.outcome == exp.outcome == "FINISHED"
            assert got.finish_reason == exp.finish_reason
            assert got.next_output_position == exp.next_output_position
            assert got.rng_draws_consumed == exp.rng_draws_consumed
            assert got.committed_draw_addresses == exp.committed_draw_addresses
            assert len(got.query_tokens_per_step) == len(got.output_token_ids)
            assert len(got.kv_valid_tokens_per_step) == len(got.output_token_ids)
            assert got.kv_valid_tokens_per_step == exp.kv_valid_tokens_per_step
            if got.timings["preemption_count"] > 0:
                # Resume output step t records query_tokens_per_step[t] == 0 and kv_valid_tokens == len(input) + t
                zero_indices = [idx for idx, q in enumerate(got.query_tokens_per_step) if q == 0]
                assert len(zero_indices) == got.timings["preemption_count"]
                for idx in zero_indices:
                    assert got.kv_valid_tokens_per_step[idx] == len(prompt) + idx

        resumed_events = [ev for ev in constrained.preemption_events if ev["kind"] == "request.resumed"]
        assert len(resumed_events) == total_preemptions
        for ev in resumed_events:
            cursor = ev["resume_cursor"]
            assert cursor["kv_valid_token_count"] == cursor["logical_history_token_count"]
            assert cursor["pending_input_token"] is None
            assert cursor["next_output_position"] == ev["next_output_position"]

        _assert_paged_clean(constrained)
    finally:
        assert oracle.close()
        assert unconstrained.close()
        assert constrained.close()


def test_v05_no_eligible_victim_deferral_and_disabled_mode() -> None:
    # With max_preemptions_per_request=0, active victims are ineligible -> records NO_ELIGIBLE_VICTIM
    inelig = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=3,
        max_queued_requests=8,
        max_queued_tokens=256,
        page_size_tokens=4,
        max_kv_pages=3,
        preemption_mode="recompute",
        max_preemptions_per_request=0,
        min_residency_steps=2,
        aging_threshold_steps=1,
        project_root=ROOT,
    )
    # With preemption_mode="disabled", behaves like V0.4 (defer/reject, 0 preemptions)
    disabled = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=3,
        max_queued_requests=8,
        max_queued_tokens=256,
        page_size_tokens=4,
        max_kv_pages=3,
        preemption_mode="disabled",
        project_root=ROOT,
    )
    try:
        def run_batch(eng: Engine) -> list[GenerationResult]:
            with ThreadPoolExecutor(max_workers=3) as pool:
                return list(
                    pool.map(
                        lambda i: eng.generate(
                            _req(eng, f"r-{i}", input_ids=(1, 2, 3), max_new_tokens=1)
                        ),
                        range(3),
                    )
                )

        # Wait: 3 requests x 1 page each fit in 3 pages; test 2-page + 2-page on 3-page pool to trigger deferral!
        with ThreadPoolExecutor(max_workers=2) as pool:
            res_inelig = list(
                pool.map(
                    lambda i: inelig.generate(
                        _req(inelig, f"no-elig-{i}", input_ids=(1, 2, 3, 4, 5), max_new_tokens=2)
                    ),
                    range(2),
                )
            )
        assert all(r.outcome == "FINISHED" for r in res_inelig)
        assert all(r.timings["preemption_count"] == 0 for r in res_inelig)
        assert any(
            d.reason in {"NO_ELIGIBLE_VICTIM", "DEFERRED_KV_CAPACITY"}
            for plan in inelig.schedule_plans
            for d in plan.decisions
        )
        _assert_paged_clean(inelig)

        with ThreadPoolExecutor(max_workers=2) as pool:
            res_dis = list(
                pool.map(
                    lambda i: disabled.generate(
                        _req(disabled, f"dis-{i}", input_ids=(1, 2, 3, 4, 5), max_new_tokens=2)
                    ),
                    range(2),
                )
            )
        assert all(r.outcome == "FINISHED" for r in res_dis)
        assert all(r.timings["preemption_count"] == 0 for r in res_dis)
        assert disabled.preemption_events == ()
        _assert_paged_clean(disabled)
        del run_batch
    finally:
        assert inelig.close()
        assert disabled.close()


def test_v05_churn_liveness_and_100_percent_page_recovery() -> None:
    oracle = Engine(kv_mode="contiguous", batching_mode="single_request", project_root=ROOT)
    churn = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=4,
        max_queued_requests=16,
        max_queued_tokens=512,
        max_step_tokens=128,
        max_prefill_tokens_per_step=64,
        page_size_tokens=4,
        max_kv_pages=5,
        poison_free_slots=True,
        preemption_mode="recompute",
        max_preemptions_per_request=2,
        min_residency_steps=2,
        aging_threshold_steps=2,
        project_root=ROOT,
    )
    try:
        cases = [
            (f"ch-{i}", (1, 10 + i, 20 + i) if i % 2 == 0 else (1, 30 + i, 40 + i, 50 + i, 60 + i),
             5,
             SamplingSpec(mode="sample", temperature=0.8, top_k=20, top_p=0.9, actual_seed=700 + i))
            for i in range(8)
        ]
        expected = {
            rid: oracle.generate(_req(oracle, rid, input_ids=prompt, max_new_tokens=steps, sampling=samp))
            for rid, prompt, steps, samp in cases
        }

        with ThreadPoolExecutor(max_workers=8) as pool:
            got = {
                res.request_id: res
                for res in pool.map(
                    lambda c: churn.generate(_req(churn, c[0], input_ids=c[1], max_new_tokens=c[2], sampling=c[3])),
                    cases,
                )
            }

        for rid, _, _, _ in cases:
            assert got[rid].outcome == "FINISHED"
            assert got[rid].output_token_ids == expected[rid].output_token_ids
            assert got[rid].committed_draw_addresses == expected[rid].committed_draw_addresses
            assert got[rid].timings["preemption_count"] <= 2

        assert sum(int(res.timings["preemption_count"]) for res in got.values()) >= 1
        _assert_paged_clean(churn)
    finally:
        assert oracle.close()
        assert churn.close()


def test_v05_single_request_cannot_self_preempt_on_max_kv_pages() -> None:
    """A single active request holding all max_kv_pages must fail RESOURCE_EXHAUSTED, never self-preempt."""
    engine = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=2,
        max_queued_requests=4,
        max_queued_tokens=128,
        page_size_tokens=4,
        max_kv_pages=1,
        poison_free_slots=True,
        preemption_mode="recompute",
        max_preemptions_per_request=2,
        min_residency_steps=0,
        project_root=ROOT,
    )
    try:
        res = engine.generate(_req(engine, "solo-oom", input_ids=(1, 10, 20), max_new_tokens=4))
        assert res.outcome == "FAILED"
        assert res.error_code == "RESOURCE_EXHAUSTED"
        assert res.timings["preemption_count"] == 0
        assert not any(ev["kind"] == "request.preempted" for ev in engine.preemption_events)
        _assert_paged_clean(engine)
    finally:
        assert engine.close()


def test_v05_scheduler_loop_model_error_fails_requests_without_hanging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Any ModelError in _scheduler_loop (e.g. epoch overflow) fails active/queued requests without hanging."""
    from illm.domain.errors import ErrorCode, IllmError

    engine = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=2,
        max_queued_requests=4,
        max_queued_tokens=128,
        page_size_tokens=4,
        max_kv_pages=2,
        preemption_mode="recompute",
        project_root=ROOT,
    )
    try:
        assert engine._paged_store is not None

        def boom() -> Any:
            raise ModelError("EXECUTION_STATE_UNKNOWN", "injected epoch overflow")

        monkeypatch.setattr(engine._paged_store.allocator, "reclaim_completed", boom)
        with pytest.raises(IllmError) as exc:
            engine.generate(_req(engine, "fail-fast", input_ids=(1, 10, 20), max_new_tokens=2))
        assert exc.value.code is ErrorCode.ENGINE_UNHEALTHY
    finally:
        engine.close()
