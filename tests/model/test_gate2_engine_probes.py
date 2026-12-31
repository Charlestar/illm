"""Gate 2 empirical concurrency, hysteresis, page conservation, and preemption regression probes."""

from __future__ import annotations

import threading
import time
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
import torch

from illm.domain.errors import ErrorCode, IllmError
from illm.engine.streaming import Engine
from illm.engine.streaming_contracts import (
    GenerationRequest,
    GenerationResult,
    MetadataChunk,
    TerminalChunk,
    TokenChunk,
)
from illm.executor.fence import CompletionFence
from illm.sampling import SamplingSpec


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


def _assert_clean(engine: Engine) -> None:
    status = engine.resource_status
    assert status and set(status.values()) == {0}
    bs = engine.batching_status
    assert bs["queued_requests"] == 0
    assert bs["queued_tokens"] == 0
    assert bs["preempted_requests"] == 0
    assert bs["active_requests"] == 0
    ps = engine.paged_status
    if ps is not None:
        assert ps["free_pages"] == ps["num_pages"]
        assert ps["reserved_pages"] == 0
        assert ps["allocated_pages"] == 0
        assert ps["pending_free_pages"] == 0


class _DelayedFence:
    def __init__(self, base: CompletionFence | None = None) -> None:
        self.base = base
        self.entered = threading.Event()
        self.release = threading.Event()

    def wait(self) -> None:
        self.entered.set()
        if not self.release.wait(timeout=10):
            raise RuntimeError("delayed fence timed out")
        if self.base is not None:
            self.base.wait()

    def is_complete(self) -> bool | None:
        if not self.release.is_set():
            return False
        return True if self.base is None else self.base.is_complete()

    @property
    def succeeded(self) -> bool | None:
        if not self.release.is_set():
            return None
        return True if self.base is None else self.base.succeeded


class _ControllableFence:
    def __init__(self, *, complete: bool | None = False, succeeded: bool | None = None) -> None:
        self._complete = complete
        self._succeeded = succeeded

    def set_complete(self, *, succeeded: bool = True) -> None:
        self._complete = True
        self._succeeded = succeeded

    def wait(self) -> None:
        if self._complete is not True:
            raise RuntimeError("fence incomplete")
        if self._succeeded is not True:
            raise RuntimeError("fence failed")

    def is_complete(self) -> bool | None:
        return self._complete

    @property
    def succeeded(self) -> bool | None:
        return self._succeeded


def test_v03_staggered_arrivals_and_mixed_sampling_oracle_parity() -> None:
    oracle = Engine(kv_mode="contiguous", batching_mode="single_request", project_root=ROOT)
    batched = Engine(
        kv_mode="contiguous",
        batching_mode="continuous_sync",
        max_active_sequences=3,
        max_queued_requests=12,
        max_queued_tokens=512,
        max_step_tokens=64,
        max_prefill_tokens_per_step=32,
        project_root=ROOT,
    )
    try:
        cases = [
            ("st-0", (1, 10, 20), 6, SamplingSpec(actual_seed=0), 0.0),
            ("st-1", (1, 30, 40, 50, 60), 5, SamplingSpec(mode="sample", temperature=0.8, top_k=20, top_p=0.9, actual_seed=42), 0.004),
            ("st-2", (2,), 4, SamplingSpec(actual_seed=0), 0.008),
            ("st-3", (1, 15, 25, 35, 45, 55, 65), 7, SamplingSpec(mode="sample", temperature=0.8, top_k=20, top_p=1.0, actual_seed=99), 0.012),
            ("st-4", (1, 77), 3, SamplingSpec(actual_seed=7), 0.016),
            ("st-5", (1, 88, 99, 111), 6, SamplingSpec(mode="sample", temperature=0.9, top_k=15, top_p=0.95, actual_seed=123), 0.020),
            ("st-6", (1, 5, 6, 7, 8), 4, SamplingSpec(actual_seed=11), 0.025),
            ("st-7", (1, 12, 13, 14), 5, SamplingSpec(mode="sample", temperature=0.75, top_k=10, top_p=0.85, actual_seed=303), 0.030),
        ]
        expected = {
            rid: oracle.generate(_req(oracle, rid, input_ids=p, max_new_tokens=n, sampling=s))
            for rid, p, n, s, _ in cases
        }

        def run_staggered(item: tuple[str, tuple[int, ...], int, SamplingSpec, float]) -> GenerationResult:
            rid, p, n, s, delay = item
            if delay > 0:
                time.sleep(delay)
            return batched.generate(_req(batched, rid, input_ids=p, max_new_tokens=n, sampling=s))

        with ThreadPoolExecutor(max_workers=8) as pool:
            got = {res.request_id: res for res in pool.map(run_staggered, cases)}

        for rid, _, _, _, _ in cases:
            g, e = got[rid], expected[rid]
            assert g.output_token_ids == e.output_token_ids
            assert g.next_output_position == e.next_output_position
            assert g.rng_draws_consumed == e.rng_draws_consumed
            assert g.committed_draw_addresses == e.committed_draw_addresses
            assert g.kv_valid_tokens_per_step == e.kv_valid_tokens_per_step
        assert any(p.decode_group and len(p.decode_group.request_ids) > 1 for p in batched.schedule_plans)
        _assert_clean(batched)
    finally:
        assert oracle.close()
        assert batched.close()


def test_v03_request_and_token_watermark_hysteresis_with_waiting_and_inflight_cancels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    eng = Engine(
        kv_mode="contiguous",
        batching_mode="continuous_sync",
        max_active_sequences=1,
        max_queued_requests=5,
        max_queued_tokens=60,
        low_watermark_requests=1,
        high_watermark_requests=3,
        low_watermark_tokens=6,
        high_watermark_tokens=20,
        project_root=ROOT,
    )
    try:
        assert eng._batched_executor is not None
        fences: list[_DelayedFence] = []
        orig_wrap = eng._batched_executor._wrap_fence

        def wrap_two(fence: CompletionFence) -> CompletionFence:
            if len(fences) < 2:
                d = _DelayedFence(orig_wrap(fence))
                fences.append(d)
                return d
            return orig_wrap(fence)

        monkeypatch.setattr(eng._batched_executor, "_wrap_fence", wrap_two)
        active_chunks: list[Any] = []
        t_act = threading.Thread(
            target=lambda: active_chunks.extend(
                eng.stream(_req(eng, "ov-act", input_ids=(1, 10, 20), max_new_tokens=1))
            )
        )
        t_act.start()
        while len(fences) < 1:
            time.sleep(0.005)
        assert fences[0].entered.wait(timeout=3)

        q1 = eng.stream(_req(eng, "ov-q1", input_ids=(1, 10, 20), max_new_tokens=1))
        q2 = eng.stream(_req(eng, "ov-q2", input_ids=(1, 10, 20), max_new_tokens=1))
        q3 = eng.stream(_req(eng, "ov-q3", input_ids=(1, 10, 20), max_new_tokens=1))
        assert isinstance(next(q1), MetadataChunk)
        assert isinstance(next(q2), MetadataChunk)
        assert isinstance(next(q3), MetadataChunk)
        assert eng.batching_status["overloaded_latched"] is True

        with pytest.raises(IllmError) as rej1:
            next(eng.stream(_req(eng, "ov-rej-1", max_new_tokens=1)))
        assert rej1.value.code is ErrorCode.OVERLOADED

        c_inf = eng.cancel("ov-act", "c-inflight")
        assert c_inf.won and not c_inf.terminal_ready
        fences[0].release.set()
        t_act.join(timeout=5)
        assert isinstance(active_chunks[-1], TerminalChunk) and active_chunks[-1].outcome == "CANCELLED"

        while len(fences) < 2:
            time.sleep(0.005)
        assert fences[1].entered.wait(timeout=3)
        assert eng.batching_status["queued_requests"] == 2
        assert eng.batching_status["overloaded_latched"] is True

        with pytest.raises(IllmError) as rej2:
            next(eng.stream(_req(eng, "ov-rej-2", max_new_tokens=1)))
        assert rej2.value.code is ErrorCode.OVERLOADED

        c_wait = eng.cancel("ov-q3", "c-wait")
        assert c_wait.won and c_wait.outcome == "CANCELLED"
        fences[1].release.set()

        q3_rest = tuple(q3)
        assert isinstance(q3_rest[-1], TerminalChunk) and q3_rest[-1].outcome == "CANCELLED"
        assert not any(isinstance(c, TokenChunk) for c in q3_rest)
        assert isinstance(tuple(q1)[-1], TerminalChunk)
        assert isinstance(tuple(q2)[-1], TerminalChunk)
        assert eng.batching_status["overloaded_latched"] is False

        # Token watermark hysteresis
        fences2: list[_DelayedFence] = []

        def wrap_tok(fence: CompletionFence) -> CompletionFence:
            if len(fences2) < 2:
                d = _DelayedFence(orig_wrap(fence))
                fences2.append(d)
                return d
            return orig_wrap(fence)

        monkeypatch.setattr(eng._batched_executor, "_wrap_fence", wrap_tok)
        t_act2 = threading.Thread(target=lambda: eng.generate(_req(eng, "ov-act2", max_new_tokens=1)))
        t_act2.start()
        while len(fences2) < 1:
            time.sleep(0.005)
        assert fences2[0].entered.wait(timeout=3)

        tq1 = eng.stream(_req(eng, "tok-q1", input_ids=(1,) * 10, max_new_tokens=1))
        tq2 = eng.stream(_req(eng, "tok-q2", input_ids=(1,) * 10, max_new_tokens=1))
        assert isinstance(next(tq1), MetadataChunk)
        assert isinstance(next(tq2), MetadataChunk)
        assert eng.batching_status["overloaded_latched"] is True

        with pytest.raises(IllmError) as trej1:
            next(eng.stream(_req(eng, "tok-rej-1", input_ids=(1,) * 2, max_new_tokens=1)))
        assert trej1.value.code is ErrorCode.OVERLOADED

        fences2[0].release.set()
        t_act2.join(timeout=5)
        while len(fences2) < 2:
            time.sleep(0.005)
        assert fences2[1].entered.wait(timeout=3)
        assert eng.batching_status["queued_tokens"] == 10
        assert eng.batching_status["overloaded_latched"] is True

        with pytest.raises(IllmError) as trej2:
            next(eng.stream(_req(eng, "tok-rej-2", input_ids=(1,) * 2, max_new_tokens=1)))
        assert trej2.value.code is ErrorCode.OVERLOADED

        fences2[1].release.set()
        assert isinstance(tuple(tq1)[-1], TerminalChunk)
        assert isinstance(tuple(tq2)[-1], TerminalChunk)
        assert eng.batching_status["overloaded_latched"] is False
        assert eng.generate(_req(eng, "ov-recovered", max_new_tokens=2)).outcome == "FINISHED"
        eng.metrics()
        _assert_clean(eng)
    finally:
        assert eng.close()


def test_v04_mixed_cancel_error_finish_page_conservation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    eng = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=3,
        max_queued_requests=10,
        max_queued_tokens=256,
        page_size_tokens=4,
        max_kv_pages=6,
        poison_free_slots=True,
        project_root=ROOT,
    )
    try:
        with pytest.raises(IllmError) as exc:
            eng.generate(_req(eng, "err-big", input_ids=(1,) * 25, max_new_tokens=1))
        assert exc.value.code is ErrorCode.RESOURCE_EXHAUSTED

        s_gen = eng.stream(_req(eng, "mix-gen", input_ids=(1, 10, 20), max_new_tokens=8))
        assert isinstance(next(s_gen), MetadataChunk)
        s_gen.close()

        def run_mix(idx: int) -> str:
            rid = f"mix-{idx}"
            if idx % 3 == 0:
                st = eng.stream(_req(eng, rid, input_ids=(1, 10, 20, 30, 40), max_new_tokens=6))
                next(st)
                eng.cancel(rid, f"c-{idx}")
                term = tuple(st)[-1]
                assert isinstance(term, TerminalChunk)
                return term.outcome
            prompt = (2,) if idx % 3 == 1 else (1, 10, 20, 30)
            return eng.generate(_req(eng, rid, input_ids=prompt, max_new_tokens=5)).outcome

        with ThreadPoolExecutor(max_workers=6) as pool:
            outcomes = list(pool.map(run_mix, range(9)))
        assert all(o in {"FINISHED", "CANCELLED"} for o in outcomes)
        _assert_clean(eng)

        assert eng._batched_executor is not None
        orig_fwd = eng._batched_executor.incremental.forward_paged_batch
        fail_once = {"flag": True}

        def failing_fwd(*args: Any, **kwargs: Any) -> torch.Tensor:
            if fail_once["flag"]:
                fail_once["flag"] = False
                raise RuntimeError("injected paged forward error")
            return orig_fwd(*args, **kwargs)

        monkeypatch.setattr(eng._batched_executor.incremental, "forward_paged_batch", failing_fwd)
        res_err = eng.generate(_req(eng, "mix-fwd-err", input_ids=(1, 10, 20), max_new_tokens=3))
        assert res_err.outcome == "FAILED"
        _assert_clean(eng)

        res_ok = eng.generate(_req(eng, "mix-after-err", input_ids=(1, 10, 20), max_new_tokens=3))
        assert res_ok.outcome == "FINISHED"
        _assert_clean(eng)
    finally:
        assert eng.close()


def test_v05_multi_preemption_greedy_and_stochastic_seed42_parity() -> None:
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
        max_kv_pages=4,
        poison_free_slots=True,
        preemption_mode="recompute",
        max_preemptions_per_request=3,
        min_residency_steps=1,
        project_root=ROOT,
    )
    try:
        cases = [
            ("v5-greedy-0", (1, 10, 20), 6, SamplingSpec(actual_seed=0)),
            ("v5-samp-42", (1, 30, 40), 6, SamplingSpec(mode="sample", temperature=0.8, top_k=20, top_p=1.0, actual_seed=42)),
            ("v5-samp-42-topp", (1, 50, 60, 70, 80, 90), 6, SamplingSpec(mode="sample", temperature=0.8, top_k=20, top_p=0.9, actual_seed=42)),
            ("v5-greedy-1", (1, 11, 22, 33), 5, SamplingSpec(actual_seed=7)),
        ]
        unc_res = {
            rid: unconstrained.generate(_req(unconstrained, rid, input_ids=p, max_new_tokens=n, sampling=s))
            for rid, p, n, s in cases
        }
        with ThreadPoolExecutor(max_workers=4) as pool:
            got_res = {
                res.request_id: res
                for res in pool.map(
                    lambda c: constrained.generate(_req(constrained, c[0], input_ids=c[1], max_new_tokens=c[2], sampling=c[3])),
                    cases,
                )
            }
        total_preemptions = sum(int(r.timings["preemption_count"]) for r in got_res.values())
        assert total_preemptions >= 2
        for rid, _, _, _ in cases:
            g, u = got_res[rid], unc_res[rid]
            assert g.output_token_ids == u.output_token_ids
            assert g.next_output_position == u.next_output_position
            assert g.rng_draws_consumed == u.rng_draws_consumed
            assert g.committed_draw_addresses == u.committed_draw_addresses
            assert g.kv_valid_tokens_per_step == u.kv_valid_tokens_per_step
            assert len(g.query_tokens_per_step) == len(g.output_token_ids)
        _assert_clean(constrained)
    finally:
        assert unconstrained.close()
        assert constrained.close()


def test_v05_cancel_with_unresolved_reader_fence_reclaims_pages_and_closes_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression probe: cancelling a PREEMPT_PENDING request with an active reader fence
    must NOT finalize as physically clean before the reader fence completes, nor strand
    PENDING_FREE pages once the reader fence resolves on an idle/closing engine.
    """
    eng = Engine(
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
        assert eng._batched_executor is not None
        assert eng._paged_store is not None
        fences: list[_DelayedFence] = []
        orig_wrap = eng._batched_executor._wrap_fence

        def wrap_second(fence: CompletionFence) -> CompletionFence:
            if len(fences) == 0 and eng._step_id >= 1:
                d = _DelayedFence(orig_wrap(fence))
                fences.append(d)
                return d
            return orig_wrap(fence)

        monkeypatch.setattr(eng._batched_executor, "_wrap_fence", wrap_second)
        chunks: list[Any] = []
        t = threading.Thread(
            target=lambda: chunks.extend(
                eng.stream(_req(eng, "pr-1", input_ids=(1, 10, 20), max_new_tokens=5))
            )
        )
        t.start()
        while not fences:
            time.sleep(0.005)
        assert fences[0].entered.wait(timeout=5)

        ext_fence = _ControllableFence(complete=False)
        tbl = eng._paged_store.table_for("pr-1")
        eng._paged_store.allocator.register_reader_fence(tbl.pages, ext_fence)

        assert eng.request_preemption("pr-1", reason="DELAYED_READER_AND_WRITER_FENCE") == "PREEMPT_PENDING"
        c_res = eng.cancel("pr-1", "c-pr-1")
        assert c_res.won and c_res.outcome == "CANCELLED" and not c_res.terminal_ready

        # Release writer fence first -> external reader fence still protects page
        fences[0].release.set()
        time.sleep(0.05)
        ps = eng.paged_status
        assert ps is not None
        assert ps["free_pages"] < ps["num_pages"]

        # Resolve external reader fence -> page must be reclaimed to FREE and close() must return True
        ext_fence.set_complete(succeeded=True)
        t.join(timeout=5)
        assert isinstance(chunks[-1], TerminalChunk) and chunks[-1].outcome == "CANCELLED"
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            cur_ps = eng.paged_status
            if cur_ps is not None and cur_ps["free_pages"] == cur_ps["num_pages"]:
                break
            time.sleep(0.01)
        _assert_clean(eng)
    finally:
        assert eng.close()


def test_v03_slow_consumer_and_generator_exit_preserve_sibling_parity() -> None:
    oracle = Engine(kv_mode="contiguous", batching_mode="single_request", project_root=ROOT)
    eng = Engine(
        kv_mode="contiguous",
        batching_mode="continuous_sync",
        max_active_sequences=3,
        max_queued_requests=6,
        max_queued_tokens=256,
        max_stream_queue_chunks=2,
        project_root=ROOT,
    )
    try:
        samp_fast = SamplingSpec(mode="sample", temperature=0.8, top_k=20, actual_seed=77)
        exp_fast = oracle.generate(_req(oracle, "sc-fast", input_ids=(1, 10, 20), max_new_tokens=6, sampling=samp_fast))

        s_slow = eng.stream(_req(eng, "sc-slow", input_ids=(1, 10, 20), max_new_tokens=10))
        s_gen = eng.stream(_req(eng, "sc-genexit", input_ids=(1, 10, 20), max_new_tokens=10))
        s_fast = eng.stream(_req(eng, "sc-fast", input_ids=(1, 10, 20), max_new_tokens=6, sampling=samp_fast))

        assert isinstance(next(s_slow), MetadataChunk)
        assert isinstance(next(s_gen), MetadataChunk)
        first_after_meta = next(s_gen)
        if not isinstance(first_after_meta, TerminalChunk):
            s_gen.close()

        fast_chunks = tuple(s_fast)
        fast_term = fast_chunks[-1]
        assert isinstance(fast_term, TerminalChunk) and fast_term.outcome == "FINISHED"
        assert fast_term.result.output_token_ids == exp_fast.output_token_ids
        assert fast_term.result.committed_draw_addresses == exp_fast.committed_draw_addresses

        slow_rest = tuple(s_slow)
        slow_tokens = [c for c in slow_rest if isinstance(c, TokenChunk)]
        assert len(slow_tokens) <= 2
        assert isinstance(slow_rest[-1], TerminalChunk) and slow_rest[-1].outcome == "CANCELLED"
        metrics = eng.metrics()
        assert metrics["request_totals"]["accepted"] == 3
        _assert_clean(eng)
    finally:
        assert oracle.close()
        assert eng.close()

