"""Model-backed V0.3 continuous batching, parity, cancel, rollback, and drain tests."""

from __future__ import annotations

import threading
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
from illm.kv_cache import KVLayoutSpec
from illm.kv_cache.contiguous import ContiguousSlotPool
from illm.model import LoadedModel, load_model
from illm.model.incremental import IncrementalDecoder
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


@pytest.fixture(scope="module")
def loaded_tiny() -> LoadedModel:
    return load_model(project_root=ROOT)


def _req(
    engine: Engine,
    request_id: str,
    *,
    input_ids: tuple[int, ...] = (1, 100),
    max_new_tokens: int = 3,
    sampling: SamplingSpec | None = None,
    capture: Path | None = None,
) -> GenerationRequest:
    return GenerationRequest(
        model_spec_id=engine.model_spec_id,
        input_token_ids=input_ids,
        max_new_tokens=max_new_tokens,
        sampling=sampling or SamplingSpec(),
        request_id=request_id,
        capture=capture,
        telemetry="off",
    )


def _assert_baseline(engine: Engine) -> None:
    status = engine.resource_status
    assert status
    assert set(status.values()) == {0}
    batch_status = engine.batching_status
    assert batch_status["queued_requests"] == 0
    assert batch_status["queued_tokens"] == 0
    assert batch_status["active_requests"] == 0


def test_contiguous_slot_pool_isolation_and_release(loaded_tiny: LoadedModel) -> None:
    layout = KVLayoutSpec.for_model(loaded_tiny.spec, device="cpu", capacity=16)
    pool = ContiguousSlotPool(layout, max_slots=2)
    assert pool.free_slots == 2
    s0 = pool.acquire("r0")
    s1 = pool.acquire("r1")
    assert s0.slot_id != s1.slot_id
    assert pool.free_slots == 0
    with pytest.raises(ModelError, match="full"):
        pool.acquire("r2")
    lease = s0.store.begin_append((1, 2))
    with pytest.raises(ModelError, match="active KV lease"):
        pool.release(s0.slot_id)
    from illm.executor.fence import ImmediateFence
    lease.abort(ImmediateFence())
    pool.release(s0.slot_id, poison=True)
    assert pool.free_slots == 1
    assert s0.store.valid_tokens == 0
    pool.release(s1.slot_id)
    assert pool.free_slots == 2
    pool.close()


def test_incremental_forward_batch_matches_single_request_forward(loaded_tiny: LoadedModel) -> None:
    layout = KVLayoutSpec.for_model(loaded_tiny.spec, device="cpu", capacity=32)
    decoder = IncrementalDecoder(loaded_tiny.reference, layout)
    pool = ContiguousSlotPool(layout, max_slots=3)

    prompts = [(1, 12, 34), (1, 55, 66, 77, 88, 99), (1,)]
    from illm.executor.fence import ImmediateFence
    fence = ImmediateFence()

    # Single-request reference prefill logits
    single_prefill_logits: list[torch.Tensor] = []
    single_pool = ContiguousSlotPool(layout, max_slots=3)
    for idx, prompt in enumerate(prompts):
        slot = single_pool.acquire(f"single-{idx}")
        lease = slot.store.begin_append(prompt)
        out = decoder.forward(torch.tensor([prompt], dtype=torch.int64), lease)
        lease.commit(fence)
        single_prefill_logits.append(out[0, -1])

    # Batched full-prefill
    max_q = max(len(p) for p in prompts)
    batch_leases = []
    for idx, prompt in enumerate(prompts):
        slot = pool.acquire(f"batch-{idx}")
        batch_leases.append(slot.store.begin_append(prompt))
    input_ids = torch.tensor([list(p) + [0] * (max_q - len(p)) for p in prompts], dtype=torch.int64)
    pos_ids = torch.tensor([list(range(len(p))) + [0] * (max_q - len(p)) for p in prompts], dtype=torch.int64)
    mask_fill = torch.finfo(torch.float32).min
    mask = torch.full((3, 1, max_q, max_q), mask_fill, dtype=torch.float32)
    for row, p in enumerate(prompts):
        q_len = len(p)
        mask[row, 0, :q_len, :q_len] = torch.triu(torch.full((q_len, q_len), mask_fill), diagonal=1)
        if q_len < max_q:
            mask[row, 0, q_len:, 0] = 0.0

    batched_out = decoder.forward_batch(input_ids, pos_ids, mask, batch_leases)
    for row, p in enumerate(prompts):
        batch_leases[row].commit(fence)
        torch.testing.assert_close(batched_out[row, len(p) - 1], single_prefill_logits[row], rtol=1e-4, atol=1e-5)

    # Now compare heterogeneous-length decode step
    decode_tokens = [42, 73, 19]
    single_decode_logits: list[torch.Tensor] = []
    for idx, tok in enumerate(decode_tokens):
        slot = single_pool.slot_for(f"single-{idx}")
        lease = slot.store.begin_append((tok,))
        out = decoder.forward(torch.tensor([[tok]], dtype=torch.int64), lease)
        lease.commit(fence)
        single_decode_logits.append(out[0, 0])

    d_leases = [pool.slot_for(f"batch-{idx}").store.begin_append((tok,)) for idx, tok in enumerate(decode_tokens)]
    max_kv = max(l.end for l in d_leases)
    d_input = torch.tensor([[t] for t in decode_tokens], dtype=torch.int64)
    d_pos = torch.tensor([[l.start] for l in d_leases], dtype=torch.int64)
    d_mask = torch.full((3, 1, 1, max_kv), mask_fill, dtype=torch.float32)
    for row, l in enumerate(d_leases):
        d_mask[row, 0, 0, :l.end] = 0.0
    batched_dec = decoder.forward_batch(d_input, d_pos, d_mask, d_leases)
    for row in range(3):
        d_leases[row].commit(fence)
        torch.testing.assert_close(batched_dec[row, 0], single_decode_logits[row], rtol=1e-4, atol=1e-5)

    for idx in range(3):
        pool.release(pool.slot_for(f"batch-{idx}").slot_id)
        single_pool.release(single_pool.slot_for(f"single-{idx}").slot_id)
    pool.close()
    single_pool.close()


def test_concurrent_continuous_batching_matches_v02_oracle(tmp_path: Path) -> None:
    oracle = Engine(kv_mode="contiguous", batching_mode="single_request", project_root=ROOT)
    batched = Engine(
        kv_mode="contiguous",
        batching_mode="continuous_sync",
        max_active_sequences=4,
        max_queued_requests=16,
        max_queued_tokens=1024,
        max_step_tokens=128,
        max_prefill_tokens_per_step=64,
        project_root=ROOT,
    )
    try:
        cases = [
            ("r0", (1, 10, 20), 4, SamplingSpec(actual_seed=0)),
            ("r1", (2,), 3, SamplingSpec(actual_seed=0)),  # EOS on step 0
            ("r2", (1, 30, 40, 50, 60, 70), 5, SamplingSpec(mode="sample", temperature=0.8, top_k=20, top_p=0.9, actual_seed=101)),
            ("r3", (1, 15), 2, SamplingSpec(mode="sample", temperature=0.9, top_k=15, top_p=0.95, actual_seed=202)),
            ("r4", (1, 80, 81, 82), 6, SamplingSpec(actual_seed=7)),
            ("r5", (1, 90, 91, 92, 93), 4, SamplingSpec(mode="sample", temperature=0.75, top_k=10, top_p=0.85, actual_seed=303)),
            ("r6", (1, 5, 6), 3, SamplingSpec(actual_seed=11)),
            ("r7", (1, 111, 112, 113, 114, 115, 116), 3, SamplingSpec(mode="sample", temperature=1.0, top_k=30, top_p=0.9, actual_seed=404)),
        ]
        oracle_results: dict[str, GenerationResult] = {}
        for rid, prompt, steps, samp in cases:
            oracle_results[rid] = oracle.generate(_req(oracle, rid, input_ids=prompt, max_new_tokens=steps, sampling=samp))

        def run_one(case: tuple[str, tuple[int, ...], int, SamplingSpec]) -> GenerationResult:
            rid, prompt, steps, samp = case
            cap = tmp_path / f"cap-{rid}" if rid in {"r0", "r2"} else None
            return batched.generate(_req(batched, rid, input_ids=prompt, max_new_tokens=steps, sampling=samp, capture=cap))

        with ThreadPoolExecutor(max_workers=8) as pool:
            batched_results = {res.request_id: res for res in pool.map(run_one, cases)}

        for rid, _, _, _ in cases:
            got = batched_results[rid]
            exp = oracle_results[rid]
            assert got.output_token_ids == exp.output_token_ids
            assert got.text == exp.text
            assert got.outcome == exp.outcome == "FINISHED"
            assert got.finish_reason == exp.finish_reason
            assert got.next_output_position == exp.next_output_position
            assert got.rng_draws_consumed == exp.rng_draws_consumed
            assert got.committed_draw_addresses == exp.committed_draw_addresses
            assert got.kv_valid_tokens_per_step == exp.kv_valid_tokens_per_step

        # Verify dynamic multi-request batching actually occurred
        assert any(
            plan.decode_group is not None and len(plan.decode_group.request_ids) > 1
            for plan in batched.schedule_plans
        )
        metrics = batched.metrics()
        assert metrics["request_totals"]["accepted"] == 8
        assert metrics["terminal_outcomes"]["FINISHED"] == 8
        assert metrics["terminal_outcomes"]["DEADLINE_EXCEEDED"] == 0
        _assert_baseline(batched)
    finally:
        assert oracle.close()
        assert batched.close()


class _DelayedFence:
    def __init__(self, base: CompletionFence) -> None:
        self.base = base
        self.entered = threading.Event()
        self.release = threading.Event()

    def wait(self) -> None:
        self.entered.set()
        if not self.release.wait(timeout=5):
            raise RuntimeError("delayed fence timed out")
        self.base.wait()

    def is_complete(self) -> bool | None:
        return self.base.is_complete() if self.release.is_set() else False

    @property
    def succeeded(self) -> bool | None:
        return self.base.succeeded if self.release.is_set() else None


def test_inflight_batch_cancel_and_waiting_cancel_preserve_sibling_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    oracle = Engine(kv_mode="contiguous", batching_mode="single_request", project_root=ROOT)
    batched = Engine(
        kv_mode="contiguous",
        batching_mode="continuous_sync",
        max_active_sequences=3,
        max_queued_requests=8,
        max_queued_tokens=512,
        max_step_tokens=64,
        max_prefill_tokens_per_step=64,
        project_root=ROOT,
    )
    try:
        samp_keep = SamplingSpec(mode="sample", temperature=0.8, top_k=20, top_p=0.9, actual_seed=777)
        expected_keep = oracle.generate(_req(oracle, "keep", input_ids=(1, 20, 30), max_new_tokens=4, sampling=samp_keep))

        assert batched._batched_executor is not None
        fences: list[_DelayedFence] = []
        orig_wrap = batched._batched_executor._wrap_fence

        def wrap_once(fence: CompletionFence) -> CompletionFence:
            if not fences:
                delayed = _DelayedFence(orig_wrap(fence))
                fences.append(delayed)
                return delayed
            return orig_wrap(fence)

        monkeypatch.setattr(batched._batched_executor, "_wrap_fence", wrap_once)

        results: dict[str, list[Any]] = {"keep": [], "cancel-inflight": []}
        errors: list[BaseException] = []

        def run_stream(rid: str, samp: SamplingSpec) -> None:
            try:
                results[rid].extend(batched.stream(_req(batched, rid, input_ids=(1, 20, 30), max_new_tokens=4, sampling=samp)))
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        t_keep = threading.Thread(target=run_stream, args=("keep", samp_keep))
        t_cancel = threading.Thread(target=run_stream, args=("cancel-inflight", SamplingSpec(actual_seed=1)))
        t_keep.start()
        t_cancel.start()

        while not fences:
            threading.Event().wait(0.005)
        assert fences[0].entered.wait(timeout=3)

        # Cancel in-flight request while batch fence is pending
        c_res = batched.cancel("cancel-inflight", "c-1")
        assert c_res.won and c_res.outcome == "CANCELLED"
        assert not c_res.terminal_ready
        # Idempotent / losing second cancel
        assert batched.cancel("cancel-inflight", "c-1").won
        assert not batched.cancel("cancel-inflight", "c-2").won

        fences[0].release.set()
        t_keep.join(timeout=5)
        t_cancel.join(timeout=5)
        assert errors == []

        keep_term = [c for c in results["keep"] if isinstance(c, TerminalChunk)]
        cancel_term = [c for c in results["cancel-inflight"] if isinstance(c, TerminalChunk)]
        assert len(keep_term) == 1 and keep_term[0].outcome == "FINISHED"
        assert keep_term[0].result.output_token_ids == expected_keep.output_token_ids
        assert keep_term[0].result.committed_draw_addresses == expected_keep.committed_draw_addresses
        assert len(cancel_term) == 1 and cancel_term[0].outcome == "CANCELLED"
        assert not any(isinstance(c, TokenChunk) for c in results["cancel-inflight"])
        _assert_baseline(batched)
    finally:
        assert oracle.close()
        assert batched.close()


def test_stale_plan_rollback_before_launch_and_generator_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batched = Engine(
        kv_mode="contiguous",
        batching_mode="continuous_sync",
        max_active_sequences=2,
        max_queued_requests=4,
        max_queued_tokens=128,
        project_root=ROOT,
    )
    try:
        entered = threading.Event()
        proceed = threading.Event()
        launched_rids: list[tuple[str, ...]] = []
        assert batched._batched_executor is not None
        orig_launch = batched._batched_executor.launch_group

        def tracked_launch(group: Any) -> None:
            launched_rids.append(group.request_ids)
            orig_launch(group)

        def hook(plan: SchedulePlanV1) -> None:
            if plan.prefill_group is not None and "victim-stale" in plan.prefill_group.request_ids and not entered.is_set():
                entered.set()
                proceed.wait(timeout=5)

        monkeypatch.setattr(batched._batched_executor, "launch_group", tracked_launch)
        monkeypatch.setattr(batched, "_before_batch_launch", hook)

        victim_stream = batched.stream(_req(batched, "victim-stale", input_ids=(1, 10), max_new_tokens=2))
        assert isinstance(next(victim_stream), MetadataChunk)
        assert entered.wait(timeout=3)
        assert batched.cancel("victim-stale", "stale-cancel").won
        proceed.set()

        chunks = tuple(victim_stream)
        assert len(chunks) == 1 and isinstance(chunks[0], TerminalChunk)
        assert chunks[0].outcome == "CANCELLED"
        assert all("victim-stale" not in rids for rids in launched_rids)
        _assert_baseline(batched)

        # Also test GeneratorExit cleanup
        gen_stream = batched.stream(_req(batched, "gen-close", input_ids=(1, 10), max_new_tokens=4))
        assert isinstance(next(gen_stream), MetadataChunk)
        gen_stream.close()
        c = batched.cancel("gen-close", "after-close")
        assert c.outcome == "CANCELLED" and c.terminal_ready
        _assert_baseline(batched)
    finally:
        assert batched.close()


def test_slow_consumer_bounded_channel_cancels_without_stalling_sibling() -> None:
    engine = Engine(
        kv_mode="contiguous",
        batching_mode="continuous_sync",
        max_active_sequences=2,
        max_queued_requests=4,
        max_queued_tokens=256,
        max_stream_queue_chunks=2,
        project_root=ROOT,
    )
    try:
        slow_stream = engine.stream(_req(engine, "slow", input_ids=(1, 10), max_new_tokens=10))
        fast_stream = engine.stream(_req(engine, "fast", input_ids=(1, 20), max_new_tokens=6))
        assert isinstance(next(slow_stream), MetadataChunk)
        fast_chunks = tuple(fast_stream)
        fast_term = fast_chunks[-1]
        assert isinstance(fast_term, TerminalChunk)
        assert fast_term.outcome == "FINISHED"
        assert len(fast_term.result.output_token_ids) == 6

        # Slow stream was bounded to 2 buffered TokenChunks + TerminalChunk (CANCELLED)
        slow_rest = tuple(slow_stream)
        slow_tokens = [c for c in slow_rest if isinstance(c, TokenChunk)]
        slow_term = slow_rest[-1]
        assert len(slow_tokens) <= 2
        assert isinstance(slow_term, TerminalChunk)
        assert slow_term.outcome == "CANCELLED"
        _assert_baseline(engine)
    finally:
        assert engine.close()


def test_engine_close_draining_rejects_new_and_terminates_stragglers_after_fence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = Engine(
        kv_mode="contiguous",
        batching_mode="continuous_sync",
        max_active_sequences=2,
        max_queued_requests=4,
        max_queued_tokens=256,
        project_root=ROOT,
    )
    assert engine._batched_executor is not None
    fences: list[_DelayedFence] = []
    orig_wrap = engine._batched_executor._wrap_fence

    def wrap(fence: CompletionFence) -> CompletionFence:
        delayed = _DelayedFence(orig_wrap(fence))
        fences.append(delayed)
        return delayed

    monkeypatch.setattr(engine._batched_executor, "_wrap_fence", wrap)
    chunks: list[Any] = []

    def consume() -> None:
        chunks.extend(engine.stream(_req(engine, "straggler", input_ids=(1, 10), max_new_tokens=5)))

    t = threading.Thread(target=consume)
    t.start()
    while not fences:
        threading.Event().wait(0.005)
    assert fences[0].entered.wait(timeout=3)

    close_result: list[bool] = []

    def do_close() -> None:
        close_result.append(engine.close(timeout=0.05))

    closer = threading.Thread(target=do_close)
    closer.start()
    # Wait briefly until draining starts
    while not engine.batching_status["draining"]:
        threading.Event().wait(0.005)

    # New arrival during draining is rejected before acceptance
    with pytest.raises(IllmError) as exc:
        engine.generate(_req(engine, "rejected-during-drain", max_new_tokens=1))
    assert exc.value.code is ErrorCode.OVERLOADED

    # Wait for drain timeout to logically terminate the straggler while fence is still pending
    while True:
        rt = engine._active_batch.get("straggler")
        if rt is None or rt.outcome is not None:
            break
        threading.Event().wait(0.005)

    # Release delayed fence so close() completes fence-safe cleanup
    fences[0].release.set()
    closer.join(timeout=5)
    t.join(timeout=5)
    assert close_result == [True]
    assert any(isinstance(c, TerminalChunk) and c.outcome == "CANCELLED" for c in chunks)


def test_engine_overload_watermark_hysteresis_and_recovery_e2e(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = Engine(
        kv_mode="contiguous",
        batching_mode="continuous_sync",
        max_active_sequences=1,
        max_queued_requests=4,
        max_queued_tokens=200,
        low_watermark_requests=1,
        high_watermark_requests=2,
        project_root=ROOT,
    )
    try:
        assert engine._batched_executor is not None
        fences: list[_DelayedFence] = []
        orig_wrap = engine._batched_executor._wrap_fence

        def wrap_first(fence: CompletionFence) -> CompletionFence:
            if not fences:
                delayed = _DelayedFence(orig_wrap(fence))
                fences.append(delayed)
                return delayed
            return orig_wrap(fence)

        monkeypatch.setattr(engine._batched_executor, "_wrap_fence", wrap_first)

        # Start active request r0 so queue fills
        r0_stream = engine.stream(_req(engine, "r0", max_new_tokens=1))
        assert isinstance(next(r0_stream), MetadataChunk)
        while not fences:
            threading.Event().wait(0.005)
        assert fences[0].entered.wait(timeout=3)

        # Enqueue q1 and q2 -> hits high_watermark_requests == 2 and latches overload!
        q1_stream = engine.stream(_req(engine, "q1", max_new_tokens=1))
        assert isinstance(next(q1_stream), MetadataChunk)
        q2_stream = engine.stream(_req(engine, "q2", max_new_tokens=1))
        assert isinstance(next(q2_stream), MetadataChunk)
        assert engine.batching_status["overloaded_latched"] is True

        # q3 rejected while latched
        with pytest.raises(IllmError) as ov_err:
            next(engine.stream(_req(engine, "q3", max_new_tokens=1)))
        assert ov_err.value.code is ErrorCode.OVERLOADED
        assert ov_err.value.details is not None and "retry_after_ms" in ov_err.value.details

        # Release fence and drain q1, q2 -> latch clears once <= low_watermark_requests
        fences[0].release.set()
        for st in (r0_stream, q1_stream, q2_stream):
            last_chunk = tuple(st)[-1]
            assert isinstance(last_chunk, TerminalChunk) and last_chunk.outcome == "FINISHED"

        # New request succeeds after recovery
        r_after = engine.generate(_req(engine, "r-after", max_new_tokens=2))
        assert r_after.outcome == "FINISHED"
        _assert_baseline(engine)
    finally:
        assert engine.close()

