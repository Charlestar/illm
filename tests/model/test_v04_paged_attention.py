"""Model-backed V0.4 reference gather paged attention, single/batched Engine parity, cancel, and conservation tests."""

from __future__ import annotations

import threading
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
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
from illm.executor.eager import EagerExecutor
from illm.executor.fence import CompletionFence, ImmediateFence
from illm.kv_cache import (
    KVLayoutSpec,
    PagedKVLayoutSpec,
    PagedKVStore,
    PageHandleV1,
)
from illm.kv_cache.contiguous import ContiguousSlotPool
from illm.model import LoadedModel, load_model
from illm.model.incremental import IncrementalDecoder
from illm.model.paged_attention import AttentionPlanV1, build_attention_plan_v1
from illm.model.spec import ModelError
from illm.sampling import SamplingSpec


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


def _assert_paged_baseline(engine: Engine) -> None:
    status = engine.resource_status
    assert status
    assert set(status.values()) == {0}
    paged = engine.paged_status
    assert paged is not None
    assert paged["free_pages"] == paged["num_pages"]
    assert paged["reserved_pages"] == 0
    assert paged["allocated_pages"] == 0
    assert paged["pending_free_pages"] == 0


def test_attention_plan_rejects_stale_table_version_and_stale_epoch(loaded_tiny: LoadedModel) -> None:
    layout = PagedKVLayoutSpec.for_model(loaded_tiny.spec, device="cpu", page_size_tokens=4, num_pages=4)
    store = PagedKVStore(layout, poison_free_slots=True)
    decoder = IncrementalDecoder(loaded_tiny.reference, layout)

    tbl = store.register_request("r-stale")
    lease0 = store.begin_write(tbl, (1, 2, 3))
    plan0 = build_attention_plan_v1((lease0,), is_prefill=True, page_size_tokens=4, attention_mask=None)
    out0 = decoder.forward_paged(torch.tensor([[1, 2, 3]], dtype=torch.int64), lease0, plan0)
    assert out0.shape[1] == 3
    lease0.commit(ImmediateFence())

    # Build a plan with wrong expected_table_version -> must fail closed before executing
    lease1 = store.begin_write(tbl, (4,))
    bad_ver_plan = AttentionPlanV1(
        is_prefill=False,
        batch_size=1,
        query_lengths=(1,),
        context_lengths=(4,),
        page_size_tokens=4,
        block_tables=(tbl.pages,),
        expected_table_versions=(tbl.table_version - 1,),
        write_positions=((3,),),
        attention_mask=None,
    )
    with pytest.raises(ModelError, match="expected_table_version mismatch"):
        decoder.forward_paged(torch.tensor([[4]], dtype=torch.int64), lease1, bad_ver_plan)

    # Build a plan with stale PageHandleV1 epoch -> must fail closed
    stale_handle = PageHandleV1(store.allocator.allocator_instance_id, tbl.pages[0].page_id, tbl.pages[0].allocation_epoch + 1)
    bad_epoch_plan = AttentionPlanV1(
        is_prefill=False,
        batch_size=1,
        query_lengths=(1,),
        context_lengths=(4,),
        page_size_tokens=4,
        block_tables=((stale_handle,),),
        expected_table_versions=(tbl.table_version,),
        write_positions=((3,),),
        attention_mask=None,
    )
    with pytest.raises(ModelError, match="block_table differs"):
        decoder.forward_paged(torch.tensor([[4]], dtype=torch.int64), lease1, bad_epoch_plan)

    lease1.abort(ImmediateFence())
    store.release_request("r-stale", ImmediateFence())
    store.close()


def test_paged_noncontiguous_pages_and_boundaries_match_contiguous_oracle(loaded_tiny: LoadedModel) -> None:
    page_size = 4
    paged_layout = PagedKVLayoutSpec.for_model(loaded_tiny.spec, device="cpu", page_size_tokens=page_size, num_pages=4)
    contig_layout = KVLayoutSpec.for_model(loaded_tiny.spec, device="cpu", capacity=32)
    store = PagedKVStore(paged_layout, poison_free_slots=True)
    c_pool = ContiguousSlotPool(contig_layout, max_slots=1)
    paged_dec = IncrementalDecoder(loaded_tiny.reference, paged_layout)
    contig_dec = IncrementalDecoder(loaded_tiny.reference, contig_layout)
    fence = ImmediateFence()

    # Force non-contiguous page allocation for target request:
    # r-filler takes page 0, r-filler2 takes pages 1 and 2? No:
    # r-filler takes page 0, r-target takes page 1, r-filler2 takes page 2,
    # then r-filler releases page 0 (epoch=1) and r-filler2 remains active until after,
    # forcing r-target's pages to be [1, 3, 0] (non-contiguous + reused epoch 1 page 0)!
    t_fill = store.register_request("r-filler")
    l_fill = store.begin_write(t_fill, (1, 2))
    p_fill = build_attention_plan_v1((l_fill,), is_prefill=True, page_size_tokens=page_size, attention_mask=None)
    paged_dec.forward_paged(torch.tensor([[1, 2]], dtype=torch.int64), l_fill, p_fill)
    l_fill.commit(fence)

    t_target = store.register_request("r-target")
    prompt = (1, 17, 42)  # length 3 = page_size - 1
    c_slot = c_pool.acquire("c-target")

    l_p = store.begin_write(t_target, prompt)
    l_c = c_slot.store.begin_append(prompt)
    plan_p = build_attention_plan_v1((l_p,), is_prefill=True, page_size_tokens=page_size, attention_mask=None)
    out_p = paged_dec.forward_paged(torch.tensor([prompt], dtype=torch.int64), l_p, plan_p)
    out_c = contig_dec.forward(torch.tensor([prompt], dtype=torch.int64), l_c)
    torch.testing.assert_close(out_p, out_c, rtol=1e-5, atol=1e-6)
    l_p.commit(fence)
    l_c.commit(fence)

    t_fill2 = store.register_request("r-filler2")
    l_fill2 = store.begin_write(t_fill2, (1, 2))
    p_fill2 = build_attention_plan_v1((l_fill2,), is_prefill=True, page_size_tokens=page_size, attention_mask=None)
    paged_dec.forward_paged(torch.tensor([[1, 2]], dtype=torch.int64), l_fill2, p_fill2)
    l_fill2.commit(fence)

    # Free r-filler so page 0 goes back to FREE tail with epoch=1 (after page 3)
    store.release_request("r-filler", fence)

    # Decode 7 steps (total 10 tokens -> spans 3 pages with non-contiguous page_ids!)
    for step_tok in (11, 22, 33, 44, 55, 66, 77):
        lp = store.begin_write(t_target, (step_tok,))
        lc = c_slot.store.begin_append((step_tok,))
        plan_d = build_attention_plan_v1((lp,), is_prefill=False, page_size_tokens=page_size, attention_mask=None)
        out_p = paged_dec.forward_paged(torch.tensor([[step_tok]], dtype=torch.int64), lp, plan_d)
        out_c = contig_dec.forward(torch.tensor([[step_tok]], dtype=torch.int64), lc)
        torch.testing.assert_close(out_p, out_c, rtol=1e-5, atol=1e-6)
        lp.commit(fence)
        lc.commit(fence)

    # Verify r-target holds non-contiguous pages [1, 3, 0] with epoch [0, 0, 1]
    assert [h.page_id for h in t_target.pages] == [1, 3, 0]
    assert [h.allocation_epoch for h in t_target.pages] == [0, 0, 1]

    store.release_request("r-target", fence)
    store.release_request("r-filler2", fence)
    c_pool.release(c_slot.slot_id)
    assert store.allocator.free_pages == 4
    store.close()
    c_pool.close()


def test_single_request_eager_and_engine_paged_parity_across_boundaries(loaded_tiny: LoadedModel) -> None:
    # Verify EagerExecutor directly with kv_mode="paged" & page_size_tokens=4
    ex_paged = EagerExecutor(loaded_tiny, "paged", 32, page_size_tokens=4, max_kv_pages=8, poison_free_slots=True)
    ex_none = EagerExecutor(loaded_tiny, "none", 32)
    try:
        ctx: tuple[int, ...] = (1, 10, 20, 30)  # exactly page_size=4
        for step_tok in (40, 50, 60, 70, 80):
            t_p = ex_paged.launch(ctx)
            t_n = ex_none.launch(ctx)
            logits_p = ex_paged.resolve(t_p)
            logits_n = ex_none.resolve(t_n)
            torch.testing.assert_close(
                torch.tensor(logits_p),
                torch.tensor(logits_n),
                rtol=1e-4,
                atol=1e-5,
            )
            ex_paged.commit(t_p)
            ex_none.commit(t_n)
            ctx = (*ctx, step_tok)
    finally:
        ex_paged.close()
        ex_none.close()
    assert set(asdict(ex_paged.resource_status).values()) == {0}

    # Verify Engine single_request paged vs none/contiguous
    eng_none = Engine(kv_mode="none", project_root=ROOT)
    eng_paged = Engine(
        kv_mode="paged",
        batching_mode="single_request",
        page_size_tokens=4,
        max_kv_pages=16,
        poison_free_slots=True,
        project_root=ROOT,
    )
    try:
        for idx, (prompt, max_toks) in enumerate([((1, 5, 6), 5), ((1, 5, 6, 7), 6), ((1, 5, 6, 7, 8), 5)]):
            samp = SamplingSpec(mode="sample", temperature=0.85, top_k=20, top_p=0.9, actual_seed=50 + idx)
            r_n = eng_none.generate(_req(eng_none, f"single-n-{idx}", input_ids=prompt, max_new_tokens=max_toks, sampling=samp))
            r_p = eng_paged.generate(_req(eng_paged, f"single-p-{idx}", input_ids=prompt, max_new_tokens=max_toks, sampling=samp))
            assert r_p.output_token_ids == r_n.output_token_ids
            assert r_p.text == r_n.text
            assert r_p.committed_draw_addresses == r_n.committed_draw_addresses
            assert r_p.kv_valid_tokens_per_step == tuple(len(prompt) + i for i in range(len(r_p.output_token_ids)))
            assert set(eng_paged.resource_status.values()) == {0}
    finally:
        assert eng_none.close()
        assert eng_paged.close()


def test_concurrent_paged_continuous_batching_matches_v02_oracle(tmp_path: Path) -> None:
    oracle = Engine(kv_mode="contiguous", batching_mode="single_request", project_root=ROOT)
    paged = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=4,
        max_queued_requests=16,
        max_queued_tokens=1024,
        max_step_tokens=128,
        max_prefill_tokens_per_step=64,
        page_size_tokens=4,
        max_kv_pages=32,
        poison_free_slots=True,
        project_root=ROOT,
    )
    try:
        cases = [
            ("p0", (1, 10, 20), 4, SamplingSpec(actual_seed=0)),
            ("p1", (2,), 3, SamplingSpec(actual_seed=0)),  # EOS on step 0
            ("p2", (1, 30, 40, 50, 60, 70), 6, SamplingSpec(mode="sample", temperature=0.8, top_k=20, top_p=0.9, actual_seed=101)),
            ("p3", (1, 15, 16, 17), 5, SamplingSpec(mode="sample", temperature=0.9, top_k=15, top_p=0.95, actual_seed=202)),
            ("p4", (1, 80, 81, 82, 83), 6, SamplingSpec(actual_seed=7)),
            ("p5", (1, 90, 91, 92, 93, 94), 4, SamplingSpec(mode="sample", temperature=0.75, top_k=10, top_p=0.85, actual_seed=303)),
            ("p6", (1, 5, 6), 3, SamplingSpec(actual_seed=11)),
            ("p7", (1, 111, 112, 113, 114, 115, 116), 4, SamplingSpec(mode="sample", temperature=1.0, top_k=30, top_p=0.9, actual_seed=404)),
        ]
        oracle_results: dict[str, GenerationResult] = {}
        for rid, prompt, steps, samp in cases:
            oracle_results[rid] = oracle.generate(_req(oracle, rid, input_ids=prompt, max_new_tokens=steps, sampling=samp))

        def run_one(case: tuple[str, tuple[int, ...], int, SamplingSpec]) -> GenerationResult:
            rid, prompt, steps, samp = case
            cap = tmp_path / f"cap-{rid}" if rid in {"p0", "p2"} else None
            return paged.generate(_req(paged, rid, input_ids=prompt, max_new_tokens=steps, sampling=samp, capture=cap))

        with ThreadPoolExecutor(max_workers=8) as pool:
            paged_results = {res.request_id: res for res in pool.map(run_one, cases)}

        for rid, _, _, _ in cases:
            got = paged_results[rid]
            exp = oracle_results[rid]
            assert got.output_token_ids == exp.output_token_ids
            assert got.text == exp.text
            assert got.outcome == exp.outcome == "FINISHED"
            assert got.finish_reason == exp.finish_reason
            assert got.next_output_position == exp.next_output_position
            assert got.rng_draws_consumed == exp.rng_draws_consumed
            assert got.committed_draw_addresses == exp.committed_draw_addresses
            assert got.kv_valid_tokens_per_step == exp.kv_valid_tokens_per_step

        assert any(
            plan.decode_group is not None and len(plan.decode_group.request_ids) > 1
            for plan in paged.schedule_plans
        )
        _assert_paged_baseline(paged)
    finally:
        assert oracle.close()
        assert paged.close()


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


def test_paged_inflight_cancel_and_pool_capacity_deferral(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    oracle = Engine(kv_mode="contiguous", batching_mode="single_request", project_root=ROOT)
    # Tight 4-page pool (16 tokens total at page_size=4)
    paged = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=4,
        max_queued_requests=8,
        max_queued_tokens=256,
        page_size_tokens=4,
        max_kv_pages=4,
        poison_free_slots=True,
        project_root=ROOT,
    )
    try:
        samp_keep = SamplingSpec(mode="sample", temperature=0.8, top_k=20, top_p=0.9, actual_seed=909)
        expected_keep = oracle.generate(_req(oracle, "keep", input_ids=(1, 20, 30, 40, 50), max_new_tokens=4, sampling=samp_keep))

        assert paged._batched_executor is not None
        fences: list[_DelayedFence] = []
        orig_wrap = paged._batched_executor._wrap_fence

        def wrap_once(fence: CompletionFence) -> CompletionFence:
            if not fences:
                delayed = _DelayedFence(orig_wrap(fence))
                fences.append(delayed)
                return delayed
            return orig_wrap(fence)

        monkeypatch.setattr(paged._batched_executor, "_wrap_fence", wrap_once)

        results: dict[str, list[Any]] = {"keep": [], "cancel-me": []}

        def run_stream(rid: str, samp: SamplingSpec) -> None:
            results[rid].extend(
                paged.stream(_req(paged, rid, input_ids=(1, 20, 30, 40, 50), max_new_tokens=4, sampling=samp))
            )

        t_keep = threading.Thread(target=run_stream, args=("keep", samp_keep))
        t_cancel = threading.Thread(target=run_stream, args=("cancel-me", SamplingSpec(actual_seed=1)))
        t_keep.start()
        t_cancel.start()

        while not fences:
            threading.Event().wait(0.005)
        assert fences[0].entered.wait(timeout=3)

        assert paged.cancel("cancel-me", "c-paged").won
        fences[0].release.set()
        t_keep.join(timeout=5)
        t_cancel.join(timeout=5)

        keep_term = [c for c in results["keep"] if isinstance(c, TerminalChunk)]
        cancel_term = [c for c in results["cancel-me"] if isinstance(c, TerminalChunk)]
        assert len(keep_term) == 1 and keep_term[0].outcome == "FINISHED"
        assert keep_term[0].result.output_token_ids == expected_keep.output_token_ids
        assert len(cancel_term) == 1 and cancel_term[0].outcome == "CANCELLED"
        assert not any(isinstance(c, TokenChunk) for c in results["cancel-me"])
        _assert_paged_baseline(paged)

        # Prompt needing > max_kv_pages is rejected pre-accept with RESOURCE_EXHAUSTED
        with pytest.raises(IllmError) as too_big:
            paged.generate(_req(paged, "too-big", input_ids=(1,) * 17, max_new_tokens=1))
        assert too_big.value.code is ErrorCode.RESOURCE_EXHAUSTED
        _assert_paged_baseline(paged)

        # Concurrent requests whose total pages > 4 defer with DEFERRED_KV_CAPACITY (no preemption) and finish cleanly
        def run_gen(idx: int) -> GenerationResult:
            return paged.generate(_req(paged, f"cap-req-{idx}", input_ids=(1, 2, 3, 4, 5, 6, 7, 8, 9), max_new_tokens=2))

        with ThreadPoolExecutor(max_workers=3) as pool:
            cap_results = list(pool.map(run_gen, range(3)))
        assert all(res.outcome == "FINISHED" for res in cap_results)
        assert any(
            decision.reason == "DEFERRED_KV_CAPACITY"
            for plan in paged.schedule_plans
            for decision in plan.decisions
        )
        _assert_paged_baseline(paged)
    finally:
        assert oracle.close()
        assert paged.close()


def test_v04_disabled_preemption_page_boundary_does_not_deadlock() -> None:
    """Regression: 4-token prompt at page_size=4, max_kv_pages=2 (free_pages == decode_reserve == 1)."""
    oracle = Engine(kv_mode="contiguous", batching_mode="single_request", project_root=ROOT)
    paged = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=2,
        max_queued_requests=4,
        max_queued_tokens=128,
        page_size_tokens=4,
        max_kv_pages=2,
        poison_free_slots=True,
        project_root=ROOT,
    )
    try:
        prompt = (1, 10, 20, 30)  # exactly 1 page -> leaves 1 free page == 1 decode_reserve
        exp = oracle.generate(_req(oracle, "boundary-ref", input_ids=prompt, max_new_tokens=4))
        got = paged.generate(_req(paged, "boundary-v04", input_ids=prompt, max_new_tokens=4))
        assert got.outcome == "FINISHED"
        assert got.output_token_ids == exp.output_token_ids
        assert got.kv_valid_tokens_per_step == exp.kv_valid_tokens_per_step
        _assert_paged_baseline(paged)
    finally:
        assert oracle.close()
        assert paged.close()


def test_v04_pre_accept_rejections_do_not_latch_overload_watermark(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pre-accept rejections (RESOURCE_EXHAUSTED, CAPTURE_INCOMPLETE) must not latch overload."""
    from illm.domain.batched_events import BatchedEventKind as BK

    paged = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=1,
        max_queued_requests=3,
        max_queued_tokens=256,
        low_watermark_requests=0,
        high_watermark_requests=2,
        page_size_tokens=4,
        max_kv_pages=2,
        project_root=ROOT,
    )
    try:
        assert paged._batched_executor is not None
        fences: list[_DelayedFence] = []
        orig_wrap = paged._batched_executor._wrap_fence

        def wrap_once(fence: CompletionFence) -> CompletionFence:
            if not fences:
                d = _DelayedFence(orig_wrap(fence))
                fences.append(d)
                return d
            return orig_wrap(fence)

        monkeypatch.setattr(paged._batched_executor, "_wrap_fence", wrap_once)
        active_chunks: list[Any] = []
        t_act = threading.Thread(
            target=lambda: active_chunks.extend(paged.stream(_req(paged, "act-0", input_ids=(1, 10), max_new_tokens=1)))
        )
        t_act.start()
        while not fences:
            threading.Event().wait(0.005)
        assert fences[0].entered.wait(timeout=3)

        # Queue 1 valid request (queued_requests == 1 < high_watermark_requests == 2)
        q0 = paged.stream(_req(paged, "q-0", input_ids=(1, 10), max_new_tokens=1))
        assert isinstance(next(q0), MetadataChunk)
        assert paged.batching_status["overloaded_latched"] is False

        # 1. Oversized prompt rejected pre-accept with RESOURCE_EXHAUSTED -> must NOT latch overload
        with pytest.raises(IllmError) as exc_pages:
            paged.generate(_req(paged, "rej-pages", input_ids=(1,) * 9, max_new_tokens=1))
        assert exc_pages.value.code is ErrorCode.RESOURCE_EXHAUSTED
        assert paged.batching_status["overloaded_latched"] is False

        # 2. Nonempty capture dir rejected pre-accept with CAPTURE_INCOMPLETE -> must NOT latch overload
        bad_cap = tmp_path / "nonempty-cap"
        bad_cap.mkdir()
        (bad_cap / "marker.txt").write_text("occupied", encoding="utf-8")
        with pytest.raises(IllmError) as exc_cap:
            paged.generate(_req(paged, "rej-cap", input_ids=(1, 10), max_new_tokens=1, capture=bad_cap))
        assert exc_cap.value.code is ErrorCode.CAPTURE_INCOMPLETE
        assert paged.batching_status["overloaded_latched"] is False
        assert not any(ev.kind is BK.ENGINE_OVERLOADED for ev in paged.batched_events)

        fences[0].release.set()
        t_act.join(timeout=5)
        assert isinstance(active_chunks[-1], TerminalChunk) and active_chunks[-1].outcome == "FINISHED"
        assert isinstance(tuple(q0)[-1], TerminalChunk)

        ok = paged.generate(_req(paged, "after-preaccept-reject", input_ids=(1, 10), max_new_tokens=1))
        assert ok.outcome == "FINISHED"
        _assert_paged_baseline(paged)
    finally:
        assert paged.close()
