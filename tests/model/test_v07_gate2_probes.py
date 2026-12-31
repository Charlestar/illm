"""Gate 2 empirical probes and regression tests for V0.7 prefix-aware core."""

from __future__ import annotations

from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
import torch

from illm.capture.schedule import ScheduleCaptureBundle, ScheduleCaptureSession
from illm.capture.streaming import StreamingCaptureBundle
from illm.domain.batched_events import BatchedEvent, BatchedEventKind as BK, validate_no_forbidden_v07_keys
from illm.domain.errors import ErrorCode, IllmError
from illm.engine.streaming import Engine
from illm.engine.streaming_contracts import GenerationRequest, GenerationResult
from illm.prefix_cache import (
    CacheOwnershipV1,
    CachePoolIdentityV1,
    PrefixKeyV1,
    validate_four_field_ownership,
)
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
    input_ids: tuple[int, ...],
    max_new_tokens: int = 4,
    sampling: SamplingSpec | None = None,
    capture: Path | None = None,
    prefix_namespace: str | None = None,
    prefix_namespace_salt: str | None = None,
    input_template_digest: str | None = None,
) -> GenerationRequest:
    return GenerationRequest(
        model_spec_id=engine.model_spec_id,
        input_token_ids=input_ids,
        max_new_tokens=max_new_tokens,
        sampling=sampling or SamplingSpec(),
        request_id=request_id,
        telemetry="off",
        capture=capture,
        prefix_namespace=prefix_namespace,
        prefix_namespace_salt=prefix_namespace_salt,
        input_template_digest=input_template_digest,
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
    batch = engine.batching_status
    assert batch["queued_requests"] == 0
    assert batch["preempted_requests"] == 0
    assert batch["active_requests"] == 0


def _capture_first_step_next_logits(
    engine: Engine,
    request: GenerationRequest,
) -> tuple[GenerationResult, tuple[float, ...]]:
    assert engine._batched_executor is not None
    orig_resolve = engine._batched_executor.resolve_group
    captured: list[tuple[float, ...]] = []

    def spy_resolve(group: Any) -> Any:
        rows = orig_resolve(group)
        if request.request_id in group.request_ids and group.kind in ("full_prefill", "mixed"):
            idx = group.request_ids.index(request.request_id)
            if group.kind == "full_prefill" or (
                group.chunk_specs[idx].row_type in ("prefill", "recompute")
                and group.chunk_specs[idx].is_final_chunk
            ):
                captured.append(tuple(float(x) for x in rows[idx]))
        return rows

    engine._batched_executor.resolve_group = spy_resolve  # type: ignore[method-assign]
    try:
        res = engine.generate(request)
        assert len(captured) == 1
        return res, captured[0]
    finally:
        engine._batched_executor.resolve_group = orig_resolve  # type: ignore[method-assign]


@pytest.mark.parametrize("prefill_mode", ["chunked", "full"])
def test_v07_gate2_preemption_resume_reusing_longer_history_does_not_crash_or_corrupt_prompt_timings(
    prefill_mode: str,
) -> None:
    """Regression test: preemption resume matching > len(input_ids) history tokens must not fail-stop Engine or corrupt prompt timings."""
    oracle = Engine(kv_mode="contiguous", batching_mode="single_request", project_root=ROOT)
    r_prompt = (10, 11, 12, 13, 14)  # 5 tokens at page_size=4
    samp = SamplingSpec(actual_seed=77)
    try:
        ora_res = oracle.generate(_req(oracle, "ora", input_ids=r_prompt, max_new_tokens=12, sampling=samp))
    finally:
        assert oracle.close()

    kw: dict[str, Any] = {
        "kv_mode": "paged",
        "batching_mode": "continuous_sync",
        "max_active_sequences": 2,
        "max_queued_requests": 4,
        "max_queued_tokens": 256,
        "max_step_tokens": 16,
        "max_prefill_tokens_per_step": 16,
        "page_size_tokens": 4,
        "max_kv_pages": 8,
        "poison_free_slots": True,
        "preemption_mode": "recompute",
        "max_preemptions_per_request": 4,
        "min_residency_steps": 0,
        "prefill_mode": prefill_mode,
        "prefix_index_mode": "radix",
        "prefix_cache_max_pages": 8,
        "prefix_cache_eviction": "lru_leaf_v1",
        "project_root": ROOT,
    }
    if prefill_mode == "chunked":
        kw["chunk_size_tokens"] = 4

    eng = Engine(**kw)
    try:
        orig_hook = eng._before_batch_launch
        preempt_targets = [4, 6]
        triggered: set[int] = set()

        def hook(plan: Any) -> None:
            rt = eng._active_batch.get("R")
            if rt is not None and len(rt.output) in preempt_targets and len(rt.output) not in triggered:
                triggered.add(len(rt.output))
                status = eng.request_preemption("R", reason=f"PREEMPT_{len(rt.output)}")
                assert status in {"PREEMPTED", "PREEMPT_PENDING"}
            orig_hook(plan)

        eng._before_batch_launch = hook  # type: ignore[method-assign]
        term_res = eng.generate(_req(eng, "R", input_ids=r_prompt, max_new_tokens=12, sampling=samp))

        assert term_res.outcome == "FINISHED"
        assert term_res.timings["preemption_count"] >= 2
        assert term_res.output_token_ids == ora_res.output_token_ids
        assert term_res.committed_draw_addresses == ora_res.committed_draw_addresses
        assert term_res.rng_draws_consumed == ora_res.rng_draws_consumed

        # Prompt-level prefix timings invariants (must reflect initial prompt, never > len(input_ids))
        matched = term_res.timings["matched_prefix_tokens"]
        reused = term_res.timings["reused_prefix_tokens"]
        local = term_res.timings["locally_computed_prompt_tokens"]
        computed = term_res.timings["computed_prompt_tokens"]
        assert 0 <= reused <= matched <= len(r_prompt)
        assert reused <= max(0, len(r_prompt) - 1)
        assert local == len(r_prompt) - reused
        assert computed == local

        eng.drain_prefix_cache()
        _assert_clean_paged_engine(eng)
    finally:
        assert eng.close()


@pytest.mark.parametrize("prefill_mode", ["chunked", "full"])
def test_v07_gate2_full_hit_forced_recompute_mid_node_split_and_suffix_eviction(
    tmp_path: Path,
    prefill_mode: str,
) -> None:
    page_size = 4
    toks_13 = tuple(10 + i for i in range(13))
    toks_8 = toks_13[:8]
    toks_12 = toks_13[:12]

    kw: dict[str, Any] = {
        "kv_mode": "paged",
        "batching_mode": "continuous_sync",
        "max_active_sequences": 3,
        "max_queued_requests": 8,
        "max_queued_tokens": 512,
        "max_step_tokens": 32,
        "max_prefill_tokens_per_step": 32,
        "page_size_tokens": page_size,
        "max_kv_pages": 6,
        "poison_free_slots": True,
        "prefill_mode": prefill_mode,
        "prefix_index_mode": "none",
        "project_root": ROOT,
    }
    if prefill_mode == "chunked":
        kw["chunk_size_tokens"] = 12

    nop = Engine(**kw)
    rad = Engine(
        **{
            **kw,
            "prefix_index_mode": "radix",
            "prefix_cache_max_pages": 4,
            "prefix_cache_eviction": "lru_leaf_v1",
        }
    )
    try:
        samp_a = SamplingSpec(mode="sample", temperature=0.8, top_k=16, top_p=0.9, actual_seed=11)
        samp_b = SamplingSpec(mode="sample", temperature=0.8, top_k=16, top_p=0.9, actual_seed=22)
        samp_c = SamplingSpec(actual_seed=33)

        ra_n, la_n = _capture_first_step_next_logits(nop, _req(nop, "A", input_ids=toks_13, max_new_tokens=3, sampling=samp_a))
        ra_r, la_r = _capture_first_step_next_logits(rad, _req(rad, "A", input_ids=toks_13, max_new_tokens=3, sampling=samp_a))
        assert ra_n.output_token_ids == ra_r.output_token_ids
        torch.testing.assert_close(torch.tensor(la_r), torch.tensor(la_n), rtol=1e-4, atol=1e-5)

        assert rad._prefix_index is not None
        snap_a = rad._prefix_index.snapshot()
        assert len(snap_a.extents) == 1
        assert len(snap_a.extents[0].handles) == 3

        # B sends exact 8-token prompt -> forces mid-extent split at 1 page + forced recompute of last page
        rb_n, lb_n = _capture_first_step_next_logits(nop, _req(nop, "B", input_ids=toks_8, max_new_tokens=3, sampling=samp_b))
        rb_r, lb_r = _capture_first_step_next_logits(rad, _req(rad, "B", input_ids=toks_8, max_new_tokens=3, sampling=samp_b))
        assert rb_r.timings["matched_prefix_tokens"] == 8
        assert rb_r.timings["reused_prefix_tokens"] == 4
        assert rb_r.timings["forced_recompute_tokens"] == 4
        assert rb_r.timings["locally_computed_prompt_tokens"] == 4
        assert rb_n.output_token_ids == rb_r.output_token_ids
        assert rb_n.committed_draw_addresses == rb_r.committed_draw_addresses
        torch.testing.assert_close(torch.tensor(lb_r), torch.tensor(lb_n), rtol=1e-4, atol=1e-5)

        snap_b = rad._prefix_index.snapshot()
        assert len(snap_b.extents) == 2
        assert sorted(len(e.handles) for e in snap_b.extents) == [1, 2]

        # C sends exact 12-token prompt -> splits the 2-page suffix leaf at page 1 (reused=8, forced=4)
        rc_n, lc_n = _capture_first_step_next_logits(nop, _req(nop, "C", input_ids=toks_12, max_new_tokens=3, sampling=samp_c))
        rc_r, lc_r = _capture_first_step_next_logits(rad, _req(rad, "C", input_ids=toks_12, max_new_tokens=3, sampling=samp_c))
        assert rc_r.timings["matched_prefix_tokens"] == 12
        assert rc_r.timings["reused_prefix_tokens"] == 8
        assert rc_r.timings["forced_recompute_tokens"] == 4
        assert rc_r.timings["locally_computed_prompt_tokens"] == 4
        assert rc_n.output_token_ids == rc_r.output_token_ids
        torch.testing.assert_close(torch.tensor(lc_r), torch.tensor(lc_n), rtol=1e-4, atol=1e-5)

        snap_c = rad._prefix_index.snapshot()
        assert len(snap_c.extents) == 3
        assert all(len(e.handles) == 1 for e in snap_c.extents)

        # D fills remaining capacity with 9 unrelated tokens -> evicts unleased leaf [8, 12)
        toks_d = tuple(40 + i for i in range(9))
        rd_n = nop.generate(_req(nop, "D", input_ids=toks_d, max_new_tokens=2))
        rd_r = rad.generate(_req(rad, "D", input_ids=toks_d, max_new_tokens=2))
        assert rd_n.output_token_ids == rd_r.output_token_ids
        assert rad.prefix_cache_status is not None
        assert rad.prefix_cache_status["evictions"] >= 1

        # E reuses [0, 8) cleanly after suffix eviction
        re_n = nop.generate(_req(nop, "E", input_ids=toks_8, max_new_tokens=2))
        re_r = rad.generate(_req(rad, "E", input_ids=toks_8, max_new_tokens=2))
        assert re_n.output_token_ids == re_r.output_token_ids

        cap_path = tmp_path / f"probe_split_{prefill_mode}"
        rad.export_schedule_capture(cap_path)
        bundle = ScheduleCaptureBundle.open(cap_path)
        rep = bundle.kv_inspection_report()
        assert rep["evictions"]["completed_eviction_count"] >= 1
        validate_no_forbidden_v07_keys(rep)
        kv_snaps = [ev for ev in bundle.events if ev.kind is BK.KV_SNAPSHOT]
        assert len(kv_snaps) >= 1
        for snap_ev in kv_snaps:
            for ext in snap_ev.payload["extents"]:
                validate_four_field_ownership(ext["ownership"])

        rad.drain_prefix_cache()
        _assert_clean_paged_engine(nop)
        _assert_clean_paged_engine(rad)
    finally:
        assert nop.close()
        assert rad.close()


def test_v07_gate2_concurrent_overlapping_cold_starts_zero_duplicate_pages(tmp_path: Path) -> None:
    page_size = 4
    prefix_12 = tuple(20 + i for i in range(12))
    r1_toks = prefix_12 + (50,)
    r2_toks = prefix_12[:8] + (51,)

    eng = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=2,
        max_queued_requests=4,
        max_queued_tokens=256,
        max_step_tokens=8,
        max_prefill_tokens_per_step=8,
        page_size_tokens=page_size,
        max_kv_pages=10,
        poison_free_slots=True,
        prefill_mode="chunked",
        chunk_size_tokens=4,
        prefix_index_mode="radix",
        prefix_cache_max_pages=3,
        prefix_cache_eviction="lru_leaf_v1",
        project_root=ROOT,
    )
    nop = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=2,
        max_queued_requests=4,
        max_queued_tokens=256,
        max_step_tokens=8,
        max_prefill_tokens_per_step=8,
        page_size_tokens=page_size,
        max_kv_pages=10,
        poison_free_slots=True,
        prefill_mode="chunked",
        chunk_size_tokens=4,
        prefix_index_mode="none",
        project_root=ROOT,
    )
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(eng.generate, _req(eng, "R1", input_ids=r1_toks, max_new_tokens=3))
            f2 = pool.submit(eng.generate, _req(eng, "R2", input_ids=r2_toks, max_new_tokens=3))
            r1 = f1.result()
            r2 = f2.result()

        r1_n = nop.generate(_req(nop, "R1", input_ids=r1_toks, max_new_tokens=3))
        r2_n = nop.generate(_req(nop, "R2", input_ids=r2_toks, max_new_tokens=3))
        assert r1.output_token_ids == r1_n.output_token_ids
        assert r2.output_token_ids == r2_n.output_token_ids

        assert eng._prefix_index is not None
        snap = eng._prefix_index.snapshot()
        assert snap.cached_pages <= 3
        all_pids = [h.page_id for ext in snap.extents for h in ext.handles]
        assert len(all_pids) == len(set(all_pids))
        assert snap.cached_pages == len(all_pids)

        cap_path = tmp_path / "probe_concurrent_cold"
        eng.export_schedule_capture(cap_path)
        bundle = ScheduleCaptureBundle.open(cap_path)
        validate_no_forbidden_v07_keys(bundle.kv_inspection_report())

        r3 = eng.generate(_req(eng, "R3", input_ids=r2_toks, max_new_tokens=2))
        r3_n = nop.generate(_req(nop, "R3", input_ids=r2_toks, max_new_tokens=2))
        assert r3.output_token_ids == r3_n.output_token_ids

        eng.drain_prefix_cache()
        _assert_clean_paged_engine(eng)
        _assert_clean_paged_engine(nop)
    finally:
        assert eng.close()
        assert nop.close()


def test_v07_gate2_full_prefill_streaming_capture_and_schedule_bundle(tmp_path: Path) -> None:
    page_size = 4
    shared_8 = tuple(30 + i for i in range(8))
    eng = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=3,
        max_queued_requests=8,
        max_queued_tokens=256,
        max_step_tokens=16,
        max_prefill_tokens_per_step=16,
        page_size_tokens=page_size,
        max_kv_pages=5,
        poison_free_slots=True,
        preemption_mode="recompute",
        max_preemptions_per_request=4,
        min_residency_steps=1,
        prefill_mode="full",
        prefix_index_mode="radix",
        prefix_cache_max_pages=4,
        prefix_cache_eviction="lru_leaf_v1",
        project_root=ROOT,
    )
    nop = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=3,
        max_queued_requests=8,
        max_queued_tokens=256,
        max_step_tokens=16,
        max_prefill_tokens_per_step=16,
        page_size_tokens=page_size,
        max_kv_pages=5,
        poison_free_slots=True,
        preemption_mode="recompute",
        max_preemptions_per_request=4,
        min_residency_steps=1,
        prefill_mode="full",
        prefix_index_mode="none",
        project_root=ROOT,
    )
    try:
        # Cold start StreamingCaptureSession (schema_version=2) finalizes COMPLETE
        sc_cold = tmp_path / "stream_cold"
        r0 = eng.generate(_req(eng, "S0", input_ids=shared_8 + (49,), max_new_tokens=2, capture=sc_cold))
        assert r0.outcome == "FINISHED"
        assert r0.capture_error is None
        cb0 = StreamingCaptureBundle.open(sc_cold)
        assert cb0.manifest["schema_version"] == 2
        assert cb0.manifest["finalized"] is True

        # Warm reuse StreamingCaptureSession fails closed with PREFIX_REUSE_V07_NOT_IN_V02_CAPTURE_SCHEMA
        sc_warm = tmp_path / "stream_warm"
        r1 = eng.generate(_req(eng, "S1", input_ids=shared_8 + (50,), max_new_tokens=2, capture=sc_warm))
        assert r1.outcome == "FINISHED"
        assert r1.timings["reused_prefix_tokens"] == 8
        assert r1.timings["computed_prompt_tokens"] == 1
        assert r1.capture_error == "PREFIX_REUSE_V07_NOT_IN_V02_CAPTURE_SCHEMA"
        assert (sc_warm / "INCOMPLETE").exists()

        reqs = [
            ("F0", shared_8 + (51,), 5, SamplingSpec(actual_seed=501)),
            ("F1", shared_8 + (52,), 5, SamplingSpec(actual_seed=502)),
            ("F2", tuple(10 + i for i in range(9)), 5, SamplingSpec(actual_seed=503)),
        ]
        exp = {
            rid: nop.generate(_req(nop, rid, input_ids=toks, max_new_tokens=m, sampling=s))
            for rid, toks, m, s in reqs
        }
        with ThreadPoolExecutor(max_workers=3) as pool:
            got = {
                r.request_id: r
                for r in pool.map(
                    lambda c: eng.generate(_req(eng, c[0], input_ids=c[1], max_new_tokens=c[2], sampling=c[3])),
                    reqs,
                )
            }
        for rid, _, _, _ in reqs:
            assert got[rid].outcome == "FINISHED"
            assert got[rid].output_token_ids == exp[rid].output_token_ids
            assert got[rid].committed_draw_addresses == exp[rid].committed_draw_addresses

        sched_cap = tmp_path / "full_sched"
        eng.export_schedule_capture(sched_cap)
        bundle = ScheduleCaptureBundle.open(sched_cap)
        validate_no_forbidden_v07_keys(bundle.kv_inspection_report())

        eng.drain_prefix_cache()
        _assert_clean_paged_engine(eng)
        _assert_clean_paged_engine(nop)
    finally:
        assert eng.close()
        assert nop.close()


def test_v07_gate2_tight_preemption_eviction_prefix_tiebreak_parity() -> None:
    oracle = Engine(kv_mode="contiguous", batching_mode="single_request", project_root=ROOT)
    eng = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=3,
        max_queued_requests=10,
        max_queued_tokens=512,
        max_step_tokens=8,
        max_prefill_tokens_per_step=8,
        page_size_tokens=4,
        max_kv_pages=5,
        poison_free_slots=True,
        preemption_mode="recompute",
        max_preemptions_per_request=6,
        min_residency_steps=1,
        aging_threshold_steps=2,
        prefill_mode="chunked",
        chunk_size_tokens=4,
        prefix_index_mode="radix",
        prefix_tiebreak="prefix_tiebreak_v1",
        prefix_cache_eviction="lru_leaf_v1",
        prefix_cache_max_pages=5,
        project_root=ROOT,
    )
    nop = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=3,
        max_queued_requests=10,
        max_queued_tokens=512,
        max_step_tokens=8,
        max_prefill_tokens_per_step=8,
        page_size_tokens=4,
        max_kv_pages=5,
        poison_free_slots=True,
        preemption_mode="recompute",
        max_preemptions_per_request=6,
        min_residency_steps=1,
        aging_threshold_steps=2,
        prefill_mode="chunked",
        chunk_size_tokens=4,
        prefix_index_mode="none",
        project_root=ROOT,
    )
    try:
        shared_8 = tuple(40 + i for i in range(8))
        assert (
            eng.generate(_req(eng, "seed", input_ids=shared_8 + (1,), max_new_tokens=2)).output_token_ids
            == nop.generate(_req(nop, "seed", input_ids=shared_8 + (1,), max_new_tokens=2)).output_token_ids
        )
        reqs = [
            ("P0", tuple(10 + i for i in range(9)), 4, SamplingSpec(actual_seed=601)),
            ("P1", shared_8 + (2,), 4, SamplingSpec(actual_seed=602)),
            ("P2", shared_8 + (3,), 4, SamplingSpec(actual_seed=603)),
            ("P3", tuple(25 + i for i in range(8)), 4, SamplingSpec(actual_seed=604)),
            ("P4", shared_8 + (4,), 4, SamplingSpec(actual_seed=605)),
        ]
        exp = {
            rid: oracle.generate(_req(oracle, rid, input_ids=toks, max_new_tokens=m, sampling=s))
            for rid, toks, m, s in reqs
        }
        with ThreadPoolExecutor(max_workers=5) as pool:
            got = {
                r.request_id: r
                for r in pool.map(
                    lambda c: eng.generate(_req(eng, c[0], input_ids=c[1], max_new_tokens=c[2], sampling=c[3])),
                    reqs,
                )
            }
        with ThreadPoolExecutor(max_workers=5) as pool:
            got_nop = {
                r.request_id: r
                for r in pool.map(
                    lambda c: nop.generate(_req(nop, c[0], input_ids=c[1], max_new_tokens=c[2], sampling=c[3])),
                    reqs,
                )
            }
        for rid, _, _, _ in reqs:
            assert got[rid].outcome == "FINISHED"
            assert got_nop[rid].outcome == "FINISHED"
            assert got[rid].output_token_ids == exp[rid].output_token_ids == got_nop[rid].output_token_ids
            assert got[rid].committed_draw_addresses == exp[rid].committed_draw_addresses

        audit = eng.drain_prefix_cache()
        assert audit["drained"] is True
        assert audit["cached_pages"] == 0
        assert audit["request_leases"] == 0
        _assert_clean_paged_engine(eng)
        _assert_clean_paged_engine(nop)
    finally:
        assert oracle.close()
        assert eng.close()
        assert nop.close()


def test_v07_gate2_negative_tamper_and_cross_identity_checks(tmp_path: Path) -> None:
    for bad_key in ("refcount", "cache_refcount"):
        with pytest.raises(IllmError) as exc_own:
            validate_four_field_ownership(
                {
                    "request_lease_count": 0,
                    "inflight_reader_writer_count": 0,
                    "cache_indexed": True,
                    "cache_owner": "extent:ext-1",
                    bad_key: 1,
                }
            )
        assert exc_own.value.code is ErrorCode.CAPTURE_CORRUPT

        with pytest.raises(IllmError) as exc_v07:
            validate_no_forbidden_v07_keys({bad_key: 0})
        assert exc_v07.value.code is ErrorCode.CAPTURE_CORRUPT

    assert not hasattr(CacheOwnershipV1(0, 0, True, "extent:e1"), "refcount")
    assert not hasattr(CacheOwnershipV1(0, 0, True, "extent:e1"), "cache_refcount")

    for raw_key in ("token_ids", "input_token_ids", "prompt_tokens_list", "raw_tokens"):
        with pytest.raises(IllmError) as exc_raw:
            validate_no_forbidden_v07_keys({"payload": {raw_key: [1, 2, 3]}})
        assert exc_raw.value.code is ErrorCode.CAPTURE_CORRUPT

    h0 = {"allocator_instance_id": "alloc-1", "page_id": 0, "allocation_epoch": 0}
    h1 = {"allocator_instance_id": "alloc-1", "page_id": 0, "allocation_epoch": 1}
    ev_rem = BatchedEvent(
        "batched-engine",
        0,
        1000,
        BK.KV_INDEX_ENTRY_REMOVED,
        {
            "transaction_id": "tx-1",
            "extent_id": "ext-1",
            "opaque_path_id": "path-1",
            "eviction_reason": "lru_leaf_v1",
            "lru_seq": 1,
            "expected_index_version": 1,
            "actual_index_version": 2,
            "handles": [h0],
            "ownership_before": {
                "request_lease_count": 0,
                "inflight_reader_writer_count": 0,
                "cache_indexed": True,
                "cache_owner": "extent:ext-1",
            },
            "ownership_after": {
                "request_lease_count": 0,
                "inflight_reader_writer_count": 0,
                "cache_indexed": False,
                "cache_owner": "extent:ext-1",
            },
        },
    )
    ev_clr = BatchedEvent(
        "batched-engine",
        1,
        1001,
        BK.KV_CACHE_OWNER_CLEARED,
        {
            "transaction_id": "tx-1",
            "extent_id": "ext-1",
            "previous_cache_owner": "extent:ext-1",
            "expected_index_version": 2,
            "actual_index_version": 2,
            "handles": [h0],
            "ownership_before": {
                "request_lease_count": 0,
                "inflight_reader_writer_count": 0,
                "cache_indexed": False,
                "cache_owner": "extent:ext-1",
            },
            "ownership_after": {
                "request_lease_count": 0,
                "inflight_reader_writer_count": 0,
                "cache_indexed": False,
                "cache_owner": None,
            },
        },
    )
    ev_page = BatchedEvent(
        "batched-engine",
        2,
        1002,
        BK.KV_PAGE_EVICTED,
        {
            "transaction_id": "tx-1",
            "extent_id": "ext-1",
            "old_epochs": [0],
            "new_epochs": [1],
            "fence_completed": True,
            "expected_index_version": 2,
            "actual_index_version": 2,
            "handles": [h1],
            "ownership_before": {
                "request_lease_count": 0,
                "inflight_reader_writer_count": 0,
                "cache_indexed": False,
                "cache_owner": None,
            },
            "ownership_after": {
                "request_lease_count": 0,
                "inflight_reader_writer_count": 0,
                "cache_indexed": False,
                "cache_owner": None,
            },
        },
    )

    for idx, bad_evs in enumerate(([ev_page], [ev_rem, ev_page], [ev_clr, ev_page])):
        sess = ScheduleCaptureSession(
            tmp_path / f"bad_evict_{idx}",
            identity={"model_spec_id": "a" * 64},
            chunk_policy={
                "prefill_mode": "chunked",
                "chunk_size_tokens": 4,
                "decode_reservation_policy": "one_token_per_eligible_decode_v1",
            },
            prefix_capability_absent=False,
            prefix_cache_policy={"prefix_index_mode": "radix"},
        )
        for ev in bad_evs:
            sess.record_event(ev)
        with pytest.raises(IllmError) as exc_ev:
            sess.finalize()
        assert exc_ev.value.code in (ErrorCode.CAPTURE_INCOMPLETE, ErrorCode.CAPTURE_CORRUPT)

    # Cross-dtype PoolIdentity isolation
    eng = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=2,
        page_size_tokens=4,
        max_kv_pages=8,
        prefill_mode="chunked",
        chunk_size_tokens=4,
        prefix_index_mode="radix",
        project_root=ROOT,
    )
    try:
        id1 = eng._pool_identity
        assert id1 is not None
        id2 = CachePoolIdentityV1(
            software_numerical_contract_digest=id1.software_numerical_contract_digest,
            model_spec_id=id1.model_spec_id,
            weights_digest=id1.weights_digest,
            load_manifest_digest=id1.load_manifest_digest,
            runtime_dtype="bf16",
            kv_layout_id=id1.kv_layout_id,
            kv_layout_digest=id1.kv_layout_digest,
            rope_position_config_digest=id1.rope_position_config_digest,
            attention_backend_contract=id1.attention_backend_contract,
            adapter_identity=id1.adapter_identity,
        )
        assert id1.digest != id2.digest
        k2 = PrefixKeyV1(id2.digest, eng._loaded.tokenizer.revision, "a" * 64, "ns", (1, 2, 3, 4), "")
        assert eng._prefix_index is not None
        assert eng._prefix_index.match(k2, eng._prefix_index.snapshot()).matched_tokens == 0
    finally:
        assert eng.close()
