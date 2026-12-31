"""Model-backed V0.7 E2E differential, full-hit boundary, isolation, tiebreak, preemption+eviction, CLI/drain, and CUDA tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
import torch

from illm.capture.schedule import ScheduleCaptureBundle
from illm.domain.batched_events import BatchedEventKind as BK, validate_no_forbidden_v07_keys
from illm.domain.errors import ErrorCode, IllmError
from illm.engine.streaming import Engine
from illm.engine.streaming_contracts import (
    GenerationRequest,
    GenerationResult,
    MetadataChunk,
    TerminalChunk,
    TokenChunk,
)
from illm.executor.fence import ImmediateFence
from illm.model.spec import ModelError
from illm.sampling import SamplingSpec


ROOT = Path(__file__).resolve().parents[2]
REAL_MODEL_CONFIG = ROOT / "configs" / "models" / "v0_2.yaml"
REAL_MODEL_CONFIG_FP32 = ROOT / "configs" / "models" / "v0_2_fp32.yaml"
DEFAULT_GPU_CACHE = Path("/home/istar/illm-v01-release-gpu-s6j2Pk/.illm/models")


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
    input_ids: tuple[int, ...] = (1, 10, 20, 30, 40),
    max_new_tokens: int = 4,
    sampling: SamplingSpec | None = None,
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
        prefix_namespace=prefix_namespace,
        prefix_namespace_salt=prefix_namespace_salt,
        input_template_digest=input_template_digest,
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


def _capture_first_step_next_logits(engine: Engine, request: GenerationRequest) -> tuple[GenerationResult, tuple[float, ...], MetadataChunk]:
    """Run stream() while recording the first resolved next-token logits row for request.request_id."""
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
        meta: MetadataChunk | None = None
        term: TerminalChunk | None = None
        for chunk in engine.stream(request):
            if isinstance(chunk, MetadataChunk):
                meta = chunk
            elif isinstance(chunk, TerminalChunk):
                term = chunk
        assert meta is not None and term is not None
        assert len(captured) == 1
        return term.result, captured[0], meta
    finally:
        engine._batched_executor.resolve_group = orig_resolve  # type: ignore[method-assign]


@pytest.mark.parametrize("prefill_mode", ["chunked", "full"])
def test_v07_exact_prefix_hit_lengths_and_full_hit_logits_parity(prefill_mode: str) -> None:
    page_size = 4
    oracle = Engine(kv_mode="contiguous", batching_mode="single_request", project_root=ROOT)
    noprefix_kwargs: dict[str, Any] = {
        "kv_mode": "paged",
        "batching_mode": "continuous_sync",
        "max_active_sequences": 3,
        "max_queued_requests": 8,
        "max_queued_tokens": 512,
        "max_step_tokens": 32,
        "max_prefill_tokens_per_step": 32,
        "page_size_tokens": page_size,
        "max_kv_pages": 24,
        "poison_free_slots": True,
        "prefill_mode": prefill_mode,
        "prefix_index_mode": "none",
        "project_root": ROOT,
    }
    if prefill_mode == "chunked":
        noprefix_kwargs["chunk_size_tokens"] = 4
    nop_eng = Engine(**noprefix_kwargs)
    radix_eng = Engine(
        **{
            **noprefix_kwargs,
            "prefix_index_mode": "radix",
            "prefix_cache_max_pages": 16,
            "prefix_cache_eviction": "lru_leaf_v1",
        }
    )
    try:
        assert nop_eng.prefix_cache_status is None
        assert radix_eng.prefix_cache_status is not None
        assert radix_eng.prefix_cache_status["mode"] == "radix"

        # Seed shared 2-page (8-token) prefix + extra tail so 2 pages are indexed
        seed_tokens = (1, 10, 11, 12, 13, 14, 15, 16, 17, 18)
        seed_samp = SamplingSpec(mode="sample", temperature=0.8, top_k=16, top_p=0.9, actual_seed=11)
        seed_nop = nop_eng.generate(_req(nop_eng, "seed-nop", input_ids=seed_tokens, max_new_tokens=3, sampling=seed_samp))
        seed_rad, _, seed_meta = _capture_first_step_next_logits(
            radix_eng, _req(radix_eng, "seed-rad", input_ids=seed_tokens, max_new_tokens=3, sampling=seed_samp)
        )
        assert seed_nop.output_token_ids == seed_rad.output_token_ids
        assert seed_rad.timings["reused_prefix_tokens"] == 0
        assert seed_rad.timings["locally_computed_prompt_tokens"] == len(seed_tokens)
        assert seed_rad.timings["computed_prompt_tokens"] == len(seed_tokens)
        assert seed_meta.prefix_index_mode == "radix"
        assert seed_meta.opaque_namespace is not None

        # Boundary lengths: {1, page_size-1, page_size, page_size+1, 2*page_size, 2*page_size+1}
        boundary_cases: list[tuple[str, tuple[int, ...], int, int, int, int]] = [
            # (label, tokens, exp_matched, exp_reused, exp_forced, exp_local)
            ("len-1", seed_tokens[:1], 0, 0, 0, 1),
            ("len-ps-minus-1", seed_tokens[: page_size - 1], 0, 0, 0, page_size - 1),
            ("len-ps-fullhit", seed_tokens[:page_size], page_size, 0, page_size, page_size),
            ("len-ps-plus-1", seed_tokens[: page_size + 1], page_size, page_size, 0, 1),
            ("len-2ps-fullhit", seed_tokens[: 2 * page_size], 2 * page_size, page_size, page_size, page_size),
            ("len-2ps-plus-1", seed_tokens[: 2 * page_size + 1], 2 * page_size, 2 * page_size, 0, 1),
        ]
        # Verify SamplingSpec/RNG seed variation still reuses exact KV prefix and keeps exact logits/output parity
        for idx, (label, toks, exp_m, exp_r, exp_f, exp_l) in enumerate(boundary_cases):
            samp = SamplingSpec(
                mode="sample" if idx % 2 == 1 else "greedy",
                temperature=0.85 if idx % 2 == 1 else 0.0,
                top_k=16 if idx % 2 == 1 else 0,
                top_p=0.9 if idx % 2 == 1 else 1.0,
                actual_seed=100 + idx,
            )
            res_ora = oracle.generate(_req(oracle, f"ora-{label}", input_ids=toks, max_new_tokens=4, sampling=samp))
            res_nop, logits_nop, meta_nop = _capture_first_step_next_logits(
                nop_eng, _req(nop_eng, f"nop-{label}", input_ids=toks, max_new_tokens=4, sampling=samp)
            )
            res_rad, logits_rad, meta_rad = _capture_first_step_next_logits(
                radix_eng, _req(radix_eng, f"rad-{label}", input_ids=toks, max_new_tokens=4, sampling=samp)
            )

            # NoPrefix MetadataChunk must omit V0.7 prefix_* fields
            meta_nop_dict = meta_nop.to_dict()
            assert not any(k.startswith("prefix_") or "reused_prefix" in k for k in meta_nop_dict)
            assert not any(k.startswith("prefix_") for k in res_nop.timings)

            # Full-hit boundary & count invariants
            assert res_rad.timings["matched_prefix_tokens"] == exp_m
            assert res_rad.timings["reused_prefix_tokens"] == exp_r
            assert res_rad.timings["forced_recompute_tokens"] == exp_f
            assert res_rad.timings["locally_computed_prompt_tokens"] == exp_l
            assert res_rad.timings["computed_prompt_tokens"] == exp_l
            assert exp_r <= max(0, len(toks) - 1)
            assert exp_l >= 1
            assert meta_rad.prefix_index_mode == "radix"
            assert meta_rad.opaque_namespace is not None
            lookup_evs = [
                ev for ev in radix_eng.batched_events
                if ev.kind is BK.KV_PREFIX_LOOKUP and ev.payload["request_id"] == f"rad-{label}"
            ]
            assert len(lookup_evs) == 1
            assert lookup_evs[0].payload["matched_prefix_tokens"] == exp_m
            assert lookup_evs[0].payload["reused_prefix_tokens"] == exp_r
            assert lookup_evs[0].payload["forced_recompute_tokens"] == exp_f
            assert lookup_evs[0].payload["locally_computed_prompt_tokens"] == exp_l

            # Next-token logits parity vs NoPrefix
            torch.testing.assert_close(
                torch.tensor(logits_rad),
                torch.tensor(logits_nop),
                rtol=1e-4,
                atol=1e-5,
            )

            # Exact output, RNG, and terminal parity
            assert res_rad.outcome == res_nop.outcome == res_ora.outcome == "FINISHED"
            assert res_rad.finish_reason == res_nop.finish_reason == res_ora.finish_reason
            assert res_rad.output_token_ids == res_nop.output_token_ids == res_ora.output_token_ids
            assert res_rad.text == res_nop.text == res_ora.text
            assert res_rad.actual_seed == res_nop.actual_seed == res_ora.actual_seed
            assert res_rad.next_output_position == res_nop.next_output_position == res_ora.next_output_position
            assert res_rad.rng_draws_consumed == res_nop.rng_draws_consumed == res_ora.rng_draws_consumed
            assert res_rad.committed_draw_addresses == res_nop.committed_draw_addresses == res_ora.committed_draw_addresses
            assert res_rad.kv_valid_tokens_per_step == res_nop.kv_valid_tokens_per_step == res_ora.kv_valid_tokens_per_step

        # Drain cache cleanly and confirm zero leaks
        drain_audit = radix_eng.drain_prefix_cache()
        assert drain_audit["cached_pages"] == 0
        assert drain_audit["index_entries"] == 0
        _assert_paged_clean(nop_eng)
        _assert_paged_clean(radix_eng)
    finally:
        assert oracle.close()
        assert nop_eng.close()
        assert radix_eng.close()


def test_v07_cross_namespace_salt_template_dtype_isolation_and_explicit_namespace_check() -> None:
    page_size = 4
    base_tokens = (1, 10, 11, 12, 13, 14, 15, 16, 17)
    tmpl_a = "a" * 64
    tmpl_b = "b" * 64

    eng = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=3,
        max_queued_requests=8,
        max_queued_tokens=256,
        max_step_tokens=24,
        max_prefill_tokens_per_step=24,
        page_size_tokens=page_size,
        max_kv_pages=16,
        poison_free_slots=True,
        prefill_mode="chunked",
        chunk_size_tokens=4,
        prefix_index_mode="radix",
        project_root=ROOT,
    )
    eng_strict_ns = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=2,
        max_queued_requests=4,
        max_queued_tokens=128,
        page_size_tokens=page_size,
        max_kv_pages=8,
        prefill_mode="chunked",
        chunk_size_tokens=4,
        prefix_index_mode="radix",
        require_explicit_prefix_namespace=True,
        project_root=ROOT,
    )
    # Different page_size -> distinct kv_layout_digest -> distinct CachePoolIdentityV1
    eng_other_layout = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=2,
        max_queued_requests=4,
        max_queued_tokens=128,
        page_size_tokens=8,
        max_kv_pages=8,
        prefill_mode="chunked",
        chunk_size_tokens=4,
        prefix_index_mode="radix",
        project_root=ROOT,
    )
    try:
        # 1. Seed tenant-a with salt-1 and tmpl_a
        r_seed = eng.generate(
            _req(
                eng,
                "seed-a",
                input_ids=base_tokens,
                max_new_tokens=2,
                prefix_namespace="tenant-a",
                prefix_namespace_salt="salt-1",
                input_template_digest=tmpl_a,
            )
        )
        assert r_seed.outcome == "FINISHED"
        assert r_seed.timings["reused_prefix_tokens"] == 0

        # Same identity hits 8 tokens
        r_hit = eng.generate(
            _req(
                eng,
                "hit-a",
                input_ids=base_tokens,
                max_new_tokens=2,
                prefix_namespace="tenant-a",
                prefix_namespace_salt="salt-1",
                input_template_digest=tmpl_a,
            )
        )
        assert r_hit.timings["matched_prefix_tokens"] == 8
        assert r_hit.timings["reused_prefix_tokens"] == 8

        # Cross-namespace, cross-salt, cross-template all yield hit=0
        for label, ns, salt, tmpl in (
            ("diff-ns", "tenant-b", "salt-1", tmpl_a),
            ("diff-salt", "tenant-a", "salt-2", tmpl_a),
            ("diff-tmpl", "tenant-a", "salt-1", tmpl_b),
        ):
            r_iso = eng.generate(
                _req(
                    eng,
                    f"iso-{label}",
                    input_ids=base_tokens,
                    max_new_tokens=2,
                    prefix_namespace=ns,
                    prefix_namespace_salt=salt,
                    input_template_digest=tmpl,
                )
            )
            assert r_iso.outcome == "FINISHED"
            assert r_iso.timings["matched_prefix_tokens"] == 0
            assert r_iso.timings["reused_prefix_tokens"] == 0
            assert r_iso.output_token_ids == r_seed.output_token_ids

        # 2. Separate engine with distinct kv_layout_digest cold-starts (hit=0)
        r_other_layout = eng_other_layout.generate(
            _req(
                eng_other_layout,
                "other-layout",
                input_ids=base_tokens,
                max_new_tokens=2,
                prefix_namespace="tenant-a",
                prefix_namespace_salt="salt-1",
                input_template_digest=tmpl_a,
            )
        )
        assert r_other_layout.timings["matched_prefix_tokens"] == 0

        # 3. require_explicit_prefix_namespace=True rejects missing prefix_namespace
        with pytest.raises(IllmError) as exc_ns:
            eng_strict_ns.generate(_req(eng_strict_ns, "missing-ns", input_ids=base_tokens, max_new_tokens=1))
        assert exc_ns.value.code is ErrorCode.INVALID_ARGUMENT
        r_explicit = eng_strict_ns.generate(
            _req(eng_strict_ns, "explicit-ns", input_ids=base_tokens, max_new_tokens=1, prefix_namespace="tenant-a")
        )
        assert r_explicit.outcome == "FINISHED"

        eng.drain_prefix_cache()
        eng_strict_ns.drain_prefix_cache()
        eng_other_layout.drain_prefix_cache()
        _assert_paged_clean(eng)
        _assert_paged_clean(eng_strict_ns)
        _assert_paged_clean(eng_other_layout)
    finally:
        assert eng.close()
        assert eng_strict_ns.close()
        assert eng_other_layout.close()


def test_v07_prefix_tiebreak_does_not_starve_aged_requests() -> None:
    aging_threshold = 2
    eng = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=1,
        max_queued_requests=12,
        max_queued_tokens=512,
        max_step_tokens=8,
        max_prefill_tokens_per_step=8,
        page_size_tokens=4,
        max_kv_pages=12,
        poison_free_slots=True,
        aging_threshold_steps=aging_threshold,
        prefill_mode="chunked",
        chunk_size_tokens=4,
        prefix_index_mode="radix",
        prefix_tiebreak="prefix_tiebreak_v1",
        project_root=ROOT,
    )
    try:
        # Note: max_active_sequences=1 would fail radix check unless continuous_sync is explicit;
        # verify batching_mode="continuous_sync" allows radix and serializes 1 active sequence at a time!
        shared_prefix = (1, 10, 11, 12, 13, 14, 15, 16)
        seed_res = eng.generate(
            _req(eng, "seed-tie", input_ids=shared_prefix + (17,), max_new_tokens=1, prefix_namespace="ns-tie")
        )
        assert seed_res.outcome == "FINISHED"

        # Block the single active slot briefly using a running request, queue an aged-candidate with 0 saved tokens
        # and several young requests with 8 saved tokens, then ensure aged-candidate finishes cleanly!
        blocker_started = threading.Event()
        blocker_chunks: list[Any] = []

        def run_blocker() -> None:
            for ch in eng.stream(
                _req(eng, "blocker", input_ids=(1, 50, 51, 52), max_new_tokens=4, prefix_namespace="ns-other")
            ):
                if isinstance(ch, TokenChunk):
                    blocker_started.set()
                blocker_chunks.append(ch)

        with ThreadPoolExecutor(max_workers=6) as pool:
            fb = pool.submit(run_blocker)
            assert blocker_started.wait(timeout=10)
            f_zero = pool.submit(
                eng.generate,
                _req(eng, "zero-save-old", input_ids=(1, 60, 61, 62, 63), max_new_tokens=1, prefix_namespace="ns-zero"),
            )
            high_futs = [
                pool.submit(
                    eng.generate,
                    _req(
                        eng,
                        f"high-save-{i}",
                        input_ids=shared_prefix + (20 + i,),
                        max_new_tokens=1,
                        prefix_namespace="ns-tie",
                    ),
                )
                for i in range(4)
            ]
            fb.result()
            r_zero = f_zero.result()
            r_high = [f.result() for f in high_futs]

        assert r_zero.outcome == "FINISHED"
        assert all(r.outcome == "FINISHED" for r in r_high)
        eng.drain_prefix_cache()
        _assert_paged_clean(eng)
    finally:
        assert eng.close()


def test_v07_eviction_before_preemption_preempted_resume_reuse_and_readonly_protection() -> None:
    oracle = Engine(kv_mode="contiguous", batching_mode="single_request", project_root=ROOT)
    # 6 pages = 24 tokens at page_size=4
    eng = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=3,
        max_queued_requests=8,
        max_queued_tokens=512,
        max_step_tokens=16,
        max_prefill_tokens_per_step=8,
        page_size_tokens=4,
        max_kv_pages=6,
        poison_free_slots=True,
        preemption_mode="recompute",
        max_preemptions_per_request=4,
        min_residency_steps=1,
        prefill_mode="chunked",
        chunk_size_tokens=4,
        prefix_index_mode="radix",
        prefix_cache_eviction="lru_leaf_v1",
        prefix_cache_max_pages=6,
        project_root=ROOT,
    )
    try:
        # 1. Read-only shared prefix protection at allocator/KVStore level
        prefix_toks = (1, 10, 11, 12, 13, 14, 15, 16)
        r_seed = eng.generate(
            _req(eng, "ro-seed", input_ids=prefix_toks + (17,), max_new_tokens=2, prefix_namespace="ns-ro")
        )
        assert r_seed.outcome == "FINISHED"
        assert eng._paged_store is not None
        assert eng._prefix_index is not None
        snap = eng._prefix_index.snapshot()
        assert snap.cached_pages == 2
        cached_handle = snap.extents[0].handles[0]
        with pytest.raises(ModelError, match="not writable"):
            eng._paged_store.allocator.validate_handle(
                cached_handle, expected_state="ALLOCATED", expected_request_id="ro-seed", require_writable=True
            )
        with pytest.raises(ModelError, match="not writable"):
            eng._paged_store.allocator.stage_slot(
                cached_handle,
                0,
                0,
                torch.zeros((eng._paged_store.layout.num_kv_heads, eng._paged_store.layout.head_dim)),
                torch.zeros((eng._paged_store.layout.num_kv_heads, eng._paged_store.layout.head_dim)),
                expected_request_id="ro-seed",
            )
        # Verify _stage_layer fails closed if a write lease ever pointed at a cached page
        fake_tbl = eng._paged_store.register_request("ro-probe")
        fake_tbl._attach_pages((cached_handle,))
        eng._paged_store.allocator._records[cached_handle.page_id].request_leases["ro-probe"] = "probe-lease"
        fake_lease = eng._paged_store.begin_write(fake_tbl, (99,))
        with pytest.raises(ModelError, match="not writable"):
            fake_lease.stage_layer(
                0,
                torch.zeros((1, eng._paged_store.layout.num_kv_heads, 1, eng._paged_store.layout.head_dim)),
                torch.zeros((1, eng._paged_store.layout.num_kv_heads, 1, eng._paged_store.layout.head_dim)),
            )
        fake_lease.abort(ImmediateFence())
        eng._paged_store.release_request("ro-probe", ImmediateFence())

        # 2. Verify eviction happens BEFORE preemption:
        # 2 idle cached pages occupy pool (leaving 4 free); request needing 6 pages evicts idle leaves without preempting!
        r_fit = eng.generate(
            _req(
                eng,
                "evict-first",
                input_ids=tuple(1 if i == 0 else 29 + i for i in range(21)),  # 21 tokens -> 6 pages
                max_new_tokens=2,
                prefix_namespace="ns-fit",
            )
        )
        assert r_fit.outcome == "FINISHED"
        assert r_fit.timings["preemption_count"] == 0
        assert any(ev.kind is BK.KV_PAGE_EVICTED for ev in eng.batched_events)

        # 3. Tight-pool preemption + eviction churn with concurrent requests:
        # Reuses cached prefix on initial prefill AND on PREEMPTED resume over (*input_ids, *output) with locally_computed >= 1!
        eng.drain_prefix_cache()
        cases = [
            ("ch-0", (1, 10, 11, 12, 13, 14, 15, 16, 17), 5, SamplingSpec(mode="sample", temperature=0.85, top_k=16, top_p=0.9, actual_seed=301)),
            ("ch-1", (1, 10, 11, 12, 13, 14, 15, 16, 18), 5, SamplingSpec(mode="sample", temperature=0.85, top_k=16, top_p=0.9, actual_seed=302)),
            ("ch-2", (1, 40, 41, 42, 43, 44, 45, 46, 47), 5, SamplingSpec(actual_seed=303)),
        ]
        expected = {
            rid: oracle.generate(_req(oracle, rid, input_ids=p, max_new_tokens=n, sampling=s))
            for rid, p, n, s in cases
        }
        with ThreadPoolExecutor(max_workers=3) as pool:
            got = {
                res.request_id: res
                for res in pool.map(
                    lambda c: eng.generate(
                        _req(eng, c[0], input_ids=c[1], max_new_tokens=c[2], sampling=c[3], prefix_namespace="ns-churn")
                    ),
                    cases,
                )
            }

        for rid, _, _, _ in cases:
            assert got[rid].outcome == "FINISHED"
            assert got[rid].output_token_ids == expected[rid].output_token_ids
            assert got[rid].text == expected[rid].text
            assert got[rid].committed_draw_addresses == expected[rid].committed_draw_addresses
            assert got[rid].rng_draws_consumed == expected[rid].rng_draws_consumed
            assert got[rid].next_output_position == expected[rid].next_output_position

        preempted_rids = [rid for rid, r in got.items() if r.timings["preemption_count"] > 0]
        assert preempted_rids
        for prid in preempted_rids:
            pr_lookups = [
                ev for ev in eng.batched_events
                if ev.kind is BK.KV_PREFIX_LOOKUP and ev.payload["request_id"] == prid
            ]
            assert len(pr_lookups) >= 2
            assert all(ev.payload["locally_computed_prompt_tokens"] >= 1 for ev in pr_lookups)
        eng.drain_prefix_cache()
        _assert_paged_clean(eng)
    finally:
        assert oracle.close()
        assert eng.close()


def test_v07_live_cli_workload_inspect_kv_and_drain_audit(tmp_path: Path) -> None:
    cap_dir = tmp_path / "v07-demo-capture"
    env = os.environ.copy()
    env.update(
        PYTHONIOENCODING="utf-8",
        PYTHONPATH=str(ROOT / "src"),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )

    run_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "illm",
            "workload",
            "run",
            "fixtures/workloads/v07-shared-prefix-demo.json",
            "--prefill",
            "chunked",
            "--prefix-index",
            "radix",
            "--capture",
            str(cap_dir),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=120,
    )
    assert run_proc.returncode == 0, run_proc.stderr
    summary = json.loads(run_proc.stdout)
    assert summary["request_count"] == 5
    assert all(item["outcome"] == "FINISHED" for item in summary["results"])
    assert summary["prefix_cache_status"]["mode"] == "radix"
    assert summary["prefix_cache_status"]["hits"] >= 2
    assert summary["prefix_cache_status"]["evictions"] >= 1
    assert summary["paged_status"]["allocated_pages"] == summary["prefix_cache_status"]["cached_pages"]
    assert summary["paged_status"]["reserved_pages"] == 0
    assert summary["paged_status"]["pending_free_pages"] == 0
    assert (
        summary["paged_status"]["free_pages"] + summary["paged_status"]["allocated_pages"]
        == summary["paged_status"]["num_pages"]
    )

    results_by_id = {item["request_id"]: item for item in summary["results"]}
    assert results_by_id["prefix-reuse-b"]["timings"]["reused_prefix_tokens"] == 12
    assert results_by_id["prefix-full-hit-c"]["timings"]["matched_prefix_tokens"] == 12
    assert results_by_id["prefix-full-hit-c"]["timings"]["reused_prefix_tokens"] == 8
    assert results_by_id["prefix-full-hit-c"]["timings"]["forced_recompute_tokens"] == 4
    assert results_by_id["prefix-full-hit-c"]["timings"]["locally_computed_prompt_tokens"] == 4
    assert results_by_id["namespace-isolated-d"]["timings"]["matched_prefix_tokens"] == 0

    inspect_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "illm",
            "inspect",
            "kv",
            str(cap_dir),
            "--show-prefix-index",
            "--show-ownership",
            "--show-evictions",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=90,
    )
    assert inspect_proc.returncode == 0, inspect_proc.stderr
    report = json.loads(inspect_proc.stdout)
    assert report["capability"] == "R0"
    assert report["prefix_capability_absent"] is False
    assert report["evictions"]["completed_eviction_count"] >= 1
    assert report["prefix_index"]["extents"] or report["evictions"]["transactions"]
    validate_no_forbidden_v07_keys(report)

    bundle = ScheduleCaptureBundle.open(cap_dir)
    assert bundle.manifest["prefix_capability_absent"] is False
    assert any(ev.kind is BK.KV_PAGE_EVICTED for ev in bundle.events)
    assert any(ev.kind is BK.KV_SNAPSHOT for ev in bundle.events)

    # Engine.drain_prefix_cache() drains cleanly when idle (0 entries/owners/leases/inflight, all pages FREE, epoch++)
    eng = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=2,
        max_queued_requests=4,
        max_queued_tokens=128,
        page_size_tokens=4,
        max_kv_pages=8,
        poison_free_slots=True,
        prefill_mode="chunked",
        chunk_size_tokens=4,
        prefix_index_mode="radix",
        project_root=ROOT,
    )
    try:
        r_done = eng.generate(_req(eng, "drain-seed", input_ids=(1, 10, 11, 12, 13, 14, 15, 16, 17), max_new_tokens=2))
        assert r_done.outcome == "FINISHED"
        assert eng._paged_store is not None
        assert eng._prefix_index is not None
        snap = eng._prefix_index.snapshot()
        assert snap.cached_pages == 2
        ext0 = snap.extents[0]
        epochs_before = [h.allocation_epoch for h in ext0.handles]

        audit = eng.drain_prefix_cache(wait=False)
        assert audit["index_entries"] == 0
        assert audit["cached_pages"] == 0
        assert audit["cache_owners"] == 0
        assert audit["request_leases"] == 0
        assert audit["inflight_accesses"] == 0
        for h, old_ep in zip(ext0.handles, epochs_before):
            assert eng._paged_store.allocator.page_state(h.page_id) == "FREE"
            assert eng._paged_store.allocator.page_epoch(h.page_id) == old_ep + 1
        _assert_paged_clean(eng)
    finally:
        assert eng.close()

    # Engine.drain_prefix_cache(wait=False) fails closed with ENGINE_UNHEALTHY when an active lease exists
    eng_busy = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=2,
        max_queued_requests=4,
        max_queued_tokens=128,
        page_size_tokens=4,
        max_kv_pages=8,
        poison_free_slots=True,
        prefill_mode="chunked",
        chunk_size_tokens=4,
        prefix_index_mode="radix",
        project_root=ROOT,
    )
    try:
        r_busy = eng_busy.generate(_req(eng_busy, "drain-busy-seed", input_ids=(1, 10, 11, 12, 13, 14, 15, 16, 17), max_new_tokens=2))
        assert r_busy.outcome == "FINISHED"
        assert eng_busy._paged_store is not None
        assert eng_busy._prefix_index is not None
        ext_busy = eng_busy._prefix_index.snapshot().extents[0]
        eng_busy._paged_store.allocator._records[ext_busy.handles[0].page_id].request_leases["busy-req"] = "lease-busy"
        with pytest.raises(IllmError) as exc_drain:
            eng_busy.drain_prefix_cache(wait=False)
        assert exc_drain.value.code is ErrorCode.ENGINE_UNHEALTHY
        eng_busy._paged_store.allocator._records[ext_busy.handles[0].page_id].request_leases.pop("busy-req", None)
    finally:
        assert not eng_busy.close()


def test_v07_real_model_qwen25_05b_cuda_prefix_reuse_eviction_and_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")
    if not os.environ.get("ILLM_MODEL_CACHE_ROOT") and DEFAULT_GPU_CACHE.is_dir():
        monkeypatch.setenv("ILLM_MODEL_CACHE_ROOT", str(DEFAULT_GPU_CACHE))

    for cfg_label, cfg_path in (("fp32", REAL_MODEL_CONFIG_FP32), ("bf16", REAL_MODEL_CONFIG)):
        nop_eng = Engine(
            model=cfg_path,
            device="cuda",
            kv_mode="paged",
            batching_mode="continuous_sync",
            max_active_sequences=3,
            max_queued_requests=6,
            max_queued_tokens=512,
            max_step_tokens=32,
            max_prefill_tokens_per_step=16,
            page_size_tokens=4,
            max_kv_pages=16,
            poison_free_slots=True,
            prefill_mode="chunked",
            chunk_size_tokens=8,
            prefix_index_mode="none",
            project_root=ROOT,
        )
        rad_eng = Engine(
            model=cfg_path,
            device="cuda",
            kv_mode="paged",
            batching_mode="continuous_sync",
            max_active_sequences=3,
            max_queued_requests=6,
            max_queued_tokens=512,
            max_step_tokens=32,
            max_prefill_tokens_per_step=16,
            page_size_tokens=4,
            max_kv_pages=16,
            poison_free_slots=True,
            prefill_mode="chunked",
            chunk_size_tokens=8,
            prefix_index_mode="radix",
            prefix_cache_max_pages=4,
            prefix_cache_eviction="lru_leaf_v1",
            project_root=ROOT,
        )
        try:
            # 12-token shared prefix (3 pages at page_size=4) + 1 tail token
            shared_prefix = tuple(100 + i for i in range(12))
            cases = [
                ("seed", shared_prefix + (200,), 4, SamplingSpec(actual_seed=2026)),
                (
                    "warm-hit",
                    shared_prefix + (201, 202),
                    4,
                    SamplingSpec(mode="sample", temperature=0.7, top_k=20, top_p=0.9, actual_seed=2027),
                ),
                ("full-hit", shared_prefix, 4, SamplingSpec(actual_seed=2028)),
                ("evict-trigger", tuple(500 + i for i in range(17)), 3, SamplingSpec(actual_seed=2029)),
            ]

            for label, toks, max_new, samp in cases:
                r_nop = nop_eng.generate(
                    _req(nop_eng, f"{cfg_label}-nop-{label}", input_ids=toks, max_new_tokens=max_new, sampling=samp)
                )
                r_rad = rad_eng.generate(
                    _req(
                        rad_eng,
                        f"{cfg_label}-rad-{label}",
                        input_ids=toks,
                        max_new_tokens=max_new,
                        sampling=samp,
                        prefix_namespace="cuda-ns",
                    )
                )
                assert r_nop.outcome == r_rad.outcome == "FINISHED"
                assert r_rad.output_token_ids == r_nop.output_token_ids
                assert r_rad.text == r_nop.text
                assert r_rad.actual_seed == r_nop.actual_seed
                assert r_rad.committed_draw_addresses == r_nop.committed_draw_addresses
                assert r_rad.rng_draws_consumed == r_nop.rng_draws_consumed

                if label == "warm-hit":
                    assert r_rad.timings["reused_prefix_tokens"] == 12
                    assert r_rad.timings["locally_computed_prompt_tokens"] == 2
                elif label == "full-hit":
                    assert r_rad.timings["matched_prefix_tokens"] == 12
                    assert r_rad.timings["reused_prefix_tokens"] == 8
                    assert r_rad.timings["forced_recompute_tokens"] == 4
                    assert r_rad.timings["locally_computed_prompt_tokens"] == 4

            status = rad_eng.prefix_cache_status
            assert status is not None
            assert status["hits"] >= 2
            assert status["evictions"] >= 1
            rad_eng.drain_prefix_cache()
            _assert_paged_clean(nop_eng)
            _assert_paged_clean(rad_eng)
        finally:
            assert nop_eng.close()
            assert rad_eng.close()
