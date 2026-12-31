"""Model-backed V0.6 E2E parity, fault/cancel/stale rollback, chunked preemption resume, and CUDA tests."""

from __future__ import annotations

import math
import os
import threading
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
import torch

from illm.capture.schedule import ScheduleCaptureBundle
from illm.capture.streaming import StreamingCaptureBundle
from illm.domain.batched_events import BatchedEventKind as BK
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
from illm.model.spec import ModelError
from illm.sampling import SamplingSpec
from illm.scheduler.continuous import SchedulePlanV1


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
    input_ids: tuple[int, ...] = (1, 10, 20),
    max_new_tokens: int = 5,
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


def test_v06_engine_init_flag_validation_and_prefix_absent() -> None:
    with pytest.raises(IllmError) as prefix_contig_err:
        Engine(
            kv_mode="contiguous",
            batching_mode="continuous_sync",
            enable_prefix_cache=True,
            project_root=ROOT,
        )
    assert prefix_contig_err.value.code is ErrorCode.UNSUPPORTED

    with pytest.raises(IllmError) as prefix_single_err:
        Engine(
            kv_mode="paged",
            batching_mode="single_request",
            enable_prefix_cache=True,
            project_root=ROOT,
        )
    assert prefix_single_err.value.code is ErrorCode.UNSUPPORTED

    with pytest.raises(IllmError) as prefix_conflict_err:
        Engine(
            kv_mode="paged",
            batching_mode="continuous_sync",
            prefill_mode="chunked",
            prefix_index_mode="none",
            enable_prefix_cache=True,
            project_root=ROOT,
        )
    assert prefix_conflict_err.value.code is ErrorCode.INVALID_ARGUMENT

    with pytest.raises(IllmError) as bad_kv:
        Engine(kv_mode="contiguous", batching_mode="continuous_sync", prefill_mode="chunked", project_root=ROOT)
    assert bad_kv.value.code is ErrorCode.UNSUPPORTED

    with pytest.raises(IllmError) as bad_single:
        Engine(kv_mode="paged", batching_mode="single_request", prefill_mode="chunked", project_root=ROOT)
    assert bad_single.value.code is ErrorCode.UNSUPPORTED

    with pytest.raises(IllmError) as bad_chunk:
        Engine(
            kv_mode="paged",
            batching_mode="continuous_sync",
            prefill_mode="chunked",
            chunk_size_tokens=0,
            project_root=ROOT,
        )
    assert bad_chunk.value.code is ErrorCode.INVALID_ARGUMENT

    with pytest.raises(IllmError) as over_chunk:
        Engine(
            kv_mode="paged",
            batching_mode="continuous_sync",
            prefill_mode="chunked",
            max_step_tokens=16,
            max_prefill_tokens_per_step=8,
            chunk_size_tokens=9,
            project_root=ROOT,
        )
    assert over_chunk.value.code is ErrorCode.INVALID_ARGUMENT

    with pytest.raises(IllmError) as bad_backend:
        Engine(
            kv_mode="paged",
            batching_mode="continuous_sync",
            prefill_mode="chunked",
            attention_backend="flash_v99",
            project_root=ROOT,
        )
    assert bad_backend.value.code is ErrorCode.UNSUPPORTED


@pytest.mark.parametrize("chunk_size", [1, 4, 9])  # {1, page_size, 2*page_size + 1} for page_size=4
def test_v06_boundary_chunk_sizes_match_full_and_v02_oracle(chunk_size: int) -> None:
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
        prompt = tuple([1] + [10 + i for i in range(18)])  # 19 tokens > max_prefill_tokens_per_step(16)
        # Note: full_eng allows up to 64 prefill tokens, while chunked_eng admits >16 and chunks it!
        cases = [
            ("greedy-long", prompt, 5, SamplingSpec(actual_seed=0)),
            ("sample-long", prompt, 5, SamplingSpec(mode="sample", temperature=0.85, top_k=20, top_p=0.9, actual_seed=42)),
        ]
        for rid, p_ids, max_new, samp in cases:
            exp_o = oracle.generate(_req(oracle, rid, input_ids=p_ids, max_new_tokens=max_new, sampling=samp))
            exp_f = full_eng.generate(_req(full_eng, rid, input_ids=p_ids, max_new_tokens=max_new, sampling=samp))
            got = chunked_eng.generate(_req(chunked_eng, rid, input_ids=p_ids, max_new_tokens=max_new, sampling=samp))

            assert got.output_token_ids == exp_o.output_token_ids == exp_f.output_token_ids
            assert got.text == exp_o.text == exp_f.text
            assert got.outcome == exp_o.outcome == "FINISHED"
            assert got.finish_reason == exp_o.finish_reason
            assert got.actual_seed == exp_o.actual_seed
            assert got.next_output_position == exp_o.next_output_position
            assert got.rng_draws_consumed == exp_o.rng_draws_consumed
            assert got.committed_draw_addresses == exp_o.committed_draw_addresses
            assert got.kv_valid_tokens_per_step == exp_o.kv_valid_tokens_per_step

            assert got.timings["prefill_mode"] == "chunked"
            assert got.timings["chunk_size_tokens"] == chunk_size
            assert got.timings["prefill_chunks"] == math.ceil(len(p_ids) / chunk_size)
            assert got.timings["computed_prompt_tokens"] == len(p_ids)
        _assert_paged_clean(chunked_eng)
        _assert_paged_clean(full_eng)
    finally:
        assert oracle.close()
        assert full_eng.close()
        assert chunked_eng.close()


def test_v06_mixed_decode_and_chunked_prefill_coscheduling(tmp_path: Path) -> None:
    oracle = Engine(kv_mode="contiguous", batching_mode="single_request", project_root=ROOT)
    engine = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=4,
        max_queued_requests=8,
        max_queued_tokens=512,
        max_step_tokens=12,
        max_prefill_tokens_per_step=8,
        page_size_tokens=4,
        max_kv_pages=24,
        poison_free_slots=True,
        prefill_mode="chunked",
        chunk_size_tokens=4,
        project_root=ROOT,
    )
    try:
        cases = [
            ("dec-0", (1, 10, 20), 8, SamplingSpec(actual_seed=1)),
            ("dec-1", (1, 30, 40, 50), 8, SamplingSpec(mode="sample", temperature=0.8, top_k=16, top_p=0.9, actual_seed=2)),
            ("long-p", tuple([1] + [11 + i for i in range(15)]), 4, SamplingSpec(actual_seed=3)),
        ]
        expected = {
            rid: oracle.generate(_req(oracle, rid, input_ids=p, max_new_tokens=n, sampling=s))
            for rid, p, n, s in cases
        }

        with ThreadPoolExecutor(max_workers=3) as pool:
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
            assert got[rid].text == expected[rid].text
            assert got[rid].committed_draw_addresses == expected[rid].committed_draw_addresses
            assert got[rid].rng_draws_consumed == expected[rid].rng_draws_consumed

        mixed_plans = [
            plan
            for plan in engine.schedule_plans
            if plan.mixed_group is not None
            and any(r.row_type == "decode" for r in plan.mixed_rows)
            and any(r.row_type == "prefill" for r in plan.mixed_rows)
        ]
        assert mixed_plans, "expected mixed steps with both decode reservation and prefill chunks"
        for plan in mixed_plans:
            assert plan.decode_reservation is not None
            assert plan.decode_reservation.reserved_tokens >= 1
            row_types = [r.row_type for r in plan.mixed_rows]
            # Decode rows precede prefill rows in the mixed plan
            first_prefill = row_types.index("prefill")
            assert all(rt == "decode" for rt in row_types[:first_prefill])

        cap_dir = tmp_path / "mixed-sched-cap"
        engine.export_schedule_capture(cap_dir)
        bundle = ScheduleCaptureBundle.open(cap_dir)
        assert bundle.manifest["prefix_capability_absent"] is True
        _assert_paged_clean(engine)
    finally:
        assert oracle.close()
        assert engine.close()


def test_v06_middle_chunk_failure_preserves_cursor_and_releases_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=2,
        max_queued_requests=4,
        max_queued_tokens=256,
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
        orig_launch = engine._batched_executor.launch_group
        cursor_seen_before_fail: list[int] = []

        def fail_on_second_chunk(group: Any) -> None:
            if group.kind == "mixed" and any(
                spec.request_id == "mid-fail" and spec.start_token == 4
                for spec in group.chunk_specs
            ):
                rt = engine._active_batch.get("mid-fail")
                assert rt is not None
                cursor_seen_before_fail.append(rt.committed_context_tokens)
                raise ModelError("INVALID_ARGUMENT", "injected middle-chunk writer error")
            orig_launch(group)

        monkeypatch.setattr(engine._batched_executor, "launch_group", fail_on_second_chunk)

        chunks = list(
            engine.stream(
                _req(
                    engine,
                    "mid-fail",
                    input_ids=tuple(1 + i for i in range(12)),  # 3 chunks of 4: [0,4), [4,8), [8,12)
                    max_new_tokens=3,
                )
            )
        )
        assert cursor_seen_before_fail == [4]
        assert not any(isinstance(c, TokenChunk) for c in chunks)
        term = [c for c in chunks if isinstance(c, TerminalChunk)]
        assert len(term) == 1
        assert term[0].outcome == "FAILED"
        assert term[0].result.timings["prefill_chunks"] == 1
        assert term[0].result.timings["computed_prompt_tokens"] == 4
        assert any(
            ev.kind is BK.SCHEDULER_CHUNK_ABORTED and ev.payload["start_token"] == 4 and ev.payload["cursor_after"] == 4
            for ev in engine.batched_events
        )
        _assert_paged_clean(engine)

        # Follow-up healthy request succeeds with clean pages
        monkeypatch.setattr(engine._batched_executor, "launch_group", orig_launch)
        ok = engine.generate(_req(engine, "after-fail", input_ids=tuple(1 + i for i in range(10)), max_new_tokens=2))
        assert ok.outcome == "FINISHED"
        assert ok.timings["prefill_chunks"] == 3
        _assert_paged_clean(engine)
    finally:
        assert engine.close()


def test_v06_cancel_race_stale_plan_rollback_and_streaming_capture_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    oracle = Engine(kv_mode="contiguous", batching_mode="single_request", project_root=ROOT)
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
        prompt_long = tuple(1 + i for i in range(12))  # 3 chunks of 4
        samp_keep = SamplingSpec(mode="sample", temperature=0.8, top_k=20, top_p=0.9, actual_seed=606)
        exp_keep = oracle.generate(_req(oracle, "keep-ref", input_ids=prompt_long, max_new_tokens=4, sampling=samp_keep))

        # 1. Stale snapshot rollback on Chunk k > 1 (pre-launch): must keep request in _active_batch at cursor=4
        stale_injected = False
        orig_before = engine._before_batch_launch

        def inject_stale_on_chunk1(plan: SchedulePlanV1) -> None:
            nonlocal stale_injected
            orig_before(plan)
            if (
                not stale_injected
                and plan.mixed_rows
                and any(r.request_id == "stale-keep" and r.start_token == 4 for r in plan.mixed_rows)
            ):
                stale_injected = True
                engine._snapshot_version += 1

        monkeypatch.setattr(engine, "_before_batch_launch", inject_stale_on_chunk1)
        cap_keep = tmp_path / "cap-stale-keep"
        res_keep = engine.generate(
            _req(engine, "stale-keep", input_ids=prompt_long, max_new_tokens=4, sampling=samp_keep, capture=cap_keep)
        )
        assert stale_injected is True
        assert res_keep.outcome == "FINISHED"
        assert res_keep.output_token_ids == exp_keep.output_token_ids
        assert res_keep.committed_draw_addresses == exp_keep.committed_draw_addresses
        assert res_keep.timings["prefill_chunks"] == 3
        assert any(ev.kind is BK.SCHEDULER_PLAN_ROLLED_BACK for ev in engine.batched_events)
        # Verify StreamingCaptureBundle v2 passes strict write-ID uniqueness & byte-release parity
        bundle_keep = StreamingCaptureBundle.open(cap_keep)
        assert bundle_keep.manifest["schema_version"] == 2
        _assert_paged_clean(engine)

        # 2. In-flight cancel race during Chunk 1 (delayed fence on middle chunk) + Chunk 0 pre-launch cancel
        monkeypatch.setattr(engine, "_before_batch_launch", orig_before)
        assert engine._batched_executor is not None
        orig_wrap = engine._batched_executor._wrap_fence
        fences: list[_DelayedFence] = []

        def wrap_chunk1(fence: CompletionFence) -> CompletionFence:
            if not fences and "race-cancel" in engine._active_batch:
                rt = engine._active_batch["race-cancel"]
                if rt.committed_context_tokens == 4:
                    delayed = _DelayedFence(orig_wrap(fence))
                    fences.append(delayed)
                    return delayed
            return orig_wrap(fence)

        monkeypatch.setattr(engine._batched_executor, "_wrap_fence", wrap_chunk1)

        cap_cancel = tmp_path / "cap-chunk-cancel"
        stream_chunks: list[Any] = []

        def run_cancel_stream() -> None:
            stream_chunks.extend(
                engine.stream(
                    _req(engine, "race-cancel", input_ids=prompt_long, max_new_tokens=4, capture=cap_cancel)
                )
            )

        t = threading.Thread(target=run_cancel_stream)
        t.start()
        while not fences:
            threading.Event().wait(0.005)
        assert fences[0].entered.wait(timeout=5)

        cancel_out = engine.cancel("race-cancel", "cancel-mid-chunk")
        assert cancel_out.won and cancel_out.outcome == "CANCELLED"
        fences[0].release.set()
        t.join(timeout=10)

        assert not any(isinstance(c, TokenChunk) for c in stream_chunks)
        term = [c for c in stream_chunks if isinstance(c, TerminalChunk)]
        assert len(term) == 1 and term[0].outcome == "CANCELLED"
        assert term[0].result.timings["prefill_chunks"] == 1  # only Chunk 0 committed before cancel!
        assert term[0].result.timings["computed_prompt_tokens"] == 4
        bundle_cancel = StreamingCaptureBundle.open(cap_cancel)
        assert bundle_cancel.manifest["schema_version"] == 2
        _assert_paged_clean(engine)
    finally:
        assert oracle.close()
        assert engine.close()


def test_v06_chunked_preemption_resume_long_history_exceeding_prefill_limit() -> None:
    """Resume history > max_prefill_tokens_per_step across multiple chunks without re-sampling or RNG drift."""
    oracle = Engine(kv_mode="contiguous", batching_mode="single_request", project_root=ROOT)
    # Tight 6-page pool (24 tokens at page_size=4).
    # max_prefill_tokens_per_step=6, chunk_size_tokens=3:
    # r-long has prompt 9 tokens (+ generated tokens -> history up to 14 tokens > 6!)
    # r-other has prompt 7 tokens + 6 generated tokens (4 pages)
    # r-third has prompt 5 tokens + 4 generated tokens (3 pages)
    # Total peak pages = 11 > 6, forcing preemption + multi-chunk recompute resume, while 6 pages
    # keeps 2 requests progressable without exhausting the pool!
    engine = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=3,
        max_queued_requests=8,
        max_queued_tokens=256,
        max_step_tokens=12,
        max_prefill_tokens_per_step=6,
        page_size_tokens=4,
        max_kv_pages=6,
        poison_free_slots=True,
        preemption_mode="recompute",
        max_preemptions_per_request=3,
        min_residency_steps=1,
        prefill_mode="chunked",
        chunk_size_tokens=3,
        project_root=ROOT,
    )
    try:
        cases = [
            ("r-long", tuple(1 + i for i in range(9)), 6, SamplingSpec(mode="sample", temperature=0.85, top_k=20, top_p=0.9, actual_seed=701)),
            ("r-other", tuple(20 + i for i in range(7)), 6, SamplingSpec(mode="sample", temperature=0.85, top_k=20, top_p=0.9, actual_seed=702)),
            ("r-third", tuple(40 + i for i in range(5)), 4, SamplingSpec(actual_seed=703)),
        ]
        expected = {
            rid: oracle.generate(_req(oracle, rid, input_ids=p, max_new_tokens=n, sampling=s))
            for rid, p, n, s in cases
        }

        with ThreadPoolExecutor(max_workers=3) as pool:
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
            assert got[rid].text == expected[rid].text
            assert got[rid].next_output_position == expected[rid].next_output_position
            assert got[rid].rng_draws_consumed == expected[rid].rng_draws_consumed
            assert got[rid].committed_draw_addresses == expected[rid].committed_draw_addresses
            assert got[rid].kv_valid_tokens_per_step == expected[rid].kv_valid_tokens_per_step

        preempted_results = [r for r in got.values() if r.timings["preemption_count"] > 0]
        assert preempted_results, "expected at least one preemption under tight 6-page pool"
        assert any(r.timings["recompute_chunks"] >= 2 for r in preempted_results)
        assert any(r.timings["recomputed_prompt_tokens"] > 6 for r in preempted_results)
        _assert_paged_clean(engine)
    finally:
        assert oracle.close()
        assert engine.close()


def test_v06_multi_prefilling_tight_pool_liveness_and_solo_oversized_resource_exhausted() -> None:
    # 1. Multiple PREFILLING requests with in_progress_reserved_pages under tight pool (preemption disabled)
    tight = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=3,
        max_queued_requests=6,
        max_queued_tokens=256,
        max_step_tokens=16,
        max_prefill_tokens_per_step=8,
        page_size_tokens=4,
        max_kv_pages=5,  # 20 token slots; each request takes 3 pages (12 tokens) -> only 1 can fit at a time!
        poison_free_slots=True,
        preemption_mode="disabled",
        prefill_mode="chunked",
        chunk_size_tokens=4,
        project_root=ROOT,
    )
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(
                pool.map(
                    lambda idx: tight.generate(
                        _req(tight, f"mp-{idx}", input_ids=tuple(1 + i for i in range(10)), max_new_tokens=2)
                    ),
                    range(3),
                )
            )
        assert all(r.outcome == "FINISHED" for r in results)
        _assert_paged_clean(tight)
    finally:
        assert tight.close()

    # 2. Solo request exceeding max_kv_pages mid-prefill fails with RESOURCE_EXHAUSTED (pre-accept or runtime)
    solo = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=2,
        max_queued_requests=4,
        max_queued_tokens=128,
        max_step_tokens=16,
        max_prefill_tokens_per_step=8,
        page_size_tokens=4,
        max_kv_pages=2,  # 8 token slots total
        poison_free_slots=True,
        preemption_mode="recompute",
        prefill_mode="chunked",
        chunk_size_tokens=4,
        project_root=ROOT,
    )
    try:
        try:
            res = solo.generate(_req(solo, "solo-over", input_ids=tuple(1 + i for i in range(10)), max_new_tokens=2))
            assert res.outcome == "FAILED"
            assert res.error_code == ErrorCode.RESOURCE_EXHAUSTED.value
        except IllmError as exc:
            assert exc.code is ErrorCode.RESOURCE_EXHAUSTED
        _assert_paged_clean(solo)
    finally:
        assert solo.close()


def test_v06_real_model_qwen25_05b_cuda_chunked_vs_full_and_mixed_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")
    if not os.environ.get("ILLM_MODEL_CACHE_ROOT") and DEFAULT_GPU_CACHE.is_dir():
        monkeypatch.setenv("ILLM_MODEL_CACHE_ROOT", str(DEFAULT_GPU_CACHE))

    full_engine = Engine(
        model=REAL_MODEL_CONFIG_FP32,
        device="cuda",
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=4,
        max_queued_requests=8,
        max_queued_tokens=512,
        max_step_tokens=64,
        max_prefill_tokens_per_step=64,
        page_size_tokens=4,
        max_kv_pages=64,
        poison_free_slots=True,
        prefill_mode="full",
        project_root=ROOT,
    )
    chunked_engine = Engine(
        model=REAL_MODEL_CONFIG_FP32,
        device="cuda",
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=4,
        max_queued_requests=8,
        max_queued_tokens=512,
        max_step_tokens=24,
        max_prefill_tokens_per_step=16,
        page_size_tokens=4,
        max_kv_pages=64,
        poison_free_slots=True,
        prefill_mode="chunked",
        chunk_size_tokens=8,
        project_root=ROOT,
    )
    bf16_engine = Engine(
        model=REAL_MODEL_CONFIG,
        device="cuda",
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=2,
        max_queued_requests=4,
        max_queued_tokens=256,
        max_step_tokens=24,
        max_prefill_tokens_per_step=16,
        page_size_tokens=4,
        max_kv_pages=32,
        poison_free_slots=True,
        prefill_mode="chunked",
        chunk_size_tokens=8,
        project_root=ROOT,
    )
    try:
        # 1. Single-request chunked vs full parity on real Qwen2.5-0.5B (15-token prompt, chunk_size=8 -> 2 chunks)
        prompt_tokens = tuple(100 + i for i in range(15))
        samp = SamplingSpec(mode="sample", temperature=0.7, top_k=20, top_p=0.9, actual_seed=2026)
        res_full = full_engine.generate(
            _req(full_engine, "qwen-full", input_ids=prompt_tokens, max_new_tokens=6, sampling=samp)
        )
        res_chunked = chunked_engine.generate(
            _req(chunked_engine, "qwen-chunked", input_ids=prompt_tokens, max_new_tokens=6, sampling=samp)
        )
        assert res_full.outcome == res_chunked.outcome == "FINISHED"
        assert res_chunked.output_token_ids == res_full.output_token_ids
        assert res_chunked.text == res_full.text
        assert res_chunked.actual_seed == res_full.actual_seed
        assert res_chunked.next_output_position == res_full.next_output_position
        assert res_chunked.rng_draws_consumed == res_full.rng_draws_consumed
        assert res_chunked.committed_draw_addresses == res_full.committed_draw_addresses
        assert res_chunked.timings["prefill_mode"] == "chunked"
        assert res_chunked.timings["prefill_chunks"] == 2
        assert res_chunked.timings["computed_prompt_tokens"] == 15

        # Also verify bf16 CUDA chunked execution & page conservation cleanly
        res_bf16 = bf16_engine.generate(
            _req(bf16_engine, "qwen-bf16", input_ids=prompt_tokens, max_new_tokens=4, sampling=SamplingSpec(actual_seed=2026))
        )
        assert res_bf16.outcome == "FINISHED"
        assert res_bf16.timings["prefill_chunks"] == 2
        _assert_paged_clean(bf16_engine)

        # 2. Mixed decode + chunked prefill concurrent execution on CUDA
        mixed_cases = [
            ("cuda-d0", (151643, 9707, 11, 1265), 8, SamplingSpec(actual_seed=1)),
            ("cuda-d1", (151643, 785, 2238, 374), 8, SamplingSpec(mode="sample", temperature=0.8, top_k=16, top_p=0.9, actual_seed=2)),
            ("cuda-long", tuple(200 + i for i in range(21)), 4, SamplingSpec(actual_seed=3)),  # 3 chunks: 8+8+5
        ]
        ref_mixed = {
            rid: full_engine.generate(_req(full_engine, rid, input_ids=p, max_new_tokens=n, sampling=s))
            for rid, p, n, s in mixed_cases
        }
        with ThreadPoolExecutor(max_workers=3) as pool:
            got_mixed = {
                res.request_id: res
                for res in pool.map(
                    lambda c: chunked_engine.generate(
                        _req(chunked_engine, c[0], input_ids=c[1], max_new_tokens=c[2], sampling=c[3])
                    ),
                    mixed_cases,
                )
            }
        for rid, _, _, _ in mixed_cases:
            assert got_mixed[rid].outcome == "FINISHED"
            assert got_mixed[rid].output_token_ids == ref_mixed[rid].output_token_ids
            assert got_mixed[rid].text == ref_mixed[rid].text
            assert got_mixed[rid].committed_draw_addresses == ref_mixed[rid].committed_draw_addresses
            assert got_mixed[rid].rng_draws_consumed == ref_mixed[rid].rng_draws_consumed

        assert any(
            plan.mixed_group is not None
            and any(r.row_type == "decode" for r in plan.mixed_rows)
            and any(r.row_type == "prefill" for r in plan.mixed_rows)
            for plan in chunked_engine.schedule_plans
        )

        sched_cap = tmp_path / "qwen-cuda-schedule"
        chunked_engine.export_schedule_capture(sched_cap)
        bundle = ScheduleCaptureBundle.open(sched_cap)
        assert bundle.manifest["prefix_capability_absent"] is True
        _assert_paged_clean(full_engine)
        _assert_paged_clean(chunked_engine)
    finally:
        assert full_engine.close()
        assert chunked_engine.close()
        assert bf16_engine.close()
