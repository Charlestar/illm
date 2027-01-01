"""Model-backed differential, fault, and R1 parity tests for M7b compile_only vs eager."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
import torch

from illm.capture.engine_r1 import EngineR1CaptureBundle
from illm.config import OptimizationConfigV1, load_engine_config, validate_engine_config
from illm.domain.errors import ErrorCode
from illm.engine.streaming import Engine
from illm.engine.streaming_contracts import GenerationRequest, TerminalChunk
from illm.executor.batch import BatchedEagerExecutor
from illm.executor.fence import ImmediateFence
from illm.executor.graph import GraphExecutor, check_compile_backend_availability
from illm.kv_cache import PagedKVLayoutSpec
from illm.kv_cache.paged import PagedKVStore
from illm.memory import MemoryPlan
from illm.model.incremental import IncrementalDecoder
from illm.model.loader import load_model, resolve_model
from illm.model.paged_attention import build_attention_plan_v2
from illm.replay.engine_r1 import replay_engine_r1
from illm.sampling import SamplingSpec
from illm.scheduler.continuous import ChunkRangeSpec

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GPU_CACHE = Path("/home/istar/illm-v01-release-gpu-s6j2Pk/.illm/models")


def _require_cuda_and_qwen_cache(monkeypatch: pytest.MonkeyPatch) -> str:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")
    cache_root = os.environ.get("ILLM_MODEL_CACHE_ROOT")
    if not cache_root and DEFAULT_GPU_CACHE.is_dir():
        cache_root = str(DEFAULT_GPU_CACHE)
    if not cache_root:
        pytest.skip("ILLM_MODEL_CACHE_ROOT not configured for Qwen/Qwen2.5-0.5B")
    monkeypatch.setenv("ILLM_MODEL_CACHE_ROOT", cache_root)
    try:
        resolve_model("configs/models/v0_2.yaml", project_root=ROOT)
    except Exception:
        pytest.skip("Qwen/Qwen2.5-0.5B local cache unavailable")
    return cache_root


def _submit_prompts_deterministically(
    engine: Engine,
    prompts: list[str],
    *,
    max_new_tokens: int,
    sampling: SamplingSpec,
) -> list[Any]:
    return [
        engine.generate(
            GenerationRequest(
                model_spec_id=engine.model_spec_id,
                max_new_tokens=max_new_tokens,
                sampling=sampling,
                prompt=prompt,
                request_id=f"diff-req-{idx}",
                telemetry="metrics",
            )
        )
        for idx, prompt in enumerate(prompts)
    ]


def test_cpu_subgraph_differential_mixed_padded_bucket_vs_eager() -> None:
    loaded = load_model("fixture:tiny-decoder", device="cpu", project_root=ROOT)
    layout = PagedKVLayoutSpec.for_model(loaded.spec, device="cpu", page_size_tokens=8, num_pages=16)

    ref_store = PagedKVStore(layout)
    cand_store = PagedKVStore(layout)
    ref_inc = IncrementalDecoder(loaded.reference, layout)
    cand_inc = IncrementalDecoder(loaded.reference, layout)
    gexec = GraphExecutor(
        loaded,
        kv_mode="paged",
        kv_layout_id=layout.layout_id,
        page_size_tokens=8,
        batching_mode="continuous_sync",
        max_active_sequences=2,
        uses_prefix_cache=False,
        candidate_id="m7b-cpu-diff",
        branch_config={"token_buckets": [4, 8], "compile_backend": "aot_eager"},
    )
    ref_exec = BatchedEagerExecutor(loaded, ref_store, ref_inc)
    cand_exec = BatchedEagerExecutor(loaded, cand_store, cand_inc, graph_executor=gexec)

    try:
        # Step 1: 2-row mixed prefill (valid=5 -> padded to bucket 8)
        for store in (ref_store, cand_store):
            store.register_request("r0")
            store.register_request("r1")
        specs_1 = (
            ChunkRangeSpec("r0", "prefill", 0, 3, 3, 3, True, False, 0, 0),
            ChunkRangeSpec("r1", "prefill", 0, 2, 2, 2, True, False, 0, 0),
        )
        slices_1 = ((1, 2, 3), (4, 5))

        ref_g1 = ref_exec.prepare_mixed_group(
            group_id="ref-1", chunk_specs=specs_1, token_slices=slices_1, snapshot_version=0
        )
        ref_exec.launch_group(ref_g1)
        ref_logits_1 = ref_exec.resolve_group(ref_g1)
        ref_exec.commit_row(ref_g1, 0)
        ref_exec.commit_row(ref_g1, 1)
        ref_exec.finish_group(ref_g1)

        dec1, pad1 = cand_exec.plan_mixed_dispatch(batch_size=2, total_valid_tokens=5)
        assert dec1 is not None and dec1.execution_path == "candidate" and pad1 == 3
        cand_g1 = cand_exec.prepare_mixed_group(
            group_id="cand-1",
            chunk_specs=specs_1,
            token_slices=slices_1,
            snapshot_version=0,
            padding_tokens=pad1,
            execution_decision=dec1,
        )
        cand_exec.launch_group(cand_g1)
        cand_logits_1 = cand_exec.resolve_group(cand_g1)
        cand_exec.commit_row(cand_g1, 0)
        cand_exec.commit_row(cand_g1, 1)
        cand_exec.finish_group(cand_g1)

        for r in range(2):
            diff = torch.tensor(ref_logits_1[r]) - torch.tensor(cand_logits_1[r])
            assert float(diff.abs().max().item()) <= 1e-5
            assert torch.isfinite(diff).all()

        # Step 2: mixed decode + new prefill chunk (valid=3 -> padded to bucket 4)
        for store in (ref_store, cand_store):
            store.register_request("r2")
        specs_2 = (
            ChunkRangeSpec("r0", "decode", 3, 1, 4, 4, True, False, 0, ref_store.table_for("r0").table_version),
            ChunkRangeSpec("r2", "prefill", 0, 2, 2, 2, True, False, 0, 0),
        )
        slices_2 = ((6,), (7, 8))

        ref_g2 = ref_exec.prepare_mixed_group(
            group_id="ref-2", chunk_specs=specs_2, token_slices=slices_2, snapshot_version=1
        )
        ref_exec.launch_group(ref_g2)
        ref_logits_2 = ref_exec.resolve_group(ref_g2)
        ref_exec.commit_row(ref_g2, 0)
        ref_exec.commit_row(ref_g2, 1)
        ref_exec.finish_group(ref_g2)

        dec2, pad2 = cand_exec.plan_mixed_dispatch(batch_size=2, total_valid_tokens=3)
        assert dec2 is not None and dec2.execution_path == "candidate" and pad2 == 1
        cand_g2 = cand_exec.prepare_mixed_group(
            group_id="cand-2",
            chunk_specs=specs_2,
            token_slices=slices_2,
            snapshot_version=1,
            padding_tokens=pad2,
            execution_decision=dec2,
        )
        cand_exec.launch_group(cand_g2)
        cand_logits_2 = cand_exec.resolve_group(cand_g2)
        cand_exec.commit_row(cand_g2, 0)
        cand_exec.commit_row(cand_g2, 1)
        cand_exec.finish_group(cand_g2)

        for r in range(2):
            diff = torch.tensor(ref_logits_2[r]) - torch.tensor(cand_logits_2[r])
            assert float(diff.abs().max().item()) <= 1e-5

        assert gexec.stats["cached_graphs"] == 2
        assert build_attention_plan_v2 is not None
    finally:
        for rid in ("r0", "r1", "r2"):
            ref_store.release_request(rid, ImmediateFence())
            cand_store.release_request(rid, ImmediateFence())
        ref_store.allocator.reclaim_completed()
        cand_store.allocator.reclaim_completed()
        ref_exec.close()
        cand_exec.close()


def test_cpu_engine_differential_r1_parity_fallback_and_cancel_oom(tmp_path: Path) -> None:
    common: dict[str, Any] = {
        "schema_version": 1,
        "model": "fixture:tiny-decoder",
        "device": "cpu",
        "kv_mode": "paged",
        "batching_mode": "continuous_sync",
        "prefill_mode": "chunked",
        "chunk_size_tokens": 4,
        "page_size_tokens": 8,
        "max_kv_pages": 16,
        "max_context_tokens": 64,
        "memory_budget_bytes": 128 * 1024 * 1024,
        "max_active_sequences": 3,
        "max_queued_requests": 8,
        "max_queued_tokens": 512,
        "preemption_mode": "recompute",
        "prefix_index_mode": "radix",
        "prefix_cache_max_pages": 8,
        "prefix_tiebreak": "prefix_tiebreak_v1",
        "capture_profile": "engine-r1",
    }
    ref_cap = tmp_path / "ref-r1"
    cand_cap = tmp_path / "cand-r1"
    ref_cfg = validate_engine_config({**common, "executor_mode": "eager", "capture_path": str(ref_cap)})
    cand_cfg = validate_engine_config({
        **common,
        "executor_mode": "compile_only",
        "capture_path": str(cand_cap),
        "optimization": {
            "selected_branch": "m7b",
            "candidate_enabled": True,
            "candidate_id": "m7b-cpu-aot",
            "candidate_mode": "compile_only",
            "branch_config": {
                "token_buckets": [4, 8, 16, 32],
                "compile_backend": "aot_eager",
                "candidate_workspace_bytes": 1024 * 1024,
            },
            "experimental_repro": True,
        },
    })

    prompts = ["hello world", "hello there", "tiny decoder test"]
    ref_eng = Engine(**ref_cfg.engine_kwargs())
    try:
        ref_greedy = _submit_prompts_deterministically(
            ref_eng, prompts, max_new_tokens=6, sampling=SamplingSpec(mode="greedy")
        )
    finally:
        assert ref_eng.close() is True

    cand_eng = Engine(**cand_cfg.engine_kwargs())
    try:
        cand_greedy = _submit_prompts_deterministically(
            cand_eng, prompts, max_new_tokens=6, sampling=SamplingSpec(mode="greedy")
        )
        assert cand_eng.optimization_status["adapter_stats"]["candidate_count"] > 0
    finally:
        assert cand_eng.close() is True

    for r_res, c_res in zip(ref_greedy, cand_greedy):
        assert c_res.output_token_ids == r_res.output_token_ids
        assert c_res.text == r_res.text
        assert c_res.execution_path == "candidate"
        assert c_res.finish_reason == r_res.finish_reason

    # R1 replay parity (state invariants, queues, request states & draw digests;
    # memory_plan_digest intentionally reflects candidate_workspace_bytes=1 MiB)
    ref_replay = replay_engine_r1(EngineR1CaptureBundle.open(ref_cap), assert_digests=True)
    cand_replay = replay_engine_r1(EngineR1CaptureBundle.open(cand_cap), assert_digests=True)
    assert cand_replay.state.memory_plan_digest != ref_replay.state.memory_plan_digest
    assert cand_replay.state.queues == ref_replay.state.queues
    assert cand_replay.state.requests == ref_replay.state.requests
    assert cand_replay.state.allocator.pages == ref_replay.state.allocator.pages
    assert cand_replay.state.prefix_index == ref_replay.state.prefix_index

    # Sampling RNG draw parity + bucket miss fallback + cancel rollback
    sample_spec = SamplingSpec(mode="sample", temperature=0.8, top_p=0.9, actual_seed=42)
    ref_s = Engine(**validate_engine_config({**common, "capture_profile": "off"}).engine_kwargs())
    cand_s = Engine(
        **validate_engine_config({
            **common,
            "capture_profile": "off",
            "executor_mode": "compile_only",
            "chunk_size_tokens": 8,
            "optimization": {
                "selected_branch": "m7b",
                "candidate_enabled": True,
                "candidate_id": "m7b-fb",
                "candidate_mode": "compile_only",
                "branch_config": {"token_buckets": [2, 4], "compile_backend": "aot_eager"},
                "experimental_repro": True,
            },
        }).engine_kwargs()
    )
    try:
        # 6-token prompt with chunk_size=8 exceeds max_bucket=4 -> prefill falls back cleanly, decode runs candidate
        r_out = ref_s.generate(
            GenerationRequest(
                model_spec_id=ref_s.model_spec_id,
                max_new_tokens=4,
                sampling=sample_spec,
                input_token_ids=(1, 2, 3, 4, 5, 6),
                request_id="sample-req",
            )
        )
        c_out = cand_s.generate(
            GenerationRequest(
                model_spec_id=cand_s.model_spec_id,
                max_new_tokens=4,
                sampling=sample_spec,
                input_token_ids=(1, 2, 3, 4, 5, 6),
                request_id="sample-req",
            )
        )
        assert c_out.output_token_ids == r_out.output_token_ids
        assert c_out.rng_draws_consumed == r_out.rng_draws_consumed
        assert c_out.committed_draw_addresses == r_out.committed_draw_addresses
        assert c_out.execution_path == "fallback"
        assert c_out.fallback_reason is not None and "bucket_miss" in c_out.fallback_reason

        # Cancel rollback leaves zero leaked resources
        gen = cand_s.stream(
            GenerationRequest(
                model_spec_id=cand_s.model_spec_id,
                max_new_tokens=10,
                sampling=SamplingSpec(mode="greedy"),
                input_token_ids=(1, 2, 3),
                request_id="cancel-req",
            )
        )
        next(gen)
        cand_s.cancel("cancel-req", "test-cancel")
        chunks = list(gen)
        assert isinstance(chunks[-1], TerminalChunk)
        assert chunks[-1].outcome in {"CANCELLED", "FINISHED"}

        # OOM / max_kv_pages rejection leaves zero leaked pages
        with pytest.raises(Exception) as oom_exc:
            cand_s.generate(
                GenerationRequest(
                    model_spec_id=cand_s.model_spec_id,
                    max_new_tokens=4,
                    sampling=SamplingSpec(mode="greedy"),
                    input_token_ids=tuple([1] * 140),
                    request_id="oom-req",
                )
            )
        assert getattr(oom_exc.value, "code", None) in {ErrorCode.CONTEXT_LIMIT_EXCEEDED, ErrorCode.RESOURCE_EXHAUSTED}
        assert cand_s.resource_status["kv_valid_tokens"] == 0
        assert cand_s.resource_status["kv_write_leases"] == 0
    finally:
        assert ref_s.close() is True
        assert cand_s.close() is True


def _run_cuda_qwen2_differential(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    compile_backend: str,
) -> None:
    _require_cuda_and_qwen_cache(monkeypatch)
    if compile_backend == "inductor":
        avail, _, reason = check_compile_backend_availability("cuda:0", "inductor")
        if not avail:
            pytest.skip(f"CUDA inductor unavailable on host: {reason}")

    ref_cfg = load_engine_config(ROOT / "examples" / "v1.1" / "reference.yaml")
    cand_cfg = load_engine_config(ROOT / "examples" / "v1.1" / "candidate.yaml")

    ref_dict = ref_cfg.to_dict()
    ref_dict["capture_profile"] = "engine-r1"
    ref_dict["capture_path"] = str(tmp_path / f"gpu-ref-{compile_backend}-r1")
    cand_dict = cand_cfg.to_dict()
    cand_dict["capture_profile"] = "engine-r1"
    cand_dict["capture_path"] = str(tmp_path / f"gpu-cand-{compile_backend}-r1")
    cand_dict["optimization"]["branch_config"]["compile_backend"] = compile_backend

    ref_v = validate_engine_config(ref_dict)
    cand_v = validate_engine_config(cand_dict)

    prompts = [
        "Explain continuous batching in one sentence.",
        "Explain continuous batching and paged KV cache.",
        "Write a concise summary of GPU kernel launch overhead.",
    ]
    greedy = SamplingSpec(mode="greedy")
    sampled = SamplingSpec(mode="sample", temperature=0.7, top_p=0.9, actual_seed=12345)

    # Serial single-GPU execution: reference first, shutdown, then candidate
    def _run_concurrent(engine: Engine) -> list[Any]:
        def _one(idx: int, prompt: str) -> Any:
            return engine.generate(
                GenerationRequest(
                    model_spec_id=engine.model_spec_id,
                    max_new_tokens=6,
                    sampling=greedy,
                    prompt=prompt,
                    request_id=f"gpu-req-{idx}",
                )
            )

        with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
            return [f.result(timeout=180.0) for f in [pool.submit(_one, i, p) for i, p in enumerate(prompts)]]

    ref_engine = Engine(**ref_v.engine_kwargs())
    try:
        ref_plan = ref_engine.memory_plan
        ref_greedy_out = _run_concurrent(ref_engine)
        ref_sample_out = ref_engine.generate(
            GenerationRequest(
                model_spec_id=ref_engine.model_spec_id,
                max_new_tokens=6,
                sampling=sampled,
                prompt="Determinism check prompt.",
                request_id="gpu-sample-req",
            )
        )
    finally:
        assert ref_engine.close() is True

    cand_engine = Engine(**cand_v.engine_kwargs())
    try:
        cand_plan = cand_engine.memory_plan
        assert isinstance(ref_plan, MemoryPlan) and isinstance(cand_plan, MemoryPlan)
        assert cand_plan.max_kv_pages == ref_plan.max_kv_pages
        assert cand_plan.capacity_tokens == ref_plan.capacity_tokens
        assert cand_plan.candidate_workspace_bytes == 16777216
        cand_greedy_out = _run_concurrent(cand_engine)
        cand_sample_out = cand_engine.generate(
            GenerationRequest(
                model_spec_id=cand_engine.model_spec_id,
                max_new_tokens=6,
                sampling=sampled,
                prompt="Determinism check prompt.",
                request_id="gpu-sample-req",
            )
        )
        assert cand_engine.optimization_status["adapter_stats"]["candidate_count"] > 0
    finally:
        assert cand_engine.close() is True

    for r_res, c_res in zip(ref_greedy_out, cand_greedy_out):
        assert c_res.output_token_ids == r_res.output_token_ids
        assert c_res.text == r_res.text
        assert c_res.execution_path == "candidate"
    assert cand_sample_out.output_token_ids == ref_sample_out.output_token_ids
    assert cand_sample_out.rng_draws_consumed == ref_sample_out.rng_draws_consumed

    # R1 replay verification on both GPU captures
    ref_r1 = replay_engine_r1(
        EngineR1CaptureBundle.open(tmp_path / f"gpu-ref-{compile_backend}-r1"),
        assert_digests=True,
    )
    cand_r1 = replay_engine_r1(
        EngineR1CaptureBundle.open(tmp_path / f"gpu-cand-{compile_backend}-r1"),
        assert_digests=True,
    )
    assert cand_r1.deltas_applied > 0 and ref_r1.deltas_applied > 0
    assert cand_r1.state.queues == ref_r1.state.queues


def _run_cuda_qwen2_bf16_logits_differential(
    monkeypatch: pytest.MonkeyPatch,
    *,
    compile_backend: str,
) -> None:
    _require_cuda_and_qwen_cache(monkeypatch)
    if compile_backend == "inductor":
        avail, _, reason = check_compile_backend_availability("cuda:0", "inductor")
        if not avail:
            pytest.skip(f"CUDA inductor unavailable on host: {reason}")

    loaded = load_model("configs/models/v0_2.yaml", device="cuda:0", project_root=ROOT)
    layout = PagedKVLayoutSpec.for_model(loaded.spec, device="cuda:0", page_size_tokens=16, num_pages=32)

    ref_store = PagedKVStore(layout)
    cand_store = PagedKVStore(layout)
    ref_inc = IncrementalDecoder(loaded.reference, layout)
    cand_inc = IncrementalDecoder(loaded.reference, layout)
    gexec = GraphExecutor(
        loaded,
        kv_mode="paged",
        kv_layout_id=layout.layout_id,
        page_size_tokens=16,
        batching_mode="continuous_sync",
        max_active_sequences=2,
        uses_prefix_cache=False,
        candidate_id=f"m7b-cuda-logits-diff-{compile_backend}",
        branch_config={"token_buckets": [4, 8, 16], "compile_backend": compile_backend},
    )
    ref_exec = BatchedEagerExecutor(loaded, ref_store, ref_inc)
    cand_exec = BatchedEagerExecutor(loaded, cand_store, cand_inc, graph_executor=gexec)

    try:
        for store in (ref_store, cand_store):
            store.register_request("g0")
            store.register_request("g1")
        specs = (
            ChunkRangeSpec("g0", "prefill", 0, 3, 3, 3, True, False, 0, 0),
            ChunkRangeSpec("g1", "prefill", 0, 2, 2, 2, True, False, 0, 0),
        )
        slices = ((10, 20, 30), (40, 50))

        ref_g = ref_exec.prepare_mixed_group(
            group_id="cuda-ref", chunk_specs=specs, token_slices=slices, snapshot_version=0
        )
        ref_exec.launch_group(ref_g)
        ref_logits = ref_exec.resolve_group(ref_g)
        ref_exec.commit_row(ref_g, 0)
        ref_exec.commit_row(ref_g, 1)
        ref_exec.finish_group(ref_g)

        dec, pad = cand_exec.plan_mixed_dispatch(batch_size=2, total_valid_tokens=5)
        assert dec is not None and dec.execution_path == "candidate" and pad == 3
        cand_g = cand_exec.prepare_mixed_group(
            group_id="cuda-cand",
            chunk_specs=specs,
            token_slices=slices,
            snapshot_version=0,
            padding_tokens=pad,
            execution_decision=dec,
        )
        cand_exec.launch_group(cand_g)
        cand_logits = cand_exec.resolve_group(cand_g)
        cand_exec.commit_row(cand_g, 0)
        cand_exec.commit_row(cand_g, 1)
        cand_exec.finish_group(cand_g)

        for r in range(2):
            diff = torch.tensor(ref_logits[r]) - torch.tensor(cand_logits[r])
            assert torch.isfinite(diff).all()
            assert float(diff.abs().max().item()) <= 2e-2
    finally:
        for rid in ("g0", "g1"):
            ref_store.release_request(rid, ImmediateFence())
            cand_store.release_request(rid, ImmediateFence())
        ref_store.allocator.reclaim_completed()
        cand_store.allocator.reclaim_completed()
        ref_exec.close()
        cand_exec.close()


def test_cuda_qwen2_aot_eager_differential_and_memory_plan_preservation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _run_cuda_qwen2_differential(tmp_path, monkeypatch, compile_backend="aot_eager")


def test_cuda_qwen2_aot_eager_bf16_logits_differential(monkeypatch: pytest.MonkeyPatch) -> None:
    _run_cuda_qwen2_bf16_logits_differential(monkeypatch, compile_backend="aot_eager")


def test_cuda_qwen2_inductor_differential_and_memory_plan_preservation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _run_cuda_qwen2_differential(tmp_path, monkeypatch, compile_backend="inductor")


def test_cuda_qwen2_inductor_bf16_logits_differential(monkeypatch: pytest.MonkeyPatch) -> None:
    _run_cuda_qwen2_bf16_logits_differential(monkeypatch, compile_backend="inductor")
