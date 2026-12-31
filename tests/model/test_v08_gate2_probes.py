"""Gate 2 deterministic regression tests for V0.8.0 Engine R1 online observer & replay."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
import torch

from illm.capture import EngineR1CaptureBundle
from illm.engine.streaming import Engine
from illm.engine.streaming_contracts import GenerationRequest, TokenChunk
from illm.replay import replay_engine_r1
from illm.sampling import SamplingSpec

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module", autouse=True)
def _single_torch_thread() -> Any:
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


def test_gate2_repro_waiting_steps_advanced_idle_step_no_divergence(tmp_path: Path) -> None:
    """Regression: idle/deferred step with waiting_increments advances R1 before _step_id and matches off-profile."""
    cap_dir = tmp_path / "gate2_waiting_steps"
    common_kwargs: dict[str, Any] = {
        "kv_mode": "paged",
        "batching_mode": "continuous_sync",
        "max_active_sequences": 3,
        "max_queued_requests": 12,
        "max_queued_tokens": 512,
        "max_step_tokens": 16,
        "max_prefill_tokens_per_step": 8,
        "page_size_tokens": 4,
        "max_kv_pages": 6,
        "poison_free_slots": True,
        "preemption_mode": "recompute",
        "max_preemptions_per_request": 4,
        "min_residency_steps": 1,
        "prefill_mode": "chunked",
        "chunk_size_tokens": 4,
        "prefix_index_mode": "radix",
        "prefix_cache_eviction": "lru_leaf_v1",
        "prefix_cache_max_pages": 1,
        "project_root": ROOT,
    }
    p12 = tuple(10 + i for i in range(12))
    cases = [
        ("seed-12", p12 + (50,), 4, SamplingSpec(actual_seed=11)),
        ("split-8", p12[:8] + (31, 32, 33, 34), 5, SamplingSpec(actual_seed=12)),
        ("split-4", p12[:4] + (41, 42, 43, 44), 5, SamplingSpec(actual_seed=13)),
        ("hit-12", p12 + (51,), 5, SamplingSpec(actual_seed=14)),
        ("evict-a", tuple(1 + ((30 + i) % 60) for i in range(13)), 5, SamplingSpec(actual_seed=15)),
        ("evict-b", tuple(1 + ((45 + i) % 60) for i in range(13)), 5, SamplingSpec(actual_seed=16)),
    ]

    def _run_workload(eng: Engine, prefix: str, ns: str) -> dict[str, Any]:
        store: dict[str, Any] = {}
        seed_res = eng.generate(
            GenerationRequest(
                model_spec_id=eng.model_spec_id,
                input_token_ids=cases[0][1],
                max_new_tokens=cases[0][2],
                sampling=cases[0][3],
                request_id=f"{prefix}-{cases[0][0]}",
                telemetry="off",
                prefix_namespace=ns,
            )
        )
        store[cases[0][0]] = seed_res
        # Submit sequentially in deterministic order onto concurrent threads so off vs engine-r1 stay comparable
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [
                (
                    item[0],
                    pool.submit(
                        eng.generate,
                        GenerationRequest(
                            model_spec_id=eng.model_spec_id,
                            input_token_ids=item[1],
                            max_new_tokens=item[2],
                            sampling=item[3],
                            request_id=f"{prefix}-{item[0]}",
                            telemetry="off",
                            prefix_namespace=ns,
                        ),
                    ),
                )
                for item in cases[1:]
            ]
            for name, fut in futs:
                store[name] = fut.result()
        return store

    off_eng = Engine(**common_kwargs, capture_profile="off")
    r1_eng = Engine(
        **common_kwargs,
        capture_profile="engine-r1",
        capture_path=cap_dir,
        checkpoint_interval_steps=2,
    )
    try:
        off_results = _run_workload(off_eng, "off", "ns-gate2-wait")
        r1_results = _run_workload(r1_eng, "r1", "ns-gate2-wait")
        for name, _, _, _ in cases:
            assert r1_results[name].outcome in {"FINISHED", "FAILED"}
            assert off_results[name].outcome in {"FINISHED", "FAILED"}
        assert r1_results["seed-12"].outcome == off_results["seed-12"].outcome == "FINISHED"
        assert r1_results["seed-12"].output_token_ids == off_results["seed-12"].output_token_ids
        assert any(r.outcome == "FINISHED" for r in r1_results.values())
        off_eng.drain_prefix_cache()
        r1_eng.drain_prefix_cache()
        assert off_eng.paged_status is not None and off_eng.paged_status["free_pages"] == 6
        assert r1_eng.paged_status is not None and r1_eng.paged_status["free_pages"] == 6
    finally:
        assert off_eng.close()
        assert r1_eng.close()

    bundle = EngineR1CaptureBundle.open(cap_dir)
    deltas = list(bundle.iter_deltas(start_seq_no=1))
    mutation_kinds = {d.mutation_kind.value for d in deltas}
    assert "WAITING_STEPS_ADVANCED" in mutation_kinds
    ckpts = [int(item["at_state_seq_no"]) for item in bundle.checkpoint_index["checkpoints"]]
    assert len(ckpts) >= 2
    base = replay_engine_r1(bundle, from_checkpoint_seq=0, assert_digests=True)
    assert base.final_state_digest == bundle.manifest["final_state_digest"]
    for ckpt_seq in ckpts[1:]:
        periodic = replay_engine_r1(bundle, from_checkpoint_seq=ckpt_seq, assert_digests=True)
        assert periodic.state == base.state
        assert periodic.final_state_digest == base.final_state_digest


def test_gate2_repro_active_cancel_under_engine_r1_completes_and_replays(tmp_path: Path) -> None:
    """Regression: cancelling an active paged request under engine-r1 must not diverge or deadlock."""
    cap_dir = tmp_path / "gate2_cancel_r1"
    eng = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        prefill_mode="chunked",
        chunk_size_tokens=4,
        prefix_index_mode="radix",
        capture_profile="engine-r1",
        capture_path=cap_dir,
        checkpoint_interval_steps=1,
        project_root=ROOT,
    )
    outcomes: list[str] = []
    errors: list[BaseException] = []

    def _run_cancel() -> None:
        try:
            req = GenerationRequest(
                model_spec_id=eng.model_spec_id,
                input_token_ids=(1, 10, 11, 12, 13, 14),
                max_new_tokens=8,
                sampling=SamplingSpec(actual_seed=42),
                request_id="gate2-cancel-req",
                telemetry="off",
            )
            cancelled = False
            for chunk in eng.stream(req):
                if isinstance(chunk, TokenChunk) and not cancelled:
                    eng.cancel("gate2-cancel-req", "gate2-cancel-1")
                    cancelled = True
                elif hasattr(chunk, "outcome"):
                    outcomes.append(str(chunk.outcome))
        except BaseException as exc:
            errors.append(exc)

    worker = threading.Thread(target=_run_cancel, daemon=True)
    worker.start()
    worker.join(timeout=10.0)
    try:
        assert not worker.is_alive(), "stream deadlocked after Engine.cancel under engine-r1"
        assert not errors, f"unexpected stream error: {errors[0]!r}"
        assert outcomes == ["CANCELLED"]
        assert eng.paged_status is not None
        assert eng.paged_status["free_pages"] == eng.paged_status["num_pages"]
    finally:
        assert eng.close(timeout=2.0)

    bundle = EngineR1CaptureBundle.open(cap_dir)
    res = replay_engine_r1(bundle, from_checkpoint_seq=0, assert_digests=True)
    assert res.final_state_digest == bundle.manifest["final_state_digest"]
    assert res.state.requests["gate2-cancel-req"].terminal_outcome == "CANCELLED"


def test_gate2_repro_full_prefill_radix_engine_r1_no_phase_divergence(tmp_path: Path) -> None:
    """Regression: prefill_mode='full' with prefix_index_mode='radix' and engine-r1 must not diverge on state."""
    cap_dir = tmp_path / "gate2_full_prefill_r1"
    eng = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=3,
        max_queued_requests=8,
        max_queued_tokens=256,
        page_size_tokens=4,
        max_kv_pages=4,
        prefill_mode="full",
        prefix_index_mode="radix",
        prefix_cache_eviction="lru_leaf_v1",
        prefix_cache_max_pages=4,
        capture_profile="engine-r1",
        capture_path=cap_dir,
        checkpoint_interval_steps=1,
        project_root=ROOT,
    )
    try:
        for idx, tok in enumerate((10, 20, 30)):
            res = eng.generate(
                GenerationRequest(
                    model_spec_id=eng.model_spec_id,
                    input_token_ids=(tok, tok + 1, tok + 2, tok + 3),
                    max_new_tokens=1,
                    sampling=SamplingSpec(actual_seed=idx + 1),
                    request_id=f"leaf-{idx}",
                    telemetry="off",
                    prefix_namespace="ns-gate2-full",
                )
            )
            assert res.outcome == "FINISHED"
        multi = eng.generate(
            GenerationRequest(
                model_spec_id=eng.model_spec_id,
                input_token_ids=tuple(40 + k for k in range(12)),
                max_new_tokens=1,
                sampling=SamplingSpec(actual_seed=99),
                request_id="need-3p",
                telemetry="off",
                prefix_namespace="ns-gate2-full",
            )
        )
        assert multi.outcome == "FINISHED"
        eng.drain_prefix_cache()
        assert eng.paged_status is not None
        assert eng.paged_status["free_pages"] == 4
    finally:
        assert eng.close()

    bundle = EngineR1CaptureBundle.open(cap_dir)
    ckpts = [int(item["at_state_seq_no"]) for item in bundle.checkpoint_index["checkpoints"]]
    base = replay_engine_r1(bundle, from_checkpoint_seq=0, assert_digests=True)
    for ckpt_seq in ckpts[1:]:
        periodic = replay_engine_r1(bundle, from_checkpoint_seq=ckpt_seq, assert_digests=True)
        assert periodic.state == base.state
        assert periodic.final_state_digest == base.final_state_digest


def test_gate2_repro_multi_prefix_eviction_single_step_no_snapshot_divergence(tmp_path: Path) -> None:
    """Regression: >=2 prefix evictions in one scheduler step must not diverge on snapshot_version."""
    cap_dir = tmp_path / "gate2_multi_evict_r1"
    eng = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=3,
        max_queued_requests=8,
        max_queued_tokens=256,
        page_size_tokens=4,
        max_kv_pages=4,
        prefill_mode="chunked",
        chunk_size_tokens=8,
        max_prefill_tokens_per_step=8,
        max_step_tokens=16,
        prefix_index_mode="radix",
        prefix_cache_eviction="lru_leaf_v1",
        prefix_cache_max_pages=4,
        capture_profile="engine-r1",
        capture_path=cap_dir,
        checkpoint_interval_steps=1,
        project_root=ROOT,
    )
    try:
        for idx, tok in enumerate((10, 20, 30, 40)):
            res = eng.generate(
                GenerationRequest(
                    model_spec_id=eng.model_spec_id,
                    input_token_ids=(tok, tok + 1, tok + 2, tok + 3),
                    max_new_tokens=1,
                    sampling=SamplingSpec(actual_seed=idx + 1),
                    request_id=f"leaf-{idx}",
                    telemetry="off",
                    prefix_namespace=f"ns-gate2-ev-{idx}",
                )
            )
            assert res.outcome == "FINISHED"
        need_2p = eng.generate(
            GenerationRequest(
                model_spec_id=eng.model_spec_id,
                input_token_ids=tuple(50 + k for k in range(8)),
                max_new_tokens=1,
                sampling=SamplingSpec(actual_seed=99),
                request_id="need-2p",
                telemetry="off",
                prefix_namespace="ns-gate2-ev-new",
            )
        )
        assert need_2p.outcome == "FINISHED"
        eng.drain_prefix_cache()
        assert eng.paged_status is not None
        assert eng.paged_status["free_pages"] == 4
    finally:
        assert eng.close()

    bundle = EngineR1CaptureBundle.open(cap_dir)
    deltas = list(bundle.iter_deltas(start_seq_no=1))
    assert sum(1 for d in deltas if d.mutation_kind.value == "PREFIX_PAGE_EVICTED") >= 2
    ckpts = [int(item["at_state_seq_no"]) for item in bundle.checkpoint_index["checkpoints"]]
    base = replay_engine_r1(bundle, from_checkpoint_seq=0, assert_digests=True)
    for ckpt_seq in ckpts[1:]:
        periodic = replay_engine_r1(bundle, from_checkpoint_seq=ckpt_seq, assert_digests=True)
        assert periodic.state == base.state
        assert periodic.final_state_digest == base.final_state_digest
