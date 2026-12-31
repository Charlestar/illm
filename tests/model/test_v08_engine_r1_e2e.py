"""Model-backed V0.8 E2E tests for engine-r1 capture, periodic checkpoints, R1 replay parity, privacy, quotas, CLI, and CUDA."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
import torch

from illm.canonical import canonical_json_bytes, sha256_file, sha256_json
from illm.capture import CaptureQuotaConfig, EngineR1CaptureBundle
from illm.domain.batched_events import validate_no_forbidden_v07_keys
from illm.domain.errors import EXIT_CODE, ErrorCode, IllmError
from illm.engine.streaming import Engine
from illm.engine.streaming_contracts import GenerationRequest, GenerationResult
from illm.observability import export_chrome_trace, replay_engine_r0_trace
from illm.replay import compute_state_digest, replay_engine_r1
from illm.replay.query import ReplayQueryModelV1, build_replay_query_model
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
    input_ids: tuple[int, ...],
    max_new_tokens: int = 4,
    sampling: SamplingSpec | None = None,
    prefix_namespace: str | None = "ns-v08",
) -> GenerationRequest:
    return GenerationRequest(
        model_spec_id=engine.model_spec_id,
        input_token_ids=input_ids,
        max_new_tokens=max_new_tokens,
        sampling=sampling or SamplingSpec(actual_seed=42),
        request_id=request_id,
        telemetry="off",
        prefix_namespace=prefix_namespace,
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


def _resign_bundle(root: Path) -> None:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    deltas_text = (root / "state-deltas.jsonl").read_text(encoding="utf-8")
    manifest["delta_count"] = len([ln for ln in deltas_text.splitlines() if ln.strip()])
    for rel in sorted(manifest["files"]):
        fpath = root / rel
        manifest["files"][rel] = {
            "sha256": sha256_file(fpath),
            "size_bytes": fpath.stat().st_size,
        }
    checksum_lines = [
        f"{meta['sha256']}  {rel}\n" for rel, meta in sorted(manifest["files"].items())
    ]
    (root / "checksums.txt").write_bytes("".join(checksum_lines).encode("utf-8"))
    manifest["checksums_sha256"] = sha256_file(root / "checksums.txt")
    manifest.pop("manifest_digest")
    manifest["manifest_digest"] = sha256_json(manifest)
    (root / "manifest.json").write_bytes(canonical_json_bytes(manifest) + b"\n")
    (root / "COMPLETE").write_bytes((manifest["manifest_digest"] + "\n").encode("ascii"))


def _copy_dir(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.rglob("*"):
        rel = item.relative_to(src)
        target = dst / rel
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif item.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(item.read_bytes())


def _run_real_cli(*arguments: str, env_overrides: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment.update(
        PYTHONIOENCODING="utf-8",
        PYTHONPATH=str(ROOT / "src"),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    if env_overrides:
        environment.update(env_overrides)
    return subprocess.run(
        [sys.executable, "-m", "illm", *arguments],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=180,
    )


def _assert_all_checkpoints_and_intermediate_digests(bundle: EngineR1CaptureBundle) -> None:
    ckpt_entries = bundle.checkpoint_index.get("checkpoints", [])
    assert len(ckpt_entries) >= 2
    ckpt_seqs = sorted(int(item["at_state_seq_no"]) for item in ckpt_entries)
    assert ckpt_seqs[0] == 0

    full_res = replay_engine_r1(bundle, from_checkpoint_seq=0, assert_digests=True)
    assert full_res.final_state_digest == bundle.manifest["final_state_digest"]

    for ckpt_seq in ckpt_seqs[1:]:
        periodic_res = replay_engine_r1(bundle, from_checkpoint_seq=ckpt_seq, assert_digests=True)
        assert periodic_res.final_state_digest == full_res.final_state_digest
        assert periodic_res.state == full_res.state

    # Check intermediate state_seq_no values match state-digests.jsonl at sampled boundaries
    digests = list(bundle.iter_digests())
    assert digests
    sample_seqs = sorted({0, ckpt_seqs[-1], len(digests) // 2, int(digests[-1]["state_seq_no"])})
    expected_by_seq = {int(rec["state_seq_no"]): str(rec["state_digest"]) for rec in digests}
    for target_seq in sample_seqs:
        if target_seq in expected_by_seq:
            partial = replay_engine_r1(bundle, from_checkpoint_seq=0, at_state_seq_no=target_seq, assert_digests=True)
            assert partial.final_state_digest == expected_by_seq[target_seq]
            assert compute_state_digest(partial.state) == expected_by_seq[target_seq]


def test_v08_tiny_decoder_r1_capture_checkpoints_parity_corruption_and_query(tmp_path: Path) -> None:
    # Tight 6-page pool with chunked prefill, radix prefix reuse, preemption, and eviction
    shared_prefix = (1, 10, 11, 12, 13, 14, 15, 16)
    cases = [
        ("r-seed", shared_prefix + (17,), 4, SamplingSpec(actual_seed=101)),
        ("r-hit-1", shared_prefix + (18,), 6, SamplingSpec(mode="sample", temperature=0.8, top_k=16, top_p=0.9, actual_seed=102)),
        ("r-hit-2", shared_prefix + (19,), 6, SamplingSpec(mode="sample", temperature=0.8, top_k=16, top_p=0.9, actual_seed=103)),
        ("r-full", shared_prefix, 6, SamplingSpec(actual_seed=104)),
        ("r-evict", (1, 40, 41, 42, 43, 44, 45, 46, 47), 6, SamplingSpec(actual_seed=105)),
    ]

    engine_kwargs: dict[str, Any] = {
        "kv_mode": "paged",
        "batching_mode": "continuous_sync",
        "max_active_sequences": 3,
        "max_queued_requests": 10,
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
        "prefix_cache_max_pages": 6,
        "project_root": ROOT,
    }

    cap_dir = tmp_path / "tiny_r1_cap"
    off_eng = Engine(**engine_kwargs, capture_profile="off")
    metrics_eng = Engine(**engine_kwargs, capture_profile="metrics", capture_path=tmp_path / "tiny_metrics")
    r1_eng = Engine(
        **engine_kwargs,
        capture_profile="engine-r1",
        capture_path=cap_dir,
        checkpoint_interval_steps=2,
    )
    try:
        off_results: dict[str, GenerationResult] = {}
        metrics_results: dict[str, GenerationResult] = {}
        r1_results: dict[str, GenerationResult] = {}

        # Sequential seed first, then concurrent churn to trigger chunked prefill + prefix reuse + preemption + eviction
        for label, eng_obj, store in (
            ("off", off_eng, off_results),
            ("metrics", metrics_eng, metrics_results),
            ("r1", r1_eng, r1_results),
        ):
            seed_case = cases[0]
            store[seed_case[0]] = eng_obj.generate(
                _req(eng_obj, f"{label}-{seed_case[0]}", input_ids=seed_case[1], max_new_tokens=seed_case[2], sampling=seed_case[3])
            )
            with ThreadPoolExecutor(max_workers=4) as pool:
                for res in pool.map(
                    lambda c: eng_obj.generate(
                        _req(eng_obj, f"{label}-{c[0]}", input_ids=c[1], max_new_tokens=c[2], sampling=c[3])
                    ),
                    cases[1:],
                ):
                    key = res.request_id.removeprefix(f"{label}-")
                    store[key] = res

        for rid, _, _, _ in cases:
            assert off_results[rid].outcome == metrics_results[rid].outcome == r1_results[rid].outcome == "FINISHED"
            assert off_results[rid].output_token_ids == metrics_results[rid].output_token_ids == r1_results[rid].output_token_ids
            assert off_results[rid].committed_draw_addresses == r1_results[rid].committed_draw_addresses
            assert off_results[rid].rng_draws_consumed == r1_results[rid].rng_draws_consumed

        assert any(r.timings["preemption_count"] > 0 for r in r1_results.values())
        assert r1_eng.prefix_cache_status is not None
        assert r1_eng.prefix_cache_status["hits"] >= 1
        assert r1_eng.prefix_cache_status["evictions"] >= 1

        off_eng.drain_prefix_cache()
        metrics_eng.drain_prefix_cache()
        r1_eng.drain_prefix_cache()
        _assert_paged_clean(off_eng)
        _assert_paged_clean(metrics_eng)
        _assert_paged_clean(r1_eng)
    finally:
        assert off_eng.close()
        assert metrics_eng.close()
        assert r1_eng.close()

    # Open finalized Capture Bundle v1 and verify R1 from initial AND every periodic checkpoint
    bundle = EngineR1CaptureBundle.open(cap_dir)
    assert bundle.manifest["capture_bundle_version"] == 1
    assert bundle.manifest["replay_capability"] == "R1"
    assert bundle.manifest["finalized"] is True
    assert bundle.manifest["replayable"] is True
    assert bundle.manifest["privacy_mode"] == "metadata_only"
    _assert_all_checkpoints_and_intermediate_digests(bundle)

    # Verify R0 trace + Chrome Trace export + ReplayQueryModelV1
    r0_res = replay_engine_r0_trace(bundle.events, manifest=bundle.manifest)
    assert r0_res.replay_capability == "R1"
    assert r0_res.warnings == ()

    chrome = export_chrome_trace(bundle.events, metadata={"capture_root": str(cap_dir)})
    assert chrome["displayTimeUnit"] == "ns"
    assert chrome["metadata"]["cross_domain_subtraction_forbidden"] is True
    assert bundle.trace is not None and bundle.trace["traceEvents"]

    qmodel = build_replay_query_model(bundle)
    assert isinstance(qmodel, ReplayQueryModelV1)
    assert qmodel.bundle_summary["replay_capability"] == "R1"
    assert qmodel.causal_links
    seed_q = qmodel.requests["r1-r-seed"]
    assert seed_q["linked_step_ids"]
    assert seed_q["linked_page_ids"]
    first_ts = int(bundle.load_checkpoint(0).commit_timestamp_ns)
    cur_state = qmodel.cursor_lookup(at_timestamp_ns=first_ts)
    assert cur_state["state_seq_no"] == 0
    validate_no_forbidden_v07_keys(qmodel.to_dict())

    # Negative corruption tests on real Engine Capture Bundle v1:
    # 1) Gap in state-deltas.jsonl -> CAPTURE_CORRUPT (anomaly == "gap")
    gap_dir = tmp_path / "corrupt_gap"
    _copy_dir(cap_dir, gap_dir)
    delta_lines = (gap_dir / "state-deltas.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(delta_lines) >= 5
    del delta_lines[2]
    (gap_dir / "state-deltas.jsonl").write_text("\n".join(delta_lines) + "\n", encoding="utf-8")
    _resign_bundle(gap_dir)
    with pytest.raises(IllmError) as gap_exc:
        replay_engine_r1(EngineR1CaptureBundle.open(gap_dir))
    assert gap_exc.value.code is ErrorCode.CAPTURE_CORRUPT
    assert gap_exc.value.details is not None
    assert gap_exc.value.details["anomaly"] == "gap"

    # 2) Duplicate / out-of-order delta -> CAPTURE_CORRUPT (anomaly == "duplicate_or_out_of_order")
    dup_dir = tmp_path / "corrupt_dup"
    _copy_dir(cap_dir, dup_dir)
    dup_lines = (dup_dir / "state-deltas.jsonl").read_text(encoding="utf-8").splitlines()
    dup_lines.insert(3, dup_lines[2])
    (dup_dir / "state-deltas.jsonl").write_text("\n".join(dup_lines) + "\n", encoding="utf-8")
    _resign_bundle(dup_dir)
    with pytest.raises(IllmError) as dup_exc:
        replay_engine_r1(EngineR1CaptureBundle.open(dup_dir))
    assert dup_exc.value.code is ErrorCode.CAPTURE_CORRUPT
    assert dup_exc.value.details is not None
    assert dup_exc.value.details["anomaly"] == "duplicate_or_out_of_order"

    # 3) Tampered delta payload + post_digest -> REPLAY_DIVERGED with structured first_path & state_seq_no
    div_dir = tmp_path / "corrupt_div"
    _copy_dir(cap_dir, div_dir)
    div_lines = (div_dir / "state-deltas.jsonl").read_text(encoding="utf-8").splitlines()
    bad_rec = json.loads(div_lines[0])
    bad_rec["payload"]["max_new_tokens"] = 999
    bad_rec["post_digest"] = "0" * 64
    div_lines[0] = json.dumps(bad_rec, separators=(",", ":"), sort_keys=True)
    (div_dir / "state-deltas.jsonl").write_text("\n".join(div_lines) + "\n", encoding="utf-8")
    _resign_bundle(div_dir)
    with pytest.raises(IllmError) as div_exc:
        replay_engine_r1(EngineR1CaptureBundle.open(div_dir))
    assert div_exc.value.code is ErrorCode.REPLAY_DIVERGED
    assert div_exc.value.details is not None
    assert div_exc.value.details["state_seq_no"] == 1
    assert "max_new_tokens" in str(div_exc.value.details.get("first_path"))


def test_v08_privacy_modes_quota_truncation_and_unsupported_engine_modes(tmp_path: Path) -> None:
    # 1. Unsupported engine modes for engine-r1 fail closed before request acceptance
    with pytest.raises(IllmError) as single_exc:
        Engine(
            kv_mode="paged",
            batching_mode="single_request",
            capture_profile="engine-r1",
            capture_path=tmp_path / "bad_single",
            project_root=ROOT,
        )
    assert single_exc.value.code is ErrorCode.UNSUPPORTED

    with pytest.raises(IllmError) as contig_exc:
        Engine(
            kv_mode="contiguous",
            batching_mode="continuous_sync",
            capture_profile="engine-r1",
            capture_path=tmp_path / "bad_contig",
            project_root=ROOT,
        )
    assert contig_exc.value.code is ErrorCode.UNSUPPORTED

    # 2. equality_only vs metadata_only privacy mode
    eq_dir = tmp_path / "eq_only_e2e"
    eq_eng = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=2,
        max_queued_requests=4,
        max_queued_tokens=128,
        page_size_tokens=4,
        max_kv_pages=8,
        prefill_mode="chunked",
        chunk_size_tokens=4,
        prefix_index_mode="radix",
        capture_profile="engine-r1",
        capture_path=eq_dir,
        input_capture_mode="equality_only",
        checkpoint_interval_steps=1,
        project_root=ROOT,
    )
    try:
        r_eq1 = eq_eng.generate(_req(eq_eng, "eq-1", input_ids=(1, 10, 11, 12, 13), max_new_tokens=2))
        r_eq2 = eq_eng.generate(_req(eq_eng, "eq-2", input_ids=(1, 10, 11, 12, 14), max_new_tokens=2))
        assert r_eq1.outcome == r_eq2.outcome == "FINISHED"
        eq_eng.drain_prefix_cache()
        _assert_paged_clean(eq_eng)
    finally:
        assert eq_eng.close()

    eq_bundle = EngineR1CaptureBundle.open(eq_dir)
    assert eq_bundle.manifest["privacy_mode"] == "equality_only"
    assert eq_bundle.manifest["privacy_warning"] == "equality_only leaks token length and repetition patterns"
    wl_requests = eq_bundle.workload["requests"]
    assert len(wl_requests) == 2
    assert wl_requests[0]["input_token_hmacs"][:4] == wl_requests[1]["input_token_hmacs"][:4]
    assert wl_requests[0]["input_token_hmacs"][4] != wl_requests[1]["input_token_hmacs"][4]
    assert replay_engine_r1(eq_bundle, assert_digests=True).final_state_digest == eq_bundle.manifest["final_state_digest"]

    # 3. Quota truncation is non-blocking: inference finishes cleanly, pages are clean, bundle degrades to R0
    oracle = Engine(kv_mode="contiguous", batching_mode="single_request", project_root=ROOT)
    trunc_dir = tmp_path / "quota_trunc_e2e"
    trunc_eng = Engine(
        kv_mode="paged",
        batching_mode="continuous_sync",
        max_active_sequences=3,
        max_queued_requests=8,
        max_queued_tokens=256,
        page_size_tokens=4,
        max_kv_pages=8,
        prefill_mode="chunked",
        chunk_size_tokens=4,
        prefix_index_mode="radix",
        capture_profile="engine-r1",
        capture_path=trunc_dir,
        checkpoint_interval_steps=1,
        capture_quotas=CaptureQuotaConfig(max_bundle_bytes=65536),
        project_root=ROOT,
    )
    try:
        for i in range(8):
            toks = tuple(1 if j == 0 else (20 + i * 3 + j) for j in range(10))
            expected = oracle.generate(_req(oracle, f"ora-q-{i}", input_ids=toks, max_new_tokens=4))
            actual = trunc_eng.generate(_req(trunc_eng, f"tr-q-{i}", input_ids=toks, max_new_tokens=4))
            assert actual.outcome == "FINISHED"
            assert actual.output_token_ids == expected.output_token_ids
        trunc_eng.drain_prefix_cache()
        _assert_paged_clean(trunc_eng)
    finally:
        assert oracle.close()
        assert trunc_eng.close()

    trunc_bundle = EngineR1CaptureBundle.open(trunc_dir)
    assert trunc_bundle.manifest["finalized"] is True
    assert trunc_bundle.manifest["truncated"] is True
    assert trunc_bundle.manifest["replay_capability"] == "R0"
    r0_trunc = replay_engine_r0_trace(trunc_bundle.events, manifest=trunc_bundle.manifest)
    assert r0_trunc.replay_capability == "R0"
    assert any("truncated" in w for w in r0_trunc.warnings)
    with pytest.raises(IllmError) as r1_trunc_exc:
        replay_engine_r1(trunc_bundle)
    assert r1_trunc_exc.value.code is ErrorCode.CAPTURE_INCOMPLETE


def test_v08_cli_workload_demo_and_illm_run_e2e(tmp_path: Path) -> None:
    fixture_path = ROOT / "fixtures" / "workloads" / "v08-replay-demo.json"
    assert fixture_path.is_file()

    cap_wl = tmp_path / "cli_v08_demo"
    wl_proc = _run_real_cli(
        "workload",
        "run",
        str(fixture_path),
        "--capture",
        str(cap_wl),
        "--capture-profile",
        "engine-r1",
        "--checkpoint-interval-steps",
        "2",
    )
    assert wl_proc.returncode == 0, wl_proc.stderr
    wl_summary = json.loads(wl_proc.stdout)
    assert all(r["outcome"] == "FINISHED" for r in wl_summary["results"])
    assert wl_summary["paged_status"]["reserved_pages"] == 0
    assert wl_summary["paged_status"]["pending_free_pages"] == 0

    chrome_out = tmp_path / "cli_v08_trace.json"
    for cmd in (
        ["replay", str(cap_wl), "--mode", "trace", "--export-chrome-trace", str(chrome_out)],
        ["replay", str(cap_wl), "--mode", "state", "--assert-state-digest"],
        ["replay", str(cap_wl), "--mode", "query"],
    ):
        proc = _run_real_cli(*cmd)
        assert proc.returncode == 0, proc.stderr
    assert chrome_out.is_file()

    # Negative R2/R3 and UI checks on the real CLI capture
    exec_proc = _run_real_cli("replay", str(cap_wl), "--mode", "execute")
    assert exec_proc.returncode == EXIT_CODE[ErrorCode.UNSUPPORTED_SCHEMA]
    whatif_proc = _run_real_cli("replay", str(cap_wl), "--mode", "what-if")
    assert whatif_proc.returncode == EXIT_CODE[ErrorCode.UNSUPPORTED_SCHEMA]
    ui_proc = _run_real_cli("ui", "--capture", str(cap_wl), "--offline")
    assert ui_proc.returncode == EXIT_CODE[ErrorCode.UNSUPPORTED]

    # illm run --capture-profile engine-r1 E2E
    cap_run = tmp_path / "cli_run_r1"
    run_proc = _run_real_cli(
        "run",
        "--model",
        "fixture:tiny-decoder",
        "--input-token-ids",
        "[1, 10, 11, 12, 13, 14]",
        "--max-new-tokens",
        "3",
        "--kv-mode",
        "paged",
        "--batching-mode",
        "continuous_sync",
        "--prefill",
        "chunked",
        "--chunk-size-tokens",
        "4",
        "--prefix-index",
        "radix",
        "--capture",
        str(cap_run),
        "--capture-profile",
        "engine-r1",
        "--checkpoint-interval-steps",
        "1",
    )
    assert run_proc.returncode == 0, run_proc.stderr
    replay_run = _run_real_cli("replay", str(cap_run), "--mode", "state", "--assert-state-digest")
    assert replay_run.returncode == 0, replay_run.stderr
    assert json.loads(replay_run.stdout)["mode"] == "R1"


def test_v08_real_model_qwen25_05b_cuda_engine_r1_e2e(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")
    cache_root = os.environ.get("ILLM_MODEL_CACHE_ROOT")
    if not cache_root and DEFAULT_GPU_CACHE.is_dir():
        cache_root = str(DEFAULT_GPU_CACHE)
        monkeypatch.setenv("ILLM_MODEL_CACHE_ROOT", cache_root)

    for cfg_label, cfg_path in (("fp32", REAL_MODEL_CONFIG_FP32), ("bf16", REAL_MODEL_CONFIG)):
        cap_dir = tmp_path / f"cuda_{cfg_label}_r1"
        eng = Engine(
            model=cfg_path,
            device="cuda",
            kv_mode="paged",
            batching_mode="continuous_sync",
            max_active_sequences=3,
            max_queued_requests=8,
            max_queued_tokens=512,
            max_step_tokens=24,
            max_prefill_tokens_per_step=12,
            page_size_tokens=4,
            max_kv_pages=10,
            poison_free_slots=True,
            preemption_mode="recompute",
            max_preemptions_per_request=4,
            min_residency_steps=1,
            prefill_mode="chunked",
            chunk_size_tokens=4,
            prefix_index_mode="radix",
            prefix_cache_max_pages=6,
            prefix_cache_eviction="lru_leaf_v1",
            capture_profile="engine-r1",
            capture_path=cap_dir,
            checkpoint_interval_steps=2,
            project_root=ROOT,
        )
        try:
            shared_prefix = tuple(100 + i for i in range(12))
            r_seed = eng.generate(
                _req(
                    eng,
                    f"{cfg_label}-seed",
                    input_ids=shared_prefix + (200,),
                    max_new_tokens=3,
                    sampling=SamplingSpec(actual_seed=2026),
                    prefix_namespace="cuda-v08",
                )
            )
            assert r_seed.outcome == "FINISHED"

            # Concurrent reuse + full-hit + eviction/preemption churn
            concurrent_cases = [
                ("hit", shared_prefix + (201, 202), 4, SamplingSpec(actual_seed=2027)),
                ("full", shared_prefix, 4, SamplingSpec(actual_seed=2028)),
                ("evict", tuple(300 + i for i in range(17)), 4, SamplingSpec(actual_seed=2029)),
            ]
            with ThreadPoolExecutor(max_workers=3) as pool:
                results = list(
                    pool.map(
                        lambda c: eng.generate(
                            _req(
                                eng,
                                f"{cfg_label}-{c[0]}",
                                input_ids=c[1],
                                max_new_tokens=c[2],
                                sampling=c[3],
                                prefix_namespace="cuda-v08",
                            )
                        ),
                        concurrent_cases,
                    )
                )
            assert all(r.outcome == "FINISHED" for r in results)
            eng.drain_prefix_cache()
            _assert_paged_clean(eng)
        finally:
            assert eng.close()

        bundle = EngineR1CaptureBundle.open(cap_dir)
        assert bundle.manifest["replay_capability"] == "R1"
        assert str(bundle.manifest["identity"]["device"]).startswith("cuda")
        _assert_all_checkpoints_and_intermediate_digests(bundle)

        qmodel = build_replay_query_model(bundle)
        assert qmodel.bundle_summary["replay_capability"] == "R1"
        assert qmodel.causal_links
        assert bundle.trace is not None and bundle.trace["metadata"]["cross_domain_subtraction_forbidden"] is True

    # Real CUDA CLI E2E smoke (bf16)
    cli_cuda_cap = tmp_path / "cuda_cli_r1"
    env_extra = {"ILLM_MODEL_CACHE_ROOT": cache_root} if cache_root else None
    run_cuda = _run_real_cli(
        "run",
        "--model-config",
        str(REAL_MODEL_CONFIG),
        "--device",
        "cuda",
        "--input-token-ids",
        "[100, 101, 102, 103, 104, 105]",
        "--max-new-tokens",
        "3",
        "--kv-mode",
        "paged",
        "--batching-mode",
        "continuous_sync",
        "--prefill",
        "chunked",
        "--chunk-size-tokens",
        "4",
        "--prefix-index",
        "radix",
        "--capture",
        str(cli_cuda_cap),
        "--capture-profile",
        "engine-r1",
        "--checkpoint-interval-steps",
        "1",
        env_overrides=env_extra,
    )
    assert run_cuda.returncode == 0, run_cuda.stderr
    replay_cuda = _run_real_cli(
        "replay",
        str(cli_cuda_cap),
        "--mode",
        "state",
        "--assert-state-digest",
        env_overrides=env_extra,
    )
    assert replay_cuda.returncode == 0, replay_cuda.stderr
    assert json.loads(replay_cuda.stdout)["mode"] == "R1"
