"""CPU tests for V0.8 Capture Bundle v1, CAPTURE_TRUNCATED, quotas, privacy, security, and dispatch."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from illm.canonical import canonical_json_bytes, sha256_file, sha256_json
from illm.capture import (
    CaptureBundle,
    CaptureQuotaConfig,
    CaptureSession,
    EngineR1CaptureBundle,
    EngineR1CaptureSession,
    ScheduleCaptureSession,
    capture_schema,
    detect_capture_family,
    open_any_capture,
)
from illm.domain.batched_events import BatchedEvent, BatchedEventKind as BK, REQUIRED_PAYLOAD_FIELDS_V03
from illm.domain.errors import ErrorCode, IllmError
from illm.observability import replay_engine_r0_trace
from illm.replay import (
    AllocatorControlStateV1,
    EngineCheckpointV1,
    EngineControlStateV1,
    PageControlStateV1,
    PrefixIndexControlStateV1,
    R1BundleReaderProtocol,
    RequestQueuesV1,
    StateDeltaV1,
    StateMutationKind,
    apply_state_delta,
    compute_state_digest,
    replay_engine_r1,
)

DIGEST_ZERO = sha256_json({"seed": 0})
DIGEST_ONE = sha256_json({"seed": 1})
DIGEST_DRAW = sha256_json([[0, "greedy", 0]])


def _identity() -> dict[str, Any]:
    return {
        "engine_version": "0.8.0",
        "git_commit": "0" * 40,
        "git_dirty": False,
        "toolchain_digest": "a" * 64,
        "device": "cpu",
        "dtype": "fp32",
        "model_spec_id": "b" * 64,
        "weights_digest": "c" * 64,
        "load_manifest_digest": "d" * 64,
        "tokenizer_digest": "e" * 64,
        "kv_mode": "paged",
        "memory_plan_digest": "f" * 64,
    }


def _initial_state(num_pages: int = 4) -> EngineControlStateV1:
    pages = {pid: PageControlStateV1(page_id=pid) for pid in range(num_pages)}
    return EngineControlStateV1(
        policy={
            "scheduler_policy": "fcfs_aging_v1",
            "prefill_mode": "chunked",
            "chunk_policy": {"prefill_mode": "chunked", "chunk_size_tokens": 4},
            "preemption_mode": "recompute",
            "prefix_index_mode": "radix",
            "prefix_cache_eviction": "lru_leaf_v1",
            "prefix_cache_max_pages": num_pages,
            "prefix_tiebreak": "prefix_tiebreak_v1",
        },
        memory_plan_digest=DIGEST_ZERO,
        layout_digest=DIGEST_ONE,
        kv_mode="paged",
        page_size_tokens=4,
        max_kv_pages=num_pages,
        queues=RequestQueuesV1(),
        requests={},
        current_step_batch=None,
        allocator=AllocatorControlStateV1(allocator_instance_id="alloc-1", pages=pages),
        prefix_index=PrefixIndexControlStateV1(mode="radix", index_version=0, extents={}),
        step_id=0,
        snapshot_version=0,
    )


def _step_delta(
    state: EngineControlStateV1,
    seq_no: int,
    kind: StateMutationKind,
    payload: dict[str, Any],
    *,
    step_id: int | None = None,
    ts_ns: int | None = None,
) -> tuple[EngineControlStateV1, StateDeltaV1]:
    pre = compute_state_digest(state)
    eff_step = state.step_id if step_id is None else step_id
    eff_ts = 10_000 + seq_no * 1_000 if ts_ns is None else ts_ns
    provisional = StateDeltaV1(
        state_seq_no=seq_no,
        step_id=eff_step,
        command_id=f"cmd-{seq_no:06d}",
        commit_timestamp_ns=eff_ts,
        mutation_kind=kind,
        expected_pre_digest=pre,
        payload=payload,
        post_digest=pre,
    )
    next_state = apply_state_delta(state, provisional)
    post = compute_state_digest(next_state)
    return next_state, replace(provisional, post_digest=post)


def _build_full_r1_bundle(
    root: Path,
    *,
    checkpoint_interval_steps: int = 1,
    privacy_mode: str = "metadata_only",
    quotas: CaptureQuotaConfig | None = None,
) -> tuple[dict[str, Any], EngineControlStateV1]:
    session = EngineR1CaptureSession(
        root=root,
        identity=_identity(),
        engine_config={"kv_mode": "paged", "page_size_tokens": 4, "max_kv_pages": 4},
        environment={"os": "Linux", "python": "3.12.3"},
        workload=[{"request_id": "req-1", "input_tokens": 4, "max_new_tokens": 1}],
        model_graph={"model_spec_id": "b" * 64, "num_layers": 2},
        output_summary={"req-1": {"terminal_outcome": "FINISHED", "output_tokens": 1}},
        privacy_mode=privacy_mode,
        checkpoint_interval_steps=checkpoint_interval_steps,
        quotas=quotas or CaptureQuotaConfig(),
    )

    s0 = _initial_state()
    ckpt0 = EngineCheckpointV1(
        at_state_seq_no=0,
        step_id=0,
        commit_timestamp_ns=10_000,
        state=s0,
        state_digest=compute_state_digest(s0),
    )
    assert session.record_checkpoint(ckpt0)

    ev_seq = 0
    assert session.record_event(
        BatchedEvent(
            producer="batched-engine",
            producer_seq_no=ev_seq,
            monotonic_ns=11_000,
            kind=BK.REQUEST_ENQUEUED,
            payload={"request_id": "req-1", "input_tokens": 4, "max_new_tokens": 1, "enqueue_seq_no": 0},
        )
    )
    ev_seq += 1

    s1, d1 = _step_delta(
        s0,
        1,
        StateMutationKind.REQUEST_ENQUEUED,
        {"request_id": "req-1", "enqueue_seq_no": 0, "prompt_tokens": 4, "max_new_tokens": 1},
    )
    assert session.record_delta(d1, state=s1)

    s2, d2 = _step_delta(
        s1,
        2,
        StateMutationKind.SCHEDULER_BATCH_PLANNED,
        {
            "step_id": 0,
            "group_id": "grp-0",
            "group_kind": "mixed",
            "selected_request_ids": ["req-1"],
            "deferred_request_ids": [],
            "plan_digest": "a" * 64,
            "budget_tokens_used": 4,
            "activated_requests": {"req-1": "PREFILLING"},
        },
    )
    assert session.record_delta(d2, state=s2)
    assert session.record_event(
        BatchedEvent(
            producer="batched-engine",
            producer_seq_no=ev_seq,
            monotonic_ns=12_000,
            kind=BK.SCHEDULER_BATCH_FORMED,
            payload={
                "step_id": 0,
                "group_id": "grp-0",
                "group_kind": "mixed",
                "request_ids": ["req-1"],
                "total_compute_tokens": 4,
            },
        )
    )
    ev_seq += 1

    # Periodic checkpoint at state_seq_no=2
    ckpt2 = EngineCheckpointV1(
        at_state_seq_no=2,
        step_id=s2.step_id,
        commit_timestamp_ns=d2.commit_timestamp_ns,
        state=s2,
        state_digest=compute_state_digest(s2),
    )
    assert session.record_checkpoint(ckpt2)

    s3, d3 = _step_delta(s2, 3, StateMutationKind.KV_PAGES_RESERVED, {"request_id": "req-1", "page_ids": [0]})
    assert session.record_delta(d3, state=s3)

    s4, d4 = _step_delta(
        s3,
        4,
        StateMutationKind.KV_PAGES_COMMITTED,
        {"request_id": "req-1", "page_ids": [0], "kv_valid_tokens": 4},
    )
    assert session.record_delta(d4, state=s4)

    s5, d5 = _step_delta(
        s4,
        5,
        StateMutationKind.REQUEST_TOKEN_COMMITTED,
        {
            "request_id": "req-1",
            "query_tokens_count": 4,
            "output_tokens": 1,
            "next_output_position": 1,
            "rng_draws_consumed": 1,
            "committed_draw_addresses_digest": DIGEST_DRAW,
            "kv_valid_tokens": 4,
            "committed_context_tokens": 4,
            "prefill_chunks_committed": 1,
        },
    )
    assert session.record_delta(d5, state=s5)

    # Independent CUDA device clock domain event
    assert session.record_event(
        {
            "event_envelope_version": 1,
            "event_catalog": "illm-batched-v03-v1",
            "producer": "cuda-stream",
            "producer_seq_no": 0,
            "monotonic_ns": 250,
            "clock_domain": "cuda.device",
            "kind": "cuda.kernel_launch",
            "kind_code": 3900,
            "replay_critical": False,
            "payload": {"request_id": "req-1", "group_id": "grp-0", "duration_ns": 900},
        }
    )

    s6, d6 = _step_delta(
        s5,
        6,
        StateMutationKind.REQUEST_TERMINAL_READY,
        {"request_id": "req-1", "terminal_outcome": "FINISHED", "finish_reason": "stop"},
    )
    assert session.record_delta(d6, state=s6)

    s7, d7 = _step_delta(
        s6,
        7,
        StateMutationKind.SCHEDULER_STEP_COMMITTED,
        {"step_id": 0, "next_step_id": 1},
    )
    assert session.record_delta(d7, state=s7)

    assert session.record_metric({"schema_version": 1, "registry_id": "illm.metric-registry.v1", "step_id": 0})
    manifest = session.finalize()
    return manifest, s7


def test_capture_truncated_event_contract() -> None:
    assert int(BK.CAPTURE_TRUNCATED) == 3401
    assert BK.CAPTURE_TRUNCATED.wire_name == "capture.truncated"
    assert BK.CAPTURE_TRUNCATED.replay_critical is False
    assert REQUIRED_PAYLOAD_FIELDS_V03[BK.CAPTURE_TRUNCATED] == frozenset(
        {
            "reason",
            "replay_capability",
            "critical_event_drop_count",
            "noncritical_event_drop_count",
            "bundle_bytes",
        }
    )
    ev = BatchedEvent(
        producer="batched-engine",
        producer_seq_no=0,
        monotonic_ns=1234,
        kind=BK.CAPTURE_TRUNCATED,
        payload={
            "reason": "max_bundle_bytes",
            "replay_capability": "R0",
            "critical_event_drop_count": 0,
            "noncritical_event_drop_count": 2,
            "bundle_bytes": 65536,
            "truncated_at_seq_no": 4,
        },
    )
    roundtrip = BatchedEvent.from_dict(json.loads(ev.to_json_line()))
    assert roundtrip == ev

    with pytest.raises(IllmError) as exc:
        BatchedEvent(
            producer="batched-engine",
            producer_seq_no=1,
            monotonic_ns=1235,
            kind=BK.CAPTURE_TRUNCATED,
            payload={"reason": "max_bundle_bytes"},
        )
    assert exc.value.code is ErrorCode.CAPTURE_CORRUPT


def test_full_capture_bundle_roundtrip_with_m1_r1_and_r0(tmp_path: Path) -> None:
    root = tmp_path / "bundle_r1"
    manifest, final_state = _build_full_r1_bundle(root)

    assert manifest["capture_bundle_version"] == 1
    assert manifest["encoding"] == "json"
    assert manifest["compression"] == "none"
    assert manifest["finalized"] is True
    assert manifest["replayable"] is True
    assert manifest["replay_capability"] == "R1"
    assert (root / "COMPLETE").is_file()
    assert not (root / "INCOMPLETE").exists()
    assert (root / "checksums.txt").is_file()
    assert (root / "checkpoints" / "checkpoint-000000.json").is_file()
    assert (root / "checkpoints" / "checkpoint-000002.json").is_file()

    bundle = EngineR1CaptureBundle.open(root)
    assert isinstance(bundle, R1BundleReaderProtocol)
    assert bundle.manifest["manifest_digest"] == manifest["manifest_digest"]

    r1_from_0 = replay_engine_r1(bundle, from_checkpoint_seq=0, assert_digests=True)
    r1_from_2 = replay_engine_r1(bundle, from_checkpoint_seq=2, assert_digests=True)
    assert r1_from_0.final_state_digest == compute_state_digest(final_state)
    assert r1_from_2.final_state_digest == r1_from_0.final_state_digest

    r0_res = replay_engine_r0_trace(bundle.events, manifest=bundle.manifest)
    assert r0_res.replay_capability == "R1"
    assert r0_res.clock_domains == ("host.perf_counter_ns", "cuda.device")
    assert r0_res.warnings == ()

    assert bundle.trace is not None
    assert bundle.trace["metadata"]["cross_domain_subtraction_forbidden"] is True
    assert bundle.trace["metadata"]["clock_domains"] == ["host.perf_counter_ns", "cuda.device"]


def test_tamper_checksum_manifest_and_delta_failures(tmp_path: Path) -> None:
    root = tmp_path / "tamper"
    _build_full_r1_bundle(root)

    # 1. Extra untracked file fails closed
    extra = root / "rogue.txt"
    extra.write_text("rogue", encoding="utf-8")
    with pytest.raises(IllmError) as extra_exc:
        EngineR1CaptureBundle.open(root)
    assert extra_exc.value.code is ErrorCode.CAPTURE_CORRUPT
    extra.unlink()

    # 2. Tamper COMPLETE sentinel
    orig_complete = (root / "COMPLETE").read_text(encoding="ascii")
    (root / "COMPLETE").write_text("0" * 64 + "\n", encoding="ascii")
    with pytest.raises(IllmError) as comp_exc:
        EngineR1CaptureBundle.open(root)
    assert comp_exc.value.code is ErrorCode.CAPTURE_CORRUPT
    (root / "COMPLETE").write_text(orig_complete, encoding="ascii")

    # 3. Tamper events.jsonl without updating checksums -> CAPTURE_CORRUPT
    orig_events = (root / "events.jsonl").read_bytes()
    (root / "events.jsonl").write_bytes(orig_events + b"\n")
    with pytest.raises(IllmError) as ev_exc:
        EngineR1CaptureBundle.open(root)
    assert ev_exc.value.code is ErrorCode.CAPTURE_CORRUPT
    (root / "events.jsonl").write_bytes(orig_events)

    # 4. Tamper a delta post_digest AND re-sign checksums/manifest -> open() passes, replay_engine_r1() raises REPLAY_DIVERGED
    deltas_lines = (root / "state-deltas.jsonl").read_text(encoding="utf-8").splitlines()
    tampered_delta = json.loads(deltas_lines[0])
    tampered_delta["post_digest"] = "0" * 64
    deltas_lines[0] = json.dumps(tampered_delta, separators=(",", ":"), sort_keys=True)
    (root / "state-deltas.jsonl").write_bytes(("\n".join(deltas_lines) + "\n").encode("utf-8"))

    # Re-sign checksums.txt & manifest.json
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    manifest["files"]["state-deltas.jsonl"] = {
        "sha256": sha256_file(root / "state-deltas.jsonl"),
        "size_bytes": (root / "state-deltas.jsonl").stat().st_size,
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

    bundle = EngineR1CaptureBundle.open(root)
    with pytest.raises(IllmError) as div_exc:
        replay_engine_r1(bundle)
    assert div_exc.value.code is ErrorCode.REPLAY_DIVERGED
    assert div_exc.value.details is not None
    assert div_exc.value.details["state_seq_no"] == 1


def test_quota_config_validation_and_clean_quota_truncation(tmp_path: Path) -> None:
    with pytest.raises(IllmError) as bad_q:
        CaptureQuotaConfig(max_bundle_bytes=1024)
    assert bad_q.value.code is ErrorCode.INVALID_ARGUMENT
    with pytest.raises(IllmError):
        CaptureQuotaConfig(ring_buffer_bytes=1024)
    with pytest.raises(IllmError):
        CaptureQuotaConfig(overflow_policy="block")
    with pytest.raises(IllmError):
        CaptureQuotaConfig(retention_days=0)

    # Clean quota truncation via max_bundle_bytes
    root = tmp_path / "quota_bytes"
    session = EngineR1CaptureSession(
        root=root,
        identity=_identity(),
        quotas=CaptureQuotaConfig(max_bundle_bytes=65536),
    )
    s = _initial_state()
    assert session.record_checkpoint(
        EngineCheckpointV1(
            at_state_seq_no=0,
            step_id=0,
            commit_timestamp_ns=1000,
            state=s,
            state_digest=compute_state_digest(s),
        )
    )
    # Push many requests/events until max_bundle_bytes triggers clean truncation
    truncated_triggered = False
    for i in range(1, 200):
        ev_ok = session.record_event(
            BatchedEvent(
                producer="batched-engine",
                producer_seq_no=i - 1,
                monotonic_ns=1000 + i,
                kind=BK.REQUEST_ENQUEUED,
                payload={"request_id": f"req-{i}", "input_tokens": 4, "max_new_tokens": 1, "enqueue_seq_no": i - 1},
            )
        )
        s, d = _step_delta(
            s,
            i,
            StateMutationKind.REQUEST_ENQUEUED,
            {"request_id": f"req-{i}", "enqueue_seq_no": i - 1, "prompt_tokens": 4, "max_new_tokens": 1},
        )
        d_ok = session.record_delta(d, state=s)
        if not ev_ok or not d_ok:
            truncated_triggered = True
            break
    assert truncated_triggered
    assert session.truncated is True
    assert session.replay_capability == "R0"

    manifest = session.finalize()
    assert manifest["finalized"] is True
    assert manifest["truncated"] is True
    assert manifest["truncation_reason"] == "max_bundle_bytes"
    assert manifest["replayable"] is False
    assert manifest["replay_capability"] == "R0"
    assert (root / "COMPLETE").is_file()
    assert not (root / "INCOMPLETE").exists()
    total_tracked_bytes = sum(entry["size_bytes"] for entry in manifest["files"].values())
    assert total_tracked_bytes <= 65536

    bundle = EngineR1CaptureBundle.open(root)
    assert any(ev["kind"] == "capture.truncated" for ev in bundle.events)
    r0 = replay_engine_r0_trace(bundle.events, manifest=bundle.manifest)
    assert r0.replay_capability == "R0"
    assert any("truncated" in w for w in r0.warnings)

    with pytest.raises(IllmError) as r1_exc:
        replay_engine_r1(bundle)
    assert r1_exc.value.code is ErrorCode.CAPTURE_INCOMPLETE

    # Duration quota + ring_buffer_bytes overflow (auto_flush=False)
    root_ring = tmp_path / "quota_ring"
    ring_session = EngineR1CaptureSession(
        root=root_ring,
        identity=_identity(),
        quotas=CaptureQuotaConfig(ring_buffer_bytes=4096),
        auto_flush=False,
    )
    rs = _initial_state()
    assert ring_session.record_checkpoint(
        EngineCheckpointV1(
            at_state_seq_no=0, step_id=0, commit_timestamp_ns=1000, state=rs, state_digest=compute_state_digest(rs)
        )
    )
    for i in range(1, 50):
        rs, rd = _step_delta(
            rs,
            i,
            StateMutationKind.REQUEST_ENQUEUED,
            {"request_id": f"r-{i}", "enqueue_seq_no": i - 1, "prompt_tokens": 4, "max_new_tokens": 1},
        )
        if not ring_session.record_delta(rd, state=rs):
            break
    ring_manifest = ring_session.finalize()
    assert ring_manifest["truncated"] is True
    assert ring_manifest["truncation_reason"] == "ring_buffer_bytes"
    assert ring_manifest["replay_capability"] == "R0"


def test_io_failure_and_quarantine_inspection(tmp_path: Path) -> None:
    root = tmp_path / "io_crash"
    session = EngineR1CaptureSession(root=root, identity=_identity(), auto_flush=False)
    s0 = _initial_state()
    assert session.record_checkpoint(
        EngineCheckpointV1(
            at_state_seq_no=0, step_id=0, commit_timestamp_ns=1000, state=s0, state_digest=compute_state_digest(s0)
        )
    )
    assert session.record_event(
        BatchedEvent(
            producer="batched-engine",
            producer_seq_no=0,
            monotonic_ns=1001,
            kind=BK.REQUEST_ENQUEUED,
            payload={"request_id": "req-1", "input_tokens": 4, "max_new_tokens": 1, "enqueue_seq_no": 0},
        )
    )
    assert session.flush()

    # Simulate disk full on subsequent flush/finalize -> never raises to caller
    def _fail_write(path: Path, data: bytes, append: bool) -> None:
        raise OSError("No space left on device")

    session._write_hook = _fail_write
    status = session.finalize()
    assert status["finalized"] is False
    assert status["replayable"] is False
    assert status["replay_capability"] == "NON_REPLAYABLE"
    assert (root / "INCOMPLETE").is_file()
    assert not (root / "COMPLETE").exists()

    with pytest.raises(IllmError) as open_exc:
        EngineR1CaptureBundle.open(root)
    assert open_exc.value.code is ErrorCode.CAPTURE_INCOMPLETE

    qbundle = EngineR1CaptureBundle.open_quarantine(root)
    assert qbundle.quarantined is True
    assert qbundle.manifest["replay_capability"] == "R0"
    assert len(qbundle.events) == 1
    with pytest.raises(IllmError) as q_r1:
        qbundle.load_checkpoint()
    assert q_r1.value.code is ErrorCode.CAPTURE_INCOMPLETE
    with pytest.raises(IllmError) as q_r1_stream:
        replay_engine_r1(qbundle)
    assert q_r1_stream.value.code is ErrorCode.CAPTURE_INCOMPLETE

    # Corrupt checksum on finalized bundle -> quarantine excludes corrupt events.jsonl
    root2 = tmp_path / "corrupt_quarantine"
    _build_full_r1_bundle(root2)
    (root2 / "events.jsonl").write_text("tampered\n", encoding="utf-8")
    q2 = EngineR1CaptureBundle.open_quarantine(root2)
    assert q2.manifest["replay_capability"] == "NON_REPLAYABLE"
    assert q2.events == ()
    assert "events.jsonl" in q2.quarantine_report["corrupt_artifacts"]


def test_hostile_bundle_protections(tmp_path: Path) -> None:
    root = tmp_path / "hostile"
    _build_full_r1_bundle(root)

    # 1. Path traversal in manifest/checksums
    bad_root = tmp_path / "bad_traversal"
    _build_full_r1_bundle(bad_root)
    raw_csum = (bad_root / "checksums.txt").read_text(encoding="utf-8")
    (bad_root / "checksums.txt").write_text(raw_csum + f"{'a'*64}  ../escape.txt\n", encoding="utf-8")
    manifest = json.loads((bad_root / "manifest.json").read_text(encoding="utf-8"))
    manifest["checksums_sha256"] = sha256_file(bad_root / "checksums.txt")
    manifest.pop("manifest_digest")
    manifest["manifest_digest"] = sha256_json(manifest)
    (bad_root / "manifest.json").write_bytes(canonical_json_bytes(manifest) + b"\n")
    (bad_root / "COMPLETE").write_bytes((manifest["manifest_digest"] + "\n").encode("ascii"))
    with pytest.raises(IllmError) as trav_exc:
        EngineR1CaptureBundle.open(bad_root)
    assert trav_exc.value.code is ErrorCode.CAPTURE_CORRUPT

    # 2. Duplicate JSON keys & NaN in manifest
    dup_root = tmp_path / "dup_json"
    _build_full_r1_bundle(dup_root)
    (dup_root / "manifest.json").write_text('{"capture_bundle_version":1,"capture_bundle_version":1}', encoding="utf-8")
    with pytest.raises(IllmError) as dup_exc:
        EngineR1CaptureBundle.open(dup_root)
    assert dup_exc.value.code is ErrorCode.CAPTURE_CORRUPT

    (dup_root / "manifest.json").write_text('{"capture_bundle_version":1,"x":NaN}', encoding="utf-8")
    with pytest.raises(IllmError) as nan_exc:
        EngineR1CaptureBundle.open(dup_root)
    assert nan_exc.value.code is ErrorCode.CAPTURE_CORRUPT

    # 3. Nesting depth & line limit & total bundle bytes limit
    with pytest.raises(IllmError) as total_exc:
        EngineR1CaptureBundle.open(root, max_total_bundle_bytes=128)
    assert total_exc.value.code is ErrorCode.CAPTURE_CORRUPT

    with pytest.raises(IllmError) as line_exc:
        EngineR1CaptureBundle.open(root, max_line_bytes=64)
    assert line_exc.value.code is ErrorCode.CAPTURE_CORRUPT

    with pytest.raises(IllmError) as depth_exc:
        EngineR1CaptureBundle.open(root, max_nesting_depth=2)
    assert depth_exc.value.code is ErrorCode.CAPTURE_CORRUPT

    with pytest.raises(IllmError) as coll_exc:
        EngineR1CaptureBundle.open(root, max_collection_len=2)
    assert coll_exc.value.code is ErrorCode.CAPTURE_CORRUPT

    # 4. Symlink check
    link_path = tmp_path / "symlink_bundle"
    try:
        os.symlink(root, link_path, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable on this filesystem")
    with pytest.raises(IllmError) as sym_exc:
        EngineR1CaptureBundle.open(link_path)
    assert sym_exc.value.code is ErrorCode.CAPTURE_CORRUPT


def test_privacy_modes_metadata_only_and_equality_only(tmp_path: Path) -> None:
    # metadata_only rejects raw keys AND equality_only HMAC fields
    meta_root = tmp_path / "meta"
    for bad_payload in (
        {"prompt": "secret"},
        {"text": "secret"},
        {"output_text": "secret"},
        {"token_ids": [1, 2, 3]},
        {"input_token_ids": [1, 2, 3]},
        {"input_token_hmacs": ["hmac:" + "a" * 64]},
    ):
        with pytest.raises(IllmError) as p_exc:
            EngineR1CaptureSession(root=meta_root, identity=_identity(), workload=bad_payload)
        assert p_exc.value.code is ErrorCode.CAPTURE_CORRUPT

    clean_root = tmp_path / "meta_clean"
    m_manifest, _ = _build_full_r1_bundle(clean_root, privacy_mode="metadata_only")
    assert "privacy_warning" not in m_manifest

    # equality_only generates ephemeral key never written to disk, sets privacy_warning, still rejects raw keys
    eq_root = tmp_path / "eq_only"
    for raw_bad in (
        {"prompt": "secret"},
        {"text": "secret"},
        {"output_text": "secret"},
        {"token_ids": [1, 2, 3]},
        {"input_token_ids": [1, 2, 3]},
    ):
        with pytest.raises(IllmError) as eq_exc:
            EngineR1CaptureSession(
                root=tmp_path / "eq_bad",
                identity=_identity(),
                workload=raw_bad,
                privacy_mode="equality_only",
            )
        assert eq_exc.value.code is ErrorCode.CAPTURE_CORRUPT

    eq_session = EngineR1CaptureSession(
        root=eq_root,
        identity=_identity(),
        privacy_mode="equality_only",
    )
    assert eq_session._ephemeral_hmac_key is not None
    assert len(eq_session._ephemeral_hmac_key) == 32
    key_hex = eq_session._ephemeral_hmac_key.hex()
    tok_hmacs = eq_session.hmac_token_sequence([101, 102, 101])
    assert len(tok_hmacs) == 3
    assert tok_hmacs[0] == tok_hmacs[2]
    assert tok_hmacs[0] != tok_hmacs[1]
    assert tok_hmacs[0].startswith("hmac:")
    edge_hmac = eq_session.hmac_edge_equality([101, 102])
    assert edge_hmac.startswith("hmac:")

    eq_session.set_workload(
        [{"request_id": "req-1", "input_tokens": 3, "input_token_hmacs": tok_hmacs, "edge_equality_hmac": edge_hmac}]
    )
    s0 = _initial_state()
    eq_session.record_checkpoint(
        EngineCheckpointV1(
            at_state_seq_no=0, step_id=0, commit_timestamp_ns=1000, state=s0, state_digest=compute_state_digest(s0)
        )
    )
    eq_manifest = eq_session.finalize()
    assert eq_manifest["privacy_mode"] == "equality_only"
    assert eq_manifest["privacy_warning"] == "equality_only leaks token length and repetition patterns"
    # Verify ephemeral key is NEVER persisted in any file in eq_root
    for path in eq_root.rglob("*"):
        if path.is_file():
            content = path.read_text(encoding="utf-8", errors="ignore")
            assert key_hex not in content

    eq_bundle = EngineR1CaptureBundle.open(eq_root)
    assert eq_bundle.workload[0]["input_token_hmacs"] == tok_hmacs


def test_dispatch_detect_capture_family_and_open_any(tmp_path: Path) -> None:
    # 1. engine_r1_v1
    r1_dir = tmp_path / "r1"
    _build_full_r1_bundle(r1_dir)
    assert detect_capture_family(r1_dir) == "engine_r1_v1"
    assert isinstance(open_any_capture(r1_dir), EngineR1CaptureBundle)

    # 2. schedule_r0_v1
    sched_dir = tmp_path / "sched"
    sched = ScheduleCaptureSession(
        path=sched_dir,
        identity=_identity(),
        chunk_policy={"prefill_mode": "chunked", "chunk_size_tokens": 4},
        prefix_capability_absent=True,
    )
    sched.finalize()
    assert detect_capture_family(sched_dir) == "schedule_r0_v1"
    assert capture_schema(sched_dir) == 1

    # 3. toy_v0
    from illm.domain.state import ToyState

    toy_dir = tmp_path / "toy"
    toy_sess = CaptureSession(root=toy_dir, seed=0, steps=1, project_root=Path.cwd())
    toy_state = ToyState(current_step=0, requests=())
    toy_sess.record_step_digest(0, toy_state)
    toy_sess.finalize(toy_state)
    assert detect_capture_family(toy_dir) == "toy_v0"
    assert capture_schema(toy_dir) == 0
    assert isinstance(open_any_capture(toy_dir), CaptureBundle)
