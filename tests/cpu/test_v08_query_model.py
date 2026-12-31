"""CPU tests for V0.8 read-only ReplayQueryModelV1, causal links, and cursor lookup."""

from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from illm.canonical import sha256_json
from illm.capture import CaptureQuotaConfig, EngineR1CaptureBundle, EngineR1CaptureSession
from illm.domain.batched_events import BatchedEvent, BatchedEventKind as BK
from illm.domain.errors import ErrorCode, IllmError
from illm.replay import (
    AllocatorControlStateV1,
    EngineCheckpointV1,
    EngineControlStateV1,
    PageControlStateV1,
    PrefixIndexControlStateV1,
    RequestQueuesV1,
    StateDeltaV1,
    StateMutationKind,
    apply_state_delta,
    compute_state_digest,
)
from illm.replay.query import ReplayQueryModelV1, build_replay_query_model

ROOT = Path(__file__).resolve().parents[2]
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
    ts_ns: int,
) -> tuple[EngineControlStateV1, StateDeltaV1]:
    pre = compute_state_digest(state)
    provisional = StateDeltaV1(
        state_seq_no=seq_no,
        step_id=state.step_id,
        command_id=f"cmd-{seq_no:06d}",
        commit_timestamp_ns=ts_ns,
        mutation_kind=kind,
        expected_pre_digest=pre,
        payload=payload,
        post_digest=pre,
    )
    next_state = apply_state_delta(state, provisional)
    post = compute_state_digest(next_state)
    return next_state, replace(provisional, post_digest=post)


def _assert_no_refcount_anywhere(obj: Any, path: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert k not in {"refcount", "cache_refcount"}, f"forbidden refcount key at {path}.{k}"
            _assert_no_refcount_anywhere(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _assert_no_refcount_anywhere(v, f"{path}[{idx}]")


def _build_multi_step_radix_bundle(root: Path) -> EngineR1CaptureBundle:
    session = EngineR1CaptureSession(root=root, identity=_identity())
    s0 = _initial_state(4)
    session.record_checkpoint(
        EngineCheckpointV1(
            at_state_seq_no=0,
            step_id=0,
            commit_timestamp_ns=10_000,
            state=s0,
            state_digest=compute_state_digest(s0),
        )
    )

    events = [
        BatchedEvent(
            producer="batched-engine",
            producer_seq_no=0,
            monotonic_ns=11_000,
            kind=BK.REQUEST_ENQUEUED,
            payload={"request_id": "req-1", "input_tokens": 4, "max_new_tokens": 2, "enqueue_seq_no": 0},
        ),
        BatchedEvent(
            producer="batched-engine",
            producer_seq_no=1,
            monotonic_ns=12_000,
            kind=BK.SCHEDULER_STEP,
            payload={
                "step_id": 0,
                "snapshot_version": 1,
                "policy": "fcfs_aging_v1",
                "plan_digest": "a" * 64,
                "budget_tokens_used": 4,
            },
        ),
        BatchedEvent(
            producer="batched-engine",
            producer_seq_no=2,
            monotonic_ns=12_500,
            kind=BK.SCHEDULER_REQUEST_SELECTED,
            payload={
                "step_id": 0,
                "request_id": "req-1",
                "group_kind": "mixed",
                "reason": "SELECTED_FCFS",
                "compute_tokens": 4,
            },
        ),
        BatchedEvent(
            producer="batched-engine",
            producer_seq_no=3,
            monotonic_ns=13_000,
            kind=BK.SCHEDULER_BATCH_FORMED,
            payload={
                "step_id": 0,
                "group_id": "grp-0",
                "group_kind": "mixed",
                "request_ids": ["req-1"],
                "total_compute_tokens": 4,
            },
        ),
        BatchedEvent(
            producer="batched-engine",
            producer_seq_no=4,
            monotonic_ns=20_000,
            kind=BK.SCHEDULER_BATCH_FORMED,
            payload={
                "step_id": 1,
                "group_id": "grp-1",
                "group_kind": "decode",
                "request_ids": ["req-1"],
                "total_compute_tokens": 1,
            },
        ),
    ]
    for ev in events:
        session.record_event(ev)

    # Deltas with deliberate tied timestamp at 20_000 for seq 5 & 6
    s1, d1 = _step_delta(
        s0,
        1,
        StateMutationKind.REQUEST_ENQUEUED,
        {"request_id": "req-1", "enqueue_seq_no": 0, "prompt_tokens": 4, "max_new_tokens": 2},
        ts_ns=11_000,
    )
    session.record_delta(d1, state=s1)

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
        ts_ns=13_000,
    )
    session.record_delta(d2, state=s2)

    s3, d3 = _step_delta(
        s2,
        3,
        StateMutationKind.KV_PAGES_RESERVED,
        {"request_id": "req-1", "page_ids": [0]},
        ts_ns=14_000,
    )
    session.record_delta(d3, state=s3)

    s4, d4 = _step_delta(
        s3,
        4,
        StateMutationKind.KV_PAGES_COMMITTED,
        {"request_id": "req-1", "page_ids": [0], "kv_valid_tokens": 4},
        ts_ns=15_000,
    )
    session.record_delta(d4, state=s4)

    s5, d5 = _step_delta(
        s4,
        5,
        StateMutationKind.PREFIX_EXTENT_INSERTED,
        {
            "extent_id": "ext-1",
            "opaque_path_id": "path-1",
            "parent_extent_id": None,
            "edge_key_digest": DIGEST_ZERO,
            "token_count": 4,
            "page_ids": [0],
            "opaque_namespace": "default",
            "lru_seq": 1,
            "index_version_after": 1,
        },
        ts_ns=20_000,
    )
    session.record_delta(d5, state=s5)

    s6, d6 = _step_delta(
        s5,
        6,
        StateMutationKind.SCHEDULER_STEP_COMMITTED,
        {"step_id": 0, "next_step_id": 1},
        ts_ns=20_000,  # intentional tie with seq 5!
    )
    session.record_delta(d6, state=s6)

    s7, d7 = _step_delta(
        s6,
        7,
        StateMutationKind.SCHEDULER_BATCH_PLANNED,
        {
            "step_id": 1,
            "group_id": "grp-1",
            "group_kind": "decode",
            "selected_request_ids": ["req-1"],
            "deferred_request_ids": [],
            "plan_digest": "b" * 64,
            "budget_tokens_used": 1,
        },
        ts_ns=21_000,
    )
    session.record_delta(d7, state=s7)

    s8, d8 = _step_delta(
        s7,
        8,
        StateMutationKind.REQUEST_TERMINAL_READY,
        {"request_id": "req-1", "terminal_outcome": "FINISHED", "finish_reason": "stop"},
        ts_ns=22_000,
    )
    session.record_delta(d8, state=s8)

    session.finalize()
    return EngineR1CaptureBundle.open(root)


def test_query_model_is_torch_and_online_engine_free() -> None:
    query_src = ROOT / "src" / "illm" / "replay" / "query.py"
    tree = ast.parse(query_src.read_text(encoding="utf-8"))
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
    forbidden = {"torch", "illm.engine", "illm.scheduler", "illm.kv_cache", "illm.prefix_cache", "illm.model"}
    assert not any(any(imp == f or imp.startswith(f + ".") for f in forbidden) for imp in imports)


def test_query_model_causal_links_evidence_and_cursor_lookup(tmp_path: Path) -> None:
    root = tmp_path / "query_r1"
    bundle = _build_multi_step_radix_bundle(root)
    before_manifest_digest = bundle.manifest["manifest_digest"]

    model = build_replay_query_model(bundle)
    assert isinstance(model, ReplayQueryModelV1)
    assert bundle.manifest["manifest_digest"] == before_manifest_digest

    # Evidence boundaries explicitly classify all 6 categories
    assert set(model.evidence_boundaries) == {
        "measured",
        "derived",
        "estimated",
        "unknown",
        "dropped",
        "incomplete",
    }
    assert model.bundle_summary["replay_capability"] == "R1"
    assert model.bundle_summary["truncated"] is False

    # Request linked to MULTIPLE steps, batches, pages, and extents (many-to-many, NOT single-parent)
    req1 = model.requests["req-1"]
    assert req1["linked_step_ids"] == [0, 1]
    assert req1["linked_group_ids"] == ["grp-0", "grp-1"]
    assert req1["linked_page_ids"] == [0]
    assert req1["terminal_outcome"] == "FINISHED"
    assert len(model.steps) == 2

    # 4-field CacheOwnershipV1 and ZERO refcounts anywhere
    model_dict = model.to_dict()
    _assert_no_refcount_anywhere(model_dict)
    assert len(model.kv_timeline) == 9
    snap5 = model.kv_timeline[5]
    assert set(snap5["extents"]["ext-1"]["ownership"]) == {
        "request_lease_count",
        "inflight_reader_writer_count",
        "cache_indexed",
        "cache_owner",
    }

    # Verify many-to-many links exist in causal_links
    link_tuples = {
        (l["source_type"], l["source_id"], l["target_type"], l["target_id"], l["relation"])
        for l in model.causal_links
    }
    assert ("request", "req-1", "step", "0", "selected_in_step") in link_tuples
    assert ("request", "req-1", "step", "1", "selected_in_step") in link_tuples
    assert ("request", "req-1", "group", "grp-0", "member_of_batch") in link_tuples
    assert ("request", "req-1", "group", "grp-1", "member_of_batch") in link_tuples
    assert ("extent", "ext-1", "page", "0", "backed_by_page") in link_tuples

    # Cursor validation errors
    with pytest.raises(IllmError) as both_exc:
        model.cursor_lookup(at_timestamp_ns=15_000, at_state_seq_no=4)
    assert both_exc.value.code is ErrorCode.INVALID_ARGUMENT

    with pytest.raises(IllmError) as none_exc:
        model.cursor_lookup()
    assert none_exc.value.code is ErrorCode.INVALID_ARGUMENT

    with pytest.raises(IllmError) as pre_exc:
        model.cursor_lookup(at_timestamp_ns=9_999)
    assert pre_exc.value.code is ErrorCode.INVALID_ARGUMENT

    # Timestamp tie-breaking strictly by max(state_seq_no)
    tied = model.cursor_lookup(at_timestamp_ns=20_000)
    assert tied["state_seq_no"] == 6
    assert tied["step_id"] == 1
    assert tied == model.cursor_lookup(at_state_seq_no=6)
    _assert_no_refcount_anywhere(tied)

    # Exact timestamp between seq 4 (15_000) and seq 5 (20_000) resolves to seq 4
    mid = model.cursor_lookup(at_timestamp_ns=18_000)
    assert mid["state_seq_no"] == 4
    assert mid["prefix_index"]["extents"] == {}


def test_query_model_truncated_and_quarantine_fail_closed_on_cursor(tmp_path: Path) -> None:
    root = tmp_path / "trunc_q"
    session = EngineR1CaptureSession(
        root=root,
        identity=_identity(),
        quotas=CaptureQuotaConfig(ring_buffer_bytes=4096),
        auto_flush=False,
    )
    s = _initial_state()
    session.record_checkpoint(
        EngineCheckpointV1(
            at_state_seq_no=0, step_id=0, commit_timestamp_ns=1000, state=s, state_digest=compute_state_digest(s)
        )
    )
    session.record_event(
        BatchedEvent(
            producer="batched-engine",
            producer_seq_no=0,
            monotonic_ns=1100,
            kind=BK.REQUEST_ENQUEUED,
            payload={"request_id": "req-1", "input_tokens": 4, "max_new_tokens": 1, "enqueue_seq_no": 0},
        )
    )
    for i in range(1, 50):
        s, d = _step_delta(
            s,
            i,
            StateMutationKind.REQUEST_ENQUEUED,
            {"request_id": f"req-{i}", "enqueue_seq_no": i - 1, "prompt_tokens": 4, "max_new_tokens": 1},
            ts_ns=1000 + i * 100,
        )
        if not session.record_delta(d, state=s):
            break
    session.finalize()

    trunc_bundle = EngineR1CaptureBundle.open(root)
    trunc_model = build_replay_query_model(trunc_bundle)
    assert trunc_model.bundle_summary["truncated"] is True
    assert trunc_model.bundle_summary["replay_capability"] == "R0"
    assert trunc_model.evidence_boundaries["dropped"]["truncated"] is True
    assert trunc_model.kv_timeline == []
    with pytest.raises(IllmError) as cur_exc:
        trunc_model.cursor_lookup(at_state_seq_no=0)
    assert cur_exc.value.code is ErrorCode.CAPTURE_INCOMPLETE

    # Quarantine bundle query
    q_root = tmp_path / "quar_q"
    q_sess = EngineR1CaptureSession(root=q_root, identity=_identity())
    q_sess.record_event(
        BatchedEvent(
            producer="batched-engine",
            producer_seq_no=0,
            monotonic_ns=1100,
            kind=BK.REQUEST_ENQUEUED,
            payload={"request_id": "req-q", "input_tokens": 4, "max_new_tokens": 1, "enqueue_seq_no": 0},
        )
    )
    q_sess.mark_incomplete("simulated_crash")
    q_bundle = EngineR1CaptureBundle.open_quarantine(q_root)
    q_model = build_replay_query_model(q_bundle)
    assert q_model.evidence_boundaries["incomplete"]["quarantined"] is True
    assert "req-q" in q_model.requests
    with pytest.raises(IllmError) as q_cur_exc:
        q_model.cursor_lookup(at_state_seq_no=0)
    assert q_cur_exc.value.code is ErrorCode.CAPTURE_INCOMPLETE
