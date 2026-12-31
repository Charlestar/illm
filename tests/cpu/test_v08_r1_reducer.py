from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

import pytest

from illm.canonical import sha256_json
from illm.domain.errors import ErrorCode, IllmError
from illm.replay import (
    AllocatorControlStateV1,
    CacheOwnershipV1,
    EngineCheckpointV1,
    EngineControlStateV1,
    PageControlStateV1,
    PrefixExtentControlStateV1,
    PrefixIndexControlStateV1,
    R1ReplayResult,
    RequestControlStateV1,
    RequestQueuesV1,
    StateDeltaV1,
    StateMutationKind,
    apply_state_delta,
    compute_state_diff_path,
    compute_state_digest,
    derive_extent_ownership,
    first_state_divergence_path,
    replay_engine_r1,
    replay_r1_stream,
    validate_control_state_invariants,
)

ROOT = Path(__file__).resolve().parents[2]
DIGEST_ZERO = sha256_json({"seed": 0})
DIGEST_ONE = sha256_json({"seed": 1})
DIGEST_LOGITS = sha256_json([0.1, 0.2, 0.3])
DIGEST_DRAW = sha256_json([[0, "greedy", 0]])


def _make_initial_state(num_pages: int = 6, *, mode: str = "radix") -> EngineControlStateV1:
    pages = {pid: PageControlStateV1(page_id=pid) for pid in range(num_pages)}
    return EngineControlStateV1(
        policy={
            "scheduler_policy": "fcfs_aging_v1",
            "prefill_mode": "chunked",
            "chunk_policy": {"prefill_mode": "chunked", "chunk_size_tokens": 4},
            "preemption_mode": "recompute",
            "prefix_index_mode": mode,
            "prefix_cache_eviction": "lru_leaf_v1",
            "prefix_cache_max_pages": num_pages,
            "prefix_tiebreak": "prefix_tiebreak_v1" if mode == "radix" else "off",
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
        prefix_index=PrefixIndexControlStateV1(mode=mode, index_version=0, extents={}),
        step_id=0,
        snapshot_version=0,
    )


def _make_checkpoint(state: EngineControlStateV1, *, at_seq: int = 0, ts_ns: int = 1000) -> EngineCheckpointV1:
    digest = compute_state_digest(state)
    return EngineCheckpointV1(
        at_state_seq_no=at_seq,
        step_id=state.step_id,
        commit_timestamp_ns=ts_ns,
        state=state,
        state_digest=digest,
    )


def _emit_delta(
    state: EngineControlStateV1,
    seq_no: int,
    kind: StateMutationKind,
    payload: dict[str, Any],
    *,
    step_id: int | None = None,
    ts_ns: int | None = None,
) -> tuple[EngineControlStateV1, StateDeltaV1, dict[str, Any]]:
    pre_digest = compute_state_digest(state)
    eff_step = state.step_id if step_id is None else step_id
    eff_ts = 1000 + seq_no * 100 if ts_ns is None else ts_ns
    provisional = StateDeltaV1(
        state_seq_no=seq_no,
        step_id=eff_step,
        command_id=f"cmd-{seq_no:06d}",
        commit_timestamp_ns=eff_ts,
        mutation_kind=kind,
        expected_pre_digest=pre_digest,
        payload=payload,
        post_digest=pre_digest,
    )
    next_state = apply_state_delta(state, provisional)
    post_digest = compute_state_digest(next_state)
    final_delta = replace(provisional, post_digest=post_digest)
    digest_record = {
        "state_seq_no": seq_no,
        "step_id": next_state.step_id,
        "state_digest": post_digest,
        "state": next_state.canonical_dict(),
    }
    return next_state, final_delta, digest_record


class _MemoryBundle:
    def __init__(
        self,
        manifest: Mapping[str, Any],
        checkpoints: Mapping[int, EngineCheckpointV1],
        deltas: list[StateDeltaV1],
        digests: list[dict[str, Any]],
    ) -> None:
        self._manifest = dict(manifest)
        self._checkpoints = dict(checkpoints)
        self._deltas = list(deltas)
        self._digests = list(digests)

    @property
    def manifest(self) -> Mapping[str, Any]:
        return self._manifest

    def load_checkpoint(self, at_state_seq_no: int | None = None) -> EngineCheckpointV1:
        seq = 0 if at_state_seq_no is None else at_state_seq_no
        return self._checkpoints[seq]

    def iter_deltas(self, start_seq_no: int = 1) -> list[StateDeltaV1]:
        return [d for d in self._deltas if d.state_seq_no >= start_seq_no]

    def iter_digests(self) -> list[dict[str, Any]]:
        return list(self._digests)


def _build_rich_sequence() -> tuple[
    EngineCheckpointV1,
    dict[int, EngineCheckpointV1],
    list[StateDeltaV1],
    list[dict[str, Any]],
    EngineControlStateV1,
]:
    s0 = _make_initial_state(num_pages=6, mode="radix")
    cp0 = _make_checkpoint(s0, at_seq=0, ts_ns=1000)
    checkpoints: dict[int, EngineCheckpointV1] = {0: cp0}
    deltas: list[StateDeltaV1] = []
    digests: list[dict[str, Any]] = [
        {"state_seq_no": 0, "step_id": 0, "state_digest": cp0.state_digest, "state": s0.canonical_dict()}
    ]

    steps: list[tuple[StateMutationKind, dict[str, Any]]] = [
        (
            StateMutationKind.REQUEST_ENQUEUED,
            {"request_id": "req-1", "enqueue_seq_no": 0, "prompt_tokens": 8, "max_new_tokens": 2, "snapshot_version": 1},
        ),
        (
            StateMutationKind.REQUEST_ACCEPTED,
            {"request_id": "req-1", "input_tokens": 8, "max_new_tokens": 2},
        ),
        (
            StateMutationKind.REQUEST_REJECTED,
            {"request_id": "req-bad", "error_code": "OVERLOADED", "reason": "HIGH_WATERMARK"},
        ),
        (
            StateMutationKind.SCHEDULER_STEP_STARTED,
            {"step_id": 0, "snapshot_version": 2},
        ),
        (
            StateMutationKind.SCHEDULER_BATCH_PLANNED,
            {
                "step_id": 0,
                "group_id": "grp-0",
                "group_kind": "mixed",
                "selected_request_ids": ["req-1"],
                "deferred_request_ids": [],
                "plan_digest": DIGEST_ONE,
                "budget_tokens_used": 8,
                "activated_requests": {"req-1": "PREFILLING"},
            },
        ),
        (
            StateMutationKind.KV_PAGES_RESERVED,
            {"request_id": "req-1", "page_ids": [0, 1], "expected_epochs": [0, 0]},
        ),
        (
            StateMutationKind.KV_PAGES_COMMITTED,
            {"request_id": "req-1", "page_ids": [0, 1], "expected_table_version": 0, "kv_valid_tokens": 8},
        ),
        (
            StateMutationKind.CHUNK_COMMITTED,
            {
                "request_id": "req-1",
                "row_type": "prefill",
                "start_token": 0,
                "end_token": 8,
                "committed_tokens": 8,
                "is_final_chunk": True,
                "kv_valid_tokens": 8,
            },
        ),
        (
            StateMutationKind.PREFIX_EXTENT_INSERTED,
            {
                "extent_id": "ext-1",
                "opaque_path_id": "path-1",
                "parent_extent_id": None,
                "edge_key_digest": DIGEST_ZERO,
                "token_count": 8,
                "page_ids": [0, 1],
                "opaque_namespace": "ns-default",
                "lru_seq": 1,
                "index_version_after": 1,
            },
        ),
        (
            StateMutationKind.REQUEST_TOKEN_COMMITTED,
            {
                "request_id": "req-1",
                "output_tokens": 1,
                "next_output_position": 1,
                "rng_draws_consumed": 1,
                "committed_draw_addresses_digest": DIGEST_DRAW,
                "kv_valid_tokens": 8,
                "query_tokens_count": 8,
            },
        ),
        (
            StateMutationKind.SCHEDULER_STEP_COMMITTED,
            {"step_id": 0, "next_step_id": 1, "snapshot_version": 3},
        ),
        # Step 1: req-2 arrives, hits prefix ext-1, runs inflight access, completes, req-1 completes
        (
            StateMutationKind.REQUEST_ENQUEUED,
            {"request_id": "req-2", "enqueue_seq_no": 1, "prompt_tokens": 8, "max_new_tokens": 1, "snapshot_version": 4},
        ),
        (
            StateMutationKind.PREFIX_LOOKUP_RECORDED,
            {
                "request_id": "req-2",
                "matched_prefix_tokens": 8,
                "reused_prefix_tokens": 8,
                "forced_recompute_tokens": 0,
                "index_version": 1,
            },
        ),
        (
            StateMutationKind.SCHEDULER_BATCH_PLANNED,
            {
                "step_id": 1,
                "group_id": "grp-1",
                "group_kind": "mixed",
                "selected_request_ids": ["req-1", "req-2"],
                "deferred_request_ids": [],
                "plan_digest": DIGEST_ZERO,
                "budget_tokens_used": 2,
                "activated_requests": {"req-2": "PREFILLING"},
            },
        ),
        (
            StateMutationKind.PREFIX_LEASE_ACQUIRED,
            {
                "request_id": "req-2",
                "request_lease_id": "lease-req2-s1",
                "extent_ids": ["ext-1"],
                "page_ids": [0, 1],
                "lru_seqs": {"ext-1": 2},
                "index_version_after": 1,
                "kv_valid_tokens": 8,
                "committed_context_tokens": 8,
            },
        ),
        (
            StateMutationKind.PREFIX_INFLIGHT_STARTED,
            {"ticket_id": "ticket-grp1-r", "access_kind": "read", "page_ids": [0, 1]},
        ),
        (
            StateMutationKind.PREFIX_INFLIGHT_FINISHED,
            {"ticket_id": "ticket-grp1-r", "page_ids": [0, 1]},
        ),
        (
            StateMutationKind.REQUEST_TERMINAL_DECIDED,
            {"request_id": "req-2", "terminal_outcome": "FINISHED", "finish_reason": "MAX_NEW_TOKENS"},
        ),
        (
            StateMutationKind.KV_PAGES_DETACHED_PENDING_FREE,
            {"request_id": "req-2", "page_ids": []},
        ),
        (
            StateMutationKind.REQUEST_TERMINAL_READY,
            {"request_id": "req-2", "terminal_outcome": "FINISHED", "finish_reason": "MAX_NEW_TOKENS"},
        ),
        (
            StateMutationKind.REQUEST_TERMINAL_DECIDED,
            {"request_id": "req-1", "terminal_outcome": "FINISHED", "finish_reason": "MAX_NEW_TOKENS"},
        ),
        (
            StateMutationKind.KV_PAGES_DETACHED_PENDING_FREE,
            {"request_id": "req-1", "page_ids": []},
        ),
        (
            StateMutationKind.REQUEST_TERMINAL_READY,
            {"request_id": "req-1", "terminal_outcome": "FINISHED", "finish_reason": "MAX_NEW_TOKENS"},
        ),
        (
            StateMutationKind.SCHEDULER_STEP_COMMITTED,
            {"step_id": 1, "next_step_id": 2, "snapshot_version": 5},
        ),
    ]

    cur = s0
    for idx, (kind, payload) in enumerate(steps, start=1):
        cur, delta, drec = _emit_delta(cur, idx, kind, payload)
        deltas.append(delta)
        digests.append(drec)
        if idx in {11, 15}:
            checkpoints[idx] = _make_checkpoint(cur, at_seq=idx, ts_ns=1000 + idx * 100)

    return cp0, checkpoints, deltas, digests, cur


def test_m1_modules_are_strictly_torch_free_and_isolated() -> None:
    forbidden = {
        "torch",
        "illm.engine",
        "illm.scheduler",
        "illm.kv_cache",
        "illm.prefix_cache",
        "illm.model",
        "illm.capture",
    }
    targets = (
        ROOT / "src" / "illm" / "replay" / "state_v1.py",
        ROOT / "src" / "illm" / "replay" / "engine_r1.py",
        ROOT / "src" / "illm" / "observability" / "trace_export.py",
    )
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imports: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module)
        for mod in imports:
            assert not any(mod == item or mod.startswith(item + ".") for item in forbidden), (
                f"{path} illegally imports {mod}"
            )


def test_r1_replay_sequence_and_periodic_checkpoint_equivalence() -> None:
    cp0, checkpoints, deltas, digests, expected_final = _build_rich_sequence()
    assert expected_final.queues.completed == ("req-1", "req-2")
    assert expected_final.prefix_index.extents["ext-1"].ownership.request_lease_count == 0
    assert expected_final.allocator.pages[0].request_leases == {}

    res_full = replay_r1_stream(cp0, deltas, digests)
    assert isinstance(res_full, R1ReplayResult)
    assert res_full.final_state_digest == compute_state_digest(expected_final)
    assert res_full.state == expected_final
    assert res_full.deltas_applied == len(deltas)

    # Replaying from periodic checkpoints (seq 11 and seq 15) must yield identical final state & digest
    for cp_seq in (11, 15):
        cp_mid = checkpoints[cp_seq]
        sub_deltas = [d for d in deltas if d.state_seq_no > cp_seq]
        res_mid = replay_r1_stream(cp_mid, sub_deltas, digests)
        assert res_mid.final_state_digest == res_full.final_state_digest
        assert res_mid.state == res_full.state

    # Also test replay_engine_r1 via R1BundleReaderProtocol
    manifest = {
        "capture_bundle_version": 1,
        "state_schema_version": 1,
        "digest_schema_version": 1,
        "replay_capability": "R1",
        "finalized": True,
        "replayable": True,
        "truncated": False,
        "non_replayable_reasons": [],
        "critical_event_drop_count": 0,
        "delta_count": len(deltas),
        "final_state_digest": res_full.final_state_digest,
    }
    bundle = _MemoryBundle(manifest, checkpoints, deltas, digests)
    res_bundle_0 = replay_engine_r1(bundle, from_checkpoint_seq=0)
    res_bundle_11 = replay_engine_r1(bundle, from_checkpoint_seq=11)
    assert res_bundle_0.final_state_digest == res_bundle_11.final_state_digest
    assert res_bundle_0.state == res_bundle_11.state

    # Partial replay to target seq=15 from checkpoint 0 and checkpoint 11 agree
    t0 = replay_engine_r1(bundle, from_checkpoint_seq=0, at_state_seq_no=15)
    t11 = replay_engine_r1(bundle, from_checkpoint_seq=11, at_state_seq_no=15)
    assert t0.final_state_digest == t11.final_state_digest
    assert t0.state == t11.state


def test_r1_gap_duplicate_and_out_of_order_fail_closed() -> None:
    cp0, _, deltas, digests, _ = _build_rich_sequence()

    # Gap: delete seq 4
    with_gap = [d for d in deltas if d.state_seq_no != 4]
    with pytest.raises(IllmError) as gap_exc:
        replay_r1_stream(cp0, with_gap, digests)
    assert gap_exc.value.code is ErrorCode.CAPTURE_CORRUPT
    assert gap_exc.value.details is not None
    assert gap_exc.value.details["anomaly"] == "gap"
    assert gap_exc.value.details["expected_state_seq_no"] == 4
    assert gap_exc.value.details["actual_state_seq_no"] == 5

    # Duplicate seq 3
    with_dup = [*deltas[:3], deltas[2], *deltas[3:]]
    with pytest.raises(IllmError) as dup_exc:
        replay_r1_stream(cp0, with_dup, digests)
    assert dup_exc.value.code is ErrorCode.CAPTURE_CORRUPT
    assert dup_exc.value.details is not None
    assert dup_exc.value.details["anomaly"] == "duplicate_or_out_of_order"
    assert dup_exc.value.details["expected_state_seq_no"] == 4
    assert dup_exc.value.details["actual_state_seq_no"] == 3

    # Out-of-order / swapped seq 5 and 6
    swapped = list(deltas)
    swapped[4], swapped[5] = swapped[5], swapped[4]
    with pytest.raises(IllmError) as swap_exc:
        replay_r1_stream(cp0, swapped, digests)
    assert swap_exc.value.code is ErrorCode.CAPTURE_CORRUPT
    assert swap_exc.value.details is not None
    assert swap_exc.value.details["anomaly"] == "gap"
    assert swap_exc.value.details["expected_state_seq_no"] == 5
    assert swap_exc.value.details["actual_state_seq_no"] == 6


def test_r1_tamper_divergence_reports_exact_structured_paths() -> None:
    cp0, _, deltas, digests, _ = _build_rich_sequence()

    # 1. Tamper requests[req-1].state in state-digests snapshot at seq 5
    tampered_digests_req = json.loads(json.dumps(digests))
    tampered_digests_req[5]["state"]["requests"]["req-1"]["state"] = "WAITING"
    tampered_digests_req[5]["state_digest"] = sha256_json(tampered_digests_req[5]["state"])
    with pytest.raises(IllmError) as exc1:
        replay_r1_stream(cp0, deltas, tampered_digests_req)
    assert exc1.value.code is ErrorCode.REPLAY_DIVERGED
    assert exc1.value.details is not None
    assert exc1.value.details["state_seq_no"] == 5
    assert exc1.value.details["first_path"] == "requests[req-1].state"

    # 2. Tamper allocator.pages[0].request_leases in state-digests snapshot at seq 7
    tampered_digests_page = json.loads(json.dumps(digests))
    tampered_digests_page[7]["state"]["allocator"]["pages"]["0"]["request_leases"] = {"req-1": "tampered-lease"}
    tampered_digests_page[7]["state_digest"] = sha256_json(tampered_digests_page[7]["state"])
    with pytest.raises(IllmError) as exc2:
        replay_r1_stream(cp0, deltas, tampered_digests_page)
    assert exc2.value.code is ErrorCode.REPLAY_DIVERGED
    assert exc2.value.details is not None
    assert exc2.value.details["state_seq_no"] == 7
    assert exc2.value.details["first_path"] == "allocator.pages[0].request_leases.req-1"
    assert exc2.value.details["first_path"].startswith("allocator.pages[0].request_leases")

    # 3. Tamper prefix_index.extents[ext-1].ownership.cache_owner in state-digests snapshot at seq 9
    tampered_digests_ext = json.loads(json.dumps(digests))
    tampered_digests_ext[9]["state"]["prefix_index"]["extents"]["ext-1"]["ownership"]["cache_owner"] = "extent:other"
    tampered_digests_ext[9]["state_digest"] = sha256_json(tampered_digests_ext[9]["state"])
    with pytest.raises(IllmError) as exc3:
        replay_r1_stream(cp0, deltas, tampered_digests_ext)
    assert exc3.value.code is ErrorCode.REPLAY_DIVERGED
    assert exc3.value.details is not None
    assert exc3.value.details["state_seq_no"] == 9
    assert exc3.value.details["first_path"] == "prefix_index.extents[ext-1].ownership.cache_owner"

    # 4. expected_pre_digest mismatch on delta
    bad_pre = list(deltas)
    bad_pre[3] = replace(bad_pre[3], expected_pre_digest=DIGEST_ZERO)
    with pytest.raises(IllmError) as exc4:
        replay_r1_stream(cp0, bad_pre, digests)
    assert exc4.value.code is ErrorCode.REPLAY_DIVERGED
    assert exc4.value.details is not None
    assert exc4.value.details["state_seq_no"] == 4
    assert exc4.value.details["phase"] == "pre_digest"


def test_r1_preemption_split_eviction_rollback_and_drain_mutations() -> None:
    s = _make_initial_state(num_pages=6, mode="radix")
    # Enqueue 2 requests out of lexicographical order to test queue sorting & completed sorting
    s, _, _ = _emit_delta(
        s, 1, StateMutationKind.REQUEST_ENQUEUED,
        {"request_id": "req-b", "enqueue_seq_no": 0, "prompt_tokens": 8, "max_new_tokens": 2},
    )
    s, _, _ = _emit_delta(
        s, 2, StateMutationKind.REQUEST_ENQUEUED,
        {"request_id": "req-a", "enqueue_seq_no": 1, "prompt_tokens": 8, "max_new_tokens": 2},
    )
    s, _, _ = _emit_delta(
        s, 3, StateMutationKind.SCHEDULER_BATCH_PLANNED,
        {
            "step_id": 0,
            "group_id": "g0",
            "group_kind": "mixed",
            "selected_request_ids": ["req-b"],
            "deferred_request_ids": ["req-a"],
            "plan_digest": DIGEST_ZERO,
            "budget_tokens_used": 8,
            "activated_requests": {"req-b": "PREFILLING"},
        },
    )
    s, _, _ = _emit_delta(s, 4, StateMutationKind.WAITING_STEPS_ADVANCED, {"request_ids": ["req-a"]})
    assert s.requests["req-a"].waiting_steps == 1

    # Reserve and commit 2 pages for req-b, then test stale plan rollback requeuing req-b
    s, _, _ = _emit_delta(s, 5, StateMutationKind.KV_PAGES_RESERVED, {"request_id": "req-b", "page_ids": [0, 1]})
    s, _, _ = _emit_delta(s, 6, StateMutationKind.KV_PAGES_COMMITTED, {"request_id": "req-b", "page_ids": [0, 1]})
    assert s.allocator.pages[0].request_leases == {"req-b": "priv:req-b"}
    assert s.requests["req-b"].page_table == (0, 1)

    s, _, _ = _emit_delta(s, 7, StateMutationKind.SCHEDULER_PLAN_ROLLED_BACK, {"step_id": 0})
    assert s.current_step_batch is not None and s.current_step_batch.rolled_back is True
    s, _, _ = _emit_delta(s, 8, StateMutationKind.STALE_PLAN_ROLLBACK_REQUEUED, {"waiting_ids": ["req-b"]})
    assert s.queues.waiting == ("req-b", "req-a")
    assert s.allocator.pages[0].state == "FREE"
    assert s.allocator.pages[0].allocation_epoch == 1
    assert s.requests["req-b"].page_table == ()

    # Re-plan req-b, reserve/commit 3 pages, insert extent-1 over pages [0, 1, 2], then split at page 2
    s, _, _ = _emit_delta(
        s, 9, StateMutationKind.SCHEDULER_BATCH_PLANNED,
        {
            "step_id": 1,
            "group_id": "g1",
            "group_kind": "mixed",
            "selected_request_ids": ["req-b"],
            "deferred_request_ids": [],
            "plan_digest": DIGEST_ONE,
            "budget_tokens_used": 12,
            "activated_requests": {"req-b": "PREFILLING"},
        },
    )
    s, _, _ = _emit_delta(s, 10, StateMutationKind.KV_PAGES_RESERVED, {"request_id": "req-b", "page_ids": [0, 1, 2]})
    s, _, _ = _emit_delta(
        s, 11, StateMutationKind.KV_PAGES_COMMITTED, {"request_id": "req-b", "page_ids": [0, 1, 2], "kv_valid_tokens": 12}
    )
    s, _, _ = _emit_delta(
        s, 12, StateMutationKind.PREFIX_EXTENT_INSERTED,
        {
            "extent_id": "ext-1",
            "opaque_path_id": "path-1",
            "parent_extent_id": None,
            "edge_key_digest": DIGEST_ZERO,
            "token_count": 12,
            "page_ids": [0, 1, 2],
            "opaque_namespace": "ns",
            "lru_seq": 1,
            "index_version_after": 1,
        },
    )
    s, _, _ = _emit_delta(
        s, 13, StateMutationKind.PREFIX_NODE_SPLIT,
        {
            "parent_extent_id": "ext-1",
            "new_extent_id": "ext-2",
            "new_opaque_path_id": "path-2",
            "split_page_offset": 2,
            "prefix_edge_key_digest": DIGEST_ZERO,
            "suffix_edge_key_digest": DIGEST_ONE,
            "child_extent_ids": [],
            "index_version_after": 2,
        },
    )
    assert s.prefix_index.extents["ext-1"].page_ids == (0, 1)
    assert s.prefix_index.extents["ext-1"].is_leaf is False
    assert s.prefix_index.extents["ext-2"].page_ids == (2,)
    assert s.prefix_index.extents["ext-2"].parent_extent_id == "ext-1"
    assert s.prefix_index.extents["ext-2"].is_leaf is True
    assert s.allocator.pages[2].cache_owner == "extent:ext-2"

    # Preempt req-b -> resume -> base_next_logits -> token commit with query_tokens_count=0
    s, _, _ = _emit_delta(s, 14, StateMutationKind.REQUEST_PREEMPT_PENDING, {"request_id": "req-b"})
    s, _, _ = _emit_delta(
        s, 15, StateMutationKind.REQUEST_PREEMPTED, {"request_id": "req-b", "detached_page_ids": []}
    )
    assert s.queues.preempted == ("req-b",)
    assert s.requests["req-b"].preemption_count == 1
    assert s.allocator.pages[0].request_leases == {}

    s, _, _ = _emit_delta(s, 16, StateMutationKind.REQUEST_RESUME_STARTED, {"request_id": "req-b"})
    s, _, _ = _emit_delta(
        s, 17, StateMutationKind.CHUNK_COMMITTED,
        {
            "request_id": "req-b",
            "row_type": "recompute",
            "start_token": 0,
            "end_token": 8,
            "committed_tokens": 8,
            "is_final_chunk": True,
        },
    )
    s, _, _ = _emit_delta(
        s, 18, StateMutationKind.REQUEST_RESUMED,
        {"request_id": "req-b", "base_next_logits_digest": DIGEST_LOGITS, "kv_valid_tokens": 8},
    )
    assert s.requests["req-b"].base_next_logits_digest == DIGEST_LOGITS
    assert s.requests["req-b"].steps_since_last_resume == 0

    s, _, _ = _emit_delta(
        s, 19, StateMutationKind.REQUEST_TOKEN_COMMITTED,
        {
            "request_id": "req-b",
            "output_tokens": 1,
            "next_output_position": 1,
            "rng_draws_consumed": 1,
            "committed_draw_addresses_digest": DIGEST_DRAW,
            "kv_valid_tokens": 8,
            "query_tokens_count": 0,
        },
    )
    assert s.requests["req-b"].base_next_logits_digest is None
    assert s.requests["req-b"].steps_since_last_resume == 1

    # Evict leaf ext-2 step-by-step, then drain remaining ext-1
    s, _, _ = _emit_delta(
        s, 20, StateMutationKind.PREFIX_INDEX_ENTRY_REMOVED, {"extent_id": "ext-2", "index_version_after": 3}
    )
    assert s.prefix_index.extents["ext-1"].is_leaf is True
    s, _, _ = _emit_delta(s, 21, StateMutationKind.PREFIX_CACHE_OWNER_CLEARED, {"page_ids": [2]})
    s, _, _ = _emit_delta(
        s, 22, StateMutationKind.PREFIX_PAGE_EVICTED, {"page_ids": [2], "snapshot_version": s.snapshot_version + 1}
    )
    assert s.allocator.pages[2].state == "FREE"
    s, _, _ = _emit_delta(
        s, 23, StateMutationKind.PREFIX_CACHE_DRAINED,
        {"evicted_extent_ids": ["ext-1"], "evicted_page_ids": [0, 1], "index_version_after": 4},
    )
    assert s.prefix_index.extents == {}
    assert s.allocator.pages[0].state == "FREE"

    # Cancel req-a and finish req-b -> verify queues.completed sorted lexicographically
    s, _, _ = _emit_delta(
        s, 24, StateMutationKind.REQUEST_CANCEL_REQUESTED, {"request_id": "req-a", "cancellation_id": "c-1"}
    )
    s, _, _ = _emit_delta(
        s, 25, StateMutationKind.REQUEST_TERMINAL_READY,
        {"request_id": "req-b", "terminal_outcome": "FINISHED", "finish_reason": "EOS"},
    )
    s, _, _ = _emit_delta(
        s, 26, StateMutationKind.REQUEST_TERMINAL_READY,
        {"request_id": "req-a", "terminal_outcome": "CANCELLED", "cancellation_id": "c-1"},
    )
    s, _, _ = _emit_delta(s, 27, StateMutationKind.CHECKPOINT_BOUNDARY, {"step_id": 1})
    assert s.queues.completed == ("req-a", "req-b")
    validate_control_state_invariants(s)


def test_r1_rejects_unsupported_schema_incomplete_bundle_and_forbidden_fields() -> None:
    cp0, checkpoints, deltas, digests, _ = _build_rich_sequence()

    # Non-R1 / truncated manifest rejected by replay_engine_r1
    for bad_manifest in (
        {
            "capture_bundle_version": 1,
            "state_schema_version": 1,
            "digest_schema_version": 1,
            "replay_capability": "R0",
            "finalized": True,
            "replayable": False,
            "truncated": True,
            "non_replayable_reasons": ["quota_exceeded"],
            "critical_event_drop_count": 0,
        },
        {
            "capture_bundle_version": 1,
            "state_schema_version": 1,
            "digest_schema_version": 1,
            "replay_capability": "R1",
            "finalized": False,
            "replayable": False,
            "truncated": False,
            "non_replayable_reasons": ["unfinalized"],
            "critical_event_drop_count": 0,
        },
    ):
        with pytest.raises(IllmError) as exc:
            replay_engine_r1(_MemoryBundle(bad_manifest, checkpoints, deltas, digests))
        assert exc.value.code is ErrorCode.CAPTURE_INCOMPLETE

    # Unknown breaking mutation_kind rejected with UNSUPPORTED_SCHEMA
    raw_delta = deltas[0].to_dict()
    raw_delta["mutation_kind"] = "FUTURE_UNKNOWN_MUTATION"
    with pytest.raises(IllmError) as schema_exc:
        StateDeltaV1.from_dict(raw_delta)
    assert schema_exc.value.code is ErrorCode.UNSUPPORTED_SCHEMA

    # Generic refcount/cache_refcount forbidden in CacheOwnershipV1
    with pytest.raises(IllmError) as ref_exc:
        CacheOwnershipV1.from_dict(
            {
                "request_lease_count": 0,
                "inflight_reader_writer_count": 0,
                "cache_indexed": False,
                "cache_owner": None,
                "refcount": 1,
            }
        )
    assert ref_exc.value.code is ErrorCode.CAPTURE_CORRUPT

    # valid_tokens on physical PageControlStateV1 forbidden
    raw_page = cp0.state.allocator.pages[0].to_dict()
    raw_page["valid_tokens"] = 4
    with pytest.raises(IllmError) as vt_exc:
        PageControlStateV1.from_dict(raw_page)
    assert vt_exc.value.code is ErrorCode.CAPTURE_CORRUPT


@pytest.mark.property
def test_cross_process_digest_determinism_across_hash_seeds() -> None:
    snippet = (
        "from illm.canonical import sha256_json\n"
        "from illm.replay.state_v1 import (\n"
        "    AllocatorControlStateV1, EngineControlStateV1, PageControlStateV1,\n"
        "    PrefixExtentControlStateV1, PrefixIndexControlStateV1, RequestControlStateV1,\n"
        "    RequestQueuesV1, compute_state_digest, derive_extent_ownership,\n"
        ")\n"
        "d0 = sha256_json({'seed': 0})\n"
        "pages = {\n"
        "    2: PageControlStateV1(page_id=2, state='ALLOCATED', allocation_epoch=1, request_leases={'r2': 'l2'}, cache_indexed=True, cache_owner='extent:e1'),\n"
        "    0: PageControlStateV1(page_id=0, state='FREE', allocation_epoch=0),\n"
        "    1: PageControlStateV1(page_id=1, state='ALLOCATED', allocation_epoch=0, request_leases={'r2': 'l2', 'r1': 'priv:r1'}, cache_indexed=True, cache_owner='extent:e1'),\n"
        "}\n"
        "ext = PrefixExtentControlStateV1(\n"
        "    extent_id='e1', opaque_path_id='p1', parent_extent_id=None,\n"
        "    edge_key_digest=d0, token_count=8, page_ids=(1, 2),\n"
        "    opaque_namespace='ns', lru_seq=3, is_leaf=True,\n"
        "    ownership=derive_extent_ownership('e1', (1, 2), pages),\n"
        ")\n"
        "reqs = {\n"
        "    'r2': RequestControlStateV1(request_id='r2', enqueue_seq_no=1, state='DECODING', prompt_tokens=8, max_new_tokens=4, page_table=(1, 2)),\n"
        "    'r1': RequestControlStateV1(request_id='r1', enqueue_seq_no=0, state='FINISHED', prompt_tokens=4, max_new_tokens=2, terminal_outcome='FINISHED'),\n"
        "}\n"
        "st = EngineControlStateV1(\n"
        "    policy={'b': 2, 'a': 1}, memory_plan_digest=d0, layout_digest=d0,\n"
        "    kv_mode='paged', page_size_tokens=4, max_kv_pages=3,\n"
        "    queues=RequestQueuesV1(waiting=(), preempted=(), active=('r2',), completed=('r1',)),\n"
        "    requests=reqs, current_step_batch=None,\n"
        "    allocator=AllocatorControlStateV1(allocator_instance_id='a1', pages=pages),\n"
        "    prefix_index=PrefixIndexControlStateV1(mode='radix', index_version=1, extents={'e1': ext}),\n"
        ")\n"
        "print(compute_state_digest(st))\n"
    )
    digests: set[str] = set()
    for seed in ("0", "42", "999999"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        proc = subprocess.run(
            [sys.executable, "-c", snippet],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        digests.add(proc.stdout.strip())
    assert len(digests) == 1
    assert len(next(iter(digests))) == 64


def test_compute_state_diff_path_and_first_state_divergence_path() -> None:
    s1 = _make_initial_state(num_pages=2, mode="radix")
    s2 = replace(s1, step_id=3)
    assert first_state_divergence_path(s1, s2) == "step_id"
    assert compute_state_diff_path(s1.canonical_dict(), s1.canonical_dict()) is None
