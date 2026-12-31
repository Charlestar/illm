"""CPU unit and CLI tests for V0.7 R0 KV/prefix events, capture bundle, inspection, and CLI flags."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterator

import pytest

from illm.api import streaming_cli
from illm.capture.schedule import (
    MANIFEST_FIELDS,
    MANIFEST_FIELDS_V07,
    ScheduleCaptureBundle,
    ScheduleCaptureSession,
    build_kv_inspection_report,
)
from illm.domain.batched_events import (
    BatchedEvent,
    BatchedEventKind as BK,
    REQUIRED_PAYLOAD_FIELDS_V03,
    validate_no_forbidden_v06_keys,
    validate_no_forbidden_v07_keys,
)
from illm.domain.errors import ErrorCode, IllmError


ROOT = Path(__file__).resolve().parents[2]


def _ev(
    seq_no: int,
    kind: BK,
    payload: dict[str, Any],
    *,
    monotonic_ns: int | None = None,
) -> BatchedEvent:
    return BatchedEvent(
        producer="batched-engine",
        producer_seq_no=seq_no,
        monotonic_ns=(1000 + seq_no) if monotonic_ns is None else monotonic_ns,
        kind=kind,
        payload=payload,
    )


def _own(
    *,
    leases: int = 0,
    inflight: int = 0,
    indexed: bool = True,
    owner: str | None = "extent:ext-1",
) -> dict[str, Any]:
    return {
        "request_lease_count": leases,
        "inflight_reader_writer_count": inflight,
        "cache_indexed": indexed,
        "cache_owner": owner,
    }


def _handle(page_id: int = 0, epoch: int = 0) -> dict[str, Any]:
    return {
        "allocator_instance_id": "alloc-1",
        "page_id": page_id,
        "allocation_epoch": epoch,
    }


def _run_real_cli(*arguments: str) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment.update(
        PYTHONIOENCODING="utf-8",
        PYTHONPATH=str(ROOT / "src"),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    return subprocess.run(
        [sys.executable, "-m", "illm", *arguments],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=90,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    streaming_cli.add_streaming_commands(parser.add_subparsers(dest="command", required=True))
    return parser


def _sample_plan_record(step_id: int = 0) -> dict[str, Any]:
    return {
        "step_id": step_id,
        "snapshot_version": step_id + 1,
        "policy": "fcfs_aging_v1",
        "prefill_mode": "chunked",
        "plan_digest": "a" * 64,
        "budget_tokens_used": 4,
        "prefill_tokens_used": 4,
        "active_sequences_planned": 1,
        "decisions": [
            {
                "request_id": "req-0",
                "selected": True,
                "group_kind": "mixed",
                "reason": "SELECTED_PREFILL_CHUNK",
                "compute_tokens": 4,
            }
        ],
        "mixed_rows": [
            {
                "request_id": "req-0",
                "row_type": "prefill",
                "start_token": 0,
                "query_len": 4,
                "end_token": 4,
                "total_prefill_tokens": 8,
                "is_final_chunk": False,
                "is_recompute": False,
                "expected_request_generation": 0,
                "expected_table_version": 0,
            }
        ],
        "decode_reservation": {
            "policy": "one_token_per_eligible_decode_v1",
            "reserved_request_ids": [],
            "reserved_tokens": 0,
            "deferred_request_ids": [],
            "defer_reasons": [],
        },
        "chunk_policy": {
            "prefill_mode": "chunked",
            "chunk_size_tokens": 4,
            "decode_reservation_policy": "one_token_per_eligible_decode_v1",
        },
        "attention_plan_v2": None,
        "rolled_back": False,
        "rollback_reason": None,
    }


def _v07_policy() -> dict[str, Any]:
    return {
        "prefix_index_mode": "radix",
        "prefix_cache_eviction": "lru_leaf_v1",
        "prefix_cache_max_pages": 4,
        "prefix_tiebreak": "prefix_tiebreak_v1",
    }


def _populate_valid_v07_session(cap_dir: Path) -> ScheduleCaptureSession:
    session = ScheduleCaptureSession(
        path=cap_dir,
        identity={"model_spec_id": "b" * 64},
        chunk_policy={
            "prefill_mode": "chunked",
            "chunk_size_tokens": 4,
            "decode_reservation_policy": "one_token_per_eligible_decode_v1",
        },
        prefix_capability_absent=False,
        prefix_cache_policy=_v07_policy(),
    )
    cfg_digest = "c" * 64
    plan_digest = "a" * 64
    handles = [_handle(0, 0)]
    session.record_events(
        [
            _ev(
                0,
                BK.KV_PREFIX_LOOKUP,
                {
                    "request_id": "req-0",
                    "matched_prefix_tokens": 0,
                    "reused_prefix_tokens": 0,
                    "forced_recompute_tokens": 0,
                    "locally_computed_prompt_tokens": 8,
                    "prefix_key_digest": "1" * 64,
                    "index_version": 0,
                    "opaque_namespace": "ns:abcd1234",
                    "opaque_path_ids": [],
                    "extent_ids": [],
                    "duration_ns": 1500,
                },
            ),
            _ev(
                1,
                BK.SCHEDULER_STEP,
                {
                    "step_id": 0,
                    "snapshot_version": 1,
                    "policy": "fcfs_aging_v1",
                    "plan_digest": plan_digest,
                    "budget_tokens_used": 4,
                },
            ),
            _ev(
                2,
                BK.SCHEDULER_PREFILL_CHUNK_PLANNED,
                {
                    "step_id": 0,
                    "request_id": "req-0",
                    "row_type": "prefill",
                    "start_token": 0,
                    "end_token": 4,
                    "cursor_before": 0,
                    "cursor_after": 4,
                    "planned_tokens": 4,
                    "is_final_chunk": False,
                    "reason": "SELECTED_PREFILL_CHUNK",
                    "config_digest": cfg_digest,
                    "plan_digest": plan_digest,
                },
            ),
            _ev(
                3,
                BK.SCHEDULER_CHUNK_COMMITTED,
                {
                    "step_id": 0,
                    "request_id": "req-0",
                    "row_type": "prefill",
                    "start_token": 0,
                    "end_token": 4,
                    "cursor_before": 0,
                    "cursor_after": 4,
                    "committed_tokens": 4,
                    "is_final_chunk": False,
                    "reason": "CHUNK_COMMITTED",
                    "config_digest": cfg_digest,
                    "plan_digest": plan_digest,
                },
            ),
            _ev(
                4,
                BK.KV_PREFIX_INSERTED,
                {
                    "transaction_id": "tx-ins-1",
                    "extent_id": "ext-1",
                    "opaque_path_id": "path-1",
                    "prefix_key_digest": "1" * 64,
                    "opaque_namespace": "ns:abcd1234",
                    "page_count": 1,
                    "expected_index_version": 0,
                    "actual_index_version": 1,
                    "handles": handles,
                    "ownership_before": _own(leases=1, inflight=0, indexed=False, owner=None),
                    "ownership_after": _own(leases=1, inflight=0, indexed=True, owner="extent:ext-1"),
                },
            ),
            _ev(
                5,
                BK.KV_PREFIX_LOOKUP,
                {
                    "request_id": "req-1",
                    "matched_prefix_tokens": 4,
                    "reused_prefix_tokens": 4,
                    "forced_recompute_tokens": 0,
                    "locally_computed_prompt_tokens": 4,
                    "prefix_key_digest": "2" * 64,
                    "index_version": 1,
                    "opaque_namespace": "ns:abcd1234",
                    "opaque_path_ids": ["path-1"],
                    "extent_ids": ["ext-1"],
                    "duration_ns": 900,
                },
            ),
            _ev(
                6,
                BK.KV_REQUEST_LEASE_ACQUIRED,
                {
                    "transaction_id": "tx-acq-1",
                    "request_id": "req-1",
                    "request_lease_id": "lease-req-1",
                    "extent_id": "ext-1",
                    "expected_index_version": 1,
                    "actual_index_version": 1,
                    "handles": handles,
                    "ownership_before": _own(leases=0, inflight=0, indexed=True, owner="extent:ext-1"),
                    "ownership_after": _own(leases=1, inflight=0, indexed=True, owner="extent:ext-1"),
                },
            ),
            _ev(
                7,
                BK.KV_INFLIGHT_ACCESS_STARTED,
                {
                    "transaction_id": "tx-inf-1",
                    "ticket_id": "ticket-1",
                    "access_kind": "read",
                    "extent_id": "ext-1",
                    "expected_index_version": 1,
                    "actual_index_version": 1,
                    "handles": handles,
                    "ownership_before": _own(leases=1, inflight=0, indexed=True, owner="extent:ext-1"),
                    "ownership_after": _own(leases=1, inflight=1, indexed=True, owner="extent:ext-1"),
                },
            ),
            _ev(
                8,
                BK.KV_INFLIGHT_ACCESS_FINISHED,
                {
                    "transaction_id": "tx-inf-1",
                    "ticket_id": "ticket-1",
                    "access_kind": "read",
                    "extent_id": "ext-1",
                    "fence_completed": True,
                    "expected_index_version": 1,
                    "actual_index_version": 1,
                    "handles": handles,
                    "ownership_before": _own(leases=1, inflight=1, indexed=True, owner="extent:ext-1"),
                    "ownership_after": _own(leases=1, inflight=0, indexed=True, owner="extent:ext-1"),
                },
            ),
            _ev(
                9,
                BK.KV_REQUEST_LEASE_RELEASED,
                {
                    "transaction_id": "tx-rel-1",
                    "request_id": "req-1",
                    "request_lease_id": "lease-req-1",
                    "extent_id": "ext-1",
                    "expected_index_version": 1,
                    "actual_index_version": 1,
                    "handles": handles,
                    "ownership_before": _own(leases=1, inflight=0, indexed=True, owner="extent:ext-1"),
                    "ownership_after": _own(leases=0, inflight=0, indexed=True, owner="extent:ext-1"),
                },
            ),
            _ev(
                10,
                BK.KV_SNAPSHOT,
                {
                    "step_id": 0,
                    "index_version": 1,
                    "free_pages": 7,
                    "allocated_pages": 1,
                    "pending_free_pages": 0,
                    "cached_pages": 1,
                    "extents": [
                        {
                            "extent_id": "ext-1",
                            "opaque_path_id": "path-1",
                            "opaque_namespace": "ns:abcd1234",
                            "handles": handles,
                            "lru_seq": 2,
                            "ownership": _own(leases=0, inflight=0, indexed=True, owner="extent:ext-1"),
                        }
                    ],
                },
            ),
            _ev(
                11,
                BK.KV_INDEX_ENTRY_REMOVED,
                {
                    "transaction_id": "tx-evict-1",
                    "extent_id": "ext-1",
                    "opaque_path_id": "path-1",
                    "eviction_reason": "lru_leaf_v1",
                    "lru_seq": 2,
                    "expected_index_version": 1,
                    "actual_index_version": 2,
                    "handles": handles,
                    "ownership_before": _own(leases=0, inflight=0, indexed=True, owner="extent:ext-1"),
                    "ownership_after": _own(leases=0, inflight=0, indexed=False, owner="extent:ext-1"),
                },
            ),
            _ev(
                12,
                BK.KV_CACHE_OWNER_CLEARED,
                {
                    "transaction_id": "tx-evict-1",
                    "extent_id": "ext-1",
                    "previous_cache_owner": "extent:ext-1",
                    "expected_index_version": 2,
                    "actual_index_version": 2,
                    "handles": handles,
                    "ownership_before": _own(leases=0, inflight=0, indexed=False, owner="extent:ext-1"),
                    "ownership_after": _own(leases=0, inflight=0, indexed=False, owner=None),
                },
            ),
            _ev(
                13,
                BK.KV_PAGE_EVICTED,
                {
                    "transaction_id": "tx-evict-1",
                    "extent_id": "ext-1",
                    "old_epochs": [0],
                    "new_epochs": [1],
                    "fence_completed": True,
                    "expected_index_version": 2,
                    "actual_index_version": 2,
                    "handles": [_handle(0, 1)],
                    "ownership_before": _own(leases=0, inflight=0, indexed=False, owner=None),
                    "ownership_after": _own(leases=0, inflight=0, indexed=False, owner=None),
                },
            ),
        ]
    )
    session.record_plan(_sample_plan_record(0))
    session.record_request_summary(
        "req-0",
        {
            "request_id": "req-0",
            "total_prefill_tokens": 8,
            "matched_prefix_tokens": 0,
            "reused_prefix_tokens": 0,
            "forced_recompute_tokens": 0,
            "locally_computed_prompt_tokens": 8,
        },
    )
    session.record_request_summary(
        "req-1",
        {
            "request_id": "req-1",
            "total_prefill_tokens": 8,
            "matched_prefix_tokens": 4,
            "reused_prefix_tokens": 4,
            "forced_recompute_tokens": 0,
            "locally_computed_prompt_tokens": 4,
        },
    )
    return session


def test_v07_batched_event_kinds_roundtrip_and_catalog() -> None:
    assert set(REQUIRED_PAYLOAD_FIELDS_V03) == set(BK)
    v07_kinds = (
        BK.KV_PREFIX_LOOKUP,
        BK.KV_REQUEST_LEASE_ACQUIRED,
        BK.KV_REQUEST_LEASE_RELEASED,
        BK.KV_INFLIGHT_ACCESS_STARTED,
        BK.KV_INFLIGHT_ACCESS_FINISHED,
        BK.KV_PREFIX_INSERTED,
        BK.KV_INDEX_ENTRY_REMOVED,
        BK.KV_CACHE_OWNER_CLEARED,
        BK.KV_PAGE_EVICTED,
        BK.KV_SNAPSHOT,
    )
    assert [int(k) for k in v07_kinds] == list(range(3310, 3320))
    assert all(k.replay_critical is True for k in v07_kinds)

    # Roundtrip all V0.7 events from a valid session
    tmp_events = [
        _ev(
            0,
            BK.KV_PREFIX_LOOKUP,
            {
                "request_id": "req-0",
                "matched_prefix_tokens": 4,
                "reused_prefix_tokens": 0,
                "forced_recompute_tokens": 4,
                "locally_computed_prompt_tokens": 4,
                "prefix_key_digest": "1" * 64,
                "index_version": 1,
                "opaque_namespace": "ns:1",
                "opaque_path_ids": ["path-1"],
                "extent_ids": ["ext-1"],
                "duration_ns": 500,
            },
        ),
        _ev(
            1,
            BK.KV_PAGE_EVICTED,
            {
                "transaction_id": "tx-1",
                "extent_id": "ext-1",
                "old_epochs": [2],
                "new_epochs": [3],
                "fence_completed": True,
                "expected_index_version": 4,
                "actual_index_version": 4,
                "handles": [_handle(0, 3)],
                "ownership_before": _own(leases=0, inflight=0, indexed=False, owner=None),
                "ownership_after": _own(leases=0, inflight=0, indexed=False, owner=None),
            },
        ),
    ]
    for ev in tmp_events:
        decoded = BatchedEvent.from_dict(json.loads(ev.to_json_line()))
        assert decoded.kind is ev.kind
        assert decoded.to_dict() == ev.to_dict()


def test_v07_forbidden_keys_ownership_and_epoch_validation() -> None:
    # V0.6 forbidden keys remain untouched for V0.6
    for key in ("prefix_hit", "cache_owner", "eviction_reason", "k_cache"):
        with pytest.raises(IllmError) as exc:
            validate_no_forbidden_v06_keys({key: 1})
        assert exc.value.code is ErrorCode.CAPTURE_CORRUPT

    # V0.7 allows V0.7 metadata keys like cache_owner / eviction_reason
    validate_no_forbidden_v07_keys(
        {"cache_owner": "extent:ext-1", "eviction_reason": "lru_leaf_v1", "prefix_key_digest": "a" * 64}
    )

    # V0.7 forbids raw tokens, generic refcount aliases, and KV tensors
    for forbidden in (
        "token_ids",
        "input_token_ids",
        "prompt_tokens_list",
        "raw_tokens",
        "refcount",
        "cache_refcount",
        "kv_tensors",
        "k_tensor",
        "v_tensor",
        "key_tensor",
        "value_tensor",
        "key_cache",
        "value_cache",
        "k_cache",
        "v_cache",
        "kv_data",
        "hidden_states",
    ):
        with pytest.raises(IllmError) as exc:
            validate_no_forbidden_v07_keys({forbidden: 1})
        assert exc.value.code is ErrorCode.CAPTURE_CORRUPT

    # Reject refcount inside ownership_before/ownership_after
    with pytest.raises(IllmError) as err_ref:
        _ev(
            0,
            BK.KV_REQUEST_LEASE_ACQUIRED,
            {
                "transaction_id": "tx-1",
                "request_id": "req-1",
                "request_lease_id": "lease-1",
                "extent_id": "ext-1",
                "expected_index_version": 0,
                "actual_index_version": 0,
                "handles": [_handle()],
                "ownership_before": {"refcount": 0},
                "ownership_after": _own(leases=1),
            },
        )
    assert err_ref.value.code is ErrorCode.CAPTURE_CORRUPT

    # Reject missing/extra fields in four-field ownership
    with pytest.raises(IllmError) as err_fields:
        _ev(
            0,
            BK.KV_REQUEST_LEASE_RELEASED,
            {
                "transaction_id": "tx-1",
                "request_id": "req-1",
                "request_lease_id": "lease-1",
                "extent_id": "ext-1",
                "expected_index_version": 0,
                "actual_index_version": 0,
                "handles": [_handle()],
                "ownership_before": _own(leases=1),
                "ownership_after": {"request_lease_count": 0, "inflight_reader_writer_count": 0},
            },
        )
    assert err_fields.value.code is ErrorCode.CAPTURE_CORRUPT

    # Reject KV_PAGE_EVICTED without fence_completed=True or without epoch increment
    with pytest.raises(IllmError) as err_fence:
        _ev(
            0,
            BK.KV_PAGE_EVICTED,
            {
                "transaction_id": "tx-1",
                "extent_id": "ext-1",
                "old_epochs": [0],
                "new_epochs": [1],
                "fence_completed": False,
                "expected_index_version": 1,
                "actual_index_version": 1,
                "handles": [_handle(0, 1)],
                "ownership_before": _own(indexed=False, owner=None),
                "ownership_after": _own(indexed=False, owner=None),
            },
        )
    assert err_fence.value.code is ErrorCode.CAPTURE_CORRUPT

    with pytest.raises(IllmError) as err_epoch:
        _ev(
            0,
            BK.KV_PAGE_EVICTED,
            {
                "transaction_id": "tx-1",
                "extent_id": "ext-1",
                "old_epochs": [1],
                "new_epochs": [1],
                "fence_completed": True,
                "expected_index_version": 1,
                "actual_index_version": 1,
                "handles": [_handle(0, 1)],
                "ownership_before": _own(indexed=False, owner=None),
                "ownership_after": _own(indexed=False, owner=None),
            },
        )
    assert err_epoch.value.code is ErrorCode.CAPTURE_CORRUPT


def test_v07_incomplete_eviction_sequence_fails_closed(tmp_path: Path) -> None:
    handles = [_handle(0, 0)]

    # 1. KV_PAGE_EVICTED without KV_INDEX_ENTRY_REMOVED + KV_CACHE_OWNER_CLEARED fails finalize()
    s1 = ScheduleCaptureSession(
        path=tmp_path / "evict-missing-prior",
        identity={"model_spec_id": "b" * 64},
        chunk_policy={"prefill_mode": "chunked", "chunk_size_tokens": 4},
        prefix_capability_absent=False,
        prefix_cache_policy=_v07_policy(),
    )
    s1.record_event(
        _ev(
            0,
            BK.KV_PAGE_EVICTED,
            {
                "transaction_id": "tx-evict-bad",
                "extent_id": "ext-1",
                "old_epochs": [0],
                "new_epochs": [1],
                "fence_completed": True,
                "expected_index_version": 1,
                "actual_index_version": 1,
                "handles": [_handle(0, 1)],
                "ownership_before": _own(indexed=False, owner=None),
                "ownership_after": _own(indexed=False, owner=None),
            },
        )
    )
    with pytest.raises(IllmError) as err1:
        s1.finalize()
    assert err1.value.code is ErrorCode.CAPTURE_INCOMPLETE

    # 2. KV_INDEX_ENTRY_REMOVED -> KV_PAGE_EVICTED (skipping KV_CACHE_OWNER_CLEARED) fails closed
    s2 = ScheduleCaptureSession(
        path=tmp_path / "evict-skip-owner-clear",
        identity={"model_spec_id": "b" * 64},
        chunk_policy={"prefill_mode": "chunked", "chunk_size_tokens": 4},
        prefix_capability_absent=False,
        prefix_cache_policy=_v07_policy(),
    )
    s2.record_events(
        [
            _ev(
                0,
                BK.KV_INDEX_ENTRY_REMOVED,
                {
                    "transaction_id": "tx-evict-bad2",
                    "extent_id": "ext-1",
                    "opaque_path_id": "path-1",
                    "eviction_reason": "lru_leaf_v1",
                    "lru_seq": 1,
                    "expected_index_version": 0,
                    "actual_index_version": 1,
                    "handles": handles,
                    "ownership_before": _own(),
                    "ownership_after": _own(indexed=False, owner="extent:ext-1"),
                },
            ),
            _ev(
                1,
                BK.KV_PAGE_EVICTED,
                {
                    "transaction_id": "tx-evict-bad2",
                    "extent_id": "ext-1",
                    "old_epochs": [0],
                    "new_epochs": [1],
                    "fence_completed": True,
                    "expected_index_version": 1,
                    "actual_index_version": 1,
                    "handles": [_handle(0, 1)],
                    "ownership_before": _own(indexed=False, owner=None),
                    "ownership_after": _own(indexed=False, owner=None),
                },
            ),
        ]
    )
    with pytest.raises(IllmError) as err2:
        s2.finalize()
    assert err2.value.code is ErrorCode.CAPTURE_INCOMPLETE

    # 3. KV_INDEX_ENTRY_REMOVED with nonzero request_lease_count fails closed
    s3 = ScheduleCaptureSession(
        path=tmp_path / "evict-with-lease",
        identity={"model_spec_id": "b" * 64},
        chunk_policy={"prefill_mode": "chunked", "chunk_size_tokens": 4},
        prefix_capability_absent=False,
        prefix_cache_policy=_v07_policy(),
    )
    s3.record_event(
        _ev(
            0,
            BK.KV_INDEX_ENTRY_REMOVED,
            {
                "transaction_id": "tx-evict-bad3",
                "extent_id": "ext-1",
                "opaque_path_id": "path-1",
                "eviction_reason": "lru_leaf_v1",
                "lru_seq": 1,
                "expected_index_version": 0,
                "actual_index_version": 1,
                "handles": handles,
                "ownership_before": _own(leases=1),
                "ownership_after": _own(leases=1, indexed=False, owner="extent:ext-1"),
            },
        )
    )
    with pytest.raises(IllmError) as err3:
        s3.finalize()
    assert err3.value.code is ErrorCode.CAPTURE_CORRUPT


def test_v07_capture_roundtrip_tamper_and_v06_preservation(tmp_path: Path) -> None:
    # V0.6 mode rejects V0.7 policy/events
    with pytest.raises(IllmError) as err_pol:
        ScheduleCaptureSession(
            path=tmp_path / "v06-reject-policy",
            identity={"model_spec_id": "b" * 64},
            chunk_policy={"prefill_mode": "chunked"},
            prefix_capability_absent=True,
            prefix_cache_policy=_v07_policy(),
        )
    assert err_pol.value.code is ErrorCode.INVALID_ARGUMENT

    v06_sess = ScheduleCaptureSession(
        path=tmp_path / "v06-reject-event",
        identity={"model_spec_id": "b" * 64},
        chunk_policy={"prefill_mode": "chunked"},
    )
    with pytest.raises(IllmError) as err_v07_ev:
        v06_sess.record_event(
            _ev(
                0,
                BK.KV_SNAPSHOT,
                {
                    "step_id": 0,
                    "index_version": 0,
                    "free_pages": 4,
                    "allocated_pages": 0,
                    "pending_free_pages": 0,
                    "cached_pages": 0,
                    "extents": [],
                },
            )
        )
    assert err_v07_ev.value.code is ErrorCode.CAPTURE_CORRUPT

    # V0.7 capture roundtrip
    cap_dir = tmp_path / "v07-valid-cap"
    session = _populate_valid_v07_session(cap_dir)
    manifest = session.finalize()
    assert set(manifest) == MANIFEST_FIELDS_V07
    assert manifest["prefix_capability_absent"] is False
    assert manifest["prefix_cache_policy"] == _v07_policy()
    assert len(MANIFEST_FIELDS_V07 - MANIFEST_FIELDS) == 2

    bundle = ScheduleCaptureBundle.open(cap_dir)
    report = bundle.kv_inspection_report(
        show_prefix_index=True,
        show_ownership=True,
        show_evictions=True,
    )
    assert report["capability"] == "R0"
    assert report["prefix_capability_absent"] is False
    assert report["latest_index_version"] == 2
    assert report["request_prefix_summary"]["req-1"]["reused_prefix_tokens"] == 4
    assert report["prefix_index"]["extents"][0]["opaque_path_id"] == "path-1"
    assert report["ownership"]["ownership_table"]["ext-1"]["cache_owner_blocks_eviction"] is False
    assert report["evictions"]["completed_eviction_count"] == 1
    assert report["evictions"]["transactions"][0]["old_epochs"] == [0]
    assert report["evictions"]["transactions"][0]["new_epochs"] == [1]
    assert "R1_canonical_state_reducer" in report["evidence_boundaries"]["unsupported"]
    validate_no_forbidden_v07_keys(report)

    # Tampered prefix_cache_digest fails closed
    tampered_dir = tmp_path / "v07-tamper-cap"
    _populate_valid_v07_session(tampered_dir).finalize()
    raw_manifest = json.loads((tampered_dir / "capture-manifest.json").read_text(encoding="utf-8"))
    raw_manifest["prefix_cache_digest"] = "0" * 64
    (tampered_dir / "capture-manifest.json").write_text(json.dumps(raw_manifest), encoding="utf-8")
    with pytest.raises(IllmError) as err_tamper:
        ScheduleCaptureBundle.open(tampered_dir)
    assert err_tamper.value.code is ErrorCode.CAPTURE_CORRUPT

    # Tampered events.jsonl fails checksum
    tampered_ev = tmp_path / "v07-tamper-ev"
    _populate_valid_v07_session(tampered_ev).finalize()
    ev_path = tampered_ev / "events.jsonl"
    ev_path.write_text(ev_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(IllmError) as err_ev:
        ScheduleCaptureBundle.open(tampered_ev)
    assert err_ev.value.code is ErrorCode.CAPTURE_CORRUPT


def test_real_cli_inspect_kv_and_flag_filtering(tmp_path: Path) -> None:
    cap_dir = tmp_path / "v07-cli-inspect"
    _populate_valid_v07_session(cap_dir).finalize()

    proc = _run_real_cli(
        "inspect",
        "kv",
        str(cap_dir),
        "--show-prefix-index",
        "--show-ownership",
        "--show-evictions",
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["capability"] == "R0"
    assert report["prefix_capability_absent"] is False
    assert "prefix_index" in report
    assert "ownership" in report
    assert "evictions" in report
    assert report["evictions"]["completed_eviction_count"] == 1
    assert "R1_canonical_state_reducer" in report["evidence_boundaries"]["unsupported"]

    # Section filtering
    evict_only = _run_real_cli("inspect", "kv", str(cap_dir), "--show-evictions")
    assert evict_only.returncode == 0, evict_only.stderr
    evict_report = json.loads(evict_only.stdout)
    assert "evictions" in evict_report
    assert "prefix_index" not in evict_report
    assert "ownership" not in evict_report

    # Corrupted capture fails closed via CLI inspect kv
    (cap_dir / "events.jsonl").write_text("{corrupt\n", encoding="utf-8")
    bad_proc = _run_real_cli("inspect", "kv", str(cap_dir))
    assert bad_proc.returncode != 0
    assert json.loads(bad_proc.stderr)["code"] == "CAPTURE_CORRUPT"


def test_cli_run_and_workload_run_v07_flag_forwarding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured_engines: list[Any] = []

    class FakeRequest:
        def __init__(self, **values: Any) -> None:
            self.__dict__.update(values)

    class FakeResult:
        def __init__(self, request_id: str) -> None:
            self.request_id = request_id
            self.outcome = "FINISHED"
            self.finish_reason = "length"
            self.input_token_ids = (1, 2, 3, 4)
            self.output_token_ids = (5, 6)
            self.timings = {"prefix_index_mode": "radix", "reused_prefix_tokens": 0}

        def to_dict(self) -> dict[str, Any]:
            return {"request_id": self.request_id, "outcome": self.outcome}

    class FakeMeta:
        def to_dict(self) -> dict[str, Any]:
            return {"kind": "metadata"}

    class FakeToken:
        def to_dict(self) -> dict[str, Any]:
            return {"kind": "token"}

    class FakeTerm:
        def __init__(self, request_id: str) -> None:
            self.outcome = "FINISHED"
            self.error_code = None
            self.result = FakeResult(request_id)

    class FakeEngine:
        model_spec_id = "a" * 64
        device = "cpu"
        resource_status = {"kv_write_leases": 0}
        paged_status = {"allocated_pages": 0}
        prefix_cache_status = {"mode": "radix", "index_version": 1}

        def __init__(self, **values: Any) -> None:
            self.constructor = values
            captured_engines.append(self)

        def stream(self, request: Any) -> Iterator[Any]:
            yield FakeMeta()
            yield FakeTerm(request.request_id)

        def generate(self, request: Any) -> FakeResult:
            return FakeResult(request.request_id)

        def metrics(self) -> dict[str, Any]:
            return {}

        def close(self, *, timeout: float) -> None:
            return None

    monkeypatch.setattr(
        streaming_cli,
        "_streaming_api",
        lambda: (FakeEngine, FakeRequest, FakeMeta, FakeToken, FakeTerm),
    )

    # 1. illm run with V0.7 flags forwards them cleanly
    run_args = _parser().parse_args(
        [
            "run",
            "--model",
            "fixture:tiny-decoder",
            "--prompt",
            "hello",
            "--kv-mode",
            "paged",
            "--batching-mode",
            "continuous_sync",
            "--prefix-index",
            "radix",
            "--prefix-namespace",
            "tenant-x",
            "--prefix-namespace-salt",
            "salt-1",
            "--prefix-cache-max-pages",
            "4",
            "--prefix-eviction",
            "lru_leaf_v1",
            "--prefix-tiebreak",
            "on",
        ]
    )
    assert streaming_cli.dispatch(run_args) == 0
    capsys.readouterr()
    assert captured_engines[0].constructor["prefix_index_mode"] == "radix"
    assert captured_engines[0].constructor["prefix_namespace"] == "tenant-x"
    assert captured_engines[0].constructor["prefix_namespace_salt"] == "salt-1"
    assert captured_engines[0].constructor["prefix_cache_max_pages"] == 4
    assert captured_engines[0].constructor["prefix_cache_eviction"] == "lru_leaf_v1"
    assert captured_engines[0].constructor["prefix_tiebreak"] == "prefix_tiebreak_v1"

    # 2. illm workload run forwards V0.7 overrides and includes prefix_cache_status
    wl_path = tmp_path / "wl.json"
    wl_path.write_text(
        json.dumps(
            {
                "workload_id": "wl-test",
                "default_model": "fixture:tiny-decoder",
                "requests": [{"request_id": "r1", "input_token_ids": [1, 2, 3, 4], "max_new_tokens": 2}],
            }
        ),
        encoding="utf-8",
    )
    wl_args = _parser().parse_args(
        [
            "workload",
            "run",
            str(wl_path),
            "--prefix-index",
            "radix",
            "--prefix-namespace",
            "tenant-w",
            "--prefix-eviction",
            "lru_leaf_v1",
            "--prefix-cache-max-pages",
            "6",
        ]
    )
    assert streaming_cli.dispatch(wl_args) == 0
    wl_summary = json.loads(capsys.readouterr().out)
    assert captured_engines[1].constructor["prefix_index_mode"] == "radix"
    assert captured_engines[1].constructor["prefix_namespace"] == "tenant-w"
    assert captured_engines[1].constructor["prefix_cache_eviction"] == "lru_leaf_v1"
    assert captured_engines[1].constructor["prefix_cache_max_pages"] == 6
    assert wl_summary["prefix_cache_status"] == {"mode": "radix", "index_version": 1}

    # 3. Invalid --prefix-cache-max-pages fails before Engine creation
    monkeypatch.setattr(
        streaming_cli,
        "_streaming_api",
        lambda: pytest.fail("Engine must not be constructed for invalid --prefix-cache-max-pages"),
    )
    bad_run = _parser().parse_args(
        ["run", "--model", "fixture:tiny-decoder", "--prompt", "hi", "--prefix-cache-max-pages", "0"]
    )
    with pytest.raises(IllmError) as err_run:
        streaming_cli.dispatch(bad_run)
    assert err_run.value.code is ErrorCode.INVALID_ARGUMENT

    bad_wl = _parser().parse_args(
        ["workload", "run", str(wl_path), "--prefix-cache-max-pages", "0"]
    )
    with pytest.raises(IllmError) as err_wl:
        streaming_cli.dispatch(bad_wl)
    assert err_wl.value.code is ErrorCode.INVALID_ARGUMENT


def test_v07_shared_prefix_demo_fixture_structure() -> None:
    fixture_path = ROOT / "fixtures" / "workloads" / "v07-shared-prefix-demo.json"
    assert fixture_path.is_file()
    data = json.loads(fixture_path.read_text(encoding="utf-8"))
    assert data["default_model"] == "fixture:tiny-decoder"
    assert data["engine"]["kv_mode"] == "paged"
    assert data["engine"]["prefix_index_mode"] == "radix"
    assert data["engine"]["prefix_cache_eviction"] == "lru_leaf_v1"
    assert data["engine"]["page_size_tokens"] == 4
    req_ids = [r["request_id"] for r in data["requests"]]
    assert req_ids == [
        "prefix-seed-a",
        "prefix-reuse-b",
        "prefix-full-hit-c",
        "namespace-isolated-d",
        "eviction-trigger-e",
    ]
    namespaces = [r["prefix_namespace"] for r in data["requests"]]
    assert "tenant-a" in namespaces and "tenant-b" in namespaces


def test_build_kv_inspection_report_blocking_reasons() -> None:
    events = (
        _ev(
            0,
            BK.KV_PREFIX_INSERTED,
            {
                "transaction_id": "tx-ins",
                "extent_id": "ext-busy",
                "opaque_path_id": "path-busy",
                "prefix_key_digest": "3" * 64,
                "opaque_namespace": "ns:busy",
                "page_count": 1,
                "expected_index_version": 0,
                "actual_index_version": 1,
                "handles": [_handle(1, 0)],
                "ownership_before": _own(leases=1, indexed=False, owner=None),
                "ownership_after": _own(leases=1, indexed=True, owner="extent:ext-busy"),
            },
        ),
    )
    report = build_kv_inspection_report(
        events=events,
        plans=(),
        prefix_cache_policy=_v07_policy(),
        prefix_cache_digest="4" * 64,
        request_summaries={},
        prefix_capability_absent=False,
    )
    ext_entry = report["ownership"]["ownership_table"]["ext-busy"]
    assert ext_entry["eviction_eligible"] is False
    assert ext_entry["blocking_reasons"] == ["request_lease_count > 0"]
    assert ext_entry["cache_owner_blocks_eviction"] is False
