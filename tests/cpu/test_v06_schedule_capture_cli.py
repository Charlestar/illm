"""CPU unit and CLI tests for V0.6 R0 schedule events, capture bundle, workload runner, and inspect schedule."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from illm.capture.schedule import (
    ScheduleCaptureBundle,
    ScheduleCaptureSession,
)
from illm.domain.batched_events import (
    BatchedEvent,
    BatchedEventKind as BK,
    REQUIRED_PAYLOAD_FIELDS_V03,
    validate_no_forbidden_v06_keys,
)
from illm.domain.errors import ErrorCode, IllmError


ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN_PREFIX_STRINGS = (
    "prefix_hit",
    "prefix_index",
    "prefix_reuse",
    "cache_owner",
    "cache_eviction",
    "eviction_reason",
    "k_cache",
    "v_cache",
)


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
        "attention_plan_v2": {
            "schema_version": 2,
            "backend": "mixed_reference_v1",
            "num_rows": 1,
            "row_types": ["prefill"],
            "request_ids": ["req-0"],
            "query_lengths": [4],
            "context_lengths": [0],
            "sequence_lengths": [4],
            "query_indptr": [0, 4],
            "total_valid_query_tokens": 4,
            "padded_query_tokens": 4,
            "positions": [0, 1, 2, 3],
            "valid_token_mask": [True, True, True, True],
            "page_size_tokens": 4,
            "block_tables": [[{"allocator_instance_id": "alloc-1", "page_id": 0, "allocation_epoch": 0}]],
            "expected_table_versions": [1],
            "expected_request_generations": [0],
            "write_positions": [[0, 1, 2, 3]],
            "write_slots": [
                [
                    {
                        "token_position": idx,
                        "handle": {"allocator_instance_id": "alloc-1", "page_id": 0, "allocation_epoch": 0},
                        "slot_in_page": idx,
                    }
                    for idx in range(4)
                ]
            ],
        },
        "rolled_back": False,
        "rollback_reason": None,
    }


def _populate_valid_session(cap_dir: Path) -> ScheduleCaptureSession:
    session = ScheduleCaptureSession(
        path=cap_dir,
        identity={"model_spec_id": "b" * 64},
        chunk_policy={
            "prefill_mode": "chunked",
            "chunk_size_tokens": 4,
            "decode_reservation_policy": "one_token_per_eligible_decode_v1",
        },
    )
    cfg_digest = "c" * 64
    plan_digest = "a" * 64
    session.record_events(
        [
            _ev(
                0,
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
                1,
                BK.SCHEDULER_DECODE_BUDGET_RESERVED,
                {
                    "step_id": 0,
                    "policy": "one_token_per_eligible_decode_v1",
                    "reserved_request_ids": [],
                    "reserved_tokens": 0,
                    "deferred_request_ids": [],
                    "config_digest": cfg_digest,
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
                BK.ATTENTION_PLAN_V2_BUILT,
                {
                    "step_id": 0,
                    "group_id": "step-0-mixed",
                    "backend": "mixed_reference_v1",
                    "num_rows": 1,
                    "row_types": ["prefill"],
                    "query_lengths": [4],
                    "context_lengths": [0],
                    "sequence_lengths": [4],
                    "query_indptr": [0, 4],
                    "positions_digest": "d" * 64,
                    "block_tables_digest": "e" * 64,
                    "write_slots_digest": "f" * 64,
                    "valid_mask_digest": "0" * 64,
                    "total_valid_query_tokens": 4,
                    "padded_query_tokens": 4,
                    "plan_digest": plan_digest,
                },
            ),
            _ev(
                4,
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
        ]
    )
    session.record_plan(_sample_plan_record(0))
    session.record_request_summary(
        "req-0",
        {"request_id": "req-0", "committed_context_tokens": 4, "prefill_chunks": 1, "recompute_chunks": 0},
    )
    return session


def test_v06_batched_event_kinds_and_forbidden_keys() -> None:
    assert set(REQUIRED_PAYLOAD_FIELDS_V03) == set(BK)
    v06_kinds = (
        BK.SCHEDULER_DECODE_BUDGET_RESERVED,
        BK.SCHEDULER_PREFILL_CHUNK_PLANNED,
        BK.SCHEDULER_CHUNK_DEFERRED,
        BK.SCHEDULER_CHUNK_COMMITTED,
        BK.SCHEDULER_CHUNK_ABORTED,
        BK.ATTENTION_PLAN_V2_BUILT,
    )
    assert [int(k) for k in v06_kinds] == [3205, 3206, 3207, 3208, 3209, 3210]
    assert all(k.replay_critical is True for k in v06_kinds)

    for forbidden_key in ("prefix_hit", "cache_owner", "eviction", "k_cache", "kv_tensors"):
        with pytest.raises(IllmError) as exc:
            validate_no_forbidden_v06_keys({forbidden_key: 1})
        assert exc.value.code is ErrorCode.CAPTURE_CORRUPT


def test_schedule_capture_bundle_roundtrip_and_fail_closed_corruption(tmp_path: Path) -> None:
    cap_dir = tmp_path / "valid-sched-cap"
    session = _populate_valid_session(cap_dir)
    assert (cap_dir / "INCOMPLETE").is_file()
    manifest = session.finalize()
    assert manifest["capabilities"] == ["R0"]
    assert manifest["prefix_capability_absent"] is True
    assert (cap_dir / "COMPLETE").is_file() and not (cap_dir / "INCOMPLETE").exists()

    bundle = ScheduleCaptureBundle.open(cap_dir)
    report = bundle.inspection_report(show_token_budget=True, show_attention_plan=True)
    assert report["capability"] == "R0"
    assert report["prefix_capability_absent"] is True
    assert report["step_count"] == 1
    assert report["steps"][0]["token_budget"]["prefill_tokens_used"] == 4
    assert report["steps"][0]["attention_plan"]["query_indptr"] == [0, 4]
    assert "pareto_frontier_interpolation" in report["evidence_boundaries"]["estimated"]

    # 1. Tampering with events.jsonl fails checksum verification
    tampered_dir = tmp_path / "tampered-cap"
    _populate_valid_session(tampered_dir).finalize()
    ev_file = tampered_dir / "events.jsonl"
    ev_file.write_text(ev_file.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(IllmError) as err_tamper:
        ScheduleCaptureBundle.open(tampered_dir)
    assert err_tamper.value.code is ErrorCode.CAPTURE_CORRUPT

    # 2. Incomplete capture (marked incomplete or missing COMPLETE) fails closed with CAPTURE_INCOMPLETE
    inc_dir = tmp_path / "incomplete-cap"
    inc_session = _populate_valid_session(inc_dir)
    inc_session.mark_incomplete("CRITICAL_EVENT_DROPPED", critical_event_drop_count=1)
    with pytest.raises(IllmError) as err_inc:
        ScheduleCaptureBundle.open(inc_dir)
    assert err_inc.value.code is ErrorCode.CAPTURE_INCOMPLETE

    # 3. Unresolved planned chunk fails finalize()
    unres_dir = tmp_path / "unresolved-cap"
    unres = ScheduleCaptureSession(
        path=unres_dir,
        identity={"model_spec_id": "b" * 64},
        chunk_policy={"prefill_mode": "chunked", "chunk_size_tokens": 4},
    )
    unres.record_event(
        _ev(
            0,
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
                "config_digest": "c" * 64,
                "plan_digest": "a" * 64,
            },
        )
    )
    with pytest.raises(IllmError) as err_unres:
        unres.finalize()
    assert err_unres.value.code is ErrorCode.CAPTURE_INCOMPLETE

    # 4. Forbidden prefix key inside manifest fails closed on open()
    prefix_dir = tmp_path / "prefix-leak-cap"
    _populate_valid_session(prefix_dir).finalize()
    raw_manifest = json.loads((prefix_dir / "capture-manifest.json").read_text(encoding="utf-8"))
    raw_manifest["prefix_hit"] = 1
    (prefix_dir / "capture-manifest.json").write_text(json.dumps(raw_manifest), encoding="utf-8")
    with pytest.raises(IllmError) as err_prefix:
        ScheduleCaptureBundle.open(prefix_dir)
    assert err_prefix.value.code is ErrorCode.CAPTURE_CORRUPT

    # 5. Missing critical event (dropped ATTENTION_PLAN_V2_BUILT) fails finalize()
    drop_dir = tmp_path / "drop-attn-cap"
    drop_sess = ScheduleCaptureSession(
        path=drop_dir,
        identity={"model_spec_id": "b" * 64},
        chunk_policy={"prefill_mode": "chunked", "chunk_size_tokens": 4},
    )
    for ev in bundle.events:
        if ev.kind is not BK.ATTENTION_PLAN_V2_BUILT:
            drop_sess.record_event(ev)
    drop_sess.record_plan(_sample_plan_record(0))
    with pytest.raises(IllmError) as err_drop:
        drop_sess.finalize()
    assert err_drop.value.code is ErrorCode.CAPTURE_INCOMPLETE


def test_real_cli_workload_run_and_inspect_schedule(tmp_path: Path) -> None:
    capture_dir = tmp_path / "mixed-prefill-capture"
    demo_workload = ROOT / "fixtures" / "workloads" / "v06-mixed-prefill-demo.json"
    assert demo_workload.is_file()

    run_proc = _run_real_cli(
        "workload",
        "run",
        str(demo_workload),
        "--prefill",
        "chunked",
        "--chunk-size-tokens",
        "8",
        "--capture",
        str(capture_dir),
    )
    assert run_proc.returncode == 0, run_proc.stderr
    run_summary = json.loads(run_proc.stdout)
    assert run_summary["workload_id"] == "v06-mixed-prefill-demo-v1"
    assert run_summary["prefill_mode"] == "chunked"
    assert run_summary["chunk_size_tokens"] == 8
    assert run_summary["request_count"] == 4
    assert all(item["outcome"] == "FINISHED" for item in run_summary["results"])
    assert all(val == 0 for val in run_summary["resource_status"].values())
    assert run_summary["paged_status"]["allocated_pages"] == 0
    assert run_summary["paged_status"]["free_pages"] == run_summary["paged_status"]["num_pages"]
    assert (capture_dir / "COMPLETE").is_file() and not (capture_dir / "INCOMPLETE").exists()

    inspect_proc = _run_real_cli(
        "inspect",
        "schedule",
        str(capture_dir),
        "--show-token-budget",
        "--show-attention-plan",
    )
    assert inspect_proc.returncode == 0, inspect_proc.stderr
    report = json.loads(inspect_proc.stdout)
    assert report["capability"] == "R0"
    assert report["prefix_capability_absent"] is True
    assert report["step_count"] >= 3
    assert report["chunk_policy"]["prefill_mode"] == "chunked"
    assert report["chunk_policy"]["chunk_size_tokens"] == 8
    assert "prefill-long-c" in report["request_progress"]
    long_c = report["request_progress"]["prefill-long-c"]
    assert len(long_c["chunks"]) == 3  # 20 tokens at chunk_size 8 -> [0,8), [8,16), [16,20)
    assert [(c["start_token"], c["end_token"]) for c in long_c["chunks"]] == [(0, 8), (8, 16), (16, 20)]

    # Verify steps expose token budget, decode reservation, and AttentionPlanV2 fields
    mixed_steps = [s for s in report["steps"] if s.get("attention_plan") is not None]
    assert mixed_steps
    for step in mixed_steps:
        assert "token_budget" in step
        assert "decode_reservation" in step["token_budget"]
        attn = step["attention_plan"]
        assert attn["schema_version"] == 2
        for field in (
            "row_types",
            "query_lengths",
            "context_lengths",
            "sequence_lengths",
            "query_indptr",
            "positions",
            "block_tables",
            "write_slots",
            "valid_token_mask",
        ):
            assert field in attn

    assert "recorded" in report["evidence_boundaries"]
    assert "estimated" in report["evidence_boundaries"]
    # Validate no forbidden prefix/eviction/KV-tensor fields anywhere in report except the explicit
    # evidence_boundaries.unsupported documentation list.
    validate_no_forbidden_v06_keys(report)
    report_without_unsupported = {
        k: ({uk: uv for uk, uv in v.items() if uk != "unsupported"} if k == "evidence_boundaries" else v)
        for k, v in report.items()
    }
    serialized = json.dumps(report_without_unsupported, sort_keys=True).lower()
    for term in FORBIDDEN_PREFIX_STRINGS:
        assert term not in serialized

    # Corrupted capture fails closed via CLI inspect schedule
    (capture_dir / "plans.jsonl").write_text("{corrupt\n", encoding="utf-8")
    bad_inspect = _run_real_cli("inspect", "schedule", str(capture_dir))
    assert bad_inspect.returncode != 0
    err_payload = json.loads(bad_inspect.stderr)
    assert err_payload["code"] == "CAPTURE_CORRUPT"


def test_real_cli_run_chunked_flag_and_invalid_args_fail_closed(tmp_path: Path) -> None:
    proc = _run_real_cli(
        "run",
        "--model",
        "fixture:tiny-decoder",
        "--input-token-ids",
        "[1,10,11,12,13,14,15,16,17,18]",
        "--max-new-tokens",
        "3",
        "--seed",
        "7",
        "--kv-mode",
        "paged",
        "--batching-mode",
        "continuous_sync",
        "--prefill",
        "chunked",
        "--chunk-size-tokens",
        "4",
        "--page-size-tokens",
        "4",
        "--max-kv-pages",
        "8",
        "--max-step-tokens",
        "12",
        "--max-prefill-tokens-per-step",
        "8",
    )
    assert proc.returncode == 0, proc.stderr
    res = json.loads(proc.stdout)
    assert res["outcome"] == "FINISHED"
    assert res["timings"]["prefill_mode"] == "chunked"
    assert res["timings"]["chunk_size_tokens"] == 4
    assert res["timings"]["prefill_chunks"] == 3
    assert res["resource_status"]["kv_write_leases"] == 0
    assert res["resource_status"]["kv_reserved_bytes"] == 0
    assert res["resource_status"]["kv_valid_tokens"] == 0

    bad_chunk = _run_real_cli(
        "run",
        "--model",
        "fixture:tiny-decoder",
        "--prompt",
        "hi",
        "--chunk-size-tokens",
        "0",
    )
    assert bad_chunk.returncode != 0
    assert json.loads(bad_chunk.stderr)["code"] == "INVALID_ARGUMENT"

    missing_wl = _run_real_cli("workload", "run", str(tmp_path / "does-not-exist.json"))
    assert missing_wl.returncode != 0
    assert json.loads(missing_wl.stderr)["code"] == "INVALID_ARGUMENT"
