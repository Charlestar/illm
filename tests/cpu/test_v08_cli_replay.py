"""CPU unit and CLI tests for V0.8 R0/R1/query/ui replay commands and capture-profile flag forwarding."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterator

import pytest

from illm.api import streaming_cli
from illm.canonical import canonical_json_bytes, sha256_file, sha256_json
from illm.capture import (
    CaptureBundle,
    CaptureQuotaConfig,
    CaptureSession,
    EngineR1CaptureSession,
    ScheduleCaptureSession,
)
from illm.cli import main
from illm.domain.batched_events import BatchedEvent, BatchedEventKind as BK, validate_no_forbidden_v07_keys
from illm.domain.errors import EXIT_CODE, ErrorCode, IllmError
from illm.domain.state import ToyState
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


def _build_r1_bundle(root: Path) -> str:
    session = EngineR1CaptureSession(
        root=root,
        identity=_identity(),
        engine_config={"kv_mode": "paged", "page_size_tokens": 4, "max_kv_pages": 4},
        environment={"os": "Linux", "python": "3.12.3"},
        workload=[{"request_id": "req-1", "input_tokens": 4, "max_new_tokens": 1}],
        model_graph={"model_spec_id": "b" * 64, "num_layers": 2},
        output_summary={"req-1": {"terminal_outcome": "FINISHED", "output_tokens": 1}},
        checkpoint_interval_steps=1,
    )
    s0 = _initial_state()
    session.record_checkpoint(
        EngineCheckpointV1(
            at_state_seq_no=0,
            step_id=0,
            commit_timestamp_ns=10_000,
            state=s0,
            state_digest=compute_state_digest(s0),
        )
    )
    session.record_event(
        BatchedEvent(
            producer="batched-engine",
            producer_seq_no=0,
            monotonic_ns=11_000,
            kind=BK.REQUEST_ENQUEUED,
            payload={"request_id": "req-1", "input_tokens": 4, "max_new_tokens": 1, "enqueue_seq_no": 0},
        )
    )
    s1, d1 = _step_delta(
        s0,
        1,
        StateMutationKind.REQUEST_ENQUEUED,
        {"request_id": "req-1", "enqueue_seq_no": 0, "prompt_tokens": 4, "max_new_tokens": 1},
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
        ts_ns=12_000,
    )
    session.record_delta(d2, state=s2)
    session.record_event(
        BatchedEvent(
            producer="batched-engine",
            producer_seq_no=1,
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
    session.record_checkpoint(
        EngineCheckpointV1(
            at_state_seq_no=2,
            step_id=s2.step_id,
            commit_timestamp_ns=d2.commit_timestamp_ns,
            state=s2,
            state_digest=compute_state_digest(s2),
        )
    )

    s3, d3 = _step_delta(
        s2,
        3,
        StateMutationKind.KV_PAGES_RESERVED,
        {"request_id": "req-1", "page_ids": [0]},
        ts_ns=13_000,
    )
    session.record_delta(d3, state=s3)

    s4, d4 = _step_delta(
        s3,
        4,
        StateMutationKind.KV_PAGES_COMMITTED,
        {"request_id": "req-1", "page_ids": [0], "kv_valid_tokens": 4},
        ts_ns=14_000,
    )
    session.record_delta(d4, state=s4)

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
        ts_ns=15_000,
    )
    session.record_delta(d5, state=s5)

    s6, d6 = _step_delta(
        s5,
        6,
        StateMutationKind.REQUEST_TERMINAL_READY,
        {"request_id": "req-1", "terminal_outcome": "FINISHED", "finish_reason": "stop"},
        ts_ns=16_000,
    )
    session.record_delta(d6, state=s6)

    s7, d7 = _step_delta(
        s6,
        7,
        StateMutationKind.SCHEDULER_STEP_COMMITTED,
        {"step_id": 0, "next_step_id": 1},
        ts_ns=17_000,
    )
    session.record_delta(d7, state=s7)
    manifest = session.finalize()
    return str(manifest["final_state_digest"])


def _build_schedule_r0_bundle(root: Path) -> None:
    session = ScheduleCaptureSession(
        path=root,
        identity={"model_spec_id": "b" * 64},
        chunk_policy={"prefill_mode": "chunked", "chunk_size_tokens": 4},
        prefix_capability_absent=True,
    )
    session.record_event(
        BatchedEvent(
            producer="batched-engine",
            producer_seq_no=0,
            monotonic_ns=1000,
            kind=BK.SCHEDULER_STEP,
            payload={
                "step_id": 0,
                "snapshot_version": 1,
                "policy": "fcfs_aging_v1",
                "plan_digest": "a" * 64,
                "budget_tokens_used": 4,
            },
        )
    )
    session.finalize()


def _resign_r1_bundle(root: Path) -> None:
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


def test_cli_replay_r1_trace_state_query_and_chrome_trace(tmp_path: Path) -> None:
    cap_dir = tmp_path / "r1_bundle"
    final_digest = _build_r1_bundle(cap_dir)
    chrome_out = tmp_path / "exported_trace.json"

    # 1. --mode trace with --export-chrome-trace and filters
    trace_proc = _run_real_cli(
        "replay",
        str(cap_dir),
        "--mode",
        "trace",
        "--request-id",
        "req-1",
        "--export-chrome-trace",
        str(chrome_out),
    )
    assert trace_proc.returncode == 0, trace_proc.stderr
    trace_summary = json.loads(trace_proc.stdout.splitlines()[-1])
    assert trace_summary["mode"] == "R0"
    assert trace_summary["replay_capability"] == "R1"
    assert trace_summary["events_validated"] == 2
    assert trace_summary["displayed_events"] == 2
    assert trace_summary["warnings"] == []
    assert chrome_out.is_file()
    exported_trace = json.loads(chrome_out.read_text(encoding="utf-8"))
    assert exported_trace["displayTimeUnit"] == "ns"
    assert exported_trace["metadata"]["cross_domain_subtraction_forbidden"] is True
    assert len(exported_trace["traceEvents"]) >= 2

    # 2. --mode state --assert-state-digest from initial AND periodic checkpoint
    state_proc = _run_real_cli(
        "replay",
        str(cap_dir),
        "--mode",
        "state",
        "--assert-state-digest",
    )
    assert state_proc.returncode == 0, state_proc.stderr
    state_summary = json.loads(state_proc.stdout)
    assert state_summary["mode"] == "R1"
    assert state_summary["numerical_reexecution"] is False
    assert state_summary["asserted_digests"] is True
    assert state_summary["final_state_digest"] == final_digest

    ckpt_proc = _run_real_cli(
        "replay",
        str(cap_dir),
        "--mode",
        "state",
        "--from-checkpoint",
        "2",
        "--at-state-seq",
        "5",
        "--assert-state-digest",
    )
    assert ckpt_proc.returncode == 0, ckpt_proc.stderr
    ckpt_summary = json.loads(ckpt_proc.stdout)
    assert ckpt_summary["start_state_seq_no"] == 2
    assert ckpt_summary["final_state_seq_no"] == 5

    # Trace filters rejected on --mode state
    filter_proc = _run_real_cli(
        "replay",
        str(cap_dir),
        "--mode",
        "state",
        "--request-id",
        "req-1",
    )
    assert filter_proc.returncode == EXIT_CODE[ErrorCode.INVALID_ARGUMENT]
    assert json.loads(filter_proc.stderr)["code"] == "INVALID_ARGUMENT"

    # 3. --mode query (full + cursor lookup + mutually exclusive cursor check)
    query_proc = _run_real_cli("replay", str(cap_dir), "--mode", "query")
    assert query_proc.returncode == 0, query_proc.stderr
    query_payload = json.loads(query_proc.stdout)
    assert query_payload["bundle_summary"]["replay_capability"] == "R1"
    assert set(query_payload["evidence_boundaries"]) == {
        "measured",
        "derived",
        "estimated",
        "unknown",
        "dropped",
        "incomplete",
    }
    assert "req-1" in query_payload["requests"]
    assert query_payload["causal_links"]
    validate_no_forbidden_v07_keys(query_payload)

    cursor_proc = _run_real_cli(
        "replay",
        str(cap_dir),
        "--mode",
        "query",
        "--at-timestamp-ns",
        "14500",
    )
    assert cursor_proc.returncode == 0, cursor_proc.stderr
    cursor_payload = json.loads(cursor_proc.stdout)
    cursor_obj = cursor_payload.get("cursor", cursor_payload)
    assert cursor_obj["state_seq_no"] == 4

    both_cursors = _run_real_cli(
        "replay",
        str(cap_dir),
        "--mode",
        "query",
        "--at-timestamp-ns",
        "14500",
        "--at-state-seq",
        "4",
    )
    assert both_cursors.returncode == EXIT_CODE[ErrorCode.INVALID_ARGUMENT]
    assert json.loads(both_cursors.stderr)["code"] == "INVALID_ARGUMENT"


def test_cli_replay_negative_capabilities_ui_and_corruption(tmp_path: Path) -> None:
    r1_dir = tmp_path / "r1_cap"
    _build_r1_bundle(r1_dir)

    sched_dir = tmp_path / "sched_r0"
    _build_schedule_r0_bundle(sched_dir)

    toy_dir = tmp_path / "toy_v0"
    toy_sess = CaptureSession(root=toy_dir, seed=0, steps=1, project_root=ROOT)
    toy_state = ToyState(current_step=0, requests=())
    toy_sess.record_step_digest(0, toy_state)
    toy_sess.finalize(toy_state)
    assert CaptureBundle.open(toy_dir).manifest["schema_version"] == 0

    # 1. --mode execute and --mode what-if fail closed with UNSUPPORTED_SCHEMA across families
    for target_dir in (r1_dir, sched_dir, toy_dir):
        for unsupported_mode in ("execute", "what-if"):
            proc = _run_real_cli("replay", str(target_dir), "--mode", unsupported_mode)
            assert proc.returncode == EXIT_CODE[ErrorCode.UNSUPPORTED_SCHEMA]
            err = json.loads(proc.stderr)
            assert err["code"] == "UNSUPPORTED_SCHEMA"

    # 2. Old schedule_r0_v1 supports --mode trace (with --export-chrome-trace) and fails closed on --mode state & --mode query
    sched_trace_out = tmp_path / "sched_trace.json"
    sched_trace = _run_real_cli(
        "replay",
        str(sched_dir),
        "--mode",
        "trace",
        "--export-chrome-trace",
        str(sched_trace_out),
    )
    assert sched_trace.returncode == 0, sched_trace.stderr
    sched_trace_json = json.loads(sched_trace.stdout.splitlines()[-1])
    assert sched_trace_json["mode"] == "R0"
    assert sched_trace_json["capture_family"] == "schedule_r0_v1"
    assert sched_trace_out.is_file()

    for missing_r1_mode in ("state", "query"):
        proc = _run_real_cli("replay", str(sched_dir), "--mode", missing_r1_mode)
        assert proc.returncode == EXIT_CODE[ErrorCode.UNSUPPORTED_SCHEMA]
        err = json.loads(proc.stderr)
        assert err["code"] == "UNSUPPORTED_SCHEMA"

    # 3. illm ui fails closed cleanly with UNSUPPORTED
    for ui_args in (["ui"], ["ui", "--capture", str(r1_dir), "--offline"]):
        proc = _run_real_cli(*ui_args)
        assert proc.returncode == EXIT_CODE[ErrorCode.UNSUPPORTED]
        err = json.loads(proc.stderr)
        assert err["code"] == "UNSUPPORTED"
        assert "replay" in err["message"].lower() or "ui" in err["message"].lower()

    # 4. Missing delta in resigned bundle -> CAPTURE_CORRUPT (gap)
    gap_dir = tmp_path / "r1_gap"
    _build_r1_bundle(gap_dir)
    delta_lines = (gap_dir / "state-deltas.jsonl").read_text(encoding="utf-8").splitlines()
    del delta_lines[2]
    (gap_dir / "state-deltas.jsonl").write_text("\n".join(delta_lines) + "\n", encoding="utf-8")
    _resign_r1_bundle(gap_dir)
    gap_proc = _run_real_cli("replay", str(gap_dir), "--mode", "state", "--assert-state-digest")
    assert gap_proc.returncode == EXIT_CODE[ErrorCode.CAPTURE_CORRUPT]
    gap_err = json.loads(gap_proc.stderr)
    assert gap_err["code"] == "CAPTURE_CORRUPT"
    assert gap_err["details"]["anomaly"] == "gap"

    # 5. Tampered delta post_digest in resigned bundle -> REPLAY_DIVERGED
    div_dir = tmp_path / "r1_div"
    _build_r1_bundle(div_dir)
    div_lines = (div_dir / "state-deltas.jsonl").read_text(encoding="utf-8").splitlines()
    rec0 = json.loads(div_lines[0])
    rec0["post_digest"] = "0" * 64
    div_lines[0] = json.dumps(rec0, separators=(",", ":"), sort_keys=True)
    (div_dir / "state-deltas.jsonl").write_text("\n".join(div_lines) + "\n", encoding="utf-8")
    _resign_r1_bundle(div_dir)
    div_proc = _run_real_cli("replay", str(div_dir), "--mode", "state", "--assert-state-digest")
    assert div_proc.returncode == EXIT_CODE[ErrorCode.REPLAY_DIVERGED]
    div_err = json.loads(div_proc.stderr)
    assert div_err["code"] == "REPLAY_DIVERGED"
    assert div_err["details"]["state_seq_no"] == 1

    # 6. Clean quota-truncated bundle: --mode trace succeeds with warning; --mode state fails closed with CAPTURE_INCOMPLETE
    trunc_dir = tmp_path / "r1_trunc"
    trunc_sess = EngineR1CaptureSession(
        root=trunc_dir,
        identity=_identity(),
        quotas=CaptureQuotaConfig(ring_buffer_bytes=4096),
        auto_flush=False,
    )
    s = _initial_state()
    trunc_sess.record_checkpoint(
        EngineCheckpointV1(
            at_state_seq_no=0,
            step_id=0,
            commit_timestamp_ns=1000,
            state=s,
            state_digest=compute_state_digest(s),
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
        if not trunc_sess.record_delta(d, state=s):
            break
    trunc_sess.finalize()

    trunc_trace = _run_real_cli("replay", str(trunc_dir), "--mode", "trace")
    assert trunc_trace.returncode == 0, trunc_trace.stderr
    trunc_trace_json = json.loads(trunc_trace.stdout.splitlines()[-1])
    assert trunc_trace_json["replay_capability"] == "R0"
    assert any("truncated" in w for w in trunc_trace_json["warnings"])

    trunc_state = _run_real_cli("replay", str(trunc_dir), "--mode", "state")
    assert trunc_state.returncode == EXIT_CODE[ErrorCode.CAPTURE_INCOMPLETE]
    assert json.loads(trunc_state.stderr)["code"] == "CAPTURE_INCOMPLETE"


def test_cli_run_and_workload_run_capture_profile_forwarding_and_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured_engines: list[Any] = []
    captured_requests: list[Any] = []

    class FakeRequest:
        def __init__(self, **values: Any) -> None:
            self.__dict__.update(values)
            captured_requests.append(self)

    class FakeResult:
        def __init__(self, request_id: str) -> None:
            self.request_id = request_id
            self.outcome = "FINISHED"
            self.finish_reason = "length"
            self.input_token_ids = (1, 2, 3, 4)
            self.output_token_ids = (5, 6)
            self.timings: dict[str, Any] = {}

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
        prefix_cache_status = {"mode": "radix"}
        r1_capture_status = {"finalized": True, "replay_capability": "R1"}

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

        def finalize_r1_capture(self) -> dict[str, Any]:
            return dict(self.r1_capture_status)

        def close(self, *, timeout: float) -> None:
            return None

    monkeypatch.setattr(
        streaming_cli,
        "_streaming_api",
        lambda: (FakeEngine, FakeRequest, FakeMeta, FakeToken, FakeTerm),
    )

    cap_run = tmp_path / "run_r1_cap"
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
            "--capture",
            str(cap_run),
            "--capture-profile",
            "engine-r1",
            "--checkpoint-interval-steps",
            "5",
            "--input-capture-mode",
            "equality_only",
        ]
    )
    assert streaming_cli.dispatch(run_args) == 0
    capsys.readouterr()
    assert captured_engines[0].constructor["capture_profile"] == "engine-r1"
    assert captured_engines[0].constructor["capture_path"] == cap_run
    assert captured_engines[0].constructor["checkpoint_interval_steps"] == 5
    assert captured_engines[0].constructor["input_capture_mode"] == "equality_only"
    # Collision avoidance: GenerationRequest.capture MUST be None when engine-r1 owns capture_path
    assert captured_requests[0].capture is None

    # request-r0 keeps per-request StreamingCaptureSession path
    cap_req = tmp_path / "run_req_r0"
    req_r0_args = _parser().parse_args(
        [
            "run",
            "--model",
            "fixture:tiny-decoder",
            "--prompt",
            "hello",
            "--capture",
            str(cap_req),
            "--capture-profile",
            "request-r0",
        ]
    )
    assert streaming_cli.dispatch(req_r0_args) == 0
    capsys.readouterr()
    assert captured_requests[1].capture == cap_req

    # workload run forwards capture-profile, quotas, checkpoint interval, and privacy mode
    wl_path = tmp_path / "wl.json"
    wl_path.write_text(
        json.dumps(
            {
                "workload_id": "wl-v08-cli",
                "default_model": "fixture:tiny-decoder",
                "engine": {"kv_mode": "paged", "batching_mode": "continuous_sync"},
                "requests": [{"request_id": "r1", "input_token_ids": [1, 2, 3, 4], "max_new_tokens": 2}],
            }
        ),
        encoding="utf-8",
    )
    cap_wl = tmp_path / "wl_r1_cap"
    wl_args = _parser().parse_args(
        [
            "workload",
            "run",
            str(wl_path),
            "--capture",
            str(cap_wl),
            "--capture-profile",
            "engine-r1",
            "--checkpoint-interval-steps",
            "3",
            "--input-capture-mode",
            "equality_only",
            "--max-bundle-bytes",
            "1048576",
            "--max-capture-duration-s",
            "30",
        ]
    )
    assert streaming_cli.dispatch(wl_args) == 0
    wl_out = json.loads(capsys.readouterr().out)
    assert captured_engines[2].constructor["capture_profile"] == "engine-r1"
    assert captured_engines[2].constructor["capture_path"] == cap_wl
    assert captured_engines[2].constructor["checkpoint_interval_steps"] == 3
    assert captured_engines[2].constructor["input_capture_mode"] == "equality_only"
    assert captured_engines[2].constructor["capture_quotas"].max_bundle_bytes == 1048576
    assert wl_out["r1_capture_status"]["replay_capability"] == "R1"

    # Missing --capture with --capture-profile engine-r1 & bad --checkpoint-interval-steps fail before Engine construction
    monkeypatch.setattr(
        streaming_cli,
        "_streaming_api",
        lambda: pytest.fail("Engine must not be constructed for invalid capture-profile arguments"),
    )
    for bad_argv in (
        ["run", "--model", "fixture:tiny-decoder", "--prompt", "hi", "--capture-profile", "engine-r1"],
        [
            "run",
            "--model",
            "fixture:tiny-decoder",
            "--prompt",
            "hi",
            "--capture",
            str(tmp_path / "x"),
            "--capture-profile",
            "engine-r1",
            "--checkpoint-interval-steps",
            "0",
        ],
        [
            "run",
            "--model",
            "fixture:tiny-decoder",
            "--prompt",
            "hi",
            "--capture",
            str(tmp_path / "x"),
            "--capture-profile",
            "engine-r1",
            "--checkpoint-interval-steps",
            "10001",
        ],
        ["workload", "run", str(wl_path), "--capture-profile", "engine-r1"],
    ):
        bad_args = _parser().parse_args(bad_argv)
        with pytest.raises(IllmError) as exc:
            streaming_cli.dispatch(bad_args)
        assert exc.value.code is ErrorCode.INVALID_ARGUMENT

    # Direct main() handles IllmError exit codes cleanly
    assert main(["ui", "--offline"]) == EXIT_CODE[ErrorCode.UNSUPPORTED]
