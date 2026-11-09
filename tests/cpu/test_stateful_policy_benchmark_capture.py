"""Offline schema3 benchmark replay from sealed synthetic event facts."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from illm.canonical import canonical_json_bytes, sha256_json
from illm.capture import policy_streaming
from illm.capture.policy_streaming import PolicyStreamingCaptureBundle, PolicyStreamingCaptureSession
from illm.domain.errors import ErrorCode, IllmError
from illm.domain.streaming_events import StreamingEventKind as K
from illm.metrics import METRIC_IDS, RequestObservation, build_streaming_metrics
from illm.policy_cpu_numerical_contract import NumericalEvidenceError
from illm.sampling import SamplingSpec
from illm.stateful_policy_benchmark_capture import replay_policy_benchmark_capture
from test_policy_capture_contract import _inputs
from test_policy_streaming_capture import _resign_facts, _rewrite_manifest


_SAMPLING = SamplingSpec(actual_seed=7)


def _portable_manifest(root: Path) -> dict[str, Any]:
    manifest: dict[str, Any] = json.loads((root / "capture-manifest.json").read_bytes())
    # Match the writer's raw completion marker on both platforms.
    (root / "COMPLETE").write_bytes((manifest["manifest_digest"] + "\n").encode("ascii"))
    return manifest


@pytest.fixture(params=["bf16", "fp16"])
def archive(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, dict[str, Any]]:
    source = _inputs(dtype=request.param, kv_mode="none", bound=True)
    source["identity"].update(git_commit="a" * 40, git_dirty=False)
    clocks = iter(range(100, 1000, 100))
    monkeypatch.setattr(policy_streaming, "time", SimpleNamespace(perf_counter_ns=lambda: next(clocks)))
    root = tmp_path / "capture"
    session = PolicyStreamingCaptureSession(
        root, source["identity"], "bench-request", _SAMPLING.to_dict(), source["memory_plan"],
        numerical_policy=source["numerical_policy"], execution_binding=source["execution_binding"],
        observation_profile="request",
    )
    session.emit(K.REQUEST_TOKENIZED, {"started_ns": 20, "ended_ns": 80, "input_tokens": 2})
    session.emit(K.REQUEST_ACCEPTED, {"input_tokens": 2, "max_new_tokens": 1})
    forward = {"phase": "prefill", "query_tokens": 2, "context_tokens": 2, "output_position": 0}
    session.emit(K.MODEL_FORWARD_STARTED, forward)
    session.emit(K.MODEL_FORWARD_COMPLETED, {**forward, "duration_ns": 60})
    session.emit(K.MODEL_FORWARD, {**forward, "duration_ns": 60, "evidence_kind": "measured"})
    output = {"output_index": 0, "committed_output_count": 1, "kv_valid_token_count": 0, "server_ready_ns": 550,
              "next_output_position": 1, "rng_draws_consumed": 0, "draw_address": None}
    session.emit(K.REQUEST_FIRST_TOKEN, output)
    session.emit(K.REQUEST_OUTPUT_CHUNK, output)
    terminal = {"committed_output_count": 1, "kv_valid_token_count": 0}
    session.emit(K.REQUEST_TERMINAL_DECIDED, {**terminal, "outcome": "FINISHED", "reason": "MAX_NEW_TOKENS"})
    session.emit(K.REQUEST_COMPLETED, {**terminal, "finish_reason": "MAX_NEW_TOKENS", "server_terminal_ready_ns": 850,
                                       "physical_cleanup_complete": True, "active_leases": 0, "pending_writes": 0})
    session.finalize()
    assert PolicyStreamingCaptureBundle.open(root).manifest["identity"]["device"] == "cpu"

    def declare_archived_device(manifest: dict[str, Any]) -> None:
        binding = manifest["execution_binding"]
        environment = binding["environment"]
        environment.update(backend="cuda", python_version="3.12.3", platform="Linux-test-x86_64", machine="x86_64",
                           torch_version="2.8.0+cu126", cuda_arithmetic=manifest["numerical_policy"]["flags"],
                           cuda_execution_authorized=True)
        binding["environment_digest"] = sha256_json(environment)
        manifest["execution_binding_digest"] = sha256_json(binding)
        manifest["identity"]["device"] = "cuda:0"
        manifest["memory_plan"].update(device="cuda:0", execution_binding=binding, execution_binding_digest=sha256_json(binding))
        manifest["memory_plan_digest"] = sha256_json(manifest["memory_plan"])

    _rewrite_manifest(root, declare_archived_device)
    return root, _portable_manifest(root)


def _replay(root: Path, manifest: dict[str, Any], **overrides: Any) -> RequestObservation:
    inputs: dict[str, Any] = {"manifest_digest": manifest["manifest_digest"], "request_id": "bench-request", "expected_query": [2],
              "expected_kv": [0], "identity": manifest["identity"], "memory_plan": manifest["memory_plan"],
              "execution_binding": manifest["execution_binding"], "sampling": _SAMPLING,
              "server_timings": {"clock_domain": "host.perf_counter_ns", "accepted_ns": 200, "token_ready_ns": [550],
                                 "terminal_ready_ns": 850, "tokenization_wall_time_ns": 60, "per_forward_wall_time_ns": [60],
                                 "server_e2e_wall_time_ns": 650, "critical_capture_event_drop_count": 0,
                                 "telemetry": "request", "evidence_kind": "measured"},
              "client_timing": {"clock_domain": "benchmark-client.perf_counter_ns", "send_ns": 10_000,
                                "terminal_observed_ns": 10_150, "elapsed_ns": 150}}
    return replay_policy_benchmark_capture(root, **{**inputs, **overrides})


def test_cuda_archive_uses_event_clock_and_keeps_default_reader_cpu_only(archive: tuple[Path, dict[str, Any]]) -> None:
    root, manifest = archive
    with pytest.raises(IllmError) as exc:
        PolicyStreamingCaptureBundle.open(root)
    assert exc.value.code is ErrorCode.UNSUPPORTED_SCHEMA
    observation = _replay(root, manifest)
    metrics = build_streaming_metrics([observation])["metrics"]
    assert isinstance(metrics, dict)
    assert metrics[METRIC_IDS[0]]["p99"] == 3.5e-7
    assert metrics[METRIC_IDS[3]]["p99"] == 6.5e-7
    assert metrics[METRIC_IDS[4]]["p99"] == 1.5e-7


@pytest.mark.parametrize("fault", ["pin", "identity", "binding", "server_timing", "client_clock"])
def test_benchmark_observation_must_match_bound_record(archive: tuple[Path, dict[str, Any]], fault: str) -> None:
    root, manifest = archive
    overrides: dict[str, dict[str, Any]] = {
        "pin": {"manifest_digest": "0" * 64},
        "identity": {"identity": {**manifest["identity"], "git_commit": "b" * 40}},
        "binding": {"execution_binding": {**manifest["execution_binding"], "implementation_source_digest": "0" * 64}},
        "server_timing": {"server_timings": {"accepted_ns": 201}},
        "client_clock": {"client_timing": {"clock_domain": "host.perf_counter_ns"}},
    }
    with pytest.raises(NumericalEvidenceError):
        _replay(root, manifest, **overrides[fault])


def test_resigned_token_timestamp_cannot_precede_forward(archive: tuple[Path, dict[str, Any]]) -> None:
    root, _ = archive
    events_path = root / "events.jsonl"
    events = [json.loads(line) for line in events_path.read_bytes().splitlines()]
    for event in events:
        if event["kind"] in {K.REQUEST_FIRST_TOKEN.wire_name, K.REQUEST_OUTPUT_CHUNK.wire_name}:
            event["payload"]["server_ready_ns"] = 499
    events_path.write_bytes(b"".join(canonical_json_bytes(event) + b"\n" for event in events))
    _resign_facts(root)
    manifest = _portable_manifest(root)
    with pytest.raises(NumericalEvidenceError, match="token ready timestamp"):
        _replay(root, manifest)


def test_capture_must_fit_synchronized_request_window(archive: tuple[Path, dict[str, Any]]) -> None:
    root, manifest = archive
    assert _replay(root, manifest, request_window=(20, 900)).terminal_ready_ns == 850
    for window in ((21, 900), (20, 899)):
        with pytest.raises(NumericalEvidenceError, match="synchronized request window"):
            _replay(root, manifest, request_window=window)


def test_archived_cuda_rejects_unbounded_event_file(archive: tuple[Path, dict[str, Any]]) -> None:
    root, _ = archive
    with (root / "events.jsonl").open("ab") as stream:
        stream.truncate(4 * 1024**2 + 1)
    with pytest.raises(IllmError, match="size boundary"):
        PolicyStreamingCaptureBundle.open_cuda_archive(root)


def test_archived_cuda_rejects_hardlinked_events(archive: tuple[Path, dict[str, Any]], tmp_path: Path) -> None:
    root, _ = archive
    try:
        os.link(root / "events.jsonl", tmp_path / "events-alias.jsonl")
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"host does not support the archive alias fixture: {exc}")
    with pytest.raises(IllmError, match="unaliased regular files"):
        PolicyStreamingCaptureBundle.open_cuda_archive(root)
