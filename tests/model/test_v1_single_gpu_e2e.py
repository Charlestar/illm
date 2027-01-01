"""Model-backed V1.0 single-GPU E2E, HTTP/SSE lifecycle, R0/R1 replay, and short stress tests."""

from __future__ import annotations

import gc
import http.client
import json
import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch

from illm.api.http_server import create_http_server
from illm.api.service_lifecycle import ServiceLifecycle, compute_env_digest, read_control_file
from illm.canonical import canonical_json_bytes, sha256_file, sha256_json
from illm.config import validate_engine_config
from illm.domain.errors import EXIT_CODE, ErrorCode
from illm.engine.streaming import Engine
from illm.model.loader import resolve_model

ROOT = Path(__file__).resolve().parents[2]
REAL_MODEL_CONFIG = ROOT / "configs" / "models" / "v0_2.yaml"
EXAMPLE_SINGLE_GPU_CONFIG = ROOT / "examples" / "v1.0" / "single-gpu.yaml"
DEFAULT_GPU_CACHE = Path("/home/istar/illm-v01-release-gpu-s6j2Pk/.illm/models")


@pytest.fixture(scope="module", autouse=True)
def _single_torch_thread() -> Generator[None, None, None]:
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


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


def _cli_env(cache_root: str) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        PYTHONIOENCODING="utf-8",
        PYTHONPATH=str(ROOT / "src"),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        ILLM_MODEL_CACHE_ROOT=cache_root,
    )
    return env


def _run_cli(
    *arguments: str,
    cache_root: str,
    timeout: float = 180.0,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "illm", *arguments],
        cwd=ROOT,
        env=_cli_env(cache_root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=timeout,
    )


def _single_gpu_config_dict(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "schema_version": 1,
        "model": "configs/models/v0_2.yaml",
        "model_alias": "illm-v1",
        "device": "cuda:0",
        "executor_mode": "eager",
        "world_size": 1,
        "tp_degree": 1,
        "dp_degree": 1,
        "num_gpus": 1,
        "num_workers": 1,
        "kv_mode": "paged",
        "batching_mode": "continuous_sync",
        "prefill_mode": "chunked",
        "chunk_size_tokens": 16,
        "page_size_tokens": 16,
        "max_kv_pages": 64,
        "max_context_tokens": 512,
        "memory_budget_bytes": 6442450944,
        "max_active_sequences": 4,
        "max_queued_requests": 16,
        "max_queued_tokens": 2048,
        "high_watermark_requests": 12,
        "low_watermark_requests": 6,
        "high_watermark_tokens": 1536,
        "low_watermark_tokens": 768,
        "preemption_mode": "recompute",
        "prefix_index_mode": "radix",
        "prefix_cache_eviction": "lru_leaf_v1",
        "prefix_cache_max_pages": 32,
        "prefix_tiebreak": "prefix_tiebreak_v1",
        "prefix_namespace": "v1-single-gpu-e2e",
        "capture_profile": "metrics",
        "input_capture_mode": "metadata_only",
        "max_body_bytes": 4096,
        "max_prompt_tokens": 128,
        "max_output_tokens": 64,
        "max_connections": 32,
        "admission_wait_s": 0.0,
    }
    cfg.update(overrides)
    return cfg


def _parse_loopback_host_port(base_url: str) -> tuple[str, int]:
    stripped = base_url.removeprefix("http://")
    host, port_str = stripped.rsplit(":", 1)
    return host.strip("[]"), int(port_str)


def _http_raw(
    host: str,
    port: int,
    method: str,
    path: str,
    *,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, resp.read()
    finally:
        conn.close()


def _http_json(
    host: str,
    port: int,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    *,
    timeout: float = 30.0,
) -> tuple[int, dict[str, str], dict[str, Any]]:
    raw_body = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers: dict[str, str] = {}
    if raw_body is not None:
        headers["Content-Type"] = "application/json"
        headers["Content-Length"] = str(len(raw_body))
    status, resp_headers, data = _http_raw(
        host,
        port,
        method,
        path,
        body=raw_body,
        headers=headers,
        timeout=timeout,
    )
    decoded = json.loads(data.decode("utf-8"))
    assert isinstance(decoded, dict)
    return status, resp_headers, decoded


def _read_sse_events(
    host: str,
    port: int,
    payload: dict[str, Any],
    *,
    timeout: float = 60.0,
) -> tuple[int, list[str]]:
    raw_body = json.dumps(payload).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request(
            "POST",
            "/v1/completions",
            body=raw_body,
            headers={
                "Content-Type": "application/json",
                "Content-Length": str(len(raw_body)),
            },
        )
        resp = conn.getresponse()
        events: list[str] = []
        while True:
            line_bytes = resp.readline()
            if not line_bytes:
                break
            line = line_bytes.decode("utf-8").rstrip("\r\n")
            if line.startswith("data: "):
                events.append(line[6:])
        return resp.status, events
    finally:
        conn.close()


def _abrupt_sse_disconnect(
    host: str,
    port: int,
    prompt: str,
    *,
    max_tokens: int = 16,
    timeout: float = 90.0,
) -> None:
    payload = json.dumps(
        {
            "model": "illm-v1",
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "seed": 515,
            "stream": True,
        }
    ).encode("utf-8")
    with socket.create_connection((host, port), timeout=timeout) as sock:
        req = (
            f"POST /v1/completions HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(payload)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii") + payload
        sock.sendall(req)
        received = b""
        while b"data: " not in received:
            chunk = sock.recv(4096)
            if not chunk:
                break
            received += chunk
        assert b"HTTP/1.1 200" in received
        sock.close()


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


def test_v1_doctor_single_gpu_real_model_and_rejections(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_root = _require_cuda_and_qwen_cache(monkeypatch)

    # 1. Explicit example config check
    proc_cfg = _run_cli(
        "doctor",
        "--require",
        "single-gpu",
        "--config",
        str(EXAMPLE_SINGLE_GPU_CONFIG),
        cache_root=cache_root,
    )
    assert proc_cfg.returncode == 0, proc_cfg.stderr
    rep_cfg = json.loads(proc_cfg.stdout)
    assert rep_cfg["schema_version"] == 1
    assert rep_cfg["status"] == "pass"
    assert rep_cfg["require"] == "single-gpu"
    assert rep_cfg["illm_version"] == "1.0.0"
    assert rep_cfg["cuda_available"] is True
    assert str(rep_cfg["device"]).startswith("cuda")
    assert isinstance(rep_cfg["weights_digest"], str) and len(rep_cfg["weights_digest"]) == 64
    assert isinstance(rep_cfg["memory_plan_digest"], str) and len(rep_cfg["memory_plan_digest"]) == 64

    # 2. Default single-gpu check (no --config)
    proc_default = _run_cli("doctor", "--require", "single-gpu", cache_root=cache_root)
    assert proc_default.returncode == 0, proc_default.stderr
    rep_default = json.loads(proc_default.stdout)
    assert rep_default["status"] == "pass"
    assert rep_default["cuda_available"] is True
    assert rep_default["weights_digest"] == rep_cfg["weights_digest"]

    # 3. Fail-closed rejections: world_size=2, tp_degree=2, and CPU fallback
    for label, overrides in (
        ("world_size_2", {"device": "cuda:0", "world_size": 2}),
        ("tp_degree_2", {"device": "cuda:0", "tp_degree": 2}),
        ("cpu_only", {"device": "cpu"}),
    ):
        bad_cfg = tmp_path / f"{label}.yaml"
        bad_cfg.write_text(
            json.dumps(_single_gpu_config_dict(**overrides)),
            encoding="utf-8",
        )
        proc_bad = _run_cli(
            "doctor",
            "--require",
            "single-gpu",
            "--config",
            str(bad_cfg),
            cache_root=cache_root,
        )
        assert proc_bad.returncode == EXIT_CODE[ErrorCode.UNSUPPORTED], (
            f"{label}: expected UNSUPPORTED, got rc={proc_bad.returncode}, stderr={proc_bad.stderr}"
        )
        err_payload = json.loads(proc_bad.stderr)
        assert err_payload["code"] == ErrorCode.UNSUPPORTED.value


def test_v1_serve_completions_sse_cancel_errors_shutdown_and_r0_r1_replay_cuda(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_root = _require_cuda_and_qwen_cache(monkeypatch)

    cfg_path = tmp_path / "serve_qwen.yaml"
    cfg_path.write_text(json.dumps(_single_gpu_config_dict()), encoding="utf-8")
    control_file = tmp_path / "run" / "control.json"
    cap_dir = tmp_path / "serve_r1_cap"

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "illm",
            "serve",
            "--config",
            str(cfg_path),
            "--control-file",
            str(control_file),
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--capture",
            str(cap_dir),
            "--capture-profile",
            "engine-r1",
        ],
        cwd=ROOT,
        env=_cli_env(cache_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    try:
        wait_proc = _run_cli(
            "server",
            "wait-ready",
            "--control-file",
            str(control_file),
            "--timeout-s",
            "120",
            cache_root=cache_root,
        )
        assert wait_proc.returncode == 0, wait_proc.stderr
        ready_info = json.loads(wait_proc.stdout)
        assert ready_info["status"] == "ready"
        assert ready_info["kv_mode"] == "paged"

        ctrl = read_control_file(control_file, expected_env_digest=compute_env_digest())
        host, port = _parse_loopback_host_port(ctrl.base_url)

        st_live, _, live_body = _http_json(host, port, "GET", "/health/live")
        assert st_live == 200 and live_body["status"] == "live" and live_body["state"] == "READY"
        st_ready, _, ready_body = _http_json(host, port, "GET", "/health/ready")
        assert st_ready == 200 and ready_body["status"] == "ready"

        # Non-streaming + SSE streaming greedy parity on Qwen/Qwen2.5-0.5B
        prompt = "Explain paged KV in one sentence."
        st_ns, _, res_ns = _http_json(
            host,
            port,
            "POST",
            "/v1/completions",
            {
                "model": "illm-v1",
                "prompt": prompt,
                "max_tokens": 8,
                "temperature": 0.0,
                "seed": 42,
                "stream": False,
            },
        )
        assert st_ns == 200
        assert res_ns["choices"][0]["finish_reason"] in {"stop", "length"}
        assert res_ns["usage"]["completion_tokens"] >= 1
        assert res_ns["illm"]["outcome"] == "FINISHED"
        assert res_ns["illm"]["actual_seed"] == 42

        st_sse, sse_events = _read_sse_events(
            host,
            port,
            {
                "model": "illm-v1",
                "prompt": prompt,
                "max_tokens": 8,
                "temperature": 0.0,
                "seed": 42,
                "stream": True,
            },
        )
        assert st_sse == 200
        assert sse_events[-1] == "[DONE]"
        chunks = [json.loads(ev) for ev in sse_events[:-1]]
        assert len(chunks) >= 2
        terminal_chunks = [c for c in chunks if c["choices"][0]["finish_reason"] is not None]
        assert len(terminal_chunks) == 1
        assert terminal_chunks[0]["illm"]["outcome"] == "FINISHED"
        assert "".join(c["choices"][0]["text"] for c in chunks) == res_ns["choices"][0]["text"]

        # Error mapping: invalid inputs -> 400, oversized body/prompt -> 413
        for bad_payload in (
            {"model": "illm-v1", "prompt": "hi", "best_of": 2},
            {"model": "illm-v1", "prompt": ["hi"]},
            {"model": "illm-v1", "prompt": "hi", "unknown_field": True},
        ):
            st_400, _, err_400 = _http_json(host, port, "POST", "/v1/completions", bad_payload)
            assert st_400 == 400
            assert err_400["error"]["code"] == ErrorCode.INVALID_ARGUMENT.value

        oversized_body = json.dumps({"model": "illm-v1", "prompt": "x" * 5000}).encode("utf-8")
        st_413_body, _, err_413_body = _http_raw(
            host,
            port,
            "POST",
            "/v1/completions",
            body=oversized_body,
            headers={"Content-Type": "application/json", "Content-Length": str(len(oversized_body))},
        )
        assert st_413_body == 413
        assert json.loads(err_413_body.decode("utf-8"))["error"]["code"] == ErrorCode.CONTEXT_LIMIT_EXCEEDED.value

        st_413_prompt, _, err_413_prompt = _http_json(
            host,
            port,
            "POST",
            "/v1/completions",
            {"model": "illm-v1", "prompt": "hello " * 140, "max_tokens": 2},
        )
        assert st_413_prompt == 413
        assert err_413_prompt["error"]["code"] == ErrorCode.CONTEXT_LIMIT_EXCEEDED.value

        # Intentional mid-SSE client disconnect -> server cancels idempotently and remains healthy
        _abrupt_sse_disconnect(host, port, "Count from one to twenty carefully:", max_tokens=24)
        time.sleep(0.2)
        st_post_disc, _, post_disc_res = _http_json(
            host,
            port,
            "POST",
            "/v1/completions",
            {
                "model": "illm-v1",
                "prompt": "After disconnect:",
                "max_tokens": 4,
                "temperature": 0.0,
                "seed": 7,
            },
        )
        assert st_post_disc == 200, f"st={st_post_disc}, body={post_disc_res}, ready={_http_json(host, port, 'GET', '/health/ready')}"
        assert post_disc_res["illm"]["outcome"] == "FINISHED"

        # Clean shutdown via CLI
        shut_proc = _run_cli(
            "server",
            "shutdown",
            "--control-file",
            str(control_file),
            "--deadline-s",
            "30",
            cache_root=cache_root,
        )
        assert shut_proc.returncode == 0, shut_proc.stderr
        shut_json = json.loads(shut_proc.stdout)
        assert shut_json["status"] == "stopped"
        assert shut_json["clean"] is True
        assert shut_json["pid"] == ready_info["pid"]
        if os.name == "posix":
            assert shut_json["pid"] == proc.pid
        assert proc.wait(timeout=30) == 0
        assert not control_file.exists()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    # Verify captured bundle via R0 Chrome Trace + R1 state-digest replay
    trace_out = tmp_path / "serve_trace.json"
    trace_proc = _run_cli(
        "replay",
        str(cap_dir),
        "--mode",
        "trace",
        "--export-chrome-trace",
        str(trace_out),
        cache_root=cache_root,
    )
    assert trace_proc.returncode == 0, trace_proc.stderr
    assert trace_out.is_file()
    trace_doc = json.loads(trace_out.read_text(encoding="utf-8"))
    assert trace_doc["traceEvents"]
    assert trace_doc["metadata"]["cross_domain_subtraction_forbidden"] is True

    state_proc = _run_cli(
        "replay",
        str(cap_dir),
        "--mode",
        "state",
        "--assert-state-digest",
        cache_root=cache_root,
    )
    assert state_proc.returncode == 0, state_proc.stderr
    state_json = json.loads(state_proc.stdout)
    assert state_json["mode"] == "R1"
    assert state_json["asserted_digests"] is True

    # Fail-closed rejection on missing delta (resigned gap) and tampered delta (diverged)
    gap_dir = tmp_path / "corrupt_gap"
    _copy_dir(cap_dir, gap_dir)
    gap_lines = (gap_dir / "state-deltas.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(gap_lines) >= 4
    del gap_lines[2]
    (gap_dir / "state-deltas.jsonl").write_text("\n".join(gap_lines) + "\n", encoding="utf-8")
    _resign_bundle(gap_dir)
    gap_proc = _run_cli(
        "replay",
        str(gap_dir),
        "--mode",
        "state",
        "--assert-state-digest",
        cache_root=cache_root,
    )
    assert gap_proc.returncode == EXIT_CODE[ErrorCode.CAPTURE_CORRUPT]
    assert json.loads(gap_proc.stderr)["code"] == ErrorCode.CAPTURE_CORRUPT.value

    div_dir = tmp_path / "corrupt_div"
    _copy_dir(cap_dir, div_dir)
    div_lines = (div_dir / "state-deltas.jsonl").read_text(encoding="utf-8").splitlines()
    bad_rec = json.loads(div_lines[0])
    bad_rec["payload"]["max_new_tokens"] = 999
    bad_rec["post_digest"] = "0" * 64
    div_lines[0] = json.dumps(bad_rec, separators=(",", ":"), sort_keys=True)
    (div_dir / "state-deltas.jsonl").write_text("\n".join(div_lines) + "\n", encoding="utf-8")
    _resign_bundle(div_dir)
    div_proc = _run_cli(
        "replay",
        str(div_dir),
        "--mode",
        "state",
        "--assert-state-digest",
        cache_root=cache_root,
    )
    assert div_proc.returncode == EXIT_CODE[ErrorCode.REPLAY_DIVERGED]
    assert json.loads(div_proc.stderr)["code"] == ErrorCode.REPLAY_DIVERGED.value


def test_v1_completions_cli_and_429_watermark_recovery_and_503_draining(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_root = _require_cuda_and_qwen_cache(monkeypatch)

    # 1. Local CLI illm completions on Qwen/Qwen2.5-0.5B CUDA with R1 capture
    cli_cap = tmp_path / "cli_completions_cap"
    cli_proc = _run_cli(
        "completions",
        "--model",
        str(REAL_MODEL_CONFIG),
        "--device",
        "cuda:0",
        "--kv-mode",
        "paged",
        "--batching-mode",
        "continuous_sync",
        "--prompt",
        "Hello CUDA",
        "--max-tokens",
        "6",
        "--temperature",
        "0.0",
        "--seed",
        "123",
        "--capture",
        str(cli_cap),
        cache_root=cache_root,
    )
    assert cli_proc.returncode == 0, cli_proc.stderr
    cli_json = json.loads(cli_proc.stdout)
    assert cli_json["object"] == "text_completion"
    assert cli_json["illm"]["outcome"] == "FINISHED"
    assert cli_json["illm"]["actual_seed"] == 123

    replay_proc = _run_cli(
        "replay",
        str(cli_cap),
        "--mode",
        "state",
        "--assert-state-digest",
        cache_root=cache_root,
    )
    assert replay_proc.returncode == 0, replay_proc.stderr
    assert json.loads(replay_proc.stdout)["mode"] == "R1"

    # 2. HTTP 429 watermark saturation, recovery below low watermark, and 503 draining on Qwen/Qwen2.5-0.5B CUDA
    cfg = validate_engine_config(
        _single_gpu_config_dict(
            max_active_sequences=1,
            max_queued_requests=1,
            high_watermark_requests=1,
            low_watermark_requests=0,
            max_queued_tokens=256,
            high_watermark_tokens=256,
            low_watermark_tokens=0,
            prefix_index_mode="none",
            prefix_tiebreak="off",
        )
    )
    engine = Engine(**cfg.engine_kwargs())
    lifecycle = ServiceLifecycle(config_digest=cfg.digest, env_digest=compute_env_digest())
    server = create_http_server(engine, cfg, lifecycle, host="127.0.0.1", port=0)
    lifecycle.mark_ready()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = str(server.server_address[0]), int(server.server_address[1])
    try:
        entered_step = threading.Event()
        release_step = threading.Event()

        def gated_launch(plan: Any) -> None:
            del plan
            entered_step.set()
            release_step.wait(timeout=15.0)

        worker_results: list[tuple[int, dict[str, str], dict[str, Any]]] = []
        with patch.object(engine, "_before_batch_launch", side_effect=gated_launch):
            def _worker() -> None:
                worker_results.append(
                    _http_json(
                        host,
                        port,
                        "POST",
                        "/v1/completions",
                        {"model": "illm-v1", "prompt": "Hello", "max_tokens": 2, "seed": 11},
                    )
                )

            t1 = threading.Thread(target=_worker)
            t2 = threading.Thread(target=_worker)
            t1.start()
            assert entered_step.wait(timeout=10.0)
            t2.start()

            wait_deadline = time.monotonic() + 10.0
            while len(engine._waiting) < 1 and time.monotonic() < wait_deadline:
                time.sleep(0.01)
            assert len(engine._waiting) >= 1

            st_429, hdr_429, body_429 = _http_json(
                host,
                port,
                "POST",
                "/v1/completions",
                {"model": "illm-v1", "prompt": "Hello", "max_tokens": 2, "seed": 12},
            )
            assert st_429 == 429
            assert "retry-after" in hdr_429
            assert body_429["error"]["code"] == ErrorCode.OVERLOADED.value

            release_step.set()
            t1.join(timeout=15.0)
            t2.join(timeout=15.0)
        assert len(worker_results) == 2 and all(st == 200 for st, _, _ in worker_results)

        # Recovery below low watermark -> 200
        st_rec, _, rec_body = _http_json(
            host,
            port,
            "POST",
            "/v1/completions",
            {"model": "illm-v1", "prompt": "Hello", "max_tokens": 2, "seed": 13},
        )
        assert st_rec == 200
        assert rec_body["illm"]["outcome"] == "FINISHED"

        # Draining -> 503 (not 429)
        lifecycle.begin_draining()
        st_ready_503, _, ready_503 = _http_json(host, port, "GET", "/health/ready")
        assert st_ready_503 == 503
        assert ready_503["error"]["code"] == ErrorCode.OVERLOADED.value

        st_503, _, body_503 = _http_json(
            host,
            port,
            "POST",
            "/v1/completions",
            {"model": "illm-v1", "prompt": "Hello", "max_tokens": 2},
        )
        assert st_503 == 503
        assert body_503["error"]["reason"] == "ENGINE_DRAINING"
    finally:
        try:
            server.shutdown()
        except Exception:
            pass
        try:
            server.server_close()
        except Exception:
            pass
        thread.join(timeout=5.0)
        audit = lifecycle.shutdown_and_verify(engine, deadline_s=15.0)
        assert audit.clean is True
        del engine
        gc.collect()
        torch.cuda.empty_cache()


def test_v1_single_gpu_short_concurrent_stress_qwen25_05b(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_root = _require_cuda_and_qwen_cache(monkeypatch)

    cfg_path = tmp_path / "stress_qwen.yaml"
    cfg_path.write_text(
        json.dumps(
            _single_gpu_config_dict(
                chunk_size_tokens=16,
                page_size_tokens=16,
                max_kv_pages=64,
                max_active_sequences=4,
                max_queued_requests=32,
                max_queued_tokens=4096,
                high_watermark_requests=28,
                low_watermark_requests=12,
                high_watermark_tokens=3584,
                low_watermark_tokens=1536,
                prefix_cache_max_pages=32,
            )
        ),
        encoding="utf-8",
    )
    control_file = tmp_path / "stress" / "control.json"
    stress_cap = tmp_path / "stress_r1_cap"

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "illm",
            "serve",
            "--config",
            str(cfg_path),
            "--control-file",
            str(control_file),
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--capture",
            str(stress_cap),
            "--capture-profile",
            "engine-r1",
        ],
        cwd=ROOT,
        env=_cli_env(cache_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    try:
        wait_proc = _run_cli(
            "server",
            "wait-ready",
            "--control-file",
            str(control_file),
            "--timeout-s",
            "120",
            cache_root=cache_root,
        )
        assert wait_proc.returncode == 0, wait_proc.stderr
        ctrl = read_control_file(control_file, expected_env_digest=compute_env_digest())
        host, port = _parse_loopback_host_port(ctrl.base_url)

        shared_long_prompt = (
            "Paged KV caching allocates fixed-size memory blocks on demand across sequence steps "
            "so shared prompt prefixes can be reused cleanly across concurrent inference requests."
        )

        # Warm seed to establish baseline greedy text and populate radix prefix cache
        seed_st, _, seed_res = _http_json(
            host,
            port,
            "POST",
            "/v1/completions",
            {
                "model": "illm-v1",
                "prompt": shared_long_prompt,
                "max_tokens": 6,
                "temperature": 0.0,
                "seed": 777,
                "stream": False,
            },
        )
        assert seed_st == 200
        expected_greedy_text = seed_res["choices"][0]["text"]

        def _run_task(task: tuple[str, int]) -> tuple[str, str, str]:
            kind, idx = task
            if kind == "greedy_nonstream":
                st, _, body = _http_json(
                    host,
                    port,
                    "POST",
                    "/v1/completions",
                    {
                        "model": "illm-v1",
                        "prompt": shared_long_prompt,
                        "max_tokens": 6,
                        "temperature": 0.0,
                        "seed": 777,
                        "stream": False,
                    },
                    timeout=90.0,
                )
                assert st == 200, f"greedy_nonstream {idx} failed: st={st}, body={body}"
                assert body["illm"]["outcome"] == "FINISHED"
                return kind, str(body["id"]), str(body["choices"][0]["text"])
            if kind == "greedy_sse":
                st, events = _read_sse_events(
                    host,
                    port,
                    {
                        "model": "illm-v1",
                        "prompt": shared_long_prompt,
                        "max_tokens": 6,
                        "temperature": 0.0,
                        "seed": 777,
                        "stream": True,
                    },
                    timeout=90.0,
                )
                assert st == 200, f"greedy_sse {idx} failed: st={st}, events={events}"
                assert events[-1] == "[DONE]"
                parsed = [json.loads(ev) for ev in events[:-1]]
                terminals = [c for c in parsed if c["choices"][0]["finish_reason"] is not None]
                assert len(terminals) == 1
                assert terminals[0]["illm"]["outcome"] == "FINISHED"
                req_ids = {str(c["id"]) for c in parsed}
                assert len(req_ids) == 1
                text = "".join(str(c["choices"][0]["text"]) for c in parsed)
                return kind, next(iter(req_ids)), text
            if kind == "sampled":
                st, _, body = _http_json(
                    host,
                    port,
                    "POST",
                    "/v1/completions",
                    {
                        "model": "illm-v1",
                        "prompt": f"Short prompt variant {idx} about GPU scheduling:",
                        "max_tokens": 6,
                        "temperature": 0.7,
                        "top_p": 0.9,
                        "seed": 800 + idx,
                        "stream": False,
                    },
                    timeout=90.0,
                )
                assert st == 200, f"sampled {idx} failed: st={st}, body={body}"
                assert body["illm"]["outcome"] == "FINISHED"
                return kind, str(body["id"]), str(body["choices"][0]["text"])
            _abrupt_sse_disconnect(
                host,
                port,
                f"Streaming disconnect stress probe {idx}: " + shared_long_prompt,
                max_tokens=16,
            )
            return kind, f"disconnect-{idx}", ""

        tasks: list[tuple[str, int]] = [
            ("greedy_nonstream", 0),
            ("greedy_sse", 0),
            ("disconnect", 0),
            ("greedy_nonstream", 1),
            ("sampled", 0),
            ("greedy_sse", 1),
            ("greedy_nonstream", 2),
            ("disconnect", 1),
            ("greedy_nonstream", 3),
            ("greedy_sse", 2),
            ("sampled", 1),
            ("greedy_nonstream", 4),
            ("greedy_sse", 3),
            ("disconnect", 2),
            ("greedy_nonstream", 5),
            ("greedy_sse", 4),
            ("sampled", 2),
            ("greedy_nonstream", 6),
            ("greedy_sse", 5),
            ("greedy_nonstream", 7),
        ]
        with ThreadPoolExecutor(max_workers=8) as pool:
            outcomes = list(pool.map(_run_task, tasks))

        completed = [item for item in outcomes if item[0] != "disconnect"]
        assert len(completed) == 17
        completed_ids = [item[1] for item in completed]
        assert len(set(completed_ids)) == 17
        for kind, _req_id, text in completed:
            if kind in {"greedy_nonstream", "greedy_sse"}:
                assert text == expected_greedy_text

        # Shutdown enforces zero leaked pages / zero residual resources
        shut_proc = _run_cli(
            "server",
            "shutdown",
            "--control-file",
            str(control_file),
            "--deadline-s",
            "60",
            cache_root=cache_root,
        )
        assert shut_proc.returncode == 0, shut_proc.stderr
        shut_json = json.loads(shut_proc.stdout)
        assert shut_json["status"] == "stopped"
        assert shut_json["clean"] is True
        assert proc.wait(timeout=30) == 0
        assert not control_file.exists()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    # Verify stress capture bundle with R1 state-digest assertion
    replay_stress = _run_cli(
        "replay",
        str(stress_cap),
        "--mode",
        "state",
        "--assert-state-digest",
        cache_root=cache_root,
    )
    assert replay_stress.returncode == 0, replay_stress.stderr
    assert json.loads(replay_stress.stdout)["mode"] == "R1"
