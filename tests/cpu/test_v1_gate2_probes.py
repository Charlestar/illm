"""Gate 2 empirical challenger probes and regression tests for iLLM v1.0.0."""

from __future__ import annotations

import http.client
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from illm.api.http_server import create_http_server
from illm.api.service_lifecycle import ServiceLifecycle, compute_env_digest
from illm.canonical import canonical_json_bytes, sha256_file, sha256_json
from illm.config import validate_engine_config
from illm.domain.errors import ErrorCode, IllmError
from illm.engine.streaming import Engine
from illm.engine.streaming_contracts import GenerationRequest
from illm.sampling import SamplingSpec
from illm.v1_release import recompute_v1_qualification_tier, verify_v1_release_bundle

ROOT = Path(__file__).resolve().parents[2]


def _cli_env() -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        PYTHONIOENCODING="utf-8",
        PYTHONPATH=str(ROOT / "src"),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    return env


def _run_cli(*args: str, timeout: float = 60.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "illm", *args],
        cwd=ROOT,
        env=_cli_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=timeout,
    )


def _tiny_cfg_dict(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "schema_version": 1,
        "model": "fixture:tiny-decoder",
        "model_alias": "illm-v1",
        "device": "cpu",
        "executor_mode": "eager",
        "kv_mode": "paged",
        "batching_mode": "continuous_sync",
        "page_size_tokens": 8,
        "max_kv_pages": 64,
        "max_context_tokens": 128,
        "memory_budget_bytes": 512 * 1024 * 1024,
        "max_active_sequences": 4,
        "max_queued_requests": 32,
        "max_queued_tokens": 4096,
        "high_watermark_requests": 24,
        "low_watermark_requests": 8,
        "high_watermark_tokens": 3072,
        "low_watermark_tokens": 1024,
        "prefill_mode": "chunked",
        "chunk_size_tokens": 4,
        "preemption_mode": "recompute",
        "prefix_index_mode": "radix",
        "prefix_cache_eviction": "lru_leaf_v1",
        "prefix_cache_max_pages": 8,
        "prefix_tiebreak": "prefix_tiebreak_v1",
        "capture_profile": "off",
        "max_body_bytes": 2048,
        "max_prompt_tokens": 96,
        "max_output_tokens": 128,
        "max_connections": 32,
    }
    cfg.update(overrides)
    return cfg


def _parse_host_port(base_url: str) -> tuple[str, int]:
    assert base_url.startswith("http://")
    host_port = base_url[len("http://") :]
    host, port_s = host_port.split(":", 1)
    return host, int(port_s)


def _http_raw(
    host: str,
    port: int,
    method: str,
    path: str,
    *,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 15.0,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, resp.read()
    finally:
        conn.close()


def _read_sse(
    host: str,
    port: int,
    payload: dict[str, Any],
    timeout: float = 20.0,
) -> tuple[int, list[str]]:
    raw = json.dumps(payload).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request(
            "POST",
            "/v1/completions",
            body=raw,
            headers={"Content-Type": "application/json", "Content-Length": str(len(raw))},
        )
        resp = conn.getresponse()
        events: list[str] = []
        while True:
            line = resp.readline()
            if not line:
                break
            text = line.decode("utf-8", errors="replace").rstrip("\r\n")
            if text.startswith("data: "):
                events.append(text[6:])
        return resp.status, events
    finally:
        conn.close()


def test_gate2_local_completions_and_full_prefill_engine_r1_page_boundary(tmp_path: Path) -> None:
    """Regression: prefill_mode='full' with capture_profile='engine-r1' must not diverge on decode KV page growth.

    Reproduces online_r1_divergence:SCHEDULER_BATCH_PLANNED:allocator.pages[...].owner_request_id
    when BatchedEagerExecutor.prepare_group allocates new decode KV pages before
    EngineR1Observer.on_batch_planned is called.
    """
    cap_dir = tmp_path / "engine_full_r1"
    eng = Engine(
        model="fixture:tiny-decoder",
        device="cpu",
        kv_mode="paged",
        batching_mode="continuous_sync",
        prefill_mode="full",
        page_size_tokens=8,
        max_kv_pages=16,
        max_context_tokens=64,
        capture_profile="engine-r1",
        capture_path=cap_dir,
    )
    try:
        req = GenerationRequest(
            model_spec_id=eng.model_spec_id,
            prompt="hello world",
            max_new_tokens=8,
            sampling=SamplingSpec(mode="greedy", temperature=0.0, top_k=0, top_p=1.0, actual_seed=1),
            request_id="req-full-page-growth",
        )
        res = eng.generate(req)
        assert res.outcome == "FINISHED"
    finally:
        assert eng.close(timeout=5.0) is True

    incomplete_marker = cap_dir / "INCOMPLETE"
    assert not incomplete_marker.exists(), (
        incomplete_marker.read_text(encoding="utf-8") if incomplete_marker.exists() else ""
    )

    cli_cap = tmp_path / "cli_completions_r1"
    cli_res = _run_cli(
        "completions",
        "--model",
        "fixture:tiny-decoder",
        "--prompt",
        "hello local r1",
        "--max-tokens",
        "6",
        "--seed",
        "42",
        "--capture",
        str(cli_cap),
        "--capture-profile",
        "engine-r1",
    )
    assert cli_res.returncode == 0, cli_res.stderr
    parsed_out = json.loads(cli_res.stdout)
    assert parsed_out["illm"]["capture_manifest_digest"] is not None

    r1_res = _run_cli("replay", str(cli_cap), "--mode", "state", "--assert-state-digest")
    assert r1_res.returncode == 0, r1_res.stderr


def test_gate2_http_protocol_edge_cases_and_concurrent_sse_disconnect_r1(tmp_path: Path) -> None:
    """Probe HTTP framing/type edge cases, wrong control_token, concurrent SSE disconnects + preemption + R1."""
    cfg = _tiny_cfg_dict(
        page_size_tokens=4,
        max_kv_pages=8,
        max_context_tokens=40,
        max_prompt_tokens=32,
        max_output_tokens=24,
        max_active_sequences=3,
        max_queued_requests=24,
        max_queued_tokens=1024,
        high_watermark_requests=20,
        low_watermark_requests=4,
        high_watermark_tokens=800,
        low_watermark_tokens=200,
        chunk_size_tokens=4,
        prefix_cache_max_pages=4,
    )
    cfg_path = tmp_path / "serve_r1.yaml"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    ctrl_path = tmp_path / "ctrl.json"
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
            str(ctrl_path),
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
        env=_cli_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    try:
        wait_res = _run_cli("server", "wait-ready", "--control-file", str(ctrl_path), "--timeout-s", "30")
        assert wait_res.returncode == 0, wait_res.stderr
        ctrl = json.loads(ctrl_path.read_text(encoding="utf-8"))
        host, port = _parse_host_port(ctrl["base_url"])

        # Framing edge cases
        with socket.create_connection((host, port), timeout=5.0) as sock:
            sock.sendall(b"POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
            assert b" 411 " in sock.recv(4096).splitlines()[0]

        with socket.create_connection((host, port), timeout=5.0) as sock:
            sock.sendall(
                b"POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                b"Transfer-Encoding: chunked\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}"
            )
            assert b" 400 " in sock.recv(4096).splitlines()[0]

        with socket.create_connection((host, port), timeout=5.0) as sock:
            sock.sendall(
                b"POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                b"Content-Length: 2\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}"
            )
            assert b" 400 " in sock.recv(4096).splitlines()[0]

        big = json.dumps({"model": "illm-v1", "prompt": "x" * 2500}).encode("utf-8")
        st_big, _, _ = _http_raw(
            host,
            port,
            "POST",
            "/v1/completions",
            body=big,
            headers={"Content-Type": "application/json", "Content-Length": str(len(big))},
        )
        assert st_big == 413

        # Wrong control_token rejected (401/403) without hurting readiness
        bad_shut = json.dumps({
            "process_generation": ctrl["process_generation"],
            "config_digest": ctrl["config_digest"],
            "deadline_s": 5.0,
        }).encode("utf-8")
        st_tok, _, _ = _http_raw(
            host,
            port,
            "POST",
            "/internal/shutdown",
            body=bad_shut,
            headers={
                "Content-Type": "application/json",
                "Content-Length": str(len(bad_shut)),
                "X-Illm-Control-Token": "0" * 64,
            },
        )
        assert st_tok in {401, 403}
        st_ready, _, _ = _http_raw(host, port, "GET", "/health/ready")
        assert st_ready == 200

        # Concurrent SSE disconnects + completions under tight KV pages
        errors: list[str] = []
        lock = threading.Lock()

        def disc(idx: int) -> None:
            try:
                payload = json.dumps({
                    "model": "illm-v1",
                    "prompt": f"p{idx % 2}",
                    "max_tokens": 16,
                    "stream": True,
                }).encode("utf-8")
                with socket.create_connection((host, port), timeout=10.0) as sock:
                    sock.sendall(
                        (
                            f"POST /v1/completions HTTP/1.1\r\nHost: {host}:{port}\r\n"
                            f"Content-Type: application/json\r\nContent-Length: {len(payload)}\r\n"
                            f"Connection: close\r\n\r\n"
                        ).encode("ascii")
                        + payload
                    )
                    buf = b""
                    while b"data: " not in buf:
                        chunk = sock.recv(1024)
                        if not chunk:
                            break
                        buf += chunk
                    sock.close()
            except Exception as exc:
                with lock:
                    errors.append(f"disc[{idx}]: {exc!r}")

        def full(idx: int) -> None:
            try:
                st_f, evs_f = _read_sse(
                    host,
                    port,
                    {
                        "model": "illm-v1",
                        "prompt": f"p{idx % 2}",
                        "max_tokens": 12,
                        "stream": True,
                        "seed": 200 + idx,
                    },
                )
                assert st_f == 200, f"got {st_f}"
                assert evs_f and evs_f[-1] == "[DONE]"
            except Exception as exc:
                with lock:
                    errors.append(f"full[{idx}]: {exc!r}")

        threads = [threading.Thread(target=disc, args=(i,)) for i in range(6)] + [
            threading.Thread(target=full, args=(i,)) for i in range(6)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30.0)
        assert not errors, errors

        shut_res = _run_cli("server", "shutdown", "--control-file", str(ctrl_path), "--deadline-s", "20")
        assert shut_res.returncode == 0, shut_res.stderr
        assert json.loads(shut_res.stdout)["clean"] is True
        assert proc.wait(timeout=15) == 0
        assert not ctrl_path.exists()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    assert _run_cli("replay", str(cap_dir), "--mode", "trace").returncode == 0
    r1 = _run_cli("replay", str(cap_dir), "--mode", "state", "--assert-state-digest")
    assert r1.returncode == 0, r1.stderr
    assert json.loads(r1.stdout)["asserted_digests"] is True
    chrome_out = tmp_path / "chrome_trace.json"
    ct = _run_cli("replay", str(cap_dir), "--mode", "trace", "--export-chrome-trace", str(chrome_out))
    assert ct.returncode == 0, ct.stderr
    assert len(json.loads(chrome_out.read_text(encoding="utf-8"))["traceEvents"]) >= 1


def test_gate2_midstream_sse_deadline_and_lifecycle_cli_rejections(tmp_path: Path) -> None:
    """Verify deterministic mid-stream SSE DEADLINE_EXCEEDED + zero leaked pages and CLI rejections."""
    cfg = validate_engine_config(_tiny_cfg_dict())
    engine = Engine(**cfg.engine_kwargs())
    lifecycle = ServiceLifecycle(config_digest=cfg.digest, env_digest=compute_env_digest())
    server = create_http_server(engine, cfg, lifecycle, host="127.0.0.1", port=0)
    lifecycle.mark_ready()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = str(server.server_address[0]), int(server.server_address[1])
    try:
        def slow_launch(plan: Any) -> None:
            del plan
            time.sleep(0.05)

        with patch.object(engine, "_before_batch_launch", side_effect=slow_launch):
            st_sse, evs = _read_sse(
                host,
                port,
                {
                    "model": "illm-v1",
                    "prompt": "hello",
                    "max_tokens": 12,
                    "stream": True,
                    "deadline_s": 0.08,
                },
            )
            assert st_sse == 200
            assert evs[-1] == "[DONE]"
            chunks = [json.loads(item) for item in evs[:-1]]
            err_chunks = [c for c in chunks if "error" in c]
            assert len(err_chunks) == 1
            assert err_chunks[0]["error"]["code"] == "DEADLINE_EXCEEDED"
            assert err_chunks[0]["choices"][0]["finish_reason"] == "deadline_exceeded"

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            ps = engine.paged_status
            if ps is not None and ps["allocated_pages"] == 0 and ps["reserved_pages"] == 0:
                break
            time.sleep(0.02)
        ps = engine.paged_status
        assert ps is not None and ps["allocated_pages"] == 0 and ps["pending_free_pages"] == 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)
        if not lifecycle.is_draining():
            lifecycle.shutdown_and_verify(engine, deadline_s=5.0)

    # Dead-PID control file rejected by both wait-ready and shutdown
    dead_ctrl = tmp_path / "dead_ctrl.json"
    dead_ctrl.write_text(
        json.dumps({
            "schema_version": 1,
            "pid": 99999999,
            "process_generation": "a" * 32,
            "config_digest": "b" * 64,
            "env_digest": compute_env_digest(),
            "base_url": "http://127.0.0.1:59999",
            "control_token": "c" * 64,
        }),
        encoding="utf-8",
    )
    assert _run_cli("server", "wait-ready", "--control-file", str(dead_ctrl), "--timeout-s", "10").returncode != 0
    assert _run_cli("server", "shutdown", "--control-file", str(dead_ctrl), "--deadline-s", "5").returncode != 0

    # Doctor single-gpu CLI rejects device="cpu" and world_size=2
    cpu_cfg = tmp_path / "doc_cpu.yaml"
    cpu_cfg.write_text(json.dumps({"schema_version": 1, "model": "fixture:tiny-decoder", "device": "cpu"}), encoding="utf-8")
    assert _run_cli("doctor", "--require", "single-gpu", "--config", str(cpu_cfg)).returncode != 0

    ws2_cfg = tmp_path / "doc_ws2.yaml"
    ws2_cfg.write_text(
        json.dumps({"schema_version": 1, "model": "fixture:tiny-decoder", "device": "cuda:0", "world_size": 2}),
        encoding="utf-8",
    )
    assert _run_cli("doctor", "--require", "single-gpu", "--config", str(ws2_cfg)).returncode != 0


def test_gate2_tampered_release_bundle_rejects_forged_claims(tmp_path: Path) -> None:
    """Verify tampered copies of release/v1.0.0 reject forged stable_released/Adopt and PolicyDecoder."""
    for mode in ("forged", "provisional"):
        copy_dir = tmp_path / mode
        shutil.copytree(ROOT / "release" / "v1.0.0", copy_dir)
        mp = copy_dir / "manifest.json"
        m = json.loads(mp.read_text(encoding="utf-8"))
        if mode == "forged":
            m["qualification_tier"] = "stable_released"
            m["release_stage"] = "released"
            m["spec_status"] = "released"
            m["performance_outcome"] = "Adopt"
        else:
            sp = copy_dir / "public-stability-manifest.yaml"
            s = json.loads(sp.read_text(encoding="utf-8"))
            s["stable_surfaces"].append({
                "surface_id": "forged.policy_decoder",
                "kind": "api",
                "module_or_endpoint": "illm.PolicyDecoder",
                "owner": "test",
                "schema_version": 1,
                "compatibility_policy": "none",
                "deprecation_policy": "none",
                "rollback_hook": "none",
                "conformance_tests": ["tests/cpu/test_v1_release_and_stability.py"],
            })
            sp.write_text(json.dumps(s, indent=2), encoding="utf-8")
        m["stability_manifest_digest"] = sha256_json(
            json.loads((copy_dir / "public-stability-manifest.yaml").read_text(encoding="utf-8"))
        )
        m["qualification_matrix_digest"] = sha256_json(
            json.loads((copy_dir / "qualification-matrix.yaml").read_text(encoding="utf-8"))
        )
        m.pop("manifest_digest", None)
        m["manifest_digest"] = sha256_json(m)
        mp.write_bytes(canonical_json_bytes(m) + b"\n")
        state = dict(m)
        state["recomputed_qualification_tier"] = recompute_v1_qualification_tier(m["qualification_profiles"])
        state["verification_digest"] = sha256_json(state)
        (copy_dir / "qualification" / "release-state.json").write_bytes(canonical_json_bytes(state) + b"\n")
        sums = {
            entry.relative_to(copy_dir).as_posix(): sha256_file(entry)
            for entry in sorted(copy_dir.rglob("*"))
            if entry.is_file() and entry.name != "SHA256SUMS.json"
        }
        (copy_dir / "SHA256SUMS.json").write_bytes(canonical_json_bytes(sums) + b"\n")
        with pytest.raises(IllmError):
            verify_v1_release_bundle(mp)
