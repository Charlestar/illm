"""CPU unit and integration tests for V1.0 service lifecycle, HTTP+SSE /v1/completions, and CLI."""

from __future__ import annotations

import http.client
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from illm.api.http_server import (
    create_http_server,
    parse_completion_request,
)
from illm.api.service_lifecycle import (
    ControlFileData,
    ServiceLifecycle,
    compute_env_digest,
    publish_control_file,
    read_control_file,
    shutdown_server,
    wait_for_server_ready,
)
from illm.config import load_engine_config, validate_engine_config
from illm.domain.errors import EXIT_CODE, ErrorCode, IllmError
from illm.engine.streaming import Engine
from illm.engine.streaming_contracts import GenerationRequest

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


def _tiny_config_dict(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "schema_version": 1,
        "model": "fixture:tiny-decoder",
        "model_alias": "illm-v1",
        "device": "cpu",
        "executor_mode": "eager",
        "kv_mode": "paged",
        "batching_mode": "continuous_sync",
        "page_size_tokens": 8,
        "max_kv_pages": 16,
        "max_context_tokens": 64,
        "memory_budget_bytes": 64 * 1024 * 1024,
        "max_active_sequences": 2,
        "max_queued_requests": 4,
        "max_queued_tokens": 256,
        "high_watermark_requests": 3,
        "low_watermark_requests": 1,
        "high_watermark_tokens": 192,
        "low_watermark_tokens": 64,
        "prefill_mode": "chunked",
        "chunk_size_tokens": 8,
        "preemption_mode": "recompute",
        "prefix_index_mode": "radix",
        "prefix_cache_eviction": "lru_leaf_v1",
        "prefix_cache_max_pages": 8,
        "prefix_tiebreak": "prefix_tiebreak_v1",
        "capture_profile": "off",
        "max_body_bytes": 4096,
        "max_prompt_tokens": 48,
        "max_output_tokens": 32,
        "max_connections": 16,
    }
    cfg.update(overrides)
    return cfg


def _start_test_server(
    cfg_overrides: dict[str, Any] | None = None,
) -> tuple[Engine, Any, ServiceLifecycle, Any, threading.Thread, str, int]:
    cfg = validate_engine_config(_tiny_config_dict(**(cfg_overrides or {})))
    engine = Engine(**cfg.engine_kwargs())
    lifecycle = ServiceLifecycle(
        config_digest=cfg.digest,
        env_digest=compute_env_digest(),
    )
    server = create_http_server(engine, cfg, lifecycle, host="127.0.0.1", port=0)
    lifecycle.mark_ready()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = str(server.server_address[0]), int(server.server_address[1])
    return engine, cfg, lifecycle, server, thread, host, port


def _stop_test_server(
    engine: Engine,
    lifecycle: ServiceLifecycle,
    server: Any,
    thread: threading.Thread,
) -> None:
    try:
        server.shutdown()
    except Exception:
        pass
    try:
        server.server_close()
    except Exception:
        pass
    thread.join(timeout=5.0)
    if not lifecycle.is_draining():
        lifecycle.shutdown_and_verify(engine, deadline_s=5.0)


def _http_raw(
    host: str,
    port: int,
    method: str,
    path: str,
    *,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 10.0,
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
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], dict[str, Any]]:
    raw_body = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = dict(headers or {})
    if raw_body is not None:
        req_headers.setdefault("Content-Type", "application/json")
        req_headers.setdefault("Content-Length", str(len(raw_body)))
    status, resp_headers, data = _http_raw(host, port, method, path, body=raw_body, headers=req_headers)
    decoded = json.loads(data.decode("utf-8"))
    assert isinstance(decoded, dict)
    return status, resp_headers, decoded


def _read_sse_events(host: str, port: int, payload: dict[str, Any]) -> tuple[int, list[str]]:
    raw_body = json.dumps(payload).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=15.0)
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


def test_real_subprocess_serve_wait_ready_completions_and_shutdown(tmp_path: Path) -> None:
    cfg_path = tmp_path / "serve.yaml"
    cfg_path.write_text(json.dumps(_tiny_config_dict()), encoding="utf-8")
    control_file = tmp_path / "run" / "control.json"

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
        ],
        cwd=ROOT,
        env=_cli_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    try:
        wait_proc = _run_cli("server", "wait-ready", "--control-file", str(control_file), "--timeout-s", "30")
        assert wait_proc.returncode == 0, wait_proc.stderr
        ready = json.loads(wait_proc.stdout)
        assert ready["status"] == "ready"
        server_pid = ready["pid"]
        assert isinstance(server_pid, int) and server_pid > 0
        if os.name == "posix":
            assert server_pid == proc.pid
            mode = control_file.stat().st_mode & 0o777
            assert mode == 0o600

        # Non-streaming CLI completions over HTTP
        comp_proc = _run_cli(
            "completions",
            "--control-file",
            str(control_file),
            "--model",
            "illm-v1",
            "--prompt",
            "hello",
            "--max-tokens",
            "4",
            "--seed",
            "7",
        )
        assert comp_proc.returncode == 0, comp_proc.stderr
        comp_json = json.loads(comp_proc.stdout)
        assert comp_json["object"] == "text_completion"
        assert comp_json["choices"][0]["finish_reason"] in {"stop", "length"}
        assert comp_json["usage"]["completion_tokens"] >= 1
        assert comp_json["illm"]["actual_seed"] == 7
        assert comp_json["illm"]["actual_seed_str"] == "7"

        # Streaming CLI completions over HTTP
        stream_proc = _run_cli(
            "completions",
            "--control-file",
            str(control_file),
            "--model",
            "illm-v1",
            "--prompt",
            "hello",
            "--max-tokens",
            "3",
            "--stream",
            "--seed",
            "7",
        )
        assert stream_proc.returncode == 0, stream_proc.stderr
        stream_chunks = [json.loads(line) for line in stream_proc.stdout.splitlines() if line.strip()]
        assert len(stream_chunks) >= 2
        assert stream_chunks[-1]["choices"][0]["finish_reason"] in {"stop", "length"}
        assert stream_chunks[-1]["illm"]["outcome"] == "FINISHED"

        # Shutdown via CLI
        shut_proc = _run_cli("server", "shutdown", "--control-file", str(control_file), "--deadline-s", "15")
        assert shut_proc.returncode == 0, shut_proc.stderr
        shut_json = json.loads(shut_proc.stdout)
        assert shut_json["status"] == "stopped"
        assert shut_json["clean"] is True
        assert shut_json["pid"] == server_pid

        rc = proc.wait(timeout=15)
        assert rc == 0, proc.stderr.read() if proc.stderr else ""
        assert not control_file.exists()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_control_file_exclusive_publish_and_wait_ready_fail_closed(tmp_path: Path) -> None:
    existing = tmp_path / "existing_control.json"
    existing.write_text("preserve-me", encoding="utf-8")

    data = ControlFileData(
        schema_version=1,
        pid=os.getpid(),
        process_generation="a" * 32,
        config_digest="b" * 64,
        env_digest=compute_env_digest(),
        base_url="http://127.0.0.1:8080",
        control_token="c" * 64,
    )
    with pytest.raises(IllmError) as exc:
        publish_control_file(existing, data)
    assert exc.value.code is ErrorCode.ENGINE_BUSY
    assert existing.read_text(encoding="utf-8") == "preserve-me"

    # Malformed JSON fails immediately (does not hang for timeout_s=30)
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    t0 = time.monotonic()
    with pytest.raises(IllmError) as mal_exc:
        wait_for_server_ready(bad_json, timeout_s=30.0)
    assert mal_exc.value.code is ErrorCode.INVALID_ARGUMENT
    assert time.monotonic() - t0 < 2.0

    # Dead PID fails immediately
    dead_pid = tmp_path / "dead.json"
    dead_data = ControlFileData(
        schema_version=1,
        pid=99999999,
        process_generation="a" * 32,
        config_digest="b" * 64,
        env_digest=compute_env_digest(),
        base_url="http://127.0.0.1:8080",
        control_token="c" * 64,
    )
    dead_pid.write_text(json.dumps(dead_data.to_dict()), encoding="utf-8")
    with pytest.raises(IllmError) as dead_exc:
        wait_for_server_ready(dead_pid, timeout_s=30.0)
    assert dead_exc.value.code is ErrorCode.ENGINE_UNHEALTHY
    assert (dead_exc.value.details or {}).get("reason") == "STALE_CONTROL_FILE"

    # Non-loopback base_url fails immediately
    non_loop = tmp_path / "non_loopback.json"
    non_loop.write_text(
        json.dumps({
            "schema_version": 1,
            "pid": os.getpid(),
            "process_generation": "a" * 32,
            "config_digest": "b" * 64,
            "env_digest": compute_env_digest(),
            "base_url": "http://192.168.1.10:8080",
            "control_token": "c" * 64,
        }),
        encoding="utf-8",
    )
    with pytest.raises(IllmError) as nl_exc:
        read_control_file(non_loop)
    assert nl_exc.value.code is ErrorCode.INVALID_ARGUMENT

    # env_digest mismatch fails immediately
    mismatch_env = tmp_path / "env_mismatch.json"
    mismatch_env.write_text(
        json.dumps(
            ControlFileData(
                schema_version=1,
                pid=os.getpid(),
                process_generation="a" * 32,
                config_digest="b" * 64,
                env_digest="f" * 64,
                base_url="http://127.0.0.1:8080",
                control_token="c" * 64,
            ).to_dict()
        ),
        encoding="utf-8",
    )
    with pytest.raises(IllmError) as env_exc:
        wait_for_server_ready(mismatch_env, timeout_s=30.0)
    assert env_exc.value.code is ErrorCode.TOOLCHAIN_MISMATCH

    # Missing control file times out with ENGINE_UNHEALTHY + WAIT_READY_TIMEOUT (never DEADLINE_EXCEEDED)
    missing_ctrl = tmp_path / "never_created.json"
    with pytest.raises(IllmError) as to_exc:
        wait_for_server_ready(missing_ctrl, timeout_s=0.15, poll_interval_s=0.02)
    assert to_exc.value.code is ErrorCode.ENGINE_UNHEALTHY
    assert (to_exc.value.details or {}).get("reason") == "WAIT_READY_TIMEOUT"


def test_http_completions_nonstream_sse_and_parity_with_engine() -> None:
    engine, cfg, lifecycle, server, thread, host, port = _start_test_server()
    try:
        # Health endpoints
        st_live, _, live_body = _http_json(host, port, "GET", "/health/live")
        assert st_live == 200 and live_body["status"] == "live" and live_body["state"] == "READY"
        st_ready, _, ready_body = _http_json(host, port, "GET", "/health/ready")
        assert st_ready == 200
        assert ready_body["status"] == "ready"
        assert ready_body["config_digest"] == cfg.digest
        assert ready_body["model_spec_id"] == engine.model_spec_id

        # Non-streaming sampled request
        st, _, res = _http_json(
            host,
            port,
            "POST",
            "/v1/completions",
            {
                "model": "illm-v1",
                "prompt": "hello",
                "max_tokens": 4,
                "temperature": 0.7,
                "top_p": 0.9,
                "seed": 12345,
                "n": 1,
                "stream": False,
            },
        )
        assert st == 200
        assert res["choices"][0]["finish_reason"] in {"stop", "length"}
        assert res["illm"]["actual_seed"] == 12345
        assert res["illm"]["actual_seed_str"] == "12345"

        # SSE streaming greedy request + parity against local Engine.generate
        sse_status, sse_events = _read_sse_events(
            host,
            port,
            {
                "model": "illm-v1",
                "prompt": "hello",
                "max_tokens": 4,
                "temperature": 0.0,
                "top_p": 1.0,
                "seed": 99,
                "stream": True,
            },
        )
        assert sse_status == 200
        assert sse_events[-1] == "[DONE]"
        json_chunks = [json.loads(ev) for ev in sse_events[:-1]]
        assert len(json_chunks) >= 2
        terminal_chunks = [c for c in json_chunks if c["choices"][0]["finish_reason"] is not None]
        assert len(terminal_chunks) == 1
        streamed_text = "".join(c["choices"][0]["text"] for c in json_chunks)

        nonstream_st, _, nonstream_res = _http_json(
            host,
            port,
            "POST",
            "/v1/completions",
            {
                "model": "illm-v1",
                "prompt": "hello",
                "max_tokens": 4,
                "temperature": 0.0,
                "seed": 99,
                "stream": False,
            },
        )
        assert nonstream_st == 200
        assert streamed_text == nonstream_res["choices"][0]["text"]
    finally:
        _stop_test_server(engine, lifecycle, server, thread)


def test_http_strict_validation_framing_400_411_413() -> None:
    engine, cfg, lifecycle, server, thread, host, port = _start_test_server(
        {
            "max_body_bytes": 1024,
            "max_prompt_tokens": 10,
            "max_output_tokens": 12,
            "max_kv_pages": 4,
            "page_size_tokens": 4,
            "prefix_cache_max_pages": 4,
        }
    )
    try:
        # Missing Content-Length -> 411 via raw socket
        with socket.create_connection((host, port), timeout=5.0) as sock:
            sock.sendall(b"POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
            raw_resp = sock.recv(4096)
        assert b" 411 " in raw_resp.splitlines()[0]

        # Transfer-Encoding: chunked -> 400
        with socket.create_connection((host, port), timeout=5.0) as sock:
            sock.sendall(
                b"POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                b"Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n0\r\n\r\n"
            )
            chunked_resp = sock.recv(4096)
        assert b" 400 " in chunked_resp.splitlines()[0]

        # Body > max_body_bytes (1024) -> 413
        oversized = json.dumps({"model": "illm-v1", "prompt": "a" * 1200}).encode("utf-8")
        st_413, _, err_413 = _http_raw(
            host,
            port,
            "POST",
            "/v1/completions",
            body=oversized,
            headers={"Content-Type": "application/json", "Content-Length": str(len(oversized))},
        )
        assert st_413 == 413
        assert json.loads(err_413.decode("utf-8"))["error"]["code"] == "CONTEXT_LIMIT_EXCEEDED"

        # Duplicate JSON key and NaN -> 400
        for raw_bad in (
            b'{"model":"illm-v1","model":"illm-v1","prompt":"hi"}',
            b'{"model":"illm-v1","prompt":"hi","temperature":NaN}',
            b'{"model":"illm-v1","prompt":"hi","temperature":Infinity}',
        ):
            st_bad, _, _ = _http_raw(
                host,
                port,
                "POST",
                "/v1/completions",
                body=raw_bad,
                headers={"Content-Type": "application/json", "Content-Length": str(len(raw_bad))},
            )
            assert st_bad == 400

        # Invalid Python types, bool-as-int, and rejected fields -> 400
        invalid_payloads: list[dict[str, Any]] = [
            {"model": "unknown-model", "prompt": "hi"},
            {"model": "illm-v1", "prompt": ""},
            {"model": "illm-v1", "prompt": ["hi"]},
            {"model": "illm-v1", "prompt": "hi", "max_tokens": True},
            {"model": "illm-v1", "prompt": "hi", "n": True},
            {"model": "illm-v1", "prompt": "hi", "n": 2},
            {"model": "illm-v1", "prompt": "hi", "seed": False},
            {"model": "illm-v1", "prompt": "hi", "stream": 1},
            {"model": "illm-v1", "prompt": "hi", "temperature": True},
            {"model": "illm-v1", "prompt": "hi", "top_p": False},
            {"model": "illm-v1", "prompt": "hi", "temperature": 0.0, "top_p": 0.5},
            {"model": "illm-v1", "prompt": "hi", "best_of": 2},
            {"model": "illm-v1", "prompt": "hi", "logprobs": 1},
            {"model": "illm-v1", "prompt": "hi", "echo": True},
            {"model": "illm-v1", "prompt": "hi", "suffix": "x"},
            {"model": "illm-v1", "prompt": "hi", "stop": ["\n"]},
            {"model": "illm-v1", "prompt": "hi", "penalties": {}},
            {"model": "illm-v1", "prompt": "hi", "top_k": 5},
            {"model": "illm-v1", "prompt": "hi", "unexpected_field": 1},
        ]
        for bad_payload in invalid_payloads:
            st, _, _ = _http_json(host, port, "POST", "/v1/completions", bad_payload)
            assert st == 400, f"expected 400 for {bad_payload}"

        # Prompt tokens > max_prompt_tokens (10) -> 413
        st_prompt, _, _ = _http_json(
            host,
            port,
            "POST",
            "/v1/completions",
            {"model": "illm-v1", "prompt": "a" * 15, "max_tokens": 1},
        )
        assert st_prompt == 413

        # max_tokens > max_output_tokens -> 400
        st_out, _, _ = _http_json(
            host,
            port,
            "POST",
            "/v1/completions",
            {"model": "illm-v1", "prompt": "hi", "max_tokens": 20},
        )
        assert st_out == 400

        # parse_completion_request direct check
        parsed = parse_completion_request(
            b'{"model":"illm-v1","prompt":"hi"}',
            config=cfg,
            engine_model_spec_id=engine.model_spec_id,
        )
        assert parsed.max_tokens == 16 and parsed.sampling.mode == "greedy"
    finally:
        _stop_test_server(engine, lifecycle, server, thread)


def test_http_deadline_408_and_midstream_sse_error_without_leaks() -> None:
    engine, _cfg, lifecycle, server, thread, host, port = _start_test_server()
    try:
        def slow_launch(plan: Any) -> None:
            del plan
            time.sleep(0.08)

        with patch.object(engine, "_before_batch_launch", side_effect=slow_launch):
            # Non-streaming mid-generation deadline expiry -> 408 DEADLINE_EXCEEDED
            st_408, _, body_408 = _http_json(
                host,
                port,
                "POST",
                "/v1/completions",
                {
                    "model": "illm-v1",
                    "prompt": "hello",
                    "max_tokens": 10,
                    "stream": False,
                    "deadline_s": 0.03,
                },
            )
            assert st_408 == 408
            assert body_408["error"]["code"] == "DEADLINE_EXCEEDED"
            assert body_408["error"]["outcome"] == "DEADLINE_EXCEEDED"

            # SSE streaming mid-generation deadline expiry -> structured terminal error + [DONE]
            st_sse, sse_events = _read_sse_events(
                host,
                port,
                {
                    "model": "illm-v1",
                    "prompt": "hello",
                    "max_tokens": 12,
                    "stream": True,
                    "deadline_s": 0.14,
                },
            )
            assert st_sse == 200
            assert sse_events[-1] == "[DONE]"
            parsed_events = [json.loads(ev) for ev in sse_events[:-1]]
            err_chunks = [ev for ev in parsed_events if "error" in ev]
            assert len(err_chunks) == 1
            assert err_chunks[0]["error"]["code"] == "DEADLINE_EXCEEDED"
            assert err_chunks[0]["error"]["outcome"] == "DEADLINE_EXCEEDED"
            assert err_chunks[0]["choices"][0]["finish_reason"] == "deadline_exceeded"

        # Wait briefly for any fence/reclamation and check zero leaked pages
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            ps = engine.paged_status
            if ps is not None and ps["allocated_pages"] == 0 and ps["reserved_pages"] == 0:
                break
            time.sleep(0.02)
        ps = engine.paged_status
        assert ps is not None
        assert ps["allocated_pages"] == 0
        assert ps["reserved_pages"] == 0
        assert ps["pending_free_pages"] == 0
    finally:
        _stop_test_server(engine, lifecycle, server, thread)


def test_http_overload_429_recovery_and_draining_503() -> None:
    engine, _cfg, lifecycle, server, thread, host, port = _start_test_server(
        {
            "max_active_sequences": 1,
            "max_queued_requests": 1,
            "high_watermark_requests": 1,
            "low_watermark_requests": 0,
            "max_queued_tokens": 128,
            "high_watermark_tokens": 128,
            "low_watermark_tokens": 0,
            "prefix_index_mode": "none",
            "prefix_tiebreak": "off",
        }
    )
    try:
        entered_step = threading.Event()
        release_step = threading.Event()

        def gated_launch(plan: Any) -> None:
            del plan
            entered_step.set()
            release_step.wait(timeout=5.0)

        results: list[tuple[int, dict[str, str], dict[str, Any]]] = []
        with patch.object(engine, "_before_batch_launch", side_effect=gated_launch):
            def _worker() -> None:
                results.append(
                    _http_json(
                        host,
                        port,
                        "POST",
                        "/v1/completions",
                        {"model": "illm-v1", "prompt": "hello", "max_tokens": 2},
                    )
                )

            t1 = threading.Thread(target=_worker)
            t2 = threading.Thread(target=_worker)
            t1.start()
            assert entered_step.wait(timeout=5.0)
            t2.start()
            wait_deadline = time.monotonic() + 5.0
            while len(engine._waiting) < 1 and time.monotonic() < wait_deadline:
                time.sleep(0.01)
            assert len(engine._waiting) >= 1
            # Trigger additional request that must hit 429 with Retry-After
            st_429, hdr_429, body_429 = _http_json(
                host,
                port,
                "POST",
                "/v1/completions",
                {"model": "illm-v1", "prompt": "hello", "max_tokens": 2},
            )
            assert st_429 == 429
            assert "retry-after" in hdr_429
            assert body_429["error"]["code"] == "OVERLOADED"

            release_step.set()
            t1.join(timeout=5.0)
            t2.join(timeout=5.0)

        # After drain below low watermark, admission recovers cleanly to 200
        st_ok, _, _ = _http_json(
            host,
            port,
            "POST",
            "/v1/completions",
            {"model": "illm-v1", "prompt": "hello", "max_tokens": 2},
        )
        assert st_ok == 200

        # Draining state maps to 503 (never 429) on both /health/ready and /v1/completions
        lifecycle.begin_draining()
        st_ready_503, _, ready_503 = _http_json(host, port, "GET", "/health/ready")
        assert st_ready_503 == 503
        assert ready_503["error"]["code"] == "OVERLOADED"

        st_comp_503, _, comp_503 = _http_json(
            host,
            port,
            "POST",
            "/v1/completions",
            {"model": "illm-v1", "prompt": "hello", "max_tokens": 2},
        )
        assert st_comp_503 == 503
        assert comp_503["error"]["reason"] == "ENGINE_DRAINING"
    finally:
        _stop_test_server(engine, lifecycle, server, thread)


def test_http_sse_client_disconnect_cancels_and_reclaims_all_pages() -> None:
    engine, _cfg, lifecycle, server, thread, host, port = _start_test_server({"prefix_index_mode": "none", "prefix_tiebreak": "off"})
    try:
        orig_cancel = engine.cancel
        cancellations: list[tuple[str, str]] = []
        token_counter = 0

        def spy_cancel(request_id: str, cancellation_id: str) -> Any:
            cancellations.append((request_id, cancellation_id))
            return orig_cancel(request_id, cancellation_id)

        def paced_launch(plan: Any) -> None:
            del plan
            nonlocal token_counter
            token_counter += 1
            if token_counter >= 2:
                time.sleep(0.05)

        with (
            patch.object(engine, "_before_batch_launch", side_effect=paced_launch),
            patch.object(engine, "cancel", side_effect=spy_cancel),
        ):
            payload = json.dumps({
                "model": "illm-v1",
                "prompt": "hello",
                "max_tokens": 16,
                "stream": True,
            }).encode("utf-8")
            with socket.create_connection((host, port), timeout=5.0) as sock:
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
                # Abruptly disconnect mid-stream
                sock.close()

            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                ps = engine.paged_status
                rs = engine.resource_status
                if (
                    ps is not None
                    and ps["free_pages"] == ps["num_pages"]
                    and ps["allocated_pages"] == 0
                    and all(v == 0 for v in rs.values())
                ):
                    break
                time.sleep(0.02)

            ps = engine.paged_status
            assert ps is not None
            assert ps["free_pages"] == ps["num_pages"]
            assert ps["reserved_pages"] == 0
            assert ps["allocated_pages"] == 0
            assert ps["pending_free_pages"] == 0
            assert all(v == 0 for v in engine.resource_status.values())
            assert any(cid == "http-client-disconnect" for _, cid in cancellations)
    finally:
        _stop_test_server(engine, lifecycle, server, thread)


def test_shutdown_detects_leaked_resources_and_fails_closed(tmp_path: Path) -> None:
    cfg = validate_engine_config(_tiny_config_dict())
    lifecycle = ServiceLifecycle(config_digest=cfg.digest, env_digest=compute_env_digest())

    class LeakyEngine:
        model_spec_id = "a" * 64
        kv_mode = "paged"
        _unhealthy = False
        _draining = False
        _closed = False

        @property
        def memory_plan(self) -> Any:
            return type("Plan", (), {"digest": "b" * 64})()

        @property
        def batching_status(self) -> dict[str, Any]:
            return {"active_requests": 0}

        @property
        def resource_status(self) -> dict[str, int]:
            return {"active_requests": 1, "kv_write_leases": 1}

        @property
        def paged_status(self) -> dict[str, int]:
            return {
                "num_pages": 8,
                "free_pages": 6,
                "reserved_pages": 0,
                "allocated_pages": 2,
                "pending_free_pages": 0,
            }

        @property
        def prefix_cache_status(self) -> None:
            return None

        def close(self, *, timeout: float) -> bool:
            del timeout
            return False

    fake_engine: Any = LeakyEngine()
    server = create_http_server(fake_engine, cfg, lifecycle, host="127.0.0.1", port=0)
    lifecycle.mark_ready()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = str(server.server_address[0]), int(server.server_address[1])
    ctrl_file = tmp_path / "leaky_control.json"
    publish_control_file(ctrl_file, lifecycle.build_control_data(f"http://{host}:{port}"))
    try:
        with pytest.raises(IllmError) as exc:
            shutdown_server(ctrl_file, deadline_s=2.0)
        assert exc.value.code is ErrorCode.ENGINE_UNHEALTHY
        assert lifecycle.state == "UNHEALTHY"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)
        ctrl_file.unlink(missing_ok=True)


def test_cli_local_completions_capture_r1_replay_config_migrate_and_doctor(tmp_path: Path) -> None:
    cap_dir = tmp_path / "r1_cli_cap"
    comp = _run_cli(
        "completions",
        "--model",
        "fixture:tiny-decoder",
        "--prompt",
        "hello",
        "--max-tokens",
        "4",
        "--seed",
        "7",
        "--capture",
        str(cap_dir),
    )
    assert comp.returncode == 0, comp.stderr
    comp_json = json.loads(comp.stdout)
    assert comp_json["illm"]["outcome"] == "FINISHED"
    assert comp_json["illm"]["capture_manifest_digest"] is not None
    assert (cap_dir / "COMPLETE").is_file()

    replay_proc = _run_cli("replay", str(cap_dir), "--mode", "state", "--assert-state-digest")
    assert replay_proc.returncode == 0, replay_proc.stderr
    replay_json = json.loads(replay_proc.stdout)
    assert replay_json["mode"] == "R1"
    assert replay_json["asserted_digests"] is True

    migrated_out = tmp_path / "migrated.yaml"
    mig_proc = _run_cli(
        "config",
        "migrate",
        str(ROOT / "fixtures" / "workloads" / "v08-replay-demo.json"),
        "--from",
        "v0.8",
        "--output",
        str(migrated_out),
    )
    assert mig_proc.returncode == 0, mig_proc.stderr
    loaded_cfg = load_engine_config(migrated_out)
    assert loaded_cfg.schema_version == 1
    assert loaded_cfg.executor_mode == "eager"

    doc_proc = _run_cli("doctor")
    assert doc_proc.returncode == 0, doc_proc.stderr
    doc_json = json.loads(doc_proc.stdout)
    assert doc_json["status"] == "pass"
    assert doc_json["illm_version"] == "1.1.0"

    # Bad HTTP completions flags fail closed
    bad_http = _run_cli(
        "completions",
        "--base-url",
        "http://127.0.0.1:9999",
        "--prompt",
        "hi",
        "--top-k",
        "5",
    )
    assert bad_http.returncode == EXIT_CODE[ErrorCode.INVALID_ARGUMENT]
