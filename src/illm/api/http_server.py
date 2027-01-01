"""Stdlib ThreadingHTTPServer exposing /health/*, /v1/completions (+SSE), and /internal/shutdown."""

from __future__ import annotations

import hmac
import http.client
import json
import math
import os
import re
import secrets
import signal
import threading
import time
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import FrameType
from typing import TYPE_CHECKING, Any, Generator, Iterator, Mapping, NoReturn, cast

from illm.api.service_lifecycle import (
    ServiceLifecycle,
    compute_env_digest,
    is_loopback_base_url,
    parse_loopback_url,
    publish_control_file,
    read_control_file,
    unlink_control_file,
)
from illm.canonical import canonical_json_bytes
from illm.config import (
    EngineConfigV1,
    assert_plain_c_path,
    load_engine_config,
    resolve_v1_1_release_outcome,
    validate_engine_config,
)
from illm.domain.errors import EXIT_CODE, ErrorCode, IllmError
from illm.engine.facade import as_illm_error
from illm.engine.streaming_contracts import (
    GenerationRequest,
    MetadataChunk,
    TerminalChunk,
    TokenChunk,
)
from illm.sampling import SamplingSpec

if TYPE_CHECKING:
    from illm.engine.streaming import Engine

__all__ = [
    "ALLOWED_COMPLETION_FIELDS",
    "IllmThreadingHTTPServer",
    "ParsedCompletionRequest",
    "create_http_server",
    "parse_completion_request",
    "post_completions_http",
    "serve_http",
]

ALLOWED_COMPLETION_FIELDS: frozenset[str] = frozenset({
    "model",
    "prompt",
    "max_tokens",
    "temperature",
    "top_p",
    "seed",
    "stream",
    "n",
    "deadline_s",
})


class _HttpRequestTimeout(Exception):
    """HTTP-layer deadline expiry before response headers are committed."""


class _HttpError(Exception):
    """Structured HTTP error carrying status, wire code, message, and optional headers."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        *,
        details: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        outcome: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.details = dict(details) if details else None
        self.headers = dict(headers) if headers else {}
        self.outcome = outcome

    def to_payload(self) -> dict[str, Any]:
        err: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.outcome is not None:
            err["outcome"] = self.outcome
        if self.details:
            err["details"] = self.details
        return {"error": err}


@dataclass(frozen=True, slots=True)
class ParsedCompletionRequest:
    """Validated /v1/completions payload."""

    model: str
    prompt: str
    max_tokens: int
    temperature: float
    top_p: float
    actual_seed: int
    stream: bool
    deadline_s: float | None
    sampling: SamplingSpec


def _parse_strict_json_object(raw_bytes: bytes, *, source: str) -> dict[str, Any]:
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise _HttpError(400, ErrorCode.INVALID_ARGUMENT.value, f"{source} must be valid UTF-8") from exc

    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in pairs:
            if key in out:
                raise _HttpError(400, ErrorCode.INVALID_ARGUMENT.value, f"duplicate JSON key {key!r}")
            out[key] = value
        return out

    def reject_constant(constant: str) -> NoReturn:
        raise _HttpError(400, ErrorCode.INVALID_ARGUMENT.value, f"non-finite JSON constant {constant!r}")

    try:
        parsed = json.loads(text, object_pairs_hook=unique_object, parse_constant=reject_constant)
    except _HttpError:
        raise
    except (ValueError, TypeError) as exc:
        raise _HttpError(400, ErrorCode.INVALID_ARGUMENT.value, f"malformed JSON body: {exc}") from exc
    if not isinstance(parsed, dict):
        raise _HttpError(400, ErrorCode.INVALID_ARGUMENT.value, "JSON request body must be an object")
    return parsed


def parse_completion_request(
    raw_bytes: bytes,
    *,
    config: EngineConfigV1,
    engine_model_spec_id: str,
) -> ParsedCompletionRequest:
    """Strictly parse and validate a POST /v1/completions JSON body."""
    payload = _parse_strict_json_object(raw_bytes, source="/v1/completions")

    unknown = sorted(set(payload.keys()) - ALLOWED_COMPLETION_FIELDS)
    if unknown:
        raise _HttpError(
            400,
            ErrorCode.INVALID_ARGUMENT.value,
            f"unsupported or unknown request fields: {unknown}",
            details={"unknown_fields": unknown},
        )

    if "model" not in payload:
        raise _HttpError(400, ErrorCode.INVALID_ARGUMENT.value, "missing required field 'model'")
    model = payload["model"]
    if not isinstance(model, str) or not model.strip():
        raise _HttpError(400, ErrorCode.INVALID_ARGUMENT.value, "'model' must be a non-empty string")
    accepted_models = {config.model_alias, config.model, engine_model_spec_id}
    if model not in accepted_models:
        raise _HttpError(
            400,
            ErrorCode.UNSUPPORTED_MODEL.value,
            f"unsupported model {model!r}; expected one of {sorted(accepted_models)}",
            details={"model": model},
        )

    if "prompt" not in payload:
        raise _HttpError(400, ErrorCode.INVALID_ARGUMENT.value, "missing required field 'prompt'")
    prompt = payload["prompt"]
    if not isinstance(prompt, str) or len(prompt) == 0:
        raise _HttpError(400, ErrorCode.INVALID_ARGUMENT.value, "'prompt' must be a non-empty string")

    if "max_tokens" in payload:
        max_tokens = payload["max_tokens"]
        if type(max_tokens) is not int or max_tokens < 1:
            raise _HttpError(400, ErrorCode.INVALID_ARGUMENT.value, "'max_tokens' must be an integer >= 1")
    else:
        max_tokens = 16

    if "temperature" in payload:
        raw_temp = payload["temperature"]
        if isinstance(raw_temp, bool) or not isinstance(raw_temp, (int, float)) or not math.isfinite(raw_temp):
            raise _HttpError(400, ErrorCode.INVALID_ARGUMENT.value, "'temperature' must be a finite number >= 0.0")
        temperature = float(raw_temp)
        if temperature < 0.0:
            raise _HttpError(400, ErrorCode.INVALID_ARGUMENT.value, "'temperature' must be >= 0.0")
    else:
        temperature = 0.0

    if "top_p" in payload:
        raw_top_p = payload["top_p"]
        if isinstance(raw_top_p, bool) or not isinstance(raw_top_p, (int, float)) or not math.isfinite(raw_top_p):
            raise _HttpError(400, ErrorCode.INVALID_ARGUMENT.value, "'top_p' must be a finite number in (0.0, 1.0]")
        top_p = float(raw_top_p)
        if not (0.0 < top_p <= 1.0):
            raise _HttpError(400, ErrorCode.INVALID_ARGUMENT.value, "'top_p' must be in (0.0, 1.0]")
    else:
        top_p = 1.0

    if "seed" in payload and payload["seed"] is not None:
        raw_seed = payload["seed"]
        if type(raw_seed) is not int or not (0 <= raw_seed < (1 << 64)):
            raise _HttpError(400, ErrorCode.INVALID_ARGUMENT.value, "'seed' must be an integer in [0, 2^64 - 1]")
        actual_seed = raw_seed
    else:
        actual_seed = secrets.randbits(64)

    if "stream" in payload:
        stream_val = payload["stream"]
        if type(stream_val) is not bool:
            raise _HttpError(400, ErrorCode.INVALID_ARGUMENT.value, "'stream' must be a boolean")
        stream = stream_val
    else:
        stream = False

    if "n" in payload:
        n_val = payload["n"]
        if type(n_val) is not int or n_val != 1:
            raise _HttpError(400, ErrorCode.INVALID_ARGUMENT.value, "'n' must equal 1 when provided")

    deadline_s: float | None = None
    if "deadline_s" in payload and payload["deadline_s"] is not None:
        raw_deadline = payload["deadline_s"]
        if (
            isinstance(raw_deadline, bool)
            or not isinstance(raw_deadline, (int, float))
            or not math.isfinite(raw_deadline)
            or raw_deadline <= 0.0
        ):
            raise _HttpError(400, ErrorCode.INVALID_ARGUMENT.value, "'deadline_s' must be a finite number > 0.0")
        deadline_s = float(raw_deadline)

    if temperature == 0.0:
        if top_p != 1.0:
            raise _HttpError(
                400,
                ErrorCode.INVALID_ARGUMENT.value,
                "greedy decoding (temperature=0.0) requires top_p=1.0",
            )
        sampling = SamplingSpec(mode="greedy", temperature=0.0, top_k=0, top_p=1.0, actual_seed=actual_seed)
    else:
        sampling = SamplingSpec(mode="sample", temperature=temperature, top_k=0, top_p=top_p, actual_seed=actual_seed)

    return ParsedCompletionRequest(
        model=model,
        prompt=prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        actual_seed=actual_seed,
        stream=stream,
        deadline_s=deadline_s,
        sampling=sampling,
    )


def _openai_finish_reason(finish_reason: str | None) -> str | None:
    if finish_reason == "EOS":
        return "stop"
    if finish_reason == "MAX_NEW_TOKENS":
        return "length"
    return finish_reason


def _map_illm_error_to_http(err: IllmError, *, lifecycle: ServiceLifecycle) -> _HttpError:
    details = err.details or {}
    reason = details.get("reason")
    if (err.code is ErrorCode.OVERLOADED and reason == "ENGINE_DRAINING") or lifecycle.is_draining():
        return _HttpError(
            503,
            ErrorCode.OVERLOADED.value,
            err.message,
            details=details,
        )
    if err.code is ErrorCode.ENGINE_UNHEALTHY or lifecycle.is_unhealthy():
        return _HttpError(
            503,
            ErrorCode.ENGINE_UNHEALTHY.value,
            err.message,
            details=details,
        )
    if err.code is ErrorCode.RESOURCE_EXHAUSTED and reason == "MAX_KV_PAGES_EXCEEDED":
        return _HttpError(
            400,
            ErrorCode.CONTEXT_LIMIT_EXCEEDED.value,
            err.message,
            details=details,
        )
    if err.code in {ErrorCode.OVERLOADED, ErrorCode.ENGINE_BUSY, ErrorCode.RESOURCE_EXHAUSTED}:
        retry_ms = details.get("retry_after_ms", 1000)
        retry_s = 1 if isinstance(retry_ms, bool) or not isinstance(retry_ms, (int, float)) else max(1, math.ceil(float(retry_ms) / 1000.0))
        return _HttpError(
            429,
            err.code.value,
            err.message,
            details=details,
            headers={"Retry-After": str(retry_s)},
        )
    if err.code in {
        ErrorCode.INVALID_ARGUMENT,
        ErrorCode.UNSUPPORTED,
        ErrorCode.UNSUPPORTED_MODEL,
        ErrorCode.UNSUPPORTED_SAMPLING_PARAMETER,
        ErrorCode.CONTEXT_LIMIT_EXCEEDED,
    }:
        return _HttpError(400, err.code.value, err.message, details=details)
    return _HttpError(500, err.code.value, err.message, details=details)


def _read_exact(stream: Any, length: int) -> bytes:
    chunks: list[bytes] = []
    remaining = length
    while remaining > 0:
        piece = stream.read(remaining)
        if not piece:
            raise _HttpError(400, ErrorCode.INVALID_ARGUMENT.value, "request body truncated before Content-Length")
        chunks.append(piece)
        remaining -= len(piece)
    return b"".join(chunks)


@dataclass(slots=True)
class _ServerContext:
    engine: Engine
    config: EngineConfigV1
    lifecycle: ServiceLifecycle
    connection_semaphore: threading.BoundedSemaphore


class IllmThreadingHTTPServer(ThreadingHTTPServer):
    """Loopback ThreadingHTTPServer with daemon worker threads."""

    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_class: type[BaseHTTPRequestHandler],
        *,
        context: _ServerContext,
    ) -> None:
        self.illm_context = context
        super().__init__(server_address, handler_class)


class _IllmRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:
        del format, args
        return

    @property
    def _ctx(self) -> _ServerContext:
        return cast(IllmThreadingHTTPServer, self.server).illm_context

    def _send_json(
        self,
        status: int,
        payload: Mapping[str, Any],
        *,
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        body = canonical_json_bytes(dict(payload)) + b"\n"
        self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        if extra_headers:
            for key, val in extra_headers.items():
                self.send_header(key, val)
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def _send_http_error(self, err: _HttpError) -> None:
        self._send_json(err.status, err.to_payload(), extra_headers=err.headers)

    def _read_bounded_body(self, *, max_bytes: int, allow_empty: bool = False) -> bytes:
        te_headers = self.headers.get_all("Transfer-Encoding") or []
        if te_headers:
            raise _HttpError(
                400,
                ErrorCode.INVALID_ARGUMENT.value,
                "Transfer-Encoding is not supported; send exact Content-Length",
            )
        cl_headers = self.headers.get_all("Content-Length") or []
        if not cl_headers:
            raise _HttpError(411, ErrorCode.INVALID_ARGUMENT.value, "Content-Length header is required")
        if len(cl_headers) > 1:
            raise _HttpError(400, ErrorCode.INVALID_ARGUMENT.value, "multiple Content-Length headers are forbidden")
        raw_cl = cl_headers[0].strip()
        if re.fullmatch(r"[0-9]+", raw_cl) is None:
            raise _HttpError(400, ErrorCode.INVALID_ARGUMENT.value, "Content-Length must be a nonnegative integer")
        content_length = int(raw_cl)
        if content_length > max_bytes:
            raise _HttpError(
                413,
                ErrorCode.CONTEXT_LIMIT_EXCEEDED.value,
                f"request body length {content_length} exceeds max_body_bytes={max_bytes}",
                details={"content_length": content_length, "max_body_bytes": max_bytes},
            )
        if content_length == 0:
            if allow_empty:
                return b""
            raise _HttpError(400, ErrorCode.INVALID_ARGUMENT.value, "request body cannot be empty")
        return _read_exact(self.rfile, content_length)

    def do_GET(self) -> None:
        ctx = self._ctx
        path = self.path.split("?", 1)[0]
        if path == "/health/live":
            self._send_json(
                200,
                {
                    "status": "live",
                    "state": ctx.lifecycle.state,
                    "pid": ctx.lifecycle.pid,
                    "process_generation": ctx.lifecycle.process_generation,
                },
            )
            return
        if path == "/health/ready":
            if ctx.lifecycle.is_ready():
                self._send_json(
                    200,
                    {
                        "status": "ready",
                        "pid": ctx.lifecycle.pid,
                        "process_generation": ctx.lifecycle.process_generation,
                        "config_digest": ctx.lifecycle.config_digest,
                        "env_digest": ctx.lifecycle.env_digest,
                        "model_spec_id": ctx.engine.model_spec_id,
                        "memory_plan_digest": ctx.engine.memory_plan.digest,
                        "kv_mode": ctx.engine.kv_mode,
                        "batching_status": ctx.engine.batching_status,
                    },
                )
            else:
                code = ErrorCode.OVERLOADED.value if ctx.lifecycle.is_draining() else ErrorCode.ENGINE_UNHEALTHY.value
                msg = "server is draining" if ctx.lifecycle.is_draining() else "server is not ready"
                self._send_json(
                    503,
                    {
                        "error": {
                            "code": code,
                            "message": msg,
                            "state": ctx.lifecycle.state,
                        }
                    },
                )
            return
        self._send_json(404, {"error": {"code": ErrorCode.UNSUPPORTED.value, "message": f"unknown GET route {path!r}"}})

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/v1/completions":
            self._handle_completions()
            return
        if path == "/internal/shutdown":
            self._handle_shutdown()
            return
        self._send_json(404, {"error": {"code": ErrorCode.UNSUPPORTED.value, "message": f"unknown POST route {path!r}"}})

    def _handle_shutdown(self) -> None:
        ctx = self._ctx
        token = self.headers.get("X-Illm-Control-Token")
        if not isinstance(token, str) or not hmac.compare_digest(token, ctx.lifecycle.control_token):
            self._send_json(
                403,
                {"error": {"code": ErrorCode.INVALID_ARGUMENT.value, "message": "invalid or missing control token"}},
            )
            return
        try:
            raw_body = self._read_bounded_body(max_bytes=65536, allow_empty=False)
            payload = _parse_strict_json_object(raw_body, source="/internal/shutdown")
        except _HttpError as err:
            self._send_http_error(err)
            return

        if (
            payload.get("process_generation") != ctx.lifecycle.process_generation
            or payload.get("config_digest") != ctx.lifecycle.config_digest
        ):
            self._send_json(
                409,
                {
                    "error": {
                        "code": ErrorCode.TOOLCHAIN_MISMATCH.value,
                        "message": "shutdown process_generation or config_digest mismatch",
                    }
                },
            )
            return

        raw_deadline = payload.get("deadline_s", 60.0)
        if (
            isinstance(raw_deadline, bool)
            or not isinstance(raw_deadline, (int, float))
            or not math.isfinite(raw_deadline)
            or float(raw_deadline) <= 0.0
        ):
            self._send_json(
                400,
                {"error": {"code": ErrorCode.INVALID_ARGUMENT.value, "message": "deadline_s must be finite > 0"}},
            )
            return

        audit = ctx.lifecycle.shutdown_and_verify(ctx.engine, deadline_s=float(raw_deadline))
        if audit.clean:
            self._send_json(
                200,
                {
                    "status": "stopped",
                    "pid": ctx.lifecycle.pid,
                    "process_generation": ctx.lifecycle.process_generation,
                    "clean": True,
                    "audit": audit.to_dict(),
                },
            )
        else:
            self._send_json(
                500,
                {
                    "status": "unhealthy",
                    "pid": ctx.lifecycle.pid,
                    "process_generation": ctx.lifecycle.process_generation,
                    "clean": False,
                    "audit": audit.to_dict(),
                    "error": {
                        "code": ErrorCode.ENGINE_UNHEALTHY.value,
                        "message": "engine shutdown reported leaked or unhealthy state",
                    },
                },
            )
        ctx.lifecycle.stop_requested.set()

    def _write_sse_data(self, payload: Mapping[str, Any]) -> None:
        line = b"data: " + canonical_json_bytes(dict(payload)) + b"\n\n"
        self.wfile.write(line)
        self.wfile.flush()

    def _write_sse_done(self) -> None:
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def _handle_completions(self) -> None:
        ctx = self._ctx
        engine = ctx.engine
        config = ctx.config
        lifecycle = ctx.lifecycle

        if lifecycle.is_draining():
            self._send_json(
                503,
                {
                    "error": {
                        "code": ErrorCode.OVERLOADED.value,
                        "reason": "ENGINE_DRAINING",
                        "message": "server is draining and rejecting new arrivals",
                    }
                },
            )
            return
        if not lifecycle.is_ready():
            self._send_json(
                503,
                {
                    "error": {
                        "code": ErrorCode.ENGINE_UNHEALTHY.value,
                        "message": f"server is not ready (state={lifecycle.state})",
                    }
                },
            )
            return

        request_started = time.monotonic()
        try:
            raw_body = self._read_bounded_body(max_bytes=config.max_body_bytes, allow_empty=False)
            parsed = parse_completion_request(
                raw_body,
                config=config,
                engine_model_spec_id=engine.model_spec_id,
            )
        except _HttpError as err:
            self._send_http_error(err)
            return

        try:
            input_ids = engine._loaded.tokenizer.encode(parsed.prompt, add_bos=None)
        except Exception as exc:
            mapped = _map_illm_error_to_http(as_illm_error(exc), lifecycle=lifecycle)
            self._send_http_error(mapped)
            return

        if len(input_ids) > config.max_prompt_tokens:
            self._send_http_error(
                _HttpError(
                    413,
                    ErrorCode.CONTEXT_LIMIT_EXCEEDED.value,
                    f"prompt tokens ({len(input_ids)}) exceed max_prompt_tokens={config.max_prompt_tokens}",
                    details={"prompt_tokens": len(input_ids), "max_prompt_tokens": config.max_prompt_tokens},
                )
            )
            return
        if parsed.max_tokens > config.max_output_tokens or len(input_ids) + parsed.max_tokens > engine.capacity:
            self._send_http_error(
                _HttpError(
                    400,
                    ErrorCode.CONTEXT_LIMIT_EXCEEDED.value,
                    "prompt plus max_tokens exceeds configured output or context limit",
                    details={
                        "prompt_tokens": len(input_ids),
                        "max_tokens": parsed.max_tokens,
                        "max_output_tokens": config.max_output_tokens,
                        "capacity": engine.capacity,
                    },
                )
            )
            return

        effective_deadline_s = parsed.deadline_s if parsed.deadline_s is not None else config.default_deadline_s
        if effective_deadline_s is not None:
            remaining_s = effective_deadline_s - (time.monotonic() - request_started)
            if remaining_s <= 0.0:
                self._send_http_error(
                    _HttpError(
                        408,
                        "DEADLINE_EXCEEDED",
                        "request deadline exceeded before admission",
                        outcome="DEADLINE_EXCEEDED",
                    )
                )
                return
        else:
            remaining_s = None

        if not ctx.connection_semaphore.acquire(blocking=False):
            self._send_http_error(
                _HttpError(
                    429,
                    ErrorCode.OVERLOADED.value,
                    "max_connections limit reached",
                    details={"max_connections": config.max_connections},
                    headers={"Retry-After": "1"},
                )
            )
            return

        request_id = f"cmpl-{uuid.uuid4().hex}"
        created_ts = int(time.time())
        deadline_fired = threading.Event()
        accepted_event = threading.Event()
        timer: threading.Timer | None = None
        stream_iter: Generator[Any, None, None] | None = None
        headers_sent = False
        terminal_sent = False

        def _on_deadline() -> None:
            deadline_fired.set()
            if accepted_event.is_set():
                try:
                    engine.cancel(request_id, "http-deadline-exceeded")
                except IllmError:
                    pass

        try:
            if remaining_s is not None:
                timer = threading.Timer(remaining_s, _on_deadline)
                timer.daemon = True
                timer.start()

            gen_req = GenerationRequest(
                model_spec_id=engine.model_spec_id,
                max_new_tokens=parsed.max_tokens,
                sampling=parsed.sampling,
                input_token_ids=input_ids,
                request_id=request_id,
                telemetry="metrics",
            )

            wait_deadline = time.monotonic() + config.admission_wait_s
            while True:
                try:
                    stream_iter = engine.stream(gen_req)
                    first_chunk = next(stream_iter)
                    break
                except IllmError as err:
                    if deadline_fired.is_set():
                        raise _HttpRequestTimeout("request deadline exceeded") from err
                    reason = (err.details or {}).get("reason")
                    can_retry = (
                        config.admission_wait_s > 0.0
                        and err.code in {ErrorCode.OVERLOADED, ErrorCode.ENGINE_BUSY}
                        and reason != "ENGINE_DRAINING"
                        and not lifecycle.is_draining()
                        and time.monotonic() < wait_deadline
                    )
                    if can_retry:
                        if stream_iter is not None:
                            stream_iter.close()
                            stream_iter = None
                        time.sleep(min(0.01, max(0.0, wait_deadline - time.monotonic())))
                        continue
                    raise

            if not isinstance(first_chunk, MetadataChunk):
                raise IllmError(ErrorCode.INTERNAL, "engine stream did not begin with MetadataChunk")

            accepted_event.set()
            if deadline_fired.is_set():
                try:
                    engine.cancel(request_id, "http-deadline-exceeded")
                except IllmError:
                    pass
                for chunk in stream_iter:
                    if isinstance(chunk, TerminalChunk):
                        break
                raise _HttpRequestTimeout("request deadline exceeded")

            if parsed.stream:
                self.close_connection = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.flush()
                headers_sent = True

                for chunk in stream_iter:
                    if isinstance(chunk, TokenChunk):
                        try:
                            self._write_sse_data({
                                "id": request_id,
                                "object": "text_completion",
                                "created": created_ts,
                                "model": parsed.model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "text": chunk.text_delta,
                                        "finish_reason": None,
                                    }
                                ],
                            })
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            try:
                                engine.cancel(request_id, "http-client-disconnect")
                            except IllmError:
                                pass
                            return
                    elif isinstance(chunk, TerminalChunk):
                        terminal_sent = True
                        try:
                            self._emit_sse_terminal(
                                chunk,
                                request_id=request_id,
                                created_ts=created_ts,
                                model=parsed.model,
                                deadline_fired=deadline_fired.is_set(),
                            )
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            return
                        return
                if not terminal_sent:
                    terminal_sent = True
                    self._write_sse_data({
                        "id": request_id,
                        "object": "text_completion",
                        "created": created_ts,
                        "model": parsed.model,
                        "error": {
                            "code": ErrorCode.INTERNAL.value,
                            "outcome": "FAILED",
                            "message": "stream ended without TerminalChunk",
                        },
                        "choices": [{"index": 0, "text": "", "finish_reason": "error"}],
                    })
                    self._write_sse_done()
                return

            # Non-streaming path
            terminal: TerminalChunk | None = None
            for chunk in stream_iter:
                if isinstance(chunk, TerminalChunk):
                    terminal = chunk
                    break
            if terminal is None:
                raise IllmError(ErrorCode.INTERNAL, "engine stream ended without TerminalChunk")

            if terminal.outcome == "FINISHED":
                res = terminal.result
                finish_reason = _openai_finish_reason(terminal.finish_reason)
                prompt_tokens = len(res.input_token_ids)
                completion_tokens = len(res.output_token_ids)
                illm_meta: dict[str, Any] = {
                    "request_id": res.request_id,
                    "outcome": terminal.outcome,
                    "finish_reason": terminal.finish_reason,
                    "actual_seed": res.actual_seed,
                    "actual_seed_str": str(res.actual_seed),
                    "sampling_spec_digest": res.sampling_spec_digest,
                }
                if res.execution_path is not None:
                    illm_meta["execution_path"] = res.execution_path
                if res.fallback_reason is not None:
                    illm_meta["fallback_reason"] = res.fallback_reason
                body = {
                    "id": request_id,
                    "object": "text_completion",
                    "created": created_ts,
                    "model": parsed.model,
                    "choices": [
                        {
                            "index": 0,
                            "text": res.text,
                            "finish_reason": finish_reason,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                    },
                    "illm": illm_meta,
                }
                try:
                    self._send_json(200, body)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
                return

            if terminal.outcome == "CANCELLED" and deadline_fired.is_set():
                raise _HttpRequestTimeout("request deadline exceeded")

            if lifecycle.is_draining() or lifecycle.is_unhealthy() or terminal.error_code == ErrorCode.ENGINE_UNHEALTHY.value:
                self._send_http_error(
                    _HttpError(
                        503,
                        terminal.error_code or ErrorCode.ENGINE_UNHEALTHY.value,
                        f"request terminated ({terminal.outcome})",
                        outcome=terminal.outcome,
                    )
                )
                return

            self._send_http_error(
                _HttpError(
                    500,
                    terminal.error_code or terminal.outcome,
                    f"request terminated with outcome={terminal.outcome}",
                    outcome=terminal.outcome,
                )
            )
        except _HttpRequestTimeout as exc:
            if not headers_sent:
                try:
                    self._send_http_error(
                        _HttpError(
                            408,
                            "DEADLINE_EXCEEDED",
                            str(exc),
                            outcome="DEADLINE_EXCEEDED",
                        )
                    )
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
        except IllmError as err:
            if not headers_sent:
                try:
                    self._send_http_error(_map_illm_error_to_http(err, lifecycle=lifecycle))
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
            elif not terminal_sent:
                try:
                    self._write_sse_data({
                        "id": request_id,
                        "object": "text_completion",
                        "created": created_ts,
                        "model": parsed.model,
                        "error": {"code": err.code.value, "outcome": "FAILED", "message": err.message},
                        "choices": [{"index": 0, "text": "", "finish_reason": "error"}],
                    })
                    self._write_sse_done()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
        except (BrokenPipeError, ConnectionResetError, OSError):
            if accepted_event.is_set():
                try:
                    engine.cancel(request_id, "http-client-disconnect")
                except IllmError:
                    pass
        except Exception as exc:
            if not headers_sent:
                try:
                    self._send_http_error(
                        _HttpError(500, ErrorCode.INTERNAL.value, f"internal server error: {type(exc).__name__}")
                    )
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
            elif not terminal_sent:
                try:
                    self._write_sse_data({
                        "id": request_id,
                        "object": "text_completion",
                        "created": created_ts,
                        "model": parsed.model,
                        "error": {
                            "code": ErrorCode.INTERNAL.value,
                            "outcome": "FAILED",
                            "message": f"internal server error: {type(exc).__name__}",
                        },
                        "choices": [{"index": 0, "text": "", "finish_reason": "error"}],
                    })
                    self._write_sse_done()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
        finally:
            if timer is not None:
                timer.cancel()
            if stream_iter is not None:
                close_fn = getattr(stream_iter, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass
            ctx.connection_semaphore.release()

    def _emit_sse_terminal(
        self,
        terminal: TerminalChunk,
        *,
        request_id: str,
        created_ts: int,
        model: str,
        deadline_fired: bool,
    ) -> None:
        if terminal.outcome == "FINISHED":
            res = terminal.result
            prompt_tokens = len(res.input_token_ids)
            completion_tokens = len(res.output_token_ids)
            illm_meta: dict[str, Any] = {
                "request_id": res.request_id,
                "outcome": terminal.outcome,
                "finish_reason": terminal.finish_reason,
                "actual_seed": res.actual_seed,
                "actual_seed_str": str(res.actual_seed),
                "sampling_spec_digest": res.sampling_spec_digest,
            }
            if res.execution_path is not None:
                illm_meta["execution_path"] = res.execution_path
            if res.fallback_reason is not None:
                illm_meta["fallback_reason"] = res.fallback_reason
            self._write_sse_data({
                "id": request_id,
                "object": "text_completion",
                "created": created_ts,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "text": terminal.final_text_delta,
                        "finish_reason": _openai_finish_reason(terminal.finish_reason),
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
                "illm": illm_meta,
            })
            self._write_sse_done()
            return

        if terminal.outcome == "CANCELLED" and deadline_fired:
            self._write_sse_data({
                "id": request_id,
                "object": "text_completion",
                "created": created_ts,
                "model": model,
                "error": {
                    "code": "DEADLINE_EXCEEDED",
                    "outcome": "DEADLINE_EXCEEDED",
                    "message": "request deadline exceeded",
                },
                "choices": [
                    {
                        "index": 0,
                        "text": terminal.final_text_delta,
                        "finish_reason": "deadline_exceeded",
                    }
                ],
            })
            self._write_sse_done()
            return

        err_code = terminal.error_code or terminal.outcome
        finish = "cancelled" if terminal.outcome == "CANCELLED" else "error"
        self._write_sse_data({
            "id": request_id,
            "object": "text_completion",
            "created": created_ts,
            "model": model,
            "error": {
                "code": err_code,
                "outcome": terminal.outcome,
                "message": f"request ended with outcome={terminal.outcome}",
            },
            "choices": [
                {
                    "index": 0,
                    "text": terminal.final_text_delta,
                    "finish_reason": finish,
                }
            ],
        })
        self._write_sse_done()


def create_http_server(
    engine: Engine,
    config: EngineConfigV1,
    lifecycle: ServiceLifecycle,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
) -> IllmThreadingHTTPServer:
    """Bind an IllmThreadingHTTPServer on a loopback address."""
    if not is_loopback_base_url(f"http://{host}:8000"):
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            f"illm serve requires a loopback host (got {host!r})",
            {"host": host},
        )
    if type(port) is not int or not (0 <= port <= 65535):
        raise IllmError(ErrorCode.INVALID_ARGUMENT, f"port must be in [0, 65535], got {port!r}")
    lifecycle.attach_engine(engine)
    context = _ServerContext(
        engine=engine,
        config=config,
        lifecycle=lifecycle,
        connection_semaphore=threading.BoundedSemaphore(config.max_connections),
    )
    server = IllmThreadingHTTPServer((host, port), _IllmRequestHandler, context=context)
    server.request_queue_size = max(16, config.max_connections)
    return server


def _format_base_url(host: str, port: int) -> str:
    if ":" in host and not host.startswith("["):
        return f"http://[{host}]:{port}"
    return f"http://{host}:{port}"


def serve_http(
    *,
    config_path: Path,
    control_file: Path,
    host: str = "127.0.0.1",
    port: int = 0,
    capture_path: Path | None = None,
    capture_profile: str | None = None,
    shutdown_deadline_s: float = 60.0,
    project_root: Path | None = None,
    release_outcome: str | None = None,
) -> int:
    """Run foreground HTTP server, publish control file, and drain/audit on exit."""
    if not is_loopback_base_url(f"http://{host}:8000"):
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            f"--host must be a loopback address (got {host!r})",
            {"host": host},
        )
    if type(port) is not int or not (0 <= port <= 65535):
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "--port must be an integer in [0, 65535]")

    eff_outcome = release_outcome if release_outcome is not None else resolve_v1_1_release_outcome(project_root)
    base_cfg = load_engine_config(config_path, release_outcome=eff_outcome)
    cfg_dict = base_cfg.to_dict()
    if capture_profile is not None:
        cfg_dict["capture_profile"] = capture_profile
    if capture_path is not None:
        plain_cap = assert_plain_c_path(capture_path, label="capture_path", must_exist=False)
        cfg_dict["capture_path"] = str(plain_cap)
    cfg = validate_engine_config(cfg_dict, release_outcome=eff_outcome)
    if cfg.capture_profile == "engine-r1" and cfg.capture_path is None:
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            "capture_profile='engine-r1' requires --capture <dir> or config capture_path",
        )

    plain_control = assert_plain_c_path(control_file, label="control_file", must_exist=False)
    if plain_control.exists() or plain_control.is_symlink():
        raise IllmError(
            ErrorCode.ENGINE_BUSY,
            f"control file already exists: {plain_control}",
            {"control_file": str(plain_control)},
        )

    from illm.engine.streaming import Engine

    engine_kwargs = cfg.engine_kwargs()
    if project_root is not None:
        engine_kwargs["project_root"] = project_root
    engine_kwargs["release_outcome"] = eff_outcome
    engine = Engine(**engine_kwargs)
    env_digest = compute_env_digest()
    lifecycle = ServiceLifecycle(
        config_digest=cfg.digest,
        env_digest=env_digest,
    )
    server: IllmThreadingHTTPServer | None = None
    serve_thread: threading.Thread | None = None
    published_control = False
    audit_clean = False
    prev_sigint: Any = None
    prev_sigterm: Any = None
    installed_signals = False

    try:
        server = create_http_server(engine, cfg, lifecycle, host=host, port=port)
        bound_port = int(server.server_address[1])
        base_url = _format_base_url(host, bound_port)
        lifecycle.mark_ready()

        serve_thread = threading.Thread(target=server.serve_forever, name="illm-http-serve", daemon=True)
        serve_thread.start()

        publish_control_file(plain_control, lifecycle.build_control_data(base_url))
        published_control = True

        if threading.current_thread() is threading.main_thread():
            def _handle_signal(_signum: int, _frame: FrameType | None) -> None:
                lifecycle.begin_draining()

            prev_sigint = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, _handle_signal)
            if hasattr(signal, "SIGTERM"):
                prev_sigterm = signal.getsignal(signal.SIGTERM)
                signal.signal(signal.SIGTERM, _handle_signal)
            installed_signals = True

        while not lifecycle.stop_requested.is_set():
            lifecycle.stop_requested.wait(timeout=0.25)

        audit = lifecycle.shutdown_and_verify(engine, deadline_s=shutdown_deadline_s)
        audit_clean = audit.clean
        return 0 if audit_clean else EXIT_CODE[ErrorCode.ENGINE_UNHEALTHY]
    finally:
        if installed_signals:
            if prev_sigint is not None:
                signal.signal(signal.SIGINT, prev_sigint)
            if prev_sigterm is not None and hasattr(signal, "SIGTERM"):
                signal.signal(signal.SIGTERM, prev_sigterm)
        if server is not None:
            try:
                server.shutdown()
            except Exception:
                pass
            try:
                server.server_close()
            except Exception:
                pass
        if serve_thread is not None and serve_thread.is_alive():
            serve_thread.join(timeout=5.0)
        if not lifecycle.is_draining():
            audit = lifecycle.shutdown_and_verify(engine, deadline_s=shutdown_deadline_s)
            audit_clean = audit.clean
        if published_control:
            unlink_control_file(plain_control)


def _http_error_to_illm_error(status: int, body: bytes) -> IllmError:
    parsed: dict[str, Any] | None = None
    try:
        decoded = json.loads(body.decode("utf-8"))
        if isinstance(decoded, dict):
            parsed = decoded
    except Exception:
        parsed = None
    err_obj = parsed.get("error") if isinstance(parsed, dict) else None
    code_str = err_obj.get("code") if isinstance(err_obj, dict) else None
    message = str(err_obj.get("message")) if isinstance(err_obj, dict) and err_obj.get("message") else f"HTTP {status}"
    details = {"http_status": status, "error": err_obj if isinstance(err_obj, dict) else body.decode("utf-8", errors="replace")}
    if isinstance(code_str, str):
        try:
            return IllmError(ErrorCode(code_str), message, details)
        except ValueError:
            pass
    if status == 408:
        return IllmError(ErrorCode.ENGINE_UNHEALTHY, message, {"http_status": 408, "reason": "DEADLINE_EXCEEDED"})
    if status == 413:
        return IllmError(ErrorCode.CONTEXT_LIMIT_EXCEEDED, message, details)
    if status == 429:
        return IllmError(ErrorCode.OVERLOADED, message, details)
    if status == 503:
        return IllmError(ErrorCode.ENGINE_UNHEALTHY, message, details)
    return IllmError(ErrorCode.INVALID_ARGUMENT, message, details)


def post_completions_http(
    *,
    control_file: Path | None,
    base_url: str | None,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    seed: int | None,
    stream: bool,
    deadline_s: float | None = None,
) -> Iterator[dict[str, Any]]:
    """Call POST /v1/completions against a running server and yield response/SSE JSON objects."""
    if control_file is not None and base_url is not None:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "specify at most one of --control-file and --base-url")
    if control_file is not None:
        ctrl = read_control_file(control_file, expected_env_digest=compute_env_digest(), require_live_pid=True)
        resolved_url = ctrl.base_url
    elif base_url is not None:
        resolved_url = base_url
    else:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "HTTP mode requires --control-file or --base-url")

    host, port = parse_loopback_url(resolved_url)
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": stream,
    }
    if seed is not None:
        payload["seed"] = seed
    if deadline_s is not None:
        payload["deadline_s"] = deadline_s

    raw_body = canonical_json_bytes(payload)
    timeout = max(30.0, (deadline_s or 0.0) + 15.0)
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
        if resp.status != 200:
            err_body = resp.read()
            raise _http_error_to_illm_error(resp.status, err_body)
        if not stream:
            raw_resp = resp.read()
            obj = _parse_strict_json_object(raw_resp, source="POST /v1/completions response")
            yield obj
            return

        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            chunk_obj = _parse_strict_json_object(data_str.encode("utf-8"), source="SSE chunk")
            yield chunk_obj
    except OSError as exc:
        raise IllmError(ErrorCode.ENGINE_UNHEALTHY, f"HTTP request failed: {exc}") from exc
    finally:
        conn.close()
