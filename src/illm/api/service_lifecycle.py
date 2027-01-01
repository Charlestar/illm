"""V1.0 server lifecycle state machine, atomic control file, readiness, and shutdown."""

from __future__ import annotations

import ctypes
import http.client
import ipaddress
import json
import math
import os
import platform
import re
import secrets
import sys
import threading
import time
import urllib.parse
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, NoReturn

import illm
from illm.canonical import canonical_json_bytes, sha256_json
from illm.config import assert_plain_c_path, parse_json_in_yaml
from illm.domain.errors import ErrorCode, IllmError

__all__ = [
    "CONTROL_FILE_SCHEMA_VERSION",
    "ControlFileData",
    "SERVER_STATES",
    "ServiceLifecycle",
    "ShutdownAudit",
    "compute_env_digest",
    "is_loopback_base_url",
    "is_pid_alive",
    "parse_loopback_url",
    "publish_control_file",
    "read_control_file",
    "shutdown_server",
    "unlink_control_file",
    "wait_for_server_ready",
]

CONTROL_FILE_SCHEMA_VERSION = 1
SERVER_STATES: tuple[str, ...] = ("STARTING", "READY", "DRAINING", "STOPPED", "UNHEALTHY")

_HEX64_RE = re.compile(r"[0-9a-f]{64}")
_HEX32_RE = re.compile(r"[0-9a-f]{32}")
_CONTROL_FILE_FIELDS: frozenset[str] = frozenset({
    "schema_version",
    "pid",
    "process_generation",
    "config_digest",
    "env_digest",
    "base_url",
    "control_token",
})


def compute_env_digest(
    *,
    python_executable: str | None = None,
    python_version: str | None = None,
    illm_version: str | None = None,
    environment_id: str | None = None,
    lock_digest: str | None = None,
    model_cache_root: str | None = None,
) -> str:
    """Compute canonical SHA-256 digest binding the active runtime environment."""
    exe = python_executable if python_executable is not None else str(Path(sys.executable).resolve())
    py_ver = python_version if python_version is not None else platform.python_version()
    pkg_ver = illm_version if illm_version is not None else illm.__version__
    env_id = environment_id if environment_id is not None else os.environ.get("ILLM_ENVIRONMENT_ID", "")
    lock_dig = lock_digest if lock_digest is not None else os.environ.get("ILLM_LOCK_DIGEST", "")
    cache_root = model_cache_root if model_cache_root is not None else os.environ.get("ILLM_MODEL_CACHE_ROOT", "")
    return sha256_json({
        "python_executable": exe,
        "python_version": py_ver,
        "illm_version": pkg_ver,
        "environment_id": env_id,
        "lock_digest": lock_dig,
        "model_cache_root": cache_root,
    })


def parse_loopback_url(base_url: str) -> tuple[str, int]:
    """Validate and extract ``(host, port)`` from a strict loopback HTTP URL."""
    if not isinstance(base_url, str) or not base_url or any(ch.isspace() for ch in base_url):
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "base_url must be a valid loopback HTTP URL")
    parsed = urllib.parse.urlsplit(base_url)
    if (
        parsed.scheme != "http"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            "base_url must be a plain http://<loopback>:<port> URL",
            {"base_url": base_url},
        )
    host = parsed.hostname
    try:
        port = parsed.port
    except ValueError as exc:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "base_url port is invalid", {"base_url": base_url}) from exc
    if host is None or port is None or not (1 <= port <= 65535):
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "base_url must include a valid loopback host and port")
    if host.lower() != "localhost":
        try:
            addr = ipaddress.ip_address(host)
        except ValueError as exc:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "base_url host must be localhost or a loopback IP address",
                {"host": host},
            ) from exc
        if not addr.is_loopback:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "base_url host must be loopback",
                {"host": host},
            )
    return host, port


def is_loopback_base_url(base_url: str) -> bool:
    """Return True if ``base_url`` is a valid plain loopback HTTP URL."""
    try:
        parse_loopback_url(base_url)
        return True
    except IllmError:
        return False


def is_pid_alive(pid: int) -> bool:
    """Best-effort liveness check for a local process ID (rejects zombies)."""
    if type(pid) is not int or pid <= 0:
        return False
    if os.name == "nt":
        process_query_limited = 0x1000
        still_active = 259
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            return False
        kernel32 = windll.kernel32
        handle = kernel32.OpenProcess(process_query_limited, False, pid)
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return int(exit_code.value) == still_active
        finally:
            kernel32.CloseHandle(handle)

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False

    proc_stat = Path(f"/proc/{pid}/stat")
    if proc_stat.is_file():
        try:
            stat_text = proc_stat.read_text(encoding="utf-8", errors="replace")
            rparen = stat_text.rfind(")")
            if rparen != -1:
                fields = stat_text[rparen + 2 :].split()
                if fields and fields[0] == "Z":
                    return False
        except OSError:
            pass
    return True


@dataclass(frozen=True, slots=True)
class ControlFileData:
    """Validated schema-1 server control file."""

    schema_version: int
    pid: int
    process_generation: str
    config_digest: str
    env_digest: str
    base_url: str
    control_token: str

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != CONTROL_FILE_SCHEMA_VERSION:
            raise IllmError(
                ErrorCode.UNSUPPORTED_SCHEMA,
                f"unsupported control file schema_version: {self.schema_version!r}",
            )
        if type(self.pid) is not int or self.pid <= 0:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "control file pid must be a positive integer")
        if not isinstance(self.process_generation, str) or _HEX32_RE.fullmatch(self.process_generation) is None:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "control file process_generation must be 32-hex")
        for field_name in ("config_digest", "env_digest", "control_token"):
            val = getattr(self, field_name)
            if not isinstance(val, str) or _HEX64_RE.fullmatch(val) is None:
                raise IllmError(ErrorCode.INVALID_ARGUMENT, f"control file {field_name} must be 64-hex")
        parse_loopback_url(self.base_url)

    def to_dict(self) -> dict[str, Any]:
        """Serialize control file payload."""
        return asdict(self)


def publish_control_file(control_file: Path, data: ControlFileData) -> Path:
    """Atomically and exclusively publish a control file with 0o600 permissions.

    Never overwrites an existing control file (prevents stale TOCTOU overwrite).
    """
    destination = assert_plain_c_path(control_file, label="control_file", must_exist=False)
    if destination.exists() or destination.is_symlink():
        raise IllmError(
            ErrorCode.ENGINE_BUSY,
            f"control file already exists: {destination}",
            {"control_file": str(destination)},
        )
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            f"unable to create control file directory: {destination.parent}",
        ) from exc
    destination = assert_plain_c_path(destination, label="control_file", must_exist=False)
    if destination.exists() or destination.is_symlink():
        raise IllmError(
            ErrorCode.ENGINE_BUSY,
            f"control file already exists: {destination}",
            {"control_file": str(destination)},
        )

    payload = canonical_json_bytes(data.to_dict()) + b"\n"
    temp_path = destination.with_name(f".{destination.name}.tmp-{os.getpid()}-{secrets.token_hex(12)}")
    fd: int | None = None
    owns_temp = False
    try:
        fd = os.open(str(temp_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        owns_temp = True
        view = memoryview(payload)
        while view:
            written = os.write(fd, view)
            if written <= 0:
                raise OSError("short write while writing control file")
            view = view[written:]
        os.fsync(fd)
        os.close(fd)
        fd = None
        if os.name == "posix":
            os.chmod(temp_path, 0o600)
        destination = assert_plain_c_path(destination, label="control_file", must_exist=False)
        try:
            os.link(temp_path, destination)
        except FileExistsError as exc:
            raise IllmError(
                ErrorCode.ENGINE_BUSY,
                f"control file already exists: {destination}",
                {"control_file": str(destination)},
            ) from exc
    except IllmError:
        raise
    except OSError as exc:
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            f"failed to publish control file: {exc}",
            {"control_file": str(destination)},
        ) from exc
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        if owns_temp:
            temp_path.unlink(missing_ok=True)
    return destination


def unlink_control_file(control_file: Path) -> None:
    """Safely unlink an owned plain control file if present."""
    plain = assert_plain_c_path(control_file, label="control_file", must_exist=False)
    try:
        plain.unlink(missing_ok=True)
    except OSError:
        pass


def read_control_file(
    control_file: Path,
    *,
    expected_env_digest: str | None = None,
    require_live_pid: bool = True,
) -> ControlFileData:
    """Read, parse, and validate a control file (fail closed on stale/tampered state)."""
    plain = assert_plain_c_path(control_file, label="control_file", must_exist=True)
    try:
        raw_text = plain.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            f"unable to read control file: {plain}",
            {"control_file": str(plain)},
        ) from exc
    parsed = parse_json_in_yaml(raw_text, source=str(plain))
    if "schema_version" not in parsed:
        raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "control file missing schema_version")
    if type(parsed["schema_version"]) is not int or parsed["schema_version"] != CONTROL_FILE_SCHEMA_VERSION:
        raise IllmError(
            ErrorCode.UNSUPPORTED_SCHEMA,
            f"unsupported control file schema_version: {parsed['schema_version']!r}",
        )
    if set(parsed.keys()) != _CONTROL_FILE_FIELDS:
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            "control file fields do not match schema v1",
            {
                "missing": sorted(_CONTROL_FILE_FIELDS - set(parsed.keys())),
                "extra": sorted(set(parsed.keys()) - _CONTROL_FILE_FIELDS),
            },
        )
    data = ControlFileData(
        schema_version=parsed["schema_version"],
        pid=parsed["pid"],
        process_generation=parsed["process_generation"],
        config_digest=parsed["config_digest"],
        env_digest=parsed["env_digest"],
        base_url=parsed["base_url"],
        control_token=parsed["control_token"],
    )
    if expected_env_digest is not None and data.env_digest != expected_env_digest:
        raise IllmError(
            ErrorCode.TOOLCHAIN_MISMATCH,
            "control file env_digest does not match current environment",
            {"expected_env_digest": expected_env_digest, "actual_env_digest": data.env_digest},
        )
    if require_live_pid and not is_pid_alive(data.pid):
        raise IllmError(
            ErrorCode.ENGINE_UNHEALTHY,
            "control file references a dead process (stale control file)",
            {"pid": data.pid, "reason": "STALE_CONTROL_FILE"},
        )
    return data


@dataclass(frozen=True, slots=True)
class ShutdownAudit:
    """Result of engine close and resource leak verification on shutdown."""

    clean: bool
    close_ok: bool
    unhealthy: bool
    resource_status: dict[str, int]
    paged_status: dict[str, int] | None
    prefix_cache_status: dict[str, Any] | None
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize shutdown audit."""
        return {
            "clean": self.clean,
            "close_ok": self.close_ok,
            "unhealthy": self.unhealthy,
            "resource_status": dict(self.resource_status),
            "paged_status": dict(self.paged_status) if self.paged_status is not None else None,
            "prefix_cache_status": dict(self.prefix_cache_status) if self.prefix_cache_status is not None else None,
            "reasons": list(self.reasons),
        }


class ServiceLifecycle:
    """Thread-safe server lifecycle state machine and resource-audit coordinator."""

    def __init__(
        self,
        *,
        pid: int | None = None,
        process_generation: str | None = None,
        config_digest: str,
        env_digest: str,
        control_token: str | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._shutdown_lock = threading.Lock()
        self._state = "STARTING"
        self._pid = os.getpid() if pid is None else pid
        self._process_generation = uuid.uuid4().hex if process_generation is None else process_generation
        self._config_digest = config_digest
        self._env_digest = env_digest
        self._control_token = secrets.token_hex(32) if control_token is None else control_token
        self._unhealthy_reason: str | None = None
        self._shutdown_audit: ShutdownAudit | None = None
        self._stop_requested = threading.Event()
        self._engine: Any = None

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def pid(self) -> int:
        return self._pid

    @property
    def process_generation(self) -> str:
        return self._process_generation

    @property
    def config_digest(self) -> str:
        return self._config_digest

    @property
    def env_digest(self) -> str:
        return self._env_digest

    @property
    def control_token(self) -> str:
        return self._control_token

    @property
    def unhealthy_reason(self) -> str | None:
        with self._lock:
            return self._unhealthy_reason

    @property
    def stop_requested(self) -> threading.Event:
        return self._stop_requested

    def attach_engine(self, engine: Any) -> None:
        """Bind the managed Engine instance."""
        with self._lock:
            self._engine = engine

    def mark_ready(self) -> None:
        """Transition STARTING -> READY if healthy and not draining."""
        with self._lock:
            if self._state == "STARTING":
                self._state = "READY"

    def begin_draining(self) -> None:
        """Transition STARTING|READY -> DRAINING and signal shutdown."""
        with self._lock:
            if self._state in {"STARTING", "READY"}:
                self._state = "DRAINING"
            self._stop_requested.set()

    def mark_unhealthy(self, reason: str) -> None:
        """Transition to UNHEALTHY fail-stop state."""
        with self._lock:
            if self._state != "STOPPED":
                self._state = "UNHEALTHY"
            self._unhealthy_reason = reason

    def is_draining(self) -> bool:
        """Return True when draining or stopped."""
        with self._lock:
            if self._state in {"DRAINING", "STOPPED"}:
                return True
            engine = self._engine
        return bool(engine is not None and getattr(engine, "_draining", False))

    def is_unhealthy(self) -> bool:
        """Return True if lifecycle or engine is unhealthy."""
        with self._lock:
            if self._state == "UNHEALTHY":
                return True
            engine = self._engine
        return bool(engine is not None and getattr(engine, "_unhealthy", False))

    def is_ready(self) -> bool:
        """Return True strictly when READY and engine is healthy, non-draining, and open."""
        with self._lock:
            if self._state != "READY":
                return False
            engine = self._engine
        if engine is None:
            return False
        return (
            not bool(getattr(engine, "_unhealthy", False))
            and not bool(getattr(engine, "_draining", False))
            and not bool(getattr(engine, "_closed", False))
        )

    def build_control_data(self, base_url: str) -> ControlFileData:
        """Build ControlFileData matching this lifecycle identity."""
        return ControlFileData(
            schema_version=CONTROL_FILE_SCHEMA_VERSION,
            pid=self._pid,
            process_generation=self._process_generation,
            config_digest=self._config_digest,
            env_digest=self._env_digest,
            base_url=base_url,
            control_token=self._control_token,
        )

    def shutdown_and_verify(self, engine: Any, *, deadline_s: float) -> ShutdownAudit:
        """Idempotently drain, close engine, and audit all KV/prefix/request resources."""
        self.begin_draining()
        with self._shutdown_lock:
            if self._shutdown_audit is not None:
                return self._shutdown_audit
            reasons: list[str] = []
            close_ok = False
            try:
                close_ok = bool(engine.close(timeout=float(deadline_s)))
                if not close_ok:
                    reasons.append("ENGINE_CLOSE_RETURNED_FALSE")
            except Exception as exc:
                reasons.append(f"ENGINE_CLOSE_RAISED:{type(exc).__name__}")
                close_ok = False

            unhealthy = bool(getattr(engine, "_unhealthy", False))
            if unhealthy:
                reasons.append("ENGINE_UNHEALTHY")

            res_status_raw = getattr(engine, "resource_status", {})
            res_status = {str(k): int(v) for k, v in dict(res_status_raw).items()}
            leaked_resources = {k: v for k, v in res_status.items() if v != 0}
            if leaked_resources:
                reasons.append(f"RESOURCE_LEAK:{sorted(leaked_resources)}")

            paged_raw = getattr(engine, "paged_status", None)
            paged_status: dict[str, int] | None = None
            if paged_raw is not None:
                paged_status = {str(k): int(v) for k, v in dict(paged_raw).items()}
                paged_store = getattr(engine, "_paged_store", None)
                store_closed = bool(paged_store is not None and getattr(paged_store, "_closed", False))
                if (
                    paged_status.get("reserved_pages", 0) != 0
                    or paged_status.get("allocated_pages", 0) != 0
                    or paged_status.get("pending_free_pages", 0) != 0
                    or (not store_closed and paged_status.get("free_pages") != paged_status.get("num_pages"))
                ):
                    reasons.append("PAGED_KV_PAGES_NOT_RECLAIMED")

            prefix_raw = getattr(engine, "prefix_cache_status", None)
            prefix_status: dict[str, Any] | None = dict(prefix_raw) if prefix_raw is not None else None
            if prefix_status is not None:
                if prefix_status.get("cached_pages", 0) != 0 or prefix_status.get("drain_clean") is not True:
                    reasons.append("PREFIX_CACHE_NOT_DRAINED")

            clean = len(reasons) == 0
            audit = ShutdownAudit(
                clean=clean,
                close_ok=close_ok,
                unhealthy=unhealthy,
                resource_status=res_status,
                paged_status=paged_status,
                prefix_cache_status=prefix_status,
                reasons=tuple(reasons),
            )
            with self._lock:
                self._shutdown_audit = audit
                if clean:
                    self._state = "STOPPED"
                else:
                    self._state = "UNHEALTHY"
                    self._unhealthy_reason = ";".join(reasons)
            return audit


def _http_json_request(
    host: str,
    port: int,
    method: str,
    path: str,
    *,
    headers: Mapping[str, str] | None = None,
    body: Mapping[str, Any] | None = None,
    timeout_s: float = 5.0,
) -> tuple[int, dict[str, Any] | None]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
    try:
        req_headers = dict(headers or {})
        raw_body: bytes | None = None
        if body is not None:
            raw_body = canonical_json_bytes(dict(body))
            req_headers.setdefault("Content-Type", "application/json")
            req_headers["Content-Length"] = str(len(raw_body))
        conn.request(method, path, body=raw_body, headers=req_headers)
        resp = conn.getresponse()
        raw_resp = resp.read()
        if not raw_resp:
            return resp.status, None
        try:
            decoded = parse_json_in_yaml(raw_resp.decode("utf-8"), source=f"{method} {path}")
        except (IllmError, UnicodeDecodeError):
            decoded = None
        return resp.status, decoded
    finally:
        conn.close()


def _validate_positive_finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0.0:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, f"{name} must be a finite positive number")
    return float(value)


def wait_for_server_ready(
    control_file: Path,
    *,
    timeout_s: float = 180.0,
    poll_interval_s: float = 0.05,
) -> dict[str, Any]:
    """Wait for ``control_file`` and ``GET /health/ready`` 200 with verified identity."""
    eff_timeout = _validate_positive_finite(timeout_s, "timeout_s")
    eff_poll = _validate_positive_finite(poll_interval_s, "poll_interval_s")
    plain_path = assert_plain_c_path(control_file, label="control_file", must_exist=False)
    local_env_digest = compute_env_digest()
    deadline = time.monotonic() + eff_timeout

    ctrl: ControlFileData | None = None
    while True:
        if ctrl is None:
            if not plain_path.exists() and not plain_path.is_symlink():
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise IllmError(
                        ErrorCode.ENGINE_UNHEALTHY,
                        "timed out waiting for server control file",
                        {"reason": "WAIT_READY_TIMEOUT", "control_file": str(plain_path)},
                    )
                time.sleep(min(eff_poll, remaining))
                continue
            ctrl = read_control_file(
                plain_path,
                expected_env_digest=local_env_digest,
                require_live_pid=True,
            )

        host, port = parse_loopback_url(ctrl.base_url)
        remaining = deadline - time.monotonic()
        req_timeout = max(0.2, min(2.0, remaining if remaining > 0.0 else 0.2))
        try:
            status, payload = _http_json_request(host, port, "GET", "/health/ready", timeout_s=req_timeout)
        except OSError:
            status, payload = 0, None

        if status == 200:
            if payload is None or payload.get("status") != "ready":
                raise IllmError(
                    ErrorCode.ENGINE_UNHEALTHY,
                    "server /health/ready returned malformed 200 payload",
                    {"payload": payload},
                )
            if (
                payload.get("pid") != ctrl.pid
                or payload.get("process_generation") != ctrl.process_generation
                or payload.get("config_digest") != ctrl.config_digest
                or payload.get("env_digest") != ctrl.env_digest
            ):
                raise IllmError(
                    ErrorCode.TOOLCHAIN_MISMATCH,
                    "server /health/ready identity does not match control file",
                    {
                        "control_pid": ctrl.pid,
                        "ready_pid": payload.get("pid"),
                        "control_generation": ctrl.process_generation,
                        "ready_generation": payload.get("process_generation"),
                    },
                )
            return payload

        if not is_pid_alive(ctrl.pid):
            raise IllmError(
                ErrorCode.ENGINE_UNHEALTHY,
                "server process exited before becoming ready",
                {"pid": ctrl.pid, "reason": "SERVER_EXITED"},
            )
        if status == 503 and isinstance(payload, Mapping):
            err_obj = payload.get("error")
            if isinstance(err_obj, Mapping) and err_obj.get("state") in {"UNHEALTHY", "STOPPED"}:
                raise IllmError(
                    ErrorCode.ENGINE_UNHEALTHY,
                    f"server entered terminal state {err_obj.get('state')!r} before ready",
                    {"state": err_obj.get("state"), "error": dict(err_obj)},
                )

        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise IllmError(
                ErrorCode.ENGINE_UNHEALTHY,
                "timed out waiting for server /health/ready",
                {"reason": "WAIT_READY_TIMEOUT", "base_url": ctrl.base_url, "last_status": status},
            )
        time.sleep(min(eff_poll, remaining))


def _raise_shutdown_failure(message: str, details: Mapping[str, Any] | None = None) -> NoReturn:
    raise IllmError(ErrorCode.ENGINE_UNHEALTHY, message, details)


def shutdown_server(
    control_file: Path,
    *,
    deadline_s: float = 60.0,
    poll_interval_s: float = 0.05,
) -> dict[str, Any]:
    """Authenticate shutdown via control file, drain/stop server, and verify clean exit."""
    eff_deadline = _validate_positive_finite(deadline_s, "deadline_s")
    eff_poll = _validate_positive_finite(poll_interval_s, "poll_interval_s")
    plain_path = assert_plain_c_path(control_file, label="control_file", must_exist=True)
    ctrl = read_control_file(
        plain_path,
        expected_env_digest=compute_env_digest(),
        require_live_pid=True,
    )
    host, port = parse_loopback_url(ctrl.base_url)

    http_timeout = max(eff_deadline + 10.0, 15.0)
    try:
        status, payload = _http_json_request(
            host,
            port,
            "POST",
            "/internal/shutdown",
            headers={"X-Illm-Control-Token": ctrl.control_token},
            body={
                "process_generation": ctrl.process_generation,
                "config_digest": ctrl.config_digest,
                "deadline_s": eff_deadline,
            },
            timeout_s=http_timeout,
        )
    except OSError as exc:
        _raise_shutdown_failure(
            f"failed to send /internal/shutdown to server: {exc}",
            {"pid": ctrl.pid, "base_url": ctrl.base_url},
        )

    if status != 200 or not isinstance(payload, Mapping) or payload.get("clean") is not True:
        _raise_shutdown_failure(
            "server reported failed or unclean shutdown",
            {"status": status, "payload": dict(payload) if isinstance(payload, Mapping) else payload},
        )

    same_process = ctrl.pid == os.getpid()
    exit_deadline = time.monotonic() + eff_deadline + 10.0
    while True:
        alive = False if same_process else is_pid_alive(ctrl.pid)
        exists = plain_path.exists() or plain_path.is_symlink()
        if not alive and not exists:
            return {
                "schema_version": 1,
                "status": "stopped",
                "pid": ctrl.pid,
                "process_generation": ctrl.process_generation,
                "clean": True,
            }
        remaining = exit_deadline - time.monotonic()
        if remaining <= 0.0:
            _raise_shutdown_failure(
                "server did not exit and unlink control file before shutdown deadline",
                {"pid": ctrl.pid, "pid_alive": alive, "control_file_exists": exists},
            )
        time.sleep(min(eff_poll, remaining))
