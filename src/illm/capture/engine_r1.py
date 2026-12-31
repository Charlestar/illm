"""V0.8 Capture Bundle v1 writer, hostile-bundle reader, quotas, and privacy modes."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import secrets
import stat
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, NoReturn, Sequence, cast

from illm.canonical import canonical_json_bytes, sha256_file, sha256_json
from illm.domain.batched_events import (
    BatchedEvent,
    BatchedEventKind,
    EVENT_CATALOG_V03,
    EVENT_ENVELOPE_VERSION_V03,
    validate_no_forbidden_v07_keys,
)
from illm.domain.errors import ErrorCode, IllmError
from illm.domain.streaming_events import thaw_metadata, validate_metadata
from illm.observability.trace_export import export_chrome_trace
from illm.replay.state_v1 import (
    DIGEST_SCHEMA_VERSION_V1,
    EngineCheckpointV1,
    STATE_SCHEMA_VERSION_V1,
    StateDeltaV1,
)

__all__ = [
    "CAPTURE_BUNDLE_VERSION_V1",
    "COMPRESSION_NONE",
    "CaptureQuotaConfig",
    "ENCODING_JSON",
    "ENGINE_R0_CAPTURE_KIND",
    "ENGINE_R1_CAPTURE_KIND",
    "EngineR1CaptureBundle",
    "EngineR1CaptureSession",
]

CAPTURE_BUNDLE_VERSION_V1 = 1
ENGINE_R1_CAPTURE_KIND = "engine_r1_v1"
ENGINE_R0_CAPTURE_KIND = "engine_r0_v1"
ENCODING_JSON = "json"
COMPRESSION_NONE = "none"

VALID_PRIVACY_MODES = frozenset({"metadata_only", "equality_only"})
VALID_CAPTURE_KINDS = frozenset({ENGINE_R1_CAPTURE_KIND, ENGINE_R0_CAPTURE_KIND})
VALID_REPLAY_CAPABILITIES = frozenset({"R1", "R0", "NON_REPLAYABLE"})
PRIVACY_WARNING_EQUALITY_ONLY = "equality_only leaks token length and repetition patterns"

DEFAULT_MAX_TOTAL_BUNDLE_BYTES = 256 * 1024 * 1024
DEFAULT_MAX_LINE_BYTES = 8 * 1024 * 1024
DEFAULT_MAX_COLLECTION_LEN = 100_000
DEFAULT_MAX_NESTING_DEPTH = 32

_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
_HMAC_RE = re.compile(r"^hmac:[0-9a-f]{64}$")
_EMPTY_STATE_SENTINEL_DIGEST = sha256_json({"state": None})

_EXTRA_FORBIDDEN_PRIVATE_KEYS = frozenset({
    "raw_prompt",
    "raw_output",
    "secret_key",
    "ephemeral_key",
    "private_key",
})
_EQUALITY_ONLY_ONLY_KEYS = frozenset({
    "input_token_hmacs",
    "edge_equality_hmac",
})

_MANIFEST_REQUIRED_KEYS = frozenset({
    "capture_bundle_version",
    "capture_kind",
    "encoding",
    "compression",
    "created_at_utc",
    "finalized",
    "replayable",
    "replay_capability",
    "non_replayable_reasons",
    "truncated",
    "truncation_reason",
    "critical_event_drop_count",
    "noncritical_event_drop_count",
    "privacy_mode",
    "event_envelope_version",
    "event_catalog",
    "state_schema_version",
    "digest_schema_version",
    "identity",
    "quotas",
    "checkpoint_interval_steps",
    "step_count",
    "event_count",
    "delta_count",
    "checkpoint_count",
    "initial_state_digest",
    "final_state_digest",
    "checksums_sha256",
    "files",
    "manifest_digest",
})
_MANIFEST_OPTIONAL_KEYS = frozenset({"privacy_warning"})

_REQUIRED_BUNDLE_FILES = frozenset({
    "engine-config.json",
    "environment.json",
    "workload.json",
    "model-graph.json",
    "replay-manifest.json",
    "checkpoints/checkpoint-index.json",
    "state-deltas.jsonl",
    "state-digests.jsonl",
    "events.jsonl",
    "metrics.jsonl",
    "trace.json",
    "output-summary.json",
})

_CONTROL_FILES = frozenset({"manifest.json", "checksums.txt", "COMPLETE", "INCOMPLETE"})


def _fail(
    message: str,
    code: ErrorCode = ErrorCode.CAPTURE_CORRUPT,
    details: Mapping[str, Any] | None = None,
) -> NoReturn:
    raise IllmError(code, message, details)


def _is_link_or_reparse(path: Path) -> bool:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    except OSError as exc:
        _fail("capture path is unreadable", details={"path": str(path)})
        raise exc  # pragma: no cover
    attributes = int(getattr(info, "st_file_attributes", 0))
    return stat.S_ISLNK(info.st_mode) or bool(attributes & 0x400)


def _check_plain_path(path: Path, *, argument: bool = False) -> Path:
    err_code = ErrorCode.INVALID_ARGUMENT if argument else ErrorCode.CAPTURE_CORRUPT
    absolute = Path(os.path.abspath(os.fspath(path)))
    for candidate in (absolute, *absolute.parents):
        try:
            info = candidate.lstat()
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise IllmError(err_code, "capture path is unreadable", {"path": str(candidate)}) from exc
        attributes = int(getattr(info, "st_file_attributes", 0))
        if stat.S_ISLNK(info.st_mode) or bool(attributes & 0x400):
            raise IllmError(
                err_code,
                "capture path cannot contain symbolic links or reparse points",
                {"path": str(candidate)},
            )
    return absolute


def _validate_relpath(relpath: str) -> str:
    if not isinstance(relpath, str) or not relpath:
        _fail("bundle relative path must be a nonempty string")
    if "\x00" in relpath or "\\" in relpath:
        _fail("bundle relative path contains forbidden characters", details={"path": relpath})
    if relpath.startswith("/") or relpath.endswith("/"):
        _fail("bundle relative path cannot be absolute or directory-terminated", details={"path": relpath})
    if len(relpath) >= 2 and relpath[1] == ":":
        _fail("bundle relative path cannot contain a drive prefix", details={"path": relpath})
    parts = relpath.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        _fail("bundle relative path contains traversal segments", details={"path": relpath})
    return relpath


def _safe_bundle_child(root_resolved: Path, relpath: str) -> Path:
    clean = _validate_relpath(relpath)
    candidate = root_resolved
    for part in clean.split("/"):
        candidate = candidate / part
        if _is_link_or_reparse(candidate):
            _fail("bundle artifact cannot be a symlink or reparse point", details={"path": clean})
    resolved = candidate.resolve()
    if resolved == root_resolved or not resolved.is_relative_to(root_resolved):
        _fail("bundle relative path escapes bundle root", details={"path": clean})
    return resolved


def _atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}-{threading_ident()}")
    try:
        with temporary.open("wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def threading_ident() -> int:
    import threading

    return threading.get_ident()


def _check_json_limits(
    value: Any,
    *,
    artifact: str,
    max_collection_len: int,
    max_nesting_depth: int,
) -> None:
    stack: list[tuple[Any, int]] = [(value, 1)]
    while stack:
        current, depth = stack.pop()
        if depth > max_nesting_depth:
            _fail(
                "bundle JSON exceeds maximum nesting depth",
                details={"artifact": artifact, "max_nesting_depth": max_nesting_depth},
            )
        if isinstance(current, dict):
            if len(current) > max_collection_len:
                _fail(
                    "bundle JSON object exceeds maximum collection length",
                    details={"artifact": artifact, "max_collection_len": max_collection_len},
                )
            for item in current.values():
                if isinstance(item, (dict, list)):
                    stack.append((item, depth + 1))
        elif isinstance(current, list):
            if len(current) > max_collection_len:
                _fail(
                    "bundle JSON array exceeds maximum collection length",
                    details={"artifact": artifact, "max_collection_len": max_collection_len},
                )
            for item in current:
                if isinstance(item, (dict, list)):
                    stack.append((item, depth + 1))


def _decode_json_strict(
    text: str,
    *,
    artifact: str,
    max_collection_len: int = DEFAULT_MAX_COLLECTION_LEN,
    max_nesting_depth: int = DEFAULT_MAX_NESTING_DEPTH,
) -> Any:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, val in pairs:
            if key in result:
                _fail("duplicate JSON field in bundle", details={"artifact": artifact, "field": key})
            result[key] = val
        return result

    def reject_constant(val: str) -> NoReturn:
        _fail("non-finite JSON constant in bundle", details={"artifact": artifact, "value": val})

    try:
        parsed = json.loads(text, object_pairs_hook=unique, parse_constant=reject_constant)
    except IllmError:
        raise
    except RecursionError as exc:
        raise IllmError(
            ErrorCode.CAPTURE_CORRUPT,
            "bundle JSON exceeds maximum nesting depth",
            {"artifact": artifact, "max_nesting_depth": max_nesting_depth},
        ) from exc
    except (TypeError, ValueError) as exc:
        raise IllmError(
            ErrorCode.CAPTURE_CORRUPT,
            "bundle JSON is malformed",
            {"artifact": artifact},
        ) from exc

    _check_json_limits(
        parsed,
        artifact=artifact,
        max_collection_len=max_collection_len,
        max_nesting_depth=max_nesting_depth,
    )
    return parsed


def _read_json_file_strict(
    path: Path,
    *,
    artifact: str,
    max_file_bytes: int,
    max_collection_len: int,
    max_nesting_depth: int,
) -> Any:
    try:
        info = path.lstat()
    except OSError as exc:
        raise IllmError(ErrorCode.CAPTURE_CORRUPT, "bundle JSON file is unreadable", {"artifact": artifact}) from exc
    if stat.S_ISLNK(info.st_mode) or int(getattr(info, "st_file_attributes", 0)) & 0x400:
        _fail("bundle artifact cannot be a symlink or reparse point", details={"artifact": artifact})
    if info.st_size > max_file_bytes:
        _fail(
            "bundle JSON file exceeds size limit",
            details={"artifact": artifact, "size_bytes": info.st_size, "max_bytes": max_file_bytes},
        )
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise IllmError(ErrorCode.CAPTURE_CORRUPT, "bundle JSON file is unreadable", {"artifact": artifact}) from exc
    return _decode_json_strict(
        text,
        artifact=artifact,
        max_collection_len=max_collection_len,
        max_nesting_depth=max_nesting_depth,
    )


def _iter_jsonl_strict(
    path: Path,
    *,
    artifact: str,
    max_line_bytes: int,
    max_collection_len: int,
    max_nesting_depth: int,
) -> list[Any]:
    try:
        info = path.lstat()
    except OSError as exc:
        raise IllmError(ErrorCode.CAPTURE_CORRUPT, "bundle JSONL file is unreadable", {"artifact": artifact}) from exc
    if stat.S_ISLNK(info.st_mode) or int(getattr(info, "st_file_attributes", 0)) & 0x400:
        _fail("bundle artifact cannot be a symlink or reparse point", details={"artifact": artifact})

    records: list[Any] = []
    try:
        with path.open("rb") as stream:
            for line_no, raw_line in enumerate(stream, 1):
                if len(raw_line) > max_line_bytes:
                    _fail(
                        "bundle JSONL line exceeds max_line_bytes",
                        details={"artifact": artifact, "line": line_no, "line_bytes": len(raw_line), "max_line_bytes": max_line_bytes},
                    )
                stripped = raw_line.rstrip(b"\r\n")
                if not stripped:
                    _fail("bundle JSONL contains empty line", details={"artifact": artifact, "line": line_no})
                try:
                    text = stripped.decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise IllmError(
                        ErrorCode.CAPTURE_CORRUPT,
                        "bundle JSONL line is not valid UTF-8",
                        {"artifact": artifact, "line": line_no},
                    ) from exc
                records.append(
                    _decode_json_strict(
                        text,
                        artifact=f"{artifact}:{line_no}",
                        max_collection_len=max_collection_len,
                        max_nesting_depth=max_nesting_depth,
                    )
                )
    except IllmError:
        raise
    except OSError as exc:
        raise IllmError(ErrorCode.CAPTURE_CORRUPT, "bundle JSONL file is unreadable", {"artifact": artifact}) from exc
    return records


def _validate_privacy(value: Any, *, privacy_mode: str, path: str = "bundle") -> None:
    """Enforce metadata_only / equality_only privacy rules recursively."""
    if privacy_mode not in VALID_PRIVACY_MODES:
        _fail("unsupported privacy_mode", ErrorCode.INVALID_ARGUMENT, {"privacy_mode": privacy_mode})
    validate_no_forbidden_v07_keys(value, path=path)
    stack: list[tuple[Any, str]] = [(value, path)]
    while stack:
        current, cur_path = stack.pop()
        if isinstance(current, Mapping):
            for raw_key, item in current.items():
                if not isinstance(raw_key, str) or not raw_key:
                    _fail("bundle metadata keys must be nonempty strings", details={"field": cur_path})
                lower_key = raw_key.lower()
                child_path = f"{cur_path}.{raw_key}"
                if lower_key in _EXTRA_FORBIDDEN_PRIVATE_KEYS:
                    _fail(
                        "capture forbids raw prompt/output/secret key material",
                        details={"field": child_path},
                    )
                if privacy_mode == "metadata_only" and lower_key in _EQUALITY_ONLY_ONLY_KEYS:
                    _fail(
                        "metadata_only capture forbids equality_only token HMAC fields",
                        details={"field": child_path},
                    )
                if privacy_mode == "equality_only" and lower_key == "input_token_hmacs":
                    if not isinstance(item, (list, tuple)) or any(
                        not isinstance(elem, str) or _HMAC_RE.fullmatch(elem) is None for elem in item
                    ):
                        _fail(
                            "input_token_hmacs must contain only 'hmac:<64-hex>' entries",
                            details={"field": child_path},
                        )
                if privacy_mode == "equality_only" and lower_key == "edge_equality_hmac":
                    if not isinstance(item, str) or _HMAC_RE.fullmatch(item) is None:
                        _fail(
                            "edge_equality_hmac must have format 'hmac:<64-hex>'",
                            details={"field": child_path},
                        )
                if isinstance(item, (Mapping, list, tuple)):
                    stack.append((item, child_path))
        elif isinstance(current, (list, tuple)):
            for idx, item in enumerate(current):
                if isinstance(item, (Mapping, list, tuple)):
                    stack.append((item, f"{cur_path}[{idx}]"))
    if isinstance(value, Mapping):
        validate_metadata(value, name=path)


def _validate_clean_json_obj(value: Mapping[str, Any], *, privacy_mode: str, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        _fail(f"{name} must be a mapping", ErrorCode.CAPTURE_CORRUPT, {"artifact": name})
    cleaned = validate_metadata(value, name=name)
    _validate_privacy(cleaned, privacy_mode=privacy_mode, path=name)
    return cleaned


def _validate_clean_workload(value: Any, *, privacy_mode: str) -> Any:
    if isinstance(value, Mapping):
        return _validate_clean_json_obj(value, privacy_mode=privacy_mode, name="workload")
    if isinstance(value, (list, tuple)):
        items = [thaw_metadata(item) for item in value]
        for idx, item in enumerate(items):
            _validate_privacy(item, privacy_mode=privacy_mode, path=f"workload[{idx}]")
            if isinstance(item, Mapping):
                validate_metadata(item, name=f"workload[{idx}]")
        return items
    _fail("workload metadata must be a mapping or list", ErrorCode.CAPTURE_CORRUPT)


def _validate_event_dict(raw: Mapping[str, Any], *, privacy_mode: str) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        _fail("event entry must be an object")
    cleaned = validate_metadata(raw, name="event")
    _validate_privacy(cleaned, privacy_mode=privacy_mode, path="event")
    producer = cleaned.get("producer")
    if not isinstance(producer, str) or not producer:
        _fail("event producer must be a nonempty string")
    seq = cleaned.get("producer_seq_no")
    if type(seq) is not int or seq < 0:
        _fail("event producer_seq_no must be a nonnegative integer")
    ns = cleaned.get("monotonic_ns")
    if type(ns) is not int or ns < 0:
        _fail("event monotonic_ns must be a nonnegative integer")
    domain = cleaned.get("clock_domain", "host.perf_counter_ns")
    if not isinstance(domain, str) or not domain:
        _fail("event clock_domain must be a nonempty string")
    kind = cleaned.get("kind")
    if not isinstance(kind, str) or not kind:
        _fail("event kind must be a nonempty string")
    payload = cleaned.get("payload")
    if not isinstance(payload, Mapping):
        _fail("event payload must be an object")
    if cleaned.get("event_catalog") == EVENT_CATALOG_V03 and domain == "host.perf_counter_ns":
        BatchedEvent.from_dict(cleaned)
    return cleaned


@dataclass(frozen=True, slots=True)
class CaptureQuotaConfig:
    """Bounded telemetry & capture quota configuration."""

    max_event_bytes_per_sec: int = 16 * 1024 * 1024
    ring_buffer_bytes: int = 4 * 1024 * 1024
    max_capture_duration_s: float = 3600.0
    max_bundle_bytes: int = 256 * 1024 * 1024
    overflow_policy: str = "stop_r1_preserve_inference"
    retention_days: int = 14

    def __post_init__(self) -> None:
        if type(self.max_event_bytes_per_sec) is not int or self.max_event_bytes_per_sec <= 0:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "max_event_bytes_per_sec must be a positive integer")
        if type(self.ring_buffer_bytes) is not int or self.ring_buffer_bytes < 4096:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "ring_buffer_bytes must be >= 4096")
        if (
            not isinstance(self.max_capture_duration_s, (int, float))
            or type(self.max_capture_duration_s) is bool
            or not math.isfinite(float(self.max_capture_duration_s))
            or float(self.max_capture_duration_s) <= 0.0
        ):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "max_capture_duration_s must be finite and > 0")
        object.__setattr__(self, "max_capture_duration_s", float(self.max_capture_duration_s))
        if type(self.max_bundle_bytes) is not int or self.max_bundle_bytes < 65536:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "max_bundle_bytes must be >= 65536")
        if self.overflow_policy != "stop_r1_preserve_inference":
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "overflow_policy must be 'stop_r1_preserve_inference'",
                {"overflow_policy": self.overflow_policy},
            )
        if type(self.retention_days) is not int or self.retention_days < 1:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "retention_days must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_event_bytes_per_sec": self.max_event_bytes_per_sec,
            "ring_buffer_bytes": self.ring_buffer_bytes,
            "max_capture_duration_s": self.max_capture_duration_s,
            "max_bundle_bytes": self.max_bundle_bytes,
            "overflow_policy": self.overflow_policy,
            "retention_days": self.retention_days,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CaptureQuotaConfig:
        if not isinstance(data, Mapping):
            _fail("quotas must be an object")
        required = {
            "max_event_bytes_per_sec",
            "ring_buffer_bytes",
            "max_capture_duration_s",
            "max_bundle_bytes",
            "overflow_policy",
            "retention_days",
        }
        if set(data) != required:
            _fail("quotas fields do not match CaptureQuotaConfig schema", details={"keys": sorted(str(k) for k in data)})
        try:
            return cls(
                max_event_bytes_per_sec=data["max_event_bytes_per_sec"],
                ring_buffer_bytes=data["ring_buffer_bytes"],
                max_capture_duration_s=data["max_capture_duration_s"],
                max_bundle_bytes=data["max_bundle_bytes"],
                overflow_policy=data["overflow_policy"],
                retention_days=data["retention_days"],
            )
        except IllmError as exc:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, exc.message, exc.details) from exc


@dataclass(slots=True)
class EngineR1CaptureSession:
    """Bounded, non-blocking Capture Bundle v1 writer with two-phase atomic finalize."""

    root: Path
    identity: Mapping[str, Any]
    engine_config: Mapping[str, Any] = field(default_factory=dict)
    environment: Mapping[str, Any] = field(default_factory=dict)
    workload: Any = field(default_factory=dict)
    model_graph: Mapping[str, Any] = field(default_factory=dict)
    output_summary: Mapping[str, Any] = field(default_factory=dict)
    capture_kind: str = ENGINE_R1_CAPTURE_KIND
    privacy_mode: str = "metadata_only"
    checkpoint_interval_steps: int = 100
    quotas: CaptureQuotaConfig = field(default_factory=CaptureQuotaConfig)
    clock_snapshots: Sequence[Mapping[str, Any]] = ()
    auto_flush: bool = True

    _identity: dict[str, Any] = field(init=False)
    _engine_config: dict[str, Any] = field(init=False)
    _environment: dict[str, Any] = field(init=False)
    _workload: Any = field(init=False)
    _model_graph: dict[str, Any] = field(init=False)
    _output_summary: dict[str, Any] = field(init=False)
    _clock_snapshots: list[dict[str, Any]] = field(init=False, default_factory=list)
    _ephemeral_hmac_key: bytes | None = field(init=False, default=None, repr=False)

    _events: list[dict[str, Any]] = field(init=False, default_factory=list)
    _deltas: list[StateDeltaV1] = field(init=False, default_factory=list)
    _digests: list[dict[str, Any]] = field(init=False, default_factory=list)
    _digest_seqs_seen: set[int] = field(init=False, default_factory=set)
    _checkpoints: dict[int, EngineCheckpointV1] = field(init=False, default_factory=dict)
    _metrics: list[dict[str, Any]] = field(init=False, default_factory=list)

    _pending_events: deque[bytes] = field(init=False, default_factory=deque)
    _pending_deltas: deque[bytes] = field(init=False, default_factory=deque)
    _pending_digests: deque[bytes] = field(init=False, default_factory=deque)
    _pending_metrics: deque[bytes] = field(init=False, default_factory=deque)
    _pending_checkpoints: dict[int, bytes] = field(init=False, default_factory=dict)
    _pending_ring_bytes: int = field(init=False, default=0)
    _flushed_data_bytes: int = field(init=False, default=0)
    _events_bytes: int = field(init=False, default=0)

    _producer_next_seq: dict[str, int] = field(init=False, default_factory=dict)
    _producer_last_ns: dict[str, int] = field(init=False, default_factory=dict)
    _max_state_seq_no: int = field(init=False, default=0)
    _max_step_id: int = field(init=False, default=0)
    _initial_state_digest: str = field(init=False, default=_EMPTY_STATE_SENTINEL_DIGEST)
    _final_state_digest: str = field(init=False, default=_EMPTY_STATE_SENTINEL_DIGEST)

    _start_wall_ns: int = field(init=False)
    _first_monotonic_ns: int | None = field(init=False, default=None)
    _rate_window_start_ns: int | None = field(init=False, default=None)
    _rate_window_bytes: int = field(init=False, default=0)

    _replay_capability: str = field(init=False)
    _replayable: bool = field(init=False, default=True)
    _truncated: bool = field(init=False, default=False)
    _truncation_reason: str | None = field(init=False, default=None)
    _non_replayable_reasons: list[str] = field(init=False, default_factory=list)
    _critical_event_drop_count: int = field(init=False, default=0)
    _noncritical_event_drop_count: int = field(init=False, default=0)
    _io_failed: bool = field(init=False, default=False)
    _closed: bool = field(init=False, default=False)
    _finalized: bool = field(init=False, default=False)
    _final_manifest: dict[str, Any] | None = field(init=False, default=None)
    _write_hook: Callable[[Path, bytes, bool], None] | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        if self.capture_kind not in VALID_CAPTURE_KINDS:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "unsupported capture_kind", {"capture_kind": self.capture_kind})
        if self.privacy_mode not in VALID_PRIVACY_MODES:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "unsupported privacy_mode", {"privacy_mode": self.privacy_mode})
        if type(self.checkpoint_interval_steps) is not int or not (1 <= self.checkpoint_interval_steps <= 10000):
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "checkpoint_interval_steps must be an integer in [1, 10000]",
                {"checkpoint_interval_steps": self.checkpoint_interval_steps},
            )
        if not isinstance(self.quotas, CaptureQuotaConfig):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "quotas must be CaptureQuotaConfig")
        if type(self.auto_flush) is not bool:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "auto_flush must be bool")

        requested = Path(self.root)
        _check_plain_path(requested, argument=True)
        if requested.is_symlink():
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "capture root cannot be a symbolic link")
        self.root = requested.resolve()

        self._identity = _validate_clean_json_obj(self.identity, privacy_mode=self.privacy_mode, name="identity")
        self._engine_config = _validate_clean_json_obj(
            self.engine_config, privacy_mode=self.privacy_mode, name="engine_config"
        )
        self._environment = _validate_clean_json_obj(
            self.environment, privacy_mode=self.privacy_mode, name="environment"
        )
        self._workload = _validate_clean_workload(self.workload, privacy_mode=self.privacy_mode)
        self._model_graph = _validate_clean_json_obj(
            self.model_graph, privacy_mode=self.privacy_mode, name="model_graph"
        )
        self._output_summary = _validate_clean_json_obj(
            self.output_summary, privacy_mode=self.privacy_mode, name="output_summary"
        )
        self._clock_snapshots = [
            _validate_clean_json_obj(snap, privacy_mode=self.privacy_mode, name="clock_snapshot")
            for snap in self.clock_snapshots
        ]

        if self.privacy_mode == "equality_only":
            self._ephemeral_hmac_key = secrets.token_bytes(32)
        else:
            self._ephemeral_hmac_key = None

        if self.root.exists() and any(self.root.iterdir()):
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "capture root must be a new or empty directory",
                {"path": str(self.root)},
            )
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "checkpoints").mkdir(parents=True, exist_ok=True)
        for rel in ("events.jsonl", "state-deltas.jsonl", "state-digests.jsonl", "metrics.jsonl"):
            _atomic_bytes(self.root / rel, b"")
        _atomic_bytes(
            self.root / "INCOMPLETE",
            canonical_json_bytes({"capture_bundle_version": CAPTURE_BUNDLE_VERSION_V1, "reason": "capture_not_finalized"})
            + b"\n",
        )

        self._start_wall_ns = time.monotonic_ns()
        self._replay_capability = "R1" if self.capture_kind == ENGINE_R1_CAPTURE_KIND else "R0"

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def is_finalized(self) -> bool:
        return self._finalized

    @property
    def truncated(self) -> bool:
        return self._truncated

    @property
    def replay_capability(self) -> str:
        return self._replay_capability

    def status_summary(self) -> dict[str, Any]:
        return {
            "capture_bundle_version": CAPTURE_BUNDLE_VERSION_V1,
            "capture_kind": self.capture_kind,
            "finalized": self._finalized,
            "closed": self._closed,
            "replayable": self._replayable,
            "replay_capability": self._replay_capability,
            "truncated": self._truncated,
            "truncation_reason": self._truncation_reason,
            "non_replayable_reasons": list(self._non_replayable_reasons),
            "critical_event_drop_count": self._critical_event_drop_count,
            "noncritical_event_drop_count": self._noncritical_event_drop_count,
            "privacy_mode": self.privacy_mode,
            "event_count": len(self._events),
            "delta_count": len(self._deltas),
            "checkpoint_count": len(self._checkpoints),
        }

    def hmac_token_id(self, token_id: int) -> str:
        if self.privacy_mode != "equality_only" or self._ephemeral_hmac_key is None:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "hmac_token_id is only available in equality_only privacy mode",
            )
        if type(token_id) is not int:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "token_id must be an integer")
        digest = hmac.new(self._ephemeral_hmac_key, str(token_id).encode("utf-8"), hashlib.sha256).hexdigest()
        return f"hmac:{digest}"

    def hmac_token_sequence(self, token_ids: Sequence[int]) -> list[str]:
        return [self.hmac_token_id(int(tok)) for tok in token_ids]

    def hmac_edge_equality(self, token_ids: Sequence[int]) -> str:
        if self.privacy_mode != "equality_only" or self._ephemeral_hmac_key is None:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "hmac_edge_equality is only available in equality_only privacy mode",
            )
        digest = hmac.new(
            self._ephemeral_hmac_key,
            canonical_json_bytes([int(tok) for tok in token_ids]),
            hashlib.sha256,
        ).hexdigest()
        return f"hmac:{digest}"

    def set_engine_config(self, config: Mapping[str, Any]) -> None:
        self._engine_config = _validate_clean_json_obj(config, privacy_mode=self.privacy_mode, name="engine_config")

    def set_environment(self, env: Mapping[str, Any]) -> None:
        self._environment = _validate_clean_json_obj(env, privacy_mode=self.privacy_mode, name="environment")

    def set_workload(self, workload: Any) -> None:
        self._workload = _validate_clean_workload(workload, privacy_mode=self.privacy_mode)

    def set_model_graph(self, model_graph: Mapping[str, Any]) -> None:
        self._model_graph = _validate_clean_json_obj(model_graph, privacy_mode=self.privacy_mode, name="model_graph")

    def set_output_summary(self, summary: Mapping[str, Any]) -> None:
        self._output_summary = _validate_clean_json_obj(summary, privacy_mode=self.privacy_mode, name="output_summary")

    def record_clock_snapshot(self, snapshot: Mapping[str, Any]) -> bool:
        if self._closed or self._io_failed:
            return False
        clean = _validate_clean_json_obj(snapshot, privacy_mode=self.privacy_mode, name="clock_snapshot")
        self._clock_snapshots.append(clean)
        return True

    def _metadata_overhead_bytes(self) -> int:
        # Approximate size of static JSON files + checkpoint index + manifest + checksums
        static = (
            len(canonical_json_bytes(self._identity))
            + len(canonical_json_bytes(self._engine_config))
            + len(canonical_json_bytes(self._environment))
            + len(canonical_json_bytes(self._workload))
            + len(canonical_json_bytes(self._model_graph))
            + len(canonical_json_bytes(self._output_summary))
        )
        return static + 4096

    def _total_data_bytes(self) -> int:
        return self._flushed_data_bytes + self._pending_ring_bytes

    def _estimated_bundle_bytes(self) -> int:
        # Include conservative 2x trace.json estimate for events
        return self._total_data_bytes() + self._metadata_overhead_bytes() + (self._events_bytes * 2)

    def _write_raw(self, path: Path, data: bytes, *, append: bool) -> None:
        if self._write_hook is not None:
            self._write_hook(path, data, append)
            return
        if append:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("ab") as stream:
                stream.write(data)
        else:
            _atomic_bytes(path, data)

    def _handle_io_failure(self, exc: OSError) -> None:
        self._io_failed = True
        self._truncated = True
        self._truncation_reason = f"io_error:{exc.__class__.__name__}"
        self._replayable = False
        self._replay_capability = "NON_REPLAYABLE"
        if "io_write_failure" not in self._non_replayable_reasons:
            self._non_replayable_reasons.append("io_write_failure")
        try:
            (self.root / "COMPLETE").unlink(missing_ok=True)
            _atomic_bytes(
                self.root / "INCOMPLETE",
                canonical_json_bytes(
                    {
                        "capture_bundle_version": CAPTURE_BUNDLE_VERSION_V1,
                        "reason": self._truncation_reason,
                    }
                )
                + b"\n",
            )
        except OSError:
            pass

    def flush(self) -> bool:
        """Flush buffered events, deltas, digests, metrics, and checkpoints to disk."""
        if self._io_failed:
            return False
        try:
            for seq_no, ckpt_bytes in sorted(self._pending_checkpoints.items()):
                ckpt_path = self.root / "checkpoints" / f"checkpoint-{seq_no:06d}.json"
                self._write_raw(ckpt_path, ckpt_bytes, append=False)
                self._flushed_data_bytes += len(ckpt_bytes)
                self._pending_ring_bytes = max(0, self._pending_ring_bytes - len(ckpt_bytes))
            self._pending_checkpoints.clear()

            for queue_obj, filename in (
                (self._pending_events, "events.jsonl"),
                (self._pending_deltas, "state-deltas.jsonl"),
                (self._pending_digests, "state-digests.jsonl"),
                (self._pending_metrics, "metrics.jsonl"),
            ):
                if queue_obj:
                    chunk = b"".join(queue_obj)
                    self._write_raw(self.root / filename, chunk, append=True)
                    self._flushed_data_bytes += len(chunk)
                    self._pending_ring_bytes = max(0, self._pending_ring_bytes - len(chunk))
                    queue_obj.clear()
            return True
        except OSError as exc:
            self._handle_io_failure(exc)
            return False

    def _check_quota(self, item_bytes: int, *, event_ns: int | None, is_critical: bool) -> str | None:
        wall_elapsed_s = (time.monotonic_ns() - self._start_wall_ns) / 1_000_000_000.0
        if wall_elapsed_s > self.quotas.max_capture_duration_s:
            return "max_capture_duration_s"
        if event_ns is not None:
            if self._first_monotonic_ns is None:
                self._first_monotonic_ns = event_ns
            elif event_ns >= self._first_monotonic_ns:
                sim_elapsed_s = (event_ns - self._first_monotonic_ns) / 1_000_000_000.0
                if sim_elapsed_s > self.quotas.max_capture_duration_s:
                    return "max_capture_duration_s"

        ref_ns = event_ns if event_ns is not None else time.monotonic_ns()
        if self._rate_window_start_ns is None or ref_ns < self._rate_window_start_ns:
            self._rate_window_start_ns = ref_ns
            self._rate_window_bytes = 0
        elif ref_ns - self._rate_window_start_ns >= 1_000_000_000:
            self._rate_window_start_ns = ref_ns
            self._rate_window_bytes = 0
        if self._rate_window_bytes + item_bytes > self.quotas.max_event_bytes_per_sec:
            return "max_event_bytes_per_sec"

        reserve_headroom = 512 if not self._truncated else 0
        if self._estimated_bundle_bytes() + item_bytes + reserve_headroom > self.quotas.max_bundle_bytes:
            return "max_bundle_bytes"

        if self._pending_ring_bytes + item_bytes > self.quotas.ring_buffer_bytes:
            if self.auto_flush and not self._io_failed:
                self.flush()
            if self._pending_ring_bytes + item_bytes > self.quotas.ring_buffer_bytes:
                return "ring_buffer_bytes"

        if is_critical:
            self._rate_window_bytes += item_bytes
        else:
            self._rate_window_bytes += item_bytes
        return None

    def _trigger_truncation(self, reason: str, *, event_ns: int | None = None) -> None:
        if self._truncated:
            return
        self._truncated = True
        self._truncation_reason = reason
        self._replayable = False
        if self._replay_capability == "R1":
            self._replay_capability = "R0"
        tag = f"quota_truncated:{reason}"
        if tag not in self._non_replayable_reasons:
            self._non_replayable_reasons.append(tag)

        producer = "batched-engine"
        seq_no = self._producer_next_seq.get(producer, 0)
        last_ns = self._producer_last_ns.get(producer, 0)
        ts_ns = max(last_ns, event_ns if event_ns is not None else last_ns)
        bundle_bytes = self._total_data_bytes() + self._metadata_overhead_bytes()
        trunc_event = BatchedEvent(
            producer=producer,
            producer_seq_no=seq_no,
            monotonic_ns=ts_ns,
            kind=BatchedEventKind.CAPTURE_TRUNCATED,
            payload={
                "reason": reason,
                "replay_capability": self._replay_capability,
                "critical_event_drop_count": self._critical_event_drop_count,
                "noncritical_event_drop_count": self._noncritical_event_drop_count,
                "bundle_bytes": bundle_bytes,
                "truncated_at_seq_no": self._max_state_seq_no,
            },
        )
        trunc_dict = trunc_event.to_dict()
        trunc_line = canonical_json_bytes(trunc_dict) + b"\n"
        # Respect max_bundle_bytes strictly: only emit event line if byte headroom remains
        if self._total_data_bytes() + self._metadata_overhead_bytes() + len(trunc_line) <= self.quotas.max_bundle_bytes:
            self._events.append(trunc_dict)
            self._pending_events.append(trunc_line)
            self._pending_ring_bytes += len(trunc_line)
            self._events_bytes += len(trunc_line)
            self._producer_next_seq[producer] = seq_no + 1
            self._producer_last_ns[producer] = ts_ns
            if self.auto_flush and self._pending_ring_bytes >= self.quotas.ring_buffer_bytes // 2:
                self.flush()

    def record_event(self, event: BatchedEvent | Mapping[str, Any]) -> bool:
        """Record an observational R0 event (non-blocking, bounded by quotas)."""
        if self._closed:
            return False
        if isinstance(event, BatchedEvent):
            event_dict = event.to_dict()
            _validate_privacy(event_dict, privacy_mode=self.privacy_mode, path="event")
        elif isinstance(event, Mapping):
            event_dict = _validate_event_dict(event, privacy_mode=self.privacy_mode)
        else:
            _fail("record_event requires BatchedEvent or mapping", ErrorCode.INVALID_ARGUMENT)

        if self._io_failed:
            if event_dict.get("replay_critical", True):
                self._critical_event_drop_count += 1
            else:
                self._noncritical_event_drop_count += 1
            return False

        is_critical = bool(event_dict.get("replay_critical", True))
        if self._truncated:
            if not is_critical:
                self._noncritical_event_drop_count += 1
            else:
                self._critical_event_drop_count += 1
            return False

        line_bytes = canonical_json_bytes(event_dict) + b"\n"
        event_ns = int(event_dict["monotonic_ns"])
        quota_hit = self._check_quota(len(line_bytes), event_ns=event_ns, is_critical=is_critical)
        if quota_hit is not None:
            if not is_critical and quota_hit in {"max_event_bytes_per_sec", "ring_buffer_bytes"}:
                self._noncritical_event_drop_count += 1
                return False
            self._trigger_truncation(quota_hit, event_ns=event_ns)
            return False

        producer = str(event_dict["producer"])
        seq_no = int(event_dict["producer_seq_no"])
        self._events.append(event_dict)
        self._pending_events.append(line_bytes)
        self._pending_ring_bytes += len(line_bytes)
        self._events_bytes += len(line_bytes)
        self._producer_next_seq[producer] = max(self._producer_next_seq.get(producer, 0), seq_no + 1)
        self._producer_last_ns[producer] = max(self._producer_last_ns.get(producer, 0), event_ns)
        if self.auto_flush and self._pending_ring_bytes >= self.quotas.ring_buffer_bytes // 2:
            self.flush()
        return True

    def record_checkpoint(self, checkpoint: EngineCheckpointV1) -> bool:
        """Record an initial or periodic EngineCheckpointV1."""
        if not isinstance(checkpoint, EngineCheckpointV1):
            _fail("record_checkpoint requires EngineCheckpointV1", ErrorCode.INVALID_ARGUMENT)
        _validate_privacy(checkpoint.to_dict(), privacy_mode=self.privacy_mode, path="checkpoint")
        if self._closed or self._io_failed or self._truncated or self.capture_kind != ENGINE_R1_CAPTURE_KIND:
            return False

        ckpt_bytes = canonical_json_bytes(checkpoint.to_dict()) + b"\n"
        quota_hit = self._check_quota(len(ckpt_bytes), event_ns=checkpoint.commit_timestamp_ns, is_critical=True)
        if quota_hit is not None:
            self._trigger_truncation(quota_hit, event_ns=checkpoint.commit_timestamp_ns)
            return False

        self._checkpoints[checkpoint.at_state_seq_no] = checkpoint
        self._pending_checkpoints[checkpoint.at_state_seq_no] = ckpt_bytes
        self._pending_ring_bytes += len(ckpt_bytes)
        self._max_state_seq_no = max(self._max_state_seq_no, checkpoint.at_state_seq_no)
        self._max_step_id = max(self._max_step_id, checkpoint.step_id)
        if checkpoint.at_state_seq_no == 0 or self._initial_state_digest == _EMPTY_STATE_SENTINEL_DIGEST:
            self._initial_state_digest = checkpoint.state_digest
        self._final_state_digest = checkpoint.state_digest

        if checkpoint.at_state_seq_no not in self._digest_seqs_seen:
            dig_record = {
                "state_seq_no": checkpoint.at_state_seq_no,
                "step_id": checkpoint.step_id,
                "state_digest": checkpoint.state_digest,
                "state": checkpoint.state.canonical_dict(),
            }
            dig_bytes = canonical_json_bytes(dig_record) + b"\n"
            self._digests.append(dig_record)
            self._digest_seqs_seen.add(checkpoint.at_state_seq_no)
            self._pending_digests.append(dig_bytes)
            self._pending_ring_bytes += len(dig_bytes)

        if self.auto_flush:
            self.flush()
        return True

    def record_delta(self, delta: StateDeltaV1, *, state: Any | None = None) -> bool:
        """Record an ordered StateDeltaV1 and its matching state-digests record."""
        if not isinstance(delta, StateDeltaV1):
            _fail("record_delta requires StateDeltaV1", ErrorCode.INVALID_ARGUMENT)
        delta_dict = delta.to_dict()
        _validate_privacy(delta_dict, privacy_mode=self.privacy_mode, path="delta")

        state_dict: dict[str, Any] | None = None
        if state is not None:
            if hasattr(state, "canonical_dict") and callable(state.canonical_dict):
                state_dict = cast(dict[str, Any], state.canonical_dict())
            elif isinstance(state, Mapping):
                state_dict = dict(state)
            else:
                _fail("state must be EngineControlStateV1 or mapping", ErrorCode.INVALID_ARGUMENT)
            _validate_privacy(state_dict, privacy_mode=self.privacy_mode, path="state")

        if self._closed or self._io_failed or self._truncated or self.capture_kind != ENGINE_R1_CAPTURE_KIND:
            return False

        delta_bytes = canonical_json_bytes(delta_dict) + b"\n"
        dig_record: dict[str, Any] = {
            "state_seq_no": delta.state_seq_no,
            "step_id": delta.step_id,
            "state_digest": delta.post_digest,
        }
        if state_dict is not None:
            dig_record["state"] = state_dict
        dig_bytes = canonical_json_bytes(dig_record) + b"\n"

        total_new = len(delta_bytes) + len(dig_bytes)
        quota_hit = self._check_quota(total_new, event_ns=delta.commit_timestamp_ns, is_critical=True)
        if quota_hit is not None:
            self._trigger_truncation(quota_hit, event_ns=delta.commit_timestamp_ns)
            return False

        self._deltas.append(delta)
        self._pending_deltas.append(delta_bytes)
        self._pending_ring_bytes += len(delta_bytes)
        if delta.state_seq_no not in self._digest_seqs_seen:
            self._digests.append(dig_record)
            self._digest_seqs_seen.add(delta.state_seq_no)
            self._pending_digests.append(dig_bytes)
            self._pending_ring_bytes += len(dig_bytes)
        self._max_state_seq_no = max(self._max_state_seq_no, delta.state_seq_no)
        self._max_step_id = max(self._max_step_id, delta.step_id)
        self._final_state_digest = delta.post_digest
        if self.auto_flush and self._pending_ring_bytes >= self.quotas.ring_buffer_bytes // 2:
            self.flush()
        return True

    def record_metric(self, metric: Mapping[str, Any]) -> bool:
        """Record a non-critical MetricRegistryV1 snapshot record."""
        if self._closed or self._io_failed or self._truncated:
            self._noncritical_event_drop_count += 1
            return False
        clean = _validate_clean_json_obj(metric, privacy_mode=self.privacy_mode, name="metric")
        line_bytes = canonical_json_bytes(clean) + b"\n"
        quota_hit = self._check_quota(len(line_bytes), event_ns=None, is_critical=False)
        if quota_hit is not None:
            self._noncritical_event_drop_count += 1
            return False
        self._metrics.append(clean)
        self._pending_metrics.append(line_bytes)
        self._pending_ring_bytes += len(line_bytes)
        if self.auto_flush and self._pending_ring_bytes >= self.quotas.ring_buffer_bytes // 2:
            self.flush()
        return True

    def _build_replay_manifest(self) -> dict[str, Any]:
        if self._replay_capability == "R1":
            supported_modes = ["trace", "state", "query"]
            unsupported: dict[str, list[str]] = {
                "execute": ["numerical_inputs", "token_ids", "kv_tensors", "rng_reexecution_inputs"],
                "what-if": ["scheduler_policy_simulation", "counterfactual_workload_execution"],
            }
        elif self._replay_capability == "R0":
            supported_modes = ["trace", "query"]
            unsupported = {
                "state": ["complete_r1_checkpoints", "ordered_state_deltas"],
                "execute": ["numerical_inputs", "token_ids", "kv_tensors", "rng_reexecution_inputs"],
                "what-if": ["scheduler_policy_simulation", "counterfactual_workload_execution"],
            }
        else:
            supported_modes = []
            unsupported = {
                "trace": ["verified_r0_event_stream"],
                "state": ["complete_r1_checkpoints", "ordered_state_deltas"],
                "execute": ["numerical_inputs", "token_ids", "kv_tensors", "rng_reexecution_inputs"],
                "what-if": ["scheduler_policy_simulation", "counterfactual_workload_execution"],
            }
        return {
            "schema_version": 1,
            "capture_bundle_version": CAPTURE_BUNDLE_VERSION_V1,
            "replay_capability": self._replay_capability,
            "supported_modes": supported_modes,
            "unsupported_modes": unsupported,
            "encoding": ENCODING_JSON,
            "compression": COMPRESSION_NONE,
            "checkpoint_interval_steps": self.checkpoint_interval_steps,
            "state_schema_version": STATE_SCHEMA_VERSION_V1,
            "digest_schema_version": DIGEST_SCHEMA_VERSION_V1,
        }

    def _build_checkpoint_index(self) -> dict[str, Any]:
        entries = [
            {
                "at_state_seq_no": ckpt.at_state_seq_no,
                "step_id": ckpt.step_id,
                "commit_timestamp_ns": ckpt.commit_timestamp_ns,
                "state_digest": ckpt.state_digest,
                "path": f"checkpoints/checkpoint-{ckpt.at_state_seq_no:06d}.json",
            }
            for _seq, ckpt in sorted(self._checkpoints.items())
        ]
        return {
            "schema_version": 1,
            "checkpoint_interval_steps": self.checkpoint_interval_steps,
            "checkpoints": entries,
        }

    def _build_manifest_dict(
        self,
        *,
        finalized: bool,
        checksums_sha256: str,
        files_meta: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Any]:
        manifest: dict[str, Any] = {
            "capture_bundle_version": CAPTURE_BUNDLE_VERSION_V1,
            "capture_kind": self.capture_kind,
            "encoding": ENCODING_JSON,
            "compression": COMPRESSION_NONE,
            "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "finalized": finalized,
            "replayable": self._replayable,
            "replay_capability": self._replay_capability,
            "non_replayable_reasons": list(self._non_replayable_reasons),
            "truncated": self._truncated,
            "truncation_reason": self._truncation_reason,
            "critical_event_drop_count": self._critical_event_drop_count,
            "noncritical_event_drop_count": self._noncritical_event_drop_count,
            "privacy_mode": self.privacy_mode,
            "event_envelope_version": EVENT_ENVELOPE_VERSION_V03,
            "event_catalog": EVENT_CATALOG_V03,
            "state_schema_version": STATE_SCHEMA_VERSION_V1,
            "digest_schema_version": DIGEST_SCHEMA_VERSION_V1,
            "identity": thaw_metadata(self._identity),
            "quotas": self.quotas.to_dict(),
            "checkpoint_interval_steps": self.checkpoint_interval_steps,
            "step_count": self._max_step_id + (1 if self._deltas or self._checkpoints else 0),
            "event_count": len(self._events),
            "delta_count": len(self._deltas),
            "checkpoint_count": len(self._checkpoints),
            "initial_state_digest": self._initial_state_digest,
            "final_state_digest": self._final_state_digest,
            "checksums_sha256": checksums_sha256,
            "files": {rel: dict(meta) for rel, meta in sorted(files_meta.items())},
        }
        if self.privacy_mode == "equality_only":
            manifest["privacy_warning"] = PRIVACY_WARNING_EQUALITY_ONLY
        manifest["manifest_digest"] = sha256_json(manifest)
        return manifest

    def finalize(self) -> dict[str, Any]:
        """Two-phase atomic finalize; returns manifest (or unfinalized summary on IO error)."""
        if self._closed:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "capture session is already finalized/closed")
        if self._replay_capability == "R1" and not self._checkpoints and not self._truncated:
            # R1 capture without an initial checkpoint cannot claim R1 replay
            self._replayable = False
            self._replay_capability = "R0"
            if "missing_initial_checkpoint" not in self._non_replayable_reasons:
                self._non_replayable_reasons.append("missing_initial_checkpoint")

        if not self.flush() or self._io_failed:
            self._closed = True
            self._finalized = False
            return self.status_summary()

        try:
            trace_doc = export_chrome_trace(
                self._events,
                metadata={
                    "capture_bundle_version": CAPTURE_BUNDLE_VERSION_V1,
                    "capture_kind": self.capture_kind,
                    "replay_capability": self._replay_capability,
                    "truncated": self._truncated,
                    "privacy_mode": self.privacy_mode,
                },
                clock_snapshots=self._clock_snapshots,
            )
            _validate_privacy(trace_doc, privacy_mode=self.privacy_mode, path="trace")
            trace_bytes = canonical_json_bytes(trace_doc) + b"\n"

            static_files: dict[str, bytes] = {
                "engine-config.json": canonical_json_bytes(self._engine_config) + b"\n",
                "environment.json": canonical_json_bytes(self._environment) + b"\n",
                "workload.json": canonical_json_bytes(self._workload) + b"\n",
                "model-graph.json": canonical_json_bytes(self._model_graph) + b"\n",
                "replay-manifest.json": canonical_json_bytes(self._build_replay_manifest()) + b"\n",
                "output-summary.json": canonical_json_bytes(self._output_summary) + b"\n",
                "checkpoints/checkpoint-index.json": canonical_json_bytes(self._build_checkpoint_index()) + b"\n",
            }
            if self._truncated:
                # Keep total bundle size strictly <= max_bundle_bytes by trimming derived traceEvents if needed
                current_total = self._flushed_data_bytes + sum(len(b) for b in static_files.values()) + 2048
                if current_total + len(trace_bytes) > self.quotas.max_bundle_bytes:
                    trimmed_trace = {
                        "traceEvents": [],
                        "displayTimeUnit": "ns",
                        "metadata": {
                            **trace_doc["metadata"],
                            "trace_events_trimmed_for_quota": True,
                        },
                    }
                    trace_bytes = canonical_json_bytes(trimmed_trace) + b"\n"

            static_files["trace.json"] = trace_bytes
            for relpath, content in static_files.items():
                self._write_raw(self.root / relpath, content, append=False)

            tracked_relpaths: set[str] = set(_REQUIRED_BUNDLE_FILES) | {
                f"checkpoints/checkpoint-{seq:06d}.json" for seq in self._checkpoints
            }
            files_meta: dict[str, dict[str, Any]] = {}
            checksum_lines: list[str] = []
            for relpath in sorted(tracked_relpaths):
                file_path = self.root / relpath
                digest = sha256_file(file_path)
                size_bytes = file_path.stat().st_size
                files_meta[relpath] = {"sha256": digest, "size_bytes": size_bytes}
                checksum_lines.append(f"{digest}  {relpath}\n")

            checksums_bytes = "".join(checksum_lines).encode("utf-8")
            self._write_raw(self.root / "checksums.txt", checksums_bytes, append=False)
            checksums_sha = sha256_file(self.root / "checksums.txt")

            manifest = self._build_manifest_dict(
                finalized=True,
                checksums_sha256=checksums_sha,
                files_meta=files_meta,
            )
            self._write_raw(self.root / "manifest.json", canonical_json_bytes(manifest) + b"\n", append=False)
            self._write_raw(self.root / "COMPLETE", (manifest["manifest_digest"] + "\n").encode("ascii"), append=False)
            (self.root / "INCOMPLETE").unlink(missing_ok=True)
            self._closed = True
            self._finalized = True
            self._final_manifest = manifest
            return manifest
        except OSError as exc:
            self._handle_io_failure(exc)
            self._closed = True
            self._finalized = False
            return self.status_summary()

    def mark_incomplete(self, reason: str) -> dict[str, Any]:
        """Explicitly close session as unfinalized INCOMPLETE (e.g. emergency abandon)."""
        if self._finalized:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "cannot mark a finalized capture incomplete")
        if not isinstance(reason, str) or not reason.strip():
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "incomplete reason must be nonempty")
        clean_reason = reason.strip()
        self._replayable = False
        self._replay_capability = "NON_REPLAYABLE"
        if clean_reason not in self._non_replayable_reasons:
            self._non_replayable_reasons.append(clean_reason)
        try:
            self.flush()
            (self.root / "COMPLETE").unlink(missing_ok=True)
            _atomic_bytes(
                self.root / "INCOMPLETE",
                canonical_json_bytes(
                    {"capture_bundle_version": CAPTURE_BUNDLE_VERSION_V1, "reason": clean_reason}
                )
                + b"\n",
            )
        except OSError:
            pass
        self._closed = True
        self._finalized = False
        return self.status_summary()


@dataclass(frozen=True, slots=True)
class EngineR1CaptureBundle:
    """Verified, read-only Capture Bundle v1 implementing R1BundleReaderProtocol."""

    root: Path
    _manifest: dict[str, Any]
    engine_config: dict[str, Any]
    environment: dict[str, Any]
    workload: Any
    model_graph: dict[str, Any]
    replay_manifest: dict[str, Any]
    output_summary: dict[str, Any]
    checkpoint_index: dict[str, Any]
    events: tuple[dict[str, Any], ...]
    metrics: tuple[dict[str, Any], ...]
    trace: dict[str, Any] | None
    quarantined: bool = False
    quarantine_report: dict[str, Any] = field(default_factory=dict)
    _max_line_bytes: int = DEFAULT_MAX_LINE_BYTES
    _max_collection_len: int = DEFAULT_MAX_COLLECTION_LEN
    _max_nesting_depth: int = DEFAULT_MAX_NESTING_DEPTH

    @property
    def manifest(self) -> Mapping[str, Any]:
        return self._manifest

    def load_checkpoint(self, at_state_seq_no: int | None = None) -> EngineCheckpointV1:
        if self.quarantined:
            raise IllmError(
                ErrorCode.CAPTURE_INCOMPLETE,
                "R1 checkpoints are disabled in quarantine mode",
                {"quarantine_report": dict(self.quarantine_report)},
            )
        checkpoints = self.checkpoint_index.get("checkpoints")
        if not isinstance(checkpoints, list) or not checkpoints:
            raise IllmError(
                ErrorCode.CAPTURE_INCOMPLETE,
                "bundle contains no R1 checkpoints",
                {"replay_capability": self._manifest.get("replay_capability")},
            )
        selected_entry: Mapping[str, Any] | None = None
        if at_state_seq_no is None:
            selected_entry = min(checkpoints, key=lambda item: int(item["at_state_seq_no"]))
        else:
            if type(at_state_seq_no) is not int or at_state_seq_no < 0:
                raise IllmError(ErrorCode.INVALID_ARGUMENT, "at_state_seq_no must be a nonnegative integer")
            for item in checkpoints:
                if item.get("at_state_seq_no") == at_state_seq_no:
                    selected_entry = item
                    break
            if selected_entry is None:
                raise IllmError(
                    ErrorCode.INVALID_ARGUMENT,
                    "requested checkpoint at_state_seq_no does not exist in bundle",
                    {"at_state_seq_no": at_state_seq_no},
                )
        relpath = _validate_relpath(str(selected_entry["path"]))
        if relpath not in self._manifest["files"]:
            _fail("checkpoint path is not covered by manifest files", details={"path": relpath})
        ckpt_path = _safe_bundle_child(self.root, relpath)
        raw_ckpt = _read_json_file_strict(
            ckpt_path,
            artifact=relpath,
            max_file_bytes=self._max_line_bytes,
            max_collection_len=self._max_collection_len,
            max_nesting_depth=self._max_nesting_depth,
        )
        _validate_privacy(raw_ckpt, privacy_mode=str(self._manifest["privacy_mode"]), path=relpath)
        return EngineCheckpointV1.from_dict(raw_ckpt)

    def iter_deltas(self, start_seq_no: int = 1) -> Iterable[StateDeltaV1]:
        if self.quarantined:
            raise IllmError(
                ErrorCode.CAPTURE_INCOMPLETE,
                "R1 state deltas are disabled in quarantine mode",
                {"quarantine_report": dict(self.quarantine_report)},
            )
        if type(start_seq_no) is not int or start_seq_no < 0:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "start_seq_no must be a nonnegative integer")
        deltas_path = _safe_bundle_child(self.root, "state-deltas.jsonl")
        raw_records = _iter_jsonl_strict(
            deltas_path,
            artifact="state-deltas.jsonl",
            max_line_bytes=self._max_line_bytes,
            max_collection_len=self._max_collection_len,
            max_nesting_depth=self._max_nesting_depth,
        )
        privacy_mode = str(self._manifest["privacy_mode"])
        result: list[StateDeltaV1] = []
        for idx, rec in enumerate(raw_records, 1):
            _validate_privacy(rec, privacy_mode=privacy_mode, path=f"state-deltas.jsonl:{idx}")
            delta = StateDeltaV1.from_dict(rec)
            if delta.state_seq_no >= start_seq_no:
                result.append(delta)
        return tuple(result)

    def iter_digests(self) -> Iterable[Mapping[str, Any]]:
        if self.quarantined:
            raise IllmError(
                ErrorCode.CAPTURE_INCOMPLETE,
                "R1 state digests are disabled in quarantine mode",
                {"quarantine_report": dict(self.quarantine_report)},
            )
        digests_path = _safe_bundle_child(self.root, "state-digests.jsonl")
        raw_records = _iter_jsonl_strict(
            digests_path,
            artifact="state-digests.jsonl",
            max_line_bytes=self._max_line_bytes,
            max_collection_len=self._max_collection_len,
            max_nesting_depth=self._max_nesting_depth,
        )
        privacy_mode = str(self._manifest["privacy_mode"])
        for idx, rec in enumerate(raw_records, 1):
            if not isinstance(rec, Mapping):
                _fail("state-digests entry must be an object", details={"line": idx})
            _validate_privacy(rec, privacy_mode=privacy_mode, path=f"state-digests.jsonl:{idx}")
        return tuple(raw_records)

    @classmethod
    def _scan_directory_tree(
        cls,
        root: Path,
        *,
        max_total_bundle_bytes: int,
    ) -> set[str]:
        """Walk root without following links; verify no symlinks/reparse points and bounded size."""
        total_bytes = 0
        relpaths: set[str] = set()
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            current_dir = Path(dirpath)
            if _is_link_or_reparse(current_dir):
                _fail("bundle directory cannot be a symlink or reparse point", details={"path": str(current_dir)})
            for dname in dirnames:
                dpath = current_dir / dname
                if _is_link_or_reparse(dpath):
                    _fail("bundle subdirectory cannot be a symlink or reparse point", details={"path": str(dpath)})
            for fname in filenames:
                fpath = current_dir / fname
                if _is_link_or_reparse(fpath):
                    _fail("bundle file cannot be a symlink or reparse point", details={"path": str(fpath)})
                try:
                    info = fpath.lstat()
                except OSError as exc:
                    raise IllmError(ErrorCode.CAPTURE_CORRUPT, "bundle file is unreadable", {"path": str(fpath)}) from exc
                if not stat.S_ISREG(info.st_mode):
                    _fail("bundle entry is not a regular file", details={"path": str(fpath)})
                total_bytes += info.st_size
                if total_bytes > max_total_bundle_bytes:
                    _fail(
                        "bundle exceeds max_total_bundle_bytes",
                        details={"total_bytes": total_bytes, "max_total_bundle_bytes": max_total_bundle_bytes},
                    )
                rel = fpath.relative_to(root).as_posix()
                _validate_relpath(rel)
                relpaths.add(rel)
        return relpaths

    @classmethod
    def _parse_checksums_txt(cls, path: Path, *, max_line_bytes: int) -> dict[str, str]:
        records: dict[str, str] = {}
        try:
            with path.open("rb") as stream:
                for line_no, raw_line in enumerate(stream, 1):
                    if len(raw_line) > max_line_bytes:
                        _fail("checksums.txt line exceeds limit", details={"line": line_no})
                    stripped = raw_line.rstrip(b"\r\n")
                    if not stripped:
                        continue
                    try:
                        line = stripped.decode("utf-8")
                    except UnicodeDecodeError as exc:
                        raise IllmError(ErrorCode.CAPTURE_CORRUPT, "checksums.txt is not valid UTF-8") from exc
                    if len(line) < 67 or line[64:66] != "  ":
                        _fail("checksums.txt line is malformed", details={"line": line_no})
                    digest = line[:64]
                    relpath = _validate_relpath(line[66:])
                    if _DIGEST_RE.fullmatch(digest) is None:
                        _fail("checksums.txt digest is invalid", details={"line": line_no, "path": relpath})
                    if relpath in records:
                        _fail("duplicate entry in checksums.txt", details={"path": relpath})
                    records[relpath] = digest
        except IllmError:
            raise
        except OSError as exc:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "checksums.txt is unreadable") from exc
        return records

    @classmethod
    def open(
        cls,
        path: Path,
        *,
        max_total_bundle_bytes: int = DEFAULT_MAX_TOTAL_BUNDLE_BYTES,
        max_line_bytes: int = DEFAULT_MAX_LINE_BYTES,
        max_collection_len: int = DEFAULT_MAX_COLLECTION_LEN,
        max_nesting_depth: int = DEFAULT_MAX_NESTING_DEPTH,
    ) -> EngineR1CaptureBundle:
        """Strictly verify and open a finalized Capture Bundle v1 (complete or clean quota-truncated)."""
        requested = Path(path)
        _check_plain_path(requested, argument=False)
        if requested.is_symlink():
            _fail("capture bundle root cannot be a symbolic link")
        root = requested.resolve()
        if not root.is_dir():
            _fail("capture bundle root must be an ordinary directory", ErrorCode.CAPTURE_INCOMPLETE)

        present_relpaths = cls._scan_directory_tree(root, max_total_bundle_bytes=max_total_bundle_bytes)

        if (root / "INCOMPLETE").exists() or not (root / "COMPLETE").is_file():
            raise IllmError(
                ErrorCode.CAPTURE_INCOMPLETE,
                "capture bundle is incomplete or unfinalized (use open_quarantine for verified R0 inspection)",
                {"path": str(root)},
            )

        if "manifest.json" not in present_relpaths:
            _fail("bundle manifest.json is missing", ErrorCode.CAPTURE_INCOMPLETE)
        manifest = _read_json_file_strict(
            _safe_bundle_child(root, "manifest.json"),
            artifact="manifest.json",
            max_file_bytes=max_line_bytes,
            max_collection_len=max_collection_len,
            max_nesting_depth=max_nesting_depth,
        )
        if not isinstance(manifest, dict):
            _fail("manifest.json must be an object")

        ver = manifest.get("capture_bundle_version")
        if type(ver) is not int or ver != CAPTURE_BUNDLE_VERSION_V1:
            _fail("unsupported capture_bundle_version", ErrorCode.UNSUPPORTED_SCHEMA, {"capture_bundle_version": ver})
        if manifest.get("encoding") != ENCODING_JSON or manifest.get("compression") != COMPRESSION_NONE:
            _fail(
                "unsupported capture encoding/compression",
                ErrorCode.UNSUPPORTED_SCHEMA,
                {"encoding": manifest.get("encoding"), "compression": manifest.get("compression")},
            )

        missing_keys = _MANIFEST_REQUIRED_KEYS - set(manifest)
        extra_keys = set(manifest) - (_MANIFEST_REQUIRED_KEYS | _MANIFEST_OPTIONAL_KEYS)
        if missing_keys or extra_keys:
            _fail(
                "manifest.json fields do not match Capture Bundle v1 schema",
                details={"missing": sorted(missing_keys), "extra": sorted(extra_keys)},
            )

        privacy_mode = manifest.get("privacy_mode")
        if privacy_mode not in VALID_PRIVACY_MODES:
            _fail("unsupported manifest privacy_mode", ErrorCode.UNSUPPORTED_SCHEMA, {"privacy_mode": privacy_mode})
        if privacy_mode == "metadata_only" and "privacy_warning" in manifest:
            _fail("metadata_only manifest must not set equality_only privacy_warning")
        if privacy_mode == "equality_only" and (
            not isinstance(manifest.get("privacy_warning"), str) or not manifest.get("privacy_warning")
        ):
            _fail("equality_only manifest must include nonempty privacy_warning")

        if manifest.get("capture_kind") not in VALID_CAPTURE_KINDS:
            _fail("unsupported capture_kind", ErrorCode.UNSUPPORTED_SCHEMA)
        if manifest.get("replay_capability") not in VALID_REPLAY_CAPABILITIES:
            _fail("unsupported replay_capability", ErrorCode.UNSUPPORTED_SCHEMA)
        if (
            manifest.get("event_envelope_version") != EVENT_ENVELOPE_VERSION_V03
            or manifest.get("event_catalog") != EVENT_CATALOG_V03
            or manifest.get("state_schema_version") != STATE_SCHEMA_VERSION_V1
            or manifest.get("digest_schema_version") != DIGEST_SCHEMA_VERSION_V1
        ):
            _fail("unsupported event/state/digest schema version in manifest", ErrorCode.UNSUPPORTED_SCHEMA)

        _validate_privacy(manifest, privacy_mode=str(privacy_mode), path="manifest")

        projection = {k: v for k, v in manifest.items() if k != "manifest_digest"}
        if manifest["manifest_digest"] != sha256_json(projection):
            _fail("manifest_digest mismatch")
        if manifest["finalized"] is not True:
            _fail("bundle manifest is not finalized", ErrorCode.CAPTURE_INCOMPLETE)

        complete_text = _safe_bundle_child(root, "COMPLETE").read_text(encoding="ascii")
        if complete_text != manifest["manifest_digest"] + "\n":
            _fail("COMPLETE marker digest disagrees with manifest_digest")

        if "checksums.txt" not in present_relpaths:
            _fail("checksums.txt is missing", ErrorCode.CAPTURE_INCOMPLETE)
        checksums_path = _safe_bundle_child(root, "checksums.txt")
        if sha256_file(checksums_path) != manifest["checksums_sha256"]:
            _fail("checksums.txt SHA-256 mismatch")

        checksums_map = cls._parse_checksums_txt(checksums_path, max_line_bytes=max_line_bytes)
        manifest_files = manifest["files"]
        if not isinstance(manifest_files, dict):
            _fail("manifest.files must be an object")
        validated_manifest_files: dict[str, dict[str, Any]] = {}
        for raw_rel, entry in manifest_files.items():
            rel = _validate_relpath(str(raw_rel))
            if not isinstance(entry, dict) or set(entry) != {"sha256", "size_bytes"}:
                _fail("manifest.files entry must have sha256 and size_bytes", details={"path": rel})
            if not isinstance(entry["sha256"], str) or _DIGEST_RE.fullmatch(entry["sha256"]) is None:
                _fail("manifest.files sha256 is invalid", details={"path": rel})
            if type(entry["size_bytes"]) is not int or entry["size_bytes"] < 0:
                _fail("manifest.files size_bytes is invalid", details={"path": rel})
            validated_manifest_files[rel] = entry

        if set(checksums_map) != set(validated_manifest_files):
            _fail(
                "checksums.txt coverage disagrees with manifest.files",
                details={
                    "only_in_checksums": sorted(set(checksums_map) - set(validated_manifest_files)),
                    "only_in_manifest": sorted(set(validated_manifest_files) - set(checksums_map)),
                },
            )
        if not _REQUIRED_BUNDLE_FILES <= set(validated_manifest_files):
            _fail(
                "bundle omits required artifacts",
                ErrorCode.CAPTURE_INCOMPLETE,
                {"missing": sorted(_REQUIRED_BUNDLE_FILES - set(validated_manifest_files))},
            )

        expected_tree = set(validated_manifest_files) | {"manifest.json", "checksums.txt", "COMPLETE"}
        if present_relpaths != expected_tree:
            _fail(
                "bundle directory contents do not match manifest coverage",
                details={
                    "unexpected": sorted(present_relpaths - expected_tree),
                    "missing": sorted(expected_tree - present_relpaths),
                },
            )

        for rel, entry in validated_manifest_files.items():
            if checksums_map[rel] != entry["sha256"]:
                _fail("checksums.txt disagrees with manifest.files sha256", details={"path": rel})
            artifact_path = _safe_bundle_child(root, rel)
            actual_size = artifact_path.stat().st_size
            if actual_size != entry["size_bytes"]:
                _fail(
                    "bundle file size mismatch",
                    details={"path": rel, "expected": entry["size_bytes"], "actual": actual_size},
                )
            if sha256_file(artifact_path) != entry["sha256"]:
                _fail("bundle file SHA-256 mismatch", details={"path": rel})

        CaptureQuotaConfig.from_dict(manifest["quotas"])

        def _load_json(rel: str) -> Any:
            obj = _read_json_file_strict(
                _safe_bundle_child(root, rel),
                artifact=rel,
                max_file_bytes=max_line_bytes,
                max_collection_len=max_collection_len,
                max_nesting_depth=max_nesting_depth,
            )
            _validate_privacy(obj, privacy_mode=str(privacy_mode), path=rel)
            return obj

        engine_config = _load_json("engine-config.json")
        environment = _load_json("environment.json")
        workload = _load_json("workload.json")
        model_graph = _load_json("model-graph.json")
        replay_manifest = _load_json("replay-manifest.json")
        output_summary = _load_json("output-summary.json")
        checkpoint_index = _load_json("checkpoints/checkpoint-index.json")
        trace_obj = _load_json("trace.json")

        for name, obj in (
            ("engine-config.json", engine_config),
            ("environment.json", environment),
            ("model-graph.json", model_graph),
            ("replay-manifest.json", replay_manifest),
            ("output-summary.json", output_summary),
            ("checkpoints/checkpoint-index.json", checkpoint_index),
            ("trace.json", trace_obj),
        ):
            if not isinstance(obj, dict):
                _fail(f"{name} must be a JSON object")

        ckpt_entries = checkpoint_index.get("checkpoints")
        if not isinstance(ckpt_entries, list):
            _fail("checkpoint-index.json checkpoints must be a list")
        for ckpt_entry in ckpt_entries:
            if not isinstance(ckpt_entry, Mapping):
                _fail("checkpoint-index entry must be an object")
            ckpt_rel = _validate_relpath(str(ckpt_entry.get("path", "")))
            if ckpt_rel not in validated_manifest_files:
                _fail("checkpoint-index references untracked file", details={"path": ckpt_rel})
            ckpt_obj = _load_json(ckpt_rel)
            if not isinstance(ckpt_obj, dict):
                _fail("checkpoint file must be a JSON object", details={"path": ckpt_rel})

        raw_events = _iter_jsonl_strict(
            _safe_bundle_child(root, "events.jsonl"),
            artifact="events.jsonl",
            max_line_bytes=max_line_bytes,
            max_collection_len=max_collection_len,
            max_nesting_depth=max_nesting_depth,
        )
        events = tuple(_validate_event_dict(ev, privacy_mode=str(privacy_mode)) for ev in raw_events)

        raw_metrics = _iter_jsonl_strict(
            _safe_bundle_child(root, "metrics.jsonl"),
            artifact="metrics.jsonl",
            max_line_bytes=max_line_bytes,
            max_collection_len=max_collection_len,
            max_nesting_depth=max_nesting_depth,
        )
        for idx, met in enumerate(raw_metrics, 1):
            if not isinstance(met, dict):
                _fail("metrics.jsonl entry must be a JSON object", details={"line": idx})
            _validate_privacy(met, privacy_mode=str(privacy_mode), path=f"metrics.jsonl:{idx}")

        # Validate hostile JSON / privacy / limits on state-deltas.jsonl & state-digests.jsonl
        raw_deltas = _iter_jsonl_strict(
            _safe_bundle_child(root, "state-deltas.jsonl"),
            artifact="state-deltas.jsonl",
            max_line_bytes=max_line_bytes,
            max_collection_len=max_collection_len,
            max_nesting_depth=max_nesting_depth,
        )
        for idx, d in enumerate(raw_deltas, 1):
            if not isinstance(d, dict):
                _fail("state-deltas.jsonl entry must be a JSON object", details={"line": idx})
            _validate_privacy(d, privacy_mode=str(privacy_mode), path=f"state-deltas.jsonl:{idx}")

        raw_digests = _iter_jsonl_strict(
            _safe_bundle_child(root, "state-digests.jsonl"),
            artifact="state-digests.jsonl",
            max_line_bytes=max_line_bytes,
            max_collection_len=max_collection_len,
            max_nesting_depth=max_nesting_depth,
        )
        for idx, d in enumerate(raw_digests, 1):
            if not isinstance(d, dict):
                _fail("state-digests.jsonl entry must be a JSON object", details={"line": idx})
            _validate_privacy(d, privacy_mode=str(privacy_mode), path=f"state-digests.jsonl:{idx}")

        if type(manifest["event_count"]) is not int or manifest["event_count"] != len(events):
            _fail("manifest event_count disagrees with events.jsonl")
        if type(manifest["delta_count"]) is not int or manifest["delta_count"] != len(raw_deltas):
            _fail("manifest delta_count disagrees with state-deltas.jsonl")
        if type(manifest["checkpoint_count"]) is not int or manifest["checkpoint_count"] != len(ckpt_entries):
            _fail("manifest checkpoint_count disagrees with checkpoint-index.json")

        return cls(
            root=root,
            _manifest=manifest,
            engine_config=engine_config,
            environment=environment,
            workload=workload,
            model_graph=model_graph,
            replay_manifest=replay_manifest,
            output_summary=output_summary,
            checkpoint_index=checkpoint_index,
            events=events,
            metrics=tuple(raw_metrics),
            trace=trace_obj,
            quarantined=False,
            quarantine_report={},
            _max_line_bytes=max_line_bytes,
            _max_collection_len=max_collection_len,
            _max_nesting_depth=max_nesting_depth,
        )

    @classmethod
    def open_quarantine(
        cls,
        path: Path,
        *,
        max_total_bundle_bytes: int = DEFAULT_MAX_TOTAL_BUNDLE_BYTES,
        max_line_bytes: int = DEFAULT_MAX_LINE_BYTES,
        max_collection_len: int = DEFAULT_MAX_COLLECTION_LEN,
        max_nesting_depth: int = DEFAULT_MAX_NESTING_DEPTH,
    ) -> EngineR1CaptureBundle:
        """Inspect verified R0 artifacts from an incomplete/corrupt directory with R1 strictly disabled."""
        requested = Path(path)
        _check_plain_path(requested, argument=False)
        if requested.is_symlink():
            _fail("capture bundle root cannot be a symbolic link")
        root = requested.resolve()
        if not root.is_dir():
            _fail("capture bundle root must be an ordinary directory", ErrorCode.CAPTURE_INCOMPLETE)

        present_relpaths = cls._scan_directory_tree(root, max_total_bundle_bytes=max_total_bundle_bytes)

        reasons: list[str] = ["quarantine_mode"]
        if (root / "INCOMPLETE").exists():
            reasons.append("incomplete_marker_present")
        if not (root / "COMPLETE").is_file():
            reasons.append("complete_marker_missing")

        verified_artifacts: list[str] = []
        corrupt_artifacts: list[str] = []
        missing_artifacts: list[str] = []

        raw_manifest: dict[str, Any] = {}
        privacy_mode = "metadata_only"
        if "manifest.json" in present_relpaths:
            try:
                parsed_manifest = _read_json_file_strict(
                    _safe_bundle_child(root, "manifest.json"),
                    artifact="manifest.json",
                    max_file_bytes=max_line_bytes,
                    max_collection_len=max_collection_len,
                    max_nesting_depth=max_nesting_depth,
                )
                if isinstance(parsed_manifest, dict):
                    cand_pm = parsed_manifest.get("privacy_mode", "metadata_only")
                    if cand_pm in VALID_PRIVACY_MODES:
                        privacy_mode = str(cand_pm)
                    _validate_privacy(parsed_manifest, privacy_mode=privacy_mode, path="manifest")
                    raw_manifest = parsed_manifest
                    projection = {k: v for k, v in parsed_manifest.items() if k != "manifest_digest"}
                    if parsed_manifest.get("manifest_digest") != sha256_json(projection):
                        corrupt_artifacts.append("manifest.json")
                        reasons.append("manifest_digest_mismatch")
                    else:
                        verified_artifacts.append("manifest.json")
            except IllmError as exc:
                if "privacy" in exc.message or "forbid" in exc.message or "duplicate" in exc.message or "limit" in exc.message or "depth" in exc.message:
                    raise
                corrupt_artifacts.append("manifest.json")
                reasons.append("manifest_corrupt")
        else:
            missing_artifacts.append("manifest.json")

        checksums_map: dict[str, str] | None = None
        if "checksums.txt" in present_relpaths:
            try:
                checksums_map = cls._parse_checksums_txt(
                    _safe_bundle_child(root, "checksums.txt"),
                    max_line_bytes=max_line_bytes,
                )
                expected_csum_sha = raw_manifest.get("checksums_sha256")
                if isinstance(expected_csum_sha, str) and sha256_file(_safe_bundle_child(root, "checksums.txt")) != expected_csum_sha:
                    corrupt_artifacts.append("checksums.txt")
                    reasons.append("checksums_sha256_mismatch")
                else:
                    verified_artifacts.append("checksums.txt")
            except IllmError:
                corrupt_artifacts.append("checksums.txt")
                reasons.append("checksums_corrupt")
                checksums_map = None
        else:
            reasons.append("checksums_missing")

        def _is_checksum_ok(rel: str) -> bool:
            if rel not in present_relpaths:
                missing_artifacts.append(rel)
                return False
            if checksums_map is not None:
                expected = checksums_map.get(rel)
                if expected is None:
                    corrupt_artifacts.append(rel)
                    return False
                if sha256_file(_safe_bundle_child(root, rel)) != expected:
                    corrupt_artifacts.append(rel)
                    reasons.append(f"checksum_mismatch:{rel}")
                    return False
            return True

        def _try_load_json(rel: str, default: Any) -> Any:
            if not _is_checksum_ok(rel):
                return default
            try:
                obj = _read_json_file_strict(
                    _safe_bundle_child(root, rel),
                    artifact=rel,
                    max_file_bytes=max_line_bytes,
                    max_collection_len=max_collection_len,
                    max_nesting_depth=max_nesting_depth,
                )
                _validate_privacy(obj, privacy_mode=privacy_mode, path=rel)
                verified_artifacts.append(rel)
                return obj
            except IllmError as exc:
                if "forbid" in exc.message or "limit" in exc.message or "depth" in exc.message or "duplicate" in exc.message:
                    raise
                corrupt_artifacts.append(rel)
                return default

        engine_config = _try_load_json("engine-config.json", {})
        environment = _try_load_json("environment.json", {})
        workload = _try_load_json("workload.json", {})
        model_graph = _try_load_json("model-graph.json", {})
        output_summary = _try_load_json("output-summary.json", {})

        events: tuple[dict[str, Any], ...] = ()
        events_verified = False
        if _is_checksum_ok("events.jsonl"):
            try:
                raw_events = _iter_jsonl_strict(
                    _safe_bundle_child(root, "events.jsonl"),
                    artifact="events.jsonl",
                    max_line_bytes=max_line_bytes,
                    max_collection_len=max_collection_len,
                    max_nesting_depth=max_nesting_depth,
                )
                events = tuple(_validate_event_dict(ev, privacy_mode=privacy_mode) for ev in raw_events)
                verified_artifacts.append("events.jsonl")
                events_verified = True
            except IllmError as exc:
                if "forbid" in exc.message or "limit" in exc.message or "depth" in exc.message or "duplicate" in exc.message:
                    raise
                corrupt_artifacts.append("events.jsonl")
                reasons.append("events_corrupt")

        metrics: tuple[dict[str, Any], ...] = ()
        if _is_checksum_ok("metrics.jsonl"):
            try:
                raw_metrics = _iter_jsonl_strict(
                    _safe_bundle_child(root, "metrics.jsonl"),
                    artifact="metrics.jsonl",
                    max_line_bytes=max_line_bytes,
                    max_collection_len=max_collection_len,
                    max_nesting_depth=max_nesting_depth,
                )
                for idx, met in enumerate(raw_metrics, 1):
                    if isinstance(met, dict):
                        _validate_privacy(met, privacy_mode=privacy_mode, path=f"metrics.jsonl:{idx}")
                metrics = tuple(m for m in raw_metrics if isinstance(m, dict))
                verified_artifacts.append("metrics.jsonl")
            except IllmError as exc:
                if "forbid" in exc.message or "limit" in exc.message or "depth" in exc.message or "duplicate" in exc.message:
                    raise
                corrupt_artifacts.append("metrics.jsonl")

        r0_cap = "R0" if events_verified else "NON_REPLAYABLE"

        synthetic_manifest: dict[str, Any] = {
            "capture_bundle_version": CAPTURE_BUNDLE_VERSION_V1,
            "capture_kind": str(raw_manifest.get("capture_kind", ENGINE_R0_CAPTURE_KIND)),
            "encoding": ENCODING_JSON,
            "compression": COMPRESSION_NONE,
            "created_at_utc": str(raw_manifest.get("created_at_utc", "")),
            "finalized": False,
            "replayable": False,
            "replay_capability": r0_cap,
            "non_replayable_reasons": sorted(set(reasons)),
            "truncated": bool(raw_manifest.get("truncated", True)),
            "truncation_reason": raw_manifest.get("truncation_reason") or "quarantine_incomplete",
            "critical_event_drop_count": int(raw_manifest.get("critical_event_drop_count", 0))
            if type(raw_manifest.get("critical_event_drop_count")) is int
            else 0,
            "noncritical_event_drop_count": int(raw_manifest.get("noncritical_event_drop_count", 0))
            if type(raw_manifest.get("noncritical_event_drop_count")) is int
            else 0,
            "privacy_mode": privacy_mode,
            "event_envelope_version": EVENT_ENVELOPE_VERSION_V03,
            "event_catalog": EVENT_CATALOG_V03,
            "state_schema_version": STATE_SCHEMA_VERSION_V1,
            "digest_schema_version": DIGEST_SCHEMA_VERSION_V1,
            "identity": raw_manifest.get("identity", {}) if isinstance(raw_manifest.get("identity"), dict) else {},
            "quotas": raw_manifest.get("quotas", CaptureQuotaConfig().to_dict())
            if isinstance(raw_manifest.get("quotas"), dict)
            else CaptureQuotaConfig().to_dict(),
            "checkpoint_interval_steps": raw_manifest.get("checkpoint_interval_steps", 100)
            if type(raw_manifest.get("checkpoint_interval_steps")) is int
            else 100,
            "step_count": raw_manifest.get("step_count", 0) if type(raw_manifest.get("step_count")) is int else 0,
            "event_count": len(events),
            "delta_count": 0,
            "checkpoint_count": 0,
            "initial_state_digest": _EMPTY_STATE_SENTINEL_DIGEST,
            "final_state_digest": _EMPTY_STATE_SENTINEL_DIGEST,
            "checksums_sha256": str(raw_manifest.get("checksums_sha256", "")),
            "files": {},
            "manifest_digest": str(raw_manifest.get("manifest_digest", sha256_json({"quarantine": str(root)}))),
        }

        quarantine_report = {
            "quarantined": True,
            "r1_disabled": True,
            "verified_artifacts": sorted(set(verified_artifacts)),
            "corrupt_artifacts": sorted(set(corrupt_artifacts)),
            "missing_artifacts": sorted(set(missing_artifacts)),
            "reasons": sorted(set(reasons)),
        }

        return cls(
            root=root,
            _manifest=synthetic_manifest,
            engine_config=engine_config if isinstance(engine_config, dict) else {},
            environment=environment if isinstance(environment, dict) else {},
            workload=workload,
            model_graph=model_graph if isinstance(model_graph, dict) else {},
            replay_manifest={
                "schema_version": 1,
                "capture_bundle_version": CAPTURE_BUNDLE_VERSION_V1,
                "replay_capability": r0_cap,
                "supported_modes": ["trace", "query"] if r0_cap == "R0" else [],
                "unsupported_modes": {
                    "state": ["r1_disabled_in_quarantine"],
                    "execute": ["numerical_inputs", "token_ids", "kv_tensors", "rng_reexecution_inputs"],
                    "what-if": ["scheduler_policy_simulation", "counterfactual_workload_execution"],
                },
                "encoding": ENCODING_JSON,
                "compression": COMPRESSION_NONE,
            },
            output_summary=output_summary if isinstance(output_summary, dict) else {},
            checkpoint_index={"schema_version": 1, "checkpoints": []},
            events=events,
            metrics=metrics,
            trace=None,
            quarantined=True,
            quarantine_report=quarantine_report,
            _max_line_bytes=max_line_bytes,
            _max_collection_len=max_collection_len,
            _max_nesting_depth=max_nesting_depth,
        )
