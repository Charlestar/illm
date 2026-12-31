"""V0.6 metadata-only R0 schedule and chunked-prefill capture/inspection bundle."""

from __future__ import annotations

import json
import os
import re
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, NoReturn, Sequence, cast

from illm.canonical import canonical_json_bytes, sha256_file, sha256_json
from illm.domain.batched_events import (
    BatchedEvent,
    BatchedEventKind as BK,
    EVENT_CATALOG_V03,
    EVENT_ENVELOPE_VERSION_V03,
    validate_four_field_ownership_mapping,
    validate_no_forbidden_v06_keys,
    validate_no_forbidden_v07_keys,
)
from illm.domain.errors import ErrorCode, IllmError
from illm.domain.streaming_events import thaw_metadata, validate_metadata


__all__ = [
    "SCHEDULE_CAPTURE_KIND",
    "SCHEDULE_CAPTURE_SCHEMA_VERSION",
    "ScheduleCaptureBundle",
    "ScheduleCaptureSession",
    "build_kv_inspection_report",
    "build_schedule_inspection_report",
]


SCHEDULE_CAPTURE_KIND = "schedule_r0_v1"
SCHEDULE_CAPTURE_SCHEMA_VERSION = 1
FACT_FILES = ("events.jsonl", "plans.jsonl")
CHECKSUM_FILE = "checksums.json"
MANIFEST_FILE = "capture-manifest.json"
COMPLETE_FILE = "COMPLETE"
INCOMPLETE_FILE = "INCOMPLETE"
CAPABILITIES = ["R0"]
MANIFEST_FIELDS = {
    "capture_kind",
    "schema_version",
    "finalized",
    "event_envelope_version",
    "event_catalog",
    "capabilities",
    "prefix_capability_absent",
    "privacy_mode",
    "replayable",
    "non_replayable_reasons",
    "critical_event_drop_count",
    "identity",
    "chunk_policy",
    "chunk_policy_digest",
    "step_count",
    "event_count",
    "plan_count",
    "request_summaries",
    "files",
    "manifest_digest",
}
MANIFEST_FIELDS_V07 = MANIFEST_FIELDS | {"prefix_cache_policy", "prefix_cache_digest"}
_DIGEST_RE = re.compile(r"[0-9a-f]{64}")


def _fail(
    message: str,
    code: ErrorCode = ErrorCode.CAPTURE_CORRUPT,
    details: Mapping[str, Any] | None = None,
) -> NoReturn:
    raise IllmError(code, message, details)


def _check_plain_path(path: Path) -> None:
    for item in (path, *path.parents):
        try:
            info = item.lstat()
        except FileNotFoundError:
            continue
        except OSError as exc:
            _fail("schedule capture path is unreadable", details={"path": str(item)})
        if stat.S_ISLNK(info.st_mode) or int(getattr(info, "st_file_attributes", 0)) & 0x400:
            _fail("schedule capture path cannot contain links or reparse points", details={"path": str(item)})


def _atomic_bytes(path: Path, data: bytes) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _decode_json(text: str, *, artifact: str) -> Any:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                _fail("duplicate JSON field in schedule capture", details={"artifact": artifact, "field": key})
            result[key] = value
        return result

    def reject_constant(value: str) -> NoReturn:
        _fail("non-finite JSON constant in schedule capture", details={"artifact": artifact, "value": value})

    try:
        return json.loads(text, object_pairs_hook=unique, parse_constant=reject_constant)
    except IllmError:
        raise
    except (TypeError, ValueError) as exc:
        raise IllmError(
            ErrorCode.CAPTURE_CORRUPT,
            "schedule capture JSON is malformed",
            {"artifact": artifact},
        ) from exc


def _read_json(path: Path) -> Any:
    try:
        return _decode_json(path.read_text(encoding="utf-8"), artifact=path.name)
    except IllmError:
        raise
    except (OSError, UnicodeError) as exc:
        raise IllmError(
            ErrorCode.CAPTURE_CORRUPT,
            "schedule capture JSON is unreadable",
            {"artifact": path.name},
        ) from exc


def _validate_clean_metadata(value: Mapping[str, Any], *, name: str) -> dict[str, Any]:
    cleaned = validate_metadata(value, name=name)
    validate_no_forbidden_v06_keys(cleaned, path=name)
    return cleaned


def _validate_clean_v07_metadata(value: Mapping[str, Any], *, name: str) -> dict[str, Any]:
    cleaned = validate_metadata(value, name=name)
    validate_no_forbidden_v07_keys(cleaned, path=name)
    return cleaned


def _validate_plan_record(record: Mapping[str, Any], *, prefix_capability_absent: bool = True) -> dict[str, Any]:
    cleaned = (
        _validate_clean_metadata(record, name="plan_record")
        if prefix_capability_absent
        else _validate_clean_v07_metadata(record, name="plan_record")
    )
    required = {
        "step_id",
        "snapshot_version",
        "policy",
        "prefill_mode",
        "plan_digest",
        "budget_tokens_used",
        "prefill_tokens_used",
        "active_sequences_planned",
        "decisions",
        "mixed_rows",
        "decode_reservation",
        "chunk_policy",
        "attention_plan_v2",
        "rolled_back",
        "rollback_reason",
    }
    missing = required - set(cleaned)
    if missing:
        _fail("schedule plan record omits required metadata", details={"missing": sorted(missing)})
    if type(cleaned["step_id"]) is not int or cleaned["step_id"] < 0:
        _fail("schedule plan record step_id must be nonnegative")
    if type(cleaned["budget_tokens_used"]) is not int or cleaned["budget_tokens_used"] < 0:
        _fail("schedule plan record budget_tokens_used must be nonnegative")
    if type(cleaned["prefill_tokens_used"]) is not int or cleaned["prefill_tokens_used"] < 0:
        _fail("schedule plan record prefill_tokens_used must be nonnegative")
    if type(cleaned["rolled_back"]) is not bool:
        _fail("schedule plan record rolled_back must be bool")
    if not isinstance(cleaned["mixed_rows"], list) or not isinstance(cleaned["decisions"], list):
        _fail("schedule plan record mixed_rows and decisions must be lists")
    attn = cleaned["attention_plan_v2"]
    if attn is not None:
        if not isinstance(attn, dict):
            _fail("attention_plan_v2 metadata must be an object or null")
        attn_required = {
            "schema_version",
            "backend",
            "num_rows",
            "row_types",
            "request_ids",
            "query_lengths",
            "context_lengths",
            "sequence_lengths",
            "query_indptr",
            "total_valid_query_tokens",
            "padded_query_tokens",
            "positions",
            "valid_token_mask",
            "page_size_tokens",
            "block_tables",
            "expected_table_versions",
            "expected_request_generations",
            "write_positions",
            "write_slots",
        }
        attn_missing = attn_required - set(attn)
        if attn_missing:
            _fail("attention_plan_v2 metadata omits required fields", details={"missing": sorted(attn_missing)})
        if attn["schema_version"] != 2:
            _fail("attention_plan_v2 schema_version must be 2")
        indptr = attn["query_indptr"]
        if (
            not isinstance(indptr, list)
            or len(indptr) != attn["num_rows"] + 1
            or indptr[0] != 0
            or indptr[-1] != attn["total_valid_query_tokens"]
        ):
            _fail("attention_plan_v2 query_indptr is inconsistent")
    return cleaned


def _validate_event_sequence(
    events: tuple[BatchedEvent, ...],
    plans: tuple[dict[str, Any], ...],
    *,
    complete: bool,
    prefix_capability_absent: bool = True,
) -> None:
    prev_ns = -1
    producer: str | None = None
    step_events_seen: set[int] = set()
    attn_built_steps: set[int] = set()
    rolled_back_steps: set[int] = set()
    planned_chunks: dict[tuple[int, str, int, int], dict[str, Any]] = {}
    resolved_chunks: dict[tuple[int, str, int, int], str] = {}
    eviction_stage: dict[tuple[str, str], str] = {}

    for idx, ev in enumerate(events):
        if ev.producer_seq_no != idx:
            _fail(
                "schedule capture producer_seq_no has a gap or duplicate",
                details={"expected": idx, "actual": ev.producer_seq_no},
            )
        if producer is not None and ev.producer != producer:
            _fail("schedule capture must contain one ordered producer")
        if ev.monotonic_ns < prev_ns:
            _fail("schedule capture monotonic_ns regressed")
        producer = ev.producer
        prev_ns = ev.monotonic_ns

        payload = thaw_metadata(ev.payload)
        if prefix_capability_absent:
            if 3310 <= int(ev.kind) <= 3399:
                _fail(
                    "V0.7 prefix events are forbidden when prefix_capability_absent is True",
                    details={"kind": ev.kind.wire_name},
                )
            validate_no_forbidden_v06_keys(payload, path="event.payload")
        else:
            validate_no_forbidden_v07_keys(payload, path="event.payload")

        if ev.kind is BK.SCHEDULER_STEP:
            step_events_seen.add(int(payload["step_id"]))
        elif ev.kind is BK.ATTENTION_PLAN_V2_BUILT:
            attn_built_steps.add(int(payload["step_id"]))
        elif ev.kind is BK.SCHEDULER_PLAN_ROLLED_BACK:
            rolled_back_steps.add(int(payload["step_id"]))
        elif ev.kind is BK.SCHEDULER_PREFILL_CHUNK_PLANNED:
            key = (
                int(payload["step_id"]),
                str(payload["request_id"]),
                int(payload["start_token"]),
                int(payload["end_token"]),
            )
            if key in planned_chunks:
                _fail("duplicate SCHEDULER_PREFILL_CHUNK_PLANNED event", details={"key": list(key)})
            planned_chunks[key] = payload
        elif ev.kind in {BK.SCHEDULER_CHUNK_COMMITTED, BK.SCHEDULER_CHUNK_ABORTED}:
            key = (
                int(payload["step_id"]),
                str(payload["request_id"]),
                int(payload["start_token"]),
                int(payload["end_token"]),
            )
            if key not in planned_chunks:
                _fail(
                    "chunk resolution event lacks preceding SCHEDULER_PREFILL_CHUNK_PLANNED",
                    ErrorCode.CAPTURE_INCOMPLETE,
                    {"key": list(key), "kind": ev.kind.wire_name},
                )
            if key in resolved_chunks:
                _fail("duplicate chunk resolution event", details={"key": list(key)})
            resolved_chunks[key] = ev.kind.wire_name
        elif ev.kind is BK.KV_INDEX_ENTRY_REMOVED:
            ev_key = (str(payload["transaction_id"]), str(payload["extent_id"]))
            if ev_key in eviction_stage:
                _fail(
                    "duplicate KV_INDEX_ENTRY_REMOVED for eviction transaction",
                    details={"transaction_id": ev_key[0], "extent_id": ev_key[1]},
                )
            before = payload["ownership_before"]
            if before["request_lease_count"] != 0 or before["inflight_reader_writer_count"] != 0:
                _fail(
                    "eviction index removal occurred with active request lease or inflight access",
                    details={"transaction_id": ev_key[0], "extent_id": ev_key[1]},
                )
            eviction_stage[ev_key] = "INDEX_REMOVED"
        elif ev.kind is BK.KV_CACHE_OWNER_CLEARED:
            ev_key = (str(payload["transaction_id"]), str(payload["extent_id"]))
            prior = eviction_stage.get(ev_key)
            if prior is None:
                _fail(
                    "KV_CACHE_OWNER_CLEARED lacks preceding KV_INDEX_ENTRY_REMOVED",
                    ErrorCode.CAPTURE_INCOMPLETE,
                    {"transaction_id": ev_key[0], "extent_id": ev_key[1]},
                )
            if prior != "INDEX_REMOVED":
                _fail(
                    "duplicate or out-of-order KV_CACHE_OWNER_CLEARED",
                    details={"transaction_id": ev_key[0], "extent_id": ev_key[1], "prior_stage": prior},
                )
            after = payload["ownership_after"]
            if after["cache_owner"] is not None or after["cache_indexed"] is not False:
                _fail(
                    "KV_CACHE_OWNER_CLEARED must leave cache_owner=None and cache_indexed=False",
                    details={"transaction_id": ev_key[0], "extent_id": ev_key[1]},
                )
            eviction_stage[ev_key] = "OWNER_CLEARED"
        elif ev.kind is BK.KV_PAGE_EVICTED:
            ev_key = (str(payload["transaction_id"]), str(payload["extent_id"]))
            prior = eviction_stage.get(ev_key)
            if prior != "OWNER_CLEARED":
                if prior == "PAGE_EVICTED":
                    _fail(
                        "duplicate KV_PAGE_EVICTED for eviction transaction",
                        details={"transaction_id": ev_key[0], "extent_id": ev_key[1]},
                    )
                _fail(
                    "KV_PAGE_EVICTED requires preceding KV_INDEX_ENTRY_REMOVED and KV_CACHE_OWNER_CLEARED",
                    ErrorCode.CAPTURE_INCOMPLETE,
                    {"transaction_id": ev_key[0], "extent_id": ev_key[1], "prior_stage": prior},
                )
            after = payload["ownership_after"]
            if (
                after["request_lease_count"] != 0
                or after["inflight_reader_writer_count"] != 0
                or after["cache_indexed"] is not False
                or after["cache_owner"] is not None
            ):
                _fail(
                    "KV_PAGE_EVICTED must leave zeroed four-field ownership_after",
                    details={"transaction_id": ev_key[0], "extent_id": ev_key[1]},
                )
            eviction_stage[ev_key] = "PAGE_EVICTED"

    if complete:
        unresolved = sorted(set(planned_chunks) - set(resolved_chunks))
        if unresolved:
            _fail(
                "schedule capture ends with unresolved planned prefill chunks",
                ErrorCode.CAPTURE_INCOMPLETE,
                {"unresolved_chunks": [list(item) for item in unresolved]},
            )
        for plan in plans:
            sid = int(plan["step_id"])
            if sid not in step_events_seen:
                _fail(
                    "schedule plan step lacks SCHEDULER_STEP event (dropped critical event)",
                    ErrorCode.CAPTURE_INCOMPLETE,
                    {"step_id": sid},
                )
            if plan["rolled_back"] and sid not in rolled_back_steps:
                _fail(
                    "rolled back schedule plan lacks SCHEDULER_PLAN_ROLLED_BACK event",
                    ErrorCode.CAPTURE_INCOMPLETE,
                    {"step_id": sid},
                )
            if plan["attention_plan_v2"] is not None and sid not in attn_built_steps:
                _fail(
                    "mixed schedule plan lacks ATTENTION_PLAN_V2_BUILT event",
                    ErrorCode.CAPTURE_INCOMPLETE,
                    {"step_id": sid},
                )
            for row in plan["mixed_rows"]:
                if row["row_type"] in {"prefill", "recompute"}:
                    key = (sid, str(row["request_id"]), int(row["start_token"]), int(row["end_token"]))
                    if key not in planned_chunks:
                        _fail(
                            "schedule plan chunk row lacks SCHEDULER_PREFILL_CHUNK_PLANNED event",
                            ErrorCode.CAPTURE_INCOMPLETE,
                            {"key": list(key)},
                        )
                    if key not in resolved_chunks:
                        _fail(
                            "schedule plan chunk row lacks commit/abort event",
                            ErrorCode.CAPTURE_INCOMPLETE,
                            {"key": list(key)},
                        )


@dataclass(slots=True)
class ScheduleCaptureSession:
    """Atomic R0 writer for V0.6/V0.7 schedule, AttentionPlanV2, and prefix/KV metadata."""

    path: Path
    identity: Mapping[str, Any]
    chunk_policy: Mapping[str, Any]
    prefix_capability_absent: bool = True
    prefix_cache_policy: Mapping[str, Any] | None = None
    _events: list[BatchedEvent] = field(default_factory=list, init=False)
    _plans: list[dict[str, Any]] = field(default_factory=list, init=False)
    _request_summaries: dict[str, dict[str, Any]] = field(default_factory=dict, init=False)
    _closed: bool = field(default=False, init=False)
    _finalized: bool = field(default=False, init=False)
    _critical_event_drop_count: int = field(default=0, init=False)
    _incomplete_reasons: list[str] = field(default_factory=list, init=False)
    _identity: dict[str, Any] = field(init=False)
    _chunk_policy: dict[str, Any] = field(init=False)
    _prefix_cache_policy: dict[str, Any] = field(init=False)

    def __post_init__(self) -> None:
        if type(self.prefix_capability_absent) is not bool:
            _fail("prefix_capability_absent must be a bool", ErrorCode.INVALID_ARGUMENT)
        requested_path = Path(self.path)
        _check_plain_path(requested_path)
        if requested_path.is_symlink():
            _fail("schedule capture root cannot be a symbolic link", ErrorCode.INVALID_ARGUMENT)
        self.path = requested_path.resolve()
        if self.prefix_capability_absent:
            if self.prefix_cache_policy is not None:
                _fail(
                    "prefix_cache_policy cannot be set when prefix_capability_absent is True",
                    ErrorCode.INVALID_ARGUMENT,
                )
            self._identity = _validate_clean_metadata(self.identity, name="identity")
            self._chunk_policy = _validate_clean_metadata(self.chunk_policy, name="chunk_policy")
            self._prefix_cache_policy = {}
        else:
            self._identity = _validate_clean_v07_metadata(self.identity, name="identity")
            self._chunk_policy = _validate_clean_v07_metadata(self.chunk_policy, name="chunk_policy")
            self._prefix_cache_policy = _validate_clean_v07_metadata(
                self.prefix_cache_policy if self.prefix_cache_policy is not None else {},
                name="prefix_cache_policy",
            )
        if self.root.exists() and any(self.root.iterdir()):
            _fail("schedule capture output must be a new or empty directory", ErrorCode.INVALID_ARGUMENT)
        self.root.mkdir(parents=True, exist_ok=True)
        _atomic_bytes(self.root / INCOMPLETE_FILE, b"schedule_capture_not_finalized\n")

    @property
    def root(self) -> Path:
        return self.path

    def record_event(self, event: BatchedEvent) -> None:
        if self._closed:
            _fail("schedule capture session is closed", ErrorCode.INVALID_ARGUMENT)
        if not isinstance(event, BatchedEvent):
            _fail("schedule capture requires BatchedEvent instances", ErrorCode.INVALID_ARGUMENT)
        payload = thaw_metadata(event.payload)
        if self.prefix_capability_absent:
            if 3310 <= int(event.kind) <= 3399:
                _fail(
                    "V0.7 prefix events are forbidden when prefix_capability_absent is True",
                    details={"kind": event.kind.wire_name},
                )
            validate_no_forbidden_v06_keys(payload, path="event.payload")
        else:
            validate_no_forbidden_v07_keys(payload, path="event.payload")
        reindexed = BatchedEvent(
            producer=event.producer,
            producer_seq_no=len(self._events),
            monotonic_ns=event.monotonic_ns,
            kind=event.kind,
            payload=payload,
            clock_domain=event.clock_domain,
            event_envelope_version=event.event_envelope_version,
            event_catalog=event.event_catalog,
        )
        self._events.append(reindexed)

    def record_events(self, events: Sequence[BatchedEvent]) -> None:
        for ev in events:
            self.record_event(ev)

    def record_plan(self, plan_record: Mapping[str, Any]) -> None:
        if self._closed:
            _fail("schedule capture session is closed", ErrorCode.INVALID_ARGUMENT)
        validated = _validate_plan_record(plan_record, prefix_capability_absent=self.prefix_capability_absent)
        self._plans.append(validated)

    def record_request_summary(self, request_id: str, summary: Mapping[str, Any]) -> None:
        if self._closed:
            _fail("schedule capture session is closed", ErrorCode.INVALID_ARGUMENT)
        if not isinstance(request_id, str) or not request_id:
            _fail("request_id must be nonempty", ErrorCode.INVALID_ARGUMENT)
        self._request_summaries[request_id] = (
            _validate_clean_metadata(summary, name="request_summary")
            if self.prefix_capability_absent
            else _validate_clean_v07_metadata(summary, name="request_summary")
        )

    def _manifest(
        self,
        *,
        finalized: bool,
        replayable: bool,
        reasons: list[str],
        files: Mapping[str, str],
    ) -> dict[str, Any]:
        manifest: dict[str, Any] = {
            "capture_kind": SCHEDULE_CAPTURE_KIND,
            "schema_version": SCHEDULE_CAPTURE_SCHEMA_VERSION,
            "finalized": finalized,
            "event_envelope_version": EVENT_ENVELOPE_VERSION_V03,
            "event_catalog": EVENT_CATALOG_V03,
            "capabilities": list(CAPABILITIES),
            "prefix_capability_absent": self.prefix_capability_absent,
            "privacy_mode": "metadata_only",
            "replayable": replayable,
            "non_replayable_reasons": list(reasons),
            "critical_event_drop_count": self._critical_event_drop_count,
            "identity": thaw_metadata(self._identity),
            "chunk_policy": thaw_metadata(self._chunk_policy),
            "chunk_policy_digest": sha256_json(thaw_metadata(self._chunk_policy)),
            "step_count": len(self._plans),
            "event_count": len(self._events),
            "plan_count": len(self._plans),
            "request_summaries": dict(sorted(self._request_summaries.items())),
            "files": dict(files),
        }
        if not self.prefix_capability_absent:
            policy_thawed = thaw_metadata(self._prefix_cache_policy)
            manifest["prefix_cache_policy"] = policy_thawed
            manifest["prefix_cache_digest"] = sha256_json(policy_thawed)
        manifest["manifest_digest"] = sha256_json(manifest)
        return manifest

    def _write(self, *, finalized: bool, replayable: bool, reasons: list[str]) -> dict[str, Any]:
        events = tuple(self._events)
        plans = tuple(self._plans)
        if finalized and self._critical_event_drop_count > 0:
            _fail("cannot finalize schedule capture with dropped critical events", ErrorCode.CAPTURE_INCOMPLETE)
        _validate_event_sequence(
            events,
            plans,
            complete=finalized,
            prefix_capability_absent=self.prefix_capability_absent,
        )

        events_bytes = b"".join(canonical_json_bytes(ev.to_dict()) + b"\n" for ev in events)
        plans_bytes = b"".join(canonical_json_bytes(plan) + b"\n" for plan in plans)
        _atomic_bytes(self.root / FACT_FILES[0], events_bytes)
        _atomic_bytes(self.root / FACT_FILES[1], plans_bytes)

        facts = {name: sha256_file(self.root / name) for name in FACT_FILES}
        _atomic_bytes(self.root / CHECKSUM_FILE, canonical_json_bytes(facts) + b"\n")
        files = {**facts, CHECKSUM_FILE: sha256_file(self.root / CHECKSUM_FILE)}
        manifest = self._manifest(
            finalized=finalized,
            replayable=replayable,
            reasons=reasons,
            files=files,
        )
        _atomic_bytes(self.root / MANIFEST_FILE, canonical_json_bytes(manifest) + b"\n")
        return manifest

    def finalize(self) -> dict[str, Any]:
        if self._closed:
            _fail("schedule capture session is closed", ErrorCode.INVALID_ARGUMENT)
        manifest = self._write(finalized=True, replayable=True, reasons=[])
        _atomic_bytes(self.root / COMPLETE_FILE, (manifest["manifest_digest"] + "\n").encode("ascii"))
        (self.root / INCOMPLETE_FILE).unlink()
        self._closed = True
        self._finalized = True
        return manifest

    def mark_incomplete(self, reason: str, *, critical_event_drop_count: int = 0) -> dict[str, Any]:
        if self._finalized or (self._closed and not self._incomplete_reasons):
            _fail("a complete schedule capture cannot be rewritten", ErrorCode.INVALID_ARGUMENT)
        if not isinstance(reason, str) or not reason.strip():
            _fail("incomplete schedule capture reason must be nonempty", ErrorCode.INVALID_ARGUMENT)
        if type(critical_event_drop_count) is not int or critical_event_drop_count < self._critical_event_drop_count:
            _fail("critical capture loss count must be a nonnegative monotone integer", ErrorCode.INVALID_ARGUMENT)
        self._critical_event_drop_count = critical_event_drop_count
        if reason.strip() not in self._incomplete_reasons:
            self._incomplete_reasons.append(reason.strip())
        manifest = self._write(finalized=False, replayable=False, reasons=list(self._incomplete_reasons))
        _atomic_bytes(self.root / INCOMPLETE_FILE, (reason.strip() + "\n").encode("utf-8"))
        (self.root / COMPLETE_FILE).unlink(missing_ok=True)
        self._closed = True
        return manifest


@dataclass(frozen=True, slots=True)
class ScheduleCaptureBundle:
    """Verified, immutable R0 schedule capture bundle."""

    root: Path
    manifest: dict[str, Any]
    events: tuple[BatchedEvent, ...]
    plans: tuple[dict[str, Any], ...]

    @classmethod
    def open(cls, path: Path) -> ScheduleCaptureBundle:
        requested_path = Path(path)
        _check_plain_path(requested_path)
        if requested_path.is_symlink():
            _fail("schedule capture root must not be a symbolic link")
        root = requested_path.resolve()
        if not root.is_dir():
            _fail("schedule capture root must be an ordinary directory", ErrorCode.CAPTURE_INCOMPLETE)
        if (root / INCOMPLETE_FILE).exists():
            reasons: list[str] = []
            drop_count: int | None = None
            if (root / MANIFEST_FILE).is_file():
                raw_manifest = _read_json(root / MANIFEST_FILE)
                if isinstance(raw_manifest, dict):
                    if isinstance(raw_manifest.get("non_replayable_reasons"), list):
                        reasons = [r for r in raw_manifest["non_replayable_reasons"] if isinstance(r, str)]
                    if type(raw_manifest.get("critical_event_drop_count")) is int:
                        drop_count = raw_manifest["critical_event_drop_count"]
            _fail(
                "schedule capture is incomplete/non-replayable",
                ErrorCode.CAPTURE_INCOMPLETE,
                {"reasons": reasons, "critical_event_drop_count": drop_count},
            )

        manifest_path = root / MANIFEST_FILE
        if manifest_path.is_symlink() or not manifest_path.is_file():
            _fail("schedule capture manifest is missing or linked", ErrorCode.CAPTURE_INCOMPLETE)
        manifest = _read_json(manifest_path)
        if not isinstance(manifest, dict) or type(manifest.get("prefix_capability_absent")) is not bool:
            _fail("schedule capture manifest fields are invalid")
        prefix_absent = bool(manifest["prefix_capability_absent"])
        expected_manifest_fields = MANIFEST_FIELDS if prefix_absent else MANIFEST_FIELDS_V07
        if set(manifest) != expected_manifest_fields:
            _fail("schedule capture manifest fields are invalid")
        if prefix_absent:
            validate_no_forbidden_v06_keys(manifest, path="manifest")
        else:
            validate_no_forbidden_v07_keys(manifest, path="manifest")

        if manifest.get("capture_kind") != SCHEDULE_CAPTURE_KIND:
            _fail("unsupported schedule capture kind", ErrorCode.UNSUPPORTED_SCHEMA)
        if type(manifest.get("schema_version")) is not int or manifest["schema_version"] != SCHEDULE_CAPTURE_SCHEMA_VERSION:
            _fail("unsupported schedule capture schema", ErrorCode.UNSUPPORTED_SCHEMA)

        expected_names = {*FACT_FILES, CHECKSUM_FILE, MANIFEST_FILE, COMPLETE_FILE}
        actual_names: set[str] = set()
        for entry in root.iterdir():
            if entry.is_symlink() or not entry.is_file():
                _fail("schedule capture contains a link or non-file artifact")
            actual_names.add(entry.name)
        if actual_names != expected_names:
            _fail("schedule capture artifact inventory is not exact", ErrorCode.CAPTURE_INCOMPLETE)

        projection = {key: value for key, value in manifest.items() if key != "manifest_digest"}
        if manifest["manifest_digest"] != sha256_json(projection):
            _fail("schedule capture manifest digest mismatch")
        if (
            manifest["finalized"] is not True
            or manifest["replayable"] is not True
            or manifest["non_replayable_reasons"] != []
            or type(manifest["critical_event_drop_count"]) is not int
            or manifest["critical_event_drop_count"] != 0
        ):
            _fail("schedule capture declares loss or incomplete finalization", ErrorCode.CAPTURE_INCOMPLETE)
        if (
            manifest["event_envelope_version"] != EVENT_ENVELOPE_VERSION_V03
            or manifest["event_catalog"] != EVENT_CATALOG_V03
            or manifest["capabilities"] != CAPABILITIES
            or manifest["privacy_mode"] != "metadata_only"
        ):
            _fail("schedule capture capability/privacy contract is unsupported", ErrorCode.UNSUPPORTED_SCHEMA)
        if manifest["chunk_policy_digest"] != sha256_json(manifest["chunk_policy"]):
            _fail("schedule capture chunk_policy_digest mismatch")
        if not prefix_absent:
            if not isinstance(manifest["prefix_cache_policy"], dict) or manifest["prefix_cache_digest"] != sha256_json(
                manifest["prefix_cache_policy"]
            ):
                _fail("schedule capture prefix_cache_digest mismatch")

        files = manifest["files"]
        if not isinstance(files, dict) or set(files) != {*FACT_FILES, CHECKSUM_FILE}:
            _fail("schedule capture manifest file coverage is invalid")
        for name, expected in files.items():
            if not isinstance(expected, str) or _DIGEST_RE.fullmatch(expected) is None or sha256_file(root / name) != expected:
                _fail("schedule capture fact checksum mismatch", details={"artifact": name})
        if _read_json(root / CHECKSUM_FILE) != {name: files[name] for name in FACT_FILES}:
            _fail("schedule capture checksums disagree with manifest")

        try:
            event_lines = (root / FACT_FILES[0]).read_text(encoding="utf-8").splitlines()
            plan_lines = (root / FACT_FILES[1]).read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError) as exc:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "schedule capture JSONL is unreadable") from exc

        events = tuple(BatchedEvent.from_dict(_decode_json(line, artifact=FACT_FILES[0])) for line in event_lines)
        plans = tuple(
            _validate_plan_record(
                _decode_json(line, artifact=FACT_FILES[1]),
                prefix_capability_absent=prefix_absent,
            )
            for line in plan_lines
        )

        if type(manifest["event_count"]) is not int or manifest["event_count"] != len(events):
            _fail("schedule capture event_count differs from manifest")
        if type(manifest["plan_count"]) is not int or manifest["plan_count"] != len(plans):
            _fail("schedule capture plan_count differs from manifest")
        if type(manifest["step_count"]) is not int or manifest["step_count"] != len(plans):
            _fail("schedule capture step_count differs from manifest")

        _validate_event_sequence(
            events,
            plans,
            complete=True,
            prefix_capability_absent=prefix_absent,
        )

        complete_path = root / COMPLETE_FILE
        if complete_path.read_text(encoding="ascii") != manifest["manifest_digest"] + "\n":
            _fail("schedule capture completion marker is stale")

        return cls(root=root, manifest=manifest, events=events, plans=plans)

    def inspection_report(
        self,
        *,
        show_token_budget: bool = True,
        show_attention_plan: bool = True,
    ) -> dict[str, Any]:
        """Build canonical R0 inspection report answering v0.6 §9.1 questions."""
        return build_schedule_inspection_report(
            events=self.events,
            plans=self.plans,
            chunk_policy=self.manifest["chunk_policy"],
            chunk_policy_digest=self.manifest["chunk_policy_digest"],
            request_summaries=self.manifest["request_summaries"],
            show_token_budget=show_token_budget,
            show_attention_plan=show_attention_plan,
        )

    def kv_inspection_report(
        self,
        *,
        show_prefix_index: bool = True,
        show_ownership: bool = True,
        show_evictions: bool = True,
    ) -> dict[str, Any]:
        """Build canonical R0 KV/prefix inspection report answering v0.7 §9.1 questions."""
        prefix_absent = bool(self.manifest["prefix_capability_absent"])
        return build_kv_inspection_report(
            events=self.events,
            plans=self.plans,
            prefix_cache_policy=self.manifest.get("prefix_cache_policy", {}),
            prefix_cache_digest=self.manifest.get("prefix_cache_digest"),
            request_summaries=self.manifest["request_summaries"],
            prefix_capability_absent=prefix_absent,
            show_prefix_index=show_prefix_index,
            show_ownership=show_ownership,
            show_evictions=show_evictions,
        )


def build_schedule_inspection_report(
    *,
    events: Sequence[BatchedEvent],
    plans: Sequence[Mapping[str, Any]],
    chunk_policy: Mapping[str, Any],
    chunk_policy_digest: str,
    request_summaries: Mapping[str, Mapping[str, Any]],
    show_token_budget: bool = True,
    show_attention_plan: bool = True,
) -> dict[str, Any]:
    """Build canonical R0 inspection report from schedule events and plans."""
    if not show_token_budget and not show_attention_plan:
        show_token_budget = True
        show_attention_plan = True

    request_progress: dict[str, dict[str, Any]] = {}
    for req_id, summary in sorted(request_summaries.items()):
        request_progress[req_id] = {
            **thaw_metadata(summary),
            "chunks": [],
            "deferred": [],
        }

    def _req_entry(req_id: str) -> dict[str, Any]:
        if req_id not in request_progress:
            request_progress[req_id] = {
                "request_id": req_id,
                "committed_context_tokens": 0,
                "prefill_chunks": 0,
                "recompute_chunks": 0,
                "chunks": [],
                "deferred": [],
            }
        return request_progress[req_id]

    chunk_events_by_step: dict[int, list[dict[str, Any]]] = {}
    for ev in events:
        payload = thaw_metadata(ev.payload)
        if ev.kind in {
            BK.SCHEDULER_PREFILL_CHUNK_PLANNED,
            BK.SCHEDULER_CHUNK_COMMITTED,
            BK.SCHEDULER_CHUNK_ABORTED,
        }:
            sid = int(payload["step_id"])
            chunk_events_by_step.setdefault(sid, []).append({"kind": ev.kind.wire_name, **payload})
            if ev.kind in {BK.SCHEDULER_CHUNK_COMMITTED, BK.SCHEDULER_CHUNK_ABORTED}:
                entry = _req_entry(str(payload["request_id"]))
                entry["chunks"].append(
                    {
                        "step_id": sid,
                        "status": "committed" if ev.kind is BK.SCHEDULER_CHUNK_COMMITTED else "aborted",
                        "row_type": payload["row_type"],
                        "start_token": payload["start_token"],
                        "end_token": payload["end_token"],
                        "cursor_before": payload["cursor_before"],
                        "cursor_after": payload["cursor_after"],
                        "is_final_chunk": payload.get("is_final_chunk"),
                        "reason": payload["reason"],
                    }
                )
        elif ev.kind is BK.SCHEDULER_CHUNK_DEFERRED:
            sid = int(payload["step_id"])
            entry = _req_entry(str(payload["request_id"]))
            entry["deferred"].append(
                {
                    "step_id": sid,
                    "cursor_before": payload["cursor_before"],
                    "cursor_after": payload["cursor_after"],
                    "reason": payload["reason"],
                }
            )

    steps: list[dict[str, Any]] = []
    for plan in plans:
        sid = int(plan["step_id"])
        step_item: dict[str, Any] = {
            "step_id": sid,
            "snapshot_version": plan["snapshot_version"],
            "policy": plan["policy"],
            "prefill_mode": plan["prefill_mode"],
            "plan_digest": plan["plan_digest"],
            "rolled_back": plan["rolled_back"],
            "rollback_reason": plan["rollback_reason"],
            "mixed_rows": thaw_metadata(plan["mixed_rows"]),
            "chunk_events": chunk_events_by_step.get(sid, []),
        }
        if show_token_budget:
            decode_res = plan["decode_reservation"]
            reserved_tokens = decode_res["reserved_tokens"] if isinstance(decode_res, dict) else 0
            step_item["token_budget"] = {
                "budget_tokens_used": plan["budget_tokens_used"],
                "prefill_tokens_used": plan["prefill_tokens_used"],
                "decode_reserved_tokens": reserved_tokens,
                "active_sequences_planned": plan["active_sequences_planned"],
                "decode_reservation": thaw_metadata(decode_res),
                "deferred_decisions": [
                    d for d in thaw_metadata(plan["decisions"]) if not d.get("selected")
                ],
                "selected_decisions": [
                    d for d in thaw_metadata(plan["decisions"]) if d.get("selected")
                ],
            }
        if show_attention_plan:
            step_item["attention_plan"] = thaw_metadata(plan["attention_plan_v2"])
        steps.append(step_item)

    report: dict[str, Any] = {
        "schema_version": 1,
        "capability": "R0",
        "prefix_capability_absent": True,
        "privacy_mode": "metadata_only",
        "chunk_policy": thaw_metadata(chunk_policy),
        "chunk_policy_digest": chunk_policy_digest,
        "step_count": len(steps),
        "event_count": len(events),
        "request_progress": request_progress,
        "steps": steps,
        "evidence_boundaries": {
            "recorded": [
                "decode_reservation",
                "token_budget_usage",
                "chunk_ranges_and_cursors",
                "attention_plan_v2_row_types",
                "attention_plan_v2_lengths",
                "attention_plan_v2_query_indptr",
                "attention_plan_v2_positions",
                "attention_plan_v2_block_tables",
                "attention_plan_v2_write_slots",
                "attention_plan_v2_valid_mask",
            ],
            "estimated": [
                "pareto_frontier_interpolation",
            ],
            "unsupported": [
                "R1_canonical_state_reducer",
                "prefix_reuse",
                "kv_tensor_contents",
            ],
        },
    }
    validate_no_forbidden_v06_keys(report, path="inspection_report")
    return report


def _eviction_eligibility_summary(ownership: Mapping[str, Any]) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if int(ownership["request_lease_count"]) > 0:
        reasons.append("request_lease_count > 0")
    if int(ownership["inflight_reader_writer_count"]) > 0:
        reasons.append("inflight_reader_writer_count > 0")
    if not bool(ownership["cache_indexed"]):
        reasons.append("cache_indexed is False")
    if ownership["cache_owner"] is None:
        reasons.append("cache_owner is None")
    return (len(reasons) == 0, reasons)


def build_kv_inspection_report(
    *,
    events: Sequence[BatchedEvent],
    plans: Sequence[Mapping[str, Any]],
    prefix_cache_policy: Mapping[str, Any],
    prefix_cache_digest: str | None,
    request_summaries: Mapping[str, Mapping[str, Any]],
    prefix_capability_absent: bool = False,
    show_prefix_index: bool = True,
    show_ownership: bool = True,
    show_evictions: bool = True,
) -> dict[str, Any]:
    """Build canonical R0 KV/prefix inspection report answering v0.7 §9.1 questions."""
    if not show_prefix_index and not show_ownership and not show_evictions:
        show_prefix_index = True
        show_ownership = True
        show_evictions = True

    lookups: list[dict[str, Any]] = []
    request_prefix_summary: dict[str, dict[str, Any]] = {}
    for req_id, summary in sorted(request_summaries.items()):
        request_prefix_summary[req_id] = {
            "request_id": req_id,
            "matched_prefix_tokens": summary.get("matched_prefix_tokens", 0),
            "reused_prefix_tokens": summary.get("reused_prefix_tokens", 0),
            "forced_recompute_tokens": summary.get("forced_recompute_tokens", 0),
            "locally_computed_prompt_tokens": summary.get(
                "locally_computed_prompt_tokens",
                summary.get("total_prefill_tokens", 0),
            ),
            "lookups": [],
        }

    extents_by_id: dict[str, dict[str, Any]] = {}
    ownership_events: list[dict[str, Any]] = []
    index_version_transitions: list[dict[str, Any]] = []
    eviction_tx_order: list[tuple[str, str]] = []
    eviction_tx_map: dict[tuple[str, str], dict[str, Any]] = {}
    kv_snapshots: list[dict[str, Any]] = []
    latest_index_version = 0

    def _ensure_extent(ext_id: str) -> dict[str, Any]:
        if ext_id not in extents_by_id:
            extents_by_id[ext_id] = {
                "extent_id": ext_id,
                "opaque_path_id": None,
                "opaque_namespace": None,
                "prefix_key_digest": None,
                "page_count": None,
                "lru_seq": None,
                "handles": [],
                "ownership": {
                    "request_lease_count": 0,
                    "inflight_reader_writer_count": 0,
                    "cache_indexed": False,
                    "cache_owner": None,
                },
                "state": "unknown",
            }
        return extents_by_id[ext_id]

    for ev in events:
        payload = thaw_metadata(ev.payload)
        if ev.kind is BK.KV_PREFIX_LOOKUP:
            latest_index_version = max(latest_index_version, int(payload["index_version"]))
            lookup_entry = {
                "seq_no": ev.producer_seq_no,
                "monotonic_ns": ev.monotonic_ns,
                **payload,
            }
            lookups.append(lookup_entry)
            rid = str(payload["request_id"])
            req_entry = request_prefix_summary.setdefault(
                rid,
                {
                    "request_id": rid,
                    "matched_prefix_tokens": 0,
                    "reused_prefix_tokens": 0,
                    "forced_recompute_tokens": 0,
                    "locally_computed_prompt_tokens": 0,
                    "lookups": [],
                },
            )
            req_entry["matched_prefix_tokens"] = payload["matched_prefix_tokens"]
            req_entry["reused_prefix_tokens"] = payload["reused_prefix_tokens"]
            req_entry["forced_recompute_tokens"] = payload["forced_recompute_tokens"]
            req_entry["locally_computed_prompt_tokens"] = payload["locally_computed_prompt_tokens"]
            req_entry["opaque_namespace"] = payload["opaque_namespace"]
            req_entry["prefix_key_digest"] = payload["prefix_key_digest"]
            req_entry["lookups"].append(lookup_entry)
        elif ev.kind in {
            BK.KV_REQUEST_LEASE_ACQUIRED,
            BK.KV_REQUEST_LEASE_RELEASED,
            BK.KV_INFLIGHT_ACCESS_STARTED,
            BK.KV_INFLIGHT_ACCESS_FINISHED,
            BK.KV_PREFIX_INSERTED,
            BK.KV_INDEX_ENTRY_REMOVED,
            BK.KV_CACHE_OWNER_CLEARED,
            BK.KV_PAGE_EVICTED,
        }:
            ext_id = str(payload["extent_id"])
            tx_id = str(payload["transaction_id"])
            expected_ver = int(payload["expected_index_version"])
            actual_ver = int(payload["actual_index_version"])
            latest_index_version = max(latest_index_version, expected_ver, actual_ver)

            ownership_events.append(
                {
                    "seq_no": ev.producer_seq_no,
                    "monotonic_ns": ev.monotonic_ns,
                    "kind": ev.kind.wire_name,
                    **payload,
                }
            )
            index_version_transitions.append(
                {
                    "seq_no": ev.producer_seq_no,
                    "kind": ev.kind.wire_name,
                    "transaction_id": tx_id,
                    "extent_id": ext_id,
                    "expected_index_version": expected_ver,
                    "actual_index_version": actual_ver,
                    "version_changed": actual_ver != expected_ver,
                }
            )

            ext = _ensure_extent(ext_id)
            ext["handles"] = list(payload["handles"])
            ext["ownership"] = validate_four_field_ownership_mapping(
                payload["ownership_after"],
                path="kv_inspection_report.extent.ownership",
            )
            if ev.kind is BK.KV_PREFIX_INSERTED:
                ext["opaque_path_id"] = payload["opaque_path_id"]
                ext["opaque_namespace"] = payload["opaque_namespace"]
                ext["prefix_key_digest"] = payload["prefix_key_digest"]
                ext["page_count"] = payload["page_count"]
                ext["state"] = "indexed"
            elif ev.kind is BK.KV_INDEX_ENTRY_REMOVED:
                ext["opaque_path_id"] = payload["opaque_path_id"]
                ext["lru_seq"] = payload["lru_seq"]
                ext["state"] = "index_removed"
                tx_key = (tx_id, ext_id)
                if tx_key not in eviction_tx_map:
                    eviction_tx_order.append(tx_key)
                    eviction_tx_map[tx_key] = {
                        "transaction_id": tx_id,
                        "extent_id": ext_id,
                        "opaque_path_id": payload["opaque_path_id"],
                        "eviction_reason": payload["eviction_reason"],
                        "lru_seq": payload["lru_seq"],
                        "linearization_point_index_version": actual_ver,
                        "handles": list(payload["handles"]),
                        "stage_2_index_removed": {
                            "seq_no": ev.producer_seq_no,
                            "expected_index_version": expected_ver,
                            "actual_index_version": actual_ver,
                            "ownership_before": dict(payload["ownership_before"]),
                            "ownership_after": dict(payload["ownership_after"]),
                        },
                        "stage_3_cache_owner_cleared": None,
                        "stage_4_page_evicted": None,
                        "old_epochs": None,
                        "new_epochs": None,
                        "completed": False,
                    }
            elif ev.kind is BK.KV_CACHE_OWNER_CLEARED:
                ext["state"] = "owner_cleared"
                tx_key = (tx_id, ext_id)
                tx_rec = eviction_tx_map.get(tx_key)
                if tx_rec is not None:
                    tx_rec["stage_3_cache_owner_cleared"] = {
                        "seq_no": ev.producer_seq_no,
                        "previous_cache_owner": payload["previous_cache_owner"],
                        "expected_index_version": expected_ver,
                        "actual_index_version": actual_ver,
                        "ownership_before": dict(payload["ownership_before"]),
                        "ownership_after": dict(payload["ownership_after"]),
                    }
            elif ev.kind is BK.KV_PAGE_EVICTED:
                ext["state"] = "evicted"
                tx_key = (tx_id, ext_id)
                tx_rec = eviction_tx_map.get(tx_key)
                if tx_rec is not None:
                    tx_rec["stage_4_page_evicted"] = {
                        "seq_no": ev.producer_seq_no,
                        "old_epochs": list(payload["old_epochs"]),
                        "new_epochs": list(payload["new_epochs"]),
                        "fence_completed": payload["fence_completed"],
                        "expected_index_version": expected_ver,
                        "actual_index_version": actual_ver,
                        "ownership_before": dict(payload["ownership_before"]),
                        "ownership_after": dict(payload["ownership_after"]),
                    }
                    tx_rec["old_epochs"] = list(payload["old_epochs"])
                    tx_rec["new_epochs"] = list(payload["new_epochs"])
                    tx_rec["completed"] = True
        elif ev.kind is BK.KV_SNAPSHOT:
            latest_index_version = max(latest_index_version, int(payload["index_version"]))
            kv_snapshots.append(
                {
                    "seq_no": ev.producer_seq_no,
                    "monotonic_ns": ev.monotonic_ns,
                    **payload,
                }
            )
            for snap_ext in payload["extents"]:
                if isinstance(snap_ext, Mapping) and isinstance(snap_ext.get("extent_id"), str):
                    ext = _ensure_extent(str(snap_ext["extent_id"]))
                    if "opaque_path_id" in snap_ext:
                        ext["opaque_path_id"] = snap_ext["opaque_path_id"]
                    if "opaque_namespace" in snap_ext:
                        ext["opaque_namespace"] = snap_ext["opaque_namespace"]
                    if "handles" in snap_ext and isinstance(snap_ext["handles"], list):
                        ext["handles"] = list(snap_ext["handles"])
                    if "ownership" in snap_ext and isinstance(snap_ext["ownership"], Mapping):
                        ext["ownership"] = validate_four_field_ownership_mapping(
                            snap_ext["ownership"],
                            path="kv_inspection_report.snapshot.extent.ownership",
                        )
                    if "lru_seq" in snap_ext:
                        ext["lru_seq"] = snap_ext["lru_seq"]
                    if ext["state"] == "unknown":
                        ext["state"] = "indexed" if ext["ownership"]["cache_indexed"] else "unindexed"

    ownership_table: dict[str, dict[str, Any]] = {}
    for ext_id in sorted(extents_by_id):
        ext = extents_by_id[ext_id]
        eligible, blockers = _eviction_eligibility_summary(ext["ownership"])
        ownership_table[ext_id] = {
            "extent_id": ext_id,
            "state": ext["state"],
            "handles": list(ext["handles"]),
            "ownership": dict(ext["ownership"]),
            "eviction_eligible": eligible,
            "blocking_reasons": blockers,
            "cache_owner_blocks_eviction": False,
        }

    eviction_transactions = [eviction_tx_map[key] for key in eviction_tx_order]
    completed_evictions = sum(1 for item in eviction_transactions if item["completed"])
    incomplete_evictions = len(eviction_transactions) - completed_evictions

    report: dict[str, Any] = {
        "schema_version": 1,
        "capability": "R0",
        "prefix_capability_absent": prefix_capability_absent,
        "privacy_mode": "metadata_only",
        "prefix_cache_policy": thaw_metadata(prefix_cache_policy),
        "prefix_cache_digest": prefix_cache_digest,
        "step_count": len(plans),
        "event_count": len(events),
        "latest_index_version": latest_index_version,
        "request_prefix_summary": request_prefix_summary,
        "kv_snapshots": kv_snapshots,
        "evidence_boundaries": {
            "recorded": [
                "prefix_lookup_counts",
                "opaque_radix_paths_and_page_handle_epochs",
                "four_field_ownership_transitions",
                "index_version_transitions",
                "staged_eviction_linearization_transactions",
                "kv_snapshots",
            ],
            "estimated": [],
            "unsupported": [
                "R1_canonical_state_reducer",
                "raw_token_ids",
                "kv_tensor_contents",
            ],
        },
    }
    if show_prefix_index:
        report["prefix_index"] = {
            "latest_index_version": latest_index_version,
            "lookups": lookups,
            "extents": [extents_by_id[ext_id] for ext_id in sorted(extents_by_id)],
            "index_version_transitions": index_version_transitions,
        }
    if show_ownership:
        report["ownership"] = {
            "ownership_table": ownership_table,
            "ownership_events": ownership_events,
        }
    if show_evictions:
        report["evictions"] = {
            "completed_eviction_count": completed_evictions,
            "incomplete_eviction_count": incomplete_evictions,
            "transactions": eviction_transactions,
        }
    if prefix_capability_absent:
        validate_no_forbidden_v06_keys(report, path="kv_inspection_report")
    else:
        validate_no_forbidden_v07_keys(report, path="kv_inspection_report")
    return report
