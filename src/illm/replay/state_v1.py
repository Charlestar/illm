"""Pure, torch-free V0.8 R1 control-plane state schema, deltas, and canonical digest."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Iterable, Mapping, cast

from illm.canonical import sha256_json
from illm.domain.batched_events import (
    FOUR_FIELD_OWNERSHIP_KEYS,
    validate_no_forbidden_v07_keys,
)
from illm.domain.errors import ErrorCode, IllmError


STATE_SCHEMA_VERSION_V1 = 1
DIGEST_SCHEMA_VERSION_V1 = 1
_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
_EMPTY_DRAW_DIGEST = sha256_json([])

VALID_REQUEST_STATES = frozenset({
    "WAITING",
    "PREFILLING",
    "DECODING",
    "ACTIVE",
    "PREEMPT_PENDING",
    "PREEMPTED",
    "RECOMPUTING",
    "CANCEL_PENDING",
    "FINISHED",
    "CANCELLED",
    "FAILED",
    "DEADLINE_EXCEEDED",
})
VALID_TERMINAL_OUTCOMES = frozenset({
    "FINISHED",
    "CANCELLED",
    "FAILED",
    "DEADLINE_EXCEEDED",
})
VALID_PAGE_STATES = frozenset({"FREE", "RESERVED", "ALLOCATED", "PENDING_FREE"})
VALID_PREFIX_INDEX_MODES = frozenset({"none", "radix"})
VALID_ACCESS_KINDS = frozenset({"read", "write", "read_write"})
VALID_GROUP_KINDS = frozenset({"decode", "full_prefill", "mixed"})

__all__ = [
    "AllocatorControlStateV1",
    "CacheOwnershipV1",
    "DIGEST_SCHEMA_VERSION_V1",
    "EngineCheckpointV1",
    "EngineControlStateV1",
    "PageControlStateV1",
    "PrefixExtentControlStateV1",
    "PrefixIndexControlStateV1",
    "RequestControlStateV1",
    "RequestQueuesV1",
    "STATE_SCHEMA_VERSION_V1",
    "StateDeltaV1",
    "StateMutationKind",
    "StepBatchStateV1",
    "apply_state_delta",
    "compute_state_diff_path",
    "compute_state_digest",
    "derive_extent_ownership",
    "first_state_divergence_path",
    "validate_control_state_invariants",
]


def _is_digest(value: Any) -> bool:
    return isinstance(value, str) and _DIGEST_RE.fullmatch(value) is not None


def _require_nonempty_str(value: Any, *, field_name: str, code: ErrorCode = ErrorCode.CAPTURE_CORRUPT) -> str:
    if not isinstance(value, str) or not value:
        raise IllmError(code, f"{field_name} must be a nonempty string", {"field": field_name})
    return value


def _require_nonneg_int(value: Any, *, field_name: str, code: ErrorCode = ErrorCode.CAPTURE_CORRUPT) -> int:
    if type(value) is not int or value < 0:
        raise IllmError(code, f"{field_name} must be a nonnegative integer", {"field": field_name})
    return value


def _require_bool(value: Any, *, field_name: str, code: ErrorCode = ErrorCode.CAPTURE_CORRUPT) -> bool:
    if type(value) is not bool:
        raise IllmError(code, f"{field_name} must be a bool", {"field": field_name})
    return value


def _require_opt_str(value: Any, *, field_name: str, code: ErrorCode = ErrorCode.CAPTURE_CORRUPT) -> str | None:
    if value is None:
        return None
    return _require_nonempty_str(value, field_name=field_name, code=code)


def _require_digest(value: Any, *, field_name: str, code: ErrorCode = ErrorCode.CAPTURE_CORRUPT) -> str:
    if not _is_digest(value):
        raise IllmError(code, f"{field_name} must be a 64-hex SHA-256 digest", {"field": field_name})
    return cast(str, value)


def _canonicalize_json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _canonicalize_json_value(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_canonicalize_json_value(item) for item in value]
    return value


@dataclass(frozen=True, slots=True)
class CacheOwnershipV1:
    """Canonical four-field ownership metadata (torch-free, zero refcount aliases)."""

    request_lease_count: int
    inflight_reader_writer_count: int
    cache_indexed: bool
    cache_owner: str | None

    def __post_init__(self) -> None:
        _require_nonneg_int(self.request_lease_count, field_name="request_lease_count")
        _require_nonneg_int(self.inflight_reader_writer_count, field_name="inflight_reader_writer_count")
        _require_bool(self.cache_indexed, field_name="cache_indexed")
        _require_opt_str(self.cache_owner, field_name="cache_owner")

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_lease_count": self.request_lease_count,
            "inflight_reader_writer_count": self.inflight_reader_writer_count,
            "cache_indexed": self.cache_indexed,
            "cache_owner": self.cache_owner,
        }

    def canonical_dict(self) -> dict[str, Any]:
        return self.to_dict()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CacheOwnershipV1:
        if not isinstance(data, Mapping):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "ownership must be an object")
        if "refcount" in data or "cache_refcount" in data:
            raise IllmError(
                ErrorCode.CAPTURE_CORRUPT,
                "generic refcount/cache_refcount is forbidden in four-field ownership",
            )
        if set(data) != FOUR_FIELD_OWNERSHIP_KEYS:
            raise IllmError(
                ErrorCode.CAPTURE_CORRUPT,
                "ownership must contain exact four canonical fields",
                {"keys": sorted(str(k) for k in data)},
            )
        return cls(
            request_lease_count=_require_nonneg_int(data["request_lease_count"], field_name="request_lease_count"),
            inflight_reader_writer_count=_require_nonneg_int(
                data["inflight_reader_writer_count"], field_name="inflight_reader_writer_count"
            ),
            cache_indexed=_require_bool(data["cache_indexed"], field_name="cache_indexed"),
            cache_owner=_require_opt_str(data["cache_owner"], field_name="cache_owner"),
        )


@dataclass(frozen=True, slots=True)
class RequestQueuesV1:
    waiting: tuple[str, ...] = ()
    preempted: tuple[str, ...] = ()
    active: tuple[str, ...] = ()
    completed: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("waiting", "preempted", "active", "completed"):
            val = getattr(self, name)
            if not isinstance(val, tuple) or any(not isinstance(r, str) or not r for r in val):
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, f"queues.{name} must be a tuple of nonempty request_ids")
        object.__setattr__(self, "completed", tuple(sorted(self.completed)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "waiting": list(self.waiting),
            "preempted": list(self.preempted),
            "active": list(self.active),
            "completed": list(sorted(self.completed)),
        }

    def canonical_dict(self) -> dict[str, Any]:
        return self.to_dict()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RequestQueuesV1:
        if not isinstance(data, Mapping) or set(data) != {"waiting", "preempted", "active", "completed"}:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "queues must contain waiting, preempted, active, completed")
        for key in ("waiting", "preempted", "active", "completed"):
            if not isinstance(data[key], list) or any(not isinstance(x, str) or not x for x in data[key]):
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, f"queues.{key} must be a list of nonempty strings")
        return cls(
            waiting=tuple(data["waiting"]),
            preempted=tuple(data["preempted"]),
            active=tuple(data["active"]),
            completed=tuple(sorted(data["completed"])),
        )


@dataclass(frozen=True, slots=True)
class RequestControlStateV1:
    request_id: str
    enqueue_seq_no: int
    state: str
    prompt_tokens: int
    max_new_tokens: int
    waiting_steps: int = 0
    steps_since_last_resume: int = 0
    is_recomputing: bool = False
    committed_context_tokens: int = 0
    kv_valid_tokens: int = 0
    output_tokens: int = 0
    next_output_position: int = 0
    rng_draws_consumed: int = 0
    committed_draw_addresses_digest: str = _EMPTY_DRAW_DIGEST
    base_next_logits_digest: str | None = None
    request_generation: int = 0
    preemption_count: int = 0
    prefill_chunks_committed: int = 0
    recompute_chunks_committed: int = 0
    matched_prefix_tokens: int = 0
    reused_prefix_tokens: int = 0
    forced_recompute_tokens: int = 0
    terminal_outcome: str | None = None
    finish_reason: str | None = None
    error_code: str | None = None
    cancellation_id: str | None = None
    page_table: tuple[int, ...] = ()
    table_version: int = 0
    shared_prefix_pages: int = 0
    request_lease_id: str | None = None
    acquired_extent_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_nonempty_str(self.request_id, field_name="request_id")
        _require_nonneg_int(self.enqueue_seq_no, field_name="enqueue_seq_no")
        if self.state not in VALID_REQUEST_STATES:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, f"invalid request state: {self.state}")
        _require_nonneg_int(self.prompt_tokens, field_name="prompt_tokens")
        _require_nonneg_int(self.max_new_tokens, field_name="max_new_tokens")
        _require_nonneg_int(self.waiting_steps, field_name="waiting_steps")
        _require_nonneg_int(self.steps_since_last_resume, field_name="steps_since_last_resume")
        _require_bool(self.is_recomputing, field_name="is_recomputing")
        _require_nonneg_int(self.committed_context_tokens, field_name="committed_context_tokens")
        _require_nonneg_int(self.kv_valid_tokens, field_name="kv_valid_tokens")
        _require_nonneg_int(self.output_tokens, field_name="output_tokens")
        _require_nonneg_int(self.next_output_position, field_name="next_output_position")
        _require_nonneg_int(self.rng_draws_consumed, field_name="rng_draws_consumed")
        _require_digest(self.committed_draw_addresses_digest, field_name="committed_draw_addresses_digest")
        if self.base_next_logits_digest is not None:
            _require_digest(self.base_next_logits_digest, field_name="base_next_logits_digest")
        _require_nonneg_int(self.request_generation, field_name="request_generation")
        _require_nonneg_int(self.preemption_count, field_name="preemption_count")
        _require_nonneg_int(self.prefill_chunks_committed, field_name="prefill_chunks_committed")
        _require_nonneg_int(self.recompute_chunks_committed, field_name="recompute_chunks_committed")
        _require_nonneg_int(self.matched_prefix_tokens, field_name="matched_prefix_tokens")
        _require_nonneg_int(self.reused_prefix_tokens, field_name="reused_prefix_tokens")
        _require_nonneg_int(self.forced_recompute_tokens, field_name="forced_recompute_tokens")
        if self.terminal_outcome is not None and self.terminal_outcome not in VALID_TERMINAL_OUTCOMES:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, f"invalid terminal_outcome: {self.terminal_outcome}")
        _require_opt_str(self.finish_reason, field_name="finish_reason")
        _require_opt_str(self.error_code, field_name="error_code")
        _require_opt_str(self.cancellation_id, field_name="cancellation_id")
        if not isinstance(self.page_table, tuple) or any(type(p) is not int or p < 0 for p in self.page_table):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "page_table must be a tuple of nonnegative page IDs")
        _require_nonneg_int(self.table_version, field_name="table_version")
        _require_nonneg_int(self.shared_prefix_pages, field_name="shared_prefix_pages")
        _require_opt_str(self.request_lease_id, field_name="request_lease_id")
        if not isinstance(self.acquired_extent_ids, tuple) or any(
            not isinstance(e, str) or not e for e in self.acquired_extent_ids
        ):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "acquired_extent_ids must be a tuple of nonempty strings")

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "enqueue_seq_no": self.enqueue_seq_no,
            "state": self.state,
            "prompt_tokens": self.prompt_tokens,
            "max_new_tokens": self.max_new_tokens,
            "waiting_steps": self.waiting_steps,
            "steps_since_last_resume": self.steps_since_last_resume,
            "is_recomputing": self.is_recomputing,
            "committed_context_tokens": self.committed_context_tokens,
            "kv_valid_tokens": self.kv_valid_tokens,
            "output_tokens": self.output_tokens,
            "next_output_position": self.next_output_position,
            "rng_draws_consumed": self.rng_draws_consumed,
            "committed_draw_addresses_digest": self.committed_draw_addresses_digest,
            "base_next_logits_digest": self.base_next_logits_digest,
            "request_generation": self.request_generation,
            "preemption_count": self.preemption_count,
            "prefill_chunks_committed": self.prefill_chunks_committed,
            "recompute_chunks_committed": self.recompute_chunks_committed,
            "matched_prefix_tokens": self.matched_prefix_tokens,
            "reused_prefix_tokens": self.reused_prefix_tokens,
            "forced_recompute_tokens": self.forced_recompute_tokens,
            "terminal_outcome": self.terminal_outcome,
            "finish_reason": self.finish_reason,
            "error_code": self.error_code,
            "cancellation_id": self.cancellation_id,
            "page_table": list(self.page_table),
            "table_version": self.table_version,
            "shared_prefix_pages": self.shared_prefix_pages,
            "request_lease_id": self.request_lease_id,
            "acquired_extent_ids": list(self.acquired_extent_ids),
        }

    def canonical_dict(self) -> dict[str, Any]:
        return self.to_dict()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RequestControlStateV1:
        if not isinstance(data, Mapping):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "request control state must be an object")
        validate_no_forbidden_v07_keys(data, path="request")
        expected_fields = {
            "request_id",
            "enqueue_seq_no",
            "state",
            "prompt_tokens",
            "max_new_tokens",
            "waiting_steps",
            "steps_since_last_resume",
            "is_recomputing",
            "committed_context_tokens",
            "kv_valid_tokens",
            "output_tokens",
            "next_output_position",
            "rng_draws_consumed",
            "committed_draw_addresses_digest",
            "base_next_logits_digest",
            "request_generation",
            "preemption_count",
            "prefill_chunks_committed",
            "recompute_chunks_committed",
            "matched_prefix_tokens",
            "reused_prefix_tokens",
            "forced_recompute_tokens",
            "terminal_outcome",
            "finish_reason",
            "error_code",
            "cancellation_id",
            "page_table",
            "table_version",
            "shared_prefix_pages",
            "request_lease_id",
            "acquired_extent_ids",
        }
        if set(data) != expected_fields:
            raise IllmError(
                ErrorCode.CAPTURE_CORRUPT,
                "request control state fields do not match schema v1",
                {"missing": sorted(expected_fields - set(data)), "extra": sorted(set(data) - expected_fields)},
            )
        page_table = data["page_table"]
        if not isinstance(page_table, list) or any(type(p) is not int or p < 0 for p in page_table):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "request.page_table must be a list of nonnegative ints")
        ext_ids = data["acquired_extent_ids"]
        if not isinstance(ext_ids, list) or any(not isinstance(e, str) or not e for e in ext_ids):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "request.acquired_extent_ids must be a list of nonempty strings")
        return cls(
            request_id=data["request_id"],
            enqueue_seq_no=data["enqueue_seq_no"],
            state=data["state"],
            prompt_tokens=data["prompt_tokens"],
            max_new_tokens=data["max_new_tokens"],
            waiting_steps=data["waiting_steps"],
            steps_since_last_resume=data["steps_since_last_resume"],
            is_recomputing=data["is_recomputing"],
            committed_context_tokens=data["committed_context_tokens"],
            kv_valid_tokens=data["kv_valid_tokens"],
            output_tokens=data["output_tokens"],
            next_output_position=data["next_output_position"],
            rng_draws_consumed=data["rng_draws_consumed"],
            committed_draw_addresses_digest=data["committed_draw_addresses_digest"],
            base_next_logits_digest=data["base_next_logits_digest"],
            request_generation=data["request_generation"],
            preemption_count=data["preemption_count"],
            prefill_chunks_committed=data["prefill_chunks_committed"],
            recompute_chunks_committed=data["recompute_chunks_committed"],
            matched_prefix_tokens=data["matched_prefix_tokens"],
            reused_prefix_tokens=data["reused_prefix_tokens"],
            forced_recompute_tokens=data["forced_recompute_tokens"],
            terminal_outcome=data["terminal_outcome"],
            finish_reason=data["finish_reason"],
            error_code=data["error_code"],
            cancellation_id=data["cancellation_id"],
            page_table=tuple(page_table),
            table_version=data["table_version"],
            shared_prefix_pages=data["shared_prefix_pages"],
            request_lease_id=data["request_lease_id"],
            acquired_extent_ids=tuple(ext_ids),
        )


@dataclass(frozen=True, slots=True)
class StepBatchStateV1:
    step_id: int
    group_id: str
    group_kind: str
    selected_request_ids: tuple[str, ...]
    deferred_request_ids: tuple[str, ...]
    plan_digest: str
    budget_tokens_used: int
    rolled_back: bool = False

    def __post_init__(self) -> None:
        _require_nonneg_int(self.step_id, field_name="step_id")
        _require_nonempty_str(self.group_id, field_name="group_id")
        if self.group_kind not in VALID_GROUP_KINDS:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, f"invalid group_kind: {self.group_kind}")
        if not isinstance(self.selected_request_ids, tuple) or any(
            not isinstance(r, str) or not r for r in self.selected_request_ids
        ):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "selected_request_ids must be a tuple of nonempty strings")
        if not isinstance(self.deferred_request_ids, tuple) or any(
            not isinstance(r, str) or not r for r in self.deferred_request_ids
        ):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "deferred_request_ids must be a tuple of nonempty strings")
        _require_nonempty_str(self.plan_digest, field_name="plan_digest")
        _require_nonneg_int(self.budget_tokens_used, field_name="budget_tokens_used")
        _require_bool(self.rolled_back, field_name="rolled_back")

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "group_id": self.group_id,
            "group_kind": self.group_kind,
            "selected_request_ids": list(self.selected_request_ids),
            "deferred_request_ids": list(self.deferred_request_ids),
            "plan_digest": self.plan_digest,
            "budget_tokens_used": self.budget_tokens_used,
            "rolled_back": self.rolled_back,
        }

    def canonical_dict(self) -> dict[str, Any]:
        return self.to_dict()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StepBatchStateV1:
        if not isinstance(data, Mapping):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "current_step_batch must be an object")
        required = {
            "step_id",
            "group_id",
            "group_kind",
            "selected_request_ids",
            "deferred_request_ids",
            "plan_digest",
            "budget_tokens_used",
            "rolled_back",
        }
        if set(data) != required:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "current_step_batch fields do not match schema v1")
        sel = data["selected_request_ids"]
        defd = data["deferred_request_ids"]
        if not isinstance(sel, list) or not isinstance(defd, list):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "selected_request_ids and deferred_request_ids must be lists")
        return cls(
            step_id=data["step_id"],
            group_id=data["group_id"],
            group_kind=data["group_kind"],
            selected_request_ids=tuple(sel),
            deferred_request_ids=tuple(defd),
            plan_digest=data["plan_digest"],
            budget_tokens_used=data["budget_tokens_used"],
            rolled_back=data["rolled_back"],
        )


@dataclass(frozen=True, slots=True)
class PageControlStateV1:
    """Physical page control metadata (explicitly NO valid_tokens on physical page)."""

    page_id: int
    state: str = "FREE"
    allocation_epoch: int = 0
    owner_request_id: str | None = None
    request_leases: dict[str, str] = field(default_factory=dict)
    inflight_tickets: dict[str, str] = field(default_factory=dict)
    cache_indexed: bool = False
    cache_owner: str | None = None

    def __post_init__(self) -> None:
        _require_nonneg_int(self.page_id, field_name="page_id")
        if self.state not in VALID_PAGE_STATES:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, f"invalid page state: {self.state}")
        _require_nonneg_int(self.allocation_epoch, field_name="allocation_epoch")
        _require_opt_str(self.owner_request_id, field_name="owner_request_id")
        if not isinstance(self.request_leases, Mapping):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "request_leases must be a mapping")
        sorted_leases: dict[str, str] = {}
        for k, v in sorted(self.request_leases.items()):
            ks = _require_nonempty_str(k, field_name="request_leases key")
            vs = _require_nonempty_str(v, field_name="request_leases value")
            sorted_leases[ks] = vs
        object.__setattr__(self, "request_leases", sorted_leases)
        if not isinstance(self.inflight_tickets, Mapping):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "inflight_tickets must be a mapping")
        sorted_tickets: dict[str, str] = {}
        for k, v in sorted(self.inflight_tickets.items()):
            ks = _require_nonempty_str(k, field_name="inflight_tickets key")
            if v not in VALID_ACCESS_KINDS:
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, f"invalid access_kind in inflight_tickets: {v}")
            sorted_tickets[ks] = v
        object.__setattr__(self, "inflight_tickets", sorted_tickets)
        _require_bool(self.cache_indexed, field_name="cache_indexed")
        _require_opt_str(self.cache_owner, field_name="cache_owner")

    @property
    def ownership(self) -> CacheOwnershipV1:
        return CacheOwnershipV1(
            request_lease_count=len(self.request_leases),
            inflight_reader_writer_count=len(self.inflight_tickets),
            cache_indexed=self.cache_indexed,
            cache_owner=self.cache_owner,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_id": self.page_id,
            "state": self.state,
            "allocation_epoch": self.allocation_epoch,
            "owner_request_id": self.owner_request_id,
            "request_leases": dict(sorted(self.request_leases.items())),
            "inflight_tickets": dict(sorted(self.inflight_tickets.items())),
            "cache_indexed": self.cache_indexed,
            "cache_owner": self.cache_owner,
            "ownership": self.ownership.to_dict(),
        }

    def canonical_dict(self) -> dict[str, Any]:
        return self.to_dict()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PageControlStateV1:
        if not isinstance(data, Mapping):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "page control state must be an object")
        validate_no_forbidden_v07_keys(data, path="page")
        if "valid_tokens" in data:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "physical PageControlStateV1 must not carry valid_tokens")
        required = {
            "page_id",
            "state",
            "allocation_epoch",
            "owner_request_id",
            "request_leases",
            "inflight_tickets",
            "cache_indexed",
            "cache_owner",
            "ownership",
        }
        if set(data) != required:
            raise IllmError(
                ErrorCode.CAPTURE_CORRUPT,
                "page control state fields do not match schema v1",
                {"keys": sorted(str(k) for k in data)},
            )
        parsed_own = CacheOwnershipV1.from_dict(data["ownership"])
        page = cls(
            page_id=data["page_id"],
            state=data["state"],
            allocation_epoch=data["allocation_epoch"],
            owner_request_id=data["owner_request_id"],
            request_leases=dict(data["request_leases"]),
            inflight_tickets=dict(data["inflight_tickets"]),
            cache_indexed=data["cache_indexed"],
            cache_owner=data["cache_owner"],
        )
        if page.ownership != parsed_own:
            raise IllmError(
                ErrorCode.CAPTURE_CORRUPT,
                "page ownership does not match derived request_leases/inflight_tickets/cache_indexed/cache_owner",
                {"page_id": page.page_id},
            )
        return page


@dataclass(frozen=True, slots=True)
class AllocatorControlStateV1:
    allocator_instance_id: str
    pages: dict[int, PageControlStateV1]

    def __post_init__(self) -> None:
        _require_nonempty_str(self.allocator_instance_id, field_name="allocator_instance_id")
        if not isinstance(self.pages, Mapping):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "allocator.pages must be a mapping")
        sorted_pages: dict[int, PageControlStateV1] = {}
        for k, v in sorted(self.pages.items(), key=lambda kv: int(kv[0])):
            if type(k) is not int or k < 0:
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, "allocator.pages keys must be nonnegative ints")
            if not isinstance(v, PageControlStateV1) or v.page_id != k:
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, "allocator.pages entry page_id mismatch")
            sorted_pages[k] = v
        object.__setattr__(self, "pages", sorted_pages)

    def to_dict(self) -> dict[str, Any]:
        return {
            "allocator_instance_id": self.allocator_instance_id,
            "pages": {str(pid): page.canonical_dict() for pid, page in sorted(self.pages.items())},
        }

    def canonical_dict(self) -> dict[str, Any]:
        return self.to_dict()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AllocatorControlStateV1:
        if not isinstance(data, Mapping) or set(data) != {"allocator_instance_id", "pages"}:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "allocator control state fields do not match schema v1")
        raw_pages = data["pages"]
        if not isinstance(raw_pages, Mapping):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "allocator.pages must be an object")
        pages: dict[int, PageControlStateV1] = {}
        for k, v in raw_pages.items():
            if not isinstance(k, (str, int)) or isinstance(k, bool):
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, "allocator.pages key must be page_id string/int")
            try:
                pid = int(k)
            except ValueError as exc:
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, "allocator.pages key is not an integer") from exc
            if pid < 0 or (isinstance(k, str) and str(pid) != k):
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, "allocator.pages key must be canonical decimal page_id")
            pages[pid] = PageControlStateV1.from_dict(v)
        return cls(allocator_instance_id=data["allocator_instance_id"], pages=pages)


def derive_extent_ownership(
    extent_id: str,
    page_ids: tuple[int, ...],
    pages: Mapping[int, PageControlStateV1],
) -> CacheOwnershipV1:
    """Derive 4-field extent CacheOwnershipV1 by unioning request_leases and inflight_tickets across page_ids."""
    if not page_ids:
        return CacheOwnershipV1(
            request_lease_count=0,
            inflight_reader_writer_count=0,
            cache_indexed=False,
            cache_owner=None,
        )
    expected_owner = f"extent:{extent_id}"
    lease_reqs: set[str] = set()
    ticket_ids: set[str] = set()
    all_indexed = True
    owner_matches = True
    for pid in page_ids:
        page = pages.get(pid)
        if page is None:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "extent references missing page_id", {"page_id": pid})
        lease_reqs.update(page.request_leases.keys())
        ticket_ids.update(page.inflight_tickets.keys())
        if not page.cache_indexed:
            all_indexed = False
        if page.cache_owner != expected_owner:
            owner_matches = False
    return CacheOwnershipV1(
        request_lease_count=len(lease_reqs),
        inflight_reader_writer_count=len(ticket_ids),
        cache_indexed=all_indexed,
        cache_owner=expected_owner if owner_matches else None,
    )


@dataclass(frozen=True, slots=True)
class PrefixExtentControlStateV1:
    extent_id: str
    opaque_path_id: str
    parent_extent_id: str | None
    edge_key_digest: str
    token_count: int
    page_ids: tuple[int, ...]
    opaque_namespace: str
    lru_seq: int
    is_leaf: bool
    ownership: CacheOwnershipV1

    def __post_init__(self) -> None:
        _require_nonempty_str(self.extent_id, field_name="extent_id")
        _require_nonempty_str(self.opaque_path_id, field_name="opaque_path_id")
        _require_opt_str(self.parent_extent_id, field_name="parent_extent_id")
        _require_nonempty_str(self.edge_key_digest, field_name="edge_key_digest")
        _require_nonneg_int(self.token_count, field_name="token_count")
        if self.token_count < 1:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "extent token_count must be positive")
        if not isinstance(self.page_ids, tuple) or not self.page_ids or any(
            type(p) is not int or p < 0 for p in self.page_ids
        ):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "extent page_ids must be a nonempty tuple of nonnegative ints")
        _require_nonempty_str(self.opaque_namespace, field_name="opaque_namespace")
        _require_nonneg_int(self.lru_seq, field_name="lru_seq")
        _require_bool(self.is_leaf, field_name="is_leaf")
        if not isinstance(self.ownership, CacheOwnershipV1):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "extent ownership must be CacheOwnershipV1")

    def to_dict(self) -> dict[str, Any]:
        return {
            "extent_id": self.extent_id,
            "opaque_path_id": self.opaque_path_id,
            "parent_extent_id": self.parent_extent_id,
            "edge_key_digest": self.edge_key_digest,
            "token_count": self.token_count,
            "page_ids": list(self.page_ids),
            "opaque_namespace": self.opaque_namespace,
            "lru_seq": self.lru_seq,
            "is_leaf": self.is_leaf,
            "ownership": self.ownership.to_dict(),
        }

    def canonical_dict(self) -> dict[str, Any]:
        return self.to_dict()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PrefixExtentControlStateV1:
        if not isinstance(data, Mapping):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "prefix extent must be an object")
        validate_no_forbidden_v07_keys(data, path="prefix_extent")
        required = {
            "extent_id",
            "opaque_path_id",
            "parent_extent_id",
            "edge_key_digest",
            "token_count",
            "page_ids",
            "opaque_namespace",
            "lru_seq",
            "is_leaf",
            "ownership",
        }
        if set(data) != required:
            raise IllmError(
                ErrorCode.CAPTURE_CORRUPT,
                "prefix extent fields do not match schema v1",
                {"keys": sorted(str(k) for k in data)},
            )
        pids = data["page_ids"]
        if not isinstance(pids, list) or any(type(p) is not int or p < 0 for p in pids):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "extent page_ids must be a list of nonnegative ints")
        return cls(
            extent_id=data["extent_id"],
            opaque_path_id=data["opaque_path_id"],
            parent_extent_id=data["parent_extent_id"],
            edge_key_digest=data["edge_key_digest"],
            token_count=data["token_count"],
            page_ids=tuple(pids),
            opaque_namespace=data["opaque_namespace"],
            lru_seq=data["lru_seq"],
            is_leaf=data["is_leaf"],
            ownership=CacheOwnershipV1.from_dict(data["ownership"]),
        )


@dataclass(frozen=True, slots=True)
class PrefixIndexControlStateV1:
    mode: str = "none"
    index_version: int = 0
    extents: dict[str, PrefixExtentControlStateV1] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mode not in VALID_PREFIX_INDEX_MODES:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, f"invalid prefix_index.mode: {self.mode}")
        _require_nonneg_int(self.index_version, field_name="index_version")
        if not isinstance(self.extents, Mapping):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "prefix_index.extents must be a mapping")
        sorted_extents: dict[str, PrefixExtentControlStateV1] = {}
        for k, v in sorted(self.extents.items()):
            ks = _require_nonempty_str(k, field_name="extent_id")
            if not isinstance(v, PrefixExtentControlStateV1) or v.extent_id != ks:
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, "prefix_index.extents key mismatch")
            sorted_extents[ks] = v
        object.__setattr__(self, "extents", sorted_extents)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "index_version": self.index_version,
            "extents": {eid: ext.canonical_dict() for eid, ext in sorted(self.extents.items())},
        }

    def canonical_dict(self) -> dict[str, Any]:
        return self.to_dict()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PrefixIndexControlStateV1:
        if not isinstance(data, Mapping) or set(data) != {"mode", "index_version", "extents"}:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "prefix_index fields do not match schema v1")
        raw_extents = data["extents"]
        if not isinstance(raw_extents, Mapping):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "prefix_index.extents must be an object")
        extents: dict[str, PrefixExtentControlStateV1] = {}
        for k, v in raw_extents.items():
            ks = _require_nonempty_str(k, field_name="extent_id")
            extents[ks] = PrefixExtentControlStateV1.from_dict(v)
        return cls(mode=data["mode"], index_version=data["index_version"], extents=extents)


@dataclass(frozen=True, slots=True)
class EngineControlStateV1:
    """Canonical, timestamp-free, address-free R1 control-plane state."""

    policy: dict[str, Any]
    memory_plan_digest: str
    layout_digest: str
    kv_mode: str
    page_size_tokens: int | None
    max_kv_pages: int | None
    queues: RequestQueuesV1
    requests: dict[str, RequestControlStateV1]
    current_step_batch: StepBatchStateV1 | None
    allocator: AllocatorControlStateV1
    prefix_index: PrefixIndexControlStateV1
    step_id: int = 0
    snapshot_version: int = 0
    schema_version: int = STATE_SCHEMA_VERSION_V1

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != STATE_SCHEMA_VERSION_V1:
            raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "unsupported EngineControlState schema_version")
        _require_nonneg_int(self.step_id, field_name="step_id")
        _require_nonneg_int(self.snapshot_version, field_name="snapshot_version")
        if not isinstance(self.policy, Mapping):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "policy must be a mapping")
        validate_no_forbidden_v07_keys(self.policy, path="policy")
        object.__setattr__(self, "policy", _canonicalize_json_value(dict(self.policy)))
        _require_digest(self.memory_plan_digest, field_name="memory_plan_digest")
        _require_digest(self.layout_digest, field_name="layout_digest")
        _require_nonempty_str(self.kv_mode, field_name="kv_mode")
        if self.page_size_tokens is not None and (type(self.page_size_tokens) is not int or self.page_size_tokens < 1):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "page_size_tokens must be a positive int or None")
        if self.max_kv_pages is not None and (type(self.max_kv_pages) is not int or self.max_kv_pages < 1):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "max_kv_pages must be a positive int or None")
        if not isinstance(self.queues, RequestQueuesV1):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "queues must be RequestQueuesV1")
        if not isinstance(self.requests, Mapping):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "requests must be a mapping")
        sorted_reqs: dict[str, RequestControlStateV1] = {}
        for k, v in sorted(self.requests.items()):
            ks = _require_nonempty_str(k, field_name="request_id")
            if not isinstance(v, RequestControlStateV1) or v.request_id != ks:
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, "requests entry request_id mismatch")
            sorted_reqs[ks] = v
        object.__setattr__(self, "requests", sorted_reqs)
        if self.current_step_batch is not None and not isinstance(self.current_step_batch, StepBatchStateV1):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "current_step_batch must be StepBatchStateV1 or None")
        if not isinstance(self.allocator, AllocatorControlStateV1):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "allocator must be AllocatorControlStateV1")
        if not isinstance(self.prefix_index, PrefixIndexControlStateV1):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "prefix_index must be PrefixIndexControlStateV1")

    def canonical_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "step_id": self.step_id,
            "snapshot_version": self.snapshot_version,
            "policy": _canonicalize_json_value(self.policy),
            "memory_plan_digest": self.memory_plan_digest,
            "layout_digest": self.layout_digest,
            "kv_mode": self.kv_mode,
            "page_size_tokens": self.page_size_tokens,
            "max_kv_pages": self.max_kv_pages,
            "queues": self.queues.canonical_dict(),
            "requests": {rid: req.canonical_dict() for rid, req in sorted(self.requests.items())},
            "current_step_batch": (
                None if self.current_step_batch is None else self.current_step_batch.canonical_dict()
            ),
            "allocator": self.allocator.canonical_dict(),
            "prefix_index": self.prefix_index.canonical_dict(),
        }

    def to_dict(self) -> dict[str, Any]:
        return self.canonical_dict()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EngineControlStateV1:
        if not isinstance(data, Mapping):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "EngineControlStateV1 must be an object")
        validate_no_forbidden_v07_keys(data, path="state")
        schema_ver = data.get("schema_version")
        if type(schema_ver) is not int or schema_ver != STATE_SCHEMA_VERSION_V1:
            raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "unsupported EngineControlState schema_version")
        expected_fields = {
            "schema_version",
            "step_id",
            "snapshot_version",
            "policy",
            "memory_plan_digest",
            "layout_digest",
            "kv_mode",
            "page_size_tokens",
            "max_kv_pages",
            "queues",
            "requests",
            "current_step_batch",
            "allocator",
            "prefix_index",
        }
        if set(data) != expected_fields:
            raise IllmError(
                ErrorCode.CAPTURE_CORRUPT,
                "EngineControlStateV1 fields do not match schema v1",
                {"missing": sorted(expected_fields - set(data)), "extra": sorted(set(data) - expected_fields)},
            )
        raw_reqs = data["requests"]
        if not isinstance(raw_reqs, Mapping):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "state.requests must be an object")
        requests = {
            _require_nonempty_str(k, field_name="request_id"): RequestControlStateV1.from_dict(v)
            for k, v in raw_reqs.items()
        }
        batch_raw = data["current_step_batch"]
        batch = None if batch_raw is None else StepBatchStateV1.from_dict(batch_raw)
        state = cls(
            schema_version=schema_ver,
            step_id=data["step_id"],
            snapshot_version=data["snapshot_version"],
            policy=data["policy"],
            memory_plan_digest=data["memory_plan_digest"],
            layout_digest=data["layout_digest"],
            kv_mode=data["kv_mode"],
            page_size_tokens=data["page_size_tokens"],
            max_kv_pages=data["max_kv_pages"],
            queues=RequestQueuesV1.from_dict(data["queues"]),
            requests=requests,
            current_step_batch=batch,
            allocator=AllocatorControlStateV1.from_dict(data["allocator"]),
            prefix_index=PrefixIndexControlStateV1.from_dict(data["prefix_index"]),
        )
        validate_control_state_invariants(state)
        return state


def compute_state_digest(state: EngineControlStateV1) -> str:
    """Compute canonical EngineStateDigestV1 (SHA-256 over canonical dict)."""
    return sha256_json(state.canonical_dict())


def validate_control_state_invariants(state: EngineControlStateV1) -> None:
    """Validate V0.7/V0.8 scheduler, allocator, page conservation, and 4-field ownership invariants."""
    waiting_set = set(state.queues.waiting)
    preempted_set = set(state.queues.preempted)
    active_set = set(state.queues.active)
    completed_set = set(state.queues.completed)

    if (
        len(waiting_set) != len(state.queues.waiting)
        or len(preempted_set) != len(state.queues.preempted)
        or len(active_set) != len(state.queues.active)
        or len(completed_set) != len(state.queues.completed)
    ):
        raise IllmError(ErrorCode.CAPTURE_CORRUPT, "duplicate request_id inside state queues")

    if (
        (waiting_set & preempted_set)
        or (waiting_set & active_set)
        or (waiting_set & completed_set)
        or (preempted_set & active_set)
        or (preempted_set & completed_set)
        or (active_set & completed_set)
    ):
        raise IllmError(ErrorCode.CAPTURE_CORRUPT, "request queues are not pairwise disjoint")

    all_queued = waiting_set | preempted_set | active_set | completed_set
    if all_queued != set(state.requests.keys()):
        raise IllmError(
            ErrorCode.CAPTURE_CORRUPT,
            "state queues do not partition state.requests",
            {
                "missing_from_queues": sorted(set(state.requests.keys()) - all_queued),
                "missing_from_requests": sorted(all_queued - set(state.requests.keys())),
            },
        )

    for rid in state.queues.completed:
        req = state.requests[rid]
        if req.state not in VALID_TERMINAL_OUTCOMES or req.terminal_outcome != req.state:
            raise IllmError(
                ErrorCode.CAPTURE_CORRUPT,
                "completed request must hold a matching terminal state and outcome",
                {"request_id": rid, "state": req.state, "terminal_outcome": req.terminal_outcome},
            )

    if state.max_kv_pages is not None and len(state.allocator.pages) > state.max_kv_pages:
        raise IllmError(
            ErrorCode.CAPTURE_CORRUPT,
            "allocator page count exceeds max_kv_pages",
            {"pages": len(state.allocator.pages), "max_kv_pages": state.max_kv_pages},
        )

    # Page conservation & lease invariants
    for pid, page in state.allocator.pages.items():
        if page.state == "FREE":
            if (
                page.owner_request_id is not None
                or page.request_leases
                or page.inflight_tickets
                or page.cache_indexed
                or page.cache_owner is not None
            ):
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, "FREE page carries residual ownership", {"page_id": pid})
        elif page.state == "PENDING_FREE":
            if (
                page.owner_request_id is not None
                or page.request_leases
                or page.inflight_tickets
                or page.cache_indexed
                or page.cache_owner is not None
            ):
                raise IllmError(
                    ErrorCode.CAPTURE_CORRUPT, "PENDING_FREE page carries residual ownership", {"page_id": pid}
                )
        elif page.state == "RESERVED":
            if page.owner_request_id is None or page.cache_indexed or page.cache_owner is not None:
                raise IllmError(
                    ErrorCode.CAPTURE_CORRUPT, "RESERVED page must have owner_request_id and no cache state", {"page_id": pid}
                )
        elif page.state == "ALLOCATED":
            if page.cache_indexed and page.cache_owner is None:
                raise IllmError(
                    ErrorCode.CAPTURE_CORRUPT, "cache_indexed page lacks cache_owner", {"page_id": pid}
                )

    for rid, req in state.requests.items():
        if req.shared_prefix_pages > len(req.page_table):
            raise IllmError(
                ErrorCode.CAPTURE_CORRUPT,
                "request shared_prefix_pages exceeds page_table length",
                {"request_id": rid},
            )
        for pid in req.page_table:
            req_page = state.allocator.pages.get(pid)
            if req_page is None or req_page.state != "ALLOCATED" or rid not in req_page.request_leases:
                raise IllmError(
                    ErrorCode.CAPTURE_CORRUPT,
                    "request page_table references unallocated or unleased page",
                    {"request_id": rid, "page_id": pid},
                )

    if state.prefix_index.mode == "none" and state.prefix_index.extents:
        raise IllmError(ErrorCode.CAPTURE_CORRUPT, "prefix_index.mode='none' cannot contain extents")

    for eid, ext in state.prefix_index.extents.items():
        if ext.parent_extent_id is not None and ext.parent_extent_id not in state.prefix_index.extents:
            raise IllmError(
                ErrorCode.CAPTURE_CORRUPT,
                "prefix extent parent_extent_id does not exist",
                {"extent_id": eid, "parent_extent_id": ext.parent_extent_id},
            )
        for pid in ext.page_ids:
            ext_page = state.allocator.pages.get(pid)
            if ext_page is None or ext_page.state != "ALLOCATED":
                raise IllmError(
                    ErrorCode.CAPTURE_CORRUPT,
                    "prefix extent references non-ALLOCATED page",
                    {"extent_id": eid, "page_id": pid},
                )
        derived = derive_extent_ownership(eid, ext.page_ids, state.allocator.pages)
        if ext.ownership != derived:
            raise IllmError(
                ErrorCode.CAPTURE_CORRUPT,
                "prefix extent ownership disagrees with aggregated page ownership",
                {"extent_id": eid, "expected": derived.to_dict(), "actual": ext.ownership.to_dict()},
            )


def _format_diff_child(parent_path: str, key: str) -> str:
    if not parent_path:
        return key
    if parent_path in {"requests", "allocator.pages", "prefix_index.extents"} or parent_path.endswith(
        (".requests", ".pages", ".extents")
    ):
        return f"{parent_path}[{key}]"
    return f"{parent_path}.{key}"


def compute_state_diff_path(expected_dict: Any, actual_dict: Any, *, _path: str = "") -> str | None:
    """Return the first deterministic structured diff path (e.g. 'requests[req-1].state')."""
    if type(expected_dict) is not type(actual_dict):
        if isinstance(expected_dict, Mapping) and isinstance(actual_dict, Mapping):
            pass
        else:
            return _path or "$"
    if isinstance(expected_dict, Mapping) and isinstance(actual_dict, Mapping):
        expected_keys = {str(k) for k in expected_dict.keys()}
        actual_keys = {str(k) for k in actual_dict.keys()}
        exp_str = {str(k): v for k, v in expected_dict.items()}
        act_str = {str(k): v for k, v in actual_dict.items()}
        for key in sorted(expected_keys | actual_keys):
            child_path = _format_diff_child(_path, key)
            if key not in exp_str or key not in act_str:
                return child_path
            diff = compute_state_diff_path(exp_str[key], act_str[key], _path=child_path)
            if diff is not None:
                return diff
        return None
    if isinstance(expected_dict, (list, tuple)) and isinstance(actual_dict, (list, tuple)):
        if len(expected_dict) != len(actual_dict):
            return f"{_path}.length" if _path else "length"
        for idx, (exp_item, act_item) in enumerate(zip(expected_dict, actual_dict)):
            item_path = f"{_path}[{idx}]" if _path else f"[{idx}]"
            diff = compute_state_diff_path(exp_item, act_item, _path=item_path)
            if diff is not None:
                return diff
        return None
    return None if expected_dict == actual_dict else (_path or "$")


def first_state_divergence_path(
    expected: EngineControlStateV1 | Mapping[str, Any],
    actual: EngineControlStateV1 | Mapping[str, Any],
) -> str | None:
    """Compare two EngineControlStateV1 objects or dicts and return first structured divergence path."""
    exp_dict = expected.canonical_dict() if isinstance(expected, EngineControlStateV1) else expected
    act_dict = actual.canonical_dict() if isinstance(actual, EngineControlStateV1) else actual
    return compute_state_diff_path(exp_dict, act_dict)


@dataclass(frozen=True, slots=True)
class EngineCheckpointV1:
    at_state_seq_no: int
    step_id: int
    commit_timestamp_ns: int
    state: EngineControlStateV1
    state_digest: str
    schema_version: int = STATE_SCHEMA_VERSION_V1
    state_schema_version: int = STATE_SCHEMA_VERSION_V1
    digest_schema_version: int = DIGEST_SCHEMA_VERSION_V1

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != STATE_SCHEMA_VERSION_V1:
            raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "unsupported checkpoint schema_version")
        if type(self.state_schema_version) is not int or self.state_schema_version != STATE_SCHEMA_VERSION_V1:
            raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "unsupported checkpoint state_schema_version")
        if type(self.digest_schema_version) is not int or self.digest_schema_version != DIGEST_SCHEMA_VERSION_V1:
            raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "unsupported checkpoint digest_schema_version")
        _require_nonneg_int(self.at_state_seq_no, field_name="at_state_seq_no")
        _require_nonneg_int(self.step_id, field_name="step_id")
        _require_nonneg_int(self.commit_timestamp_ns, field_name="commit_timestamp_ns")
        if not isinstance(self.state, EngineControlStateV1):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "checkpoint state must be EngineControlStateV1")
        _require_digest(self.state_digest, field_name="state_digest")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "at_state_seq_no": self.at_state_seq_no,
            "step_id": self.step_id,
            "commit_timestamp_ns": self.commit_timestamp_ns,
            "state_schema_version": self.state_schema_version,
            "digest_schema_version": self.digest_schema_version,
            "state": self.state.canonical_dict(),
            "state_digest": self.state_digest,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EngineCheckpointV1:
        if not isinstance(data, Mapping):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "EngineCheckpointV1 must be an object")
        for ver_key, expected in (
            ("schema_version", STATE_SCHEMA_VERSION_V1),
            ("state_schema_version", STATE_SCHEMA_VERSION_V1),
            ("digest_schema_version", DIGEST_SCHEMA_VERSION_V1),
        ):
            if type(data.get(ver_key)) is not int or data[ver_key] != expected:
                raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, f"unsupported checkpoint {ver_key}")
        required = {
            "schema_version",
            "at_state_seq_no",
            "step_id",
            "commit_timestamp_ns",
            "state_schema_version",
            "digest_schema_version",
            "state",
            "state_digest",
        }
        if set(data) != required:
            raise IllmError(
                ErrorCode.CAPTURE_CORRUPT,
                "EngineCheckpointV1 fields do not match schema v1",
                {"missing": sorted(required - set(data)), "extra": sorted(set(data) - required)},
            )
        state = EngineControlStateV1.from_dict(data["state"])
        return cls(
            schema_version=data["schema_version"],
            at_state_seq_no=data["at_state_seq_no"],
            step_id=data["step_id"],
            commit_timestamp_ns=data["commit_timestamp_ns"],
            state_schema_version=data["state_schema_version"],
            digest_schema_version=data["digest_schema_version"],
            state=state,
            state_digest=data["state_digest"],
        )


class StateMutationKind(str, Enum):
    REQUEST_ENQUEUED = "REQUEST_ENQUEUED"
    REQUEST_ACCEPTED = "REQUEST_ACCEPTED"
    REQUEST_REJECTED = "REQUEST_REJECTED"

    SCHEDULER_STEP_STARTED = "SCHEDULER_STEP_STARTED"
    SCHEDULER_BATCH_PLANNED = "SCHEDULER_BATCH_PLANNED"
    SCHEDULER_PLAN_ROLLED_BACK = "SCHEDULER_PLAN_ROLLED_BACK"
    STALE_PLAN_ROLLBACK_REQUEUED = "STALE_PLAN_ROLLBACK_REQUEUED"
    WAITING_STEPS_ADVANCED = "WAITING_STEPS_ADVANCED"
    SCHEDULER_STEP_COMMITTED = "SCHEDULER_STEP_COMMITTED"

    KV_PAGES_RESERVED = "KV_PAGES_RESERVED"
    KV_PAGES_COMMITTED = "KV_PAGES_COMMITTED"
    KV_WRITE_ABORTED_SUFFIX_DETACH = "KV_WRITE_ABORTED_SUFFIX_DETACH"
    KV_PAGES_DETACHED_PENDING_FREE = "KV_PAGES_DETACHED_PENDING_FREE"
    KV_PAGES_RECLAIMED = "KV_PAGES_RECLAIMED"

    CHUNK_COMMITTED = "CHUNK_COMMITTED"
    CHUNK_ABORTED = "CHUNK_ABORTED"

    PREFIX_LOOKUP_RECORDED = "PREFIX_LOOKUP_RECORDED"
    PREFIX_EXTENT_INSERTED = "PREFIX_EXTENT_INSERTED"
    PREFIX_NODE_SPLIT = "PREFIX_NODE_SPLIT"
    PREFIX_LEASE_ACQUIRED = "PREFIX_LEASE_ACQUIRED"
    PREFIX_LEASE_RELEASED = "PREFIX_LEASE_RELEASED"
    PREFIX_INFLIGHT_STARTED = "PREFIX_INFLIGHT_STARTED"
    PREFIX_INFLIGHT_FINISHED = "PREFIX_INFLIGHT_FINISHED"
    PREFIX_INDEX_ENTRY_REMOVED = "PREFIX_INDEX_ENTRY_REMOVED"
    PREFIX_CACHE_OWNER_CLEARED = "PREFIX_CACHE_OWNER_CLEARED"
    PREFIX_PAGE_EVICTED = "PREFIX_PAGE_EVICTED"
    PREFIX_CACHE_DRAINED = "PREFIX_CACHE_DRAINED"

    REQUEST_PREEMPT_PENDING = "REQUEST_PREEMPT_PENDING"
    REQUEST_PREEMPTED = "REQUEST_PREEMPTED"
    REQUEST_RESUME_STARTED = "REQUEST_RESUME_STARTED"
    REQUEST_RESUMED = "REQUEST_RESUMED"
    REQUEST_TOKEN_COMMITTED = "REQUEST_TOKEN_COMMITTED"
    REQUEST_CANCEL_REQUESTED = "REQUEST_CANCEL_REQUESTED"
    REQUEST_RESOURCE_EXHAUSTED = "REQUEST_RESOURCE_EXHAUSTED"
    REQUEST_TERMINAL_DECIDED = "REQUEST_TERMINAL_DECIDED"
    REQUEST_TERMINAL_READY = "REQUEST_TERMINAL_READY"

    CHECKPOINT_BOUNDARY = "CHECKPOINT_BOUNDARY"


@dataclass(frozen=True, slots=True)
class StateDeltaV1:
    state_seq_no: int
    step_id: int
    command_id: str
    commit_timestamp_ns: int
    mutation_kind: StateMutationKind
    expected_pre_digest: str
    payload: dict[str, Any]
    post_digest: str
    schema_version: int = STATE_SCHEMA_VERSION_V1

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != STATE_SCHEMA_VERSION_V1:
            raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "unsupported StateDeltaV1 schema_version")
        _require_nonneg_int(self.state_seq_no, field_name="state_seq_no")
        if self.state_seq_no < 1:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "StateDeltaV1 state_seq_no must be >= 1")
        _require_nonneg_int(self.step_id, field_name="step_id")
        _require_nonempty_str(self.command_id, field_name="command_id")
        _require_nonneg_int(self.commit_timestamp_ns, field_name="commit_timestamp_ns")
        if not isinstance(self.mutation_kind, StateMutationKind):
            raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "unsupported StateMutationKind")
        _require_digest(self.expected_pre_digest, field_name="expected_pre_digest")
        _require_digest(self.post_digest, field_name="post_digest")
        if not isinstance(self.payload, Mapping):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "StateDeltaV1 payload must be a mapping")
        validate_no_forbidden_v07_keys(self.payload, path="delta.payload")
        object.__setattr__(self, "payload", _canonicalize_json_value(dict(self.payload)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "state_seq_no": self.state_seq_no,
            "step_id": self.step_id,
            "command_id": self.command_id,
            "commit_timestamp_ns": self.commit_timestamp_ns,
            "mutation_kind": self.mutation_kind.value,
            "expected_pre_digest": self.expected_pre_digest,
            "payload": _canonicalize_json_value(self.payload),
            "post_digest": self.post_digest,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StateDeltaV1:
        if not isinstance(data, Mapping):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "StateDeltaV1 must be an object")
        if type(data.get("schema_version")) is not int or data["schema_version"] != STATE_SCHEMA_VERSION_V1:
            raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "unsupported StateDeltaV1 schema_version")
        required = {
            "schema_version",
            "state_seq_no",
            "step_id",
            "command_id",
            "commit_timestamp_ns",
            "mutation_kind",
            "expected_pre_digest",
            "payload",
            "post_digest",
        }
        if set(data) != required:
            raise IllmError(
                ErrorCode.CAPTURE_CORRUPT,
                "StateDeltaV1 fields do not match schema v1",
                {"missing": sorted(required - set(data)), "extra": sorted(set(data) - required)},
            )
        raw_kind = data["mutation_kind"]
        if not isinstance(raw_kind, str):
            raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "mutation_kind must be a string")
        try:
            kind = StateMutationKind(raw_kind)
        except ValueError as exc:
            raise IllmError(
                ErrorCode.UNSUPPORTED_SCHEMA,
                "unsupported StateMutationKind in StateDeltaV1",
                {"mutation_kind": raw_kind},
            ) from exc
        return cls(
            schema_version=data["schema_version"],
            state_seq_no=data["state_seq_no"],
            step_id=data["step_id"],
            command_id=data["command_id"],
            commit_timestamp_ns=data["commit_timestamp_ns"],
            mutation_kind=kind,
            expected_pre_digest=data["expected_pre_digest"],
            payload=data["payload"],
            post_digest=data["post_digest"],
        )


def _clone_pages(pages: Mapping[int, PageControlStateV1]) -> dict[int, PageControlStateV1]:
    return {
        pid: PageControlStateV1(
            page_id=p.page_id,
            state=p.state,
            allocation_epoch=p.allocation_epoch,
            owner_request_id=p.owner_request_id,
            request_leases=dict(p.request_leases),
            inflight_tickets=dict(p.inflight_tickets),
            cache_indexed=p.cache_indexed,
            cache_owner=p.cache_owner,
        )
        for pid, p in pages.items()
    }


def _clone_extents(extents: Mapping[str, PrefixExtentControlStateV1]) -> dict[str, PrefixExtentControlStateV1]:
    return dict(extents)


def _recompute_extents_ownership(
    extents: dict[str, PrefixExtentControlStateV1],
    pages: Mapping[int, PageControlStateV1],
) -> dict[str, PrefixExtentControlStateV1]:
    return {
        eid: replace(ext, ownership=derive_extent_ownership(eid, ext.page_ids, pages))
        for eid, ext in extents.items()
    }


def _sort_queue_by_enqueue(
    request_ids: Iterable[str],
    requests: Mapping[str, RequestControlStateV1],
) -> tuple[str, ...]:
    unique = set(request_ids)
    return tuple(sorted(unique, key=lambda rid: (requests[rid].enqueue_seq_no, rid)))


def _require_int_list(payload: Mapping[str, Any], key: str, *, allow_empty: bool = True) -> list[int]:
    val = payload.get(key)
    if not isinstance(val, list) or any(type(x) is not int or x < 0 for x in val):
        raise IllmError(ErrorCode.CAPTURE_CORRUPT, f"delta payload.{key} must be a list of nonnegative ints")
    if not allow_empty and not val:
        raise IllmError(ErrorCode.CAPTURE_CORRUPT, f"delta payload.{key} must be nonempty")
    return list(val)


def _require_str_list(payload: Mapping[str, Any], key: str, *, allow_empty: bool = True) -> list[str]:
    val = payload.get(key)
    if not isinstance(val, list) or any(not isinstance(x, str) or not x for x in val):
        raise IllmError(ErrorCode.CAPTURE_CORRUPT, f"delta payload.{key} must be a list of nonempty strings")
    if not allow_empty and not val:
        raise IllmError(ErrorCode.CAPTURE_CORRUPT, f"delta payload.{key} must be nonempty")
    return list(val)


def _require_req(requests: Mapping[str, RequestControlStateV1], rid: str) -> RequestControlStateV1:
    req = requests.get(rid)
    if req is None:
        raise IllmError(ErrorCode.CAPTURE_CORRUPT, "delta references unknown request_id", {"request_id": rid})
    return req


def _require_page(pages: Mapping[int, PageControlStateV1], pid: int) -> PageControlStateV1:
    page = pages.get(pid)
    if page is None:
        raise IllmError(ErrorCode.CAPTURE_CORRUPT, "delta references unknown page_id", {"page_id": pid})
    return page


def _reclaim_page_to_free(page: PageControlStateV1, *, new_epoch: int | None = None) -> PageControlStateV1:
    target_epoch = page.allocation_epoch + 1 if new_epoch is None else new_epoch
    if type(target_epoch) is not int or target_epoch <= page.allocation_epoch:
        raise IllmError(
            ErrorCode.CAPTURE_CORRUPT,
            "reclaimed page allocation_epoch must strictly increase",
            {"page_id": page.page_id, "old_epoch": page.allocation_epoch, "new_epoch": target_epoch},
        )
    return PageControlStateV1(
        page_id=page.page_id,
        state="FREE",
        allocation_epoch=target_epoch,
        owner_request_id=None,
        request_leases={},
        inflight_tickets={},
        cache_indexed=False,
        cache_owner=None,
    )


def _snapshot_version_from(payload: Mapping[str, Any], current: int) -> int:
    if "snapshot_version" in payload and payload["snapshot_version"] is not None:
        return _require_nonneg_int(payload["snapshot_version"], field_name="snapshot_version")
    return current


def _apply_state_delta_inner(state: EngineControlStateV1, delta: StateDeltaV1) -> EngineControlStateV1:
    kind = delta.mutation_kind
    payload = delta.payload

    if kind is StateMutationKind.REQUEST_REJECTED:
        _require_nonempty_str(payload.get("request_id"), field_name="request_id")
        _require_nonempty_str(payload.get("error_code"), field_name="error_code")
        _require_nonempty_str(payload.get("reason"), field_name="reason")
        return state

    if kind is StateMutationKind.CHECKPOINT_BOUNDARY:
        return state

    if kind is StateMutationKind.REQUEST_ENQUEUED:
        rid = _require_nonempty_str(payload.get("request_id"), field_name="request_id")
        if rid in state.requests:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "duplicate REQUEST_ENQUEUED", {"request_id": rid})
        seq_no = _require_nonneg_int(payload.get("enqueue_seq_no"), field_name="enqueue_seq_no")
        prompt_tokens = _require_nonneg_int(payload.get("prompt_tokens"), field_name="prompt_tokens")
        max_new_tokens = _require_nonneg_int(payload.get("max_new_tokens"), field_name="max_new_tokens")
        new_req = RequestControlStateV1(
            request_id=rid,
            enqueue_seq_no=seq_no,
            state="WAITING",
            prompt_tokens=prompt_tokens,
            max_new_tokens=max_new_tokens,
            matched_prefix_tokens=_require_nonneg_int(
                payload.get("matched_prefix_tokens", 0), field_name="matched_prefix_tokens"
            ),
            reused_prefix_tokens=_require_nonneg_int(
                payload.get("reused_prefix_tokens", 0), field_name="reused_prefix_tokens"
            ),
            forced_recompute_tokens=_require_nonneg_int(
                payload.get("forced_recompute_tokens", 0), field_name="forced_recompute_tokens"
            ),
        )
        requests = {**state.requests, rid: new_req}
        waiting = _sort_queue_by_enqueue((*state.queues.waiting, rid), requests)
        queues = replace(state.queues, waiting=waiting)
        return replace(
            state,
            requests=requests,
            queues=queues,
            snapshot_version=_snapshot_version_from(payload, state.snapshot_version),
        )

    if kind is StateMutationKind.REQUEST_ACCEPTED:
        rid = _require_nonempty_str(payload.get("request_id"), field_name="request_id")
        _require_req(state.requests, rid)
        if "input_tokens" in payload:
            _require_nonneg_int(payload["input_tokens"], field_name="input_tokens")
        if "max_new_tokens" in payload:
            _require_nonneg_int(payload["max_new_tokens"], field_name="max_new_tokens")
        return replace(state, snapshot_version=_snapshot_version_from(payload, state.snapshot_version))

    if kind is StateMutationKind.SCHEDULER_STEP_STARTED:
        step_id = _require_nonneg_int(payload.get("step_id"), field_name="step_id")
        if step_id < state.step_id:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "scheduler step_id regressed")
        return replace(
            state,
            step_id=step_id,
            snapshot_version=_snapshot_version_from(payload, state.snapshot_version),
        )

    if kind is StateMutationKind.SCHEDULER_BATCH_PLANNED:
        step_id = _require_nonneg_int(payload.get("step_id"), field_name="step_id")
        group_id = _require_nonempty_str(payload.get("group_id"), field_name="group_id")
        group_kind = _require_nonempty_str(payload.get("group_kind"), field_name="group_kind")
        selected = tuple(_require_str_list(payload, "selected_request_ids"))
        deferred = tuple(_require_str_list(payload, "deferred_request_ids"))
        plan_digest = _require_nonempty_str(payload.get("plan_digest"), field_name="plan_digest")
        budget_used = _require_nonneg_int(payload.get("budget_tokens_used"), field_name="budget_tokens_used")
        batch = StepBatchStateV1(
            step_id=step_id,
            group_id=group_id,
            group_kind=group_kind,
            selected_request_ids=selected,
            deferred_request_ids=deferred,
            plan_digest=plan_digest,
            budget_tokens_used=budget_used,
            rolled_back=False,
        )
        requests = dict(state.requests)
        waiting_list = list(state.queues.waiting)
        preempted_list = list(state.queues.preempted)
        active_list = list(state.queues.active)
        activated = payload.get("activated_requests")
        if activated is not None:
            if not isinstance(activated, Mapping):
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, "activated_requests must be a mapping")
            for rid, target_state in sorted(activated.items()):
                req = _require_req(requests, str(rid))
                target = _require_nonempty_str(target_state, field_name="target_state")
                if target not in VALID_REQUEST_STATES:
                    raise IllmError(ErrorCode.CAPTURE_CORRUPT, f"invalid activated target_state: {target}")
                if rid in waiting_list:
                    waiting_list.remove(rid)
                if rid in preempted_list:
                    preempted_list.remove(rid)
                if rid not in active_list:
                    active_list.append(rid)
                requests[rid] = replace(
                    req,
                    state=target,
                    waiting_steps=0,
                    is_recomputing=(target == "RECOMPUTING"),
                )
        queues = replace(
            state.queues,
            waiting=_sort_queue_by_enqueue(waiting_list, requests),
            preempted=_sort_queue_by_enqueue(preempted_list, requests),
            active=_sort_queue_by_enqueue(active_list, requests),
        )
        return replace(
            state,
            step_id=step_id,
            current_step_batch=batch,
            requests=requests,
            queues=queues,
            snapshot_version=_snapshot_version_from(payload, state.snapshot_version),
        )

    if kind is StateMutationKind.SCHEDULER_PLAN_ROLLED_BACK:
        rolled_batch: StepBatchStateV1 | None = state.current_step_batch
        if rolled_batch is not None:
            rolled_batch = replace(rolled_batch, rolled_back=True)
        return replace(
            state,
            current_step_batch=rolled_batch,
            snapshot_version=_snapshot_version_from(payload, state.snapshot_version),
        )

    if kind is StateMutationKind.STALE_PLAN_ROLLBACK_REQUEUED:
        waiting_ids = set(_require_str_list(payload, "waiting_ids")) if "waiting_ids" in payload else set()
        recomputing_ids = set(_require_str_list(payload, "recomputing_ids")) if "recomputing_ids" in payload else set()
        if "newly_acquired_ids" in payload:
            for rid in _require_str_list(payload, "newly_acquired_ids"):
                if rid not in recomputing_ids:
                    waiting_ids.add(rid)
        if waiting_ids & recomputing_ids:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "request cannot be both waiting and recomputing on rollback")
        requests = dict(state.requests)
        pages = _clone_pages(state.allocator.pages)
        waiting_list = list(state.queues.waiting)
        preempted_list = list(state.queues.preempted)
        active_list = list(state.queues.active)

        for rid in sorted(waiting_ids | recomputing_ids):
            req = _require_req(requests, rid)
            if rid in active_list:
                active_list.remove(rid)
            for pid in req.page_table:
                page = _require_page(pages, pid)
                new_leases = dict(page.request_leases)
                new_leases.pop(rid, None)
                new_owner = None if page.owner_request_id == rid else page.owner_request_id
                if page.cache_owner is None and not page.cache_indexed and not new_leases:
                    pages[pid] = _reclaim_page_to_free(page)
                else:
                    pages[pid] = replace(page, owner_request_id=new_owner, request_leases=new_leases)
            new_table_ver = req.table_version + (1 if req.page_table else 0)
            is_recomp = rid in recomputing_ids
            if is_recomp:
                if rid not in preempted_list:
                    preempted_list.append(rid)
                new_state = "PREEMPTED"
            else:
                if rid not in waiting_list:
                    waiting_list.append(rid)
                new_state = "WAITING"
            requests[rid] = replace(
                req,
                state=new_state,
                is_recomputing=False,
                kv_valid_tokens=0,
                committed_context_tokens=0,
                page_table=(),
                table_version=new_table_ver,
                shared_prefix_pages=0,
                request_lease_id=None,
                acquired_extent_ids=(),
            )

        extents = _recompute_extents_ownership(_clone_extents(state.prefix_index.extents), pages)
        requeued_batch: StepBatchStateV1 | None = (
            replace(state.current_step_batch, rolled_back=True) if state.current_step_batch is not None else None
        )
        queues = replace(
            state.queues,
            waiting=_sort_queue_by_enqueue(waiting_list, requests),
            preempted=_sort_queue_by_enqueue(preempted_list, requests),
            active=_sort_queue_by_enqueue(active_list, requests),
        )
        return replace(
            state,
            requests=requests,
            queues=queues,
            current_step_batch=requeued_batch,
            allocator=replace(state.allocator, pages=pages),
            prefix_index=replace(state.prefix_index, extents=extents),
            snapshot_version=_snapshot_version_from(payload, state.snapshot_version),
        )

    if kind is StateMutationKind.WAITING_STEPS_ADVANCED:
        requests = dict(state.requests)
        increments = payload.get("increments")
        if increments is not None:
            if not isinstance(increments, Mapping):
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, "increments must be a mapping")
            for rid, inc in increments.items():
                req = _require_req(requests, str(rid))
                inc_val = _require_nonneg_int(inc, field_name="waiting_steps increment")
                requests[str(rid)] = replace(req, waiting_steps=req.waiting_steps + inc_val)
        else:
            rids = _require_str_list(payload, "request_ids")
            for rid in rids:
                req = _require_req(requests, rid)
                requests[rid] = replace(req, waiting_steps=req.waiting_steps + 1)
        return replace(state, requests=requests)

    if kind is StateMutationKind.SCHEDULER_STEP_COMMITTED:
        step_id = _require_nonneg_int(payload.get("step_id"), field_name="step_id")
        next_step_id = _require_nonneg_int(payload.get("next_step_id", step_id + 1), field_name="next_step_id")
        return replace(
            state,
            step_id=next_step_id,
            current_step_batch=None,
            snapshot_version=_snapshot_version_from(payload, state.snapshot_version),
        )

    if kind is StateMutationKind.KV_PAGES_RESERVED:
        rid = _require_nonempty_str(payload.get("request_id"), field_name="request_id")
        _require_req(state.requests, rid)
        page_ids = _require_int_list(payload, "page_ids", allow_empty=False)
        expected_epochs = _require_int_list(payload, "expected_epochs") if "expected_epochs" in payload else None
        if expected_epochs is not None and len(expected_epochs) != len(page_ids):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "expected_epochs length disagrees with page_ids")
        pages = _clone_pages(state.allocator.pages)
        for idx, pid in enumerate(page_ids):
            page = _require_page(pages, pid)
            if page.state != "FREE" or page.owner_request_id is not None or page.request_leases or page.inflight_tickets:
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, "cannot reserve non-FREE page", {"page_id": pid})
            if expected_epochs is not None and page.allocation_epoch != expected_epochs[idx]:
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, "reserved page epoch mismatch", {"page_id": pid})
            pages[pid] = replace(page, state="RESERVED", owner_request_id=rid)
        return replace(state, allocator=replace(state.allocator, pages=pages))

    if kind is StateMutationKind.KV_PAGES_COMMITTED:
        rid = _require_nonempty_str(payload.get("request_id"), field_name="request_id")
        req = _require_req(state.requests, rid)
        page_ids = _require_int_list(payload, "page_ids")
        if "expected_table_version" in payload and payload["expected_table_version"] is not None:
            exp_tv = _require_nonneg_int(payload["expected_table_version"], field_name="expected_table_version")
            if req.table_version != exp_tv:
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, "stale table_version in KV_PAGES_COMMITTED")
        lease_id = _require_nonempty_str(payload.get("lease_id", f"priv:{rid}"), field_name="lease_id")
        pages = _clone_pages(state.allocator.pages)
        for pid in page_ids:
            page = _require_page(pages, pid)
            if page.state != "RESERVED" or page.owner_request_id != rid:
                raise IllmError(
                    ErrorCode.CAPTURE_CORRUPT,
                    "KV_PAGES_COMMITTED requires RESERVED page owned by request",
                    {"page_id": pid, "request_id": rid},
                )
            new_leases = dict(page.request_leases)
            new_leases[rid] = lease_id
            pages[pid] = replace(page, state="ALLOCATED", request_leases=new_leases)
        new_table = (*req.page_table, *page_ids)
        new_kv_valid = (
            _require_nonneg_int(payload["kv_valid_tokens"], field_name="kv_valid_tokens")
            if "kv_valid_tokens" in payload and payload["kv_valid_tokens"] is not None
            else req.kv_valid_tokens
        )
        new_tv = req.table_version + (1 if page_ids else 0)
        requests = {
            **state.requests,
            rid: replace(req, page_table=new_table, table_version=new_tv, kv_valid_tokens=new_kv_valid),
        }
        return replace(state, requests=requests, allocator=replace(state.allocator, pages=pages))

    if kind is StateMutationKind.KV_WRITE_ABORTED_SUFFIX_DETACH:
        rid = _require_nonempty_str(payload.get("request_id"), field_name="request_id")
        req = _require_req(state.requests, rid)
        page_ids = _require_int_list(payload, "page_ids", allow_empty=False)
        suffix_len = len(page_ids)
        if len(req.page_table) - suffix_len < req.shared_prefix_pages:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "cannot detach shared prefix pages as private suffix")
        if list(req.page_table[len(req.page_table) - suffix_len :]) != page_ids:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "aborted suffix page_ids disagree with request.page_table")
        pages = _clone_pages(state.allocator.pages)
        for pid in page_ids:
            page = _require_page(pages, pid)
            if page.state != "ALLOCATED" or page.cache_indexed or page.cache_owner is not None:
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, "aborted suffix page is shared or not ALLOCATED")
            pages[pid] = PageControlStateV1(
                page_id=pid,
                state="PENDING_FREE",
                allocation_epoch=page.allocation_epoch,
                owner_request_id=None,
                request_leases={},
                inflight_tickets={},
                cache_indexed=False,
                cache_owner=None,
            )
        new_req = replace(
            req,
            page_table=req.page_table[: len(req.page_table) - suffix_len],
            table_version=req.table_version + 1,
        )
        return replace(
            state,
            requests={**state.requests, rid: new_req},
            allocator=replace(state.allocator, pages=pages),
        )

    if kind is StateMutationKind.KV_PAGES_DETACHED_PENDING_FREE:
        rid = _require_nonempty_str(payload.get("request_id"), field_name="request_id")
        req = _require_req(state.requests, rid)
        page_ids = _require_int_list(payload, "page_ids")
        clear_table = _require_bool(payload.get("clear_page_table", True), field_name="clear_page_table")
        pages = _clone_pages(state.allocator.pages)
        table_pages = req.page_table if clear_table else tuple(page_ids)
        for pid in table_pages:
            page = _require_page(pages, pid)
            new_leases = dict(page.request_leases)
            new_leases.pop(rid, None)
            new_owner = None if page.owner_request_id == rid else page.owner_request_id
            pages[pid] = replace(page, owner_request_id=new_owner, request_leases=new_leases)
        for pid in page_ids:
            page = _require_page(pages, pid)
            if page.cache_owner is not None or page.cache_indexed or page.request_leases:
                raise IllmError(
                    ErrorCode.CAPTURE_CORRUPT,
                    "cannot move cached or leased page to PENDING_FREE",
                    {"page_id": pid},
                )
            pages[pid] = PageControlStateV1(
                page_id=pid,
                state="PENDING_FREE",
                allocation_epoch=page.allocation_epoch,
                owner_request_id=None,
                request_leases={},
                inflight_tickets={},
                cache_indexed=False,
                cache_owner=None,
            )
        if clear_table:
            new_kv_valid = (
                _require_nonneg_int(payload["kv_valid_tokens"], field_name="kv_valid_tokens")
                if "kv_valid_tokens" in payload and payload["kv_valid_tokens"] is not None
                else 0
            )
            new_req = replace(
                req,
                page_table=(),
                table_version=req.table_version + (1 if req.page_table else 0),
                shared_prefix_pages=0,
                request_lease_id=None,
                acquired_extent_ids=(),
                kv_valid_tokens=new_kv_valid,
            )
        else:
            remaining_table = tuple(p for p in req.page_table if p not in set(page_ids))
            new_req = replace(
                req,
                page_table=remaining_table,
                table_version=req.table_version + (1 if len(remaining_table) != len(req.page_table) else 0),
            )
        extents = _recompute_extents_ownership(_clone_extents(state.prefix_index.extents), pages)
        return replace(
            state,
            requests={**state.requests, rid: new_req},
            allocator=replace(state.allocator, pages=pages),
            prefix_index=replace(state.prefix_index, extents=extents),
        )

    if kind is StateMutationKind.KV_PAGES_RECLAIMED:
        page_ids = _require_int_list(payload, "page_ids")
        new_epochs = _require_int_list(payload, "new_epochs") if "new_epochs" in payload else None
        if new_epochs is not None and len(new_epochs) != len(page_ids):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "new_epochs length disagrees with page_ids")
        pages = _clone_pages(state.allocator.pages)
        for idx, pid in enumerate(page_ids):
            page = _require_page(pages, pid)
            if page.state != "PENDING_FREE":
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, "KV_PAGES_RECLAIMED requires PENDING_FREE", {"page_id": pid})
            pages[pid] = _reclaim_page_to_free(page, new_epoch=None if new_epochs is None else new_epochs[idx])
        return replace(state, allocator=replace(state.allocator, pages=pages))

    if kind is StateMutationKind.CHUNK_COMMITTED:
        rid = _require_nonempty_str(payload.get("request_id"), field_name="request_id")
        req = _require_req(state.requests, rid)
        row_type = _require_nonempty_str(payload.get("row_type"), field_name="row_type")
        if row_type not in {"prefill", "recompute"}:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, f"invalid chunk row_type: {row_type}")
        start_tok = _require_nonneg_int(payload.get("start_token"), field_name="start_token")
        end_tok = _require_nonneg_int(payload.get("end_token"), field_name="end_token")
        _require_nonneg_int(payload.get("committed_tokens"), field_name="committed_tokens")
        is_final = _require_bool(payload.get("is_final_chunk"), field_name="is_final_chunk")
        if end_tok <= start_tok:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "CHUNK_COMMITTED end_token must exceed start_token")
        kv_valid = _require_nonneg_int(payload.get("kv_valid_tokens", end_tok), field_name="kv_valid_tokens")
        new_state = payload.get("state_after", req.state)
        if not isinstance(new_state, str) or new_state not in VALID_REQUEST_STATES:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "invalid state_after in CHUNK_COMMITTED")
        new_req = replace(
            req,
            state=new_state,
            committed_context_tokens=end_tok,
            kv_valid_tokens=kv_valid,
            waiting_steps=0,
            prefill_chunks_committed=req.prefill_chunks_committed + (1 if row_type == "prefill" else 0),
            recompute_chunks_committed=req.recompute_chunks_committed + (1 if row_type == "recompute" else 0),
            is_recomputing=(False if (is_final and row_type == "recompute" and new_state != "RECOMPUTING") else req.is_recomputing),
        )
        return replace(state, requests={**state.requests, rid: new_req})

    if kind is StateMutationKind.CHUNK_ABORTED:
        rid = _require_nonempty_str(payload.get("request_id"), field_name="request_id")
        _require_req(state.requests, rid)
        _require_nonempty_str(payload.get("row_type"), field_name="row_type")
        _require_nonneg_int(payload.get("start_token"), field_name="start_token")
        _require_nonneg_int(payload.get("end_token"), field_name="end_token")
        _require_nonneg_int(payload.get("aborted_tokens"), field_name="aborted_tokens")
        _require_nonempty_str(payload.get("reason"), field_name="reason")
        return state

    if kind is StateMutationKind.PREFIX_LOOKUP_RECORDED:
        rid = _require_nonempty_str(payload.get("request_id"), field_name="request_id")
        req = _require_req(state.requests, rid)
        matched = _require_nonneg_int(payload.get("matched_prefix_tokens"), field_name="matched_prefix_tokens")
        reused = _require_nonneg_int(payload.get("reused_prefix_tokens"), field_name="reused_prefix_tokens")
        forced = _require_nonneg_int(payload.get("forced_recompute_tokens"), field_name="forced_recompute_tokens")
        if reused > matched:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "reused_prefix_tokens cannot exceed matched_prefix_tokens")
        is_recompute = _require_bool(payload.get("is_recompute", False), field_name="is_recompute")
        if is_recompute:
            return state
        new_req = replace(
            req,
            matched_prefix_tokens=matched,
            reused_prefix_tokens=reused,
            forced_recompute_tokens=forced,
        )
        return replace(state, requests={**state.requests, rid: new_req})

    if kind is StateMutationKind.PREFIX_EXTENT_INSERTED:
        if state.prefix_index.mode != "radix":
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "PREFIX_EXTENT_INSERTED requires radix mode")
        eid = _require_nonempty_str(payload.get("extent_id"), field_name="extent_id")
        if eid in state.prefix_index.extents:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "duplicate extent_id in PREFIX_EXTENT_INSERTED")
        if "expected_index_version" in payload and payload["expected_index_version"] is not None:
            exp_ver = _require_nonneg_int(payload["expected_index_version"], field_name="expected_index_version")
            if state.prefix_index.index_version != exp_ver:
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, "index_version mismatch in PREFIX_EXTENT_INSERTED")
        opaque_path_id = _require_nonempty_str(payload.get("opaque_path_id"), field_name="opaque_path_id")
        parent_eid = _require_opt_str(payload.get("parent_extent_id"), field_name="parent_extent_id")
        edge_digest = _require_nonempty_str(payload.get("edge_key_digest"), field_name="edge_key_digest")
        token_count = _require_nonneg_int(payload.get("token_count"), field_name="token_count")
        ext_page_ids = tuple(_require_int_list(payload, "page_ids", allow_empty=False))
        namespace = _require_nonempty_str(payload.get("opaque_namespace"), field_name="opaque_namespace")
        lru_seq = _require_nonneg_int(payload.get("lru_seq"), field_name="lru_seq")
        ver_after = _require_nonneg_int(payload.get("index_version_after"), field_name="index_version_after")
        is_leaf = _require_bool(payload.get("is_leaf", True), field_name="is_leaf")
        pages = _clone_pages(state.allocator.pages)
        cache_owner = f"extent:{eid}"
        for pid in ext_page_ids:
            page = _require_page(pages, pid)
            if page.state != "ALLOCATED" or page.cache_indexed or page.cache_owner is not None:
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, "cannot index page already cached or non-ALLOCATED")
            pages[pid] = replace(page, owner_request_id=None, cache_indexed=True, cache_owner=cache_owner)
        extents = _clone_extents(state.prefix_index.extents)
        if parent_eid is not None:
            parent_ext = extents.get(parent_eid)
            if parent_ext is None:
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, "parent_extent_id not found in PREFIX_EXTENT_INSERTED")
            extents[parent_eid] = replace(parent_ext, is_leaf=False)
        ownership = derive_extent_ownership(eid, ext_page_ids, pages)
        extents[eid] = PrefixExtentControlStateV1(
            extent_id=eid,
            opaque_path_id=opaque_path_id,
            parent_extent_id=parent_eid,
            edge_key_digest=edge_digest,
            token_count=token_count,
            page_ids=ext_page_ids,
            opaque_namespace=namespace,
            lru_seq=lru_seq,
            is_leaf=is_leaf,
            ownership=ownership,
        )
        return replace(
            state,
            allocator=replace(state.allocator, pages=pages),
            prefix_index=PrefixIndexControlStateV1(mode="radix", index_version=ver_after, extents=extents),
        )

    if kind is StateMutationKind.PREFIX_NODE_SPLIT:
        if state.prefix_index.mode != "radix":
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "PREFIX_NODE_SPLIT requires radix mode")
        parent_eid = _require_nonempty_str(payload.get("parent_extent_id"), field_name="parent_extent_id")
        new_eid = _require_nonempty_str(payload.get("new_extent_id"), field_name="new_extent_id")
        new_path_id = _require_nonempty_str(payload.get("new_opaque_path_id"), field_name="new_opaque_path_id")
        split_offset = _require_nonneg_int(payload.get("split_page_offset"), field_name="split_page_offset")
        prefix_digest = _require_nonempty_str(payload.get("prefix_edge_key_digest"), field_name="prefix_edge_key_digest")
        suffix_digest = _require_nonempty_str(payload.get("suffix_edge_key_digest"), field_name="suffix_edge_key_digest")
        child_ids = _require_str_list(payload, "child_extent_ids")
        ver_after = _require_nonneg_int(payload.get("index_version_after"), field_name="index_version_after")

        extents = _clone_extents(state.prefix_index.extents)
        parent_ext = extents.get(parent_eid)
        if parent_ext is None:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "PREFIX_NODE_SPLIT parent_extent_id missing")
        if new_eid in extents:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "PREFIX_NODE_SPLIT new_extent_id already exists")
        if not 1 <= split_offset < len(parent_ext.page_ids):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "PREFIX_NODE_SPLIT split_page_offset out of range")
        page_size = (
            _require_nonneg_int(payload["page_size_tokens"], field_name="page_size_tokens")
            if "page_size_tokens" in payload and payload["page_size_tokens"] is not None
            else (state.page_size_tokens or (parent_ext.token_count // len(parent_ext.page_ids)))
        )
        prefix_pages = parent_ext.page_ids[:split_offset]
        suffix_pages = parent_ext.page_ids[split_offset:]
        pages = _clone_pages(state.allocator.pages)
        suffix_owner = f"extent:{new_eid}"
        for pid in suffix_pages:
            page = _require_page(pages, pid)
            pages[pid] = replace(page, cache_owner=suffix_owner, cache_indexed=True)
        extents[parent_eid] = replace(
            parent_ext,
            page_ids=prefix_pages,
            token_count=len(prefix_pages) * page_size,
            edge_key_digest=prefix_digest,
            is_leaf=False,
        )
        for cid in child_ids:
            child_ext = extents.get(cid)
            if child_ext is None:
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, "PREFIX_NODE_SPLIT child_extent_id missing")
            extents[cid] = replace(child_ext, parent_extent_id=new_eid)
        extents[new_eid] = PrefixExtentControlStateV1(
            extent_id=new_eid,
            opaque_path_id=new_path_id,
            parent_extent_id=parent_eid,
            edge_key_digest=suffix_digest,
            token_count=len(suffix_pages) * page_size,
            page_ids=suffix_pages,
            opaque_namespace=parent_ext.opaque_namespace,
            lru_seq=parent_ext.lru_seq,
            is_leaf=(len(child_ids) == 0),
            ownership=derive_extent_ownership(new_eid, suffix_pages, pages),
        )
        extents = _recompute_extents_ownership(extents, pages)
        return replace(
            state,
            allocator=replace(state.allocator, pages=pages),
            prefix_index=PrefixIndexControlStateV1(mode="radix", index_version=ver_after, extents=extents),
        )

    if kind is StateMutationKind.PREFIX_LEASE_ACQUIRED:
        rid = _require_nonempty_str(payload.get("request_id"), field_name="request_id")
        req = _require_req(state.requests, rid)
        lease_id = _require_nonempty_str(payload.get("request_lease_id"), field_name="request_lease_id")
        lease_extent_ids = tuple(_require_str_list(payload, "extent_ids", allow_empty=False))
        lease_page_ids = tuple(_require_int_list(payload, "page_ids", allow_empty=False))
        pages = _clone_pages(state.allocator.pages)
        for pid in lease_page_ids:
            page = _require_page(pages, pid)
            if page.state != "ALLOCATED" or not page.cache_indexed:
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, "PREFIX_LEASE_ACQUIRED requires ALLOCATED cached page")
            new_leases = dict(page.request_leases)
            new_leases[rid] = lease_id
            pages[pid] = replace(page, request_leases=new_leases)
        extents = _clone_extents(state.prefix_index.extents)
        lru_seqs = payload.get("lru_seqs")
        if lru_seqs is not None:
            if not isinstance(lru_seqs, Mapping):
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, "lru_seqs must be a mapping")
            for eid, seq_val in lru_seqs.items():
                if str(eid) not in extents:
                    raise IllmError(ErrorCode.CAPTURE_CORRUPT, "lru_seqs references unknown extent_id")
                extents[str(eid)] = replace(
                    extents[str(eid)],
                    lru_seq=_require_nonneg_int(seq_val, field_name="lru_seq"),
                )
        elif "lru_seq" in payload and payload["lru_seq"] is not None:
            seq_val = _require_nonneg_int(payload["lru_seq"], field_name="lru_seq")
            for eid in lease_extent_ids:
                if eid in extents:
                    extents[eid] = replace(extents[eid], lru_seq=seq_val)
        extents = _recompute_extents_ownership(extents, pages)
        ver_after = (
            _require_nonneg_int(payload["index_version_after"], field_name="index_version_after")
            if "index_version_after" in payload and payload["index_version_after"] is not None
            else state.prefix_index.index_version
        )
        attach = _require_bool(payload.get("attach_to_page_table", True), field_name="attach_to_page_table")
        if attach:
            new_table = (*lease_page_ids, *(p for p in req.page_table if p not in set(lease_page_ids)))
            new_kv = _require_nonneg_int(
                payload.get("kv_valid_tokens", req.kv_valid_tokens), field_name="kv_valid_tokens"
            )
            new_ctx = _require_nonneg_int(
                payload.get("committed_context_tokens", req.committed_context_tokens),
                field_name="committed_context_tokens",
            )
            new_req = replace(
                req,
                page_table=new_table,
                table_version=req.table_version + 1,
                shared_prefix_pages=len(lease_page_ids),
                request_lease_id=lease_id,
                acquired_extent_ids=lease_extent_ids,
                kv_valid_tokens=new_kv,
                committed_context_tokens=new_ctx,
            )
        else:
            new_req = replace(req, request_lease_id=lease_id, acquired_extent_ids=lease_extent_ids)
        return replace(
            state,
            requests={**state.requests, rid: new_req},
            allocator=replace(state.allocator, pages=pages),
            prefix_index=replace(state.prefix_index, index_version=ver_after, extents=extents),
        )

    if kind is StateMutationKind.PREFIX_LEASE_RELEASED:
        rid = _require_nonempty_str(payload.get("request_id"), field_name="request_id")
        req = _require_req(state.requests, rid)
        page_ids = _require_int_list(payload, "page_ids", allow_empty=False)
        pages = _clone_pages(state.allocator.pages)
        for pid in page_ids:
            page = _require_page(pages, pid)
            new_leases = dict(page.request_leases)
            new_leases.pop(rid, None)
            pages[pid] = replace(page, request_leases=new_leases)
        extents = _recompute_extents_ownership(_clone_extents(state.prefix_index.extents), pages)
        released_set = set(page_ids)
        remaining_table = tuple(p for p in req.page_table if p not in released_set)
        new_shared = max(0, req.shared_prefix_pages - len(released_set)) if len(remaining_table) < len(req.page_table) else req.shared_prefix_pages
        new_req = replace(
            req,
            page_table=remaining_table,
            table_version=req.table_version + (1 if len(remaining_table) != len(req.page_table) else 0),
            shared_prefix_pages=new_shared,
            request_lease_id=None if new_shared == 0 else req.request_lease_id,
            acquired_extent_ids=() if new_shared == 0 else req.acquired_extent_ids,
        )
        return replace(
            state,
            requests={**state.requests, rid: new_req},
            allocator=replace(state.allocator, pages=pages),
            prefix_index=replace(state.prefix_index, extents=extents),
        )

    if kind is StateMutationKind.PREFIX_INFLIGHT_STARTED:
        ticket_id = _require_nonempty_str(payload.get("ticket_id"), field_name="ticket_id")
        access_kind = _require_nonempty_str(payload.get("access_kind"), field_name="access_kind")
        if access_kind not in VALID_ACCESS_KINDS:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, f"invalid access_kind: {access_kind}")
        page_ids = _require_int_list(payload, "page_ids", allow_empty=False)
        pages = _clone_pages(state.allocator.pages)
        for pid in page_ids:
            page = _require_page(pages, pid)
            if page.state != "ALLOCATED":
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, "inflight access requires ALLOCATED page", {"page_id": pid})
            new_tickets = dict(page.inflight_tickets)
            new_tickets[ticket_id] = access_kind
            pages[pid] = replace(page, inflight_tickets=new_tickets)
        extents = _recompute_extents_ownership(_clone_extents(state.prefix_index.extents), pages)
        return replace(
            state,
            allocator=replace(state.allocator, pages=pages),
            prefix_index=replace(state.prefix_index, extents=extents),
        )

    if kind is StateMutationKind.PREFIX_INFLIGHT_FINISHED:
        ticket_id = _require_nonempty_str(payload.get("ticket_id"), field_name="ticket_id")
        page_ids = _require_int_list(payload, "page_ids", allow_empty=False)
        pages = _clone_pages(state.allocator.pages)
        for pid in page_ids:
            page = _require_page(pages, pid)
            new_tickets = dict(page.inflight_tickets)
            new_tickets.pop(ticket_id, None)
            pages[pid] = replace(page, inflight_tickets=new_tickets)
        extents = _recompute_extents_ownership(_clone_extents(state.prefix_index.extents), pages)
        return replace(
            state,
            allocator=replace(state.allocator, pages=pages),
            prefix_index=replace(state.prefix_index, extents=extents),
        )

    if kind is StateMutationKind.PREFIX_INDEX_ENTRY_REMOVED:
        eid = _require_nonempty_str(payload.get("extent_id"), field_name="extent_id")
        ver_after = _require_nonneg_int(payload.get("index_version_after"), field_name="index_version_after")
        extents = _clone_extents(state.prefix_index.extents)
        removed = extents.pop(eid, None)
        if removed is None:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "PREFIX_INDEX_ENTRY_REMOVED unknown extent_id", {"extent_id": eid})
        if not removed.is_leaf:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "cannot evict non-leaf extent", {"extent_id": eid})
        if removed.ownership.request_lease_count > 0 or removed.ownership.inflight_reader_writer_count > 0:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "cannot evict extent with active leases or inflight tickets")
        if removed.parent_extent_id is not None and removed.parent_extent_id in extents:
            has_other_child = any(ext.parent_extent_id == removed.parent_extent_id for ext in extents.values())
            if not has_other_child:
                extents[removed.parent_extent_id] = replace(extents[removed.parent_extent_id], is_leaf=True)
        pages = _clone_pages(state.allocator.pages)
        clear_indexed = _require_bool(payload.get("clear_cache_indexed", True), field_name="clear_cache_indexed")
        if clear_indexed:
            for pid in removed.page_ids:
                page = _require_page(pages, pid)
                pages[pid] = replace(page, cache_indexed=False)
        extents = _recompute_extents_ownership(extents, pages)
        return replace(
            state,
            allocator=replace(state.allocator, pages=pages),
            prefix_index=PrefixIndexControlStateV1(
                mode=state.prefix_index.mode, index_version=ver_after, extents=extents
            ),
        )

    if kind is StateMutationKind.PREFIX_CACHE_OWNER_CLEARED:
        page_ids = _require_int_list(payload, "page_ids", allow_empty=False)
        pages = _clone_pages(state.allocator.pages)
        for pid in page_ids:
            page = _require_page(pages, pid)
            pages[pid] = replace(page, cache_indexed=False, cache_owner=None)
        extents = _recompute_extents_ownership(_clone_extents(state.prefix_index.extents), pages)
        return replace(
            state,
            allocator=replace(state.allocator, pages=pages),
            prefix_index=replace(state.prefix_index, extents=extents),
        )

    if kind is StateMutationKind.PREFIX_PAGE_EVICTED:
        page_ids = _require_int_list(payload, "page_ids", allow_empty=False)
        new_epochs = _require_int_list(payload, "new_epochs") if "new_epochs" in payload else None
        if new_epochs is not None and len(new_epochs) != len(page_ids):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "new_epochs length disagrees with page_ids")
        pages = _clone_pages(state.allocator.pages)
        for idx, pid in enumerate(page_ids):
            page = _require_page(pages, pid)
            if page.request_leases or page.inflight_tickets:
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, "evicted page still holds lease or inflight ticket")
            pages[pid] = _reclaim_page_to_free(page, new_epoch=None if new_epochs is None else new_epochs[idx])
        return replace(
            state,
            allocator=replace(state.allocator, pages=pages),
            snapshot_version=_snapshot_version_from(payload, state.snapshot_version),
        )

    if kind is StateMutationKind.PREFIX_CACHE_DRAINED:
        evicted_extents = _require_str_list(payload, "evicted_extent_ids")
        evicted_pages = _require_int_list(payload, "evicted_page_ids")
        ver_after = _require_nonneg_int(payload.get("index_version_after"), field_name="index_version_after")
        new_epochs = _require_int_list(payload, "new_epochs") if "new_epochs" in payload else None
        if new_epochs is not None and len(new_epochs) != len(evicted_pages):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "new_epochs length disagrees with evicted_page_ids")
        extents = _clone_extents(state.prefix_index.extents)
        for eid in evicted_extents:
            extents.pop(eid, None)
        pages = _clone_pages(state.allocator.pages)
        for idx, pid in enumerate(evicted_pages):
            page = _require_page(pages, pid)
            if page.request_leases or page.inflight_tickets:
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, "drain page still holds lease or inflight ticket")
            pages[pid] = _reclaim_page_to_free(page, new_epoch=None if new_epochs is None else new_epochs[idx])
        extents = _recompute_extents_ownership(extents, pages)
        return replace(
            state,
            allocator=replace(state.allocator, pages=pages),
            prefix_index=PrefixIndexControlStateV1(
                mode=state.prefix_index.mode, index_version=ver_after, extents=extents
            ),
            snapshot_version=_snapshot_version_from(payload, state.snapshot_version),
        )

    if kind is StateMutationKind.REQUEST_PREEMPT_PENDING:
        rid = _require_nonempty_str(payload.get("request_id"), field_name="request_id")
        req = _require_req(state.requests, rid)
        return replace(
            state,
            requests={**state.requests, rid: replace(req, state="PREEMPT_PENDING")},
            snapshot_version=_snapshot_version_from(payload, state.snapshot_version),
        )

    if kind is StateMutationKind.REQUEST_PREEMPTED:
        rid = _require_nonempty_str(payload.get("request_id"), field_name="request_id")
        req = _require_req(state.requests, rid)
        detached_pids = _require_int_list(payload, "detached_page_ids")
        new_epochs = _require_int_list(payload, "new_epochs") if "new_epochs" in payload else None
        if new_epochs is not None and len(new_epochs) != len(detached_pids):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "new_epochs length disagrees with detached_page_ids")
        pages = _clone_pages(state.allocator.pages)
        reclaim_map = {pid: (None if new_epochs is None else new_epochs[idx]) for idx, pid in enumerate(detached_pids)}
        for pid in req.page_table:
            page = _require_page(pages, pid)
            new_leases = dict(page.request_leases)
            new_leases.pop(rid, None)
            new_owner = None if page.owner_request_id == rid else page.owner_request_id
            updated = replace(page, owner_request_id=new_owner, request_leases=new_leases)
            if pid in reclaim_map:
                if updated.cache_owner is None and not updated.cache_indexed and not updated.request_leases:
                    pages[pid] = _reclaim_page_to_free(updated, new_epoch=reclaim_map[pid])
                else:
                    pages[pid] = updated
            else:
                pages[pid] = updated
        extents = _recompute_extents_ownership(_clone_extents(state.prefix_index.extents), pages)
        new_req = replace(
            req,
            state="PREEMPTED",
            preemption_count=_require_nonneg_int(
                payload.get("preemption_count", req.preemption_count + 1), field_name="preemption_count"
            ),
            request_generation=_require_nonneg_int(
                payload.get("request_generation", req.request_generation + 1), field_name="request_generation"
            ),
            kv_valid_tokens=0,
            committed_context_tokens=0,
            prefill_chunks_committed=0,
            steps_since_last_resume=0,
            base_next_logits_digest=None,
            waiting_steps=0,
            is_recomputing=False,
            request_lease_id=None,
            acquired_extent_ids=(),
            page_table=(),
            shared_prefix_pages=0,
            table_version=req.table_version + (1 if req.page_table else 0),
        )
        requests = {**state.requests, rid: new_req}
        next_active_tuple = tuple(r for r in state.queues.active if r != rid)
        next_preempted_tuple = _sort_queue_by_enqueue((*state.queues.preempted, rid), requests)
        queues = replace(state.queues, active=next_active_tuple, preempted=next_preempted_tuple)
        return replace(
            state,
            requests=requests,
            queues=queues,
            allocator=replace(state.allocator, pages=pages),
            prefix_index=replace(state.prefix_index, extents=extents),
            snapshot_version=_snapshot_version_from(payload, state.snapshot_version),
        )

    if kind is StateMutationKind.REQUEST_RESUME_STARTED:
        rid = _require_nonempty_str(payload.get("request_id"), field_name="request_id")
        req = _require_req(state.requests, rid)
        new_req = replace(req, state="RECOMPUTING", is_recomputing=True, waiting_steps=0)
        requests = {**state.requests, rid: new_req}
        next_preempted = tuple(r for r in state.queues.preempted if r != rid)
        next_active = _sort_queue_by_enqueue((*state.queues.active, rid), requests)
        queues = replace(state.queues, preempted=next_preempted, active=next_active)
        return replace(
            state,
            requests=requests,
            queues=queues,
            snapshot_version=_snapshot_version_from(payload, state.snapshot_version),
        )

    if kind is StateMutationKind.REQUEST_RESUMED:
        rid = _require_nonempty_str(payload.get("request_id"), field_name="request_id")
        req = _require_req(state.requests, rid)
        logits_digest = _require_digest(payload.get("base_next_logits_digest"), field_name="base_next_logits_digest")
        new_req = replace(
            req,
            state="DECODING",
            is_recomputing=False,
            steps_since_last_resume=0,
            base_next_logits_digest=logits_digest,
            kv_valid_tokens=_require_nonneg_int(
                payload.get("kv_valid_tokens", req.kv_valid_tokens), field_name="kv_valid_tokens"
            ),
            committed_context_tokens=_require_nonneg_int(
                payload.get("committed_context_tokens", req.committed_context_tokens),
                field_name="committed_context_tokens",
            ),
            recompute_chunks_committed=_require_nonneg_int(
                payload.get("recompute_chunks_committed", req.recompute_chunks_committed),
                field_name="recompute_chunks_committed",
            ),
        )
        return replace(state, requests={**state.requests, rid: new_req})

    if kind is StateMutationKind.REQUEST_TOKEN_COMMITTED:
        rid = _require_nonempty_str(payload.get("request_id"), field_name="request_id")
        req = _require_req(state.requests, rid)
        if "query_tokens_count" in payload and payload["query_tokens_count"] is not None:
            _require_nonneg_int(payload["query_tokens_count"], field_name="query_tokens_count")
        output_tokens = _require_nonneg_int(payload.get("output_tokens"), field_name="output_tokens")
        next_out_pos = _require_nonneg_int(payload.get("next_output_position"), field_name="next_output_position")
        rng_draws = _require_nonneg_int(payload.get("rng_draws_consumed"), field_name="rng_draws_consumed")
        draw_digest = _require_digest(
            payload.get("committed_draw_addresses_digest"), field_name="committed_draw_addresses_digest"
        )
        kv_valid = _require_nonneg_int(payload.get("kv_valid_tokens"), field_name="kv_valid_tokens")
        committed_ctx = _require_nonneg_int(
            payload.get("committed_context_tokens", req.committed_context_tokens),
            field_name="committed_context_tokens",
        )
        prefill_chunks = _require_nonneg_int(
            payload.get("prefill_chunks_committed", req.prefill_chunks_committed),
            field_name="prefill_chunks_committed",
        )
        new_req = replace(
            req,
            state="DECODING",
            output_tokens=output_tokens,
            next_output_position=next_out_pos,
            rng_draws_consumed=rng_draws,
            committed_draw_addresses_digest=draw_digest,
            kv_valid_tokens=kv_valid,
            committed_context_tokens=committed_ctx,
            prefill_chunks_committed=prefill_chunks,
            steps_since_last_resume=req.steps_since_last_resume + 1,
            base_next_logits_digest=None,
        )
        return replace(state, requests={**state.requests, rid: new_req})

    if kind is StateMutationKind.REQUEST_CANCEL_REQUESTED:
        rid = _require_nonempty_str(payload.get("request_id"), field_name="request_id")
        req = _require_req(state.requests, rid)
        cid = _require_nonempty_str(payload.get("cancellation_id"), field_name="cancellation_id")
        if req.terminal_outcome is None:
            req = replace(req, state="CANCEL_PENDING", cancellation_id=cid, terminal_outcome="CANCELLED")
        return replace(
            state,
            requests={**state.requests, rid: req},
            snapshot_version=_snapshot_version_from(payload, state.snapshot_version),
        )

    if kind is StateMutationKind.REQUEST_RESOURCE_EXHAUSTED:
        rid = _require_nonempty_str(payload.get("request_id"), field_name="request_id")
        req = _require_req(state.requests, rid)
        err_code = _require_nonempty_str(payload.get("error_code", ErrorCode.RESOURCE_EXHAUSTED.value), field_name="error_code")
        new_req = replace(req, terminal_outcome="FAILED", error_code=err_code)
        return replace(
            state,
            requests={**state.requests, rid: new_req},
            snapshot_version=_snapshot_version_from(payload, state.snapshot_version),
        )

    if kind is StateMutationKind.REQUEST_TERMINAL_DECIDED:
        rid = _require_nonempty_str(payload.get("request_id"), field_name="request_id")
        req = _require_req(state.requests, rid)
        outcome = _require_nonempty_str(payload.get("terminal_outcome"), field_name="terminal_outcome")
        if outcome not in VALID_TERMINAL_OUTCOMES:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, f"invalid terminal_outcome: {outcome}")
        new_req = replace(
            req,
            terminal_outcome=outcome,
            finish_reason=_require_opt_str(payload.get("finish_reason", req.finish_reason), field_name="finish_reason"),
            error_code=_require_opt_str(payload.get("error_code", req.error_code), field_name="error_code"),
            cancellation_id=_require_opt_str(
                payload.get("cancellation_id", req.cancellation_id), field_name="cancellation_id"
            ),
        )
        return replace(state, requests={**state.requests, rid: new_req})

    if kind is StateMutationKind.REQUEST_TERMINAL_READY:
        rid = _require_nonempty_str(payload.get("request_id"), field_name="request_id")
        req = _require_req(state.requests, rid)
        outcome = _require_nonempty_str(payload.get("terminal_outcome"), field_name="terminal_outcome")
        if outcome not in VALID_TERMINAL_OUTCOMES:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, f"invalid terminal_outcome: {outcome}")
        new_req = replace(
            req,
            state=outcome,
            terminal_outcome=outcome,
            finish_reason=_require_opt_str(payload.get("finish_reason", req.finish_reason), field_name="finish_reason"),
            error_code=_require_opt_str(payload.get("error_code", req.error_code), field_name="error_code"),
            cancellation_id=_require_opt_str(
                payload.get("cancellation_id", req.cancellation_id), field_name="cancellation_id"
            ),
            is_recomputing=False,
            base_next_logits_digest=None,
        )
        requests = {**state.requests, rid: new_req}
        term_waiting = tuple(r for r in state.queues.waiting if r != rid)
        term_preempted = tuple(r for r in state.queues.preempted if r != rid)
        term_active = tuple(r for r in state.queues.active if r != rid)
        term_completed = tuple(sorted({*state.queues.completed, rid}))
        queues = RequestQueuesV1(
            waiting=term_waiting,
            preempted=term_preempted,
            active=term_active,
            completed=term_completed,
        )
        return replace(
            state,
            requests=requests,
            queues=queues,
            snapshot_version=_snapshot_version_from(payload, state.snapshot_version),
        )

    raise IllmError(
        ErrorCode.UNSUPPORTED_SCHEMA,
        "unsupported StateMutationKind in apply_state_delta",
        {"mutation_kind": str(kind)},
    )


def apply_state_delta(state: EngineControlStateV1, delta: StateDeltaV1) -> EngineControlStateV1:
    """Pure, deterministic state transition for one StateDeltaV1."""
    if not isinstance(state, EngineControlStateV1):
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "state must be EngineControlStateV1")
    if not isinstance(delta, StateDeltaV1):
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "delta must be StateDeltaV1")
    next_state = _apply_state_delta_inner(state, delta)
    validate_control_state_invariants(next_state)
    return next_state
