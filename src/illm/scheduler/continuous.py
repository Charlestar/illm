"""Pure, deterministic, side-effect-free V0.3 continuous batching scheduler.

This module must remain torch-free and independent of wall-clock queries, live
device memory inspection, and outer capture/observability/cli layers.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Literal

from illm.canonical import sha256_json
from illm.domain.errors import ErrorCode, IllmError
from illm.scheduler.preemption import (
    PREEMPTION_POLICY_VERSION,
    PreemptionIntentV1,
    PreemptionPolicy,
    PreemptionSelectionResult,
    SUPPORTED_PREEMPTION_MODES,
    SUPPORTED_VICTIM_POLICIES,
    VictimCandidate,
)


SUPPORTED_POLICIES = ("fcfs_aging_v1", "fcfs_v1")
SUPPORTED_PREFILL_MODES = ("full", "chunked")
SUPPORTED_DECODE_RESERVATION_POLICIES = ("one_token_per_eligible_decode_v1",)
SUPPORTED_PREFIX_INDEX_MODES = ("none", "radix")
SUPPORTED_PREFIX_TIEBREAK_POLICIES = ("off", "prefix_tiebreak_v1")
SUPPORTED_PREFIX_EVICTION_POLICIES = ("none", "lru_leaf_v1")


class DecisionReasonV1(str, Enum):
    SELECTED_DECODE_PROTECTION = "SELECTED_DECODE_PROTECTION"
    SELECTED_FCFS = "SELECTED_FCFS"
    SELECTED_AGING = "SELECTED_AGING"
    SELECTED_RECOMPUTE = "SELECTED_RECOMPUTE"
    SELECTED_RECOMPUTE_AGING = "SELECTED_RECOMPUTE_AGING"
    SELECTED_PREFILL_CHUNK = "SELECTED_PREFILL_CHUNK"
    SELECTED_PREFILL_CHUNK_AGING = "SELECTED_PREFILL_CHUNK_AGING"
    SELECTED_RECOMPUTE_CHUNK = "SELECTED_RECOMPUTE_CHUNK"
    SELECTED_RECOMPUTE_CHUNK_AGING = "SELECTED_RECOMPUTE_CHUNK_AGING"
    DEFERRED_TOKEN_BUDGET = "DEFERRED_TOKEN_BUDGET"
    DEFERRED_FAIRNESS_RESERVATION = "DEFERRED_FAIRNESS_RESERVATION"
    DEFERRED_CONTIGUOUS_CAPACITY = "DEFERRED_CONTIGUOUS_CAPACITY"
    DEFERRED_KV_CAPACITY = "DEFERRED_KV_CAPACITY"
    DEFERRED_MAX_SEQUENCES = "DEFERRED_MAX_SEQUENCES"
    DEFERRED_PREFILL_LIMIT = "DEFERRED_PREFILL_LIMIT"
    DEFERRED_CANCEL_PENDING = "DEFERRED_CANCEL_PENDING"
    DEFERRED_PREEMPT_PENDING = "DEFERRED_PREEMPT_PENDING"
    NO_ELIGIBLE_VICTIM = "NO_ELIGIBLE_VICTIM"
    PREEMPTED_AS_VICTIM = "PREEMPTED_AS_VICTIM"


_VALID_SNAPSHOT_PHASES = frozenset({
    "WAITING",
    "PREFILLING",
    "DECODING",
    "ACTIVE",
    "PREEMPT_PENDING",
    "PREEMPTED",
    "RECOMPUTING",
    "CANCEL_PENDING",
})


@dataclass(frozen=True, slots=True)
class PrefillProgressV1:
    request_id: str
    request_generation: int
    total_prefill_tokens: int
    committed_context_tokens: int
    chunk_size_tokens: int
    chunks_committed: int = 0
    is_recompute: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "PrefillProgressV1 request_id must be nonempty")
        if type(self.request_generation) is not int or self.request_generation < 0:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "PrefillProgressV1 request_generation must be nonnegative")
        if type(self.total_prefill_tokens) is not int or self.total_prefill_tokens < 1:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "PrefillProgressV1 total_prefill_tokens must be positive")
        if (
            type(self.committed_context_tokens) is not int
            or not 0 <= self.committed_context_tokens <= self.total_prefill_tokens
        ):
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "PrefillProgressV1 committed_context_tokens must lie within [0, total_prefill_tokens]",
            )
        if type(self.chunk_size_tokens) is not int or self.chunk_size_tokens < 1:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "PrefillProgressV1 chunk_size_tokens must be positive")
        if type(self.chunks_committed) is not int or self.chunks_committed < 0:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "PrefillProgressV1 chunks_committed must be nonnegative")
        if type(self.is_recompute) is not bool:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "PrefillProgressV1 is_recompute must be bool")

    @property
    def remaining_tokens(self) -> int:
        return self.total_prefill_tokens - self.committed_context_tokens

    @property
    def is_complete(self) -> bool:
        return self.committed_context_tokens == self.total_prefill_tokens

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ChunkPolicyV1:
    prefill_mode: str = "full"
    chunk_size_tokens: int | None = None
    decode_reservation_policy: str = "one_token_per_eligible_decode_v1"

    def __post_init__(self) -> None:
        if self.prefill_mode not in SUPPORTED_PREFILL_MODES:
            raise IllmError(ErrorCode.UNSUPPORTED, f"unsupported prefill_mode: {self.prefill_mode}")
        if self.decode_reservation_policy not in SUPPORTED_DECODE_RESERVATION_POLICIES:
            raise IllmError(
                ErrorCode.UNSUPPORTED,
                f"unsupported decode_reservation_policy: {self.decode_reservation_policy}",
            )
        if self.chunk_size_tokens is not None and (
            type(self.chunk_size_tokens) is not int or self.chunk_size_tokens < 1
        ):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "chunk_size_tokens must be a positive integer or None")
        if self.prefill_mode == "chunked" and self.chunk_size_tokens is None:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "chunked prefill_mode requires positive chunk_size_tokens")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def digest(self) -> str:
        return sha256_json(self.to_dict())


@dataclass(frozen=True, slots=True)
class DecodeReservationV1:
    policy: str
    reserved_request_ids: tuple[str, ...]
    reserved_tokens: int
    deferred_request_ids: tuple[str, ...] = ()
    defer_reasons: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if self.policy not in SUPPORTED_DECODE_RESERVATION_POLICIES:
            raise IllmError(ErrorCode.UNSUPPORTED, f"unsupported decode_reservation_policy: {self.policy}")
        if type(self.reserved_tokens) is not int or self.reserved_tokens < 0:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "DecodeReservationV1 reserved_tokens must be nonnegative")
        if self.reserved_tokens != len(self.reserved_request_ids):
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "DecodeReservationV1 reserved_tokens must equal len(reserved_request_ids)",
            )
        if any(len(pair) != 2 for pair in self.defer_reasons):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "DecodeReservationV1 defer_reasons must be (id, reason) pairs")

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "reserved_request_ids": list(self.reserved_request_ids),
            "reserved_tokens": self.reserved_tokens,
            "deferred_request_ids": list(self.deferred_request_ids),
            "defer_reasons": [[rid, reason] for rid, reason in self.defer_reasons],
        }


@dataclass(frozen=True, slots=True)
class ChunkRangeSpec:
    request_id: str
    row_type: Literal["decode", "prefill", "recompute"]
    start_token: int
    query_len: int
    end_token: int
    total_prefill_tokens: int
    is_final_chunk: bool
    is_recompute: bool = False
    expected_request_generation: int = 0
    expected_table_version: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "ChunkRangeSpec request_id must be nonempty")
        if self.row_type not in {"decode", "prefill", "recompute"}:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "ChunkRangeSpec row_type must be decode, prefill, or recompute")
        if type(self.start_token) is not int or self.start_token < 0:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "ChunkRangeSpec start_token must be nonnegative")
        if type(self.query_len) is not int or self.query_len < 1:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "ChunkRangeSpec query_len must be positive")
        if type(self.end_token) is not int or self.end_token != self.start_token + self.query_len:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "ChunkRangeSpec end_token must equal start_token + query_len")
        if (
            type(self.total_prefill_tokens) is not int
            or self.total_prefill_tokens < 1
            or self.end_token > self.total_prefill_tokens
        ):
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "ChunkRangeSpec end_token must satisfy 1 <= end_token <= total_prefill_tokens",
            )
        if type(self.is_final_chunk) is not bool or type(self.is_recompute) is not bool:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "ChunkRangeSpec flags must be bool")
        if type(self.expected_request_generation) is not int or self.expected_request_generation < 0:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "ChunkRangeSpec expected_request_generation must be nonnegative")
        if type(self.expected_table_version) is not int or self.expected_table_version < 0:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "ChunkRangeSpec expected_table_version must be nonnegative")
        if self.row_type == "decode":
            if (
                self.query_len != 1
                or self.start_token < 1
                or self.end_token != self.total_prefill_tokens
                or not self.is_final_chunk
            ):
                raise IllmError(
                    ErrorCode.INVALID_ARGUMENT,
                    "decode ChunkRangeSpec requires query_len == 1, start_token >= 1, end_token == total_prefill_tokens, and is_final_chunk is True",
                )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RequestSnapshot:
    request_id: str
    enqueue_seq_no: int
    phase: str
    prompt_tokens: int
    max_new_tokens: int
    generated_tokens: int
    kv_valid_tokens: int
    waiting_steps: int
    has_contiguous_slot: bool
    cancel_requested: bool = False
    required_kv_pages: int = 1
    preemption_count: int = 0
    steps_since_last_resume: int = 0
    request_generation: int = 0
    expected_table_version: int = 0
    reclaimable_pages: int = 0
    reclaimable_handles: tuple[Any, ...] = ()
    needs_decode_page: bool = False
    stepped_this_cycle: bool = False
    committed_context_tokens: int = 0
    is_recomputing: bool = False
    allocated_kv_pages: int = 0
    prefill_chunks_committed: int = 0
    estimated_saved_tokens: int = 0
    reusable_prefix_tokens: int = 0
    matched_prefix_tokens: int = 0
    forced_recompute_tokens: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "RequestSnapshot request_id must be nonempty")
        if type(self.enqueue_seq_no) is not int or self.enqueue_seq_no < 0:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "enqueue_seq_no must be nonnegative")
        if self.phase not in _VALID_SNAPSHOT_PHASES:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "unsupported RequestSnapshot phase")
        for name in ("prompt_tokens", "max_new_tokens", "required_kv_pages"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise IllmError(ErrorCode.INVALID_ARGUMENT, f"{name} must be positive")
        for name in (
            "generated_tokens",
            "kv_valid_tokens",
            "waiting_steps",
            "preemption_count",
            "steps_since_last_resume",
            "request_generation",
            "expected_table_version",
            "reclaimable_pages",
            "committed_context_tokens",
            "allocated_kv_pages",
            "prefill_chunks_committed",
            "estimated_saved_tokens",
            "reusable_prefix_tokens",
            "matched_prefix_tokens",
            "forced_recompute_tokens",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise IllmError(ErrorCode.INVALID_ARGUMENT, f"{name} must be nonnegative")
        if type(self.is_recomputing) is not bool:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "is_recomputing must be bool")
        if self.committed_context_tokens > self.prompt_tokens:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "committed_context_tokens must satisfy 0 <= committed_context_tokens <= prompt_tokens",
            )
        if self.reusable_prefix_tokens > self.prompt_tokens:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "reusable_prefix_tokens must satisfy 0 <= reusable_prefix_tokens <= prompt_tokens",
            )
        if self.phase == "DECODING" and self.kv_valid_tokens < self.prompt_tokens:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "DECODING RequestSnapshot requires kv_valid_tokens >= prompt_tokens",
            )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["reclaimable_handles"] = [
            h.to_dict() if hasattr(h, "to_dict") else h for h in self.reclaimable_handles
        ]
        if (
            self.estimated_saved_tokens == 0
            and self.reusable_prefix_tokens == 0
            and self.matched_prefix_tokens == 0
            and self.forced_recompute_tokens == 0
        ):
            payload.pop("estimated_saved_tokens", None)
            payload.pop("reusable_prefix_tokens", None)
            payload.pop("matched_prefix_tokens", None)
            payload.pop("forced_recompute_tokens", None)
        return payload


@dataclass(frozen=True, slots=True)
class EngineSnapshot:
    snapshot_version: int
    step_id: int
    waiting: tuple[RequestSnapshot, ...]
    active_decode: tuple[RequestSnapshot, ...]
    free_contiguous_slots: int
    free_kv_pages: int | None = None
    now_ns: int = 0
    preempted: tuple[RequestSnapshot, ...] = ()
    preempt_pending: tuple[RequestSnapshot, ...] = ()
    page_size_tokens: int | None = None
    prefix_index_mode: str = "none"
    prefix_index_version: int = 0
    cached_kv_pages: int = 0
    evictable_prefix_pages: int = 0
    evictable_prefix_candidates: tuple[tuple[str, int, int], ...] = ()

    def __post_init__(self) -> None:
        if type(self.snapshot_version) is not int or self.snapshot_version < 0:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "snapshot_version must be nonnegative")
        if type(self.step_id) is not int or self.step_id < 0:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "step_id must be nonnegative")
        if type(self.free_contiguous_slots) is not int or self.free_contiguous_slots < 0:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "free_contiguous_slots must be nonnegative")
        if self.free_kv_pages is not None and (type(self.free_kv_pages) is not int or self.free_kv_pages < 0):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "free_kv_pages must be nonnegative or None")
        if type(self.now_ns) is not int or self.now_ns < 0:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "now_ns must be nonnegative")
        if self.page_size_tokens is not None and (
            type(self.page_size_tokens) is not int or self.page_size_tokens < 1
        ):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "page_size_tokens must be a positive integer or None")
        if self.prefix_index_mode not in SUPPORTED_PREFIX_INDEX_MODES:
            raise IllmError(ErrorCode.UNSUPPORTED, f"unsupported prefix_index_mode: {self.prefix_index_mode}")
        for name in ("prefix_index_version", "cached_kv_pages", "evictable_prefix_pages"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise IllmError(ErrorCode.INVALID_ARGUMENT, f"{name} must be nonnegative")
        if not isinstance(self.evictable_prefix_candidates, tuple):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "evictable_prefix_candidates must be a tuple")
        for item in self.evictable_prefix_candidates:
            if (
                not isinstance(item, tuple)
                or len(item) != 3
                or not isinstance(item[0], str)
                or not item[0]
                or type(item[1]) is not int
                or item[1] < 1
                or type(item[2]) is not int
                or item[2] < 0
            ):
                raise IllmError(
                    ErrorCode.INVALID_ARGUMENT,
                    "evictable_prefix_candidates entries must be (nonempty_extent_id, positive_pages, nonnegative_lru_seq)",
                )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "snapshot_version": self.snapshot_version,
            "step_id": self.step_id,
            "waiting": [req.to_dict() for req in self.waiting],
            "active_decode": [req.to_dict() for req in self.active_decode],
            "free_contiguous_slots": self.free_contiguous_slots,
            "free_kv_pages": self.free_kv_pages,
            "now_ns": self.now_ns,
            "preempted": [req.to_dict() for req in self.preempted],
            "preempt_pending": [req.to_dict() for req in self.preempt_pending],
        }
        if self.page_size_tokens is not None:
            payload["page_size_tokens"] = self.page_size_tokens
        if (
            self.prefix_index_mode != "none"
            or self.prefix_index_version != 0
            or self.cached_kv_pages != 0
            or self.evictable_prefix_pages != 0
            or bool(self.evictable_prefix_candidates)
        ):
            payload["prefix_index_mode"] = self.prefix_index_mode
            payload["prefix_index_version"] = self.prefix_index_version
            payload["cached_kv_pages"] = self.cached_kv_pages
            payload["evictable_prefix_pages"] = self.evictable_prefix_pages
            payload["evictable_prefix_candidates"] = [
                [extent_id, num_pages, lru_seq]
                for extent_id, num_pages, lru_seq in self.evictable_prefix_candidates
            ]
        return payload

    @property
    def digest(self) -> str:
        return sha256_json(self.to_dict())


@dataclass(frozen=True, slots=True)
class StepBudgetV1:
    max_step_tokens: int
    max_prefill_tokens_per_step: int
    max_active_sequences: int
    decode_protection: bool = True
    aging_threshold_steps: int = 4
    scheduler_policy: str = "fcfs_aging_v1"
    preemption_mode: str = "disabled"
    max_preemptions_per_request: int = 2
    min_residency_steps: int = 2
    victim_policy: str = PREEMPTION_POLICY_VERSION
    prefill_mode: str = "full"
    chunk_size_tokens: int | None = None
    decode_reservation_policy: str = "one_token_per_eligible_decode_v1"
    prefix_index_mode: str = "none"
    prefix_tiebreak: str = "off"
    prefix_eviction_policy: str = "none"
    prefix_cache_max_pages: int | None = None

    def __post_init__(self) -> None:
        for name in ("max_step_tokens", "max_prefill_tokens_per_step", "max_active_sequences", "aging_threshold_steps"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise IllmError(ErrorCode.INVALID_ARGUMENT, f"{name} must be a positive integer")
        for name in ("max_preemptions_per_request", "min_residency_steps"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise IllmError(ErrorCode.INVALID_ARGUMENT, f"{name} must be a nonnegative integer")
        if self.max_prefill_tokens_per_step > self.max_step_tokens:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "max_prefill_tokens_per_step cannot exceed max_step_tokens")
        if type(self.decode_protection) is not bool:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "decode_protection must be bool")
        if self.scheduler_policy not in SUPPORTED_POLICIES:
            raise IllmError(ErrorCode.UNSUPPORTED, f"unsupported scheduler_policy: {self.scheduler_policy}")
        if self.preemption_mode not in SUPPORTED_PREEMPTION_MODES:
            raise IllmError(ErrorCode.UNSUPPORTED, f"unsupported preemption_mode: {self.preemption_mode}")
        if self.victim_policy not in SUPPORTED_VICTIM_POLICIES:
            raise IllmError(ErrorCode.UNSUPPORTED, f"unsupported victim_policy: {self.victim_policy}")
        if self.prefill_mode not in SUPPORTED_PREFILL_MODES:
            raise IllmError(ErrorCode.UNSUPPORTED, f"unsupported prefill_mode: {self.prefill_mode}")
        if self.decode_reservation_policy not in SUPPORTED_DECODE_RESERVATION_POLICIES:
            raise IllmError(
                ErrorCode.UNSUPPORTED,
                f"unsupported decode_reservation_policy: {self.decode_reservation_policy}",
            )
        if self.chunk_size_tokens is not None and (
            type(self.chunk_size_tokens) is not int or self.chunk_size_tokens < 1
        ):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "chunk_size_tokens must be a positive integer or None")
        if self.prefill_mode == "chunked":
            if self.chunk_size_tokens is None or self.chunk_size_tokens > self.max_prefill_tokens_per_step:
                raise IllmError(
                    ErrorCode.INVALID_ARGUMENT,
                    "chunked prefill_mode requires positive chunk_size_tokens <= max_prefill_tokens_per_step",
                )
        if self.prefix_index_mode not in SUPPORTED_PREFIX_INDEX_MODES:
            raise IllmError(ErrorCode.UNSUPPORTED, f"unsupported prefix_index_mode: {self.prefix_index_mode}")
        if self.prefix_tiebreak not in SUPPORTED_PREFIX_TIEBREAK_POLICIES:
            raise IllmError(ErrorCode.UNSUPPORTED, f"unsupported prefix_tiebreak: {self.prefix_tiebreak}")
        if self.prefix_eviction_policy not in SUPPORTED_PREFIX_EVICTION_POLICIES:
            raise IllmError(
                ErrorCode.UNSUPPORTED,
                f"unsupported prefix_eviction_policy: {self.prefix_eviction_policy}",
            )
        if self.prefix_cache_max_pages is not None and (
            type(self.prefix_cache_max_pages) is not int or self.prefix_cache_max_pages < 1
        ):
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "prefix_cache_max_pages must be a positive integer or None",
            )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if (
            self.prefix_index_mode == "none"
            and self.prefix_tiebreak == "off"
            and self.prefix_eviction_policy == "none"
            and self.prefix_cache_max_pages is None
        ):
            payload.pop("prefix_index_mode", None)
            payload.pop("prefix_tiebreak", None)
            payload.pop("prefix_eviction_policy", None)
            payload.pop("prefix_cache_max_pages", None)
        return payload


@dataclass(frozen=True, slots=True)
class PrefixEvictionPlanItem:
    extent_id: str
    num_pages: int
    expected_index_version: int

    def __post_init__(self) -> None:
        if not isinstance(self.extent_id, str) or not self.extent_id:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "PrefixEvictionPlanItem extent_id must be nonempty")
        if type(self.num_pages) is not int or self.num_pages < 1:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "PrefixEvictionPlanItem num_pages must be positive")
        if type(self.expected_index_version) is not int or self.expected_index_version < 0:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "PrefixEvictionPlanItem expected_index_version must be nonnegative",
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class DecisionRecord:
    request_id: str
    selected: bool
    group_kind: str | None
    reason: str
    compute_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ExecutionGroupSpec:
    group_id: str
    kind: str
    request_ids: tuple[str, ...]
    query_tokens_per_request: tuple[int, ...]
    total_compute_tokens: int

    def __post_init__(self) -> None:
        if self.kind not in {"decode", "full_prefill", "mixed"}:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "ExecutionGroupSpec kind must be decode, full_prefill, or mixed",
            )
        if not self.request_ids or len(self.request_ids) != len(self.query_tokens_per_request):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "ExecutionGroupSpec requests and query tokens mismatch")
        if any(type(q) is not int or q < 1 for q in self.query_tokens_per_request):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "ExecutionGroupSpec query tokens must be positive")
        if self.kind == "decode" and any(q != 1 for q in self.query_tokens_per_request):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "decode group requires query_tokens == 1 per request")
        if self.total_compute_tokens != sum(self.query_tokens_per_request):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "total_compute_tokens differs from sum of query tokens")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class SchedulePlanV1:
    schema_version: int
    policy: str
    snapshot_version: int
    step_id: int
    decode_group: ExecutionGroupSpec | None
    prefill_group: ExecutionGroupSpec | None
    decisions: tuple[DecisionRecord, ...]
    budget_tokens_used: int
    prefill_tokens_used: int
    active_sequences_planned: int
    plan_digest: str = ""
    preemption_intents: tuple[PreemptionIntentV1, ...] = ()
    preemption_selection: PreemptionSelectionResult | None = None
    prefill_mode: str = "full"
    mixed_group: ExecutionGroupSpec | None = None
    mixed_rows: tuple[ChunkRangeSpec, ...] = ()
    decode_reservation: DecodeReservationV1 | None = None
    chunk_policy: ChunkPolicyV1 | None = None
    prefix_index_mode: str = "none"
    prefix_tiebreak: str = "off"
    prefix_eviction_intents: tuple[PrefixEvictionPlanItem, ...] = ()

    def __post_init__(self) -> None:
        if self.prefix_index_mode not in SUPPORTED_PREFIX_INDEX_MODES:
            raise IllmError(ErrorCode.UNSUPPORTED, f"unsupported prefix_index_mode: {self.prefix_index_mode}")
        if self.prefix_tiebreak not in SUPPORTED_PREFIX_TIEBREAK_POLICIES:
            raise IllmError(ErrorCode.UNSUPPORTED, f"unsupported prefix_tiebreak: {self.prefix_tiebreak}")
        if not self.plan_digest:
            payload: dict[str, Any] = {
                "schema_version": self.schema_version,
                "policy": self.policy,
                "snapshot_version": self.snapshot_version,
                "step_id": self.step_id,
                "decode_group": None if self.decode_group is None else self.decode_group.to_dict(),
                "prefill_group": None if self.prefill_group is None else self.prefill_group.to_dict(),
                "decisions": [record.to_dict() for record in self.decisions],
                "budget_tokens_used": self.budget_tokens_used,
                "prefill_tokens_used": self.prefill_tokens_used,
                "active_sequences_planned": self.active_sequences_planned,
            }
            if self.preemption_intents or self.preemption_selection is not None:
                payload["preemption_intents"] = [intent.to_dict() for intent in self.preemption_intents]
                payload["preemption_selection"] = (
                    None if self.preemption_selection is None else self.preemption_selection.to_dict()
                )
            if self.prefill_mode != "full" or self.mixed_group is not None or self.mixed_rows:
                payload["prefill_mode"] = self.prefill_mode
                payload["mixed_group"] = None if self.mixed_group is None else self.mixed_group.to_dict()
                payload["mixed_rows"] = [row.to_dict() for row in self.mixed_rows]
                payload["decode_reservation"] = (
                    None if self.decode_reservation is None else self.decode_reservation.to_dict()
                )
                payload["chunk_policy"] = None if self.chunk_policy is None else self.chunk_policy.to_dict()
            if (
                self.prefix_index_mode != "none"
                or self.prefix_tiebreak != "off"
                or bool(self.prefix_eviction_intents)
            ):
                payload["prefix_index_mode"] = self.prefix_index_mode
                payload["prefix_tiebreak"] = self.prefix_tiebreak
                payload["prefix_eviction_intents"] = [
                    item.to_dict() for item in self.prefix_eviction_intents
                ]
            object.__setattr__(self, "plan_digest", sha256_json(payload))

    @property
    def digest(self) -> str:
        return self.plan_digest

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "schema_version": self.schema_version,
            "policy": self.policy,
            "snapshot_version": self.snapshot_version,
            "step_id": self.step_id,
            "decode_group": None if self.decode_group is None else self.decode_group.to_dict(),
            "prefill_group": None if self.prefill_group is None else self.prefill_group.to_dict(),
            "decisions": [record.to_dict() for record in self.decisions],
            "budget_tokens_used": self.budget_tokens_used,
            "prefill_tokens_used": self.prefill_tokens_used,
            "active_sequences_planned": self.active_sequences_planned,
            "plan_digest": self.plan_digest,
        }
        if self.preemption_intents or self.preemption_selection is not None:
            result["preemption_intents"] = [intent.to_dict() for intent in self.preemption_intents]
            result["preemption_selection"] = (
                None if self.preemption_selection is None else self.preemption_selection.to_dict()
            )
        if self.prefill_mode != "full" or self.mixed_group is not None or self.mixed_rows:
            result["prefill_mode"] = self.prefill_mode
            result["mixed_group"] = None if self.mixed_group is None else self.mixed_group.to_dict()
            result["mixed_rows"] = [row.to_dict() for row in self.mixed_rows]
            result["decode_reservation"] = (
                None if self.decode_reservation is None else self.decode_reservation.to_dict()
            )
            result["chunk_policy"] = None if self.chunk_policy is None else self.chunk_policy.to_dict()
        if (
            self.prefix_index_mode != "none"
            or self.prefix_tiebreak != "off"
            or bool(self.prefix_eviction_intents)
        ):
            result["prefix_index_mode"] = self.prefix_index_mode
            result["prefix_tiebreak"] = self.prefix_tiebreak
            result["prefix_eviction_intents"] = [
                item.to_dict() for item in self.prefix_eviction_intents
            ]
        return result


class Scheduler:
    """Pure continuous-batching scheduler implementing FCFS + aging + V0.5 preemption."""

    @staticmethod
    def _to_victim_candidate(req: RequestSnapshot) -> VictimCandidate:
        state = "ACTIVE" if (req.phase in {"ACTIVE", "DECODING"} and not req.cancel_requested) else req.phase
        return VictimCandidate(
            request_id=req.request_id,
            state=state,
            admission_seq_no=req.enqueue_seq_no,
            committed_history_tokens=req.prompt_tokens + req.generated_tokens,
            reclaimable_pages=req.reclaimable_pages,
            preemption_count=req.preemption_count,
            steps_since_last_resume=req.steps_since_last_resume,
            request_generation=req.request_generation,
            expected_table_version=req.expected_table_version,
            reclaimable_handles=req.reclaimable_handles,
        )

    @staticmethod
    def _order_queue(items: list[RequestSnapshot], budget: StepBudgetV1) -> list[RequestSnapshot]:
        if budget.scheduler_policy == "fcfs_aging_v1":
            if budget.prefix_tiebreak == "prefix_tiebreak_v1":
                return sorted(
                    items,
                    key=lambda item: (
                        0 if item.waiting_steps >= budget.aging_threshold_steps else 1,
                        0 if item.waiting_steps >= budget.aging_threshold_steps else -item.estimated_saved_tokens,
                        item.enqueue_seq_no,
                        item.request_id,
                    ),
                )
            return sorted(
                items,
                key=lambda item: (
                    -int(item.waiting_steps >= budget.aging_threshold_steps),
                    item.enqueue_seq_no,
                    item.request_id,
                ),
            )
        if budget.prefix_tiebreak == "prefix_tiebreak_v1":
            return sorted(
                items,
                key=lambda item: (-item.estimated_saved_tokens, item.enqueue_seq_no, item.request_id),
            )
        return sorted(items, key=lambda item: (item.enqueue_seq_no, item.request_id))

    def plan(self, snapshot: EngineSnapshot, budget: StepBudgetV1) -> SchedulePlanV1:
        if not isinstance(snapshot, EngineSnapshot) or not isinstance(budget, StepBudgetV1):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "Scheduler.plan requires EngineSnapshot and StepBudgetV1")
        if budget.prefill_mode == "chunked":
            return self._plan_chunked(snapshot, budget)

        tokens_used = 0
        prefill_tokens_used = 0
        free_slots = snapshot.free_contiguous_slots
        free_pages = snapshot.free_kv_pages
        page_size = snapshot.page_size_tokens
        held_active_count = len(snapshot.active_decode) + len(snapshot.preempt_pending)

        decode_ids: list[str] = []
        decode_queries: list[int] = []
        prefill_ids: list[str] = []
        prefill_queries: list[int] = []
        selected_decode_reqs: list[RequestSnapshot] = []
        selected_prefill_records: list[tuple[RequestSnapshot, bool, int, int]] = []
        decisions: list[DecisionRecord] = []

        for req in snapshot.preempt_pending:
            reason = (
                DecisionReasonV1.DEFERRED_CANCEL_PENDING.value
                if (req.cancel_requested or req.phase == "CANCEL_PENDING")
                else DecisionReasonV1.DEFERRED_PREEMPT_PENDING.value
            )
            decisions.append(DecisionRecord(req.request_id, False, None, reason, 0))

        eligible_decode_all: list[RequestSnapshot] = []
        for req in sorted(snapshot.active_decode, key=lambda item: (item.enqueue_seq_no, item.request_id)):
            if req.cancel_requested or req.phase == "CANCEL_PENDING":
                decisions.append(
                    DecisionRecord(req.request_id, False, None, DecisionReasonV1.DEFERRED_CANCEL_PENDING.value, 0)
                )
            elif req.phase == "PREEMPT_PENDING":
                decisions.append(
                    DecisionRecord(req.request_id, False, None, DecisionReasonV1.DEFERRED_PREEMPT_PENDING.value, 0)
                )
            else:
                eligible_decode_all.append(req)

        eligible_preempted: list[RequestSnapshot] = []
        for req in snapshot.preempted:
            if req.cancel_requested or req.phase == "CANCEL_PENDING":
                decisions.append(
                    DecisionRecord(req.request_id, False, None, DecisionReasonV1.DEFERRED_CANCEL_PENDING.value, 0)
                )
            else:
                eligible_preempted.append(req)

        eligible_waiting: list[RequestSnapshot] = []
        for req in snapshot.waiting:
            if req.cancel_requested or req.phase == "CANCEL_PENDING":
                decisions.append(
                    DecisionRecord(req.request_id, False, None, DecisionReasonV1.DEFERRED_CANCEL_PENDING.value, 0)
                )
            else:
                eligible_waiting.append(req)

        ordered_preempted = self._order_queue(eligible_preempted, budget)
        ordered_waiting = self._order_queue(eligible_waiting, budget)

        remaining_evictable = (
            sorted(snapshot.evictable_prefix_candidates, key=lambda item: (item[2], item[0]))
            if budget.prefix_eviction_policy == "lru_leaf_v1" and free_pages is not None
            else []
        )
        prefix_eviction_intents: list[PrefixEvictionPlanItem] = []

        def _evict_prefix_for_deficit(deficit_pages: int) -> int:
            nonlocal free_pages
            if (
                deficit_pages <= 0
                or free_pages is None
                or budget.prefix_eviction_policy != "lru_leaf_v1"
                or not remaining_evictable
            ):
                return 0
            evicted = 0
            while evicted < deficit_pages and remaining_evictable:
                extent_id, num_pages, _lru_seq = remaining_evictable.pop(0)
                prefix_eviction_intents.append(
                    PrefixEvictionPlanItem(
                        extent_id=extent_id,
                        num_pages=num_pages,
                        expected_index_version=snapshot.prefix_index_version,
                    )
                )
                free_pages += num_pages
                evicted += num_pages
            return evicted

        def _full_req_query_and_pages(req: RequestSnapshot) -> tuple[int, int, int]:
            if budget.prefix_index_mode == "radix" and req.reusable_prefix_tokens > 0:
                eff_committed = max(req.committed_context_tokens, req.reusable_prefix_tokens)
                q_len = req.prompt_tokens - eff_committed
                if page_size is not None:
                    reused_pages = req.reusable_prefix_tokens // page_size
                    req_pages = max(0, math.ceil(req.prompt_tokens / page_size) - reused_pages)
                else:
                    req_pages = req.required_kv_pages
                return eff_committed, q_len, req_pages
            return 0, req.prompt_tokens, req.required_kv_pages

        preemption_intents: list[PreemptionIntentV1] = []
        preemption_selection: PreemptionSelectionResult | None = None
        selected_victim_ids: set[str] = set()

        if free_pages is not None:
            decode_runnable = [req for req in eligible_decode_all if not req.stepped_this_cycle]
            needed_decode_pages = sum(1 for req in decode_runnable if req.needs_decode_page)
            if needed_decode_pages > free_pages:
                _evict_prefix_for_deficit(needed_decode_pages - free_pages)

        if budget.preemption_mode == "recompute" and free_pages is not None:
            policy = PreemptionPolicy(
                policy_version=budget.victim_policy,
                max_preemptions_per_request=budget.max_preemptions_per_request,
                min_residency_steps=budget.min_residency_steps,
                max_prefill_tokens_per_step=budget.max_prefill_tokens_per_step,
            )
            candidates = tuple(self._to_victim_candidate(req) for req in eligible_decode_all)
            req_by_id = {req.request_id: req for req in eligible_decode_all}

            # 1. Active decode growth pressure
            decode_runnable = [req for req in eligible_decode_all if not req.stepped_this_cycle]
            needed_decode_pages = sum(1 for req in decode_runnable if req.needs_decode_page)
            if needed_decode_pages > free_pages:
                probe = policy.select_victims(candidates, required_pages=1, reason="ACTIVE_DECODE_KV_PRESSURE")
                eligible_evals = [ev for ev in probe.candidates if ev.eligible and ev.reclaimable_pages > 0]
                if not eligible_evals:
                    preemption_selection = PreemptionSelectionResult(
                        policy_version=policy.policy_version,
                        required_pages=needed_decode_pages - free_pages,
                        selected_intents=(),
                        candidates=probe.candidates,
                        estimated_reclaimed_pages=0,
                        satisfied=False,
                        reason="NO_ELIGIBLE_VICTIM",
                    )
                else:
                    reclaimed_pages = 0
                    remaining_needed = needed_decode_pages
                    chosen_intents: list[PreemptionIntentV1] = []
                    for ev in eligible_evals:
                        if remaining_needed <= free_pages + reclaimed_pages:
                            break
                        cand_req = req_by_id[ev.request_id]
                        drops_need = 1 if (not cand_req.stepped_this_cycle and cand_req.needs_decode_page) else 0
                        # Exclude self-preemption when removing this candidate leaves 0 decode requests needing pages.
                        if remaining_needed - drops_need <= 0:
                            continue
                        assert ev.victim_key is not None
                        deficit = max(1, remaining_needed - (free_pages + reclaimed_pages))
                        chosen_intents.append(
                            PreemptionIntentV1(
                                request_id=cand_req.request_id,
                                expected_request_generation=cand_req.request_generation,
                                expected_table_version=cand_req.expected_table_version,
                                victim_key=ev.victim_key,
                                required_pages=deficit,
                                reclaimable_handles=cand_req.reclaimable_handles,
                                reason="ACTIVE_DECODE_KV_PRESSURE",
                                policy_version=policy.policy_version,
                            )
                        )
                        selected_victim_ids.add(cand_req.request_id)
                        reclaimed_pages += ev.reclaimable_pages
                        remaining_needed -= drops_need
                    satisfied = bool(chosen_intents) and remaining_needed <= free_pages + reclaimed_pages
                    preemption_intents = chosen_intents
                    preemption_selection = PreemptionSelectionResult(
                        policy_version=policy.policy_version,
                        required_pages=needed_decode_pages - free_pages,
                        selected_intents=tuple(chosen_intents),
                        candidates=probe.candidates,
                        estimated_reclaimed_pages=reclaimed_pages,
                        satisfied=satisfied,
                        reason=(
                            "VICTIM_SELECTED"
                            if satisfied
                            else ("NO_ELIGIBLE_VICTIM" if not chosen_intents else "INSUFFICIENT_ELIGIBLE_PAGES")
                        ),
                    )

            # 2. Higher-priority PREEMPTED or aged WAITING admission pressure
            if not preemption_intents and preemption_selection is None:
                has_runnable_decode = any(not req.stepped_this_cycle for req in eligible_decode_all)
                for req in ordered_preempted:
                    _start_tok, q_len, req_pages = _full_req_query_and_pages(req)
                    if q_len < 1 or q_len > budget.max_prefill_tokens_per_step:
                        continue
                    if req_pages > free_pages and (
                        req.waiting_steps >= budget.aging_threshold_steps
                        or not budget.decode_protection
                        or not has_runnable_decode
                    ):
                        _evict_prefix_for_deficit(req_pages - free_pages)
                        if req_pages > free_pages:
                            deficit = req_pages - free_pages
                            sel = policy.select_victims(
                                candidates,
                                required_pages=deficit,
                                reason="PREEMPTED_RESUME_KV_PRESSURE",
                            )
                            preemption_selection = sel
                            if sel.satisfied:
                                preemption_intents = list(sel.selected_intents)
                                selected_victim_ids.update(intent.request_id for intent in sel.selected_intents)
                            break

            if not preemption_intents and preemption_selection is None:
                for req in ordered_waiting:
                    _start_tok, q_len, req_pages = _full_req_query_and_pages(req)
                    if q_len < 1 or q_len > budget.max_prefill_tokens_per_step:
                        continue
                    if req_pages > free_pages and (
                        req.waiting_steps >= budget.aging_threshold_steps or not budget.decode_protection
                    ):
                        _evict_prefix_for_deficit(req_pages - free_pages)
                        if req_pages > free_pages:
                            deficit = req_pages - free_pages
                            sel = policy.select_victims(
                                candidates,
                                required_pages=deficit,
                                reason="AGED_WAITING_KV_PRESSURE",
                            )
                            preemption_selection = sel
                            if sel.satisfied:
                                preemption_intents = list(sel.selected_intents)
                                selected_victim_ids.update(intent.request_id for intent in sel.selected_intents)
                            break

        eligible_decode: list[RequestSnapshot] = []
        for req in eligible_decode_all:
            if req.request_id in selected_victim_ids:
                decisions.append(
                    DecisionRecord(req.request_id, False, None, DecisionReasonV1.PREEMPTED_AS_VICTIM.value, 0)
                )
                held_active_count = max(0, held_active_count - 1)
            else:
                eligible_decode.append(req)

        no_victim_available = preemption_selection is not None and not preemption_selection.satisfied
        kv_defer_reason = (
            DecisionReasonV1.NO_ELIGIBLE_VICTIM.value
            if no_victim_available
            else DecisionReasonV1.DEFERRED_KV_CAPACITY.value
        )

        def _schedule_decode() -> None:
            nonlocal tokens_used, free_pages
            for req in eligible_decode:
                if req.stepped_this_cycle:
                    decisions.append(
                        DecisionRecord(
                            req.request_id,
                            True,
                            None,
                            DecisionReasonV1.SELECTED_DECODE_PROTECTION.value
                            if budget.decode_protection
                            else DecisionReasonV1.SELECTED_FCFS.value,
                            0,
                        )
                    )
                    continue
                if free_pages is not None and req.needs_decode_page and free_pages < 1:
                    decisions.append(DecisionRecord(req.request_id, False, None, kv_defer_reason, 0))
                    continue
                if len(decode_ids) + len(prefill_ids) >= budget.max_active_sequences:
                    decisions.append(
                        DecisionRecord(req.request_id, False, None, DecisionReasonV1.DEFERRED_MAX_SEQUENCES.value, 0)
                    )
                    continue
                if tokens_used + 1 > budget.max_step_tokens:
                    decisions.append(
                        DecisionRecord(req.request_id, False, None, DecisionReasonV1.DEFERRED_TOKEN_BUDGET.value, 0)
                    )
                    continue
                if free_pages is not None and req.needs_decode_page:
                    free_pages -= 1
                tokens_used += 1
                decode_ids.append(req.request_id)
                decode_queries.append(1)
                selected_decode_reqs.append(req)
                decisions.append(
                    DecisionRecord(
                        req.request_id,
                        True,
                        "decode",
                        DecisionReasonV1.SELECTED_DECODE_PROTECTION.value
                        if budget.decode_protection
                        else DecisionReasonV1.SELECTED_FCFS.value,
                        1,
                    )
                )

        preempted_blocked_reason: str | None = None

        def _schedule_preempted(*, only_aged: bool = False, skip_aged: bool = False) -> None:
            nonlocal tokens_used, prefill_tokens_used, free_slots, free_pages, held_active_count, preempted_blocked_reason
            for req in ordered_preempted:
                is_aged = budget.scheduler_policy == "fcfs_aging_v1" and req.waiting_steps >= budget.aging_threshold_steps
                if only_aged and not is_aged:
                    continue
                if skip_aged and is_aged:
                    continue

                start_tok, q_len, req_pages = _full_req_query_and_pages(req)
                if q_len < 1:
                    decisions.append(
                        DecisionRecord(req.request_id, False, None, DecisionReasonV1.DEFERRED_TOKEN_BUDGET.value, 0)
                    )
                    if preempted_blocked_reason is None:
                        preempted_blocked_reason = DecisionReasonV1.DEFERRED_TOKEN_BUDGET.value
                    continue
                if (
                    free_pages is not None
                    and free_pages < req_pages
                    and held_active_count < budget.max_active_sequences
                    and (req.has_contiguous_slot or free_slots >= 1)
                    and prefill_tokens_used + q_len <= budget.max_prefill_tokens_per_step
                    and tokens_used + q_len <= budget.max_step_tokens
                ):
                    _evict_prefix_for_deficit(req_pages - free_pages)

                defer_reason: str | None = None
                if held_active_count >= budget.max_active_sequences:
                    defer_reason = DecisionReasonV1.DEFERRED_MAX_SEQUENCES.value
                elif not req.has_contiguous_slot and free_slots < 1:
                    defer_reason = DecisionReasonV1.DEFERRED_CONTIGUOUS_CAPACITY.value
                elif free_pages is not None and free_pages < req_pages:
                    defer_reason = kv_defer_reason
                elif prefill_tokens_used + q_len > budget.max_prefill_tokens_per_step:
                    defer_reason = DecisionReasonV1.DEFERRED_PREFILL_LIMIT.value
                elif tokens_used + q_len > budget.max_step_tokens:
                    defer_reason = DecisionReasonV1.DEFERRED_TOKEN_BUDGET.value

                if defer_reason is not None:
                    decisions.append(DecisionRecord(req.request_id, False, None, defer_reason, 0))
                    if preempted_blocked_reason is None:
                        preempted_blocked_reason = defer_reason
                    continue

                tokens_used += q_len
                prefill_tokens_used += q_len
                if not req.has_contiguous_slot and free_slots > 0:
                    free_slots -= 1
                held_active_count += 1
                if free_pages is not None:
                    free_pages -= req_pages
                prefill_ids.append(req.request_id)
                prefill_queries.append(q_len)
                selected_prefill_records.append((req, True, start_tok, q_len))
                selected_reason = (
                    DecisionReasonV1.SELECTED_RECOMPUTE_AGING.value
                    if is_aged
                    else DecisionReasonV1.SELECTED_RECOMPUTE.value
                )
                decisions.append(DecisionRecord(req.request_id, True, "full_prefill", selected_reason, q_len))

        def _schedule_waiting(*, only_aged: bool = False, skip_aged: bool = False) -> None:
            nonlocal tokens_used, prefill_tokens_used, free_slots, free_pages, held_active_count
            aged_blocked_reason: str | None = None
            for req in ordered_waiting:
                is_aged = budget.scheduler_policy == "fcfs_aging_v1" and req.waiting_steps >= budget.aging_threshold_steps
                if only_aged and not is_aged:
                    continue
                if skip_aged and is_aged:
                    continue
                if preempted_blocked_reason is not None:
                    decisions.append(DecisionRecord(req.request_id, False, None, preempted_blocked_reason, 0))
                    continue
                if aged_blocked_reason is not None and not is_aged:
                    decisions.append(DecisionRecord(req.request_id, False, None, aged_blocked_reason, 0))
                    continue

                start_tok, q_len, req_pages = _full_req_query_and_pages(req)
                if q_len < 1:
                    decisions.append(
                        DecisionRecord(req.request_id, False, None, DecisionReasonV1.DEFERRED_TOKEN_BUDGET.value, 0)
                    )
                    continue
                if (
                    free_pages is not None
                    and free_pages < req_pages
                    and held_active_count < budget.max_active_sequences
                    and (req.has_contiguous_slot or free_slots >= 1)
                    and prefill_tokens_used + q_len <= budget.max_prefill_tokens_per_step
                    and tokens_used + q_len <= budget.max_step_tokens
                ):
                    _evict_prefix_for_deficit(req_pages - free_pages)

                defer_reason: str | None = None
                if held_active_count >= budget.max_active_sequences:
                    defer_reason = DecisionReasonV1.DEFERRED_MAX_SEQUENCES.value
                elif not req.has_contiguous_slot and free_slots < 1:
                    defer_reason = DecisionReasonV1.DEFERRED_CONTIGUOUS_CAPACITY.value
                elif free_pages is not None and free_pages < req_pages:
                    defer_reason = kv_defer_reason
                elif prefill_tokens_used + q_len > budget.max_prefill_tokens_per_step:
                    defer_reason = DecisionReasonV1.DEFERRED_PREFILL_LIMIT.value
                elif tokens_used + q_len > budget.max_step_tokens:
                    defer_reason = DecisionReasonV1.DEFERRED_TOKEN_BUDGET.value

                if defer_reason is not None:
                    decisions.append(DecisionRecord(req.request_id, False, None, defer_reason, 0))
                    if is_aged and defer_reason in {
                        DecisionReasonV1.DEFERRED_TOKEN_BUDGET.value,
                        DecisionReasonV1.DEFERRED_PREFILL_LIMIT.value,
                    }:
                        aged_blocked_reason = defer_reason
                    continue

                tokens_used += q_len
                prefill_tokens_used += q_len
                if not req.has_contiguous_slot:
                    free_slots -= 1
                    held_active_count += 1
                if free_pages is not None:
                    free_pages -= req_pages
                prefill_ids.append(req.request_id)
                prefill_queries.append(q_len)
                selected_prefill_records.append((req, False, start_tok, q_len))
                selected_reason = (
                    DecisionReasonV1.SELECTED_AGING.value if is_aged else DecisionReasonV1.SELECTED_FCFS.value
                )
                decisions.append(DecisionRecord(req.request_id, True, "full_prefill", selected_reason, q_len))

        if budget.decode_protection:
            _schedule_decode()
            _schedule_preempted()
            _schedule_waiting()
        else:
            _schedule_preempted(only_aged=True)
            _schedule_waiting(only_aged=True)
            _schedule_decode()
            _schedule_preempted(skip_aged=True)
            _schedule_waiting(skip_aged=True)

        any_prefix_reuse = budget.prefix_index_mode == "radix" and any(
            req.reusable_prefix_tokens > 0 for req, _, _, _ in selected_prefill_records
        )
        if any_prefix_reuse:
            mixed_rows_full: list[ChunkRangeSpec] = []
            for req in selected_decode_reqs:
                start_tok = req.kv_valid_tokens if req.kv_valid_tokens >= 1 else req.prompt_tokens
                mixed_rows_full.append(
                    ChunkRangeSpec(
                        request_id=req.request_id,
                        row_type="decode",
                        start_token=start_tok,
                        query_len=1,
                        end_token=start_tok + 1,
                        total_prefill_tokens=start_tok + 1,
                        is_final_chunk=True,
                        is_recompute=False,
                        expected_request_generation=req.request_generation,
                        expected_table_version=req.expected_table_version,
                    )
                )
            for req, is_recomp, start_tok, q_len in selected_prefill_records:
                mixed_rows_full.append(
                    ChunkRangeSpec(
                        request_id=req.request_id,
                        row_type="recompute" if is_recomp else "prefill",
                        start_token=start_tok,
                        query_len=q_len,
                        end_token=req.prompt_tokens,
                        total_prefill_tokens=req.prompt_tokens,
                        is_final_chunk=True,
                        is_recompute=is_recomp,
                        expected_request_generation=req.request_generation,
                        expected_table_version=req.expected_table_version,
                    )
                )
            mixed_group_full = (
                ExecutionGroupSpec(
                    group_id=f"step-{snapshot.step_id}-mixed",
                    kind="mixed",
                    request_ids=tuple(row.request_id for row in mixed_rows_full),
                    query_tokens_per_request=tuple(row.query_len for row in mixed_rows_full),
                    total_compute_tokens=tokens_used,
                )
                if mixed_rows_full
                else None
            )
            final_decisions = [
                DecisionRecord(
                    rec.request_id,
                    rec.selected,
                    "mixed" if (rec.selected and rec.group_kind is not None) else rec.group_kind,
                    rec.reason,
                    rec.compute_tokens,
                )
                for rec in decisions
            ]
            ordered_decisions = tuple(sorted(final_decisions, key=lambda item: item.request_id))
            return SchedulePlanV1(
                schema_version=1,
                policy=budget.scheduler_policy,
                snapshot_version=snapshot.snapshot_version,
                step_id=snapshot.step_id,
                decode_group=None,
                prefill_group=None,
                decisions=ordered_decisions,
                budget_tokens_used=tokens_used,
                prefill_tokens_used=prefill_tokens_used,
                active_sequences_planned=len(mixed_rows_full),
                preemption_intents=tuple(preemption_intents),
                preemption_selection=preemption_selection,
                prefill_mode="full",
                mixed_group=mixed_group_full,
                mixed_rows=tuple(mixed_rows_full),
                prefix_index_mode=budget.prefix_index_mode,
                prefix_tiebreak=budget.prefix_tiebreak,
                prefix_eviction_intents=tuple(prefix_eviction_intents),
            )

        decode_group = (
            ExecutionGroupSpec(
                group_id=f"step-{snapshot.step_id}-decode",
                kind="decode",
                request_ids=tuple(decode_ids),
                query_tokens_per_request=tuple(decode_queries),
                total_compute_tokens=sum(decode_queries),
            )
            if decode_ids
            else None
        )
        prefill_group = (
            ExecutionGroupSpec(
                group_id=f"step-{snapshot.step_id}-prefill",
                kind="full_prefill",
                request_ids=tuple(prefill_ids),
                query_tokens_per_request=tuple(prefill_queries),
                total_compute_tokens=sum(prefill_queries),
            )
            if prefill_ids
            else None
        )
        ordered_decisions = tuple(sorted(decisions, key=lambda item: item.request_id))
        return SchedulePlanV1(
            schema_version=1,
            policy=budget.scheduler_policy,
            snapshot_version=snapshot.snapshot_version,
            step_id=snapshot.step_id,
            decode_group=decode_group,
            prefill_group=prefill_group,
            decisions=ordered_decisions,
            budget_tokens_used=tokens_used,
            prefill_tokens_used=prefill_tokens_used,
            active_sequences_planned=len(decode_ids) + len(prefill_ids),
            preemption_intents=tuple(preemption_intents),
            preemption_selection=preemption_selection,
            prefix_index_mode=budget.prefix_index_mode,
            prefix_tiebreak=budget.prefix_tiebreak,
            prefix_eviction_intents=tuple(prefix_eviction_intents),
        )

    def _plan_chunked(self, snapshot: EngineSnapshot, budget: StepBudgetV1) -> SchedulePlanV1:
        chunk_size = budget.chunk_size_tokens
        assert chunk_size is not None

        tokens_used = 0
        prefill_tokens_used = 0
        free_slots = snapshot.free_contiguous_slots
        free_pages = snapshot.free_kv_pages
        page_size = snapshot.page_size_tokens
        held_active_count = len(snapshot.active_decode) + len(snapshot.preempt_pending)

        decisions: list[DecisionRecord] = []
        mixed_rows: list[ChunkRangeSpec] = []
        decode_reserved_ids: list[str] = []
        decode_deferred_ids: list[str] = []
        decode_defer_reasons: list[tuple[str, str]] = []

        for req in snapshot.preempt_pending:
            reason = (
                DecisionReasonV1.DEFERRED_CANCEL_PENDING.value
                if (req.cancel_requested or req.phase == "CANCEL_PENDING")
                else DecisionReasonV1.DEFERRED_PREEMPT_PENDING.value
            )
            decisions.append(DecisionRecord(req.request_id, False, None, reason, 0))

        eligible_decode_all: list[RequestSnapshot] = []
        active_recomputing_raw: list[RequestSnapshot] = []
        active_prefilling_raw: list[RequestSnapshot] = []
        for req in sorted(snapshot.active_decode, key=lambda item: (item.enqueue_seq_no, item.request_id)):
            if req.cancel_requested or req.phase == "CANCEL_PENDING":
                decisions.append(
                    DecisionRecord(req.request_id, False, None, DecisionReasonV1.DEFERRED_CANCEL_PENDING.value, 0)
                )
            elif req.phase == "PREEMPT_PENDING":
                decisions.append(
                    DecisionRecord(req.request_id, False, None, DecisionReasonV1.DEFERRED_PREEMPT_PENDING.value, 0)
                )
            elif req.phase == "RECOMPUTING" or (req.phase == "PREFILLING" and req.is_recomputing):
                active_recomputing_raw.append(req)
            elif req.phase == "PREFILLING":
                active_prefilling_raw.append(req)
            else:
                eligible_decode_all.append(req)

        eligible_preempted: list[RequestSnapshot] = []
        for req in snapshot.preempted:
            if req.cancel_requested or req.phase == "CANCEL_PENDING":
                decisions.append(
                    DecisionRecord(req.request_id, False, None, DecisionReasonV1.DEFERRED_CANCEL_PENDING.value, 0)
                )
            else:
                eligible_preempted.append(req)

        eligible_waiting: list[RequestSnapshot] = []
        for req in snapshot.waiting:
            if req.cancel_requested or req.phase == "CANCEL_PENDING":
                decisions.append(
                    DecisionRecord(req.request_id, False, None, DecisionReasonV1.DEFERRED_CANCEL_PENDING.value, 0)
                )
            else:
                eligible_waiting.append(req)

        ordered_active_recomputing = self._order_queue(active_recomputing_raw, budget)
        ordered_active_prefilling = self._order_queue(active_prefilling_raw, budget)
        ordered_preempted = self._order_queue(eligible_preempted, budget)
        ordered_waiting = self._order_queue(eligible_waiting, budget)

        def _eff_committed(req: RequestSnapshot) -> int:
            if budget.prefix_index_mode == "radix":
                return max(req.committed_context_tokens, req.reusable_prefix_tokens)
            return req.committed_context_tokens

        def _eff_allocated(req: RequestSnapshot) -> int:
            if budget.prefix_index_mode == "radix" and page_size is not None:
                return max(req.allocated_kv_pages, req.reusable_prefix_tokens // page_size)
            return req.allocated_kv_pages

        in_progress_reserved_by_id: dict[str, int] = {}
        if free_pages is not None and page_size is not None:
            for req in (*ordered_active_recomputing, *ordered_active_prefilling):
                needed_total = math.ceil(req.prompt_tokens / page_size)
                in_progress_reserved_by_id[req.request_id] = max(0, needed_total - _eff_allocated(req))
        in_progress_reserved_pages = sum(in_progress_reserved_by_id.values())

        remaining_evictable = (
            sorted(snapshot.evictable_prefix_candidates, key=lambda item: (item[2], item[0]))
            if budget.prefix_eviction_policy == "lru_leaf_v1" and free_pages is not None
            else []
        )
        prefix_eviction_intents: list[PrefixEvictionPlanItem] = []

        def _evict_prefix_for_deficit(deficit_pages: int) -> int:
            nonlocal free_pages
            if (
                deficit_pages <= 0
                or free_pages is None
                or budget.prefix_eviction_policy != "lru_leaf_v1"
                or not remaining_evictable
            ):
                return 0
            evicted = 0
            while evicted < deficit_pages and remaining_evictable:
                extent_id, num_pages, _lru_seq = remaining_evictable.pop(0)
                prefix_eviction_intents.append(
                    PrefixEvictionPlanItem(
                        extent_id=extent_id,
                        num_pages=num_pages,
                        expected_index_version=snapshot.prefix_index_version,
                    )
                )
                free_pages += num_pages
                evicted += num_pages
            return evicted

        preemption_intents: list[PreemptionIntentV1] = []
        preemption_selection: PreemptionSelectionResult | None = None
        selected_victim_ids: set[str] = set()

        if free_pages is not None:
            decode_runnable = [req for req in eligible_decode_all if not req.stepped_this_cycle]
            needed_decode_pages = sum(1 for req in decode_runnable if req.needs_decode_page)
            if needed_decode_pages > free_pages:
                _evict_prefix_for_deficit(needed_decode_pages - free_pages)

        if budget.preemption_mode == "recompute" and free_pages is not None:
            policy = PreemptionPolicy(
                policy_version=budget.victim_policy,
                max_preemptions_per_request=budget.max_preemptions_per_request,
                min_residency_steps=budget.min_residency_steps,
                max_prefill_tokens_per_step=budget.max_prefill_tokens_per_step,
                allow_long_history_recompute=True,
            )
            candidates = tuple(self._to_victim_candidate(req) for req in eligible_decode_all)
            req_by_id = {req.request_id: req for req in eligible_decode_all}

            # 1. Active decode growth pressure
            decode_runnable = [req for req in eligible_decode_all if not req.stepped_this_cycle]
            needed_decode_pages = sum(1 for req in decode_runnable if req.needs_decode_page)
            if needed_decode_pages > free_pages:
                probe = policy.select_victims(candidates, required_pages=1, reason="ACTIVE_DECODE_KV_PRESSURE")
                eligible_evals = [ev for ev in probe.candidates if ev.eligible and ev.reclaimable_pages > 0]
                if not eligible_evals:
                    preemption_selection = PreemptionSelectionResult(
                        policy_version=policy.policy_version,
                        required_pages=needed_decode_pages - free_pages,
                        selected_intents=(),
                        candidates=probe.candidates,
                        estimated_reclaimed_pages=0,
                        satisfied=False,
                        reason="NO_ELIGIBLE_VICTIM",
                    )
                else:
                    reclaimed_pages = 0
                    remaining_needed = needed_decode_pages
                    chosen_intents: list[PreemptionIntentV1] = []
                    for ev in eligible_evals:
                        if remaining_needed <= free_pages + reclaimed_pages:
                            break
                        cand_req = req_by_id[ev.request_id]
                        drops_need = 1 if (not cand_req.stepped_this_cycle and cand_req.needs_decode_page) else 0
                        if remaining_needed - drops_need <= 0:
                            continue
                        assert ev.victim_key is not None
                        deficit = max(1, remaining_needed - (free_pages + reclaimed_pages))
                        chosen_intents.append(
                            PreemptionIntentV1(
                                request_id=cand_req.request_id,
                                expected_request_generation=cand_req.request_generation,
                                expected_table_version=cand_req.expected_table_version,
                                victim_key=ev.victim_key,
                                required_pages=deficit,
                                reclaimable_handles=cand_req.reclaimable_handles,
                                reason="ACTIVE_DECODE_KV_PRESSURE",
                                policy_version=policy.policy_version,
                            )
                        )
                        selected_victim_ids.add(cand_req.request_id)
                        reclaimed_pages += ev.reclaimable_pages
                        remaining_needed -= drops_need
                    satisfied = bool(chosen_intents) and remaining_needed <= free_pages + reclaimed_pages
                    preemption_intents = chosen_intents
                    preemption_selection = PreemptionSelectionResult(
                        policy_version=policy.policy_version,
                        required_pages=needed_decode_pages - free_pages,
                        selected_intents=tuple(chosen_intents),
                        candidates=probe.candidates,
                        estimated_reclaimed_pages=reclaimed_pages,
                        satisfied=satisfied,
                        reason=(
                            "VICTIM_SELECTED"
                            if satisfied
                            else ("NO_ELIGIBLE_VICTIM" if not chosen_intents else "INSUFFICIENT_ELIGIBLE_PAGES")
                        ),
                    )

            # 2. Active RECOMPUTING / PREFILLING page deficit
            if not preemption_intents and preemption_selection is None:
                in_progress_reqs = [
                    *((req, True) for req in ordered_active_recomputing),
                    *((req, False) for req in ordered_active_prefilling),
                ]
                for req, is_recomp in in_progress_reqs:
                    eff_committed = _eff_committed(req)
                    eff_allocated = _eff_allocated(req)
                    if eff_committed >= req.prompt_tokens:
                        continue
                    if page_size is not None:
                        min_needed = max(
                            0,
                            math.ceil((eff_committed + 1) / page_size) - eff_allocated,
                        )
                    else:
                        min_needed = 1 if (eff_allocated == 0 and free_pages == 0) else 0
                    if min_needed > free_pages:
                        _evict_prefix_for_deficit(min_needed - free_pages)
                        if min_needed > free_pages:
                            deficit = min_needed - free_pages
                            sel = policy.select_victims(
                                candidates,
                                required_pages=deficit,
                                reason="PREEMPTED_RESUME_KV_PRESSURE" if is_recomp else "IN_PROGRESS_PREFILL_KV_PRESSURE",
                            )
                            preemption_selection = sel
                            if sel.satisfied:
                                preemption_intents = list(sel.selected_intents)
                                selected_victim_ids.update(intent.request_id for intent in sel.selected_intents)
                            break

            # 3. Higher-priority PREEMPTED or aged WAITING admission pressure
            if not preemption_intents and preemption_selection is None:
                has_runnable_decode = any(not req.stepped_this_cycle for req in eligible_decode_all)
                for req in ordered_preempted:
                    if (
                        req.waiting_steps >= budget.aging_threshold_steps
                        or not budget.decode_protection
                        or not has_runnable_decode
                    ):
                        if page_size is not None:
                            eff_committed = _eff_committed(req)
                            eff_allocated = _eff_allocated(req)
                            min_for_req = max(
                                0,
                                math.ceil((eff_committed + 1) / page_size) - eff_allocated,
                            )
                            if free_pages < in_progress_reserved_pages + min_for_req:
                                _evict_prefix_for_deficit((in_progress_reserved_pages + min_for_req) - free_pages)
                                if free_pages < in_progress_reserved_pages + min_for_req:
                                    deficit = (in_progress_reserved_pages + min_for_req) - free_pages
                                    sel = policy.select_victims(
                                        candidates,
                                        required_pages=deficit,
                                        reason="PREEMPTED_RESUME_KV_PRESSURE",
                                    )
                                    preemption_selection = sel
                                    if sel.satisfied:
                                        preemption_intents = list(sel.selected_intents)
                                        selected_victim_ids.update(intent.request_id for intent in sel.selected_intents)
                                    break
                        elif req.required_kv_pages > free_pages:
                            _evict_prefix_for_deficit(req.required_kv_pages - free_pages)
                            if req.required_kv_pages > free_pages:
                                deficit = req.required_kv_pages - free_pages
                                sel = policy.select_victims(
                                    candidates,
                                    required_pages=deficit,
                                    reason="PREEMPTED_RESUME_KV_PRESSURE",
                                )
                                preemption_selection = sel
                                if sel.satisfied:
                                    preemption_intents = list(sel.selected_intents)
                                    selected_victim_ids.update(intent.request_id for intent in sel.selected_intents)
                                break

            if not preemption_intents and preemption_selection is None:
                for req in ordered_waiting:
                    if (
                        req.waiting_steps >= budget.aging_threshold_steps or not budget.decode_protection
                    ) and held_active_count < budget.max_active_sequences:
                        if page_size is not None:
                            eff_committed = _eff_committed(req)
                            eff_allocated = _eff_allocated(req)
                            min_for_req = max(
                                0,
                                math.ceil((eff_committed + 1) / page_size) - eff_allocated,
                            )
                            if free_pages < in_progress_reserved_pages + min_for_req:
                                _evict_prefix_for_deficit((in_progress_reserved_pages + min_for_req) - free_pages)
                                if free_pages < in_progress_reserved_pages + min_for_req:
                                    deficit = (in_progress_reserved_pages + min_for_req) - free_pages
                                    sel = policy.select_victims(
                                        candidates,
                                        required_pages=deficit,
                                        reason="AGED_WAITING_KV_PRESSURE",
                                    )
                                    preemption_selection = sel
                                    if sel.satisfied:
                                        preemption_intents = list(sel.selected_intents)
                                        selected_victim_ids.update(intent.request_id for intent in sel.selected_intents)
                                    break
                        elif req.required_kv_pages > free_pages:
                            _evict_prefix_for_deficit(req.required_kv_pages - free_pages)
                            if req.required_kv_pages > free_pages:
                                deficit = req.required_kv_pages - free_pages
                                sel = policy.select_victims(
                                    candidates,
                                    required_pages=deficit,
                                    reason="AGED_WAITING_KV_PRESSURE",
                                )
                                preemption_selection = sel
                                if sel.satisfied:
                                    preemption_intents = list(sel.selected_intents)
                                    selected_victim_ids.update(intent.request_id for intent in sel.selected_intents)
                                break

        eligible_decode: list[RequestSnapshot] = []
        for req in eligible_decode_all:
            if req.request_id in selected_victim_ids:
                decisions.append(
                    DecisionRecord(req.request_id, False, None, DecisionReasonV1.PREEMPTED_AS_VICTIM.value, 0)
                )
                held_active_count = max(0, held_active_count - 1)
            else:
                eligible_decode.append(req)

        no_victim_available = preemption_selection is not None and not preemption_selection.satisfied
        kv_defer_reason = (
            DecisionReasonV1.NO_ELIGIBLE_VICTIM.value
            if no_victim_available
            else DecisionReasonV1.DEFERRED_KV_CAPACITY.value
        )

        def _can_fit_one_token(req: RequestSnapshot, *, is_new_admission: bool) -> bool:
            eff_committed = _eff_committed(req)
            eff_allocated = _eff_allocated(req)
            if req.prompt_tokens - eff_committed < 1:
                return False
            if is_new_admission:
                if held_active_count >= budget.max_active_sequences:
                    return False
                if not req.has_contiguous_slot and free_slots < 1:
                    return False
            if free_pages is not None:
                if page_size is not None:
                    min_pages = max(
                        0,
                        math.ceil((eff_committed + 1) / page_size) - eff_allocated,
                    )
                    usable = max(0, free_pages - in_progress_reserved_pages) if is_new_admission else free_pages
                    if usable < min_pages or (min_pages > 0 and free_pages == 0):
                        return False
                else:
                    if is_new_admission and free_pages < req.required_kv_pages:
                        return False
                    if not is_new_admission and free_pages == 0 and eff_allocated == 0:
                        return False
            return True

        def _schedule_decode_chunked(*, decode_budget_cap: int, fairness_active: bool) -> None:
            nonlocal tokens_used, free_pages
            sel_reason = (
                DecisionReasonV1.SELECTED_DECODE_PROTECTION.value
                if budget.decode_protection
                else DecisionReasonV1.SELECTED_FCFS.value
            )
            for req in eligible_decode:
                if req.stepped_this_cycle:
                    decisions.append(DecisionRecord(req.request_id, True, None, sel_reason, 0))
                    continue
                if free_pages is not None and req.needs_decode_page and free_pages < 1:
                    decisions.append(DecisionRecord(req.request_id, False, None, kv_defer_reason, 0))
                    decode_deferred_ids.append(req.request_id)
                    decode_defer_reasons.append((req.request_id, kv_defer_reason))
                    continue
                if len(mixed_rows) >= budget.max_active_sequences:
                    reason = DecisionReasonV1.DEFERRED_MAX_SEQUENCES.value
                    decisions.append(DecisionRecord(req.request_id, False, None, reason, 0))
                    decode_deferred_ids.append(req.request_id)
                    decode_defer_reasons.append((req.request_id, reason))
                    continue
                if tokens_used + 1 > decode_budget_cap:
                    reason = (
                        DecisionReasonV1.DEFERRED_FAIRNESS_RESERVATION.value
                        if fairness_active
                        else DecisionReasonV1.DEFERRED_TOKEN_BUDGET.value
                    )
                    decisions.append(DecisionRecord(req.request_id, False, None, reason, 0))
                    decode_deferred_ids.append(req.request_id)
                    decode_defer_reasons.append((req.request_id, reason))
                    continue
                if free_pages is not None and req.needs_decode_page:
                    free_pages -= 1
                tokens_used += 1
                start_tok = req.kv_valid_tokens if req.kv_valid_tokens >= 1 else req.prompt_tokens
                mixed_rows.append(
                    ChunkRangeSpec(
                        request_id=req.request_id,
                        row_type="decode",
                        start_token=start_tok,
                        query_len=1,
                        end_token=start_tok + 1,
                        total_prefill_tokens=start_tok + 1,
                        is_final_chunk=True,
                        is_recompute=False,
                        expected_request_generation=req.request_generation,
                        expected_table_version=req.expected_table_version,
                    )
                )
                decode_reserved_ids.append(req.request_id)
                decisions.append(DecisionRecord(req.request_id, True, "mixed", sel_reason, 1))

        preempted_blocked_reason: str | None = None

        def _schedule_chunk_queue(
            items: list[RequestSnapshot],
            *,
            row_type: Literal["prefill", "recompute"],
            is_new_admission: bool,
            track_preempted_block: bool = False,
            respect_preempted_block: bool = False,
            only_aged: bool = False,
            skip_aged: bool = False,
        ) -> None:
            nonlocal tokens_used, prefill_tokens_used, free_slots, free_pages
            nonlocal held_active_count, in_progress_reserved_pages, preempted_blocked_reason

            aged_blocked_reason: str | None = None
            is_recompute_row = row_type == "recompute"

            for req in items:
                is_aged = (
                    budget.scheduler_policy == "fcfs_aging_v1"
                    and req.waiting_steps >= budget.aging_threshold_steps
                )
                if only_aged and not is_aged:
                    continue
                if skip_aged and is_aged:
                    continue
                if respect_preempted_block and preempted_blocked_reason is not None:
                    decisions.append(DecisionRecord(req.request_id, False, None, preempted_blocked_reason, 0))
                    continue
                if aged_blocked_reason is not None and not is_aged:
                    decisions.append(DecisionRecord(req.request_id, False, None, aged_blocked_reason, 0))
                    continue

                eff_committed = _eff_committed(req)
                eff_allocated = _eff_allocated(req)
                remaining_prompt = req.prompt_tokens - eff_committed
                if remaining_prompt < 1:
                    decisions.append(
                        DecisionRecord(req.request_id, False, None, DecisionReasonV1.DEFERRED_TOKEN_BUDGET.value, 0)
                    )
                    continue

                defer_reason: str | None = None
                if is_new_admission and held_active_count >= budget.max_active_sequences:
                    defer_reason = DecisionReasonV1.DEFERRED_MAX_SEQUENCES.value
                elif is_new_admission and not req.has_contiguous_slot and free_slots < 1:
                    defer_reason = DecisionReasonV1.DEFERRED_CONTIGUOUS_CAPACITY.value

                remaining_step_budget = budget.max_step_tokens - tokens_used
                remaining_prefill_limit = budget.max_prefill_tokens_per_step - prefill_tokens_used
                remaining_prefill_budget = min(remaining_step_budget, remaining_prefill_limit)

                usable_pages = 0
                if defer_reason is None and free_pages is not None:
                    if page_size is not None:
                        usable_pages = (
                            max(0, free_pages - in_progress_reserved_pages)
                            if is_new_admission
                            else free_pages
                        )
                        if (
                            remaining_step_budget > 0
                            and remaining_prefill_limit > 0
                            and budget.prefix_eviction_policy == "lru_leaf_v1"
                            and remaining_evictable
                        ):
                            desired_q = min(chunk_size, remaining_prompt, remaining_prefill_budget)
                            desired_total = math.ceil((eff_committed + desired_q) / page_size)
                            desired_add = max(0, desired_total - eff_allocated)
                            if usable_pages < desired_add or (desired_add > 0 and free_pages == 0):
                                deficit = max(
                                    desired_add - usable_pages,
                                    1 if (desired_add > 0 and free_pages == 0) else 0,
                                )
                                _evict_prefix_for_deficit(deficit)
                                usable_pages = (
                                    max(0, free_pages - in_progress_reserved_pages)
                                    if is_new_admission
                                    else free_pages
                                )
                        min_total_pages = math.ceil((eff_committed + 1) / page_size)
                        min_additional = max(0, min_total_pages - eff_allocated)
                        if usable_pages < min_additional or (min_additional > 0 and free_pages == 0):
                            defer_reason = kv_defer_reason
                    else:
                        if (
                            remaining_step_budget > 0
                            and remaining_prefill_limit > 0
                            and budget.prefix_eviction_policy == "lru_leaf_v1"
                            and remaining_evictable
                        ):
                            if is_new_admission and free_pages < req.required_kv_pages:
                                _evict_prefix_for_deficit(req.required_kv_pages - free_pages)
                            elif not is_new_admission and free_pages == 0 and eff_allocated == 0:
                                _evict_prefix_for_deficit(1)
                        if is_new_admission and free_pages < req.required_kv_pages:
                            defer_reason = kv_defer_reason
                        elif not is_new_admission and free_pages == 0 and eff_allocated == 0:
                            defer_reason = kv_defer_reason

                if defer_reason is None:
                    if remaining_step_budget <= 0:
                        defer_reason = DecisionReasonV1.DEFERRED_TOKEN_BUDGET.value
                    elif remaining_prefill_limit <= 0:
                        defer_reason = DecisionReasonV1.DEFERRED_PREFILL_LIMIT.value

                q_len = 0
                additional_pages = 0
                if defer_reason is None:
                    q_len = min(chunk_size, remaining_prompt, remaining_prefill_budget)
                    if free_pages is not None and page_size is not None:
                        needed_total_pages = math.ceil((eff_committed + q_len) / page_size)
                        additional_pages = max(0, needed_total_pages - eff_allocated)
                        if usable_pages < additional_pages:
                            max_fit_tokens = (
                                (eff_allocated + usable_pages) * page_size
                                - eff_committed
                            )
                            if max_fit_tokens >= 1:
                                q_len = min(q_len, max_fit_tokens)
                                needed_total_pages = math.ceil((eff_committed + q_len) / page_size)
                                additional_pages = max(0, needed_total_pages - eff_allocated)
                            else:
                                defer_reason = kv_defer_reason

                if defer_reason is not None:
                    decisions.append(DecisionRecord(req.request_id, False, None, defer_reason, 0))
                    if track_preempted_block and preempted_blocked_reason is None:
                        preempted_blocked_reason = defer_reason
                    if is_aged and aged_blocked_reason is None:
                        aged_blocked_reason = defer_reason
                    continue

                tokens_used += q_len
                prefill_tokens_used += q_len
                if is_new_admission:
                    if not req.has_contiguous_slot and free_slots > 0:
                        free_slots -= 1
                    held_active_count += 1
                if free_pages is not None:
                    if page_size is not None:
                        free_pages -= additional_pages
                        if not is_new_admission:
                            rem_res = in_progress_reserved_by_id.get(req.request_id, 0)
                            dec = min(rem_res, additional_pages)
                            in_progress_reserved_by_id[req.request_id] = rem_res - dec
                            in_progress_reserved_pages -= dec
                        else:
                            new_total_pages = math.ceil(req.prompt_tokens / page_size)
                            new_rem = max(0, new_total_pages - (eff_allocated + additional_pages))
                            in_progress_reserved_pages += new_rem
                    elif is_new_admission:
                        free_pages = max(0, free_pages - req.required_kv_pages)

                start_tok = eff_committed
                end_tok = start_tok + q_len
                mixed_rows.append(
                    ChunkRangeSpec(
                        request_id=req.request_id,
                        row_type=row_type,
                        start_token=start_tok,
                        query_len=q_len,
                        end_token=end_tok,
                        total_prefill_tokens=req.prompt_tokens,
                        is_final_chunk=(end_tok == req.prompt_tokens),
                        is_recompute=is_recompute_row,
                        expected_request_generation=req.request_generation,
                        expected_table_version=req.expected_table_version,
                    )
                )
                if is_recompute_row:
                    selected_reason = (
                        DecisionReasonV1.SELECTED_RECOMPUTE_CHUNK_AGING.value
                        if is_aged
                        else DecisionReasonV1.SELECTED_RECOMPUTE_CHUNK.value
                    )
                else:
                    selected_reason = (
                        DecisionReasonV1.SELECTED_PREFILL_CHUNK_AGING.value
                        if is_aged
                        else DecisionReasonV1.SELECTED_PREFILL_CHUNK.value
                    )
                decisions.append(DecisionRecord(req.request_id, True, "mixed", selected_reason, q_len))

        if budget.decode_protection:
            aged_candidate: RequestSnapshot | None = None
            if budget.scheduler_policy == "fcfs_aging_v1":
                for req, is_new in (
                    *((r, False) for r in ordered_active_recomputing),
                    *((r, False) for r in ordered_active_prefilling),
                    *((r, True) for r in ordered_preempted),
                    *((r, True) for r in ordered_waiting),
                ):
                    if req.waiting_steps >= budget.aging_threshold_steps and _can_fit_one_token(
                        req, is_new_admission=is_new
                    ):
                        aged_candidate = req
                        break

            sim_free_pages = free_pages
            runnable_decode_count = 0
            for req in eligible_decode:
                if req.stepped_this_cycle:
                    continue
                if sim_free_pages is not None and req.needs_decode_page and sim_free_pages < 1:
                    continue
                if runnable_decode_count >= budget.max_active_sequences:
                    break
                if sim_free_pages is not None and req.needs_decode_page:
                    sim_free_pages -= 1
                runnable_decode_count += 1

            fairness_floor = 0
            if aged_candidate is not None and budget.max_step_tokens - runnable_decode_count < 1:
                aged_remaining = aged_candidate.prompt_tokens - _eff_committed(aged_candidate)
                fairness_floor = (
                    1
                    if budget.max_step_tokens == 1
                    else min(
                        chunk_size,
                        aged_remaining,
                        budget.max_prefill_tokens_per_step,
                        max(1, budget.max_step_tokens // 2),
                    )
                )
            decode_budget_cap = budget.max_step_tokens - fairness_floor

            _schedule_decode_chunked(decode_budget_cap=decode_budget_cap, fairness_active=fairness_floor > 0)
            _schedule_chunk_queue(ordered_active_recomputing, row_type="recompute", is_new_admission=False)
            _schedule_chunk_queue(ordered_active_prefilling, row_type="prefill", is_new_admission=False)
            _schedule_chunk_queue(
                ordered_preempted, row_type="recompute", is_new_admission=True, track_preempted_block=True
            )
            _schedule_chunk_queue(
                ordered_waiting, row_type="prefill", is_new_admission=True, respect_preempted_block=True
            )
        else:
            _schedule_chunk_queue(
                ordered_active_recomputing, row_type="recompute", is_new_admission=False, only_aged=True
            )
            _schedule_chunk_queue(
                ordered_active_prefilling, row_type="prefill", is_new_admission=False, only_aged=True
            )
            _schedule_chunk_queue(
                ordered_preempted,
                row_type="recompute",
                is_new_admission=True,
                track_preempted_block=True,
                only_aged=True,
            )
            _schedule_chunk_queue(
                ordered_waiting,
                row_type="prefill",
                is_new_admission=True,
                respect_preempted_block=True,
                only_aged=True,
            )
            _schedule_decode_chunked(decode_budget_cap=budget.max_step_tokens, fairness_active=False)
            _schedule_chunk_queue(
                ordered_active_recomputing, row_type="recompute", is_new_admission=False, skip_aged=True
            )
            _schedule_chunk_queue(
                ordered_active_prefilling, row_type="prefill", is_new_admission=False, skip_aged=True
            )
            _schedule_chunk_queue(
                ordered_preempted,
                row_type="recompute",
                is_new_admission=True,
                track_preempted_block=True,
                skip_aged=True,
            )
            _schedule_chunk_queue(
                ordered_waiting,
                row_type="prefill",
                is_new_admission=True,
                respect_preempted_block=True,
                skip_aged=True,
            )

        mixed_group = (
            ExecutionGroupSpec(
                group_id=f"step-{snapshot.step_id}-mixed",
                kind="mixed",
                request_ids=tuple(row.request_id for row in mixed_rows),
                query_tokens_per_request=tuple(row.query_len for row in mixed_rows),
                total_compute_tokens=tokens_used,
            )
            if mixed_rows
            else None
        )
        chunk_policy = ChunkPolicyV1(
            prefill_mode=budget.prefill_mode,
            chunk_size_tokens=budget.chunk_size_tokens,
            decode_reservation_policy=budget.decode_reservation_policy,
        )
        decode_reservation = DecodeReservationV1(
            policy=budget.decode_reservation_policy,
            reserved_request_ids=tuple(decode_reserved_ids),
            reserved_tokens=len(decode_reserved_ids),
            deferred_request_ids=tuple(decode_deferred_ids),
            defer_reasons=tuple(decode_defer_reasons),
        )
        ordered_decisions = tuple(sorted(decisions, key=lambda item: item.request_id))
        return SchedulePlanV1(
            schema_version=1,
            policy=budget.scheduler_policy,
            snapshot_version=snapshot.snapshot_version,
            step_id=snapshot.step_id,
            decode_group=None,
            prefill_group=None,
            decisions=ordered_decisions,
            budget_tokens_used=tokens_used,
            prefill_tokens_used=prefill_tokens_used,
            active_sequences_planned=len(mixed_rows),
            preemption_intents=tuple(preemption_intents),
            preemption_selection=preemption_selection,
            prefill_mode="chunked",
            mixed_group=mixed_group,
            mixed_rows=tuple(mixed_rows),
            decode_reservation=decode_reservation,
            chunk_policy=chunk_policy,
            prefix_index_mode=budget.prefix_index_mode,
            prefix_tiebreak=budget.prefix_tiebreak,
            prefix_eviction_intents=tuple(prefix_eviction_intents),
        )
