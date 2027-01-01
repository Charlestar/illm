"""V0.3 metadata-only event envelope for continuous batching and scheduling."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from types import MappingProxyType
from typing import Any, Mapping, cast

from illm.canonical import canonical_json_text
from illm.domain.errors import ErrorCode, IllmError, TERMINAL_OUTCOMES
from illm.domain.streaming_events import thaw_metadata, validate_metadata


EVENT_ENVELOPE_VERSION_V03 = 1
EVENT_CATALOG_V03 = "illm-batched-v03-v1"
EVENT_FIELDS_V03 = {
    "event_envelope_version",
    "event_catalog",
    "producer",
    "producer_seq_no",
    "monotonic_ns",
    "clock_domain",
    "kind",
    "kind_code",
    "replay_critical",
    "payload",
}

__all__ = [
    "BatchedEvent",
    "BatchedEventKind",
    "EVENT_CATALOG_V03",
    "EVENT_ENVELOPE_VERSION_V03",
    "FOUR_FIELD_OWNERSHIP_KEYS",
    "REQUIRED_PAYLOAD_FIELDS_V03",
    "validate_four_field_ownership_mapping",
    "validate_no_forbidden_v06_keys",
    "validate_no_forbidden_v07_keys",
]


class BatchedEventKind(IntEnum):
    """Codes are new in V0.3 and must never overlap V0.0-V0.2 catalogs."""

    REQUEST_ENQUEUED = 3000
    REQUEST_REJECTED = 3001
    REQUEST_ACCEPTED = 3002
    REQUEST_PHASE_CHANGED = 3003
    REQUEST_FIRST_TOKEN = 3004
    REQUEST_OUTPUT_CHUNK = 3005
    REQUEST_COMPLETED = 3006
    REQUEST_CANCEL_REQUESTED = 3007
    REQUEST_CANCELLED = 3008
    REQUEST_FAILED = 3009
    REQUEST_TERMINAL_DECIDED = 3010

    ENGINE_OVERLOADED = 3100
    ENGINE_OVERLOAD_RECOVERED = 3101
    ENGINE_DRAINING = 3102

    SCHEDULER_STEP = 3200
    SCHEDULER_BATCH_FORMED = 3201
    SCHEDULER_REQUEST_SELECTED = 3202
    SCHEDULER_REQUEST_DEFERRED = 3203
    SCHEDULER_PLAN_ROLLED_BACK = 3204
    SCHEDULER_DECODE_BUDGET_RESERVED = 3205
    SCHEDULER_PREFILL_CHUNK_PLANNED = 3206
    SCHEDULER_CHUNK_DEFERRED = 3207
    SCHEDULER_CHUNK_COMMITTED = 3208
    SCHEDULER_CHUNK_ABORTED = 3209
    ATTENTION_PLAN_V2_BUILT = 3210

    KV_SLOT_ACQUIRED = 3300
    KV_SLOT_RELEASED = 3301
    KV_PREFIX_LOOKUP = 3310
    KV_REQUEST_LEASE_ACQUIRED = 3311
    KV_REQUEST_LEASE_RELEASED = 3312
    KV_INFLIGHT_ACCESS_STARTED = 3313
    KV_INFLIGHT_ACCESS_FINISHED = 3314
    KV_PREFIX_INSERTED = 3315
    KV_INDEX_ENTRY_REMOVED = 3316
    KV_CACHE_OWNER_CLEARED = 3317
    KV_PAGE_EVICTED = 3318
    KV_SNAPSHOT = 3319

    QUEUE_COUNTER = 3400
    CAPTURE_TRUNCATED = 3401

    OPTIMIZATION_SELECTED = 3500
    CANDIDATE_DISPATCHED = 3501
    CANDIDATE_FALLBACK = 3502
    CANDIDATE_ERROR = 3503
    STUDY_RUN_STARTED = 3504
    STUDY_RUN_FINISHED = 3505
    OPTIMIZATION_OUTCOME = 3506
    EXTERNAL_GAP_RUN_STARTED = 3507
    EXTERNAL_GAP_RUN_FINISHED = 3508

    @property
    def wire_name(self) -> str:
        return _WIRE_NAMES[self]

    @property
    def replay_critical(self) -> bool:
        return self in _REPLAY_CRITICAL_KINDS


_WIRE_NAMES: dict[BatchedEventKind, str] = {
    BatchedEventKind.REQUEST_ENQUEUED: "request.enqueued",
    BatchedEventKind.REQUEST_REJECTED: "request.rejected",
    BatchedEventKind.REQUEST_ACCEPTED: "request.accepted",
    BatchedEventKind.REQUEST_PHASE_CHANGED: "request.phase_changed",
    BatchedEventKind.REQUEST_FIRST_TOKEN: "request.first_token",
    BatchedEventKind.REQUEST_OUTPUT_CHUNK: "request.output_chunk",
    BatchedEventKind.REQUEST_COMPLETED: "request.completed",
    BatchedEventKind.REQUEST_CANCEL_REQUESTED: "request.cancel_requested",
    BatchedEventKind.REQUEST_CANCELLED: "request.cancelled",
    BatchedEventKind.REQUEST_FAILED: "request.failed",
    BatchedEventKind.REQUEST_TERMINAL_DECIDED: "request.terminal_decided",
    BatchedEventKind.ENGINE_OVERLOADED: "engine.overloaded",
    BatchedEventKind.ENGINE_OVERLOAD_RECOVERED: "engine.overload_recovered",
    BatchedEventKind.ENGINE_DRAINING: "engine.draining",
    BatchedEventKind.SCHEDULER_STEP: "scheduler.step",
    BatchedEventKind.SCHEDULER_BATCH_FORMED: "scheduler.batch_formed",
    BatchedEventKind.SCHEDULER_REQUEST_SELECTED: "scheduler.request_selected",
    BatchedEventKind.SCHEDULER_REQUEST_DEFERRED: "scheduler.request_deferred",
    BatchedEventKind.SCHEDULER_PLAN_ROLLED_BACK: "scheduler.plan_rolled_back",
    BatchedEventKind.SCHEDULER_DECODE_BUDGET_RESERVED: "scheduler.decode_budget_reserved",
    BatchedEventKind.SCHEDULER_PREFILL_CHUNK_PLANNED: "scheduler.prefill_chunk_planned",
    BatchedEventKind.SCHEDULER_CHUNK_DEFERRED: "scheduler.chunk_deferred",
    BatchedEventKind.SCHEDULER_CHUNK_COMMITTED: "scheduler.chunk_committed",
    BatchedEventKind.SCHEDULER_CHUNK_ABORTED: "scheduler.chunk_aborted",
    BatchedEventKind.ATTENTION_PLAN_V2_BUILT: "attention.plan_v2_built",
    BatchedEventKind.KV_SLOT_ACQUIRED: "kv.slot_acquired",
    BatchedEventKind.KV_SLOT_RELEASED: "kv.slot_released",
    BatchedEventKind.KV_PREFIX_LOOKUP: "kv.prefix_lookup",
    BatchedEventKind.KV_REQUEST_LEASE_ACQUIRED: "kv.request_lease_acquired",
    BatchedEventKind.KV_REQUEST_LEASE_RELEASED: "kv.request_lease_released",
    BatchedEventKind.KV_INFLIGHT_ACCESS_STARTED: "kv.inflight_access_started",
    BatchedEventKind.KV_INFLIGHT_ACCESS_FINISHED: "kv.inflight_access_finished",
    BatchedEventKind.KV_PREFIX_INSERTED: "kv.prefix_inserted",
    BatchedEventKind.KV_INDEX_ENTRY_REMOVED: "kv.index_entry_removed",
    BatchedEventKind.KV_CACHE_OWNER_CLEARED: "kv.cache_owner_cleared",
    BatchedEventKind.KV_PAGE_EVICTED: "kv.page_evicted",
    BatchedEventKind.KV_SNAPSHOT: "kv.snapshot",
    BatchedEventKind.QUEUE_COUNTER: "queue.counter",
    BatchedEventKind.CAPTURE_TRUNCATED: "capture.truncated",
    BatchedEventKind.OPTIMIZATION_SELECTED: "optimization.selected",
    BatchedEventKind.CANDIDATE_DISPATCHED: "optimization.candidate_dispatched",
    BatchedEventKind.CANDIDATE_FALLBACK: "optimization.candidate_fallback",
    BatchedEventKind.CANDIDATE_ERROR: "optimization.candidate_error",
    BatchedEventKind.STUDY_RUN_STARTED: "study.run_started",
    BatchedEventKind.STUDY_RUN_FINISHED: "study.run_finished",
    BatchedEventKind.OPTIMIZATION_OUTCOME: "optimization.outcome",
    BatchedEventKind.EXTERNAL_GAP_RUN_STARTED: "external_gap.run_started",
    BatchedEventKind.EXTERNAL_GAP_RUN_FINISHED: "external_gap.run_finished",
}

_REPLAY_CRITICAL_KINDS = frozenset({
    BatchedEventKind.REQUEST_ENQUEUED,
    BatchedEventKind.REQUEST_ACCEPTED,
    BatchedEventKind.REQUEST_PHASE_CHANGED,
    BatchedEventKind.REQUEST_OUTPUT_CHUNK,
    BatchedEventKind.REQUEST_COMPLETED,
    BatchedEventKind.REQUEST_CANCELLED,
    BatchedEventKind.REQUEST_FAILED,
    BatchedEventKind.REQUEST_TERMINAL_DECIDED,
    BatchedEventKind.SCHEDULER_STEP,
    BatchedEventKind.SCHEDULER_BATCH_FORMED,
    BatchedEventKind.SCHEDULER_REQUEST_SELECTED,
    BatchedEventKind.SCHEDULER_REQUEST_DEFERRED,
    BatchedEventKind.SCHEDULER_PLAN_ROLLED_BACK,
    BatchedEventKind.SCHEDULER_DECODE_BUDGET_RESERVED,
    BatchedEventKind.SCHEDULER_PREFILL_CHUNK_PLANNED,
    BatchedEventKind.SCHEDULER_CHUNK_DEFERRED,
    BatchedEventKind.SCHEDULER_CHUNK_COMMITTED,
    BatchedEventKind.SCHEDULER_CHUNK_ABORTED,
    BatchedEventKind.ATTENTION_PLAN_V2_BUILT,
    BatchedEventKind.KV_SLOT_ACQUIRED,
    BatchedEventKind.KV_SLOT_RELEASED,
    BatchedEventKind.KV_PREFIX_LOOKUP,
    BatchedEventKind.KV_REQUEST_LEASE_ACQUIRED,
    BatchedEventKind.KV_REQUEST_LEASE_RELEASED,
    BatchedEventKind.KV_INFLIGHT_ACCESS_STARTED,
    BatchedEventKind.KV_INFLIGHT_ACCESS_FINISHED,
    BatchedEventKind.KV_PREFIX_INSERTED,
    BatchedEventKind.KV_INDEX_ENTRY_REMOVED,
    BatchedEventKind.KV_CACHE_OWNER_CLEARED,
    BatchedEventKind.KV_PAGE_EVICTED,
    BatchedEventKind.KV_SNAPSHOT,
})

REQUIRED_PAYLOAD_FIELDS_V03: dict[BatchedEventKind, frozenset[str]] = {
    BatchedEventKind.REQUEST_ENQUEUED: frozenset({"request_id", "input_tokens", "max_new_tokens", "enqueue_seq_no"}),
    BatchedEventKind.REQUEST_REJECTED: frozenset({"request_id", "error_code", "reason"}),
    BatchedEventKind.REQUEST_ACCEPTED: frozenset({"request_id", "input_tokens", "max_new_tokens"}),
    BatchedEventKind.REQUEST_PHASE_CHANGED: frozenset({"request_id", "from_phase", "to_phase"}),
    BatchedEventKind.REQUEST_FIRST_TOKEN: frozenset({"request_id", "output_index", "committed_output_count"}),
    BatchedEventKind.REQUEST_OUTPUT_CHUNK: frozenset({"request_id", "output_index", "committed_output_count"}),
    BatchedEventKind.REQUEST_COMPLETED: frozenset({"request_id", "finish_reason", "committed_output_count"}),
    BatchedEventKind.REQUEST_CANCEL_REQUESTED: frozenset({"request_id", "cancellation_id"}),
    BatchedEventKind.REQUEST_CANCELLED: frozenset({"request_id", "cancellation_id", "committed_output_count"}),
    BatchedEventKind.REQUEST_FAILED: frozenset({"request_id", "error_code", "committed_output_count"}),
    BatchedEventKind.REQUEST_TERMINAL_DECIDED: frozenset({"request_id", "outcome", "committed_output_count"}),
    BatchedEventKind.ENGINE_OVERLOADED: frozenset({"reason", "queued_requests", "queued_tokens"}),
    BatchedEventKind.ENGINE_OVERLOAD_RECOVERED: frozenset({"queued_requests", "queued_tokens"}),
    BatchedEventKind.ENGINE_DRAINING: frozenset({"queued_requests", "active_requests"}),
    BatchedEventKind.SCHEDULER_STEP: frozenset({
        "step_id", "snapshot_version", "policy", "plan_digest", "budget_tokens_used",
    }),
    BatchedEventKind.SCHEDULER_BATCH_FORMED: frozenset({
        "step_id", "group_id", "group_kind", "request_ids", "total_compute_tokens",
    }),
    BatchedEventKind.SCHEDULER_REQUEST_SELECTED: frozenset({
        "step_id", "request_id", "group_kind", "reason", "compute_tokens",
    }),
    BatchedEventKind.SCHEDULER_REQUEST_DEFERRED: frozenset({
        "step_id", "request_id", "reason",
    }),
    BatchedEventKind.SCHEDULER_PLAN_ROLLED_BACK: frozenset({
        "step_id", "snapshot_version", "reason",
    }),
    BatchedEventKind.SCHEDULER_DECODE_BUDGET_RESERVED: frozenset({
        "step_id", "policy", "reserved_request_ids", "reserved_tokens",
        "deferred_request_ids", "config_digest",
    }),
    BatchedEventKind.SCHEDULER_PREFILL_CHUNK_PLANNED: frozenset({
        "step_id", "request_id", "row_type", "start_token", "end_token",
        "cursor_before", "cursor_after", "planned_tokens", "is_final_chunk",
        "reason", "config_digest", "plan_digest",
    }),
    BatchedEventKind.SCHEDULER_CHUNK_DEFERRED: frozenset({
        "step_id", "request_id", "cursor_before", "cursor_after",
        "reason", "config_digest",
    }),
    BatchedEventKind.SCHEDULER_CHUNK_COMMITTED: frozenset({
        "step_id", "request_id", "row_type", "start_token", "end_token",
        "cursor_before", "cursor_after", "committed_tokens", "is_final_chunk",
        "reason", "config_digest", "plan_digest",
    }),
    BatchedEventKind.SCHEDULER_CHUNK_ABORTED: frozenset({
        "step_id", "request_id", "row_type", "start_token", "end_token",
        "cursor_before", "cursor_after", "aborted_tokens",
        "reason", "config_digest", "plan_digest",
    }),
    BatchedEventKind.ATTENTION_PLAN_V2_BUILT: frozenset({
        "step_id", "group_id", "backend", "num_rows", "row_types",
        "query_lengths", "context_lengths", "sequence_lengths", "query_indptr",
        "positions_digest", "block_tables_digest", "write_slots_digest",
        "valid_mask_digest", "total_valid_query_tokens", "padded_query_tokens",
        "plan_digest",
    }),
    BatchedEventKind.KV_SLOT_ACQUIRED: frozenset({"request_id", "slot_id", "capacity_tokens", "allocated_bytes"}),
    BatchedEventKind.KV_SLOT_RELEASED: frozenset({"request_id", "slot_id", "released_bytes", "fence_completed"}),
    BatchedEventKind.KV_PREFIX_LOOKUP: frozenset({
        "request_id",
        "matched_prefix_tokens",
        "reused_prefix_tokens",
        "forced_recompute_tokens",
        "locally_computed_prompt_tokens",
        "prefix_key_digest",
        "index_version",
        "opaque_namespace",
        "opaque_path_ids",
        "extent_ids",
        "duration_ns",
    }),
    BatchedEventKind.KV_REQUEST_LEASE_ACQUIRED: frozenset({
        "transaction_id",
        "request_id",
        "request_lease_id",
        "extent_id",
        "expected_index_version",
        "actual_index_version",
        "handles",
        "ownership_before",
        "ownership_after",
    }),
    BatchedEventKind.KV_REQUEST_LEASE_RELEASED: frozenset({
        "transaction_id",
        "request_id",
        "request_lease_id",
        "extent_id",
        "expected_index_version",
        "actual_index_version",
        "handles",
        "ownership_before",
        "ownership_after",
    }),
    BatchedEventKind.KV_INFLIGHT_ACCESS_STARTED: frozenset({
        "transaction_id",
        "ticket_id",
        "access_kind",
        "extent_id",
        "expected_index_version",
        "actual_index_version",
        "handles",
        "ownership_before",
        "ownership_after",
    }),
    BatchedEventKind.KV_INFLIGHT_ACCESS_FINISHED: frozenset({
        "transaction_id",
        "ticket_id",
        "access_kind",
        "extent_id",
        "fence_completed",
        "expected_index_version",
        "actual_index_version",
        "handles",
        "ownership_before",
        "ownership_after",
    }),
    BatchedEventKind.KV_PREFIX_INSERTED: frozenset({
        "transaction_id",
        "extent_id",
        "opaque_path_id",
        "prefix_key_digest",
        "opaque_namespace",
        "page_count",
        "expected_index_version",
        "actual_index_version",
        "handles",
        "ownership_before",
        "ownership_after",
    }),
    BatchedEventKind.KV_INDEX_ENTRY_REMOVED: frozenset({
        "transaction_id",
        "extent_id",
        "opaque_path_id",
        "eviction_reason",
        "lru_seq",
        "expected_index_version",
        "actual_index_version",
        "handles",
        "ownership_before",
        "ownership_after",
    }),
    BatchedEventKind.KV_CACHE_OWNER_CLEARED: frozenset({
        "transaction_id",
        "extent_id",
        "previous_cache_owner",
        "expected_index_version",
        "actual_index_version",
        "handles",
        "ownership_before",
        "ownership_after",
    }),
    BatchedEventKind.KV_PAGE_EVICTED: frozenset({
        "transaction_id",
        "extent_id",
        "old_epochs",
        "new_epochs",
        "fence_completed",
        "expected_index_version",
        "actual_index_version",
        "handles",
        "ownership_before",
        "ownership_after",
    }),
    BatchedEventKind.KV_SNAPSHOT: frozenset({
        "step_id",
        "index_version",
        "free_pages",
        "allocated_pages",
        "pending_free_pages",
        "cached_pages",
        "extents",
    }),
    BatchedEventKind.QUEUE_COUNTER: frozenset({"queued_requests", "queued_tokens", "active_requests"}),
    BatchedEventKind.CAPTURE_TRUNCATED: frozenset({
        "reason",
        "replay_capability",
        "critical_event_drop_count",
        "noncritical_event_drop_count",
        "bundle_bytes",
    }),
    BatchedEventKind.OPTIMIZATION_SELECTED: frozenset({
        "selection_manifest_digest",
        "selected_branch",
        "outcome",
        "reference_config_digest",
    }),
    BatchedEventKind.CANDIDATE_DISPATCHED: frozenset({
        "step_id",
        "branch",
        "candidate_id",
        "execution_path",
        "capability_supported",
        "conversion_cost_ns",
    }),
    BatchedEventKind.CANDIDATE_FALLBACK: frozenset({
        "step_id",
        "branch",
        "fallback_reason",
        "execution_path",
    }),
    BatchedEventKind.CANDIDATE_ERROR: frozenset({
        "step_id",
        "branch",
        "error_code",
        "reason",
        "circuit_open",
    }),
    BatchedEventKind.STUDY_RUN_STARTED: frozenset({
        "study_id",
        "study_digest",
        "suite",
        "phase",
        "run_index",
    }),
    BatchedEventKind.STUDY_RUN_FINISHED: frozenset({
        "study_id",
        "study_digest",
        "suite",
        "phase",
        "run_index",
        "status",
    }),
    BatchedEventKind.OPTIMIZATION_OUTCOME: frozenset({
        "selected_branch",
        "outcome",
        "recommended_config_path",
        "outcome_digest",
    }),
    BatchedEventKind.EXTERNAL_GAP_RUN_STARTED: frozenset({
        "study_id",
        "study_digest",
        "engine",
        "execution_policy",
    }),
    BatchedEventKind.EXTERNAL_GAP_RUN_FINISHED: frozenset({
        "study_id",
        "study_digest",
        "engine",
        "status",
    }),
}


_FORBIDDEN_V06_KEYS = frozenset({
    "prefix_key",
    "prefix_keys",
    "prefix_index",
    "prefix_hit",
    "prefix_hits",
    "prefix_reuse",
    "prefix_tokens",
    "cached_prefix_tokens",
    "shared_prefix_pages",
    "cache_owner",
    "cache_eviction",
    "eviction",
    "evicted",
    "eviction_reason",
    "radix_node",
    "radix_tree",
    "kv_tensors",
    "k_tensor",
    "v_tensor",
    "key_tensor",
    "value_tensor",
    "key_cache",
    "value_cache",
    "k_cache",
    "v_cache",
    "kv_data",
    "hidden_states",
})


_FORBIDDEN_V07_KEYS = frozenset({
    "token_ids",
    "input_token_ids",
    "prompt_tokens_list",
    "raw_tokens",
    "refcount",
    "cache_refcount",
    "kv_tensors",
    "k_tensor",
    "v_tensor",
    "key_tensor",
    "value_tensor",
    "key_cache",
    "value_cache",
    "k_cache",
    "v_cache",
    "kv_data",
    "hidden_states",
})

FOUR_FIELD_OWNERSHIP_KEYS = frozenset({
    "request_lease_count",
    "inflight_reader_writer_count",
    "cache_indexed",
    "cache_owner",
})

_V07_OWNERSHIP_EVENT_KINDS = frozenset({
    BatchedEventKind.KV_REQUEST_LEASE_ACQUIRED,
    BatchedEventKind.KV_REQUEST_LEASE_RELEASED,
    BatchedEventKind.KV_INFLIGHT_ACCESS_STARTED,
    BatchedEventKind.KV_INFLIGHT_ACCESS_FINISHED,
    BatchedEventKind.KV_PREFIX_INSERTED,
    BatchedEventKind.KV_INDEX_ENTRY_REMOVED,
    BatchedEventKind.KV_CACHE_OWNER_CLEARED,
    BatchedEventKind.KV_PAGE_EVICTED,
})


def validate_no_forbidden_v06_keys(value: Any, *, path: str = "payload") -> None:
    """Reject any K/V tensor or prefix/cache/eviction metadata in V0.6 (prefix_capability_absent)."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            key_str = str(key)
            if key_str.lower() in _FORBIDDEN_V06_KEYS:
                raise IllmError(
                    ErrorCode.CAPTURE_CORRUPT,
                    "V0.6 metadata forbids K/V tensor and prefix/cache/eviction fields",
                    {"field": f"{path}.{key_str}"},
                )
            validate_no_forbidden_v06_keys(item, path=f"{path}.{key_str}")
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            validate_no_forbidden_v06_keys(item, path=f"{path}[{index}]")


def validate_no_forbidden_v07_keys(value: Any, *, path: str = "payload") -> None:
    """Reject raw token lists, generic refcount aliases, and K/V tensor keys in V0.7 metadata."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            key_str = str(key)
            if key_str.lower() in _FORBIDDEN_V07_KEYS:
                raise IllmError(
                    ErrorCode.CAPTURE_CORRUPT,
                    "V0.7 metadata forbids raw token lists, generic refcounts, and K/V tensor fields",
                    {"field": f"{path}.{key_str}"},
                )
            validate_no_forbidden_v07_keys(item, path=f"{path}.{key_str}")
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            validate_no_forbidden_v07_keys(item, path=f"{path}[{index}]")


def validate_four_field_ownership_mapping(value: Any, *, path: str = "ownership") -> dict[str, Any]:
    """Validate canonical four-field CacheOwnershipV1 metadata."""
    if not isinstance(value, Mapping):
        raise IllmError(
            ErrorCode.CAPTURE_CORRUPT,
            "ownership metadata must be an object",
            {"field": path},
        )
    if "refcount" in value or "cache_refcount" in value:
        raise IllmError(
            ErrorCode.CAPTURE_CORRUPT,
            "generic refcount/cache_refcount is forbidden in four-field ownership",
            {"field": path},
        )
    if set(value) != FOUR_FIELD_OWNERSHIP_KEYS:
        raise IllmError(
            ErrorCode.CAPTURE_CORRUPT,
            "ownership metadata must contain exact four canonical fields",
            {"field": path, "keys": sorted(str(k) for k in value)},
        )
    leases = value["request_lease_count"]
    inflight = value["inflight_reader_writer_count"]
    indexed = value["cache_indexed"]
    owner = value["cache_owner"]
    if type(leases) is not int or leases < 0:
        raise IllmError(ErrorCode.CAPTURE_CORRUPT, "request_lease_count must be a nonnegative integer", {"field": path})
    if type(inflight) is not int or inflight < 0:
        raise IllmError(
            ErrorCode.CAPTURE_CORRUPT,
            "inflight_reader_writer_count must be a nonnegative integer",
            {"field": path},
        )
    if type(indexed) is not bool:
        raise IllmError(ErrorCode.CAPTURE_CORRUPT, "cache_indexed must be a bool", {"field": path})
    if owner is not None and (not isinstance(owner, str) or not owner):
        raise IllmError(ErrorCode.CAPTURE_CORRUPT, "cache_owner must be None or nonempty string", {"field": path})
    return {
        "request_lease_count": leases,
        "inflight_reader_writer_count": inflight,
        "cache_indexed": indexed,
        "cache_owner": owner,
    }


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item) for item in value)
    return value


def _validate_payload(kind: BatchedEventKind, payload: Mapping[str, Any]) -> dict[str, Any]:
    result = validate_metadata(payload, name="payload")
    if 3310 <= int(kind) <= 3399 or kind is BatchedEventKind.CAPTURE_TRUNCATED:
        validate_no_forbidden_v07_keys(result, path="payload")
    else:
        validate_no_forbidden_v06_keys(result, path="payload")
    missing = REQUIRED_PAYLOAD_FIELDS_V03[kind] - set(result)
    if missing:
        raise IllmError(
            ErrorCode.CAPTURE_CORRUPT,
            "batched event omits required metadata",
            {"kind": kind.wire_name, "missing": sorted(missing)},
        )
    if kind is BatchedEventKind.REQUEST_TERMINAL_DECIDED and result["outcome"] not in TERMINAL_OUTCOMES:
        raise IllmError(ErrorCode.CAPTURE_CORRUPT, "logical terminal outcome is unsupported")
    if kind is BatchedEventKind.KV_SLOT_RELEASED and result["fence_completed"] is not True:
        raise IllmError(ErrorCode.CAPTURE_CORRUPT, "KV slot release requires a completed fence")
    if kind in {
        BatchedEventKind.SCHEDULER_DECODE_BUDGET_RESERVED,
        BatchedEventKind.SCHEDULER_PREFILL_CHUNK_PLANNED,
        BatchedEventKind.SCHEDULER_CHUNK_DEFERRED,
        BatchedEventKind.SCHEDULER_CHUNK_COMMITTED,
        BatchedEventKind.SCHEDULER_CHUNK_ABORTED,
        BatchedEventKind.ATTENTION_PLAN_V2_BUILT,
    }:
        if type(result["step_id"]) is not int or result["step_id"] < 0:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "V0.6 event step_id must be a nonnegative integer")
    if kind is BatchedEventKind.SCHEDULER_DECODE_BUDGET_RESERVED:
        if type(result["reserved_tokens"]) is not int or result["reserved_tokens"] < 0:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "reserved_tokens must be a nonnegative integer")
        if (
            not isinstance(result["reserved_request_ids"], list)
            or not isinstance(result["deferred_request_ids"], list)
            or len(result["reserved_request_ids"]) != result["reserved_tokens"]
        ):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "decode reservation request IDs disagree with reserved_tokens")
    if kind in {
        BatchedEventKind.SCHEDULER_PREFILL_CHUNK_PLANNED,
        BatchedEventKind.SCHEDULER_CHUNK_COMMITTED,
        BatchedEventKind.SCHEDULER_CHUNK_ABORTED,
    }:
        if result["row_type"] not in {"decode", "prefill", "recompute"}:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "chunk event row_type is invalid")
        for int_key in ("start_token", "end_token", "cursor_before", "cursor_after"):
            if type(result[int_key]) is not int or result[int_key] < 0:
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, f"chunk event {int_key} must be nonnegative")
        if result["end_token"] <= result["start_token"]:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "chunk event end_token must exceed start_token")
        if result["cursor_after"] < result["cursor_before"]:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "chunk event cursor regressed")
    if kind is BatchedEventKind.SCHEDULER_CHUNK_DEFERRED:
        for int_key in ("cursor_before", "cursor_after"):
            if type(result[int_key]) is not int or result[int_key] < 0:
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, f"chunk deferred {int_key} must be nonnegative")
    if kind is BatchedEventKind.ATTENTION_PLAN_V2_BUILT:
        num_rows = result["num_rows"]
        total_valid = result["total_valid_query_tokens"]
        padded = result["padded_query_tokens"]
        indptr = result["query_indptr"]
        if type(num_rows) is not int or num_rows < 1:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "ATTENTION_PLAN_V2_BUILT num_rows must be positive")
        if type(total_valid) is not int or total_valid < 1 or type(padded) is not int or padded < total_valid:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "ATTENTION_PLAN_V2_BUILT token counts are invalid")
        if not isinstance(indptr, list) or len(indptr) != num_rows + 1 or indptr[-1] != total_valid:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "ATTENTION_PLAN_V2_BUILT query_indptr is invalid")
    if kind is BatchedEventKind.KV_PREFIX_LOOKUP:
        for str_key in ("request_id", "prefix_key_digest", "opaque_namespace"):
            if not isinstance(result[str_key], str) or not result[str_key]:
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, f"kv.prefix_lookup {str_key} must be a nonempty string")
        for int_key in (
            "matched_prefix_tokens",
            "reused_prefix_tokens",
            "forced_recompute_tokens",
            "locally_computed_prompt_tokens",
            "index_version",
            "duration_ns",
        ):
            if type(result[int_key]) is not int or result[int_key] < 0:
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, f"kv.prefix_lookup {int_key} must be nonnegative")
        if result["reused_prefix_tokens"] > result["matched_prefix_tokens"]:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "reused_prefix_tokens cannot exceed matched_prefix_tokens")
        for list_key in ("opaque_path_ids", "extent_ids"):
            if not isinstance(result[list_key], list) or any(not isinstance(item, str) for item in result[list_key]):
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, f"kv.prefix_lookup {list_key} must be a list of strings")
    if kind in _V07_OWNERSHIP_EVENT_KINDS:
        for str_key in ("transaction_id", "extent_id"):
            if not isinstance(result[str_key], str) or not result[str_key]:
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, f"{kind.wire_name} {str_key} must be a nonempty string")
        for ver_key in ("expected_index_version", "actual_index_version"):
            if type(result[ver_key]) is not int or result[ver_key] < 0:
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, f"{kind.wire_name} {ver_key} must be nonnegative")
        if not isinstance(result["handles"], list) or any(not isinstance(h, Mapping) for h in result["handles"]):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, f"{kind.wire_name} handles must be a list of handle objects")
        validate_four_field_ownership_mapping(result["ownership_before"], path="payload.ownership_before")
        validate_four_field_ownership_mapping(result["ownership_after"], path="payload.ownership_after")
    if kind in {BatchedEventKind.KV_REQUEST_LEASE_ACQUIRED, BatchedEventKind.KV_REQUEST_LEASE_RELEASED}:
        for str_key in ("request_id", "request_lease_id"):
            if not isinstance(result[str_key], str) or not result[str_key]:
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, f"{kind.wire_name} {str_key} must be a nonempty string")
    if kind in {BatchedEventKind.KV_INFLIGHT_ACCESS_STARTED, BatchedEventKind.KV_INFLIGHT_ACCESS_FINISHED}:
        if not isinstance(result["ticket_id"], str) or not result["ticket_id"]:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, f"{kind.wire_name} ticket_id must be a nonempty string")
        if result["access_kind"] not in {"read", "write", "read_write"}:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, f"{kind.wire_name} access_kind is invalid")
        if kind is BatchedEventKind.KV_INFLIGHT_ACCESS_FINISHED and result["fence_completed"] is not True:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "kv.inflight_access_finished requires a completed fence")
    if kind is BatchedEventKind.KV_PREFIX_INSERTED:
        for str_key in ("opaque_path_id", "prefix_key_digest", "opaque_namespace"):
            if not isinstance(result[str_key], str) or not result[str_key]:
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, f"kv.prefix_inserted {str_key} must be a nonempty string")
        if type(result["page_count"]) is not int or result["page_count"] < 1:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "kv.prefix_inserted page_count must be positive")
    if kind is BatchedEventKind.KV_INDEX_ENTRY_REMOVED:
        for str_key in ("opaque_path_id", "eviction_reason"):
            if not isinstance(result[str_key], str) or not result[str_key]:
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, f"kv.index_entry_removed {str_key} must be a nonempty string")
        if type(result["lru_seq"]) is not int or result["lru_seq"] < 0:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "kv.index_entry_removed lru_seq must be nonnegative")
    if kind is BatchedEventKind.KV_CACHE_OWNER_CLEARED:
        if not isinstance(result["previous_cache_owner"], str) or not result["previous_cache_owner"]:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "kv.cache_owner_cleared previous_cache_owner must be nonempty")
    if kind is BatchedEventKind.KV_PAGE_EVICTED:
        if result["fence_completed"] is not True:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "kv.page_evicted requires fence_completed is True")
        old_epochs = result["old_epochs"]
        new_epochs = result["new_epochs"]
        if (
            not isinstance(old_epochs, list)
            or not isinstance(new_epochs, list)
            or not old_epochs
            or len(old_epochs) != len(new_epochs)
        ):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "kv.page_evicted old_epochs and new_epochs must be matching nonempty lists")
        for idx, (old_ep, new_ep) in enumerate(zip(old_epochs, new_epochs)):
            if type(old_ep) is not int or old_ep < 0 or type(new_ep) is not int or new_ep <= old_ep:
                raise IllmError(
                    ErrorCode.CAPTURE_CORRUPT,
                    "kv.page_evicted requires new_epochs[i] > old_epochs[i]",
                    {"index": idx, "old_epoch": old_ep, "new_epoch": new_ep},
                )
    if kind is BatchedEventKind.KV_SNAPSHOT:
        for int_key in (
            "step_id",
            "index_version",
            "free_pages",
            "allocated_pages",
            "pending_free_pages",
            "cached_pages",
        ):
            if type(result[int_key]) is not int or result[int_key] < 0:
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, f"kv.snapshot {int_key} must be nonnegative")
        if not isinstance(result["extents"], list) or any(not isinstance(item, Mapping) for item in result["extents"]):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "kv.snapshot extents must be a list of objects")
        for idx, ext in enumerate(result["extents"]):
            if "ownership" in ext:
                validate_four_field_ownership_mapping(ext["ownership"], path=f"payload.extents[{idx}].ownership")
    if kind is BatchedEventKind.CAPTURE_TRUNCATED:
        if not isinstance(result["reason"], str) or not result["reason"]:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "capture.truncated reason must be a nonempty string")
        if result["replay_capability"] not in {"R0", "R1", "NON_REPLAYABLE"}:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "capture.truncated replay_capability is invalid")
        for int_key in ("critical_event_drop_count", "noncritical_event_drop_count", "bundle_bytes"):
            if type(result[int_key]) is not int or result[int_key] < 0:
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, f"capture.truncated {int_key} must be nonnegative")
        if "truncated_at_seq_no" in result and result["truncated_at_seq_no"] is not None:
            if type(result["truncated_at_seq_no"]) is not int or result["truncated_at_seq_no"] < 0:
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, "capture.truncated truncated_at_seq_no must be nonnegative")
    if kind in {BatchedEventKind.OPTIMIZATION_SELECTED, BatchedEventKind.OPTIMIZATION_OUTCOME}:
        branch = result["selected_branch"]
        if branch is not None and branch not in {"m7a", "m7b", "m7c", "m7d"}:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, f"{kind.wire_name} selected_branch is invalid")
        if result["outcome"] not in {"NoCandidate", "Adopt", "No-go"}:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, f"{kind.wire_name} outcome is invalid")
    if kind is BatchedEventKind.CANDIDATE_DISPATCHED:
        if type(result["step_id"]) is not int or result["step_id"] < 0:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "optimization.candidate_dispatched step_id must be nonnegative")
        if type(result["conversion_cost_ns"]) is not int or result["conversion_cost_ns"] < 0:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "optimization.candidate_dispatched conversion_cost_ns must be nonnegative")
        if type(result["capability_supported"]) is not bool:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "optimization.candidate_dispatched capability_supported must be bool")
        if result["execution_path"] not in {"reference", "candidate", "fallback"}:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "optimization.candidate_dispatched execution_path is invalid")
    if kind is BatchedEventKind.CANDIDATE_FALLBACK:
        if type(result["step_id"]) is not int or result["step_id"] < 0:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "optimization.candidate_fallback step_id must be nonnegative")
        if not isinstance(result["fallback_reason"], str) or not result["fallback_reason"]:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "optimization.candidate_fallback fallback_reason must be nonempty")
        if result["execution_path"] not in {"reference", "fallback"}:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "optimization.candidate_fallback execution_path is invalid")
    if kind is BatchedEventKind.CANDIDATE_ERROR:
        if type(result["step_id"]) is not int or result["step_id"] < 0:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "optimization.candidate_error step_id must be nonnegative")
        if type(result["circuit_open"]) is not bool:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "optimization.candidate_error circuit_open must be bool")
        for str_key in ("error_code", "reason"):
            if not isinstance(result[str_key], str) or not result[str_key]:
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, f"optimization.candidate_error {str_key} must be nonempty")
    if kind in {BatchedEventKind.STUDY_RUN_STARTED, BatchedEventKind.STUDY_RUN_FINISHED}:
        if type(result["run_index"]) is not int or result["run_index"] < 0:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, f"{kind.wire_name} run_index must be nonnegative")
        for str_key in ("study_id", "study_digest", "suite", "phase"):
            if not isinstance(result[str_key], str) or not result[str_key]:
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, f"{kind.wire_name} {str_key} must be nonempty")
    if kind in {BatchedEventKind.EXTERNAL_GAP_RUN_STARTED, BatchedEventKind.EXTERNAL_GAP_RUN_FINISHED}:
        for str_key in ("study_id", "study_digest", "engine"):
            if not isinstance(result[str_key], str) or not result[str_key]:
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, f"{kind.wire_name} {str_key} must be nonempty")
    return result


@dataclass(frozen=True, slots=True)
class BatchedEvent:
    producer: str
    producer_seq_no: int
    monotonic_ns: int
    kind: BatchedEventKind
    payload: Mapping[str, Any]
    clock_domain: str = "host.perf_counter_ns"
    event_envelope_version: int = EVENT_ENVELOPE_VERSION_V03
    event_catalog: str = EVENT_CATALOG_V03

    def __post_init__(self) -> None:
        if type(self.event_envelope_version) is not int or self.event_envelope_version != EVENT_ENVELOPE_VERSION_V03:
            raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "unsupported batched event envelope")
        if self.event_catalog != EVENT_CATALOG_V03:
            raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "unsupported batched event catalog")
        if not isinstance(self.producer, str) or not self.producer:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "batched event producer is invalid")
        if type(self.producer_seq_no) is not int or self.producer_seq_no < 0:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "batched producer sequence is invalid")
        if type(self.monotonic_ns) is not int or self.monotonic_ns < 0:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "batched event timestamp is invalid")
        if self.clock_domain != "host.perf_counter_ns":
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "batched event uses an unsupported clock domain")
        if not isinstance(self.kind, BatchedEventKind) or not isinstance(self.payload, Mapping):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "batched event kind/payload is invalid")
        object.__setattr__(self, "payload", _freeze(_validate_payload(self.kind, self.payload)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_envelope_version": self.event_envelope_version,
            "event_catalog": self.event_catalog,
            "producer": self.producer,
            "producer_seq_no": self.producer_seq_no,
            "monotonic_ns": self.monotonic_ns,
            "clock_domain": self.clock_domain,
            "kind": self.kind.wire_name,
            "kind_code": int(self.kind),
            "replay_critical": self.kind.replay_critical,
            "payload": cast(dict[str, Any], thaw_metadata(self.payload)),
        }

    def to_json_line(self) -> str:
        return canonical_json_text(self.to_dict())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> BatchedEvent:
        if not isinstance(value, Mapping) or set(value) != EVENT_FIELDS_V03:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "batched event fields do not match envelope v1")
        if type(value["event_envelope_version"]) is not int or value["event_envelope_version"] != EVENT_ENVELOPE_VERSION_V03:
            raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "unsupported batched event envelope")
        if value["event_catalog"] != EVENT_CATALOG_V03 or type(value["kind_code"]) is not int:
            raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "batched event registry identity is unsupported")
        try:
            kind = BatchedEventKind(value["kind_code"])
        except ValueError as exc:
            raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "unknown required batched event kind") from exc
        if value["kind"] != kind.wire_name or value["replay_critical"] is not kind.replay_critical:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "batched event registry fields disagree")
        return cls(
            producer=value["producer"],
            producer_seq_no=value["producer_seq_no"],
            monotonic_ns=value["monotonic_ns"],
            kind=kind,
            payload=value["payload"],
            clock_domain=value["clock_domain"],
            event_envelope_version=value["event_envelope_version"],
            event_catalog=value["event_catalog"],
        )
