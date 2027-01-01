"""V0.2 single-request orchestration, separate from the frozen V0.1 oracle.

The state lock arbitrates output/cancel/finish, not GPU execution. Tickets own
their addresses until completion is proved. Capture is an independent required
writer; optional exporters receive bounded copies and cannot decide outcomes.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import secrets
import subprocess
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from threading import Condition, Event, Lock, RLock, Thread
from time import perf_counter_ns
from typing import Any, Generator, Sequence, cast

from illm import __version__
from illm.canonical import canonical_json_bytes, sha256_json
from illm.capture.engine_r1 import CaptureQuotaConfig
from illm.capture.schedule import ScheduleCaptureSession, build_schedule_inspection_report
from illm.capture.streaming import StreamingCaptureSession
from illm.capture.policy_streaming import PolicyStreamingCaptureSession
from illm.config import (
    IMPLEMENTED_M7_BRANCHES,
    M7B_CANDIDATE_MODES,
    OptimizationConfigV1,
    VALID_M7_BRANCHES,
    resolve_v1_1_release_outcome,
)
from illm.domain.batched_events import BatchedEvent, BatchedEventKind as BK
from illm.domain.errors import EmergencyAbandon, ErrorCode, IllmError, TERMINAL_OUTCOMES
from illm.domain.events import DomainEvent, EventKind
from illm.domain.streaming_events import StreamingEvent, StreamingEventKind as K
from illm.domain.policy_events import PolicyStreamingEvent
from illm.engine.admission import AdmissionConfig, HardAdmission
from illm.engine.facade import as_illm_error
from illm.engine.r1_observer import (
    EngineR1Observer,
    VALID_CAPTURE_PROFILES,
    VALID_INPUT_CAPTURE_MODES,
)
from illm.engine.streaming_contracts import (
    CancelResult, GenerationRequest, GenerationResult, MetadataChunk, StreamChunk,
    TerminalChunk, TokenChunk,
)
from illm.executor import EagerExecutor, ExecutionTicket
from illm.executor.batch import BatchedEagerExecutor, PreparedGroup
from illm.executor.fence import CompletionFence, ImmediateFence
from illm.executor.graph import GraphExecutor
from illm.kv_cache import KVLayoutSpec, PagedKVLayoutSpec
from illm.kv_cache.contiguous import ContiguousSlotPool, KVWriteLease
from illm.kv_cache.paged import PagedKVStore, PagedWriteLease, PageHandleV1
from illm.memory import MemoryPlan, build_candidate_memory_plan, build_memory_plan
from illm.memory.policy import PolicyMemoryPlan, build_policy_memory_plan
from illm.metrics import RequestObservation, build_streaming_metrics
from illm.model.incremental import IncrementalDecoder
from illm.model.loader import LoadedModel, load_model
from illm.model.paged_attention import SUPPORTED_ATTENTION_BACKENDS
from illm.model.spec import ModelError
from illm.numerical_policy import NumericalExecutionPolicyV1, NumericalPolicyError
from illm.observability.bus import EventBus, EventSink
from illm.optimization.adapter import (
    OptimizationAdapter,
    OptimizationDecision,
    ReferenceOnlyAdapter,
)
from illm.prefix_cache import (
    CachePoolIdentityV1,
    EvictionIntentV1,
    EvictResult,
    NoPrefixIndex,
    PrefixKeyV1,
    RadixPrefixIndex,
    compute_prefix_reuse_counts,
    resolve_prefix_namespace,
)
from illm.sampling import SamplingState, commit_sample, prepare_sample
from illm.scheduler.continuous import (
    ChunkPolicyV1,
    ChunkRangeSpec,
    DecisionReasonV1,
    EngineSnapshot,
    RequestSnapshot,
    SchedulePlanV1,
    Scheduler,
    StepBudgetV1,
    SUPPORTED_DECODE_RESERVATION_POLICIES,
    SUPPORTED_PREFIX_EVICTION_POLICIES,
    SUPPORTED_PREFIX_INDEX_MODES,
    SUPPORTED_PREFIX_TIEBREAK_POLICIES,
    SUPPORTED_PREFILL_MODES,
)
from illm.scheduler.preemption import (
    PREEMPTION_POLICY_VERSION,
    PreemptionIntentV1,
    PreemptionPolicy,
    ResumeCursorV1,
    SUPPORTED_PREEMPTION_MODES,
    SUPPORTED_VICTIM_POLICIES,
    VictimCandidate,
)
from illm.tokenizer.streaming import DetokenizerFactory, IncrementalDetokenizer


@dataclass(slots=True)
class _RequestRuntime:
    request: GenerationRequest
    executor: EagerExecutor
    input_ids: tuple[int, ...]
    detokenizer: IncrementalDetokenizer
    sampling: SamplingState
    session: StreamingCaptureSession | PolicyStreamingCaptureSession | None
    tokenization_started_ns: int
    tokenization_ended_ns: int
    privacy_key: bytes = field(default_factory=lambda: secrets.token_bytes(32))
    events: list[StreamingEvent] = field(default_factory=list)
    accepted_ns: int = 0
    phase: str = "TOKENIZED"
    output: tuple[int, ...] = ()
    token_ready_ns: list[int] = field(default_factory=list)
    query_tokens: list[int] = field(default_factory=list)
    valid_counts: list[int] = field(default_factory=list)
    forward_wall_ns: list[int] = field(default_factory=list)
    kv_valid_tokens: int = 0
    outcome: str | None = None
    finish_reason: str | None = None
    error_code: str | None = None
    cancellation_id: str | None = None
    terminal_ready: bool = False
    resources_reclaimed: bool = False
    capture_error: str | None = None
    capture_broken: bool = False
    capture_critical_drop_count: int = 0
    abandoned: bool = False
    ticket: ExecutionTicket | None = None
    open_write: dict[str, Any] | None = None
    allocation_announced: bool = False
    result: GenerationResult | None = None
    gate_released: bool = False
    candidate_steps: int = 0
    fallback_steps: int = 0
    reference_steps: int = 0
    last_fallback_reason: str | None = None


@dataclass(slots=True)
class _BatchedRequestRuntime:
    request: GenerationRequest
    input_ids: tuple[int, ...]
    detokenizer: IncrementalDetokenizer
    sampling: SamplingState
    session: StreamingCaptureSession | None
    tokenization_started_ns: int
    tokenization_ended_ns: int
    enqueue_seq_no: int
    max_stream_queue_chunks: int
    privacy_key: bytes = field(default_factory=lambda: secrets.token_bytes(32))
    events: list[StreamingEvent] = field(default_factory=list)
    accepted_ns: int = 0
    phase: str = "WAITING"
    capture_phase: str = "TOKENIZED"
    slot_id: int | None = None
    paged_registered: bool = False
    waiting_steps: int = 0
    output: tuple[int, ...] = ()
    token_ready_ns: list[int] = field(default_factory=list)
    query_tokens: list[int] = field(default_factory=list)
    valid_counts: list[int] = field(default_factory=list)
    forward_wall_ns: list[int] = field(default_factory=list)
    kv_valid_tokens: int = 0
    outcome: str | None = None
    finish_reason: str | None = None
    error_code: str | None = None
    cancellation_id: str | None = None
    terminal_ready: bool = False
    resources_reclaimed: bool = False
    capture_error: str | None = None
    capture_broken: bool = False
    capture_critical_drop_count: int = 0
    in_flight: bool = False
    abandoned: bool = False
    allocation_announced: bool = False
    open_write: dict[str, Any] | None = None
    result: GenerationResult | None = None
    preemption_count: int = 0
    request_generation: int = 0
    steps_since_last_resume: int = 0
    recomputed_prompt_tokens: int = 0
    base_next_logits: tuple[float, ...] | None = None
    resume_cursor: ResumeCursorV1 | None = None
    pending_preemption_intent: PreemptionIntentV1 | None = None
    inflight_group: PreparedGroup | None = None
    is_recomputing: bool = False
    committed_context_tokens: int = 0
    prefill_chunks_committed: int = 0
    recompute_chunks_committed: int = 0
    prefill_chunk_tokens: list[int] = field(default_factory=list)
    frozen_prefill_mode: str = "full"
    frozen_chunk_size_tokens: int | None = None
    announced_allocations: list[tuple[str, int, int]] = field(default_factory=list)
    announced_allocated_pages: int = 0
    announced_allocation_seq: int = 0
    prefix_key: PrefixKeyV1 | None = None
    matched_prefix_tokens: int = 0
    reused_prefix_tokens: int = 0
    forced_recompute_tokens: int = 0
    locally_computed_prompt_tokens: int = 0
    active_matched_prefix_tokens: int = 0
    active_reusable_prefix_tokens: int = 0
    active_forced_recompute_tokens: int = 0
    active_locally_computed_tokens: int = 0
    matched_extent_ids: tuple[str, ...] = ()
    matched_opaque_path_ids: tuple[str, ...] = ()
    matched_index_version: int = 0
    lookup_generation: tuple[int, int] | None = None
    lookup_invalidation_seq: int = 0
    prefix_lookup_cpu_ns: int = 0
    request_lease_id: str | None = None
    acquired_extent_ids: tuple[str, ...] = ()
    acquired_handles: tuple[PageHandleV1, ...] = ()
    queue_lock: Lock = field(default_factory=Lock)
    queue_cond: Condition = field(init=False)
    output_queue: deque[StreamChunk] = field(default_factory=deque)
    terminal_chunk: TerminalChunk | None = None
    channel_error: BaseException | None = None
    consumer_closed: bool = False
    done_event: Event = field(default_factory=Event)
    candidate_steps: int = 0
    fallback_steps: int = 0
    reference_steps: int = 0
    last_fallback_reason: str | None = None

    def __post_init__(self) -> None:
        self.queue_cond = Condition(self.queue_lock)

    def push_token_chunk(self, chunk: TokenChunk) -> bool:
        """Push TokenChunk into bounded channel; returns False if full (slow consumer)."""
        with self.queue_lock:
            if self.consumer_closed:
                return False
            if len(self.output_queue) >= self.max_stream_queue_chunks:
                return False
            self.output_queue.append(chunk)
            self.queue_cond.notify_all()
            return True

    def push_terminal(self, chunk: TerminalChunk) -> None:
        with self.queue_lock:
            self.terminal_chunk = chunk
            self.queue_cond.notify_all()

    def push_error(self, exc: BaseException) -> None:
        with self.queue_lock:
            self.channel_error = exc
            self.queue_cond.notify_all()


def _error(exc: Exception) -> IllmError:
    if isinstance(exc, ModelError) and exc.code in {"EXECUTION_STATE_UNKNOWN", "EXECUTION_FAILED"}:
        return IllmError(ErrorCode.ENGINE_UNHEALTHY if exc.code == "EXECUTION_STATE_UNKNOWN" else ErrorCode.INTERNAL,
                         "executor completion could not be established" if exc.code == "EXECUTION_STATE_UNKNOWN"
                         else "executor reported a completed failed operation")
    error = as_illm_error(exc)
    if error.code in {ErrorCode.UNSUPPORTED_MODEL, ErrorCode.UNSUPPORTED_SAMPLING_PARAMETER}:
        return IllmError(ErrorCode.UNSUPPORTED, error.message, error.details)
    return error


class Engine:
    def __init__(self, model: str | Path = "fixture:tiny-decoder", *, device: str = "cpu",
                 kv_mode: str = "contiguous", max_context_tokens: int | None = None,
                 memory_budget_bytes: int = 6 * 1024 ** 3, project_root: Path | None = None,
                 exporters: Sequence[EventSink] = (), exporter_capacity: int = 256,
                 numerical_policy: NumericalExecutionPolicyV1 | None = None,
                 max_active_sequences: int = 1,
                 max_queued_requests: int = 0,
                 max_queued_tokens: int = 0,
                 max_step_tokens: int | None = None,
                 max_prefill_tokens_per_step: int | None = None,
                 batching_mode: str = "single_request",
                 scheduler_policy: str = "fcfs_aging_v1",
                 low_watermark_requests: int = 0,
                 high_watermark_requests: int = 0,
                 low_watermark_tokens: int = 0,
                 high_watermark_tokens: int = 0,
                 max_stream_queue_chunks: int = 256,
                 decode_protection: bool = True,
                 aging_threshold_steps: int = 4,
                 page_size_tokens: int | None = None,
                 max_kv_pages: int | None = None,
                 poison_free_slots: bool = False,
                 preemption_mode: str = "disabled",
                 max_preemptions_per_request: int = 2,
                 min_residency_steps: int = 2,
                 victim_policy: str = PREEMPTION_POLICY_VERSION,
                 prefill_mode: str = "full",
                 chunk_size_tokens: int | None = None,
                 decode_reservation_policy: str = "one_token_per_eligible_decode_v1",
                 attention_backend: str = "mixed_reference_v1",
                 prefix_index_mode: str | None = None,
                 prefix_cache_eviction: str = "lru_leaf_v1",
                 prefix_cache_max_pages: int | None = None,
                 prefix_tiebreak: str | None = None,
                 prefix_namespace: str = "engine-local-default",
                 prefix_namespace_salt: str = "",
                 require_explicit_prefix_namespace: bool = False,
                 enable_prefix_cache: bool = False,
                 capture_profile: str = "off",
                 capture_path: Path | None = None,
                 checkpoint_interval_steps: int = 100,
                 input_capture_mode: str = "metadata_only",
                 capture_quotas: CaptureQuotaConfig | None = None,
                 executor_mode: str = "eager",
                 optimization: OptimizationConfigV1 | None = None,
                 release_outcome: str | None = None) -> None:
        if not isinstance(executor_mode, str) or not executor_mode:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "executor_mode must be a non-empty string")
        if optimization is None:
            if executor_mode != "eager":
                raise IllmError(
                    ErrorCode.UNSUPPORTED,
                    f"executor_mode={executor_mode!r} is unsupported without optimization configuration",
                    {"executor_mode": executor_mode},
                )
        else:
            if not isinstance(optimization, OptimizationConfigV1):
                raise IllmError(ErrorCode.INVALID_ARGUMENT, "optimization must be OptimizationConfigV1 or None")
            eff_release_outcome = (
                release_outcome
                if release_outcome is not None
                else resolve_v1_1_release_outcome(project_root)
            )
            if eff_release_outcome is not None and eff_release_outcome not in {"NoCandidate", "Adopt", "No-go"}:
                raise IllmError(
                    ErrorCode.INVALID_ARGUMENT,
                    f"unsupported release_outcome {eff_release_outcome!r}",
                    {"release_outcome": eff_release_outcome},
                )
            sel_branch = optimization.selected_branch
            if sel_branch is None:
                if (
                    optimization.candidate_enabled
                    or optimization.candidate_id is not None
                    or optimization.candidate_mode is not None
                    or optimization.branch_config is not None
                    or executor_mode != "eager"
                ):
                    raise IllmError(
                        ErrorCode.UNSUPPORTED,
                        "selected_branch=None forbids candidate settings or non-eager executor_mode",
                    )
            else:
                if sel_branch not in VALID_M7_BRANCHES:
                    raise IllmError(ErrorCode.UNSUPPORTED, f"unsupported selected_branch {sel_branch!r}")
                if sel_branch not in IMPLEMENTED_M7_BRANCHES:
                    if (
                        optimization.candidate_enabled
                        or optimization.candidate_mode is not None
                        or executor_mode != "eager"
                    ):
                        raise IllmError(
                            ErrorCode.UNSUPPORTED,
                            f"only Profile Gate selected branch 'm7b' is implemented in v1.1.0; {sel_branch!r} is not implemented",
                            {"selected_branch": sel_branch},
                        )
                elif optimization.candidate_enabled:
                    if eff_release_outcome == "NoCandidate":
                        raise IllmError(
                            ErrorCode.UNSUPPORTED,
                            "NoCandidate release forbids candidate_enabled=true",
                            {"field": "optimization.candidate_enabled"},
                        )
                    if eff_release_outcome == "No-go" and not optimization.experimental_repro:
                        raise IllmError(
                            ErrorCode.UNSUPPORTED,
                            "No-go release forbids candidate_enabled=true unless optimization.experimental_repro=true",
                            {"field": "optimization.experimental_repro"},
                        )
                    if optimization.candidate_mode not in M7B_CANDIDATE_MODES:
                        raise IllmError(
                            ErrorCode.UNSUPPORTED,
                            f"unsupported m7b candidate_mode {optimization.candidate_mode!r}",
                        )
                    if not optimization.candidate_id:
                        raise IllmError(
                            ErrorCode.INVALID_ARGUMENT,
                            "optimization.candidate_id is required when candidate_enabled=true",
                        )
                    if executor_mode != optimization.candidate_mode:
                        raise IllmError(
                            ErrorCode.UNSUPPORTED,
                            f"executor_mode ({executor_mode!r}) must match candidate_mode ({optimization.candidate_mode!r})",
                        )
                elif executor_mode != "eager":
                    raise IllmError(
                        ErrorCode.UNSUPPORTED,
                        f"executor_mode={executor_mode!r} requires optimization.candidate_enabled=true",
                    )
        if not isinstance(capture_profile, str) or capture_profile not in VALID_CAPTURE_PROFILES:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                f"capture_profile must be one of {sorted(VALID_CAPTURE_PROFILES)}",
                {"capture_profile": capture_profile},
            )
        if type(checkpoint_interval_steps) is not int or not (1 <= checkpoint_interval_steps <= 10000):
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "checkpoint_interval_steps must be an integer in [1, 10000]",
                {"checkpoint_interval_steps": checkpoint_interval_steps},
            )
        if not isinstance(input_capture_mode, str) or input_capture_mode not in VALID_INPUT_CAPTURE_MODES:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                f"input_capture_mode must be one of {sorted(VALID_INPUT_CAPTURE_MODES)}",
                {"input_capture_mode": input_capture_mode},
            )
        if capture_quotas is not None and not isinstance(capture_quotas, CaptureQuotaConfig):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "capture_quotas must be CaptureQuotaConfig or None")
        eff_capture_path: Path | None = None
        if capture_path is not None:
            if not isinstance(capture_path, (str, Path)) or not str(capture_path):
                raise IllmError(ErrorCode.INVALID_ARGUMENT, "capture_path must be a nonempty Path or None")
            eff_capture_path = Path(capture_path)
        if type(enable_prefix_cache) is not bool:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "enable_prefix_cache must be bool")
        if prefix_index_mode is not None:
            if prefix_index_mode not in SUPPORTED_PREFIX_INDEX_MODES:
                raise IllmError(ErrorCode.UNSUPPORTED, f"unsupported prefix_index_mode: {prefix_index_mode}")
            if prefix_index_mode == "none" and enable_prefix_cache is True:
                raise IllmError(
                    ErrorCode.INVALID_ARGUMENT,
                    "conflicting prefix_index_mode='none' and enable_prefix_cache=True",
                )
            eff_prefix_index_mode = prefix_index_mode
        else:
            eff_prefix_index_mode = "radix" if enable_prefix_cache else "none"
        if prefix_cache_eviction not in SUPPORTED_PREFIX_EVICTION_POLICIES:
            raise IllmError(ErrorCode.UNSUPPORTED, f"unsupported prefix_cache_eviction: {prefix_cache_eviction}")
        if prefix_cache_max_pages is not None and (
            type(prefix_cache_max_pages) is not int or prefix_cache_max_pages < 1
        ):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "prefix_cache_max_pages must be a positive integer or None")
        if prefix_tiebreak is not None and prefix_tiebreak not in SUPPORTED_PREFIX_TIEBREAK_POLICIES:
            raise IllmError(ErrorCode.UNSUPPORTED, f"unsupported prefix_tiebreak: {prefix_tiebreak}")
        eff_prefix_tiebreak = (
            ("prefix_tiebreak_v1" if eff_prefix_index_mode == "radix" else "off")
            if prefix_tiebreak is None
            else prefix_tiebreak
        )
        if type(require_explicit_prefix_namespace) is not bool:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "require_explicit_prefix_namespace must be bool")
        resolved_default_ns = resolve_prefix_namespace(
            prefix_namespace,
            require_explicit_namespace=False,
            default_namespace="engine-local-default",
        )
        if not isinstance(prefix_namespace_salt, str):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "prefix_namespace_salt must be str")
        if prefill_mode not in SUPPORTED_PREFILL_MODES:
            raise IllmError(ErrorCode.UNSUPPORTED, f"unsupported prefill_mode: {prefill_mode}")
        if decode_reservation_policy not in SUPPORTED_DECODE_RESERVATION_POLICIES:
            raise IllmError(ErrorCode.UNSUPPORTED, f"unsupported decode_reservation_policy: {decode_reservation_policy}")
        if attention_backend not in SUPPORTED_ATTENTION_BACKENDS:
            raise IllmError(ErrorCode.UNSUPPORTED, f"unsupported attention_backend: {attention_backend}")
        if chunk_size_tokens is not None and (type(chunk_size_tokens) is not int or chunk_size_tokens < 1):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "chunk_size_tokens must be a positive integer or None")
        if kv_mode not in {"none", "contiguous", "paged"}:
            raise IllmError(ErrorCode.UNSUPPORTED, "kv_mode must be none, contiguous, or paged")
        if type(poison_free_slots) is not bool:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "poison_free_slots must be bool")
        if preemption_mode not in SUPPORTED_PREEMPTION_MODES:
            raise IllmError(ErrorCode.UNSUPPORTED, "preemption_mode must be disabled or recompute")
        if victim_policy not in SUPPORTED_VICTIM_POLICIES:
            raise IllmError(ErrorCode.UNSUPPORTED, f"unsupported victim_policy: {victim_policy}")
        if type(max_preemptions_per_request) is not int or max_preemptions_per_request < 0:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "max_preemptions_per_request must be a nonnegative integer")
        if type(min_residency_steps) is not int or min_residency_steps < 0:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "min_residency_steps must be a nonnegative integer")
        if preemption_mode == "recompute" and kv_mode != "paged":
            raise IllmError(ErrorCode.UNSUPPORTED, "preemption_mode='recompute' requires kv_mode='paged'")
        if kv_mode != "paged" and (page_size_tokens is not None or max_kv_pages is not None):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "page_size_tokens and max_kv_pages require kv_mode='paged'")
        eff_page_size: int | None = None
        if kv_mode == "paged":
            eff_page_size = 16 if page_size_tokens is None else page_size_tokens
            if type(eff_page_size) is not int or eff_page_size < 1:
                raise IllmError(ErrorCode.INVALID_ARGUMENT, "page_size_tokens must be a positive integer")
            if max_kv_pages is not None and (type(max_kv_pages) is not int or max_kv_pages < 1):
                raise IllmError(ErrorCode.INVALID_ARGUMENT, "max_kv_pages must be a positive integer")
        if not isinstance(model, (str, Path)) or not str(model):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "model must be a local profile or fixture")
        if not isinstance(device, str) or re.fullmatch(r"cpu|cuda(?::[0-9]+)?", device) is None:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "device must be cpu, cuda or cuda:<index>")
        if type(exporter_capacity) is not int or exporter_capacity < 1:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "exporter_capacity must be a positive integer")
        if type(memory_budget_bytes) is not int or memory_budget_bytes < 1:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "memory_budget_bytes must be a positive integer")
        if max_context_tokens is not None and (type(max_context_tokens) is not int or max_context_tokens < 1):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "max_context_tokens must be a positive integer or None")
        if batching_mode not in {"single_request", "continuous_sync"}:
            raise IllmError(ErrorCode.UNSUPPORTED, "batching_mode must be single_request or continuous_sync")
        if scheduler_policy not in {"fcfs_aging_v1", "fcfs_v1"}:
            raise IllmError(ErrorCode.UNSUPPORTED, "scheduler_policy must be fcfs_aging_v1 or fcfs_v1")
        if type(max_active_sequences) is not int or max_active_sequences < 1:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "max_active_sequences must be a positive integer")
        if type(max_stream_queue_chunks) is not int or max_stream_queue_chunks < 1:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "max_stream_queue_chunks must be a positive integer")
        if type(decode_protection) is not bool:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "decode_protection must be bool")
        if type(aging_threshold_steps) is not int or aging_threshold_steps < 1:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "aging_threshold_steps must be a positive integer")
        if max_step_tokens is not None and (type(max_step_tokens) is not int or max_step_tokens < 1):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "max_step_tokens must be a positive integer or None")
        if max_prefill_tokens_per_step is not None and (type(max_prefill_tokens_per_step) is not int or max_prefill_tokens_per_step < 1):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "max_prefill_tokens_per_step must be a positive integer or None")

        use_batching = batching_mode == "continuous_sync" or max_active_sequences > 1
        if capture_profile == "engine-r1" and (kv_mode != "paged" or not use_batching):
            raise IllmError(
                ErrorCode.UNSUPPORTED,
                "capture_profile='engine-r1' strictly requires kv_mode='paged' and continuous batching",
                {"kv_mode": kv_mode, "batching_mode": batching_mode, "max_active_sequences": max_active_sequences},
            )
        if eff_prefix_index_mode == "radix" and (kv_mode != "paged" or not use_batching):
            raise IllmError(
                ErrorCode.UNSUPPORTED,
                "prefix_index_mode='radix' strictly requires kv_mode='paged' and continuous batching",
            )
        if prefill_mode == "chunked" and (kv_mode != "paged" or not use_batching):
            raise IllmError(
                ErrorCode.UNSUPPORTED,
                "prefill_mode='chunked' strictly requires kv_mode='paged' and continuous batching",
            )
        if use_batching and kv_mode == "none":
            raise IllmError(ErrorCode.UNSUPPORTED, "continuous batching requires kv_mode='contiguous' or 'paged'")
        if use_batching and numerical_policy is not None:
            raise IllmError(ErrorCode.UNSUPPORTED, "continuous batching does not support numerical_policy")
        if kv_mode == "paged" and numerical_policy is not None:
            raise IllmError(ErrorCode.UNSUPPORTED, "paged KV mode does not support numerical_policy")

        if numerical_policy is not None:
            if not isinstance(numerical_policy, NumericalExecutionPolicyV1):
                raise IllmError(ErrorCode.INVALID_ARGUMENT, "numerical_policy must be a registered policy object")
            if device != "cpu":
                raise IllmError(ErrorCode.UNSUPPORTED, "policy CPU implementation rejects CUDA before model loading")
            try:
                numerical_policy.validate_kv_mode(kv_mode)
            except NumericalPolicyError as exc:
                raise IllmError(ErrorCode.UNSUPPORTED, str(exc)) from exc
        self._numerical_policy = numerical_policy
        self._use_batching = use_batching
        self._batching_mode = "continuous_sync" if use_batching else "single_request"
        self._max_active_sequences = max_active_sequences
        self._scheduler_policy = scheduler_policy
        self._max_stream_queue_chunks = max_stream_queue_chunks
        self._preemption_mode = preemption_mode
        self._max_preemptions_per_request = max_preemptions_per_request
        self._min_residency_steps = min_residency_steps
        self._victim_policy = victim_policy
        try:
            self._loaded: LoadedModel = load_model(model, device=device, project_root=project_root)
            capacity = self._loaded.max_context_tokens if max_context_tokens is None else max_context_tokens
            if type(capacity) is not int or not 1 <= capacity <= self._loaded.max_context_tokens:
                raise IllmError(ErrorCode.INVALID_ARGUMENT, "max_context_tokens exceeds the selected profile")
            self._device = str(self._loaded.reference.canonical_weight("model.embed_tokens.weight").device)
            eff_step_tokens = capacity if max_step_tokens is None else max_step_tokens
            eff_prefill_tokens = (
                min(capacity, eff_step_tokens)
                if max_prefill_tokens_per_step is None
                else max_prefill_tokens_per_step
            )
            eff_chunk_size_tokens: int | None = chunk_size_tokens
            if prefill_mode == "chunked":
                eff_chunk_size_tokens = min(8, eff_prefill_tokens) if chunk_size_tokens is None else chunk_size_tokens
                if eff_chunk_size_tokens <= 0 or eff_chunk_size_tokens > eff_prefill_tokens:
                    raise IllmError(
                        ErrorCode.INVALID_ARGUMENT,
                        "chunk_size_tokens must be positive and <= max_prefill_tokens_per_step",
                    )
            candidate_enabled_m7b = (
                optimization is not None
                and optimization.selected_branch == "m7b"
                and optimization.candidate_enabled
            )
            candidate_ws_bytes = (
                int((optimization.branch_config or {}).get("candidate_workspace_bytes", 0))
                if candidate_enabled_m7b and optimization is not None
                else 0
            )
            memory_plan: MemoryPlan | PolicyMemoryPlan
            if use_batching:
                admission_cfg = AdmissionConfig(
                    max_active_sequences=max_active_sequences,
                    max_queued_requests=max_queued_requests,
                    max_queued_tokens=max_queued_tokens,
                    max_step_tokens=eff_step_tokens,
                    max_prefill_tokens_per_step=eff_prefill_tokens,
                    capacity_tokens=capacity,
                    low_watermark_requests=low_watermark_requests,
                    high_watermark_requests=high_watermark_requests,
                    low_watermark_tokens=low_watermark_tokens,
                    high_watermark_tokens=high_watermark_tokens,
                    prefill_mode=prefill_mode,
                )
                step_budget = StepBudgetV1(
                    max_step_tokens=eff_step_tokens,
                    max_prefill_tokens_per_step=eff_prefill_tokens,
                    max_active_sequences=max_active_sequences,
                    decode_protection=decode_protection,
                    aging_threshold_steps=aging_threshold_steps,
                    scheduler_policy=scheduler_policy,
                    preemption_mode=preemption_mode,
                    max_preemptions_per_request=max_preemptions_per_request,
                    min_residency_steps=min_residency_steps,
                    victim_policy=victim_policy,
                    prefill_mode=prefill_mode,
                    chunk_size_tokens=eff_chunk_size_tokens,
                    decode_reservation_policy=decode_reservation_policy,
                    prefix_index_mode=eff_prefix_index_mode,
                    prefix_tiebreak=eff_prefix_tiebreak if eff_prefix_index_mode == "radix" else "off",
                    prefix_eviction_policy=prefix_cache_eviction if eff_prefix_index_mode == "radix" else "none",
                    prefix_cache_max_pages=prefix_cache_max_pages if eff_prefix_index_mode == "radix" else None,
                )
                if kv_mode == "paged":
                    assert eff_page_size is not None
                    resolved_pages = max_kv_pages
                    if resolved_pages is None:
                        budget_plan = build_memory_plan(
                            self._loaded,
                            kv_mode,
                            capacity,
                            memory_budget_bytes,
                            max_active_sequences=max_active_sequences,
                            max_step_tokens=eff_step_tokens,
                            page_size_tokens=eff_page_size,
                            max_kv_pages=None,
                        )
                        assert budget_plan.max_kv_pages is not None
                        cap_pages = max_active_sequences * math.ceil(capacity / eff_page_size)
                        resolved_pages = min(budget_plan.max_kv_pages, cap_pages)
                    ref_memory_plan = build_memory_plan(
                        self._loaded,
                        kv_mode,
                        capacity,
                        memory_budget_bytes,
                        max_active_sequences=max_active_sequences,
                        max_step_tokens=eff_step_tokens,
                        page_size_tokens=eff_page_size,
                        max_kv_pages=resolved_pages,
                    )
                    if candidate_enabled_m7b:
                        memory_plan = build_candidate_memory_plan(
                            self._loaded,
                            kv_mode,
                            capacity,
                            memory_budget_bytes,
                            candidate_workspace_bytes=candidate_ws_bytes,
                            max_active_sequences=max_active_sequences,
                            max_step_tokens=eff_step_tokens,
                            page_size_tokens=eff_page_size,
                            max_kv_pages=resolved_pages,
                            reference_plan=ref_memory_plan,
                        )
                    else:
                        memory_plan = ref_memory_plan
                else:
                    ref_memory_plan = build_memory_plan(
                        self._loaded,
                        kv_mode,
                        capacity,
                        memory_budget_bytes,
                        max_active_sequences=max_active_sequences,
                        max_step_tokens=eff_step_tokens,
                    )
                    if candidate_enabled_m7b:
                        memory_plan = build_candidate_memory_plan(
                            self._loaded,
                            kv_mode,
                            capacity,
                            memory_budget_bytes,
                            candidate_workspace_bytes=candidate_ws_bytes,
                            max_active_sequences=max_active_sequences,
                            max_step_tokens=eff_step_tokens,
                            reference_plan=ref_memory_plan,
                        )
                    else:
                        memory_plan = ref_memory_plan
            else:
                admission_cfg = None
                step_budget = None
                if kv_mode == "paged":
                    assert eff_page_size is not None
                    resolved_pages = max_kv_pages
                    if resolved_pages is None:
                        budget_plan = build_memory_plan(
                            self._loaded,
                            kv_mode,
                            capacity,
                            memory_budget_bytes,
                            page_size_tokens=eff_page_size,
                            max_kv_pages=None,
                        )
                        assert budget_plan.max_kv_pages is not None
                        resolved_pages = min(budget_plan.max_kv_pages, math.ceil(capacity / eff_page_size))
                    ref_memory_plan = build_memory_plan(
                        self._loaded,
                        kv_mode,
                        capacity,
                        memory_budget_bytes,
                        page_size_tokens=eff_page_size,
                        max_kv_pages=resolved_pages,
                    )
                    if candidate_enabled_m7b:
                        memory_plan = build_candidate_memory_plan(
                            self._loaded,
                            kv_mode,
                            capacity,
                            memory_budget_bytes,
                            candidate_workspace_bytes=candidate_ws_bytes,
                            page_size_tokens=eff_page_size,
                            max_kv_pages=resolved_pages,
                            reference_plan=ref_memory_plan,
                        )
                    else:
                        memory_plan = ref_memory_plan
                else:
                    if numerical_policy is not None:
                        memory_plan = build_policy_memory_plan(
                            self._loaded,
                            numerical_policy,
                            kv_mode,
                            capacity,
                            memory_budget_bytes,
                            project_root=(project_root or Path.cwd()).resolve(),
                        )
                    else:
                        ref_memory_plan = build_memory_plan(self._loaded, kv_mode, capacity, memory_budget_bytes)
                        if candidate_enabled_m7b:
                            memory_plan = build_candidate_memory_plan(
                                self._loaded,
                                kv_mode,
                                capacity,
                                memory_budget_bytes,
                                candidate_workspace_bytes=candidate_ws_bytes,
                                reference_plan=ref_memory_plan,
                            )
                        else:
                            memory_plan = ref_memory_plan
            self._memory_plan = memory_plan
            self.memory_plan.require_admission(1)
            self._execution_binding = (self._memory_plan.execution_binding
                                       if isinstance(self._memory_plan, PolicyMemoryPlan) else None)
            self._detokenizers = DetokenizerFactory(self._loaded.tokenizer, self._loaded.assets_directory / "tokenizer.json")
        except EmergencyAbandon:
            raise
        except Exception as exc:
            raise _error(exc) from exc
        self._prefill_mode = prefill_mode
        self._chunk_size_tokens = eff_chunk_size_tokens
        self._decode_reservation_policy = decode_reservation_policy
        self._attention_backend = attention_backend
        self._chunk_policy_dict = ChunkPolicyV1(
            prefill_mode=prefill_mode,
            chunk_size_tokens=eff_chunk_size_tokens,
            decode_reservation_policy=decode_reservation_policy,
        ).to_dict()
        self._chunk_policy_digest = sha256_json(self._chunk_policy_dict)
        self._model = str(model)
        self._kv_mode = kv_mode
        self._capacity = capacity
        self._page_size_tokens: int | None = self._memory_plan.page_size_tokens if isinstance(self._memory_plan, MemoryPlan) else None
        self._max_kv_pages: int | None = self._memory_plan.max_kv_pages if isinstance(self._memory_plan, MemoryPlan) else None
        eff_prefix_max_pages: int | None = None
        if eff_prefix_index_mode == "radix":
            assert self._max_kv_pages is not None
            eff_prefix_max_pages = self._max_kv_pages if prefix_cache_max_pages is None else prefix_cache_max_pages
            if eff_prefix_max_pages > self._max_kv_pages:
                raise IllmError(
                    ErrorCode.INVALID_ARGUMENT,
                    "prefix_cache_max_pages cannot exceed max_kv_pages",
                )
        elif prefix_cache_max_pages is not None and self._max_kv_pages is not None and prefix_cache_max_pages > self._max_kv_pages:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "prefix_cache_max_pages cannot exceed max_kv_pages",
            )
        self._prefix_index_mode = eff_prefix_index_mode
        self._prefix_cache_eviction = prefix_cache_eviction
        self._prefix_cache_max_pages = eff_prefix_max_pages
        self._prefix_tiebreak = eff_prefix_tiebreak if eff_prefix_index_mode == "radix" else "off"
        self._prefix_namespace = resolved_default_ns
        self._prefix_namespace_salt = prefix_namespace_salt
        self._require_explicit_prefix_namespace = require_explicit_prefix_namespace
        self._prefix_hits = 0
        self._prefix_misses = 0
        self._prefix_evictions = 0
        self._prefix_stale_aborts = 0
        self._prefix_drain_clean = True
        self._prefix_drain_latched = False
        self._tx_seq = 0
        self._poison_free_slots = poison_free_slots
        self._gate = Lock()
        self._state_lock = RLock()
        self._event_lock = RLock()
        self._active: _RequestRuntime | None = None
        self._seen_ids: set[str] = set()
        self._terminals: dict[str, tuple[str, bool, str | None]] = {}
        self._quarantine: list[_RequestRuntime] = []
        self._closed = False
        self._draining = False
        self._unhealthy = False
        self._last_events: tuple[StreamingEvent, ...] = ()
        self._last_result: GenerationResult | None = None
        self._observations: list[RequestObservation] = []
        self._rejected_count = 0
        self._bus = EventBus((), tuple(exporters), best_effort_capacity=exporter_capacity)
        self._identity = self._build_identity((project_root or Path.cwd()).resolve())

        self._wakeup_cond = Condition(self._state_lock)
        self._admission: HardAdmission | None = HardAdmission(admission_cfg) if admission_cfg is not None else None
        self._step_budget: StepBudgetV1 | None = step_budget
        self._scheduler: Scheduler | None = Scheduler() if use_batching else None
        self._slot_pool: ContiguousSlotPool | None = None
        self._paged_store: PagedKVStore | None = None
        self._batched_executor: BatchedEagerExecutor | None = None
        self._waiting: dict[str, _BatchedRequestRuntime] = {}
        self._preempted: dict[str, _BatchedRequestRuntime] = {}
        self._active_batch: dict[str, _BatchedRequestRuntime] = {}
        self._quarantine_batch: list[_BatchedRequestRuntime] = []
        self._snapshot_version = 0
        self._step_id = 0
        self._batched_seq = 0
        self._preemption_seq = 0
        self._batched_events: deque[BatchedEvent] = deque(maxlen=16384)
        self._preemption_events: deque[dict[str, Any]] = deque(maxlen=4096)
        self._schedule_plans: deque[SchedulePlanV1] = deque(maxlen=512)
        self._schedule_records: deque[dict[str, Any]] = deque(maxlen=4096)
        self._schedule_request_summaries: dict[str, dict[str, Any]] = {}
        self._stop_scheduler = False
        self._scheduler_thread: Thread | None = None
        self._prefix_index: NoPrefixIndex | RadixPrefixIndex = NoPrefixIndex(
            page_size_tokens=self._page_size_tokens or 1
        )
        self._pool_identity: CachePoolIdentityV1 | None = None
        self._default_input_template_digest = sha256_json(
            {"tokenizer": self._loaded.tokenizer.to_dict(), "normalization": "v07-default-v1"}
        )
        self._executor_mode = executor_mode
        self._optimization = optimization
        self._graph_executor: GraphExecutor | None = None
        self._optimization_adapter: OptimizationAdapter = ReferenceOnlyAdapter()
        paged_layout_for_graph: PagedKVLayoutSpec | None = None
        if use_batching:
            if kv_mode == "paged":
                assert self._page_size_tokens is not None and self._max_kv_pages is not None
                paged_layout = PagedKVLayoutSpec.for_model(
                    self._loaded.spec,
                    device=self._device,
                    page_size_tokens=self._page_size_tokens,
                    num_pages=self._max_kv_pages,
                )
                paged_layout_for_graph = paged_layout
                self._paged_store = PagedKVStore(paged_layout, poison_free_slots=poison_free_slots)
                if self._prefix_index_mode == "radix":
                    assert self._prefix_cache_max_pages is not None
                    if self._step_budget is not None:
                        self._step_budget = StepBudgetV1(
                            max_step_tokens=self._step_budget.max_step_tokens,
                            max_prefill_tokens_per_step=self._step_budget.max_prefill_tokens_per_step,
                            max_active_sequences=self._step_budget.max_active_sequences,
                            decode_protection=self._step_budget.decode_protection,
                            aging_threshold_steps=self._step_budget.aging_threshold_steps,
                            scheduler_policy=self._step_budget.scheduler_policy,
                            preemption_mode=self._step_budget.preemption_mode,
                            max_preemptions_per_request=self._step_budget.max_preemptions_per_request,
                            min_residency_steps=self._step_budget.min_residency_steps,
                            victim_policy=self._step_budget.victim_policy,
                            prefill_mode=self._step_budget.prefill_mode,
                            chunk_size_tokens=self._step_budget.chunk_size_tokens,
                            decode_reservation_policy=self._step_budget.decode_reservation_policy,
                            prefix_index_mode="radix",
                            prefix_tiebreak=self._prefix_tiebreak,
                            prefix_eviction_policy=self._prefix_cache_eviction,
                            prefix_cache_max_pages=self._prefix_cache_max_pages,
                        )
                    self._prefix_index = RadixPrefixIndex(
                        page_size_tokens=self._page_size_tokens,
                        max_pages=self._prefix_cache_max_pages,
                        store=self._paged_store,
                    )
                    spec = self._loaded.spec
                    sw_contract_digest = sha256_json(
                        {
                            "schema_version": 1,
                            "architecture": spec.architecture,
                            "activation": spec.activation,
                            "qkv_bias": spec.qkv_bias,
                            "attention_output_bias": spec.attention_output_bias,
                            "mlp_bias": spec.mlp_bias,
                            "weight_layout_id": spec.weight_layout_id,
                            "autocast": False,
                            "tf32_matmul": False,
                            "tf32_cudnn": False,
                        }
                    )
                    kv_layout_digest = sha256_json(
                        {
                            "layout_id": paged_layout.layout_id,
                            "page_size_tokens": paged_layout.page_size_tokens,
                            "num_layers": paged_layout.num_layers,
                            "num_kv_heads": paged_layout.num_kv_heads,
                            "head_dim": paged_layout.head_dim,
                            "dtype": paged_layout.dtype,
                        }
                    )
                    rope_digest = sha256_json(
                        {
                            "rope_theta": spec.rope_theta,
                            "rope_scaling": spec.rope_scaling,
                            "max_position_embeddings": spec.max_position_embeddings,
                            "head_dim": spec.head_dim,
                        }
                    )
                    self._pool_identity = CachePoolIdentityV1(
                        software_numerical_contract_digest=sw_contract_digest,
                        model_spec_id=spec.spec_id,
                        weights_digest=self._loaded.weight_manifest["weights_digest"],
                        load_manifest_digest=self._loaded.weight_manifest["manifest_digest"],
                        runtime_dtype=spec.runtime_dtype,
                        kv_layout_id=paged_layout.layout_id,
                        kv_layout_digest=kv_layout_digest,
                        rope_position_config_digest=rope_digest,
                        attention_backend_contract=self._attention_backend,
                        adapter_identity="none",
                    )
                if (
                    optimization is not None
                    and optimization.selected_branch == "m7b"
                    and optimization.candidate_enabled
                ):
                    self._graph_executor = GraphExecutor(
                        self._loaded,
                        kv_mode=kv_mode,
                        kv_layout_id=paged_layout.layout_id,
                        page_size_tokens=self._page_size_tokens,
                        batching_mode=self._batching_mode,
                        max_active_sequences=max_active_sequences,
                        uses_prefix_cache=(self._prefix_index_mode == "radix"),
                        candidate_id=optimization.candidate_id or "m7b-compile-only-v1",
                        candidate_mode=optimization.candidate_mode or "compile_only",
                        branch_config=optimization.branch_config,
                    )
                    self._optimization_adapter = self._graph_executor.adapter
                incremental = IncrementalDecoder(self._loaded.reference, paged_layout)
                self._batched_executor = BatchedEagerExecutor(
                    self._loaded,
                    self._paged_store,
                    incremental,
                    graph_executor=self._graph_executor,
                )
            else:
                layout = KVLayoutSpec.for_model(self._loaded.spec, device=self._device, capacity=capacity)
                self._slot_pool = ContiguousSlotPool(layout, max_active_sequences)
                if (
                    optimization is not None
                    and optimization.selected_branch == "m7b"
                    and optimization.candidate_enabled
                ):
                    self._graph_executor = GraphExecutor(
                        self._loaded,
                        kv_mode=kv_mode,
                        kv_layout_id=layout.layout_id,
                        page_size_tokens=self._page_size_tokens or 1,
                        batching_mode=self._batching_mode,
                        max_active_sequences=max_active_sequences,
                        uses_prefix_cache=False,
                        candidate_id=optimization.candidate_id or "m7b-compile-only-v1",
                        candidate_mode=optimization.candidate_mode or "compile_only",
                        branch_config=optimization.branch_config,
                    )
                    self._optimization_adapter = self._graph_executor.adapter
                incremental = IncrementalDecoder(self._loaded.reference, layout)
                self._batched_executor = BatchedEagerExecutor(
                    self._loaded,
                    self._slot_pool,
                    incremental,
                    graph_executor=self._graph_executor,
                )
        elif (
            optimization is not None
            and optimization.selected_branch == "m7b"
            and optimization.candidate_enabled
        ):
            self._graph_executor = GraphExecutor(
                self._loaded,
                kv_mode=kv_mode,
                kv_layout_id=self._loaded.spec.kv_layout_id,
                page_size_tokens=self._page_size_tokens or 1,
                batching_mode=self._batching_mode,
                max_active_sequences=max_active_sequences,
                uses_prefix_cache=False,
                candidate_id=optimization.candidate_id or "m7b-compile-only-v1",
                candidate_mode=optimization.candidate_mode or "compile_only",
                branch_config=optimization.branch_config,
            )
            self._optimization_adapter = self._graph_executor.adapter
        del paged_layout_for_graph

        self._capture_profile = capture_profile
        self._r1_observer: EngineR1Observer | None = None
        if capture_profile == "engine-r1" or (capture_profile == "metrics" and eff_capture_path is not None):
            self._r1_observer = EngineR1Observer(
                self,
                capture_profile=capture_profile,
                capture_path=eff_capture_path,
                checkpoint_interval_steps=checkpoint_interval_steps,
                input_capture_mode=input_capture_mode,
                capture_quotas=capture_quotas,
            )

        if self._optimization is not None:
            opt_outcome = (
                "NoCandidate"
                if self._optimization.selected_branch is None
                else (
                    "No-go"
                    if (self._optimization.experimental_repro or not self._optimization.candidate_enabled)
                    else "Adopt"
                )
            )
            self._emit_batched_event(
                BK.OPTIMIZATION_SELECTED,
                {
                    "selection_manifest_digest": sha256_json(
                        {
                            "selected_branch": self._optimization.selected_branch,
                            "candidate_id": self._optimization.candidate_id,
                            "candidate_enabled": self._optimization.candidate_enabled,
                            "candidate_mode": self._optimization.candidate_mode,
                        }
                    ),
                    "selected_branch": self._optimization.selected_branch,
                    "outcome": opt_outcome,
                    "reference_config_digest": sha256_json(self._identity),
                },
                telemetry="request",
            )

        if use_batching:
            self._scheduler_thread = Thread(
                target=self._scheduler_loop,
                name="illm-v03-scheduler",
                daemon=True,
            )
            self._scheduler_thread.start()

    def _build_identity(self, root: Path) -> dict[str, Any]:
        commit, dirty = "unversioned", True
        try:
            commit_run = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False)
            status_run = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=False)
            if commit_run.returncode == status_run.returncode == 0:
                commit, dirty = commit_run.stdout.strip(), bool(status_run.stdout.strip())
        except OSError:
            pass
        toolchain_digest = sha256_json({"binding": "unbound-development"})
        bound = False
        manifest_path = os.environ.get("ILLM_TOOLCHAIN_MANIFEST")
        if manifest_path:
            manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
            toolchain_digest = str(manifest["manifest_digest"])
            bound = True
        return {"engine_version": __version__, "git_commit": commit, "git_dirty": dirty,
                "toolchain_digest": toolchain_digest, "toolchain_bound": bound,
                "device": self.device, "dtype": self._loaded.spec.runtime_dtype,
                "model_spec_id": self.model_spec_id,
                "weights_digest": self._loaded.weight_manifest["weights_digest"],
                "load_manifest_digest": self._loaded.weight_manifest["manifest_digest"],
                "tokenizer_digest": sha256_json(self._loaded.tokenizer.to_dict()),
                "kv_mode": self.kv_mode, "memory_plan_evidence_kind": "static_conservative_estimate"}

    @property
    def model_spec_id(self) -> str:
        return self._loaded.spec.spec_id

    @property
    def model(self) -> str:
        return self._model

    @property
    def device(self) -> str:
        return self._device

    @property
    def kv_mode(self) -> str:
        return self._kv_mode

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def memory_plan(self) -> MemoryPlan | PolicyMemoryPlan:
        return self._memory_plan

    @property
    def numerical_policy(self) -> NumericalExecutionPolicyV1 | None:
        return self._numerical_policy

    @property
    def optimization_status(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "executor_mode": self._executor_mode,
                "optimization": self._optimization.to_dict() if self._optimization is not None else None,
                "adapter_stats": dict(self._optimization_adapter.stats),
                "graph_stats": self._graph_executor.stats if self._graph_executor is not None else None,
            }

    def _runtime_execution_metadata(
        self, runtime: _RequestRuntime | _BatchedRequestRuntime
    ) -> tuple[str | None, str | None]:
        if self._optimization is None:
            return None, None
        if runtime.fallback_steps > 0:
            return "fallback", runtime.last_fallback_reason
        if runtime.candidate_steps > 0:
            return "candidate", None
        return "reference", runtime.last_fallback_reason

    def _initial_metadata_execution(self) -> tuple[str | None, str | None]:
        if self._optimization is None:
            return None, None
        if not self._optimization.candidate_enabled or self._optimization.selected_branch is None:
            return "reference", None
        stats = self._optimization_adapter.stats
        if stats.get("circuit_open"):
            reason = stats.get("circuit_open_reason")
            return "reference", f"CIRCUIT_OPEN:{reason}" if reason else "CIRCUIT_OPEN"
        return "candidate", None

    def _emit_optimization_decision(self, *, step_id: int, decision: OptimizationDecision) -> None:
        branch = decision.branch or (
            self._optimization.selected_branch if self._optimization is not None else "m7b"
        ) or "m7b"
        self._emit_batched_event(
            BK.CANDIDATE_DISPATCHED,
            {
                "step_id": step_id,
                "branch": branch,
                "candidate_id": decision.candidate_id or "reference",
                "execution_path": decision.execution_path,
                "capability_supported": decision.capability_supported,
                "conversion_cost_ns": decision.conversion_cost_ns,
            },
            telemetry="request",
        )
        if decision.execution_path == "fallback" and decision.fallback_reason:
            self._emit_batched_event(
                BK.CANDIDATE_FALLBACK,
                {
                    "step_id": step_id,
                    "branch": branch,
                    "fallback_reason": decision.fallback_reason,
                    "execution_path": "fallback",
                },
                telemetry="request",
            )

    @property
    def last_events(self) -> tuple[StreamingEvent, ...]:
        return self._last_events

    @property
    def last_result(self) -> GenerationResult | None:
        return self._last_result

    @property
    def exporter_status(self) -> dict[str, int]:
        return {"error_count": self._bus.exporter_error_count, "copy_drop_count": self._bus.exporter_drop_count,
                "queue_high_watermark": self._bus.exporter_queue_high_watermark}

    @property
    def r1_capture_status(self) -> dict[str, Any] | None:
        with self._state_lock:
            if self._r1_observer is None:
                return None
            return self._r1_observer.status_summary

    def finalize_r1_capture(self) -> dict[str, Any] | None:
        """Finalize and return Capture Bundle v1 manifest/status (or None if capture_profile is off/R0)."""
        with self._state_lock:
            if self._r1_observer is None:
                return None
            return self._r1_observer.finalize()

    def export_r1_capture(self, path: Path | str) -> dict[str, Any]:
        """Materialize and finalize a Capture Bundle v1 for an engine-r1 session without initial capture_path."""
        with self._state_lock:
            if self._r1_observer is None:
                raise IllmError(ErrorCode.UNSUPPORTED, "export_r1_capture requires capture_profile='engine-r1'")
            return self._r1_observer.export_to(path)

    @property
    def observations(self) -> tuple[RequestObservation, ...]:
        with self._state_lock:
            return tuple(self._observations)

    def metrics(self) -> dict[str, Any]:
        with self._state_lock:
            if self._use_batching:
                if self._unhealthy or self._quarantine_batch or self._waiting or self._preempted or self._active_batch:
                    unresolved = [
                        *self._quarantine_batch,
                        *self._waiting.values(),
                        *self._preempted.values(),
                        *self._active_batch.values(),
                    ]
                    raise IllmError(ErrorCode.CAPTURE_INCOMPLETE, "latency report has unresolved accepted requests",
                                    {"unresolved_owned_requests": len(unresolved),
                                     "unresolved_accepted_requests": sum(bool(item.accepted_ns) for item in unresolved)})
                return build_streaming_metrics(self.observations)
            if self._unhealthy or self._quarantine or (self._active is not None and not self._active.terminal_ready):
                unresolved_v2 = [*self._quarantine]
                if self._active is not None and all(self._active is not item for item in unresolved_v2):
                    unresolved_v2.append(self._active)
                raise IllmError(ErrorCode.CAPTURE_INCOMPLETE, "latency report has unresolved accepted requests",
                                {"unresolved_owned_requests": len(unresolved_v2),
                                 "unresolved_accepted_requests": sum(bool(item.accepted_ns) for item in unresolved_v2)})
            return build_streaming_metrics(self.observations)

    @property
    def batched_events(self) -> tuple[BatchedEvent, ...]:
        with self._state_lock:
            return tuple(self._batched_events)

    @property
    def preemption_events(self) -> tuple[dict[str, Any], ...]:
        with self._state_lock:
            return tuple(self._preemption_events)

    @property
    def preemption_status(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "preemption_mode": self._preemption_mode,
                "victim_policy": self._victim_policy,
                "max_preemptions_per_request": self._max_preemptions_per_request,
                "min_residency_steps": self._min_residency_steps,
                "preempted_requests": len(self._preempted),
                "preempt_pending_requests": sum(
                    1 for rt in self._active_batch.values() if rt.phase == "PREEMPT_PENDING"
                ),
                "recomputing_requests": sum(
                    1 for rt in self._active_batch.values() if rt.is_recomputing
                ),
            }

    @property
    def schedule_plans(self) -> tuple[SchedulePlanV1, ...]:
        with self._state_lock:
            return tuple(self._schedule_plans)

    @property
    def prefix_cache_status(self) -> dict[str, Any] | None:
        with self._state_lock:
            if self._prefix_index_mode == "none":
                return None
            assert isinstance(self._prefix_index, RadixPrefixIndex)
            return {
                "mode": self._prefix_index_mode,
                "index_version": self._prefix_index.index_version,
                "cached_pages": self._prefix_index.cached_pages,
                "max_pages": self._prefix_cache_max_pages,
                "eviction_policy": self._prefix_cache_eviction,
                "hits": self._prefix_hits,
                "misses": self._prefix_misses,
                "evictions": self._prefix_evictions,
                "stale_aborts": self._prefix_stale_aborts,
                "drain_clean": self._prefix_drain_clean,
            }

    def _next_tx_id(self, prefix: str) -> str:
        self._tx_seq += 1
        return f"{prefix}-{self._tx_seq}"

    def _extent_ownership(self, handles: Sequence[PageHandleV1]) -> dict[str, Any]:
        assert self._paged_store is not None
        if not handles:
            return {
                "request_lease_count": 0,
                "inflight_reader_writer_count": 0,
                "cache_indexed": False,
                "cache_owner": None,
            }
        lease_reqs: set[str] = set()
        ticket_ids: set[str] = set()
        all_indexed = True
        owner: str | None = self._paged_store.allocator._records[handles[0].page_id].cache_owner
        for h in handles:
            rec = self._paged_store.allocator._records[h.page_id]
            lease_reqs.update(rec.request_leases.keys())
            ticket_ids.update(rec.inflight_tickets.keys())
            if not rec.cache_indexed:
                all_indexed = False
            if rec.cache_owner != owner:
                owner = None
        return {
            "request_lease_count": len(lease_reqs),
            "inflight_reader_writer_count": len(ticket_ids),
            "cache_indexed": all_indexed,
            "cache_owner": owner,
        }

    def _snapshot_cached_leases_for_table(
        self, rid: str
    ) -> list[tuple[str, str, tuple[PageHandleV1, ...], dict[str, Any]]]:
        if self._prefix_index_mode != "radix" or self._paged_store is None:
            return []
        if rid not in self._paged_store._tables:
            return []
        table = self._paged_store.table_for(rid)
        by_extent: dict[str, tuple[str, list[PageHandleV1]]] = {}
        for h in table.pages:
            rec = self._paged_store.allocator._records[h.page_id]
            if rec.cache_owner is not None and rid in rec.request_leases:
                ext_id = rec.cache_owner.removeprefix("extent:")
                lease_id = rec.request_leases[rid]
                if ext_id not in by_extent:
                    by_extent[ext_id] = (lease_id, [])
                by_extent[ext_id][1].append(h)
        snapshots: list[tuple[str, str, tuple[PageHandleV1, ...], dict[str, Any]]] = []
        for ext_id, (lease_id, ext_handles) in by_extent.items():
            h_tuple = tuple(ext_handles)
            snapshots.append((ext_id, lease_id, h_tuple, self._extent_ownership(h_tuple)))
        return snapshots

    def _emit_lease_released_events(
        self,
        rid: str,
        snapshots: Sequence[tuple[str, str, tuple[PageHandleV1, ...], dict[str, Any]]],
        *,
        telemetry: str,
    ) -> None:
        if not snapshots or self._prefix_index_mode != "radix" or self._paged_store is None:
            return
        tx_id = self._next_tx_id("tx-rel")
        cur_ver = self._prefix_index.index_version
        for ext_id, lease_id, ext_handles, ownership_before in snapshots:
            ownership_after = self._extent_ownership(ext_handles)
            self._emit_batched_event(
                BK.KV_REQUEST_LEASE_RELEASED,
                {
                    "transaction_id": tx_id,
                    "request_id": rid,
                    "request_lease_id": lease_id,
                    "extent_id": ext_id,
                    "expected_index_version": cur_ver,
                    "actual_index_version": cur_ver,
                    "handles": [h.to_dict() for h in ext_handles],
                    "ownership_before": ownership_before,
                    "ownership_after": ownership_after,
                },
                telemetry=telemetry,
            )

    def _emit_kv_snapshot(self, *, step_id: int) -> None:
        if self._prefix_index_mode != "radix" or self._paged_store is None or self._unhealthy:
            return
        assert isinstance(self._prefix_index, RadixPrefixIndex)
        snap = self._prefix_index.snapshot()
        alloc = self._paged_store.allocator
        self._emit_batched_event(
            BK.KV_SNAPSHOT,
            {
                "step_id": step_id,
                "index_version": snap.index_version,
                "free_pages": alloc.free_pages,
                "allocated_pages": alloc.allocated_pages,
                "pending_free_pages": alloc.pending_free_pages,
                "cached_pages": snap.cached_pages,
                "extents": [ext.to_dict() for ext in snap.extents],
            },
        )

    def _execute_evict_leaf(
        self,
        intent: EvictionIntentV1,
        *,
        eviction_reason: str,
        emit_r1: bool = True,
        bump_snapshot_version: bool = False,
    ) -> EvictResult:
        assert isinstance(self._prefix_index, RadixPrefixIndex) and self._paged_store is not None
        res = self._prefix_index.evict_leaf(intent, self._paged_store)
        if not res.evicted:
            return res
        assert res.ownership_before is not None and res.ownership_after is not None
        tx_id = self._next_tx_id("tx-evict")
        handles_dicts = [h.to_dict() for h in res.handles]
        stage2_after = {**res.ownership_before, "cache_indexed": False}
        stage3_after = {**stage2_after, "cache_owner": None}
        new_handles_dicts = [
            PageHandleV1(h.allocator_instance_id, h.page_id, new_ep).to_dict()
            for h, new_ep in zip(res.handles, res.new_epochs)
        ]
        self._emit_batched_event(
            BK.KV_INDEX_ENTRY_REMOVED,
            {
                "transaction_id": tx_id,
                "extent_id": res.extent_id,
                "opaque_path_id": res.opaque_path_id,
                "eviction_reason": eviction_reason,
                "lru_seq": intent.lru_seq,
                "expected_index_version": res.index_version_before,
                "actual_index_version": res.index_version_after,
                "handles": handles_dicts,
                "ownership_before": res.ownership_before,
                "ownership_after": stage2_after,
            },
        )
        self._emit_batched_event(
            BK.KV_CACHE_OWNER_CLEARED,
            {
                "transaction_id": tx_id,
                "extent_id": res.extent_id,
                "previous_cache_owner": intent.expected_cache_owner,
                "expected_index_version": res.index_version_after,
                "actual_index_version": res.index_version_after,
                "handles": handles_dicts,
                "ownership_before": stage2_after,
                "ownership_after": stage3_after,
            },
        )
        self._emit_batched_event(
            BK.KV_PAGE_EVICTED,
            {
                "transaction_id": tx_id,
                "extent_id": res.extent_id,
                "old_epochs": list(res.old_epochs),
                "new_epochs": list(res.new_epochs),
                "fence_completed": True,
                "expected_index_version": res.index_version_after,
                "actual_index_version": res.index_version_after,
                "handles": new_handles_dicts,
                "ownership_before": stage3_after,
                "ownership_after": res.ownership_after,
            },
        )
        self._prefix_evictions += 1
        if bump_snapshot_version:
            self._snapshot_version += 1
        if emit_r1 and self._r1_observer is not None:
            self._r1_observer.on_prefix_evict_leaf(
                res,
                snapshot_version=(self._snapshot_version if bump_snapshot_version else None),
            )
        return res

    def _maybe_publish_prefix_pages(self, rt: _BatchedRequestRuntime, *, committed_tokens_override: int | None = None) -> None:
        if (
            self._prefix_index_mode != "radix"
            or self._prefix_drain_latched
            or self._paged_store is None
            or self._page_size_tokens is None
            or self._prefix_cache_max_pages is None
            or rt.prefix_key is None
            or not rt.paged_registered
        ):
            return
        assert isinstance(self._prefix_index, RadixPrefixIndex)
        rid = rt.request.request_id
        page_size = self._page_size_tokens
        ctx_tokens = rt.committed_context_tokens if committed_tokens_override is None else committed_tokens_override
        aligned_tokens = (ctx_tokens // page_size) * page_size
        num_aligned_pages = aligned_tokens // page_size
        if num_aligned_pages < 1:
            return
        table = self._paged_store.table_for(rid)
        if len(table.pages) < num_aligned_pages or len(table.committed_token_ids) < aligned_tokens:
            return
        handles = table.pages[:num_aligned_pages]
        if all(
            self._paged_store.allocator._records[h.page_id].cache_indexed
            and self._paged_store.allocator._records[h.page_id].cache_owner is not None
            for h in handles
        ):
            return
        full_key = PrefixKeyV1(
            pool_identity_digest=rt.prefix_key.pool_identity_digest,
            tokenizer_revision=rt.prefix_key.tokenizer_revision,
            input_template_digest=rt.prefix_key.input_template_digest,
            namespace=rt.prefix_key.namespace,
            token_ids=table.committed_token_ids[:aligned_tokens],
            namespace_salt=rt.prefix_key.namespace_salt,
            schema_version=rt.prefix_key.schema_version,
        )
        snap = self._prefix_index.snapshot()
        match_res = self._prefix_index.match(full_key, snap)
        already_indexed_pages = match_res.matched_tokens // page_size
        needed_new_pages = num_aligned_pages - already_indexed_pages
        if needed_new_pages <= 0:
            return
        if self._prefix_index.cached_pages + needed_new_pages > self._prefix_cache_max_pages:
            if self._prefix_cache_eviction == "lru_leaf_v1":
                while self._prefix_index.cached_pages + needed_new_pages > self._prefix_cache_max_pages:
                    cur_snap = self._prefix_index.snapshot()
                    intents = self._prefix_index.select_evictions(
                        cur_snap,
                        required_pages=1,
                        reason="INSERT_CAPACITY_EVICTION",
                    )
                    if not intents:
                        break
                    ev_res = self._execute_evict_leaf(intents[0], eviction_reason="lru_leaf_v1")
                    if not ev_res.evicted:
                        break
            if self._prefix_index.cached_pages + needed_new_pages > self._prefix_cache_max_pages:
                return
        outcome = self._prefix_index.insert_prefix(full_key, handles, self._paged_store)
        if outcome.status == "INSERTED":
            assert outcome.extent_id is not None and outcome.opaque_path_id is not None
            assert outcome.ownership_before is not None and outcome.ownership_after is not None
            tx_id = self._next_tx_id("tx-ins")
            self._emit_batched_event(
                BK.KV_PREFIX_INSERTED,
                {
                    "transaction_id": tx_id,
                    "extent_id": outcome.extent_id,
                    "opaque_path_id": outcome.opaque_path_id,
                    "prefix_key_digest": full_key.key_digest,
                    "opaque_namespace": full_key.opaque_namespace,
                    "page_count": outcome.inserted_pages,
                    "expected_index_version": outcome.index_version_before,
                    "actual_index_version": outcome.index_version_after,
                    "handles": [h.to_dict() for h in outcome.handles],
                    "ownership_before": outcome.ownership_before,
                    "ownership_after": outcome.ownership_after,
                },
                telemetry=rt.request.telemetry,
            )
            if self._r1_observer is not None:
                self._r1_observer.on_prefix_inserted(outcome)

    def _run_prefix_lookup_if_needed(
        self,
        rt: _BatchedRequestRuntime,
        prefix_snap: Any,
        *,
        is_preempted: bool,
    ) -> None:
        if self._prefix_index_mode != "radix" or self._page_size_tokens is None or rt.outcome is not None:
            return
        cur_gen = (rt.request_generation, rt.lookup_invalidation_seq)
        if rt.lookup_generation == cur_gen:
            return
        assert rt.prefix_key is not None
        assert isinstance(self._prefix_index, RadixPrefixIndex)
        rid = rt.request.request_id
        full_history = (*rt.input_ids, *rt.output) if is_preempted else rt.input_ids
        lookup_key = PrefixKeyV1(
            pool_identity_digest=rt.prefix_key.pool_identity_digest,
            tokenizer_revision=rt.prefix_key.tokenizer_revision,
            input_template_digest=rt.prefix_key.input_template_digest,
            namespace=rt.prefix_key.namespace,
            token_ids=full_history,
            namespace_salt=rt.prefix_key.namespace_salt,
            schema_version=rt.prefix_key.schema_version,
        )
        t0 = perf_counter_ns()
        match_res = self._prefix_index.match(lookup_key, prefix_snap)
        lookup_ns = perf_counter_ns() - t0
        counts = compute_prefix_reuse_counts(
            len(full_history),
            match_res.matched_tokens,
            self._page_size_tokens,
            is_generation=True,
        )
        rt.active_matched_prefix_tokens = counts.matched_tokens
        rt.active_reusable_prefix_tokens = counts.reused_tokens
        rt.active_forced_recompute_tokens = counts.forced_recompute_tokens
        rt.active_locally_computed_tokens = counts.locally_computed_tokens
        if not is_preempted:
            rt.matched_prefix_tokens = counts.matched_tokens
            rt.reused_prefix_tokens = counts.reused_tokens
            rt.forced_recompute_tokens = counts.forced_recompute_tokens
            rt.locally_computed_prompt_tokens = counts.locally_computed_tokens
        rt.matched_extent_ids = match_res.matched_extent_ids
        rt.matched_opaque_path_ids = match_res.opaque_path_ids
        rt.matched_index_version = match_res.expected_index_version
        rt.prefix_lookup_cpu_ns += lookup_ns
        rt.lookup_generation = cur_gen
        if counts.reused_tokens > 0:
            self._prefix_hits += 1
        else:
            self._prefix_misses += 1
        if not is_preempted and rid in self._schedule_request_summaries:
            self._schedule_request_summaries[rid].update(
                {
                    "matched_prefix_tokens": counts.matched_tokens,
                    "reused_prefix_tokens": counts.reused_tokens,
                    "forced_recompute_tokens": counts.forced_recompute_tokens,
                    "locally_computed_prompt_tokens": counts.locally_computed_tokens,
                    "opaque_namespace": match_res.opaque_namespace,
                    "prefix_key_digest": lookup_key.key_digest,
                }
            )
        self._emit_batched_event(
            BK.KV_PREFIX_LOOKUP,
            {
                "request_id": rid,
                "matched_prefix_tokens": counts.matched_tokens,
                "reused_prefix_tokens": counts.reused_tokens,
                "forced_recompute_tokens": counts.forced_recompute_tokens,
                "locally_computed_prompt_tokens": counts.locally_computed_tokens,
                "prefix_key_digest": lookup_key.key_digest,
                "index_version": match_res.expected_index_version,
                "opaque_namespace": match_res.opaque_namespace,
                "opaque_path_ids": list(match_res.opaque_path_ids),
                "extent_ids": list(match_res.matched_extent_ids),
                "duration_ns": lookup_ns,
            },
            telemetry=rt.request.telemetry,
        )
        if self._r1_observer is not None:
            self._r1_observer.on_prefix_lookup(rt, is_preempted=is_preempted)

    def drain_prefix_cache(self, *, wait: bool = False) -> dict[str, Any]:
        """Drain all cached prefix extents via iterative LRU leaf eviction."""
        if type(wait) is not bool:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "drain_prefix_cache wait must be bool")
        with self._state_lock:
            if self._prefix_index_mode == "none":
                return {
                    "mode": "none",
                    "drained": True,
                    "evicted_extents": 0,
                    "evicted_pages": 0,
                    "index_entries": 0,
                    "cached_pages": 0,
                    "cache_owners": 0,
                    "request_leases": 0,
                    "inflight_accesses": 0,
                    "free_pages": self._paged_store.allocator.free_pages if self._paged_store is not None else 0,
                }
            self._prefix_drain_latched = True
            if wait:
                while (
                    not self._unhealthy
                    and (self._waiting or self._preempted or self._active_batch)
                ):
                    self._wakeup_cond.wait(timeout=0.05)
            if self._unhealthy or self._paged_store is None or self._paged_store._closed:
                self._prefix_drain_clean = False
                raise IllmError(
                    ErrorCode.ENGINE_UNHEALTHY,
                    "cannot drain prefix cache on unhealthy or closed engine",
                )
            assert isinstance(self._prefix_index, RadixPrefixIndex)
            evicted_extents = 0
            evicted_pages = 0
            drained_extent_ids: list[str] = []
            drained_page_ids: list[int] = []
            while True:
                snap = self._prefix_index.snapshot()
                if not snap.extents:
                    break
                intents = self._prefix_index.select_evictions(
                    snap,
                    required_pages=max(1, snap.cached_pages),
                    reason="DRAIN_PREFIX_CACHE",
                )
                if not intents:
                    self._prefix_drain_clean = False
                    self._unhealthy = True
                    raise IllmError(
                        ErrorCode.ENGINE_UNHEALTHY,
                        "cannot drain prefix cache while active request leases or inflight accesses exist",
                        {
                            "remaining_extents": len(snap.extents),
                            "cached_pages": snap.cached_pages,
                        },
                    )
                ev_res = self._execute_evict_leaf(intents[0], eviction_reason="drain_prefix_cache", emit_r1=False)
                if not ev_res.evicted:
                    self._prefix_drain_clean = False
                    self._unhealthy = True
                    raise IllmError(
                        ErrorCode.ENGINE_UNHEALTHY,
                        f"prefix cache drain failed during leaf eviction: {ev_res.reason}",
                    )
                evicted_extents += 1
                evicted_pages += len(ev_res.handles)
                drained_extent_ids.append(ev_res.extent_id)
                drained_page_ids.extend(h.page_id for h in ev_res.handles)
                self._snapshot_version += 1
            self._paged_store.allocator.reclaim_completed()
            final_snap = self._prefix_index.snapshot()
            alloc = self._paged_store.allocator
            active_leases = sum(len(rec.request_leases) for rec in alloc._records)
            active_inflight = sum(len(rec.inflight_tickets) for rec in alloc._records)
            active_owners = sum(1 for rec in alloc._records if rec.cache_owner is not None)
            self._emit_kv_snapshot(step_id=self._step_id)
            if self._r1_observer is not None and drained_extent_ids:
                drained_new_epochs = [alloc.page_epoch(pid) for pid in drained_page_ids]
                self._r1_observer.on_prefix_cache_drained(
                    evicted_extent_ids=drained_extent_ids,
                    evicted_page_ids=drained_page_ids,
                    new_epochs=drained_new_epochs,
                    index_version_after=final_snap.index_version,
                )
            self._prefix_drain_clean = (
                len(final_snap.extents) == 0
                and final_snap.cached_pages == 0
                and active_leases == 0
                and active_inflight == 0
                and active_owners == 0
            )
            if not self._prefix_drain_clean:
                self._unhealthy = True
                raise IllmError(ErrorCode.ENGINE_UNHEALTHY, "prefix cache drain audit failed")
            return {
                "mode": "radix",
                "drained": True,
                "evicted_extents": evicted_extents,
                "evicted_pages": evicted_pages,
                "index_entries": 0,
                "cached_pages": 0,
                "cache_owners": 0,
                "request_leases": 0,
                "inflight_accesses": 0,
                "index_version": final_snap.index_version,
                "free_pages": alloc.free_pages,
                "num_pages": alloc.num_pages,
            }

    def export_schedule_capture(self, path: Path | str) -> dict[str, Any]:
        """Export an R0 metadata-only ScheduleCaptureBundle for this batched engine."""
        if not self._use_batching:
            raise IllmError(ErrorCode.UNSUPPORTED, "export_schedule_capture requires continuous batching mode")
        with self._state_lock:
            prefix_absent = self._prefix_index_mode == "none"
            prefix_policy = (
                None
                if prefix_absent
                else {
                    "prefix_index_mode": self._prefix_index_mode,
                    "prefix_cache_eviction": self._prefix_cache_eviction,
                    "prefix_cache_max_pages": self._prefix_cache_max_pages,
                    "prefix_tiebreak": self._prefix_tiebreak,
                }
            )
            session = ScheduleCaptureSession(
                Path(path),
                self._identity,
                self._chunk_policy_dict,
                prefix_capability_absent=prefix_absent,
                prefix_cache_policy=prefix_policy,
            )
            for event in self._batched_events:
                session.record_event(event)
            for record in self._schedule_records:
                session.record_plan(record)
            for req_id, summary in self._schedule_request_summaries.items():
                session.record_request_summary(req_id, summary)
            return session.finalize()

    def schedule_inspection_report(
        self,
        *,
        show_token_budget: bool = True,
        show_attention_plan: bool = True,
    ) -> dict[str, Any]:
        """Return canonical R0 schedule inspection report for this batched engine."""
        if not self._use_batching:
            raise IllmError(ErrorCode.UNSUPPORTED, "schedule_inspection_report requires continuous batching mode")
        with self._state_lock:
            return build_schedule_inspection_report(
                events=tuple(self._batched_events),
                plans=tuple(self._schedule_records),
                chunk_policy=self._chunk_policy_dict,
                chunk_policy_digest=self._chunk_policy_digest,
                request_summaries=dict(self._schedule_request_summaries),
                show_token_budget=show_token_budget,
                show_attention_plan=show_attention_plan,
            )

    @property
    def batching_status(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "batching_mode": self._batching_mode,
                "max_active_sequences": self._max_active_sequences,
                "queued_requests": len(self._waiting),
                "queued_tokens": sum(len(item.input_ids) for item in self._waiting.values()),
                "preempted_requests": len(self._preempted),
                "active_requests": len(self._active_batch),
                "step_id": self._step_id,
                "snapshot_version": self._snapshot_version,
                "overloaded_latched": self._admission.overloaded_latched if self._admission is not None else False,
                "draining": self._draining,
                "closed": self._closed,
            }

    @property
    def paged_status(self) -> dict[str, int] | None:
        with self._state_lock:
            if self._paged_store is None:
                return None
            alloc = self._paged_store.allocator
            return {
                "num_pages": alloc.num_pages,
                "free_pages": alloc.free_pages,
                "reserved_pages": alloc.reserved_pages,
                "allocated_pages": alloc.allocated_pages,
                "pending_free_pages": alloc.pending_free_pages,
                "page_size_tokens": self._paged_store.layout.page_size_tokens,
            }

    @property
    def resource_status(self) -> dict[str, int]:
        with self._state_lock:
            if self._use_batching:
                assert self._batched_executor is not None
                exec_status = asdict(self._batched_executor.resource_status)
                active_count = sum(1 for item in self._active_batch.values() if not item.terminal_ready)
                waiting_count = sum(1 for item in self._waiting.values() if not item.terminal_ready)
                preempted_count = sum(1 for item in self._preempted.values() if not item.terminal_ready)
                reservations = active_count + len(self._quarantine_batch)
                return {
                    "active_requests": active_count + waiting_count + preempted_count,
                    "reservations": reservations,
                    "quarantined_requests": len(self._quarantine_batch),
                    **exec_status,
                }
            runtimes = [*self._quarantine]
            if self._active is not None and not self._active.terminal_ready and all(self._active is not item for item in runtimes):
                runtimes.append(self._active)
            totals = {name: 0 for name in ("active_tickets", "input_leases", "output_leases", "workspace_leases",
                                         "kv_write_leases", "kv_reserved_bytes", "kv_valid_tokens", "kv_staged_tokens")}
            for runtime in runtimes:
                for name, value in asdict(runtime.executor.resource_status).items():
                    totals[name] += value
            return {"active_requests": int(self._active is not None and not self._active.terminal_ready),
                    "reservations": len(runtimes), "quarantined_requests": len(self._quarantine), **totals}

    def _record_rejection(self, request: GenerationRequest, error: IllmError) -> None:
        # An offered duplicate ID is not the accepted request with that ID.
        self._rejected_count += 1
        offer_id = f"{request.request_id}.rejected-offer-{self._rejected_count}"
        reason = str(error.details.get("reason", error.code.value)) if error.details else error.code.value
        self._observations.append(RequestObservation(offer_id, None, (), None, None, None, None, reason))

    def _begin(self, request: GenerationRequest) -> _RequestRuntime:
        if not isinstance(request, GenerationRequest):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "stream requires the V0.2 GenerationRequest")
        if not self._gate.acquire(blocking=False):
            error = IllmError(ErrorCode.OVERLOADED, "one accepted request is already active", {"reason": "SINGLE_ACTIVE_LIMIT"})
            with self._state_lock:
                self._record_rejection(request, error)
            raise error
        executor: EagerExecutor | None = None
        try:
            with self._state_lock:
                if self._unhealthy:
                    raise IllmError(ErrorCode.ENGINE_UNHEALTHY, "engine is fail-stopped; recreate it after external recovery")
                if self._closed:
                    raise IllmError(ErrorCode.INVALID_ARGUMENT, "engine is closed")
                if request.request_id in self._seen_ids:
                    raise IllmError(ErrorCode.INVALID_ARGUMENT, "request_id cannot be reused in this engine lifetime")
                self._seen_ids.add(request.request_id)
            if request.model_spec_id != self.model_spec_id:
                raise IllmError(ErrorCode.UNSUPPORTED, "request model_spec_id differs from loaded model")
            started = perf_counter_ns()
            if request.prompt is not None:
                input_ids = self._loaded.tokenizer.encode(request.prompt, add_bos=request.add_bos)
            else:
                input_ids = request.input_token_ids or ()
                if request.add_bos is True:
                    input_ids = (self._loaded.spec.bos_token_id, *input_ids)
            if not input_ids or any(token >= self._loaded.spec.vocab_size for token in input_ids):
                raise IllmError(ErrorCode.INVALID_ARGUMENT, "input IDs are empty or outside vocabulary")
            ended = perf_counter_ns()
            if len(input_ids) + request.max_new_tokens > self.capacity:
                raise IllmError(ErrorCode.CONTEXT_LIMIT_EXCEEDED, "prompt plus requested output exceeds fixed context",
                                {"capacity_tokens": self.capacity, "requested_tokens": len(input_ids) + request.max_new_tokens})
            self.memory_plan.require_admission(len(input_ids) + request.max_new_tokens)
            if self.kv_mode == "paged":
                assert self._page_size_tokens is not None and self._max_kv_pages is not None
                executor = EagerExecutor(
                    self._loaded,
                    self.kv_mode,
                    self.capacity,
                    page_size_tokens=self._page_size_tokens,
                    max_kv_pages=self._max_kv_pages,
                    poison_free_slots=self._poison_free_slots,
                )
            elif self.numerical_policy is not None:
                executor = EagerExecutor(
                    self._loaded,
                    self.kv_mode,
                    self.capacity,
                    numerical_policy=self.numerical_policy,
                )
            else:
                executor = EagerExecutor(self._loaded, self.kv_mode, self.capacity)
            session: StreamingCaptureSession | PolicyStreamingCaptureSession | None = None
            if request.capture is not None:
                try:
                    if self.numerical_policy is not None:
                        assert self._execution_binding is not None
                        session = PolicyStreamingCaptureSession(
                            request.capture, self._identity, request.request_id,
                            request.sampling.to_dict(), self.memory_plan.to_dict(),
                            numerical_policy=self.numerical_policy.to_dict(),
                            execution_binding=self._execution_binding.to_dict(),
                            observation_profile=request.telemetry,
                        )
                    else:
                        session = StreamingCaptureSession(request.capture, self._identity, request.request_id,
                                                          request.sampling.to_dict(), self.memory_plan.to_dict())
                except (OSError, IllmError) as exc:
                    raise IllmError(ErrorCode.CAPTURE_INCOMPLETE, "required capture could not be created before acceptance") from exc
            runtime = _RequestRuntime(request, executor, input_ids, self._detokenizers.new(),
                                      SamplingState.for_request(request.request_id, request.sampling), session, started, ended)
            with self._state_lock:
                self._active = runtime
                self._last_events = ()
                self._last_result = None
                self._emit(runtime, K.REQUEST_TOKENIZED, {"started_ns": started, "ended_ns": ended, "input_tokens": len(input_ids)})
                event = self._emit(runtime, K.REQUEST_ACCEPTED, {"input_tokens": len(input_ids), "max_new_tokens": request.max_new_tokens})
                runtime.accepted_ns = event.monotonic_ns
                self._emit(runtime, K.CLOCK_SNAPSHOT, {"host_monotonic_ns": perf_counter_ns()})
                if self.kv_mode in {"contiguous", "paged"}:
                    self._emit(runtime, K.KV_ALLOCATION_COMMITTED,
                               {"allocation_id": "kv-0", "capacity_tokens": self.capacity,
                                "allocated_bytes": self.memory_plan.kv_bytes})
                    runtime.allocation_announced = True
                if self._r1_observer is not None:
                    self._r1_observer.record_single_request_workload(runtime)
            return runtime
        except EmergencyAbandon:
            self._unhealthy = True
            runtime_at_interrupt = self._active
            if runtime_at_interrupt is not None:
                runtime_at_interrupt.abandoned = True
                runtime_at_interrupt.capture_error = "CLI_SECOND_INTERRUPT"
                self._quarantine_runtime(runtime_at_interrupt, "CLI_SECOND_INTERRUPT")
                self._release_gate(runtime_at_interrupt)
            else:
                if executor is not None:
                    executor.close()  # Only empty reservations exist before acceptance.
                self._gate.release()
            raise
        except Exception as exc:
            if executor is not None:
                executor.close()
            error = _error(exc)
            with self._state_lock:
                self._active = None
                self._record_rejection(request, error)
            self._gate.release()
            raise error from exc

    def _emit(self, runtime: _RequestRuntime, kind: K, payload: dict[str, Any]) -> StreamingEvent:
        with self._event_lock:
            payload = {"request_id": runtime.request.request_id, **payload}
            event: StreamingEvent | None = None
            if runtime.session is not None and runtime.capture_broken:
                runtime.capture_critical_drop_count += int(kind.replay_critical)
            if runtime.session is not None and not runtime.capture_broken:
                try:
                    event = runtime.session.emit(kind, payload)
                except Exception:
                    runtime.capture_broken = True
                    runtime.capture_error = "CAPTURE_WRITE_FAILED"
                    runtime.capture_critical_drop_count += int(kind.replay_critical)
                    self._incomplete(runtime, "CAPTURE_WRITE_FAILED")
                    if runtime.accepted_ns == 0:
                        raise IllmError(ErrorCode.CAPTURE_INCOMPLETE,
                                        "required capture failed before acceptance was committed")
            if event is None:
                event_type = PolicyStreamingEvent if self.numerical_policy is not None else StreamingEvent
                event = event_type("stateful-engine", len(runtime.events), perf_counter_ns(), kind, payload)
            runtime.events.append(event)
            if self._r1_observer is not None:
                self._r1_observer.record_event(event.to_dict())
            if runtime.request.telemetry in {"request", "ops"}:
                self._bus.emit(DomainEvent("stateful-export-copy", event.producer_seq_no, event.monotonic_ns,
                                          EventKind.DIAGNOSTIC, {"streaming_event": event.to_dict()}))
            return event

    def _incomplete(self, runtime: _RequestRuntime, reason: str) -> None:
        if runtime.session is not None:
            try:
                runtime.session.mark_incomplete(reason, critical_event_drop_count=runtime.capture_critical_drop_count)
            except Exception:
                runtime.capture_error = runtime.capture_error or "CAPTURE_INCOMPLETE_MARKER_FAILED"

    def _phase(self, runtime: _RequestRuntime, phase: str) -> None:
        if runtime.phase != phase:
            self._emit(runtime, K.REQUEST_PHASE_CHANGED, {"from_phase": runtime.phase, "to_phase": phase})
            runtime.phase = phase

    def cancel(self, request_id: str, cancellation_id: str) -> CancelResult:
        if any(not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", value) is None
               for value in (request_id, cancellation_id)):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "cancel IDs must be safe opaque identifiers")
        with self._state_lock:
            if self._use_batching:
                batched = (
                    self._waiting.get(request_id)
                    or self._preempted.get(request_id)
                    or self._active_batch.get(request_id)
                )
                if batched is None:
                    previous = self._terminals.get(request_id)
                    if previous is None:
                        raise IllmError(ErrorCode.INVALID_ARGUMENT, "cancel request_id is unknown")
                    outcome, ready, winner = previous
                    return CancelResult(request_id, cancellation_id, outcome, ready, winner == cancellation_id)
                if batched.outcome is None:
                    batched.outcome = "CANCELLED"
                    batched.cancellation_id = cancellation_id
                    self._snapshot_version += 1
                    self._emit_batched_for_request(batched, K.REQUEST_CANCEL_REQUESTED, {"cancellation_id": cancellation_id})
                    self._phase_batched(batched, "CANCEL_PENDING")
                    self._decided_batched(batched)
                    self._emit_batched_event(BK.REQUEST_CANCEL_REQUESTED, {"request_id": request_id, "cancellation_id": cancellation_id})
                    if self._r1_observer is not None:
                        self._r1_observer.on_request_cancel_requested(request_id, cancellation_id)
                    self._wakeup_cond.notify_all()
                return CancelResult(
                    request_id,
                    cancellation_id,
                    batched.outcome,
                    batched.terminal_ready,
                    batched.cancellation_id == cancellation_id,
                )
            runtime = self._active
            if runtime is None or runtime.request.request_id != request_id:
                previous = self._terminals.get(request_id)
                if previous is None:
                    raise IllmError(ErrorCode.INVALID_ARGUMENT, "cancel request_id is unknown")
                outcome, ready, winner = previous
                return CancelResult(request_id, cancellation_id, outcome, ready, winner == cancellation_id)
            if runtime.outcome is None:
                runtime.outcome, runtime.cancellation_id = "CANCELLED", cancellation_id
                self._emit(runtime, K.REQUEST_CANCEL_REQUESTED, {"cancellation_id": cancellation_id})
                self._phase(runtime, "CANCEL_PENDING")
                self._decided(runtime)
            return CancelResult(request_id, cancellation_id, runtime.outcome, runtime.terminal_ready,
                                runtime.cancellation_id == cancellation_id)

    def abandon(self, request_id: str, reason: str = "CLI_SECOND_INTERRUPT") -> None:
        """Emergency fail-stop only: retain unresolved resources; never reclaim."""
        if not isinstance(reason, str) or not reason:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "abandon requires a nonempty reason")
        with self._state_lock:
            runtime = self._active
            if runtime is None or runtime.request.request_id != request_id:
                return
            runtime.abandoned = True
            runtime.capture_error = reason
            self._quarantine_runtime(runtime, reason)

    def _announce_write(self, runtime: _RequestRuntime, position: int, context_tokens: int) -> None:
        if self.kv_mode in {"contiguous", "paged"}:
            write = {"write_id": f"write-{position}", "allocation_id": "kv-0",
                     "start_token": runtime.kv_valid_tokens,
                     "token_count": context_tokens - runtime.kv_valid_tokens,
                     "lease_id": f"lease-{position}", "fence_id": f"fence-{position}"}
            runtime.open_write = write
            self._emit(runtime, K.KV_WRITE_STARTED, {**write, "measurement_boundary": "host_before_launch"})

    def _decided(self, runtime: _RequestRuntime) -> None:
        payload: dict[str, Any] = {"outcome": runtime.outcome,
                                   "committed_output_count": len(runtime.output),
                                   "kv_valid_token_count": runtime.kv_valid_tokens}
        if runtime.cancellation_id is not None:
            payload["cancellation_id"] = runtime.cancellation_id
        if runtime.error_code is not None:
            payload["error_code"] = runtime.error_code
        if runtime.finish_reason is not None:
            payload["reason"] = runtime.finish_reason
        self._emit(runtime, K.REQUEST_TERMINAL_DECIDED, payload)

    def _resolve_write(self, runtime: _RequestRuntime, *, committed: bool) -> None:
        write = runtime.open_write
        if write is not None:
            payload = {name: write[name] for name in ("write_id", "allocation_id", "lease_id", "fence_id")}
            payload["fence_completed"] = True
            if committed:
                payload["kv_valid_token_count"] = runtime.kv_valid_tokens
            self._emit(runtime, K.KV_WRITE_COMMITTED if committed else K.KV_WRITE_ABORTED, payload)
            runtime.open_write = None

    def _step(self, runtime: _RequestRuntime) -> TokenChunk | None:
        position = len(runtime.output)
        context = (*runtime.input_ids, *runtime.output)
        phase = "PREFILLING" if position == 0 else "DECODING"
        query_tokens = len(context) if self.kv_mode == "none" or position == 0 else 1
        forward_payload = {"phase": phase, "query_tokens": query_tokens,
                           "context_tokens": len(context), "output_position": position}
        with self._state_lock:
            if runtime.abandoned:
                raise EmergencyAbandon
            if runtime.outcome is not None:
                return None
            if self._graph_executor is not None:
                dec_single, _b, _p = self._graph_executor.evaluate_step(
                    group_kind="single_request",
                    batch_size=1,
                    token_count=query_tokens,
                )
                self._emit_optimization_decision(step_id=position, decision=dec_single)
                if dec_single.execution_path == "fallback":
                    runtime.fallback_steps += 1
                    runtime.last_fallback_reason = dec_single.fallback_reason
                else:
                    runtime.reference_steps += 1
                    runtime.last_fallback_reason = dec_single.fallback_reason
            elif self._optimization is not None:
                runtime.reference_steps += 1
            self._phase(runtime, phase)
            self._emit(runtime, K.MODEL_FORWARD_STARTED, forward_payload)
            self._announce_write(runtime, position, len(context))
        started = perf_counter_ns()
        ticket = runtime.executor.launch(context)
        runtime.ticket = ticket
        runtime.query_tokens.append(ticket.query_tokens)
        if ticket.query_tokens != query_tokens:
            raise IllmError(ErrorCode.ENGINE_UNHEALTHY, "executor query coverage differs from the launch contract")
        logits = runtime.executor.resolve(ticket)
        elapsed = perf_counter_ns() - started
        runtime.forward_wall_ns.append(elapsed)
        with self._state_lock:
            if runtime.abandoned:
                raise IllmError(ErrorCode.ENGINE_UNHEALTHY, "request was abandoned with unresolved ownership")
            self._emit(runtime, K.MODEL_FORWARD_COMPLETED, {**forward_payload, "duration_ns": elapsed})
            self._emit(runtime, K.MODEL_FORWARD, {**forward_payload, "duration_ns": elapsed, "evidence_kind": "measured"})
            if runtime.outcome is not None:
                runtime.executor.abort(ticket)
                runtime.ticket = None
                self._resolve_write(runtime, committed=False)
                return None
            proposal = prepare_sample(logits, runtime.request.sampling, runtime.sampling)
            next_state = commit_sample(runtime.sampling, proposal, spec=runtime.request.sampling, logits=logits)
            runtime.kv_valid_tokens = runtime.executor.commit(ticket)
            runtime.ticket = None
            self._resolve_write(runtime, committed=True)
            runtime.sampling = next_state
            runtime.output = (*runtime.output, proposal.token_id)
            runtime.valid_counts.append(runtime.kv_valid_tokens)
            delta = runtime.detokenizer.push(proposal.token_id)
            ready = perf_counter_ns()
            runtime.token_ready_ns.append(ready)
            if position == 0:
                self._phase(runtime, "DECODING")
            payload = {"output_index": position, "committed_output_count": len(runtime.output),
                       "kv_valid_token_count": runtime.kv_valid_tokens, "server_ready_ns": ready,
                       "token_hmac": hmac.new(runtime.privacy_key, canonical_json_bytes([position, proposal.token_id]),
                                              hashlib.sha256).hexdigest(),
                       "next_output_position": next_state.next_output_position,
                       "rng_draws_consumed": next_state.rng_draws_consumed,
                       "draw_address": [position, 0, 0] if proposal.draw is not None else None}
            if position == 0:
                self._emit(runtime, K.REQUEST_FIRST_TOKEN, payload)
            self._emit(runtime, K.REQUEST_OUTPUT_CHUNK, payload)
            if proposal.token_id == self._loaded.spec.eos_token_id:
                runtime.outcome, runtime.finish_reason = "FINISHED", "EOS"
            elif len(runtime.output) == runtime.request.max_new_tokens:
                runtime.outcome, runtime.finish_reason = "FINISHED", "MAX_NEW_TOKENS"
            if runtime.outcome is not None:
                self._decided(runtime)
            return TokenChunk(runtime.request.request_id, position, proposal.token_id, delta, ready,
                              runtime.kv_valid_tokens, len(runtime.output))

    def _quarantine_runtime(self, runtime: _RequestRuntime, reason: str) -> None:
        with self._state_lock:
            self._unhealthy = True
            if runtime.outcome is None:
                runtime.outcome, runtime.error_code = "FAILED", ErrorCode.ENGINE_UNHEALTHY.value
                if runtime.accepted_ns:
                    self._decided(runtime)
            if all(item is not runtime for item in self._quarantine):
                self._quarantine.append(runtime)
            runtime.capture_broken = True
            runtime.capture_error = runtime.capture_error or reason
            if self._r1_observer is not None:
                self._r1_observer.mark_incomplete(reason)
            self._incomplete(runtime, reason)
            self._terminals[runtime.request.request_id] = (runtime.outcome or "FAILED", False, runtime.cancellation_id)

    def _finish(self, runtime: _RequestRuntime) -> TerminalChunk:
        if runtime.abandoned:
            self._quarantine_runtime(runtime, "ABANDONED_WITH_UNRESOLVED_OWNERSHIP")
            raise IllmError(ErrorCode.ENGINE_UNHEALTHY, "request abandoned; resources remain quarantined")
        try:
            if runtime.ticket is not None:
                runtime.executor.abort(runtime.ticket)
                runtime.ticket = None
                self._resolve_write(runtime, committed=False)
            runtime.executor.close()
            # A launch failure can have been fenced and aborted inside the
            # executor before returning a ticket. Only close success proves it.
            if runtime.open_write is not None:
                self._resolve_write(runtime, committed=False)
            status = asdict(runtime.executor.resource_status)
            if any(status.values()):
                raise IllmError(ErrorCode.ENGINE_UNHEALTHY, "executor did not return to its resource baseline")
            runtime.resources_reclaimed = True
        except Exception as exc:
            self._quarantine_runtime(runtime, "FENCE_OR_RESOURCE_STATE_UNKNOWN")
            raise IllmError(ErrorCode.ENGINE_UNHEALTHY, "cannot prove safe resource reclamation; engine is fail-stopped") from exc
        with self._state_lock:
            if runtime.allocation_announced:
                self._emit(runtime, K.KV_PAGE_RELEASED,
                           {"allocation_id": "kv-0", "released_bytes": self.memory_plan.kv_bytes,
                            "fence_completed": True, "active_leases": 0, "pending_writes": 0})
            if runtime.outcome is None:
                raise IllmError(ErrorCode.INTERNAL, "accepted request has no logical terminal winner")
            final_delta = runtime.detokenizer.finish()
            self._phase(runtime, runtime.outcome)
            terminal_ready_ns = perf_counter_ns()
            terminal_payload: dict[str, Any] = {"committed_output_count": len(runtime.output),
                                               "kv_valid_token_count": runtime.kv_valid_tokens,
                                               "server_terminal_ready_ns": terminal_ready_ns,
                                               "active_leases": 0, "pending_writes": 0,
                                               "physical_cleanup_complete": True}
            kind = {"FINISHED": K.REQUEST_COMPLETED, "CANCELLED": K.REQUEST_CANCELLED, "FAILED": K.REQUEST_FAILED}[runtime.outcome]
            if runtime.outcome == "FINISHED":
                terminal_payload["finish_reason"] = runtime.finish_reason
            elif runtime.outcome == "CANCELLED":
                terminal_payload["cancellation_id"] = runtime.cancellation_id
            else:
                terminal_payload["error_code"] = runtime.error_code or ErrorCode.INTERNAL.value
            self._emit(runtime, kind, terminal_payload)
            # These server facts precede capture finalization/client delivery.
            # A later client interrupt cannot un-complete an already fenced
            # inference or erase its legitimate server latency observation.
            self._terminals[runtime.request.request_id] = (runtime.outcome, True, runtime.cancellation_id)
        if self._r1_observer is not None:
            self._r1_observer.on_terminal_ready(runtime)
        self._observations.append(RequestObservation(runtime.request.request_id, runtime.accepted_ns,
                                                     tuple(runtime.token_ready_ns), terminal_ready_ns,
                                                     runtime.outcome, None, None, None, "host.perf_counter_ns", None))
        runtime.terminal_ready = True
        manifest_digest = None
        if runtime.session is not None and not runtime.capture_broken:
            try:
                manifest_digest = str(runtime.session.finalize()["manifest_digest"])
            except Exception:
                runtime.capture_broken = True
                runtime.capture_error = "CAPTURE_FINALIZATION_FAILED"
                self._incomplete(runtime, runtime.capture_error)
        elif runtime.session is not None:
            self._incomplete(runtime, runtime.capture_error or "CAPTURE_INCOMPLETE")
        exec_path, fb_reason = self._runtime_execution_metadata(runtime)
        timings_single: dict[str, Any] = {
            "clock_domain": "host.perf_counter_ns",
            "accepted_ns": runtime.accepted_ns,
            "token_ready_ns": list(runtime.token_ready_ns),
            "terminal_ready_ns": terminal_ready_ns,
            "tokenization_wall_time_ns": runtime.tokenization_ended_ns - runtime.tokenization_started_ns,
            "per_forward_wall_time_ns": list(runtime.forward_wall_ns),
            "server_e2e_wall_time_ns": terminal_ready_ns - runtime.accepted_ns,
            "critical_capture_event_drop_count": runtime.capture_critical_drop_count,
            "telemetry": runtime.request.telemetry,
            "evidence_kind": "measured",
        }
        if exec_path is not None:
            timings_single["execution_path"] = exec_path
        if fb_reason is not None:
            timings_single["fallback_reason"] = fb_reason
        result = GenerationResult(
            runtime.request.request_id, runtime.input_ids, runtime.output, runtime.detokenizer.text,
            runtime.outcome, runtime.finish_reason, runtime.error_code, runtime.request.sampling.actual_seed,
            self.model_spec_id, runtime.request.sampling.digest, self.kv_mode,
            runtime.sampling.next_output_position, runtime.sampling.rng_draws_consumed,
            tuple((address.absolute_output_pos, address.draw_kind, address.draw_index)
                  for address in runtime.sampling.committed_draw_addresses),
            tuple(runtime.query_tokens), tuple(runtime.valid_counts),
            {"active_requests": 0, "reservations": 0, "quarantined_requests": 0, **status},
            timings_single,
            manifest_digest, runtime.capture_error, len(runtime.events), self.numerical_policy,
            self._execution_binding, self.memory_plan.digest if self.numerical_policy is not None else None,
            exec_path, fb_reason,
        )
        runtime.result = result
        self._last_result = result
        self._last_events = tuple(runtime.events)
        if self._r1_observer is not None:
            self._r1_observer.record_single_request_output(runtime)
        return TerminalChunk(runtime.request.request_id, runtime.outcome, runtime.finish_reason,
                             runtime.error_code, final_delta, terminal_ready_ns, result)

    def _release_gate(self, runtime: _RequestRuntime) -> None:
        with self._state_lock:
            if not runtime.gate_released:
                self._last_events = tuple(runtime.events)
                self._active = None
                runtime.gate_released = True
                self._gate.release()

    def stream(self, request: GenerationRequest) -> Generator[StreamChunk, None, None]:
        if self._use_batching:
            yield from self._stream_batched(request)
            return
        runtime = self._begin(request)
        try:
            init_exec_path, init_fb_reason = self._initial_metadata_execution()
            yield MetadataChunk(request.request_id, self.model_spec_id, request.sampling.digest,
                                self.memory_plan.digest, len(runtime.input_ids), self.kv_mode, runtime.accepted_ns,
                                self.numerical_policy, self._execution_binding,
                                execution_path=init_exec_path, fallback_reason=init_fb_reason)
            while runtime.outcome is None:
                try:
                    chunk = self._step(runtime)
                except Exception as exc:
                    error = _error(exc)
                    with self._state_lock:
                        if runtime.outcome is None:
                            runtime.outcome, runtime.error_code = "FAILED", error.code.value
                            self._decided(runtime)
                    break
                if chunk is not None:
                    yield chunk
            terminal = self._finish(runtime)
            self._release_gate(runtime)
            yield terminal
        except EmergencyAbandon:
            runtime.capture_error = "CLI_SECOND_INTERRUPT"
            if runtime.resources_reclaimed:
                # Delivery can fail after safe physical completion. Preserve a
                # completed immutable server capture; an unfinished one already
                # has INCOMPLETE. Do not invent GPU quarantine for zero leases.
                if not runtime.terminal_ready:
                    self._unhealthy = True
                self._incomplete(runtime, "CLIENT_INTERRUPTED_AFTER_RESOURCE_RECLAIM")
            else:
                runtime.abandoned = True
                self._quarantine_runtime(runtime, "CLI_SECOND_INTERRUPT")
            raise
        except GeneratorExit:
            if not runtime.terminal_ready:
                self.cancel(request.request_id, "stream-close")
                self._finish(runtime)
            raise
        except BaseException:
            if runtime.resources_reclaimed and not runtime.terminal_ready:
                self._unhealthy = True
                self._incomplete(runtime, "SERVER_TERMINAL_RECORDING_INTERRUPTED")
            elif not runtime.terminal_ready and not runtime.abandoned and not self._unhealthy:
                with self._state_lock:
                    if runtime.outcome is None:
                        runtime.outcome, runtime.error_code = "FAILED", ErrorCode.INTERNAL.value
                        self._decided(runtime)
                self._finish(runtime)
            elif runtime.abandoned:
                self._quarantine_runtime(runtime, "ABANDONED_WITH_UNRESOLVED_OWNERSHIP")
            raise
        finally:
            self._release_gate(runtime)

    def generate(self, request: GenerationRequest) -> GenerationResult:
        result: GenerationResult | None = None
        for chunk in self.stream(request):
            if isinstance(chunk, TerminalChunk):
                result = chunk.result
        if result is None:
            raise IllmError(ErrorCode.INTERNAL, "stream ended without its terminal result")
        return result

    def close(self, timeout: float = 1.0) -> bool:
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout < 0:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "close timeout must be finite and nonnegative")
        if self._use_batching:
            return self._close_batched(float(timeout))
        if not self._gate.acquire(blocking=False):
            raise IllmError(ErrorCode.OVERLOADED, "close requires terminal completion or explicit abandonment",
                            {"reason": "SINGLE_ACTIVE_LIMIT"})
        try:
            self._closed = True
            if self._graph_executor is not None:
                self._graph_executor.close()
            if self._r1_observer is not None:
                self._r1_observer.finalize()
            return self._bus.close(timeout) and not self._quarantine
        finally:
            self._gate.release()

    def _emit_batched_event(self, kind: BK, payload: dict[str, Any], *, telemetry: str = "metrics") -> BatchedEvent | None:
        with self._event_lock:
            try:
                _ = kind.wire_name
            except KeyError:
                self._record_preemption_event(f"batched.{kind.name.lower()}", dict(payload))
                return None
            event = BatchedEvent(
                producer="batched-engine",
                producer_seq_no=self._batched_seq,
                monotonic_ns=perf_counter_ns(),
                kind=kind,
                payload=payload,
            )
            self._batched_seq += 1
            self._batched_events.append(event)
            if self._r1_observer is not None:
                self._r1_observer.record_event(event)
            if telemetry in {"request", "ops"}:
                self._bus.emit(
                    DomainEvent(
                        "batched-export-copy",
                        event.producer_seq_no,
                        event.monotonic_ns,
                        EventKind.DIAGNOSTIC,
                        {"batched_event": event.to_dict()},
                    )
                )
            return event

    def _emit_batched_for_request(
        self, runtime: _BatchedRequestRuntime, kind: K, payload: dict[str, Any]
    ) -> StreamingEvent:
        with self._event_lock:
            full_payload = {"request_id": runtime.request.request_id, **payload}
            event: StreamingEvent | None = None
            if runtime.session is not None and runtime.capture_broken:
                runtime.capture_critical_drop_count += int(kind.replay_critical)
            if runtime.session is not None and not runtime.capture_broken:
                try:
                    event = runtime.session.emit(kind, full_payload)
                except Exception:
                    runtime.capture_broken = True
                    runtime.capture_error = "CAPTURE_WRITE_FAILED"
                    runtime.capture_critical_drop_count += int(kind.replay_critical)
                    if runtime.session is not None:
                        try:
                            runtime.session.mark_incomplete(
                                "CAPTURE_WRITE_FAILED",
                                critical_event_drop_count=runtime.capture_critical_drop_count,
                            )
                        except Exception:
                            pass
                    if runtime.accepted_ns == 0:
                        raise IllmError(
                            ErrorCode.CAPTURE_INCOMPLETE,
                            "required capture failed before acceptance was committed",
                        )
            if event is None:
                event = StreamingEvent("batched-engine", len(runtime.events), perf_counter_ns(), kind, full_payload)
            runtime.events.append(event)
            if runtime.request.telemetry in {"request", "ops"}:
                self._bus.emit(
                    DomainEvent(
                        "stateful-export-copy",
                        event.producer_seq_no,
                        event.monotonic_ns,
                        EventKind.DIAGNOSTIC,
                        {"streaming_event": event.to_dict()},
                    )
                )
            return event

    def _phase_batched(self, runtime: _BatchedRequestRuntime, phase: str) -> None:
        if runtime.capture_phase != phase:
            self._emit_batched_for_request(
                runtime, K.REQUEST_PHASE_CHANGED, {"from_phase": runtime.capture_phase, "to_phase": phase}
            )
            runtime.capture_phase = phase
        if phase in {
            "WAITING",
            "PREFILLING",
            "DECODING",
            "ACTIVE",
            "PREEMPT_PENDING",
            "PREEMPTED",
            "RECOMPUTING",
            "CANCEL_PENDING",
        }:
            runtime.phase = phase

    def _decided_batched(self, runtime: _BatchedRequestRuntime) -> None:
        payload: dict[str, Any] = {
            "outcome": runtime.outcome,
            "committed_output_count": len(runtime.output),
            "kv_valid_token_count": runtime.kv_valid_tokens,
        }
        if runtime.cancellation_id is not None:
            payload["cancellation_id"] = runtime.cancellation_id
        if runtime.error_code is not None:
            payload["error_code"] = runtime.error_code
        if runtime.finish_reason is not None:
            payload["reason"] = runtime.finish_reason
        self._emit_batched_for_request(runtime, K.REQUEST_TERMINAL_DECIDED, payload)

    def _begin_batched(self, request: GenerationRequest) -> _BatchedRequestRuntime:
        if not isinstance(request, GenerationRequest):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "stream requires the V0.2 GenerationRequest")
        with self._state_lock:
            if self._unhealthy:
                error = IllmError(ErrorCode.ENGINE_UNHEALTHY, "engine is fail-stopped; recreate it after external recovery")
                self._record_rejection(request, error)
                raise error
            if self._closed:
                error = IllmError(ErrorCode.INVALID_ARGUMENT, "engine is closed")
                self._record_rejection(request, error)
                raise error
            if self._draining:
                error = IllmError(
                    ErrorCode.OVERLOADED,
                    "engine is draining and rejecting new arrivals",
                    {"reason": "ENGINE_DRAINING", "retry_after_ms": 25, "estimated": True},
                )
                self._record_rejection(request, error)
                self._emit_batched_event(
                    BK.REQUEST_REJECTED,
                    {"request_id": request.request_id, "error_code": error.code.value, "reason": "ENGINE_DRAINING"},
                )
                if self._r1_observer is not None:
                    self._r1_observer.on_request_rejected(request.request_id, error.code.value, "ENGINE_DRAINING")
                raise error
            if request.request_id in self._seen_ids:
                error = IllmError(ErrorCode.INVALID_ARGUMENT, "request_id cannot be reused in this engine lifetime")
                self._record_rejection(request, error)
                raise error
        if request.model_spec_id != self.model_spec_id:
            error = IllmError(ErrorCode.UNSUPPORTED, "request model_spec_id differs from loaded model")
            with self._state_lock:
                self._record_rejection(request, error)
            raise error
        started = perf_counter_ns()
        try:
            if request.prompt is not None:
                input_ids = self._loaded.tokenizer.encode(request.prompt, add_bos=request.add_bos)
            else:
                input_ids = request.input_token_ids or ()
                if request.add_bos is True:
                    input_ids = (self._loaded.spec.bos_token_id, *input_ids)
            if not input_ids or any(token >= self._loaded.spec.vocab_size for token in input_ids):
                raise IllmError(ErrorCode.INVALID_ARGUMENT, "input IDs are empty or outside vocabulary")
        except Exception as exc:
            error = _error(exc)
            with self._state_lock:
                self._record_rejection(request, error)
            raise error from exc
        ended = perf_counter_ns()

        assert self._admission is not None
        session: StreamingCaptureSession | None = None
        try:
            with self._state_lock:
                if self._unhealthy:
                    raise IllmError(ErrorCode.ENGINE_UNHEALTHY, "engine is fail-stopped; recreate it after external recovery")
                if self._closed:
                    raise IllmError(ErrorCode.INVALID_ARGUMENT, "engine is closed")
                if request.request_id in self._seen_ids:
                    raise IllmError(ErrorCode.INVALID_ARGUMENT, "request_id cannot be reused in this engine lifetime")
                if self._paged_store is not None:
                    assert self._page_size_tokens is not None and self._max_kv_pages is not None
                    needed_prompt_pages = math.ceil(len(input_ids) / self._page_size_tokens)
                    if needed_prompt_pages > self._max_kv_pages:
                        raise IllmError(
                            ErrorCode.RESOURCE_EXHAUSTED,
                            "prompt exceeds configured max_kv_pages",
                            {
                                "reason": "MAX_KV_PAGES_EXCEEDED",
                                "required_pages": needed_prompt_pages,
                                "max_kv_pages": self._max_kv_pages,
                            },
                        )
                prefix_key: PrefixKeyV1 | None = None
                if self._prefix_index_mode == "radix":
                    assert self._pool_identity is not None
                    ns = resolve_prefix_namespace(
                        request.prefix_namespace,
                        require_explicit_namespace=self._require_explicit_prefix_namespace,
                        default_namespace=self._prefix_namespace,
                    )
                    salt = (
                        request.prefix_namespace_salt
                        if request.prefix_namespace_salt is not None
                        else self._prefix_namespace_salt
                    )
                    tmpl_digest = (
                        request.input_template_digest
                        if request.input_template_digest is not None
                        else self._default_input_template_digest
                    )
                    prefix_key = PrefixKeyV1(
                        pool_identity_digest=self._pool_identity.digest,
                        tokenizer_revision=self._loaded.tokenizer.revision,
                        input_template_digest=tmpl_digest,
                        namespace=ns,
                        token_ids=input_ids,
                        namespace_salt=salt,
                    )
                existed_capture_dir = request.capture.exists() if request.capture is not None else False
                if request.capture is not None:
                    try:
                        session = StreamingCaptureSession(
                            request.capture,
                            self._identity,
                            request.request_id,
                            request.sampling.to_dict(),
                            self.memory_plan.to_dict(),
                        )
                    except (OSError, IllmError) as exc:
                        raise IllmError(
                            ErrorCode.CAPTURE_INCOMPLETE,
                            "required capture could not be created before acceptance",
                        ) from exc
                queued_requests = len(self._waiting)
                queued_tokens = sum(len(item.input_ids) for item in self._waiting.values())
                active_requests = len(self._active_batch) + len(self._preempted)
                was_latched = self._admission.overloaded_latched
                try:
                    outcome = self._admission.admit(
                        prompt_tokens=len(input_ids),
                        max_new_tokens=request.max_new_tokens,
                        queued_requests=queued_requests,
                        queued_tokens=queued_tokens,
                        active_requests=active_requests,
                        draining=self._draining,
                    )
                except IllmError as err:
                    if session is not None:
                        try:
                            (session.root / "INCOMPLETE").unlink(missing_ok=True)
                            if not existed_capture_dir:
                                session.root.rmdir()
                        except OSError:
                            pass
                        session = None
                    if self._admission.overloaded_latched and not was_latched:
                        self._emit_batched_event(
                            BK.ENGINE_OVERLOADED,
                            {
                                "reason": str((err.details or {}).get("reason", err.code.value)),
                                "queued_requests": queued_requests,
                                "queued_tokens": queued_tokens,
                            },
                        )
                    raise
                assert outcome.enqueue_seq_no is not None
                runtime = _BatchedRequestRuntime(
                    request=request,
                    input_ids=input_ids,
                    detokenizer=self._detokenizers.new(),
                    sampling=SamplingState.for_request(request.request_id, request.sampling),
                    session=session,
                    tokenization_started_ns=started,
                    tokenization_ended_ns=ended,
                    enqueue_seq_no=outcome.enqueue_seq_no,
                    max_stream_queue_chunks=self._max_stream_queue_chunks,
                    frozen_prefill_mode=self._prefill_mode,
                    frozen_chunk_size_tokens=self._chunk_size_tokens,
                    prefix_key=prefix_key,
                    locally_computed_prompt_tokens=len(input_ids),
                )
                req_summary: dict[str, Any] = {
                    "request_id": request.request_id,
                    "total_prefill_tokens": len(input_ids),
                    "committed_context_tokens": 0,
                    "prefill_chunks": 0,
                    "recompute_chunks": 0,
                    "prefill_chunk_tokens": [],
                    "outcome": None,
                }
                if self._prefix_index_mode == "radix" and prefix_key is not None:
                    req_summary.update(
                        {
                            "matched_prefix_tokens": 0,
                            "reused_prefix_tokens": 0,
                            "forced_recompute_tokens": 0,
                            "locally_computed_prompt_tokens": len(input_ids),
                            "opaque_namespace": prefix_key.opaque_namespace,
                            "prefix_key_digest": prefix_key.key_digest,
                        }
                    )
                self._schedule_request_summaries[request.request_id] = req_summary
                self._emit_batched_for_request(
                    runtime, K.REQUEST_TOKENIZED, {"started_ns": started, "ended_ns": ended, "input_tokens": len(input_ids)}
                )
                accepted_ev = self._emit_batched_for_request(
                    runtime, K.REQUEST_ACCEPTED, {"input_tokens": len(input_ids), "max_new_tokens": request.max_new_tokens}
                )
                runtime.accepted_ns = accepted_ev.monotonic_ns
                self._emit_batched_for_request(runtime, K.CLOCK_SNAPSHOT, {"host_monotonic_ns": perf_counter_ns()})
                self._seen_ids.add(request.request_id)
                self._waiting[request.request_id] = runtime
                self._snapshot_version += 1
                self._emit_batched_event(
                    BK.REQUEST_ENQUEUED,
                    {
                        "request_id": request.request_id,
                        "input_tokens": len(input_ids),
                        "max_new_tokens": request.max_new_tokens,
                        "enqueue_seq_no": outcome.enqueue_seq_no,
                    },
                    telemetry=request.telemetry,
                )
                self._emit_batched_event(
                    BK.REQUEST_ACCEPTED,
                    {
                        "request_id": request.request_id,
                        "input_tokens": len(input_ids),
                        "max_new_tokens": request.max_new_tokens,
                    },
                    telemetry=request.telemetry,
                )
                if self._r1_observer is not None:
                    self._r1_observer.on_request_enqueued_and_accepted(runtime)
                if outcome.latch_changed:
                    self._emit_batched_event(
                        BK.ENGINE_OVERLOADED,
                        {
                            "reason": "HIGH_WATERMARK_BREACHED",
                            "queued_requests": len(self._waiting),
                            "queued_tokens": sum(len(item.input_ids) for item in self._waiting.values()),
                        },
                    )
                self._emit_batched_event(
                    BK.QUEUE_COUNTER,
                    {
                        "queued_requests": len(self._waiting),
                        "queued_tokens": sum(len(item.input_ids) for item in self._waiting.values()),
                        "active_requests": len(self._active_batch),
                    },
                )
                self._wakeup_cond.notify_all()
                return runtime
        except Exception as exc:
            error = _error(exc)
            with self._state_lock:
                self._record_rejection(request, error)
                reason = str((error.details or {}).get("reason", error.code.value))
                self._emit_batched_event(
                    BK.REQUEST_REJECTED,
                    {"request_id": request.request_id, "error_code": error.code.value, "reason": reason},
                    telemetry=request.telemetry,
                )
                if self._r1_observer is not None:
                    self._r1_observer.on_request_rejected(request.request_id, error.code.value, reason)
            raise error from exc

    def _stream_batched(self, request: GenerationRequest) -> Generator[StreamChunk, None, None]:
        runtime = self._begin_batched(request)
        try:
            init_exec_path, init_fb_reason = self._initial_metadata_execution()
            yield MetadataChunk(
                request.request_id,
                self.model_spec_id,
                request.sampling.digest,
                self.memory_plan.digest,
                len(runtime.input_ids),
                self.kv_mode,
                runtime.accepted_ns,
                self.numerical_policy,
                self._execution_binding,
                prefix_index_mode="radix" if self._prefix_index_mode == "radix" else None,
                opaque_namespace=(
                    runtime.prefix_key.opaque_namespace
                    if self._prefix_index_mode == "radix" and runtime.prefix_key is not None
                    else None
                ),
                execution_path=init_exec_path,
                fallback_reason=init_fb_reason,
            )
            while True:
                chunk_or_terminal: StreamChunk | None = None
                channel_err: BaseException | None = None
                with runtime.queue_lock:
                    while (
                        not runtime.output_queue
                        and runtime.terminal_chunk is None
                        and runtime.channel_error is None
                    ):
                        runtime.queue_cond.wait(timeout=0.05)
                    if runtime.output_queue:
                        chunk_or_terminal = runtime.output_queue.popleft()
                    elif runtime.terminal_chunk is not None:
                        chunk_or_terminal = runtime.terminal_chunk
                        runtime.terminal_chunk = None
                    elif runtime.channel_error is not None:
                        channel_err = runtime.channel_error
                if channel_err is not None:
                    raise channel_err
                if chunk_or_terminal is not None:
                    yield chunk_or_terminal
                    if isinstance(chunk_or_terminal, TerminalChunk):
                        return
        except GeneratorExit:
            with runtime.queue_lock:
                runtime.consumer_closed = True
                runtime.queue_cond.notify_all()
            if not runtime.terminal_ready:
                try:
                    self.cancel(request.request_id, "stream-close")
                except IllmError:
                    pass
                runtime.done_event.wait(timeout=5.0)
            raise

    def _before_batch_launch(self, plan: SchedulePlanV1) -> None:
        """Testing hook invoked after planning/preparing and before launch."""
        del plan

    def _rollback_prepared_r1(self, group: PreparedGroup) -> None:
        assert self._batched_executor is not None
        if self._r1_observer is None or self._paged_store is None:
            self._batched_executor.rollback_prepared(group)
            return
        aborted_info: list[tuple[str, tuple[PageHandleV1, ...]]] = []
        for row_idx, rid in enumerate(group.request_ids):
            lease = group.leases[row_idx]
            added = int(getattr(lease, "newly_allocated_pages", 0))
            if added > 0 and getattr(lease, "state", None) == "staged" and rid in self._paged_store._tables:
                tbl_pages = self._paged_store.table_for(rid).pages
                aborted_info.append((rid, tbl_pages[len(tbl_pages) - added :]))
        self._batched_executor.rollback_prepared(group)
        last_abort_idx = len(aborted_info) - 1
        for idx, (rid, detached_hs) in enumerate(aborted_info):
            reclaimed_hs = [
                self._paged_store.allocator.page_handle(h.page_id)
                for h in detached_hs
                if self._paged_store.allocator.page_state(h.page_id) == "FREE"
            ]
            self._r1_observer.on_write_aborted_suffix(
                rid,
                detached_hs,
                reclaimed_hs,
                check_live=(idx == last_abort_idx),
            )

    def _abort_row_r1(self, group: PreparedGroup, row_idx: int) -> None:
        assert self._batched_executor is not None
        if self._r1_observer is None or self._paged_store is None:
            self._batched_executor.abort_row(group, row_idx)
            return
        rid = group.request_ids[row_idx]
        lease = group.leases[row_idx]
        added = int(getattr(lease, "newly_allocated_pages", 0))
        detached_hs: tuple[PageHandleV1, ...] = ()
        if added > 0 and getattr(lease, "state", None) == "staged" and rid in self._paged_store._tables:
            tbl_pages = self._paged_store.table_for(rid).pages
            detached_hs = tbl_pages[len(tbl_pages) - added :]
        self._batched_executor.abort_row(group, row_idx)
        if detached_hs:
            reclaimed_hs = [
                self._paged_store.allocator.page_handle(h.page_id)
                for h in detached_hs
                if self._paged_store.allocator.page_state(h.page_id) == "FREE"
            ]
            self._r1_observer.on_write_aborted_suffix(rid, detached_hs, reclaimed_hs)

    def _finish_group_r1(self, group: PreparedGroup) -> None:
        assert self._batched_executor is not None
        if self._r1_observer is not None and self._paged_store is not None:
            aborted_info: list[tuple[str, tuple[PageHandleV1, ...]]] = []
            for row_idx, rid in enumerate(group.request_ids):
                if rid in group.aborted_suffix_handles:
                    aborted_info.append((rid, cast(tuple[PageHandleV1, ...], group.aborted_suffix_handles[rid])))
                    continue
                lease = group.leases[row_idx]
                added = int(getattr(lease, "newly_allocated_pages", 0))
                if added > 0 and getattr(lease, "state", None) == "staged" and rid in self._paged_store._tables:
                    tbl_pages = self._paged_store.table_for(rid).pages
                    aborted_info.append((rid, tbl_pages[len(tbl_pages) - added :]))
            self._batched_executor.finish_group(group)
            last_abort_idx = len(aborted_info) - 1
            for idx, (rid, detached_hs) in enumerate(aborted_info):
                reclaimed_hs = [
                    self._paged_store.allocator.page_handle(h.page_id)
                    for h in detached_hs
                    if self._paged_store.allocator.page_state(h.page_id) == "FREE"
                ]
                self._r1_observer.on_write_aborted_suffix(
                    rid,
                    detached_hs,
                    reclaimed_hs,
                    check_live=(idx == last_abort_idx),
                )
        else:
            self._batched_executor.finish_group(group)

    def _finalize_batched_runtime(self, runtime: _BatchedRequestRuntime) -> None:
        """Must be called with self._state_lock held and slots/leases already released."""
        if runtime.terminal_ready:
            return
        if runtime.outcome is None:
            raise IllmError(ErrorCode.INTERNAL, "accepted batched request lacks terminal outcome")
        final_delta = runtime.detokenizer.finish()
        self._phase_batched(runtime, runtime.outcome)
        terminal_ready_ns = perf_counter_ns()
        terminal_payload: dict[str, Any] = {
            "committed_output_count": len(runtime.output),
            "kv_valid_token_count": runtime.kv_valid_tokens,
            "server_terminal_ready_ns": terminal_ready_ns,
            "active_leases": 0,
            "pending_writes": 0,
            "physical_cleanup_complete": True,
        }
        kind = {
            "FINISHED": K.REQUEST_COMPLETED,
            "CANCELLED": K.REQUEST_CANCELLED,
            "FAILED": K.REQUEST_FAILED,
        }[runtime.outcome]
        bkind = {
            "FINISHED": BK.REQUEST_COMPLETED,
            "CANCELLED": BK.REQUEST_CANCELLED,
            "FAILED": BK.REQUEST_FAILED,
        }[runtime.outcome]
        if runtime.outcome == "FINISHED":
            terminal_payload["finish_reason"] = runtime.finish_reason
        elif runtime.outcome == "CANCELLED":
            terminal_payload["cancellation_id"] = runtime.cancellation_id
        else:
            terminal_payload["error_code"] = runtime.error_code or ErrorCode.INTERNAL.value
        self._emit_batched_for_request(runtime, kind, terminal_payload)
        self._emit_batched_event(
            bkind,
            {
                "request_id": runtime.request.request_id,
                "committed_output_count": len(runtime.output),
                **(
                    {"finish_reason": runtime.finish_reason}
                    if runtime.outcome == "FINISHED"
                    else {"cancellation_id": runtime.cancellation_id}
                    if runtime.outcome == "CANCELLED"
                    else {"error_code": runtime.error_code or ErrorCode.INTERNAL.value}
                ),
            },
            telemetry=runtime.request.telemetry,
        )
        self._terminals[runtime.request.request_id] = (runtime.outcome, True, runtime.cancellation_id)
        if self._r1_observer is not None:
            self._r1_observer.on_terminal_ready(runtime)
        self._observations.append(
            RequestObservation(
                runtime.request.request_id,
                runtime.accepted_ns,
                tuple(runtime.token_ready_ns),
                terminal_ready_ns,
                runtime.outcome,
                None,
                None,
                None,
                "host.perf_counter_ns",
                None,
            )
        )
        runtime.terminal_ready = True
        runtime.resources_reclaimed = True
        manifest_digest = None
        if runtime.session is not None and not runtime.capture_broken:
            try:
                manifest_digest = str(runtime.session.finalize()["manifest_digest"])
            except Exception:
                runtime.capture_broken = True
                runtime.capture_error = "CAPTURE_FINALIZATION_FAILED"
                try:
                    runtime.session.mark_incomplete(
                        runtime.capture_error,
                        critical_event_drop_count=runtime.capture_critical_drop_count,
                    )
                except Exception:
                    pass
        elif runtime.session is not None:
            try:
                runtime.session.mark_incomplete(
                    runtime.capture_error or "CAPTURE_INCOMPLETE",
                    critical_event_drop_count=runtime.capture_critical_drop_count,
                )
            except Exception:
                pass
        status = self.resource_status
        timings_dict: dict[str, Any] = {
            "clock_domain": "host.perf_counter_ns",
            "accepted_ns": runtime.accepted_ns,
            "token_ready_ns": list(runtime.token_ready_ns),
            "terminal_ready_ns": terminal_ready_ns,
            "tokenization_wall_time_ns": runtime.tokenization_ended_ns - runtime.tokenization_started_ns,
            "per_forward_wall_time_ns": list(runtime.forward_wall_ns),
            "server_e2e_wall_time_ns": terminal_ready_ns - runtime.accepted_ns,
            "critical_capture_event_drop_count": runtime.capture_critical_drop_count,
            "telemetry": runtime.request.telemetry,
            "evidence_kind": "measured",
            "preemption_count": runtime.preemption_count,
            "recomputed_prompt_tokens": runtime.recomputed_prompt_tokens,
            "request_generation": runtime.request_generation,
            "prefill_mode": runtime.frozen_prefill_mode,
            "chunk_size_tokens": runtime.frozen_chunk_size_tokens,
            "prefill_chunks": (
                runtime.prefill_chunks_committed
                if runtime.frozen_prefill_mode == "chunked"
                else (1 if runtime.kv_valid_tokens >= len(runtime.input_ids) else 0)
            ),
            "computed_prompt_tokens": (
                sum(runtime.prefill_chunk_tokens)
                if runtime.frozen_prefill_mode == "chunked"
                else (
                    runtime.locally_computed_prompt_tokens
                    if runtime.kv_valid_tokens >= len(runtime.input_ids)
                    else 0
                )
            ),
            "recompute_chunks": runtime.recompute_chunks_committed,
            "prefill_chunk_tokens": (
                list(runtime.prefill_chunk_tokens)
                if runtime.frozen_prefill_mode == "chunked"
                else (
                    [runtime.locally_computed_prompt_tokens]
                    if runtime.kv_valid_tokens >= len(runtime.input_ids)
                    else []
                )
            ),
        }
        if self._prefix_index_mode == "radix":
            timings_dict.update(
                {
                    "prefix_index_mode": "radix",
                    "opaque_namespace": runtime.prefix_key.opaque_namespace if runtime.prefix_key is not None else None,
                    "matched_prefix_tokens": runtime.matched_prefix_tokens,
                    "reused_prefix_tokens": runtime.reused_prefix_tokens,
                    "forced_recompute_tokens": runtime.forced_recompute_tokens,
                    "locally_computed_prompt_tokens": runtime.locally_computed_prompt_tokens,
                    "prefix_lookup_cpu_ns": runtime.prefix_lookup_cpu_ns,
                }
            )
        exec_path, fb_reason = self._runtime_execution_metadata(runtime)
        if exec_path is not None:
            timings_dict["execution_path"] = exec_path
        if fb_reason is not None:
            timings_dict["fallback_reason"] = fb_reason
        result = GenerationResult(
            runtime.request.request_id,
            runtime.input_ids,
            runtime.output,
            runtime.detokenizer.text,
            runtime.outcome,
            runtime.finish_reason,
            runtime.error_code,
            runtime.request.sampling.actual_seed,
            self.model_spec_id,
            runtime.request.sampling.digest,
            self.kv_mode,
            runtime.sampling.next_output_position,
            runtime.sampling.rng_draws_consumed,
            tuple(
                (address.absolute_output_pos, address.draw_kind, address.draw_index)
                for address in runtime.sampling.committed_draw_addresses
            ),
            tuple(runtime.query_tokens),
            tuple(runtime.valid_counts),
            status,
            timings_dict,
            manifest_digest,
            runtime.capture_error,
            len(runtime.events),
            self.numerical_policy,
            self._execution_binding,
            None,
            exec_path,
            fb_reason,
        )
        req_summary_out: dict[str, Any] = {
            "request_id": runtime.request.request_id,
            "total_prefill_tokens": len(runtime.input_ids),
            "committed_context_tokens": runtime.committed_context_tokens,
            "prefill_chunks": result.timings["prefill_chunks"],
            "recompute_chunks": runtime.recompute_chunks_committed,
            "prefill_chunk_tokens": list(result.timings["prefill_chunk_tokens"]),
            "outcome": runtime.outcome,
        }
        if self._prefix_index_mode == "radix":
            req_summary_out.update(
                {
                    "matched_prefix_tokens": runtime.matched_prefix_tokens,
                    "reused_prefix_tokens": runtime.reused_prefix_tokens,
                    "forced_recompute_tokens": runtime.forced_recompute_tokens,
                    "locally_computed_prompt_tokens": runtime.locally_computed_prompt_tokens,
                    "opaque_namespace": runtime.prefix_key.opaque_namespace if runtime.prefix_key is not None else None,
                    "prefix_key_digest": runtime.prefix_key.key_digest if runtime.prefix_key is not None else None,
                }
            )
        self._schedule_request_summaries[runtime.request.request_id] = req_summary_out
        runtime.result = result
        self._last_result = result
        self._last_events = tuple(runtime.events)
        runtime.push_terminal(
            TerminalChunk(
                runtime.request.request_id,
                runtime.outcome,
                runtime.finish_reason,
                runtime.error_code,
                final_delta,
                terminal_ready_ns,
                result,
            )
        )
        runtime.done_event.set()

    def _release_batched_slot(self, runtime: _BatchedRequestRuntime, *, emit_r1: bool = True) -> None:
        if self._paged_store is not None:
            if runtime.paged_registered:
                rid = runtime.request.request_id
                lease_snapshots = self._snapshot_cached_leases_for_table(rid)
                prev_tbl = self._paged_store.table_for(rid)
                prev_pages = prev_tbl.pages
                had_pages = len(prev_pages) > 0
                prev_tv = (
                    self._r1_observer.effective_table_version(rid, prev_tbl.table_version)
                    if self._r1_observer is not None
                    else 0
                )
                detached = self._paged_store.release_request(rid, ImmediateFence())
                runtime.paged_registered = False
                runtime.request_lease_id = None
                runtime.acquired_handles = ()
                runtime.acquired_extent_ids = ()
                slot_id = runtime.slot_id if runtime.slot_id is not None else 0
                runtime.slot_id = None
                self._emit_lease_released_events(rid, lease_snapshots, telemetry=runtime.request.telemetry)
                if self._r1_observer is not None:
                    if emit_r1:
                        reclaimed_handles = [
                            self._paged_store.allocator.page_handle(h.page_id)
                            for h in prev_pages
                            if self._paged_store.allocator.page_state(h.page_id) == "FREE"
                        ]
                        self._r1_observer.on_pages_released_for_terminal(
                            runtime,
                            reclaimed_handles,
                            had_pages=had_pages,
                            prev_table_version=prev_tv,
                        )
                    else:
                        self._r1_observer.on_pages_released_for_requeue(
                            rid,
                            had_pages=had_pages,
                            prev_table_version=prev_tv,
                        )
                released_bytes = len(detached) * self._paged_store.layout.bytes_per_page
                if runtime.announced_allocations:
                    for alloc_id, _seg_pages, seg_bytes in runtime.announced_allocations:
                        self._emit_batched_for_request(
                            runtime,
                            K.KV_PAGE_RELEASED,
                            {
                                "allocation_id": alloc_id,
                                "released_bytes": seg_bytes,
                                "fence_completed": True,
                                "active_leases": 0,
                                "pending_writes": 0,
                            },
                        )
                    runtime.announced_allocations.clear()
                    runtime.announced_allocated_pages = 0
                    runtime.allocation_announced = False
                elif runtime.allocation_announced:
                    self._emit_batched_for_request(
                        runtime,
                        K.KV_PAGE_RELEASED,
                        {
                            "allocation_id": f"kv-{slot_id}",
                            "released_bytes": released_bytes,
                            "fence_completed": True,
                            "active_leases": 0,
                            "pending_writes": 0,
                        },
                    )
                    runtime.allocation_announced = False
                self._emit_batched_event(
                    BK.KV_SLOT_RELEASED,
                    {
                        "request_id": runtime.request.request_id,
                        "slot_id": slot_id,
                        "released_bytes": released_bytes,
                        "fence_completed": True,
                    },
                    telemetry=runtime.request.telemetry,
                )
            return
        assert self._slot_pool is not None
        if runtime.slot_id is not None:
            slot_id = runtime.slot_id
            self._slot_pool.release(slot_id)
            runtime.slot_id = None
            if runtime.allocation_announced:
                self._emit_batched_for_request(
                    runtime,
                    K.KV_PAGE_RELEASED,
                    {
                        "allocation_id": f"kv-{slot_id}",
                        "released_bytes": self._slot_pool.layout.reserved_bytes,
                        "fence_completed": True,
                        "active_leases": 0,
                        "pending_writes": 0,
                    },
                )
                runtime.allocation_announced = False
            self._emit_batched_event(
                BK.KV_SLOT_RELEASED,
                {
                    "request_id": runtime.request.request_id,
                    "slot_id": slot_id,
                    "released_bytes": self._slot_pool.layout.reserved_bytes,
                    "fence_completed": True,
                },
                telemetry=runtime.request.telemetry,
            )

    def _quarantine_batched(self, runtime: _BatchedRequestRuntime, reason: str) -> None:
        with self._state_lock:
            self._unhealthy = True
            if runtime.outcome is None:
                runtime.outcome = "FAILED"
                runtime.error_code = ErrorCode.ENGINE_UNHEALTHY.value
                if runtime.accepted_ns:
                    self._decided_batched(runtime)
            if all(item is not runtime for item in self._quarantine_batch):
                self._quarantine_batch.append(runtime)
            runtime.capture_broken = True
            runtime.capture_error = runtime.capture_error or reason
            if self._r1_observer is not None:
                self._r1_observer.mark_incomplete(reason)
            if runtime.session is not None:
                try:
                    runtime.session.mark_incomplete(
                        reason, critical_event_drop_count=runtime.capture_critical_drop_count
                    )
                except Exception:
                    pass
            self._terminals[runtime.request.request_id] = (runtime.outcome or "FAILED", False, runtime.cancellation_id)
            runtime.push_error(IllmError(ErrorCode.ENGINE_UNHEALTHY, f"engine fail-stopped: {reason}"))
            runtime.done_event.set()
            self._waiting.pop(runtime.request.request_id, None)
            self._preempted.pop(runtime.request.request_id, None)
            self._active_batch.pop(runtime.request.request_id, None)

    def _refresh_admission_watermarks(self) -> None:
        if self._admission is None:
            return
        queued_reqs = len(self._waiting)
        queued_toks = sum(len(item.input_ids) for item in self._waiting.values())
        if self._admission.refresh_watermarks(queued_requests=queued_reqs, queued_tokens=queued_toks):
            self._emit_batched_event(
                BK.ENGINE_OVERLOAD_RECOVERED,
                {"queued_requests": queued_reqs, "queued_tokens": queued_toks},
            )

    def _record_preemption_event(self, kind: str, payload: dict[str, Any]) -> None:
        with self._event_lock:
            self._preemption_events.append(
                {
                    "seq_no": self._preemption_seq,
                    "monotonic_ns": perf_counter_ns(),
                    "kind": kind,
                    **payload,
                }
            )
            self._preemption_seq += 1

    def request_preemption(self, request_id: str, *, reason: str = "EXTERNAL_KV_PRESSURE") -> str:
        """Attempt version-checked preemption on an active paged request (test/control hook)."""
        if self._preemption_mode != "recompute" or self._paged_store is None or self._step_budget is None:
            raise IllmError(ErrorCode.UNSUPPORTED, "request_preemption requires preemption_mode='recompute' and kv_mode='paged'")
        with self._state_lock:
            rt = self._active_batch.get(request_id)
            if rt is None:
                return "UNKNOWN"
            if rt.phase == "PREEMPT_PENDING":
                return "PREEMPT_PENDING"
            if rt.outcome is not None or rt.phase == "CANCEL_PENDING":
                return "INELIGIBLE"
            table = self._paged_store.table_for(request_id)
            if self._prefix_index_mode == "radix":
                private_handles = tuple(
                    h
                    for h in table.pages
                    if (
                        self._paged_store.allocator._records[h.page_id].cache_owner is None
                        and not self._paged_store.allocator._records[h.page_id].cache_indexed
                        and len(self._paged_store.allocator._records[h.page_id].request_leases) == 1
                    )
                )
            else:
                private_handles = table.pages
            policy = PreemptionPolicy(
                policy_version=self._victim_policy,
                max_preemptions_per_request=self._max_preemptions_per_request,
                min_residency_steps=self._min_residency_steps,
                max_prefill_tokens_per_step=self._step_budget.max_prefill_tokens_per_step,
                allow_long_history_recompute=(self._prefill_mode == "chunked"),
            )
            cand = VictimCandidate(
                request_id=request_id,
                state="ACTIVE" if (rt.phase in {"ACTIVE", "DECODING", "PREFILLING"} and not rt.is_recomputing) else rt.phase,
                admission_seq_no=rt.enqueue_seq_no,
                committed_history_tokens=len(rt.input_ids) + len(rt.output),
                reclaimable_pages=len(private_handles),
                preemption_count=rt.preemption_count,
                steps_since_last_resume=rt.steps_since_last_resume,
                request_generation=rt.request_generation,
                expected_table_version=table.table_version,
                reclaimable_handles=private_handles,
            )
            ev = policy.evaluate_candidate(cand)
            self._record_preemption_event(
                "scheduler.preemption_considered",
                {
                    "policy_version": policy.policy_version,
                    "required_pages": max(1, cand.reclaimable_pages),
                    "estimated_reclaimed_pages": cand.reclaimable_pages if ev.eligible else 0,
                    "selected_request_ids": [request_id] if ev.eligible and cand.reclaimable_pages > 0 else [],
                    "candidates": [ev.to_dict()],
                    "reason": reason if ev.eligible else ev.reason,
                },
            )
            if not ev.eligible or cand.reclaimable_pages <= 0:
                return "INELIGIBLE"
            assert ev.victim_key is not None
            intent = PreemptionIntentV1(
                request_id=request_id,
                expected_request_generation=rt.request_generation,
                expected_table_version=table.table_version,
                victim_key=ev.victim_key,
                required_pages=cand.reclaimable_pages,
                reclaimable_handles=table.pages,
                reason=reason,
                policy_version=policy.policy_version,
            )
            return self._apply_preemption_intent(rt, intent)

    def _apply_preemption_intent(self, rt: _BatchedRequestRuntime, intent: PreemptionIntentV1) -> str:
        assert self._paged_store is not None
        rid = rt.request.request_id
        if rid not in self._active_batch or rt.outcome is not None or rt.phase in {"PREEMPT_PENDING", "PREEMPTED", "CANCEL_PENDING"}:
            return "STALE"
        if rt.request_generation != intent.expected_request_generation:
            return "STALE"
        table = self._paged_store.table_for(rid)
        if table.table_version != intent.expected_table_version:
            return "STALE"
        extra_fences: tuple[CompletionFence, ...] = ()
        if rt.inflight_group is not None and rt.inflight_group.fence is not None:
            extra_fences = (rt.inflight_group.fence,)
        has_fence = rt.in_flight or self._paged_store.has_unresolved_fences(table, extra_fences)
        if not has_fence and self._batched_executor is not None:
            has_fence = self._batched_executor.has_unresolved_fence_for(rid)
        if has_fence:
            if rt.session is not None and not rt.capture_broken:
                rt.capture_broken = True
                rt.capture_error = "PREEMPTION_V05_NOT_IN_V02_CAPTURE_SCHEMA"
                try:
                    rt.session.mark_incomplete(
                        rt.capture_error, critical_event_drop_count=rt.capture_critical_drop_count
                    )
                except Exception:
                    pass
            self._phase_batched(rt, "PREEMPT_PENDING")
            rt.pending_preemption_intent = intent
            self._snapshot_version += 1
            if self._r1_observer is not None:
                self._r1_observer.on_preempt_pending(rid)
            self._record_preemption_event(
                "request.preempt_pending",
                {
                    "request_id": rid,
                    "request_generation": rt.request_generation,
                    "table_version": table.table_version,
                    "victim_key": list(intent.victim_key),
                    "reason": intent.reason,
                },
            )
            self._wakeup_cond.notify_all()
            return "PREEMPT_PENDING"
        lease_snapshots = self._snapshot_cached_leases_for_table(rid)
        had_empty_table = len(table.pages) == 0
        ok, detached = self._paged_store.preempt_detach_and_reclaim(
            table,
            expected_table_version=intent.expected_table_version,
        )
        if not ok:
            if rt.session is not None and not rt.capture_broken:
                rt.capture_broken = True
                rt.capture_error = "PREEMPTION_V05_NOT_IN_V02_CAPTURE_SCHEMA"
                try:
                    rt.session.mark_incomplete(
                        rt.capture_error, critical_event_drop_count=rt.capture_critical_drop_count
                    )
                except Exception:
                    pass
            self._phase_batched(rt, "PREEMPT_PENDING")
            rt.pending_preemption_intent = intent
            self._snapshot_version += 1
            if self._r1_observer is not None:
                self._r1_observer.on_preempt_pending(rid)
            self._record_preemption_event(
                "request.preempt_pending",
                {
                    "request_id": rid,
                    "request_generation": rt.request_generation,
                    "table_version": table.table_version,
                    "victim_key": list(intent.victim_key),
                    "reason": intent.reason,
                },
            )
            self._wakeup_cond.notify_all()
            return "PREEMPT_PENDING"
        self._emit_lease_released_events(rid, lease_snapshots, telemetry=rt.request.telemetry)
        self._finish_preempt_transition(rt, detached, had_empty_table=had_empty_table)
        return "PREEMPTED"

    def _finish_preempt_transition(
        self,
        rt: _BatchedRequestRuntime,
        detached: tuple[PageHandleV1, ...],
        *,
        had_empty_table: bool = False,
    ) -> None:
        assert self._paged_store is not None
        rid = rt.request.request_id
        new_epochs = [self._paged_store.allocator.page_epoch(h.page_id) for h in detached]
        released_bytes = len(detached) * self._paged_store.layout.bytes_per_page
        if rt.session is not None and not rt.capture_broken:
            rt.capture_broken = True
            rt.capture_error = "PREEMPTION_V05_NOT_IN_V02_CAPTURE_SCHEMA"
            try:
                rt.session.mark_incomplete(
                    rt.capture_error, critical_event_drop_count=rt.capture_critical_drop_count
                )
            except Exception:
                pass
        rt.preemption_count += 1
        rt.request_generation += 1
        rt.kv_valid_tokens = 0
        rt.committed_context_tokens = 0
        rt.prefill_chunks_committed = 0
        rt.steps_since_last_resume = 0
        rt.base_next_logits = None
        rt.resume_cursor = None
        rt.pending_preemption_intent = None
        rt.waiting_steps = 0
        rt.is_recomputing = False
        rt.active_matched_prefix_tokens = 0
        rt.active_reusable_prefix_tokens = 0
        rt.active_forced_recompute_tokens = 0
        rt.active_locally_computed_tokens = 0
        rt.matched_extent_ids = ()
        rt.matched_opaque_path_ids = ()
        rt.request_lease_id = None
        rt.acquired_extent_ids = ()
        rt.acquired_handles = ()
        rt.announced_allocations.clear()
        rt.announced_allocated_pages = 0
        self._phase_batched(rt, "PREEMPTED")
        self._active_batch.pop(rid, None)
        self._preempted[rid] = rt
        self._snapshot_version += 1
        if self._r1_observer is not None:
            self._r1_observer.on_preempted(rt, detached, had_empty_table=had_empty_table)
        self._emit_batched_event(
            BK.KV_SLOT_RELEASED,
            {
                "request_id": rid,
                "slot_id": rt.slot_id if rt.slot_id is not None else 0,
                "released_bytes": released_bytes,
                "fence_completed": True,
            },
            telemetry=rt.request.telemetry,
        )
        self._record_preemption_event(
            "request.preempted",
            {
                "request_id": rid,
                "request_generation": rt.request_generation,
                "preemption_count": rt.preemption_count,
                "reclaimed_pages": len(detached),
                "old_handles": [h.to_dict() for h in detached],
                "new_epochs": new_epochs,
                "next_output_position": rt.sampling.next_output_position,
                "rng_draws_consumed": rt.sampling.rng_draws_consumed,
                "committed_draw_addresses": [
                    [addr.absolute_output_pos, addr.draw_kind, addr.draw_index]
                    for addr in rt.sampling.committed_draw_addresses
                ],
            },
        )
        self._wakeup_cond.notify_all()

    def _complete_pending_preemption(self, rt: _BatchedRequestRuntime) -> bool:
        assert self._paged_store is not None
        rid = rt.request.request_id
        intent = rt.pending_preemption_intent
        if intent is not None and rt.request_generation != intent.expected_request_generation:
            rt.pending_preemption_intent = None
            return False
        table = self._paged_store.table_for(rid)
        extra_fences: tuple[CompletionFence, ...] = ()
        if rt.inflight_group is not None and rt.inflight_group.fence is not None:
            extra_fences = (rt.inflight_group.fence,)
        if rt.in_flight or self._paged_store.has_unresolved_fences(table, extra_fences):
            return False
        lease_snapshots = self._snapshot_cached_leases_for_table(rid)
        had_empty_table = len(table.pages) == 0
        ok, detached = self._paged_store.preempt_detach_and_reclaim(table)
        if not ok:
            return False
        self._emit_lease_released_events(rid, lease_snapshots, telemetry=rt.request.telemetry)
        self._finish_preempt_transition(rt, detached, had_empty_table=had_empty_table)
        return True

    def _ensure_paged_allocation_announced(self, rt: _BatchedRequestRuntime) -> str:
        assert self._paged_store is not None
        table = self._paged_store.table_for(rt.request.request_id)
        private_pages = max(0, len(table.pages) - table.shared_prefix_pages)
        if private_pages > rt.announced_allocated_pages:
            added_pages = private_pages - rt.announced_allocated_pages
            added_bytes = added_pages * self._paged_store.layout.bytes_per_page
            slot_id = rt.slot_id if rt.slot_id is not None else rt.enqueue_seq_no
            alloc_id = f"kv-{slot_id}-seg{rt.announced_allocation_seq}"
            rt.announced_allocation_seq += 1
            rt.announced_allocated_pages = private_pages
            rt.announced_allocations.append((alloc_id, added_pages, added_bytes))
            if rt.session is not None or rt.request.telemetry in {"request", "ops"}:
                self._emit_batched_for_request(
                    rt,
                    K.KV_ALLOCATION_COMMITTED,
                    {
                        "allocation_id": alloc_id,
                        "capacity_tokens": self.capacity,
                        "allocated_bytes": added_bytes,
                    },
                )
                rt.allocation_announced = True
        if rt.announced_allocations:
            return rt.announced_allocations[-1][0]
        slot_id = rt.slot_id if rt.slot_id is not None else rt.enqueue_seq_no
        return f"kv-{slot_id}"

    def _abort_open_write(
        self,
        rt: _BatchedRequestRuntime,
        lease: KVWriteLease | PagedWriteLease | None = None,
    ) -> None:
        if rt.open_write is not None:
            write = rt.open_write
            self._emit_batched_for_request(
                rt,
                K.KV_WRITE_ABORTED,
                {
                    "write_id": write["write_id"],
                    "allocation_id": write["allocation_id"],
                    "lease_id": write["lease_id"],
                    "fence_id": write["fence_id"],
                    "fence_completed": True,
                },
            )
            rt.open_write = None
        if (
            self._paged_store is not None
            and isinstance(lease, PagedWriteLease)
            and lease.newly_allocated_pages > 0
            and rt.announced_allocations
        ):
            alloc_id, seg_pages, seg_bytes = rt.announced_allocations[-1]
            if seg_pages == lease.newly_allocated_pages:
                rt.announced_allocations.pop()
                rt.announced_allocated_pages -= seg_pages
                if rt.session is not None or rt.request.telemetry in {"request", "ops"}:
                    self._emit_batched_for_request(
                        rt,
                        K.KV_PAGE_RELEASED,
                        {
                            "allocation_id": alloc_id,
                            "released_bytes": seg_bytes,
                            "fence_completed": True,
                            "active_leases": 0,
                            "pending_writes": 0,
                        },
                    )
                if not rt.announced_allocations:
                    rt.allocation_announced = False

    def _emit_token_from_logits(
        self,
        rt: _BatchedRequestRuntime,
        row_logits: tuple[float, ...],
        *,
        query_tokens_count: int,
    ) -> bool:
        """Sample one token from logits, emit TokenChunk, and finalize if terminal. Returns True if sampled."""
        rid = rt.request.request_id
        proposal = prepare_sample(row_logits, rt.request.sampling, rt.sampling)
        next_state = commit_sample(rt.sampling, proposal, spec=rt.request.sampling, logits=row_logits)
        position = len(rt.output)
        rt.query_tokens.append(query_tokens_count)
        rt.sampling = next_state
        rt.output = (*rt.output, proposal.token_id)
        rt.valid_counts.append(rt.kv_valid_tokens)
        rt.steps_since_last_resume += 1
        delta = rt.detokenizer.push(proposal.token_id)
        ready = perf_counter_ns()
        rt.token_ready_ns.append(ready)
        if position == 0:
            self._phase_batched(rt, "DECODING")
        chunk_payload = {
            "output_index": position,
            "committed_output_count": len(rt.output),
            "kv_valid_token_count": rt.kv_valid_tokens,
            "server_ready_ns": ready,
            "token_hmac": hmac.new(
                rt.privacy_key, canonical_json_bytes([position, proposal.token_id]), hashlib.sha256
            ).hexdigest(),
            "next_output_position": next_state.next_output_position,
            "rng_draws_consumed": next_state.rng_draws_consumed,
            "draw_address": [position, 0, 0] if proposal.draw is not None else None,
        }
        if position == 0:
            self._emit_batched_for_request(rt, K.REQUEST_FIRST_TOKEN, chunk_payload)
        self._emit_batched_for_request(rt, K.REQUEST_OUTPUT_CHUNK, chunk_payload)
        self._emit_batched_event(
            BK.REQUEST_OUTPUT_CHUNK,
            {
                "request_id": rid,
                "output_index": position,
                "committed_output_count": len(rt.output),
            },
            telemetry=rt.request.telemetry,
        )
        if self._r1_observer is not None:
            self._r1_observer.on_token_committed(rt, query_tokens_count=query_tokens_count)

        token_chunk = TokenChunk(
            rid, position, proposal.token_id, delta, ready, rt.kv_valid_tokens, len(rt.output)
        )
        pushed = rt.push_token_chunk(token_chunk)
        if not pushed:
            rt.outcome = "CANCELLED"
            rt.cancellation_id = "slow-consumer-backpressure"
            self._emit_batched_for_request(
                rt, K.REQUEST_CANCEL_REQUESTED, {"cancellation_id": rt.cancellation_id}
            )
            self._phase_batched(rt, "CANCEL_PENDING")
            self._decided_batched(rt)
            if self._r1_observer is not None:
                self._r1_observer.on_request_cancel_requested(rid, rt.cancellation_id)
        elif proposal.token_id == self._loaded.spec.eos_token_id:
            rt.outcome, rt.finish_reason = "FINISHED", "EOS"
            self._decided_batched(rt)
            if self._r1_observer is not None:
                self._r1_observer.on_terminal_decided(rt)
        elif len(rt.output) == rt.request.max_new_tokens:
            rt.outcome, rt.finish_reason = "FINISHED", "MAX_NEW_TOKENS"
            self._decided_batched(rt)
            if self._r1_observer is not None:
                self._r1_observer.on_terminal_decided(rt)

        if rt.outcome is not None:
            self._active_batch.pop(rid, None)
            if self._r1_observer is not None:
                self._r1_observer.begin_terminal_release(rt, "active")
            self._release_batched_slot(rt)
            self._finalize_batched_runtime(rt)
        return True

    def _scheduler_loop(self) -> None:
        assert self._scheduler is not None
        assert self._step_budget is not None
        assert self._slot_pool is not None or self._paged_store is not None
        assert self._batched_executor is not None

        while True:
            decode_prepared: PreparedGroup | None = None
            prefill_prepared: PreparedGroup | None = None
            mixed_prepared: PreparedGroup | None = None
            newly_acquired_prefill: list[_BatchedRequestRuntime] = []
            newly_recomputing_ids: set[str] = set()
            plan: SchedulePlanV1 | None = None
            plan_record: dict[str, Any] | None = None
            chunks_planned_emitted = False
            prepared_version = -1

            try:
                with self._state_lock:
                    while (
                        not self._stop_scheduler
                        and not self._unhealthy
                        and not self._waiting
                        and not self._preempted
                        and not self._active_batch
                        and (self._paged_store is None or self._paged_store.allocator.pending_free_pages == 0)
                    ):
                        self._wakeup_cond.wait(timeout=0.05)

                    if self._unhealthy:
                        break
                    if self._paged_store is not None:
                        self._paged_store.allocator.reclaim_completed()
                    if (
                        self._stop_scheduler
                        and not self._waiting
                        and not self._preempted
                        and not self._active_batch
                        and (self._paged_store is None or self._paged_store.allocator.pending_free_pages == 0)
                    ):
                        break
                    if (
                        not self._waiting
                        and not self._preempted
                        and not self._active_batch
                        and self._paged_store is not None
                        and self._paged_store.allocator.pending_free_pages > 0
                    ):
                        self._wakeup_cond.wait(timeout=0.01)
                        continue

                    # 1. Finalize any cancelled waiting or preempted requests without touching launch.
                    cancelled_waiting = [req_id for req_id, rt in self._waiting.items() if rt.outcome is not None]
                    cancelled_preempted = [req_id for req_id, rt in self._preempted.items() if rt.outcome is not None]
                    step1_snapshot_bumped = False
                    for req_id in cancelled_waiting:
                        rt = self._waiting.pop(req_id)
                        if self._r1_observer is not None:
                            self._r1_observer.begin_terminal_release(rt, "waiting")
                        if not step1_snapshot_bumped:
                            self._snapshot_version += 1
                            step1_snapshot_bumped = True
                        self._finalize_batched_runtime(rt)
                    for req_id in cancelled_preempted:
                        rt = self._preempted.pop(req_id)
                        if self._r1_observer is not None:
                            self._r1_observer.begin_terminal_release(rt, "preempted")
                        self._release_batched_slot(rt)
                        if not step1_snapshot_bumped:
                            self._snapshot_version += 1
                            step1_snapshot_bumped = True
                        self._finalize_batched_runtime(rt)
                    if cancelled_waiting or cancelled_preempted:
                        self._refresh_admission_watermarks()
                        self._wakeup_cond.notify_all()
                        continue

                    # 2. Finalize any active requests whose outcome was already decided (after fences resolve).
                    terminal_active_done = False
                    for req_id, rt in list(self._active_batch.items()):
                        if rt.outcome is None:
                            continue
                        if self._paged_store is not None and rt.paged_registered:
                            table = self._paged_store.table_for(req_id)
                            extra_fences: tuple[CompletionFence, ...] = (
                                (rt.inflight_group.fence,)
                                if rt.inflight_group is not None and rt.inflight_group.fence is not None
                                else ()
                            )
                            if rt.in_flight or self._paged_store.has_unresolved_fences(table, extra_fences):
                                continue
                        self._active_batch.pop(req_id)
                        if self._r1_observer is not None:
                            self._r1_observer.begin_terminal_release(rt, "active")
                        self._release_batched_slot(rt)
                        if not terminal_active_done:
                            self._snapshot_version += 1
                            terminal_active_done = True
                        self._finalize_batched_runtime(rt)
                    if terminal_active_done:
                        self._wakeup_cond.notify_all()
                        continue

                    # 2b. Resolve any PREEMPT_PENDING requests whose fences have now completed.
                    preempt_resolved = False
                    if self._paged_store is not None:
                        for rt in list(self._active_batch.values()):
                            if rt.phase == "PREEMPT_PENDING" and rt.outcome is None:
                                if self._complete_pending_preemption(rt):
                                    preempt_resolved = True
                    if preempt_resolved:
                        self._refresh_admission_watermarks()
                        continue

                    if not self._waiting and not self._preempted and not self._active_batch:
                        continue

                    # 2c. Consume canonical base_next_logits for any just-resumed ACTIVE request.
                    stepped_this_cycle: set[str] = set()
                    for rid, rt in list(self._active_batch.items()):
                        if rt.outcome is not None or rt.phase in {"PREEMPT_PENDING", "CANCEL_PENDING"} or rt.base_next_logits is None:
                            continue
                        base_logits = rt.base_next_logits
                        rt.base_next_logits = None
                        try:
                            self._emit_token_from_logits(rt, base_logits, query_tokens_count=0)
                        except Exception as exc:
                            err = _error(exc)
                            rt.outcome = "FAILED"
                            rt.error_code = err.code.value
                            self._decided_batched(rt)
                            if self._r1_observer is not None:
                                self._r1_observer.on_terminal_decided(rt)
                            self._active_batch.pop(rid, None)
                            if self._r1_observer is not None:
                                self._r1_observer.begin_terminal_release(rt, "active")
                            self._release_batched_slot(rt)
                            self._finalize_batched_runtime(rt)
                            continue
                        if rt.outcome is None:
                            stepped_this_cycle.add(rid)

                    if not self._waiting and not self._preempted and not self._active_batch:
                        if self._prefix_index_mode == "radix":
                            self._emit_kv_snapshot(step_id=self._step_id)
                        old_step_2c = self._step_id
                        self._step_id += 1
                        self._snapshot_version += 1
                        if self._r1_observer is not None:
                            self._r1_observer.on_step_committed(old_step_2c)
                        self._refresh_admission_watermarks()
                        self._wakeup_cond.notify_all()
                        continue

                    # 3. Build immutable EngineSnapshot and invoke pure Scheduler.plan().
                    prefix_snap = (
                        self._prefix_index.snapshot()
                        if self._prefix_index_mode == "radix"
                        else None
                    )
                    if prefix_snap is not None:
                        for rt in self._waiting.values():
                            self._run_prefix_lookup_if_needed(rt, prefix_snap, is_preempted=False)
                        for rt in self._preempted.values():
                            self._run_prefix_lookup_if_needed(rt, prefix_snap, is_preempted=True)

                    waiting_snaps = tuple(
                        RequestSnapshot(
                            request_id=rt.request.request_id,
                            enqueue_seq_no=rt.enqueue_seq_no,
                            phase="WAITING",
                            prompt_tokens=len(rt.input_ids),
                            max_new_tokens=rt.request.max_new_tokens,
                            generated_tokens=len(rt.output),
                            kv_valid_tokens=rt.kv_valid_tokens,
                            waiting_steps=rt.waiting_steps,
                            has_contiguous_slot=False,
                            cancel_requested=rt.outcome is not None,
                            required_kv_pages=(
                                max(
                                    1,
                                    math.ceil(len(rt.input_ids) / self._page_size_tokens)
                                    - (
                                        (rt.active_reusable_prefix_tokens // self._page_size_tokens)
                                        if self._prefix_index_mode == "radix"
                                        else 0
                                    ),
                                )
                                if self._paged_store is not None and self._page_size_tokens is not None
                                else 1
                            ),
                            committed_context_tokens=0,
                            is_recomputing=False,
                            allocated_kv_pages=0,
                            prefill_chunks_committed=0,
                            estimated_saved_tokens=rt.active_reusable_prefix_tokens if self._prefix_index_mode == "radix" else 0,
                            reusable_prefix_tokens=rt.active_reusable_prefix_tokens if self._prefix_index_mode == "radix" else 0,
                            matched_prefix_tokens=rt.active_matched_prefix_tokens if self._prefix_index_mode == "radix" else 0,
                            forced_recompute_tokens=rt.active_forced_recompute_tokens if self._prefix_index_mode == "radix" else 0,
                        )
                        for rt in self._waiting.values()
                    )
                    preempted_snaps = tuple(
                        RequestSnapshot(
                            request_id=rt.request.request_id,
                            enqueue_seq_no=rt.enqueue_seq_no,
                            phase="CANCEL_PENDING" if rt.outcome is not None else "PREEMPTED",
                            prompt_tokens=len(rt.input_ids) + len(rt.output),
                            max_new_tokens=rt.request.max_new_tokens,
                            generated_tokens=len(rt.output),
                            kv_valid_tokens=0,
                            waiting_steps=rt.waiting_steps,
                            has_contiguous_slot=False,
                            cancel_requested=rt.outcome is not None,
                            required_kv_pages=(
                                max(
                                    1,
                                    math.ceil((len(rt.input_ids) + len(rt.output)) / self._page_size_tokens)
                                    - (
                                        (rt.active_reusable_prefix_tokens // self._page_size_tokens)
                                        if self._prefix_index_mode == "radix"
                                        else 0
                                    ),
                                )
                                if self._paged_store is not None and self._page_size_tokens is not None
                                else 1
                            ),
                            preemption_count=rt.preemption_count,
                            steps_since_last_resume=rt.steps_since_last_resume,
                            request_generation=rt.request_generation,
                            expected_table_version=(
                                self._paged_store.table_for(rt.request.request_id).table_version
                                if self._paged_store is not None and rt.paged_registered
                                else 0
                            ),
                            committed_context_tokens=0,
                            is_recomputing=False,
                            allocated_kv_pages=0,
                            prefill_chunks_committed=rt.prefill_chunks_committed,
                            estimated_saved_tokens=rt.active_reusable_prefix_tokens if self._prefix_index_mode == "radix" else 0,
                            reusable_prefix_tokens=rt.active_reusable_prefix_tokens if self._prefix_index_mode == "radix" else 0,
                            matched_prefix_tokens=rt.active_matched_prefix_tokens if self._prefix_index_mode == "radix" else 0,
                            forced_recompute_tokens=rt.active_forced_recompute_tokens if self._prefix_index_mode == "radix" else 0,
                        )
                        for rt in self._preempted.values()
                    )
                    active_snaps_list: list[RequestSnapshot] = []
                    preempt_pending_list: list[RequestSnapshot] = []
                    for rt in self._active_batch.values():
                        rid = rt.request.request_id
                        if self._paged_store is not None and self._page_size_tokens is not None and rt.paged_registered:
                            tbl = self._paged_store.table_for(rid)
                            allocated_kv_pages_snap = len(tbl.pages)
                            if self._prefix_index_mode == "radix":
                                priv_handles = tuple(
                                    h
                                    for h in tbl.pages
                                    if (
                                        self._paged_store.allocator._records[h.page_id].cache_owner is None
                                        and not self._paged_store.allocator._records[h.page_id].cache_indexed
                                        and len(self._paged_store.allocator._records[h.page_id].request_leases) == 1
                                    )
                                )
                                reclaimable_pages = len(priv_handles)
                                reclaimable_handles = priv_handles
                            else:
                                reclaimable_pages = len(tbl.pages)
                                reclaimable_handles = tbl.pages
                            table_ver = tbl.table_version
                            needs_decode_page = (
                                rt.outcome is None
                                and rt.phase in {"DECODING", "ACTIVE"}
                                and not rt.is_recomputing
                                and rt.base_next_logits is None
                                and (rt.kv_valid_tokens % self._page_size_tokens) == 0
                            )
                        else:
                            allocated_kv_pages_snap = 0
                            reclaimable_pages = 0
                            reclaimable_handles = ()
                            table_ver = 0
                            needs_decode_page = False
                        if rt.is_recomputing:
                            snap_prompt_tokens = len(rt.input_ids) + len(rt.output)
                            snap_committed = rt.committed_context_tokens
                            snap_reusable = rt.active_reusable_prefix_tokens if self._prefix_index_mode == "radix" else 0
                            snap_matched = rt.active_matched_prefix_tokens if self._prefix_index_mode == "radix" else 0
                            snap_forced = rt.active_forced_recompute_tokens if self._prefix_index_mode == "radix" else 0
                        elif rt.phase == "PREFILLING":
                            snap_prompt_tokens = len(rt.input_ids)
                            snap_committed = rt.committed_context_tokens
                            snap_reusable = rt.active_reusable_prefix_tokens if self._prefix_index_mode == "radix" else 0
                            snap_matched = rt.active_matched_prefix_tokens if self._prefix_index_mode == "radix" else 0
                            snap_forced = rt.active_forced_recompute_tokens if self._prefix_index_mode == "radix" else 0
                        else:
                            snap_prompt_tokens = len(rt.input_ids)
                            snap_committed = min(
                                snap_prompt_tokens,
                                rt.committed_context_tokens if self._prefill_mode == "chunked" else snap_prompt_tokens,
                            )
                            snap_reusable = 0
                            snap_matched = 0
                            snap_forced = 0
                        snap = RequestSnapshot(
                            request_id=rid,
                            enqueue_seq_no=rt.enqueue_seq_no,
                            phase="CANCEL_PENDING" if rt.outcome is not None else rt.phase,
                            prompt_tokens=snap_prompt_tokens,
                            max_new_tokens=rt.request.max_new_tokens,
                            generated_tokens=len(rt.output),
                            kv_valid_tokens=rt.kv_valid_tokens,
                            waiting_steps=rt.waiting_steps if (rt.phase in {"PREFILLING", "RECOMPUTING"} or rt.is_recomputing) else 0,
                            has_contiguous_slot=True,
                            cancel_requested=rt.outcome is not None,
                            preemption_count=rt.preemption_count,
                            steps_since_last_resume=rt.steps_since_last_resume,
                            request_generation=rt.request_generation,
                            expected_table_version=table_ver,
                            reclaimable_pages=reclaimable_pages,
                            reclaimable_handles=reclaimable_handles,
                            needs_decode_page=needs_decode_page,
                            stepped_this_cycle=rid in stepped_this_cycle,
                            committed_context_tokens=snap_committed,
                            is_recomputing=rt.is_recomputing,
                            allocated_kv_pages=allocated_kv_pages_snap,
                            prefill_chunks_committed=rt.prefill_chunks_committed,
                            estimated_saved_tokens=snap_reusable,
                            reusable_prefix_tokens=snap_reusable,
                            matched_prefix_tokens=snap_matched,
                            forced_recompute_tokens=snap_forced,
                        )
                        if rt.phase == "PREEMPT_PENDING":
                            preempt_pending_list.append(snap)
                        else:
                            active_snaps_list.append(snap)

                    if self._paged_store is not None:
                        free_pages_for_plan: int | None = self._paged_store.allocator.free_pages
                        free_slots_snap = max(0, self._max_active_sequences - len(self._active_batch))
                    else:
                        assert self._slot_pool is not None
                        free_pages_for_plan = None
                        free_slots_snap = self._slot_pool.free_slots

                    if prefix_snap is not None:
                        evictable_candidates = tuple(
                            (ext.extent_id, len(ext.handles), ext.lru_seq)
                            for ext in prefix_snap.extents
                            if ext.is_leaf
                            and ext.ownership.request_lease_count == 0
                            and ext.ownership.inflight_reader_writer_count == 0
                            and ext.ownership.cache_indexed
                            and ext.ownership.cache_owner is not None
                        )
                        snapshot = EngineSnapshot(
                            snapshot_version=self._snapshot_version,
                            step_id=self._step_id,
                            waiting=waiting_snaps,
                            active_decode=tuple(active_snaps_list),
                            free_contiguous_slots=free_slots_snap,
                            free_kv_pages=free_pages_for_plan,
                            now_ns=perf_counter_ns(),
                            preempted=preempted_snaps,
                            preempt_pending=tuple(preempt_pending_list),
                            page_size_tokens=self._page_size_tokens,
                            prefix_index_mode="radix",
                            prefix_index_version=prefix_snap.index_version,
                            cached_kv_pages=prefix_snap.cached_pages,
                            evictable_prefix_pages=sum(c[1] for c in evictable_candidates),
                            evictable_prefix_candidates=evictable_candidates,
                        )
                    else:
                        snapshot = EngineSnapshot(
                            snapshot_version=self._snapshot_version,
                            step_id=self._step_id,
                            waiting=waiting_snaps,
                            active_decode=tuple(active_snaps_list),
                            free_contiguous_slots=free_slots_snap,
                            free_kv_pages=free_pages_for_plan,
                            now_ns=perf_counter_ns(),
                            preempted=preempted_snaps,
                            preempt_pending=tuple(preempt_pending_list),
                            page_size_tokens=self._page_size_tokens,
                        )
                    plan = self._scheduler.plan(snapshot, self._step_budget)
                    self._schedule_plans.append(plan)

                    self._emit_batched_event(
                        BK.SCHEDULER_STEP,
                        {
                            "step_id": plan.step_id,
                            "snapshot_version": plan.snapshot_version,
                            "policy": plan.policy,
                            "plan_digest": plan.plan_digest,
                            "budget_tokens_used": plan.budget_tokens_used,
                            "prefill_tokens_used": plan.prefill_tokens_used,
                        },
                    )
                    plan_record = {
                        "step_id": plan.step_id,
                        "snapshot_version": plan.snapshot_version,
                        "policy": plan.policy,
                        "prefill_mode": plan.prefill_mode,
                        "plan_digest": plan.plan_digest,
                        "budget_tokens_used": plan.budget_tokens_used,
                        "prefill_tokens_used": plan.prefill_tokens_used,
                        "active_sequences_planned": plan.active_sequences_planned,
                        "decisions": [d.to_dict() for d in plan.decisions],
                        "mixed_rows": [r.to_dict() for r in plan.mixed_rows],
                        "decode_reservation": (
                            None if plan.decode_reservation is None else plan.decode_reservation.to_dict()
                        ),
                        "chunk_policy": (
                            self._chunk_policy_dict if plan.chunk_policy is None else plan.chunk_policy.to_dict()
                        ),
                        "attention_plan_v2": None,
                        "rolled_back": False,
                        "rollback_reason": None,
                    }
                    self._schedule_records.append(plan_record)
                    if plan.decode_reservation is not None:
                        res_v1 = plan.decode_reservation
                        self._emit_batched_event(
                            BK.SCHEDULER_DECODE_BUDGET_RESERVED,
                            {
                                "step_id": plan.step_id,
                                "policy": res_v1.policy,
                                "reserved_request_ids": list(res_v1.reserved_request_ids),
                                "reserved_tokens": res_v1.reserved_tokens,
                                "deferred_request_ids": list(res_v1.deferred_request_ids),
                                "defer_reasons": [[rid, rsn] for rid, rsn in res_v1.defer_reasons],
                                "config_digest": self._chunk_policy_digest,
                            },
                        )
                    if plan.preemption_selection is not None:
                        sel = plan.preemption_selection
                        self._record_preemption_event(
                            "scheduler.preemption_considered",
                            {
                                "step_id": plan.step_id,
                                "policy_version": sel.policy_version,
                                "required_pages": sel.required_pages,
                                "estimated_reclaimed_pages": sel.estimated_reclaimed_pages,
                                "selected_request_ids": [i.request_id for i in sel.selected_intents],
                                "candidates": [c.to_dict() for c in sel.candidates],
                                "satisfied": sel.satisfied,
                                "reason": sel.reason,
                            },
                        )
                    for decision in plan.decisions:
                        if decision.selected:
                            if decision.group_kind is not None:
                                self._emit_batched_event(
                                    BK.SCHEDULER_REQUEST_SELECTED,
                                    {
                                        "step_id": plan.step_id,
                                        "request_id": decision.request_id,
                                        "group_kind": decision.group_kind,
                                        "reason": decision.reason,
                                        "compute_tokens": decision.compute_tokens,
                                    },
                                )
                        else:
                            self._emit_batched_event(
                                BK.SCHEDULER_REQUEST_DEFERRED,
                                {
                                    "step_id": plan.step_id,
                                    "request_id": decision.request_id,
                                    "reason": decision.reason,
                                },
                            )
                            if plan.prefill_mode == "chunked":
                                rt_def = (
                                    self._active_batch.get(decision.request_id)
                                    or self._preempted.get(decision.request_id)
                                    or self._waiting.get(decision.request_id)
                                )
                                cursor_now = rt_def.committed_context_tokens if rt_def is not None else 0
                                self._emit_batched_event(
                                    BK.SCHEDULER_CHUNK_DEFERRED,
                                    {
                                        "step_id": plan.step_id,
                                        "request_id": decision.request_id,
                                        "cursor_before": cursor_now,
                                        "cursor_after": cursor_now,
                                        "reason": decision.reason,
                                        "config_digest": self._chunk_policy_digest,
                                    },
                                )

                    # Execute planned prefix cache evictions before preemption/groups.
                    if self._prefix_index_mode == "radix" and plan.prefix_eviction_intents:
                        assert isinstance(self._prefix_index, RadixPrefixIndex) and self._paged_store is not None
                        expected_evict_ver = plan.prefix_eviction_intents[0].expected_index_version
                        for ev_item in plan.prefix_eviction_intents:
                            cur_snap = self._prefix_index.snapshot()
                            ext_snap = next(
                                (ext for ext in cur_snap.extents if ext.extent_id == ev_item.extent_id),
                                None,
                            )
                            if (
                                ext_snap is None
                                or cur_snap.index_version != expected_evict_ver
                                or ext_snap.ownership.cache_owner is None
                            ):
                                self._prefix_stale_aborts += 1
                                break
                            ev_intent = EvictionIntentV1(
                                extent_id=ext_snap.extent_id,
                                opaque_path_id=ext_snap.opaque_path_id,
                                expected_index_version=expected_evict_ver,
                                expected_cache_owner=ext_snap.ownership.cache_owner,
                                handles=ext_snap.handles,
                                lru_seq=ext_snap.lru_seq,
                                reason="LRU_LEAF_EVICTION",
                            )
                            ev_res = self._execute_evict_leaf(
                                ev_intent,
                                eviction_reason="lru_leaf_v1",
                                bump_snapshot_version=True,
                            )
                            if ev_res.evicted:
                                expected_evict_ver = ev_res.index_version_after
                            else:
                                break

                    # Execute planned preemption intents before launching decode/prefill/mixed groups.
                    if plan.preemption_intents:
                        any_preempted = False
                        for intent in plan.preemption_intents:
                            rt_victim = self._active_batch.get(intent.request_id)
                            if rt_victim is not None:
                                res_status = self._apply_preemption_intent(rt_victim, intent)
                                if res_status in {"PREEMPTED", "PREEMPT_PENDING"}:
                                    any_preempted = True
                        if any_preempted:
                            if plan.decode_group is None and plan.prefill_group is None and plan.mixed_group is None:
                                self._emit_batched_event(
                                    BK.SCHEDULER_PLAN_ROLLED_BACK,
                                    {
                                        "step_id": plan.step_id,
                                        "snapshot_version": plan.snapshot_version,
                                        "reason": "PREEMPTION_DEFERRED",
                                    },
                                )
                                plan_record["rolled_back"] = True
                                plan_record["rollback_reason"] = "PREEMPTION_DEFERRED"
                                plan_record["mixed_rows"] = []
                                old_step_pre = self._step_id
                                if self._r1_observer is not None:
                                    self._r1_observer.on_plan_rolled_back(plan.step_id)
                                self._step_id += 1
                                if self._r1_observer is not None:
                                    self._r1_observer.on_step_committed(old_step_pre)
                                continue
                            if any(
                                rid not in self._active_batch or self._active_batch[rid].phase == "PREEMPT_PENDING"
                                for grp in (plan.decode_group, plan.prefill_group, plan.mixed_group)
                                if grp is not None
                                for rid in grp.request_ids
                            ):
                                self._emit_batched_event(
                                    BK.SCHEDULER_PLAN_ROLLED_BACK,
                                    {
                                        "step_id": plan.step_id,
                                        "snapshot_version": plan.snapshot_version,
                                        "reason": "PREEMPTION_DEFERRED",
                                    },
                                )
                                plan_record["rolled_back"] = True
                                plan_record["rollback_reason"] = "PREEMPTION_DEFERRED"
                                plan_record["mixed_rows"] = []
                                old_step_pre = self._step_id
                                if self._r1_observer is not None:
                                    self._r1_observer.on_plan_rolled_back(plan.step_id)
                                self._step_id += 1
                                if self._r1_observer is not None:
                                    self._r1_observer.on_step_committed(old_step_pre)
                                continue

                    if plan.decode_group is None and plan.prefill_group is None and plan.mixed_group is None:
                        # Guard against uncompletable deadlock when no request can make progress.
                        waiting_on_fence = any(
                            rt.phase in {"PREEMPT_PENDING", "CANCEL_PENDING"} or rt.outcome is not None
                            for rt in self._active_batch.values()
                        )
                        if (
                            self._paged_store is not None
                            and not stepped_this_cycle
                            and not waiting_on_fence
                        ):
                            assert self._page_size_tokens is not None and self._max_kv_pages is not None
                            needing_page: list[_BatchedRequestRuntime] = []
                            for rt in self._active_batch.values():
                                if rt.outcome is not None or rt.base_next_logits is not None or rt.phase in {"PREEMPT_PENDING", "CANCEL_PENDING"}:
                                    continue
                                if rt.phase in {"DECODING", "ACTIVE"} and not rt.is_recomputing:
                                    if (rt.kv_valid_tokens % self._page_size_tokens) == 0:
                                        needing_page.append(rt)
                                elif rt.phase in {"PREFILLING", "RECOMPUTING"} or rt.is_recomputing:
                                    target_len = (len(rt.input_ids) + len(rt.output)) if rt.is_recomputing else len(rt.input_ids)
                                    if rt.committed_context_tokens < target_len and (rt.committed_context_tokens % self._page_size_tokens) == 0:
                                        needing_page.append(rt)
                            if needing_page and (
                                self._paged_store.allocator.free_pages == 0
                                or len(needing_page) > self._paged_store.allocator.free_pages
                            ):
                                victim = sorted(
                                    needing_page,
                                    key=lambda item: (-item.enqueue_seq_no, item.request.request_id),
                                )[0]
                                self._active_batch.pop(victim.request.request_id, None)
                                victim.outcome = "FAILED"
                                victim.error_code = ErrorCode.RESOURCE_EXHAUSTED.value
                                self._decided_batched(victim)
                                self._snapshot_version += 1
                                if self._r1_observer is not None:
                                    self._r1_observer.begin_terminal_release(victim, "active")
                                    self._r1_observer.on_resource_exhausted(
                                        victim.request.request_id, ErrorCode.RESOURCE_EXHAUSTED.value
                                    )
                                self._release_batched_slot(victim)
                                self._finalize_batched_runtime(victim)
                                old_step_dead = self._step_id
                                self._step_id += 1
                                if self._r1_observer is not None:
                                    self._r1_observer.on_step_committed(old_step_dead)
                                self._refresh_admission_watermarks()
                                continue
                            if not self._active_batch:
                                oversized_preempted = [
                                    rt
                                    for rt in self._preempted.values()
                                    if rt.outcome is None
                                    and math.ceil((len(rt.input_ids) + len(rt.output)) / self._page_size_tokens)
                                    > self._max_kv_pages
                                ]
                                if oversized_preempted:
                                    self._snapshot_version += 1
                                    for rt in oversized_preempted:
                                        self._preempted.pop(rt.request.request_id, None)
                                        rt.outcome = "FAILED"
                                        rt.error_code = ErrorCode.RESOURCE_EXHAUSTED.value
                                        self._decided_batched(rt)
                                        if self._r1_observer is not None:
                                            self._r1_observer.begin_terminal_release(rt, "preempted")
                                            self._r1_observer.on_resource_exhausted(
                                                rt.request.request_id, ErrorCode.RESOURCE_EXHAUSTED.value
                                            )
                                        self._release_batched_slot(rt)
                                        self._finalize_batched_runtime(rt)
                                    old_step_ov = self._step_id
                                    self._step_id += 1
                                    if self._r1_observer is not None:
                                        self._r1_observer.on_step_committed(old_step_ov)
                                    self._refresh_admission_watermarks()
                                    continue
                        waiting_increments: dict[str, int] = {}
                        for rt in self._waiting.values():
                            rt.waiting_steps += 1
                            waiting_increments[rt.request.request_id] = 1
                        for rt in self._preempted.values():
                            rt.waiting_steps += 1
                            waiting_increments[rt.request.request_id] = 1
                        for rid, rt in self._active_batch.items():
                            if (
                                rt.outcome is None
                                and rt.phase != "PREEMPT_PENDING"
                                and (rt.phase in {"PREFILLING", "RECOMPUTING"} or rt.is_recomputing)
                                and rid not in stepped_this_cycle
                            ):
                                rt.waiting_steps += 1
                                waiting_increments[rid] = 1
                        if waiting_on_fence or (
                            self._paged_store is not None and self._paged_store.allocator.pending_free_pages > 0
                        ):
                            self._wakeup_cond.wait(timeout=0.01)
                        if self._r1_observer is not None and waiting_increments:
                            self._r1_observer.on_waiting_steps_advanced(waiting_increments)
                        old_step_idle = self._step_id
                        self._step_id += 1
                        if self._r1_observer is not None:
                            self._r1_observer.on_step_committed(old_step_idle)
                        continue

                    # 4. Prepare homogeneous/mixed groups & atomically acquire KV slots/tables for prefill/recompute.
                    if self._paged_store is not None and plan.decode_group is not None:
                        assert self._page_size_tokens is not None
                        needing_page = [
                            self._active_batch[rid]
                            for rid in plan.decode_group.request_ids
                            if (self._active_batch[rid].kv_valid_tokens % self._page_size_tokens) == 0
                        ]
                        if len(needing_page) > self._paged_store.allocator.free_pages:
                            excess = len(needing_page) - self._paged_store.allocator.free_pages
                            self._snapshot_version += 1
                            for rt in sorted(needing_page, key=lambda item: (-item.enqueue_seq_no, item.request.request_id))[:excess]:
                                self._active_batch.pop(rt.request.request_id, None)
                                rt.outcome = "FAILED"
                                rt.error_code = ErrorCode.RESOURCE_EXHAUSTED.value
                                self._decided_batched(rt)
                                if self._r1_observer is not None:
                                    self._r1_observer.begin_terminal_release(rt, "active")
                                    self._r1_observer.on_resource_exhausted(
                                        rt.request.request_id, ErrorCode.RESOURCE_EXHAUSTED.value
                                    )
                                self._release_batched_slot(rt)
                                self._finalize_batched_runtime(rt)
                            old_step_dec = self._step_id
                            self._step_id += 1
                            if self._r1_observer is not None:
                                self._r1_observer.on_step_committed(old_step_dec)
                            self._refresh_admission_watermarks()
                            continue

                    decode_prev_counts: dict[str, int] = {}
                    prefill_prev_counts: dict[str, int] = {}
                    mixed_prev_counts: dict[str, int] = {}
                    activated_requests_r1: dict[str, str] = {}
                    decode_r1_recorded = False
                    try:
                        if plan.decode_group is not None:
                            if self._r1_observer is not None and self._paged_store is not None:
                                decode_prev_counts = {
                                    rid: len(self._paged_store.table_for(rid).pages)
                                    for rid in plan.decode_group.request_ids
                                    if rid in self._paged_store._tables
                                }
                            decode_decision: OptimizationDecision | None = None
                            if self._graph_executor is not None:
                                decode_decision, _db, _dp = self._graph_executor.evaluate_step(
                                    group_kind="decode",
                                    batch_size=len(plan.decode_group.request_ids),
                                    token_count=plan.decode_group.total_compute_tokens,
                                )
                                self._emit_optimization_decision(step_id=plan.step_id, decision=decode_decision)
                            decode_contexts = [
                                (*self._active_batch[rid].input_ids, *self._active_batch[rid].output)
                                for rid in plan.decode_group.request_ids
                            ]
                            decode_prepared = self._batched_executor.prepare_group(
                                group_id=plan.decode_group.group_id,
                                kind="decode",
                                request_ids=plan.decode_group.request_ids,
                                contexts=decode_contexts,
                                snapshot_version=plan.snapshot_version,
                            )
                            decode_prepared.execution_decision = decode_decision
                            self._emit_batched_event(
                                BK.SCHEDULER_BATCH_FORMED,
                                {
                                    "step_id": plan.step_id,
                                    "group_id": plan.decode_group.group_id,
                                    "group_kind": "decode",
                                    "request_ids": list(plan.decode_group.request_ids),
                                    "total_compute_tokens": plan.decode_group.total_compute_tokens,
                                },
                            )
                            if (
                                self._r1_observer is not None
                                and decode_prepared is not None
                                and plan.prefill_group is None
                                and plan.mixed_group is None
                            ):
                                has_new_decode = any(
                                    int(getattr(lease, "newly_allocated_pages", 0)) > 0
                                    for lease in decode_prepared.leases
                                )
                                self._r1_observer.on_batch_planned(
                                    plan,
                                    activated_requests={},
                                    check_live=not has_new_decode,
                                )
                                self._r1_observer.on_pages_allocated_for_group(
                                    decode_prepared,
                                    decode_prev_counts,
                                    check_live=True,
                                )
                                decode_r1_recorded = True

                        if plan.prefill_group is not None:
                            if self._paged_store is not None:
                                assert self._page_size_tokens is not None
                                for rid in plan.prefill_group.request_ids:
                                    if rid in self._preempted:
                                        rt = self._preempted[rid]
                                        if not rt.paged_registered:
                                            self._paged_store.register_request(rid)
                                            rt.paged_registered = True
                                        if rt.slot_id is None:
                                            rt.slot_id = rt.enqueue_seq_no
                                        rt.is_recomputing = True
                                        newly_recomputing_ids.add(rid)
                                        newly_acquired_prefill.append(rt)
                                    else:
                                        rt = self._waiting[rid]
                                        self._paged_store.register_request(rid)
                                        rt.paged_registered = True
                                        rt.slot_id = rt.enqueue_seq_no
                                        rt.is_recomputing = False
                                        newly_acquired_prefill.append(rt)
                                for rt in newly_acquired_prefill:
                                    rid = rt.request.request_id
                                    if rid in newly_recomputing_ids:
                                        self._preempted.pop(rid)
                                        self._phase_batched(rt, "RECOMPUTING")
                                    else:
                                        self._waiting.pop(rid)
                                        self._phase_batched(rt, "PREFILLING")
                                    rt.waiting_steps = 0
                                    self._active_batch[rid] = rt
                                    ctx_len = len(rt.input_ids) + len(rt.output)
                                    alloc_bytes = (
                                        math.ceil(ctx_len / self._page_size_tokens)
                                        * self._paged_store.layout.bytes_per_page
                                    )
                                    self._emit_batched_event(
                                        BK.KV_SLOT_ACQUIRED,
                                        {
                                            "request_id": rid,
                                            "slot_id": rt.slot_id if rt.slot_id is not None else rt.enqueue_seq_no,
                                            "capacity_tokens": self.capacity,
                                            "allocated_bytes": alloc_bytes,
                                        },
                                        telemetry=rt.request.telemetry,
                                    )
                                    if rt.is_recomputing:
                                        self._record_preemption_event(
                                            "request.resume_started",
                                            {
                                                "request_id": rid,
                                                "request_generation": rt.request_generation,
                                                "logical_history_token_count": ctx_len,
                                                "recomputed_tokens": ctx_len,
                                                "next_output_position": rt.sampling.next_output_position,
                                                "rng_draws_consumed": rt.sampling.rng_draws_consumed,
                                            },
                                        )
                            else:
                                assert self._slot_pool is not None
                                for rid in plan.prefill_group.request_ids:
                                    rt = self._waiting[rid]
                                    slot = self._slot_pool.acquire(rid)
                                    rt.slot_id = slot.slot_id
                                    rt.is_recomputing = False
                                    newly_acquired_prefill.append(rt)
                                for rt in newly_acquired_prefill:
                                    self._waiting.pop(rt.request.request_id)
                                    self._phase_batched(rt, "PREFILLING")
                                    rt.waiting_steps = 0
                                    self._active_batch[rt.request.request_id] = rt
                                    if rt.session is not None or rt.request.telemetry in {"request", "ops"}:
                                        self._emit_batched_for_request(
                                            rt,
                                            K.KV_ALLOCATION_COMMITTED,
                                            {
                                                "allocation_id": f"kv-{rt.slot_id}",
                                                "capacity_tokens": self.capacity,
                                                "allocated_bytes": self._slot_pool.layout.reserved_bytes,
                                            },
                                        )
                                    rt.allocation_announced = True
                                    self._emit_batched_event(
                                        BK.KV_SLOT_ACQUIRED,
                                        {
                                            "request_id": rt.request.request_id,
                                            "slot_id": rt.slot_id,
                                            "capacity_tokens": self.capacity,
                                            "allocated_bytes": self._slot_pool.layout.reserved_bytes,
                                        },
                                        telemetry=rt.request.telemetry,
                                    )
                            for rt in newly_acquired_prefill:
                                rid = rt.request.request_id
                                activated_requests_r1[rid] = rt.phase
                            if self._r1_observer is not None:
                                has_new_decode = decode_prepared is not None and any(
                                    int(getattr(lease, "newly_allocated_pages", 0)) > 0
                                    for lease in decode_prepared.leases
                                )
                                self._r1_observer.on_batch_planned(
                                    plan,
                                    activated_requests=activated_requests_r1,
                                    check_live=not has_new_decode,
                                )
                                if decode_prepared is not None:
                                    self._r1_observer.on_pages_allocated_for_group(
                                        decode_prepared,
                                        decode_prev_counts,
                                        check_live=True,
                                    )
                                    decode_r1_recorded = True
                            prefill_contexts = [
                                (*self._active_batch[rid].input_ids, *self._active_batch[rid].output)
                                if self._active_batch[rid].is_recomputing
                                else self._active_batch[rid].input_ids
                                for rid in plan.prefill_group.request_ids
                            ]
                            if self._r1_observer is not None and self._paged_store is not None:
                                prefill_prev_counts = {
                                    rid: len(self._paged_store.table_for(rid).pages)
                                    for rid in plan.prefill_group.request_ids
                                    if rid in self._paged_store._tables
                                }
                            prefill_decision: OptimizationDecision | None = None
                            if self._graph_executor is not None:
                                prefill_decision, _pb, _pp = self._graph_executor.evaluate_step(
                                    group_kind="full_prefill",
                                    batch_size=len(plan.prefill_group.request_ids),
                                    token_count=plan.prefill_group.total_compute_tokens,
                                )
                                self._emit_optimization_decision(step_id=plan.step_id, decision=prefill_decision)
                            prefill_prepared = self._batched_executor.prepare_group(
                                group_id=plan.prefill_group.group_id,
                                kind="full_prefill",
                                request_ids=plan.prefill_group.request_ids,
                                contexts=prefill_contexts,
                                snapshot_version=plan.snapshot_version,
                            )
                            prefill_prepared.execution_decision = prefill_decision
                            self._emit_batched_event(
                                BK.SCHEDULER_BATCH_FORMED,
                                {
                                    "step_id": plan.step_id,
                                    "group_id": plan.prefill_group.group_id,
                                    "group_kind": "full_prefill",
                                    "request_ids": list(plan.prefill_group.request_ids),
                                    "total_compute_tokens": plan.prefill_group.total_compute_tokens,
                                },
                            )
                            if self._r1_observer is not None and prefill_prepared is not None:
                                self._r1_observer.on_pages_allocated_for_group(prefill_prepared, prefill_prev_counts)

                        if plan.mixed_group is not None:
                            assert self._paged_store is not None and self._page_size_tokens is not None
                            stale_acquire_reason: str | None = None
                            for row in plan.mixed_rows:
                                rid = row.request_id
                                if row.row_type == "decode":
                                    continue
                                is_preempt_resume = rid in self._preempted
                                rt_cand = self._preempted.get(rid) if is_preempt_resume else self._waiting.get(rid)
                                if rt_cand is None:
                                    continue
                                if rt_cand.active_reusable_prefix_tokens > 0:
                                    assert self._prefix_index_mode == "radix"
                                    assert isinstance(self._prefix_index, RadixPrefixIndex)
                                    assert rt_cand.prefix_key is not None
                                    if self._prefix_drain_latched:
                                        stale_acquire_reason = "PREFIX_CACHE_DRAINING"
                                        rt_cand.lookup_invalidation_seq += 1
                                        break
                                    reusable_pages = rt_cand.active_reusable_prefix_tokens // self._page_size_tokens
                                    full_toks = (
                                        (*rt_cand.input_ids, *rt_cand.output)
                                        if is_preempt_resume
                                        else rt_cand.input_ids
                                    )
                                    acq_key = PrefixKeyV1(
                                        pool_identity_digest=rt_cand.prefix_key.pool_identity_digest,
                                        tokenizer_revision=rt_cand.prefix_key.tokenizer_revision,
                                        input_template_digest=rt_cand.prefix_key.input_template_digest,
                                        namespace=rt_cand.prefix_key.namespace,
                                        token_ids=full_toks,
                                        namespace_salt=rt_cand.prefix_key.namespace_salt,
                                        schema_version=rt_cand.prefix_key.schema_version,
                                    )
                                    lease_id = f"lease-{rid}-g{rt_cand.request_generation}-s{self._step_id}"
                                    ok, prefix_handles, acquired_extents, ver_after, acq_reason = (
                                        self._prefix_index.acquire(
                                            acq_key,
                                            rid,
                                            lease_id,
                                            rt_cand.matched_index_version,
                                            rt_cand.matched_extent_ids,
                                            self._paged_store,
                                            reusable_pages=reusable_pages,
                                        )
                                    )
                                    if not ok:
                                        self._prefix_stale_aborts += 1
                                        rt_cand.lookup_invalidation_seq += 1
                                        stale_acquire_reason = acq_reason
                                        break
                                    if not rt_cand.paged_registered:
                                        table = self._paged_store.register_request(rid)
                                        rt_cand.paged_registered = True
                                    else:
                                        table = self._paged_store.table_for(rid)
                                    self._paged_store.attach_cached_prefix_pages(
                                        table,
                                        prefix_handles,
                                        full_toks[: rt_cand.active_reusable_prefix_tokens],
                                        lease_id,
                                    )
                                    rt_cand.request_lease_id = lease_id
                                    rt_cand.acquired_handles = prefix_handles
                                    rt_cand.acquired_extent_ids = acquired_extents
                                    rt_cand.kv_valid_tokens = rt_cand.active_reusable_prefix_tokens
                                    rt_cand.committed_context_tokens = rt_cand.active_reusable_prefix_tokens
                                    if self._r1_observer is not None:
                                        self._r1_observer.on_prefix_lease_acquired(
                                            rt_cand,
                                            lease_id=lease_id,
                                            acquired_extents=acquired_extents,
                                            prefix_handles=prefix_handles,
                                            ver_after=ver_after,
                                        )
                                    tx_id = self._next_tx_id("tx-acq")
                                    handles_by_ext: dict[str, list[PageHandleV1]] = {}
                                    for h in prefix_handles:
                                        c_owner = self._paged_store.allocator._records[h.page_id].cache_owner
                                        ext_id = c_owner.removeprefix("extent:") if c_owner is not None else "unknown"
                                        handles_by_ext.setdefault(ext_id, []).append(h)
                                    for ext_id, ext_hs in handles_by_ext.items():
                                        own_after = self._extent_ownership(ext_hs)
                                        own_before = {
                                            **own_after,
                                            "request_lease_count": max(0, own_after["request_lease_count"] - 1),
                                        }
                                        self._emit_batched_event(
                                            BK.KV_REQUEST_LEASE_ACQUIRED,
                                            {
                                                "transaction_id": tx_id,
                                                "request_id": rid,
                                                "request_lease_id": lease_id,
                                                "extent_id": ext_id,
                                                "expected_index_version": rt_cand.matched_index_version,
                                                "actual_index_version": ver_after,
                                                "handles": [h.to_dict() for h in ext_hs],
                                                "ownership_before": own_before,
                                                "ownership_after": own_after,
                                            },
                                            telemetry=rt_cand.request.telemetry,
                                        )
                                else:
                                    if not rt_cand.paged_registered:
                                        self._paged_store.register_request(rid)
                                        rt_cand.paged_registered = True
                                    rt_cand.kv_valid_tokens = 0
                                    rt_cand.committed_context_tokens = 0

                                if is_preempt_resume:
                                    self._preempted.pop(rid)
                                    if rt_cand.slot_id is None:
                                        rt_cand.slot_id = rt_cand.enqueue_seq_no
                                    rt_cand.is_recomputing = True
                                    rt_cand.waiting_steps = 0
                                    newly_recomputing_ids.add(rid)
                                    newly_acquired_prefill.append(rt_cand)
                                    self._phase_batched(rt_cand, "RECOMPUTING")
                                    self._active_batch[rid] = rt_cand
                                    activated_requests_r1[rid] = rt_cand.phase
                                    ctx_len = len(rt_cand.input_ids) + len(rt_cand.output)
                                    alloc_bytes = (
                                        max(0, math.ceil(ctx_len / self._page_size_tokens) - (rt_cand.active_reusable_prefix_tokens // self._page_size_tokens))
                                        * self._paged_store.layout.bytes_per_page
                                    )
                                    self._emit_batched_event(
                                        BK.KV_SLOT_ACQUIRED,
                                        {
                                            "request_id": rid,
                                            "slot_id": rt_cand.slot_id,
                                            "capacity_tokens": self.capacity,
                                            "allocated_bytes": alloc_bytes,
                                        },
                                        telemetry=rt_cand.request.telemetry,
                                    )
                                    self._record_preemption_event(
                                        "request.resume_started",
                                        {
                                            "request_id": rid,
                                            "request_generation": rt_cand.request_generation,
                                            "logical_history_token_count": ctx_len,
                                            "recomputed_tokens": ctx_len - rt_cand.active_reusable_prefix_tokens,
                                            "next_output_position": rt_cand.sampling.next_output_position,
                                            "rng_draws_consumed": rt_cand.sampling.rng_draws_consumed,
                                        },
                                    )
                                else:
                                    self._waiting.pop(rid)
                                    rt_cand.slot_id = rt_cand.enqueue_seq_no
                                    rt_cand.is_recomputing = False
                                    rt_cand.waiting_steps = 0
                                    newly_acquired_prefill.append(rt_cand)
                                    self._phase_batched(rt_cand, "PREFILLING")
                                    self._active_batch[rid] = rt_cand
                                    activated_requests_r1[rid] = rt_cand.phase
                                    alloc_bytes = (
                                        max(0, math.ceil(len(rt_cand.input_ids) / self._page_size_tokens) - (rt_cand.active_reusable_prefix_tokens // self._page_size_tokens))
                                        * self._paged_store.layout.bytes_per_page
                                    )
                                    self._emit_batched_event(
                                        BK.KV_SLOT_ACQUIRED,
                                        {
                                            "request_id": rid,
                                            "slot_id": rt_cand.slot_id,
                                            "capacity_tokens": self.capacity,
                                            "allocated_bytes": alloc_bytes,
                                        },
                                        telemetry=rt_cand.request.telemetry,
                                    )

                            if stale_acquire_reason is not None:
                                if self._r1_observer is not None and activated_requests_r1:
                                    has_new_decode = decode_prepared is not None and any(
                                        int(getattr(lease, "newly_allocated_pages", 0)) > 0
                                        for lease in decode_prepared.leases
                                    )
                                    self._r1_observer.on_batch_planned(
                                        plan,
                                        activated_requests=activated_requests_r1,
                                        check_live=not has_new_decode,
                                    )
                                    if decode_prepared is not None and not decode_r1_recorded:
                                        self._r1_observer.on_pages_allocated_for_group(
                                            decode_prepared,
                                            decode_prev_counts,
                                            check_live=True,
                                        )
                                        decode_r1_recorded = True
                                if decode_prepared is not None:
                                    if decode_r1_recorded:
                                        self._rollback_prepared_r1(decode_prepared)
                                    else:
                                        self._batched_executor.rollback_prepared(decode_prepared)
                                if prefill_prepared is not None:
                                    self._rollback_prepared_r1(prefill_prepared)
                                waiting_rb: list[str] = []
                                recomputing_rb: list[str] = []
                                for rt_acq in newly_acquired_prefill:
                                    acq_rid = rt_acq.request.request_id
                                    self._active_batch.pop(acq_rid, None)
                                    self._release_batched_slot(rt_acq, emit_r1=False)
                                    rt_acq.kv_valid_tokens = 0
                                    rt_acq.committed_context_tokens = 0
                                    rt_acq.active_matched_prefix_tokens = 0
                                    rt_acq.active_reusable_prefix_tokens = 0
                                    rt_acq.active_forced_recompute_tokens = 0
                                    rt_acq.active_locally_computed_tokens = 0
                                    rt_acq.lookup_invalidation_seq += 1
                                    if acq_rid in newly_recomputing_ids:
                                        rt_acq.phase = "PREEMPTED"
                                        rt_acq.is_recomputing = False
                                        self._preempted[acq_rid] = rt_acq
                                        recomputing_rb.append(acq_rid)
                                    else:
                                        rt_acq.phase = "WAITING"
                                        self._waiting[acq_rid] = rt_acq
                                        waiting_rb.append(acq_rid)
                                if newly_acquired_prefill:
                                    self._waiting = dict(
                                        sorted(self._waiting.items(), key=lambda kv: (kv[1].enqueue_seq_no, kv[0]))
                                    )
                                    self._preempted = dict(
                                        sorted(self._preempted.items(), key=lambda kv: (kv[1].enqueue_seq_no, kv[0]))
                                    )
                                if plan_record is not None:
                                    plan_record["rolled_back"] = True
                                    plan_record["rollback_reason"] = stale_acquire_reason
                                    plan_record["mixed_rows"] = []
                                self._emit_batched_event(
                                    BK.SCHEDULER_PLAN_ROLLED_BACK,
                                    {
                                        "step_id": plan.step_id,
                                        "snapshot_version": plan.snapshot_version,
                                        "reason": stale_acquire_reason,
                                    },
                                )
                                old_step_sa = self._step_id
                                self._snapshot_version += 1
                                if self._r1_observer is not None:
                                    self._r1_observer.on_plan_rolled_back(
                                        plan.step_id,
                                        check_live=not bool(waiting_rb or recomputing_rb),
                                    )
                                    if waiting_rb or recomputing_rb:
                                        self._r1_observer.on_stale_plan_rollback_requeued(
                                            waiting_ids=waiting_rb,
                                            recomputing_ids=recomputing_rb,
                                        )
                                self._step_id += 1
                                if self._r1_observer is not None:
                                    self._r1_observer.on_step_committed(old_step_sa)
                                continue

                            if self._r1_observer is not None:
                                has_new_decode = decode_prepared is not None and any(
                                    int(getattr(lease, "newly_allocated_pages", 0)) > 0
                                    for lease in decode_prepared.leases
                                )
                                self._r1_observer.on_batch_planned(
                                    plan,
                                    activated_requests=activated_requests_r1,
                                    check_live=not has_new_decode,
                                )
                                if decode_prepared is not None and not decode_r1_recorded:
                                    self._r1_observer.on_pages_allocated_for_group(
                                        decode_prepared,
                                        decode_prev_counts,
                                        check_live=True,
                                    )
                                    decode_r1_recorded = True
                                mixed_prev_counts = {
                                    rid: len(self._paged_store.table_for(rid).pages)
                                    for rid in plan.mixed_group.request_ids
                                    if rid in self._paged_store._tables
                                }

                            exec_chunk_specs = tuple(
                                ChunkRangeSpec(
                                    request_id=row.request_id,
                                    row_type=row.row_type,
                                    start_token=row.start_token,
                                    query_len=row.query_len,
                                    end_token=row.end_token,
                                    total_prefill_tokens=row.total_prefill_tokens,
                                    is_final_chunk=row.is_final_chunk,
                                    is_recompute=row.is_recompute,
                                    expected_request_generation=row.expected_request_generation,
                                    expected_table_version=self._paged_store.table_for(row.request_id).table_version,
                                )
                                for row in plan.mixed_rows
                            )
                            token_slices = [
                                (*self._active_batch[row.request_id].input_ids, *self._active_batch[row.request_id].output)[
                                    row.start_token:row.end_token
                                ]
                                for row in exec_chunk_specs
                            ]
                            mixed_decision, padding_tokens = self._batched_executor.plan_mixed_dispatch(
                                batch_size=len(exec_chunk_specs),
                                total_valid_tokens=plan.mixed_group.total_compute_tokens,
                            )
                            if mixed_decision is not None:
                                self._emit_optimization_decision(step_id=plan.step_id, decision=mixed_decision)
                            mixed_prepared = self._batched_executor.prepare_mixed_group(
                                group_id=plan.mixed_group.group_id,
                                chunk_specs=exec_chunk_specs,
                                token_slices=token_slices,
                                snapshot_version=plan.snapshot_version,
                                padding_tokens=padding_tokens,
                                execution_decision=mixed_decision,
                            )
                            if self._r1_observer is not None and mixed_prepared is not None:
                                self._r1_observer.on_pages_allocated_for_group(mixed_prepared, mixed_prev_counts)
                            self._emit_batched_event(
                                BK.SCHEDULER_BATCH_FORMED,
                                {
                                    "step_id": plan.step_id,
                                    "group_id": plan.mixed_group.group_id,
                                    "group_kind": "mixed",
                                    "request_ids": list(plan.mixed_group.request_ids),
                                    "total_compute_tokens": plan.mixed_group.total_compute_tokens,
                                },
                            )
                            assert mixed_prepared.attention_plan_v2 is not None
                            attn_meta = mixed_prepared.attention_plan_v2.to_metadata_dict()
                            if plan_record is not None:
                                plan_record["attention_plan_v2"] = attn_meta
                            self._emit_batched_event(
                                BK.ATTENTION_PLAN_V2_BUILT,
                                {
                                    "step_id": plan.step_id,
                                    "group_id": plan.mixed_group.group_id,
                                    "plan_digest": plan.plan_digest,
                                    **attn_meta,
                                },
                            )
                            dec_by_id = {d.request_id: d.reason for d in plan.decisions}
                            for row in plan.mixed_rows:
                                if row.row_type in {"prefill", "recompute"}:
                                    self._emit_batched_event(
                                        BK.SCHEDULER_PREFILL_CHUNK_PLANNED,
                                        {
                                            "step_id": plan.step_id,
                                            "request_id": row.request_id,
                                            "row_type": row.row_type,
                                            "start_token": row.start_token,
                                            "end_token": row.end_token,
                                            "cursor_before": row.start_token,
                                            "cursor_after": row.end_token,
                                            "planned_tokens": row.query_len,
                                            "is_final_chunk": row.is_final_chunk,
                                            "reason": dec_by_id.get(row.request_id, "SELECTED_PREFILL_CHUNK"),
                                            "config_digest": self._chunk_policy_digest,
                                            "plan_digest": plan.plan_digest,
                                        },
                                    )
                            chunks_planned_emitted = True

                        # Increment waiting_steps on remaining deferred waiting, preempted, and active prefill/recompute requests
                        step4_increments: dict[str, int] = {}
                        for rt in self._waiting.values():
                            rt.waiting_steps += 1
                            step4_increments[rt.request.request_id] = 1
                        for rt in self._preempted.values():
                            rt.waiting_steps += 1
                            step4_increments[rt.request.request_id] = 1
                        planned_prefill_ids: set[str] = set()
                        if plan.prefill_group is not None:
                            planned_prefill_ids.update(plan.prefill_group.request_ids)
                        if plan.mixed_group is not None:
                            for row in plan.mixed_rows:
                                if row.row_type in {"prefill", "recompute"}:
                                    planned_prefill_ids.add(row.request_id)
                        for rid, rt in self._active_batch.items():
                            if (
                                rt.outcome is None
                                and rt.phase != "PREEMPT_PENDING"
                                and (rt.phase in {"PREFILLING", "RECOMPUTING"} or rt.is_recomputing)
                                and rid not in planned_prefill_ids
                                and rid not in stepped_this_cycle
                            ):
                                rt.waiting_steps += 1
                                step4_increments[rid] = 1
                        if self._r1_observer is not None and step4_increments:
                            self._r1_observer.on_waiting_steps_advanced(step4_increments)

                        prepared_version = self._snapshot_version
                    except Exception as exc:
                        err = _error(exc)
                        if decode_prepared is not None:
                            if decode_r1_recorded:
                                self._rollback_prepared_r1(decode_prepared)
                            else:
                                self._batched_executor.rollback_prepared(decode_prepared)
                        if prefill_prepared is not None:
                            self._rollback_prepared_r1(prefill_prepared)
                        if mixed_prepared is not None:
                            self._rollback_prepared_r1(mixed_prepared)
                        if chunks_planned_emitted:
                            for row in plan.mixed_rows:
                                if row.row_type in {"prefill", "recompute"}:
                                    rt_row = self._active_batch.get(row.request_id)
                                    cur = rt_row.committed_context_tokens if rt_row is not None else row.start_token
                                    self._emit_batched_event(
                                        BK.SCHEDULER_CHUNK_ABORTED,
                                        {
                                            "step_id": plan.step_id,
                                            "request_id": row.request_id,
                                            "row_type": row.row_type,
                                            "start_token": row.start_token,
                                            "end_token": row.end_token,
                                            "cursor_before": cur,
                                            "cursor_after": cur,
                                            "aborted_tokens": row.query_len,
                                            "reason": err.code.value,
                                            "config_digest": self._chunk_policy_digest,
                                            "plan_digest": plan.plan_digest,
                                        },
                                    )
                                    if self._r1_observer is not None:
                                        self._r1_observer.on_chunk_aborted(
                                            request_id=row.request_id,
                                            row_type=row.row_type,
                                            start_token=row.start_token,
                                            end_token=row.end_token,
                                            aborted_tokens=row.query_len,
                                            reason=err.code.value,
                                        )
                        if plan_record is not None:
                            plan_record["rolled_back"] = True
                            plan_record["rollback_reason"] = err.code.value
                            if not chunks_planned_emitted:
                                plan_record["mixed_rows"] = []
                        self._emit_batched_event(
                            BK.SCHEDULER_PLAN_ROLLED_BACK,
                            {
                                "step_id": plan.step_id,
                                "snapshot_version": plan.snapshot_version,
                                "reason": err.code.value,
                            },
                        )
                        self._snapshot_version += 1
                        if self._r1_observer is not None:
                            if self._r1_observer._current_step_batch is None and activated_requests_r1:
                                self._r1_observer.on_batch_planned(plan, activated_requests=activated_requests_r1)
                            self._r1_observer.on_plan_rolled_back(plan.step_id)
                        for rt in newly_acquired_prefill:
                            self._active_batch.pop(rt.request.request_id, None)
                            rt.outcome = "FAILED"
                            rt.error_code = err.code.value
                            self._decided_batched(rt)
                            if self._r1_observer is not None:
                                self._r1_observer.begin_terminal_release(rt, "active")
                                self._r1_observer.on_terminal_decided(rt)
                            self._release_batched_slot(rt)
                            self._finalize_batched_runtime(rt)
                        old_step_exc = self._step_id
                        self._step_id += 1
                        if self._r1_observer is not None:
                            self._r1_observer.on_step_committed(old_step_exc)
                        self._refresh_admission_watermarks()
                        continue

                # Allow optional test inspection hook outside lock before launch validation.
                assert plan is not None
                self._before_batch_launch(plan)

                # 5. Stale snapshot / cancellation validation right before launching.
                with self._state_lock:
                    stale = (self._snapshot_version != prepared_version) or any(
                        rid not in self._active_batch or self._active_batch[rid].outcome is not None
                        for grp in (decode_prepared, prefill_prepared, mixed_prepared)
                        if grp is not None
                        for rid in grp.request_ids
                    )
                    if stale:
                        if decode_prepared is not None:
                            self._rollback_prepared_r1(decode_prepared)
                        if prefill_prepared is not None:
                            self._rollback_prepared_r1(prefill_prepared)
                        if mixed_prepared is not None:
                            self._rollback_prepared_r1(mixed_prepared)
                        if chunks_planned_emitted:
                            for row in plan.mixed_rows:
                                if row.row_type in {"prefill", "recompute"}:
                                    rt_row = self._active_batch.get(row.request_id)
                                    cur = rt_row.committed_context_tokens if rt_row is not None else row.start_token
                                    self._emit_batched_event(
                                        BK.SCHEDULER_CHUNK_ABORTED,
                                        {
                                            "step_id": plan.step_id,
                                            "request_id": row.request_id,
                                            "row_type": row.row_type,
                                            "start_token": row.start_token,
                                            "end_token": row.end_token,
                                            "cursor_before": cur,
                                            "cursor_after": cur,
                                            "aborted_tokens": row.query_len,
                                            "reason": "STALE_SNAPSHOT_OR_CANCELLED",
                                            "config_digest": self._chunk_policy_digest,
                                            "plan_digest": plan.plan_digest,
                                        },
                                    )
                                    if self._r1_observer is not None:
                                        self._r1_observer.on_chunk_aborted(
                                            request_id=row.request_id,
                                            row_type=row.row_type,
                                            start_token=row.start_token,
                                            end_token=row.end_token,
                                            aborted_tokens=row.query_len,
                                            reason="STALE_SNAPSHOT_OR_CANCELLED",
                                        )
                        if plan_record is not None:
                            plan_record["rolled_back"] = True
                            plan_record["rollback_reason"] = "STALE_SNAPSHOT_OR_CANCELLED"
                        requeue_stale = [rt for rt in newly_acquired_prefill if rt.outcome is None]
                        terminal_stale = [rt for rt in newly_acquired_prefill if rt.outcome is not None]
                        if self._r1_observer is not None:
                            self._r1_observer.on_plan_rolled_back(
                                plan.step_id,
                                check_live=not bool(requeue_stale),
                            )
                        waiting_stale: list[str] = []
                        recomputing_stale: list[str] = []
                        for rt in requeue_stale:
                            rid = rt.request.request_id
                            self._active_batch.pop(rid, None)
                            self._release_batched_slot(rt, emit_r1=False)
                            rt.kv_valid_tokens = 0
                            rt.committed_context_tokens = 0
                            rt.active_matched_prefix_tokens = 0
                            rt.active_reusable_prefix_tokens = 0
                            rt.active_forced_recompute_tokens = 0
                            rt.active_locally_computed_tokens = 0
                            rt.lookup_invalidation_seq += 1
                            if rid in newly_recomputing_ids:
                                rt.phase = "PREEMPTED"
                                rt.is_recomputing = False
                                self._preempted[rid] = rt
                                recomputing_stale.append(rid)
                            else:
                                rt.phase = "WAITING"
                                self._waiting[rid] = rt
                                waiting_stale.append(rid)
                        if requeue_stale:
                            self._waiting = dict(
                                sorted(self._waiting.items(), key=lambda kv: (kv[1].enqueue_seq_no, kv[0]))
                            )
                            self._preempted = dict(
                                sorted(self._preempted.items(), key=lambda kv: (kv[1].enqueue_seq_no, kv[0]))
                            )
                        if self._r1_observer is not None and (waiting_stale or recomputing_stale):
                            self._r1_observer.on_stale_plan_rollback_requeued(
                                waiting_ids=waiting_stale,
                                recomputing_ids=recomputing_stale,
                            )
                        for rt in terminal_stale:
                            rid = rt.request.request_id
                            self._active_batch.pop(rid, None)
                            if self._r1_observer is not None:
                                self._r1_observer.begin_terminal_release(rt, "active")
                            self._release_batched_slot(rt)
                            rt.active_matched_prefix_tokens = 0
                            rt.active_reusable_prefix_tokens = 0
                            rt.active_forced_recompute_tokens = 0
                            rt.active_locally_computed_tokens = 0
                            rt.lookup_invalidation_seq += 1
                            self._finalize_batched_runtime(rt)
                        self._emit_batched_event(
                            BK.SCHEDULER_PLAN_ROLLED_BACK,
                            {
                                "step_id": plan.step_id,
                                "snapshot_version": prepared_version,
                                "reason": "STALE_SNAPSHOT_OR_CANCELLED",
                            },
                        )
                        old_step_stale = self._step_id
                        self._step_id += 1
                        if self._r1_observer is not None:
                            self._r1_observer.on_step_committed(old_step_stale)
                        self._refresh_admission_watermarks()
                        continue

                    # Execute decode, prefill, and/or mixed groups synchronously.
                    groups_to_run = [
                        grp for grp in (decode_prepared, prefill_prepared, mixed_prepared) if grp is not None
                    ]

                for grp in groups_to_run:
                    self._execute_batched_group(
                        grp,
                        newly_acquired_prefill,
                        newly_recomputing_ids,
                        plan_digest=plan.plan_digest,
                        plan_record=plan_record,
                    )
                    if self._unhealthy:
                        break

                with self._state_lock:
                    if self._prefix_index_mode == "radix":
                        self._emit_kv_snapshot(step_id=self._step_id)
                    old_step_done = self._step_id
                    self._step_id += 1
                    self._snapshot_version += 1
                    if self._r1_observer is not None:
                        self._r1_observer.on_step_committed(old_step_done)
                    self._refresh_admission_watermarks()
                    self._emit_batched_event(
                        BK.QUEUE_COUNTER,
                        {
                            "queued_requests": len(self._waiting),
                            "queued_tokens": sum(len(item.input_ids) for item in self._waiting.values()),
                            "active_requests": len(self._active_batch),
                        },
                    )
                    self._wakeup_cond.notify_all()
            except BaseException as exc:
                with self._state_lock:
                    self._unhealthy = True
                    err_msg = f"scheduler loop failed: {exc}"
                    pending_rts = (
                        [rt for rt, _ in self._r1_observer._pending_terminal_rts.values()]
                        if self._r1_observer is not None
                        else []
                    )
                    if self._r1_observer is not None:
                        self._r1_observer._pending_terminal_rts.clear()
                    to_fail: list[_BatchedRequestRuntime] = []
                    for bucket in (self._waiting, self._preempted, self._active_batch):
                        for req_id, rt in list(bucket.items()):
                            bucket.pop(req_id, None)
                            to_fail.append(rt)
                    for rt in pending_rts:
                        if all(item is not rt for item in to_fail):
                            to_fail.append(rt)
                    for rt in to_fail:
                        req_id = rt.request.request_id
                        if rt.outcome is None:
                            rt.outcome = "FAILED"
                            rt.error_code = ErrorCode.ENGINE_UNHEALTHY.value
                            if rt.accepted_ns:
                                try:
                                    self._decided_batched(rt)
                                except Exception:
                                    pass
                        if all(item is not rt for item in self._quarantine_batch):
                            self._quarantine_batch.append(rt)
                        self._terminals[req_id] = (rt.outcome or "FAILED", False, rt.cancellation_id)
                        rt.push_error(IllmError(ErrorCode.ENGINE_UNHEALTHY, err_msg))
                        rt.done_event.set()
                    self._wakeup_cond.notify_all()
                break

    def _execute_batched_group(
        self,
        group: PreparedGroup,
        newly_acquired_prefill: list[_BatchedRequestRuntime],
        newly_recomputing_ids: set[str] | None = None,
        *,
        plan_digest: str = "",
        plan_record: dict[str, Any] | None = None,
    ) -> None:
        assert self._batched_executor is not None
        recomputing_ids = newly_recomputing_ids or set()
        chunk_specs: tuple[ChunkRangeSpec, ...] = group.chunk_specs if group.kind == "mixed" else ()
        # Check stale cancel before launching second group (e.g. prefill after decode).
        with self._state_lock:
            if self._unhealthy:
                self._rollback_prepared_r1(group)
                return
            if group.kind in {"full_prefill", "mixed"} and any(
                rid not in self._active_batch or self._active_batch[rid].outcome is not None
                for rid in group.request_ids
            ):
                self._rollback_prepared_r1(group)
                if group.kind == "mixed":
                    for c_spec in chunk_specs:
                        if c_spec.row_type in {"prefill", "recompute"}:
                            rt_row = self._active_batch.get(c_spec.request_id)
                            cur = rt_row.committed_context_tokens if rt_row is not None else c_spec.start_token
                            self._emit_batched_event(
                                BK.SCHEDULER_CHUNK_ABORTED,
                                {
                                    "step_id": self._step_id,
                                    "request_id": c_spec.request_id,
                                    "row_type": c_spec.row_type,
                                    "start_token": c_spec.start_token,
                                    "end_token": c_spec.end_token,
                                    "cursor_before": cur,
                                    "cursor_after": cur,
                                    "aborted_tokens": c_spec.query_len,
                                    "reason": "CANCELLED_BEFORE_LAUNCH",
                                    "config_digest": self._chunk_policy_digest,
                                    "plan_digest": plan_digest,
                                },
                            )
                            if self._r1_observer is not None:
                                self._r1_observer.on_chunk_aborted(
                                    request_id=c_spec.request_id,
                                    row_type=c_spec.row_type,
                                    start_token=c_spec.start_token,
                                    end_token=c_spec.end_token,
                                    aborted_tokens=c_spec.query_len,
                                    reason="CANCELLED_BEFORE_LAUNCH",
                                )
                if plan_record is not None:
                    plan_record["rolled_back"] = True
                    plan_record["rollback_reason"] = "CANCELLED_BEFORE_PREFILL_LAUNCH"
                group_acquired = [
                    rt for rt in newly_acquired_prefill if rt.request.request_id in group.request_ids
                ]
                requeue_prelaunch = [rt for rt in group_acquired if rt.outcome is None]
                terminal_prelaunch = [rt for rt in group_acquired if rt.outcome is not None]
                if self._r1_observer is not None:
                    self._r1_observer.on_plan_rolled_back(
                        self._step_id,
                        check_live=not bool(requeue_prelaunch),
                    )
                waiting_prelaunch: list[str] = []
                recomputing_prelaunch: list[str] = []
                for rt in requeue_prelaunch:
                    rid = rt.request.request_id
                    self._active_batch.pop(rid, None)
                    self._release_batched_slot(rt, emit_r1=False)
                    rt.kv_valid_tokens = 0
                    rt.committed_context_tokens = 0
                    rt.active_matched_prefix_tokens = 0
                    rt.active_reusable_prefix_tokens = 0
                    rt.active_forced_recompute_tokens = 0
                    rt.active_locally_computed_tokens = 0
                    rt.lookup_invalidation_seq += 1
                    if rid in recomputing_ids:
                        rt.phase = "PREEMPTED"
                        rt.is_recomputing = False
                        self._preempted[rid] = rt
                        recomputing_prelaunch.append(rid)
                    else:
                        rt.phase = "WAITING"
                        self._waiting[rid] = rt
                        waiting_prelaunch.append(rid)
                if requeue_prelaunch:
                    self._waiting = dict(sorted(self._waiting.items(), key=lambda kv: (kv[1].enqueue_seq_no, kv[0])))
                    self._preempted = dict(
                        sorted(self._preempted.items(), key=lambda kv: (kv[1].enqueue_seq_no, kv[0]))
                    )
                if self._r1_observer is not None and (waiting_prelaunch or recomputing_prelaunch):
                    self._r1_observer.on_stale_plan_rollback_requeued(
                        waiting_ids=waiting_prelaunch,
                        recomputing_ids=recomputing_prelaunch,
                    )
                for rt in terminal_prelaunch:
                    rid = rt.request.request_id
                    self._active_batch.pop(rid, None)
                    if self._r1_observer is not None:
                        self._r1_observer.begin_terminal_release(rt, "active")
                    self._release_batched_slot(rt)
                    rt.active_matched_prefix_tokens = 0
                    rt.active_reusable_prefix_tokens = 0
                    rt.active_forced_recompute_tokens = 0
                    rt.active_locally_computed_tokens = 0
                    rt.lookup_invalidation_seq += 1
                    self._finalize_batched_runtime(rt)
                self._emit_batched_event(
                    BK.SCHEDULER_PLAN_ROLLED_BACK,
                    {
                        "step_id": self._step_id,
                        "snapshot_version": group.expected_snapshot_version,
                        "reason": "CANCELLED_BEFORE_PREFILL_LAUNCH",
                    },
                )
                return

            forward_payloads: list[dict[str, Any]] = []
            for row_idx, rid in enumerate(group.request_ids):
                rt = self._active_batch[rid]
                rt.in_flight = True
                rt.inflight_group = group
                position = len(rt.output)
                spec = chunk_specs[row_idx] if chunk_specs else None
                if spec is not None:
                    phase = (
                        "RECOMPUTING"
                        if spec.row_type == "recompute"
                        else ("PREFILLING" if spec.row_type == "prefill" else "DECODING")
                    )
                    ctx_tokens = spec.end_token
                    start_token = spec.start_token
                else:
                    phase = "RECOMPUTING" if rt.is_recomputing else ("PREFILLING" if position == 0 else "DECODING")
                    ctx_tokens = len(rt.input_ids) + position
                    start_token = rt.kv_valid_tokens
                q_tokens = group.query_lengths[row_idx]
                payload = {
                    "phase": phase,
                    "query_tokens": q_tokens,
                    "context_tokens": ctx_tokens,
                    "output_position": position,
                }
                forward_payloads.append(payload)
                self._phase_batched(rt, phase)
                self._emit_batched_for_request(rt, K.MODEL_FORWARD_STARTED, payload)
                if (rt.reused_prefix_tokens > 0 or rt.active_reusable_prefix_tokens > 0) and rt.session is not None and not rt.capture_broken:
                    rt.capture_broken = True
                    rt.capture_error = "PREFIX_REUSE_V07_NOT_IN_V02_CAPTURE_SCHEMA"
                    try:
                        rt.session.mark_incomplete(
                            rt.capture_error,
                            critical_event_drop_count=rt.capture_critical_drop_count,
                        )
                    except Exception:
                        pass
                if self._paged_store is not None:
                    alloc_id = self._ensure_paged_allocation_announced(rt)
                else:
                    alloc_id = f"kv-{rt.slot_id}"
                write = {
                    "write_id": f"write-p{position}-k{start_token}-g{rt.request_generation}",
                    "allocation_id": alloc_id,
                    "start_token": start_token,
                    "token_count": q_tokens,
                    "lease_id": f"lease-{rt.slot_id}-p{position}-k{start_token}-g{rt.request_generation}",
                    "fence_id": f"fence-{group.group_id}",
                }
                rt.open_write = write
                self._emit_batched_for_request(
                    rt, K.KV_WRITE_STARTED, {**write, "measurement_boundary": "host_before_launch"}
                )

            inflight_cached_records: list[tuple[str, tuple[PageHandleV1, ...]]] = []
            inflight_cached_tuple: tuple[PageHandleV1, ...] = ()
            inflight_private_tuple: tuple[PageHandleV1, ...] = ()
            inflight_read_ticket_id = f"ticket-{group.group_id}-r"
            inflight_rw_ticket_id = f"ticket-{group.group_id}-rw"
            if self._prefix_index_mode == "radix" and self._paged_store is not None:
                cached_by_ext: dict[str, list[PageHandleV1]] = {}
                cached_list: list[PageHandleV1] = []
                private_list: list[PageHandleV1] = []
                seen_pids: set[int] = set()
                for rid in group.request_ids:
                    if rid in self._paged_store._tables:
                        for h in self._paged_store.table_for(rid).pages:
                            if h.page_id in seen_pids:
                                continue
                            seen_pids.add(h.page_id)
                            rec = self._paged_store.allocator._records[h.page_id]
                            if rec.cache_indexed and rec.cache_owner is not None:
                                cached_list.append(h)
                                ext_id = rec.cache_owner.removeprefix("extent:")
                                cached_by_ext.setdefault(ext_id, []).append(h)
                            else:
                                private_list.append(h)
                inflight_cached_records = [(ext_id, tuple(hs)) for ext_id, hs in cached_by_ext.items()]
                inflight_cached_tuple = tuple(cached_list)
                inflight_private_tuple = tuple(private_list)
                if inflight_cached_tuple:
                    self._paged_store.begin_inflight_access(
                        inflight_cached_tuple, inflight_read_ticket_id, "read"
                    )
                    if self._r1_observer is not None:
                        self._r1_observer.on_inflight_started(inflight_read_ticket_id, "read", inflight_cached_tuple)
                    tx_id = self._next_tx_id("tx-inf")
                    cur_ver = self._prefix_index.index_version
                    for ext_id, ext_hs in inflight_cached_records:
                        own_after = self._extent_ownership(ext_hs)
                        own_before = {
                            **own_after,
                            "inflight_reader_writer_count": max(0, own_after["inflight_reader_writer_count"] - 1),
                        }
                        self._emit_batched_event(
                            BK.KV_INFLIGHT_ACCESS_STARTED,
                            {
                                "transaction_id": tx_id,
                                "ticket_id": inflight_read_ticket_id,
                                "access_kind": "read",
                                "extent_id": ext_id,
                                "expected_index_version": cur_ver,
                                "actual_index_version": cur_ver,
                                "handles": [h.to_dict() for h in ext_hs],
                                "ownership_before": own_before,
                                "ownership_after": own_after,
                            },
                        )
                if inflight_private_tuple:
                    self._paged_store.begin_inflight_access(
                        inflight_private_tuple, inflight_rw_ticket_id, "read_write"
                    )
                    if self._r1_observer is not None:
                        self._r1_observer.on_inflight_started(inflight_rw_ticket_id, "read_write", inflight_private_tuple)

        def _finish_inflight(fence: CompletionFence) -> None:
            if self._prefix_index_mode != "radix" or self._paged_store is None:
                return
            if inflight_private_tuple:
                still_alloc_priv = tuple(
                    h
                    for h in inflight_private_tuple
                    if self._paged_store.allocator._records[h.page_id].state == "ALLOCATED"
                    and inflight_rw_ticket_id in self._paged_store.allocator._records[h.page_id].inflight_tickets
                )
                if still_alloc_priv:
                    self._paged_store.finish_inflight_access(still_alloc_priv, inflight_rw_ticket_id, fence)
                    if self._r1_observer is not None:
                        self._r1_observer.on_inflight_finished(inflight_rw_ticket_id, still_alloc_priv)
            if inflight_cached_tuple:
                still_alloc_cached = tuple(
                    h
                    for h in inflight_cached_tuple
                    if self._paged_store.allocator._records[h.page_id].state == "ALLOCATED"
                    and inflight_read_ticket_id in self._paged_store.allocator._records[h.page_id].inflight_tickets
                )
                if still_alloc_cached:
                    self._paged_store.finish_inflight_access(still_alloc_cached, inflight_read_ticket_id, fence)
                    if self._r1_observer is not None:
                        self._r1_observer.on_inflight_finished(inflight_read_ticket_id, still_alloc_cached)
                    tx_id = self._next_tx_id("tx-inf-done")
                    cur_ver = self._prefix_index.index_version
                    for ext_id, ext_hs in inflight_cached_records:
                        own_after = self._extent_ownership(ext_hs)
                        own_before = {
                            **own_after,
                            "inflight_reader_writer_count": own_after["inflight_reader_writer_count"] + 1,
                        }
                        self._emit_batched_event(
                            BK.KV_INFLIGHT_ACCESS_FINISHED,
                            {
                                "transaction_id": tx_id,
                                "ticket_id": inflight_read_ticket_id,
                                "access_kind": "read",
                                "extent_id": ext_id,
                                "fence_completed": True,
                                "expected_index_version": cur_ver,
                                "actual_index_version": cur_ver,
                                "handles": [h.to_dict() for h in ext_hs],
                                "ownership_before": own_before,
                                "ownership_after": own_after,
                            },
                        )

        started = perf_counter_ns()
        try:
            with self._state_lock:
                for rid in group.request_ids:
                    rt_step = self._active_batch.get(rid)
                    if rt_step is None:
                        continue
                    if group.execution_decision is not None:
                        if group.execution_decision.execution_path == "candidate":
                            rt_step.candidate_steps += 1
                        elif group.execution_decision.execution_path == "fallback":
                            rt_step.fallback_steps += 1
                            rt_step.last_fallback_reason = group.execution_decision.fallback_reason
                        else:
                            rt_step.reference_steps += 1
                            rt_step.last_fallback_reason = group.execution_decision.fallback_reason
                    elif self._optimization is not None:
                        rt_step.reference_steps += 1
            self._batched_executor.launch_group(group)
            host_logits = self._batched_executor.resolve_group(group)
            elapsed = perf_counter_ns() - started
        except EmergencyAbandon:
            with self._state_lock:
                for rid in group.request_ids:
                    rt_abandoned = self._active_batch.get(rid)
                    if rt_abandoned is not None:
                        rt_abandoned.in_flight = False
                        rt_abandoned.inflight_group = None
                        rt_abandoned.abandoned = True
                        self._quarantine_batched(rt_abandoned, "CLI_SECOND_INTERRUPT")
            return
        except Exception as exc:
            err = _error(exc)
            with self._state_lock:
                if (
                    group.execution_decision is not None
                    and group.execution_decision.execution_path == "candidate"
                ):
                    self._emit_batched_event(
                        BK.CANDIDATE_ERROR,
                        {
                            "step_id": self._step_id,
                            "branch": group.execution_decision.branch or "m7b",
                            "error_code": err.code.value,
                            "reason": err.message[:256] if err.message else err.code.value,
                            "circuit_open": bool(self._optimization_adapter.stats.get("circuit_open", False)),
                        },
                        telemetry="request",
                    )
                if err.code is ErrorCode.ENGINE_UNHEALTHY:
                    for rid in group.request_ids:
                        rt_unhealthy = self._active_batch.get(rid)
                        if rt_unhealthy is not None:
                            rt_unhealthy.in_flight = False
                            rt_unhealthy.inflight_group = None
                            self._quarantine_batched(rt_unhealthy, "FENCE_OR_RESOURCE_STATE_UNKNOWN")
                    return
                # Known execution failure with completed cleanup fence: fail affected requests cleanly.
                _finish_inflight(group.fence if group.fence is not None and group.fence.is_complete() is True else ImmediateFence())
                leases_snapshot = group.leases
                self._finish_group_r1(group)
                for row_idx, rid in enumerate(group.request_ids):
                    rt_failed = self._active_batch.get(rid)
                    if rt_failed is None:
                        continue
                    rt_failed.in_flight = False
                    rt_failed.inflight_group = None
                    self._abort_open_write(rt_failed, leases_snapshot[row_idx])
                    spec = chunk_specs[row_idx] if chunk_specs else None
                    if spec is not None and spec.row_type in {"prefill", "recompute"}:
                        self._emit_batched_event(
                            BK.SCHEDULER_CHUNK_ABORTED,
                            {
                                "step_id": self._step_id,
                                "request_id": rid,
                                "row_type": spec.row_type,
                                "start_token": spec.start_token,
                                "end_token": spec.end_token,
                                "cursor_before": rt_failed.committed_context_tokens,
                                "cursor_after": rt_failed.committed_context_tokens,
                                "aborted_tokens": spec.query_len,
                                "reason": err.code.value,
                                "config_digest": self._chunk_policy_digest,
                                "plan_digest": plan_digest,
                            },
                        )
                        if self._r1_observer is not None:
                            self._r1_observer.on_chunk_aborted(
                                request_id=rid,
                                row_type=spec.row_type,
                                start_token=spec.start_token,
                                end_token=spec.end_token,
                                aborted_tokens=spec.query_len,
                                reason=err.code.value,
                            )
                    if rt_failed.outcome is None:
                        rt_failed.outcome = "FAILED"
                        rt_failed.error_code = err.code.value
                        self._decided_batched(rt_failed)
                        if self._r1_observer is not None:
                            self._r1_observer.on_terminal_decided(rt_failed)
                    if self._r1_observer is not None:
                        self._r1_observer.begin_terminal_release(rt_failed, "active")
                    self._active_batch.pop(rid, None)
                    self._release_batched_slot(rt_failed)
                    self._finalize_batched_runtime(rt_failed)
            return

        # Successful group execution & fence resolution: resolve per row atomically.
        with self._state_lock:
            assert group.fence is not None
            _finish_inflight(group.fence)
            for row_idx, rid in enumerate(group.request_ids):
                rt = self._active_batch[rid]
                rt.in_flight = False
                rt.inflight_group = None
                rt.forward_wall_ns.append(elapsed)
                fwd_payload = forward_payloads[row_idx]
                spec = chunk_specs[row_idx] if chunk_specs else None
                self._emit_batched_for_request(rt, K.MODEL_FORWARD_COMPLETED, {**fwd_payload, "duration_ns": elapsed})
                self._emit_batched_for_request(
                    rt, K.MODEL_FORWARD, {**fwd_payload, "duration_ns": elapsed, "evidence_kind": "measured"}
                )

                if rt.outcome is not None:
                    self._abort_row_r1(group, row_idx)
                    self._abort_open_write(rt, group.leases[row_idx])
                    if spec is not None and spec.row_type in {"prefill", "recompute"}:
                        self._emit_batched_event(
                            BK.SCHEDULER_CHUNK_ABORTED,
                            {
                                "step_id": self._step_id,
                                "request_id": rid,
                                "row_type": spec.row_type,
                                "start_token": spec.start_token,
                                "end_token": spec.end_token,
                                "cursor_before": rt.committed_context_tokens,
                                "cursor_after": rt.committed_context_tokens,
                                "aborted_tokens": spec.query_len,
                                "reason": rt.outcome,
                                "config_digest": self._chunk_policy_digest,
                                "plan_digest": plan_digest,
                            },
                        )
                        if self._r1_observer is not None:
                            self._r1_observer.on_chunk_aborted(
                                request_id=rid,
                                row_type=spec.row_type,
                                start_token=spec.start_token,
                                end_token=spec.end_token,
                                aborted_tokens=spec.query_len,
                                reason=rt.outcome,
                            )
                    if self._paged_store is not None and rt.paged_registered:
                        table = self._paged_store.table_for(rid)
                        if self._paged_store.has_unresolved_fences(table):
                            self._phase_batched(rt, "CANCEL_PENDING")
                            self._wakeup_cond.notify_all()
                            continue
                    self._active_batch.pop(rid, None)
                    if self._r1_observer is not None:
                        self._r1_observer.begin_terminal_release(rt, "active")
                    self._release_batched_slot(rt)
                    self._finalize_batched_runtime(rt)
                    continue

                if rt.phase == "PREEMPT_PENDING":
                    self._abort_row_r1(group, row_idx)
                    self._abort_open_write(rt, group.leases[row_idx])
                    if spec is not None and spec.row_type in {"prefill", "recompute"}:
                        self._emit_batched_event(
                            BK.SCHEDULER_CHUNK_ABORTED,
                            {
                                "step_id": self._step_id,
                                "request_id": rid,
                                "row_type": spec.row_type,
                                "start_token": spec.start_token,
                                "end_token": spec.end_token,
                                "cursor_before": rt.committed_context_tokens,
                                "cursor_after": rt.committed_context_tokens,
                                "aborted_tokens": spec.query_len,
                                "reason": "PREEMPT_PENDING",
                                "config_digest": self._chunk_policy_digest,
                                "plan_digest": plan_digest,
                            },
                        )
                        if self._r1_observer is not None:
                            self._r1_observer.on_chunk_aborted(
                                request_id=rid,
                                row_type=spec.row_type,
                                start_token=spec.start_token,
                                end_token=spec.end_token,
                                aborted_tokens=spec.query_len,
                                reason="PREEMPT_PENDING",
                            )
                    self._complete_pending_preemption(rt)
                    continue

                row_logits = host_logits[row_idx]

                # Intermediate prefill or recompute chunk: commit KV + cursor only, never sample or emit output.
                if spec is not None and spec.row_type in {"prefill", "recompute"} and not spec.is_final_chunk:
                    rt.kv_valid_tokens = self._batched_executor.commit_row(group, row_idx)
                    if self._r1_observer is not None and self._paged_store is not None:
                        self._r1_observer.on_commit_write_nonstructural(rid)
                    prev_cursor = rt.committed_context_tokens
                    rt.committed_context_tokens = spec.end_token
                    rt.waiting_steps = 0
                    if spec.is_recompute:
                        rt.recompute_chunks_committed += 1
                        rt.recomputed_prompt_tokens += spec.query_len
                    else:
                        rt.prefill_chunks_committed += 1
                        rt.prefill_chunk_tokens.append(spec.query_len)
                    if rt.open_write is not None:
                        write = rt.open_write
                        self._emit_batched_for_request(
                            rt,
                            K.KV_WRITE_COMMITTED,
                            {
                                "write_id": write["write_id"],
                                "allocation_id": write["allocation_id"],
                                "lease_id": write["lease_id"],
                                "fence_id": write["fence_id"],
                                "fence_completed": True,
                                "kv_valid_token_count": rt.kv_valid_tokens,
                            },
                        )
                        rt.open_write = None
                    self._emit_batched_event(
                        BK.SCHEDULER_CHUNK_COMMITTED,
                        {
                            "step_id": self._step_id,
                            "request_id": rid,
                            "row_type": spec.row_type,
                            "start_token": spec.start_token,
                            "end_token": spec.end_token,
                            "cursor_before": prev_cursor,
                            "cursor_after": rt.committed_context_tokens,
                            "committed_tokens": spec.query_len,
                            "is_final_chunk": False,
                            "reason": "RECOMPUTE_CHUNK_COMMITTED" if spec.is_recompute else "PREFILL_CHUNK_COMMITTED",
                            "config_digest": self._chunk_policy_digest,
                            "plan_digest": plan_digest,
                        },
                    )
                    if self._r1_observer is not None:
                        self._r1_observer.on_chunk_committed(
                            rt,
                            row_type=spec.row_type,
                            start_token=spec.start_token,
                            end_token=spec.end_token,
                            committed_tokens=spec.query_len,
                            is_final_chunk=False,
                        )
                    self._schedule_request_summaries[rid].update(
                        {
                            "committed_context_tokens": rt.committed_context_tokens,
                            "prefill_chunks": rt.prefill_chunks_committed,
                            "recompute_chunks": rt.recompute_chunks_committed,
                            "prefill_chunk_tokens": list(rt.prefill_chunk_tokens),
                            "outcome": rt.outcome,
                        }
                    )
                    self._maybe_publish_prefix_pages(rt)
                    continue

                if rt.is_recomputing:
                    rt.kv_valid_tokens = self._batched_executor.commit_row(group, row_idx)
                    if self._r1_observer is not None and self._paged_store is not None:
                        self._r1_observer.on_commit_write_nonstructural(rid)
                    prev_cursor = rt.committed_context_tokens
                    rt.waiting_steps = 0
                    if spec is not None:
                        rt.committed_context_tokens = spec.end_token
                        rt.recompute_chunks_committed += 1
                        rt.recomputed_prompt_tokens += spec.query_len
                    else:
                        rt.recomputed_prompt_tokens += len(rt.input_ids) + len(rt.output)
                    if rt.open_write is not None:
                        write = rt.open_write
                        self._emit_batched_for_request(
                            rt,
                            K.KV_WRITE_COMMITTED,
                            {
                                "write_id": write["write_id"],
                                "allocation_id": write["allocation_id"],
                                "lease_id": write["lease_id"],
                                "fence_id": write["fence_id"],
                                "fence_completed": True,
                                "kv_valid_token_count": rt.kv_valid_tokens,
                            },
                        )
                        rt.open_write = None
                    if spec is not None:
                        self._emit_batched_event(
                            BK.SCHEDULER_CHUNK_COMMITTED,
                            {
                                "step_id": self._step_id,
                                "request_id": rid,
                                "row_type": spec.row_type,
                                "start_token": spec.start_token,
                                "end_token": spec.end_token,
                                "cursor_before": prev_cursor,
                                "cursor_after": rt.committed_context_tokens,
                                "committed_tokens": spec.query_len,
                                "is_final_chunk": True,
                                "reason": "FINAL_RECOMPUTE_CHUNK_COMMITTED",
                                "config_digest": self._chunk_policy_digest,
                                "plan_digest": plan_digest,
                            },
                        )
                        if self._r1_observer is not None:
                            self._r1_observer.on_chunk_committed(
                                rt,
                                row_type=spec.row_type,
                                start_token=spec.start_token,
                                end_token=spec.end_token,
                                committed_tokens=spec.query_len,
                                is_final_chunk=True,
                            )
                    self._schedule_request_summaries[rid].update(
                        {
                            "committed_context_tokens": rt.committed_context_tokens,
                            "prefill_chunks": rt.prefill_chunks_committed,
                            "recompute_chunks": rt.recompute_chunks_committed,
                            "prefill_chunk_tokens": list(rt.prefill_chunk_tokens),
                            "outcome": rt.outcome,
                        }
                    )
                    self._maybe_publish_prefix_pages(rt)
                    logical_history_len = len(rt.input_ids) + len(rt.output)
                    rt.steps_since_last_resume = 0
                    rt.is_recomputing = False
                    rt.active_matched_prefix_tokens = 0
                    rt.active_reusable_prefix_tokens = 0
                    rt.active_forced_recompute_tokens = 0
                    rt.active_locally_computed_tokens = 0
                    rt.base_next_logits = row_logits
                    logits_digest = sha256_json(list(row_logits))
                    cursor = ResumeCursorV1(
                        request_id=rid,
                        request_generation=rt.request_generation,
                        logical_history_token_count=logical_history_len,
                        kv_valid_token_count=rt.kv_valid_tokens,
                        next_output_position=rt.sampling.next_output_position,
                        pending_input_token=None,
                        base_next_logits_digest=logits_digest,
                    )
                    rt.resume_cursor = cursor
                    self._phase_batched(rt, "DECODING")
                    if self._r1_observer is not None:
                        self._r1_observer.on_resumed(rt, logits_digest)
                    fresh_handles = (
                        [h.to_dict() for h in self._paged_store.table_for(rid).pages]
                        if self._paged_store is not None
                        else []
                    )
                    self._record_preemption_event(
                        "request.resumed",
                        {
                            "request_id": rid,
                            "request_generation": rt.request_generation,
                            "recomputed_tokens": logical_history_len,
                            "recomputed_prompt_tokens": rt.recomputed_prompt_tokens,
                            "fresh_handles": fresh_handles,
                            "resume_cursor": cursor.to_dict(),
                            "next_output_position": rt.sampling.next_output_position,
                            "rng_draws_consumed": rt.sampling.rng_draws_consumed,
                            "committed_draw_addresses_digest": sha256_json(
                                [
                                    [addr.absolute_output_pos, addr.draw_kind, addr.draw_index]
                                    for addr in rt.sampling.committed_draw_addresses
                                ]
                            ),
                        },
                    )
                    continue

                try:
                    proposal = prepare_sample(row_logits, rt.request.sampling, rt.sampling)
                    commit_sample(rt.sampling, proposal, spec=rt.request.sampling, logits=row_logits)
                except Exception as exc:
                    err = _error(exc)
                    self._abort_row_r1(group, row_idx)
                    self._abort_open_write(rt, group.leases[row_idx])
                    if spec is not None and spec.row_type in {"prefill", "recompute"}:
                        self._emit_batched_event(
                            BK.SCHEDULER_CHUNK_ABORTED,
                            {
                                "step_id": self._step_id,
                                "request_id": rid,
                                "row_type": spec.row_type,
                                "start_token": spec.start_token,
                                "end_token": spec.end_token,
                                "cursor_before": rt.committed_context_tokens,
                                "cursor_after": rt.committed_context_tokens,
                                "aborted_tokens": spec.query_len,
                                "reason": err.code.value,
                                "config_digest": self._chunk_policy_digest,
                                "plan_digest": plan_digest,
                            },
                        )
                        if self._r1_observer is not None:
                            self._r1_observer.on_chunk_aborted(
                                request_id=rid,
                                row_type=spec.row_type,
                                start_token=spec.start_token,
                                end_token=spec.end_token,
                                aborted_tokens=spec.query_len,
                                reason=err.code.value,
                            )
                    rt.outcome = "FAILED"
                    rt.error_code = err.code.value
                    self._decided_batched(rt)
                    if self._r1_observer is not None:
                        self._r1_observer.on_terminal_decided(rt)
                        self._r1_observer.begin_terminal_release(rt, "active")
                    self._active_batch.pop(rid, None)
                    self._release_batched_slot(rt)
                    self._finalize_batched_runtime(rt)
                    continue

                rt.kv_valid_tokens = self._batched_executor.commit_row(group, row_idx)
                if self._r1_observer is not None and self._paged_store is not None:
                    self._r1_observer.on_commit_write_nonstructural(rid)
                full_prefill_override: int | None = None
                if spec is not None and spec.row_type == "prefill":
                    prev_cursor = rt.committed_context_tokens
                    rt.committed_context_tokens = spec.end_token
                    rt.waiting_steps = 0
                    rt.prefill_chunks_committed += 1
                    rt.prefill_chunk_tokens.append(spec.query_len)
                    self._emit_batched_event(
                        BK.SCHEDULER_CHUNK_COMMITTED,
                        {
                            "step_id": self._step_id,
                            "request_id": rid,
                            "row_type": spec.row_type,
                            "start_token": spec.start_token,
                            "end_token": spec.end_token,
                            "cursor_before": prev_cursor,
                            "cursor_after": rt.committed_context_tokens,
                            "committed_tokens": spec.query_len,
                            "is_final_chunk": True,
                            "reason": "FINAL_PREFILL_CHUNK_COMMITTED",
                            "config_digest": self._chunk_policy_digest,
                            "plan_digest": plan_digest,
                        },
                    )
                    if self._r1_observer is not None:
                        self._r1_observer.on_chunk_committed(
                            rt,
                            row_type=spec.row_type,
                            start_token=spec.start_token,
                            end_token=spec.end_token,
                            committed_tokens=spec.query_len,
                            is_final_chunk=True,
                        )
                elif spec is None and len(rt.output) == 0:
                    full_prefill_override = len(rt.input_ids)
                if rt.open_write is not None:
                    write = rt.open_write
                    self._emit_batched_for_request(
                        rt,
                        K.KV_WRITE_COMMITTED,
                        {
                            "write_id": write["write_id"],
                            "allocation_id": write["allocation_id"],
                            "lease_id": write["lease_id"],
                            "fence_id": write["fence_id"],
                            "fence_completed": True,
                            "kv_valid_token_count": rt.kv_valid_tokens,
                        },
                    )
                    rt.open_write = None
                if spec is not None and spec.row_type == "prefill":
                    self._maybe_publish_prefix_pages(rt, committed_tokens_override=full_prefill_override)
                    rt.active_matched_prefix_tokens = 0
                    rt.active_reusable_prefix_tokens = 0
                    rt.active_forced_recompute_tokens = 0
                    rt.active_locally_computed_tokens = 0
                if full_prefill_override is not None:
                    rt.committed_context_tokens = full_prefill_override

                self._emit_token_from_logits(
                    rt,
                    row_logits,
                    query_tokens_count=group.query_lengths[row_idx],
                )
                if spec is None and group.kind == "full_prefill":
                    self._maybe_publish_prefix_pages(rt, committed_tokens_override=full_prefill_override)
                    rt.active_matched_prefix_tokens = 0
                    rt.active_reusable_prefix_tokens = 0
                    rt.active_forced_recompute_tokens = 0
                    rt.active_locally_computed_tokens = 0

            self._batched_executor.finish_group(group)

    def _close_batched(self, timeout: float) -> bool:
        with self._state_lock:
            if self._closed:
                return self._bus.close(timeout) and not self._quarantine_batch and not self._unhealthy
            self._draining = True
            self._emit_batched_event(
                BK.ENGINE_DRAINING,
                {"queued_requests": len(self._waiting), "active_requests": len(self._active_batch)},
            )
            self._wakeup_cond.notify_all()
            deadline_ns = perf_counter_ns() + int(timeout * 1_000_000_000)
            while (
                self._waiting
                or self._preempted
                or self._active_batch
                or (self._paged_store is not None and self._paged_store.allocator.pending_free_pages > 0)
            ) and not self._unhealthy:
                if self._paged_store is not None:
                    self._paged_store.allocator.reclaim_completed()
                remaining = (deadline_ns - perf_counter_ns()) / 1_000_000_000
                if remaining <= 0:
                    break
                self._wakeup_cond.wait(timeout=min(remaining, 0.05))

            if (self._waiting or self._preempted or self._active_batch) and not self._unhealthy:
                # Logically terminate stragglers; scheduler loop still waits for CompletionFence before slot release.
                self._snapshot_version += 1
                for rt in (*self._waiting.values(), *self._preempted.values(), *self._active_batch.values()):
                    if rt.outcome is None:
                        rt.outcome = "CANCELLED"
                        rt.cancellation_id = "engine-close-timeout"
                        self._emit_batched_for_request(
                            rt, K.REQUEST_CANCEL_REQUESTED, {"cancellation_id": rt.cancellation_id}
                        )
                        self._phase_batched(rt, "CANCEL_PENDING")
                        self._decided_batched(rt)
                        if self._r1_observer is not None:
                            self._r1_observer.on_request_cancel_requested(rt.request.request_id, rt.cancellation_id)
            self._stop_scheduler = True
            self._wakeup_cond.notify_all()

        if self._scheduler_thread is not None and self._scheduler_thread.is_alive():
            self._scheduler_thread.join(timeout=max(timeout, 10.0))

        scheduler_stopped = self._scheduler_thread is None or not self._scheduler_thread.is_alive()
        with self._state_lock:
            self._closed = True
            if self._paged_store is not None and not self._unhealthy:
                try:
                    self._paged_store.allocator.reclaim_completed()
                except Exception:
                    pass
            clean_pool = scheduler_stopped
            if (
                self._prefix_index_mode == "radix"
                and scheduler_stopped
                and not self._unhealthy
                and not self._quarantine_batch
            ):
                try:
                    self.drain_prefix_cache(wait=False)
                except Exception:
                    clean_pool = False
            if self._r1_observer is not None:
                self._r1_observer.finalize()
            if scheduler_stopped and self._batched_executor is not None and not self._unhealthy and not self._quarantine_batch:
                try:
                    self._batched_executor.close()
                except Exception:
                    clean_pool = False
            bus_ok = self._bus.close(timeout)
            return bus_ok and clean_pool and not self._quarantine_batch and not self._unhealthy
