"""Pure, deterministic, side-effect-free V0.3 continuous batching scheduler.

This module must remain torch-free and independent of wall-clock queries, live
device memory inspection, and outer capture/observability/cli layers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any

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


class DecisionReasonV1(str, Enum):
    SELECTED_DECODE_PROTECTION = "SELECTED_DECODE_PROTECTION"
    SELECTED_FCFS = "SELECTED_FCFS"
    SELECTED_AGING = "SELECTED_AGING"
    SELECTED_RECOMPUTE = "SELECTED_RECOMPUTE"
    SELECTED_RECOMPUTE_AGING = "SELECTED_RECOMPUTE_AGING"
    DEFERRED_TOKEN_BUDGET = "DEFERRED_TOKEN_BUDGET"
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
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise IllmError(ErrorCode.INVALID_ARGUMENT, f"{name} must be nonnegative")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["reclaimable_handles"] = [
            h.to_dict() if hasattr(h, "to_dict") else h for h in self.reclaimable_handles
        ]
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

    def to_dict(self) -> dict[str, Any]:
        return {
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
        if self.kind not in {"decode", "full_prefill"}:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "ExecutionGroupSpec kind must be decode or full_prefill")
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

    def __post_init__(self) -> None:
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

    def plan(self, snapshot: EngineSnapshot, budget: StepBudgetV1) -> SchedulePlanV1:
        if not isinstance(snapshot, EngineSnapshot) or not isinstance(budget, StepBudgetV1):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "Scheduler.plan requires EngineSnapshot and StepBudgetV1")

        tokens_used = 0
        prefill_tokens_used = 0
        free_slots = snapshot.free_contiguous_slots
        free_pages = snapshot.free_kv_pages
        held_active_count = len(snapshot.active_decode) + len(snapshot.preempt_pending)

        decode_ids: list[str] = []
        decode_queries: list[int] = []
        prefill_ids: list[str] = []
        prefill_queries: list[int] = []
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

        def _order_queue(items: list[RequestSnapshot]) -> list[RequestSnapshot]:
            if budget.scheduler_policy == "fcfs_aging_v1":
                return sorted(
                    items,
                    key=lambda item: (
                        -int(item.waiting_steps >= budget.aging_threshold_steps),
                        item.enqueue_seq_no,
                        item.request_id,
                    ),
                )
            return sorted(items, key=lambda item: (item.enqueue_seq_no, item.request_id))

        ordered_preempted = _order_queue(eligible_preempted)
        ordered_waiting = _order_queue(eligible_waiting)

        preemption_intents: list[PreemptionIntentV1] = []
        preemption_selection: PreemptionSelectionResult | None = None
        selected_victim_ids: set[str] = set()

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
                    if req.prompt_tokens > budget.max_prefill_tokens_per_step:
                        continue
                    if req.required_kv_pages > free_pages and (
                        req.waiting_steps >= budget.aging_threshold_steps
                        or not budget.decode_protection
                        or not has_runnable_decode
                    ):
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
                    if req.prompt_tokens > budget.max_prefill_tokens_per_step:
                        continue
                    if req.required_kv_pages > free_pages and (
                        req.waiting_steps >= budget.aging_threshold_steps or not budget.decode_protection
                    ):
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

                q_len = req.prompt_tokens
                defer_reason: str | None = None
                if held_active_count >= budget.max_active_sequences:
                    defer_reason = DecisionReasonV1.DEFERRED_MAX_SEQUENCES.value
                elif not req.has_contiguous_slot and free_slots < 1:
                    defer_reason = DecisionReasonV1.DEFERRED_CONTIGUOUS_CAPACITY.value
                elif free_pages is not None and free_pages < req.required_kv_pages:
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
                    free_pages -= req.required_kv_pages
                prefill_ids.append(req.request_id)
                prefill_queries.append(q_len)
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

                q_len = req.prompt_tokens
                defer_reason: str | None = None
                if held_active_count >= budget.max_active_sequences:
                    defer_reason = DecisionReasonV1.DEFERRED_MAX_SEQUENCES.value
                elif not req.has_contiguous_slot and free_slots < 1:
                    defer_reason = DecisionReasonV1.DEFERRED_CONTIGUOUS_CAPACITY.value
                elif free_pages is not None and free_pages < req.required_kv_pages:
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
                    free_pages -= req.required_kv_pages
                prefill_ids.append(req.request_id)
                prefill_queries.append(q_len)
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
        )
