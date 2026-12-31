"""Pure, deterministic V0.5 preemption policy, eligibility, intent, and resume cursor.

This module must remain torch-free, time-free, and independent of outer
capture/observability/cli/release/replay layers.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Sequence

from illm.domain.errors import ErrorCode, IllmError

if TYPE_CHECKING:
    from illm.kv_cache.paged import PageHandleV1


SUPPORTED_PREEMPTION_MODES = ("disabled", "recompute")
SUPPORTED_VICTIM_POLICIES = ("recompute_cost_v1",)
PREEMPTION_POLICY_VERSION = "recompute_cost_v1"

_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")

ELIGIBLE = "ELIGIBLE"
INELIGIBLE_NOT_ACTIVE = "INELIGIBLE_NOT_ACTIVE"
INELIGIBLE_MAX_PREEMPTIONS = "INELIGIBLE_MAX_PREEMPTIONS"
INELIGIBLE_MIN_RESIDENCY = "INELIGIBLE_MIN_RESIDENCY"
INELIGIBLE_HISTORY_EXCEEDS_PREFILL_LIMIT = "INELIGIBLE_HISTORY_EXCEEDS_PREFILL_LIMIT"
INELIGIBLE_ZERO_RECLAIMABLE_PAGES = "INELIGIBLE_ZERO_RECLAIMABLE_PAGES"

VictimKey = tuple[int, int, int, int, str]


@dataclass(frozen=True, slots=True)
class VictimCandidate:
    """Immutable snapshot of one request evaluated for preemption eligibility."""

    request_id: str
    state: str
    admission_seq_no: int
    committed_history_tokens: int
    reclaimable_pages: int
    preemption_count: int
    steps_since_last_resume: int
    request_generation: int = 0
    expected_table_version: int = 0
    reclaimable_handles: tuple[PageHandleV1, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "VictimCandidate request_id must be nonempty")
        if not isinstance(self.state, str) or not self.state:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "VictimCandidate state must be nonempty")
        for name in (
            "admission_seq_no",
            "committed_history_tokens",
            "reclaimable_pages",
            "preemption_count",
            "steps_since_last_resume",
            "request_generation",
            "expected_table_version",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise IllmError(ErrorCode.INVALID_ARGUMENT, f"VictimCandidate {name} must be nonnegative")

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "state": self.state,
            "admission_seq_no": self.admission_seq_no,
            "committed_history_tokens": self.committed_history_tokens,
            "reclaimable_pages": self.reclaimable_pages,
            "preemption_count": self.preemption_count,
            "steps_since_last_resume": self.steps_since_last_resume,
            "request_generation": self.request_generation,
            "expected_table_version": self.expected_table_version,
        }


@dataclass(frozen=True, slots=True)
class CandidateEvaluation:
    """Pure eligibility and cost-key evaluation record for one candidate."""

    request_id: str
    eligible: bool
    reason: str
    victim_key: VictimKey | None
    reclaimable_pages: int
    committed_history_tokens: int
    preemption_count: int
    steps_since_last_resume: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "eligible": self.eligible,
            "reason": self.reason,
            "victim_key": list(self.victim_key) if self.victim_key is not None else None,
            "reclaimable_pages": self.reclaimable_pages,
            "committed_history_tokens": self.committed_history_tokens,
            "preemption_count": self.preemption_count,
            "steps_since_last_resume": self.steps_since_last_resume,
        }


@dataclass(frozen=True, slots=True)
class PreemptionIntentV1:
    """Version-checked preemption intent emitted by the pure scheduler."""

    request_id: str
    expected_request_generation: int
    expected_table_version: int
    victim_key: VictimKey
    required_pages: int
    reclaimable_handles: tuple[PageHandleV1, ...]
    reason: str
    policy_version: str = PREEMPTION_POLICY_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "PreemptionIntentV1 request_id must be nonempty")
        if type(self.expected_request_generation) is not int or self.expected_request_generation < 0:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "expected_request_generation must be nonnegative")
        if type(self.expected_table_version) is not int or self.expected_table_version < 0:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "expected_table_version must be nonnegative")
        if type(self.required_pages) is not int or self.required_pages < 1:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "required_pages must be positive")
        if not isinstance(self.reason, str) or not self.reason:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "PreemptionIntentV1 reason must be nonempty")
        if self.policy_version not in SUPPORTED_VICTIM_POLICIES:
            raise IllmError(ErrorCode.UNSUPPORTED, f"unsupported victim_policy: {self.policy_version}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "expected_request_generation": self.expected_request_generation,
            "expected_table_version": self.expected_table_version,
            "victim_key": list(self.victim_key),
            "required_pages": self.required_pages,
            "reclaimable_handles": [
                h.to_dict() if hasattr(h, "to_dict") else h for h in self.reclaimable_handles
            ],
            "reason": self.reason,
            "policy_version": self.policy_version,
        }


@dataclass(frozen=True, slots=True)
class PreemptionSelectionResult:
    """Complete deterministic record of victim consideration and selected intents."""

    policy_version: str
    required_pages: int
    selected_intents: tuple[PreemptionIntentV1, ...]
    candidates: tuple[CandidateEvaluation, ...]
    estimated_reclaimed_pages: int
    satisfied: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_version": self.policy_version,
            "required_pages": self.required_pages,
            "selected_intents": [intent.to_dict() for intent in self.selected_intents],
            "candidates": [cand.to_dict() for cand in self.candidates],
            "estimated_reclaimed_pages": self.estimated_reclaimed_pages,
            "satisfied": self.satisfied,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class ResumeCursorV1:
    """Canonical recompute/resume cursor invariant to preemption."""

    request_id: str
    request_generation: int
    logical_history_token_count: int
    kv_valid_token_count: int
    next_output_position: int
    pending_input_token: int | None
    base_next_logits_digest: str

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "ResumeCursorV1 request_id must be nonempty")
        if type(self.request_generation) is not int or self.request_generation < 0:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "ResumeCursorV1 request_generation must be nonnegative")
        if type(self.logical_history_token_count) is not int or self.logical_history_token_count < 1:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "ResumeCursorV1 logical_history_token_count must be positive")
        if (
            type(self.kv_valid_token_count) is not int
            or not 0 <= self.kv_valid_token_count <= self.logical_history_token_count
        ):
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "ResumeCursorV1 kv_valid_token_count must lie within [0, logical_history_token_count]",
            )
        if type(self.next_output_position) is not int or self.next_output_position < 0:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "ResumeCursorV1 next_output_position must be nonnegative")
        if self.pending_input_token is not None and (
            type(self.pending_input_token) is not int or self.pending_input_token < 0
        ):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "ResumeCursorV1 pending_input_token must be nonnegative or None")
        if not isinstance(self.base_next_logits_digest, str) or _DIGEST_RE.fullmatch(self.base_next_logits_digest) is None:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "ResumeCursorV1 base_next_logits_digest must be a sha256 hex digest")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PreemptionPolicy:
    """Deterministic victim eligibility and cost ordering policy (`recompute_cost_v1`)."""

    def __init__(
        self,
        *,
        policy_version: str = PREEMPTION_POLICY_VERSION,
        max_preemptions_per_request: int = 2,
        min_residency_steps: int = 2,
        max_prefill_tokens_per_step: int,
        allow_long_history_recompute: bool = False,
    ) -> None:
        if policy_version not in SUPPORTED_VICTIM_POLICIES:
            raise IllmError(ErrorCode.UNSUPPORTED, f"unsupported victim_policy: {policy_version}")
        if type(max_preemptions_per_request) is not int or max_preemptions_per_request < 0:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "max_preemptions_per_request must be a nonnegative integer")
        if type(min_residency_steps) is not int or min_residency_steps < 0:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "min_residency_steps must be a nonnegative integer")
        if type(max_prefill_tokens_per_step) is not int or max_prefill_tokens_per_step < 1:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "max_prefill_tokens_per_step must be a positive integer")
        if type(allow_long_history_recompute) is not bool:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "allow_long_history_recompute must be bool")
        self.policy_version = policy_version
        self.max_preemptions_per_request = max_preemptions_per_request
        self.min_residency_steps = min_residency_steps
        self.max_prefill_tokens_per_step = max_prefill_tokens_per_step
        self.allow_long_history_recompute = allow_long_history_recompute

    @staticmethod
    def victim_key(candidate: VictimCandidate) -> VictimKey:
        """Ascending sort key: lowest recompute cost is selected first."""
        return (
            candidate.committed_history_tokens,
            -candidate.reclaimable_pages,
            candidate.preemption_count,
            -candidate.admission_seq_no,
            candidate.request_id,
        )

    def evaluate_candidate(self, candidate: VictimCandidate) -> CandidateEvaluation:
        if candidate.state != "ACTIVE":
            reason = INELIGIBLE_NOT_ACTIVE
        elif candidate.preemption_count >= self.max_preemptions_per_request:
            reason = INELIGIBLE_MAX_PREEMPTIONS
        elif candidate.steps_since_last_resume < self.min_residency_steps:
            reason = INELIGIBLE_MIN_RESIDENCY
        elif (
            not self.allow_long_history_recompute
            and candidate.committed_history_tokens > self.max_prefill_tokens_per_step
        ):
            reason = INELIGIBLE_HISTORY_EXCEEDS_PREFILL_LIMIT
        else:
            reason = ELIGIBLE

        eligible = reason == ELIGIBLE
        return CandidateEvaluation(
            request_id=candidate.request_id,
            eligible=eligible,
            reason=reason,
            victim_key=self.victim_key(candidate) if eligible else None,
            reclaimable_pages=candidate.reclaimable_pages,
            committed_history_tokens=candidate.committed_history_tokens,
            preemption_count=candidate.preemption_count,
            steps_since_last_resume=candidate.steps_since_last_resume,
        )

    def select_victims(
        self,
        candidates: Sequence[VictimCandidate],
        *,
        required_pages: int,
        reason: str = "KV_PRESSURE",
    ) -> PreemptionSelectionResult:
        if type(required_pages) is not int or required_pages < 0:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "required_pages must be a nonnegative integer")
        if not isinstance(reason, str) or not reason:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "preemption reason must be nonempty")

        ordered_input = sorted(candidates, key=lambda item: (item.request_id, item.admission_seq_no))
        evaluations: list[CandidateEvaluation] = []
        eligible_pairs: list[tuple[VictimKey, VictimCandidate]] = []

        for cand in ordered_input:
            ev = self.evaluate_candidate(cand)
            evaluations.append(ev)
            if ev.eligible and cand.reclaimable_pages > 0:
                assert ev.victim_key is not None
                eligible_pairs.append((ev.victim_key, cand))

        eligible_pairs.sort(key=lambda pair: pair[0])
        sorted_evaluations = tuple(
            sorted(
                evaluations,
                key=lambda item: (
                    0 if item.eligible else 1,
                    item.victim_key if item.victim_key is not None else (0, 0, 0, 0, item.request_id),
                    item.request_id,
                ),
            )
        )

        if required_pages == 0:
            return PreemptionSelectionResult(
                policy_version=self.policy_version,
                required_pages=0,
                selected_intents=(),
                candidates=sorted_evaluations,
                estimated_reclaimed_pages=0,
                satisfied=True,
                reason="NO_PRESSURE",
            )

        if not eligible_pairs:
            return PreemptionSelectionResult(
                policy_version=self.policy_version,
                required_pages=required_pages,
                selected_intents=(),
                candidates=sorted_evaluations,
                estimated_reclaimed_pages=0,
                satisfied=False,
                reason="NO_ELIGIBLE_VICTIM",
            )

        total_reclaimable = sum(cand.reclaimable_pages for _, cand in eligible_pairs)
        if total_reclaimable < required_pages:
            return PreemptionSelectionResult(
                policy_version=self.policy_version,
                required_pages=required_pages,
                selected_intents=(),
                candidates=sorted_evaluations,
                estimated_reclaimed_pages=0,
                satisfied=False,
                reason="INSUFFICIENT_ELIGIBLE_PAGES",
            )

        intents: list[PreemptionIntentV1] = []
        reclaimed = 0
        for key, cand in eligible_pairs:
            if reclaimed >= required_pages:
                break
            intents.append(
                PreemptionIntentV1(
                    request_id=cand.request_id,
                    expected_request_generation=cand.request_generation,
                    expected_table_version=cand.expected_table_version,
                    victim_key=key,
                    required_pages=required_pages,
                    reclaimable_handles=cand.reclaimable_handles,
                    reason=reason,
                    policy_version=self.policy_version,
                )
            )
            reclaimed += cand.reclaimable_pages

        return PreemptionSelectionResult(
            policy_version=self.policy_version,
            required_pages=required_pages,
            selected_intents=tuple(intents),
            candidates=sorted_evaluations,
            estimated_reclaimed_pages=reclaimed,
            satisfied=True,
            reason="VICTIM_SELECTED",
        )

    def select_victim(
        self,
        candidates: Sequence[VictimCandidate],
        *,
        required_pages: int = 1,
        reason: str = "KV_PRESSURE",
    ) -> PreemptionIntentV1 | None:
        if type(required_pages) is not int or required_pages < 1:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "select_victim requires positive required_pages")
        result = self.select_victims(candidates, required_pages=required_pages, reason=reason)
        if not result.satisfied or not result.selected_intents:
            return None
        return result.selected_intents[0]
