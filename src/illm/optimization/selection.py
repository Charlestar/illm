"""Pure, torch-free v1.1.0 Profile Gate mechanical selection and manifest contracts."""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

from illm.canonical import sha256_json
from illm.config import (
    M7B_CANDIDATE_MODES,
    VALID_M7_BRANCHES,
    assert_plain_c_path,
    parse_json_in_yaml,
)
from illm.domain.errors import ErrorCode, IllmError

__all__ = [
    "CandidateStudyManifestV1",
    "DEFAULT_STUDY_BUDGET",
    "ExperimentCard",
    "FROZEN_GUARDRAILS",
    "NoCandidateProof",
    "OptimizationOutcomeRecord",
    "PRIMARY_METRIC_ID",
    "ProfileGateDecision",
    "ProfileGateMetrics",
    "SelectionManifest",
    "VALID_M7_BRANCHES",
    "VALID_OUTCOMES",
    "evaluate_profile_gate",
    "verify_candidate_study_manifest",
    "verify_experiment_card",
    "verify_no_candidate_proof",
    "verify_optimization_outcome",
    "verify_selection_manifest",
]

VALID_OUTCOMES: frozenset[str] = frozenset({"NoCandidate", "Adopt", "No-go"})
PRIMARY_METRIC_ID = "illm.benchmark.request_goodput.slo.v1"
FROZEN_GUARDRAILS: tuple[str, ...] = (
    "illm.correctness.request_result.v1",
    "illm.server.ttft.request_weighted.p99.v1",
    "illm.server.itl.token_weighted.p99.v1",
    "illm.client.e2e.request_weighted.p99.v1",
    "illm.gpu.memory.peak_bytes.v1",
    "illm.request.terminal.failure_rate.accepted_request_weighted.v1",
)
DEFAULT_STUDY_BUDGET: dict[str, Any] = {
    "timebox_weeks": 3,
    "max_gpu_hours": 8.0,
    "max_candidate_configs": 12,
    "max_pilots": 3,
    "confirmation_runs": 5,
}

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def _require_hex64(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or _HEX64_RE.fullmatch(value) is None:
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            f"{field_name} must be a 64-character lowercase hex SHA-256 digest",
            {"field": field_name, "value": value},
        )
    return value


def _require_nonempty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            f"{field_name} must be a non-empty string",
            {"field": field_name},
        )
    return value


def _require_pct(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            f"{field_name} must be a finite percentage in [0, 100]",
            {"field": field_name, "value": value},
        )
    val = float(value)
    if not math.isfinite(val) or not (0.0 <= val <= 100.0):
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            f"{field_name} must be in [0.0, 100.0]",
            {"field": field_name, "value": value},
        )
    return val


def _require_mapping(value: Any, field_name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping) or not value:
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            f"{field_name} must be a non-empty mapping",
            {"field": field_name},
        )
    return dict(value)


def _check_or_compute_digest(payload: Mapping[str, Any], provided: str, field_name: str) -> str:
    expected = sha256_json(payload)
    if not provided:
        return expected
    _require_hex64(provided, field_name)
    if provided != expected:
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            f"{field_name} mismatch: expected {expected}, got {provided}",
            {"field": field_name, "expected": expected, "actual": provided},
        )
    return expected


def _read_yaml_or_json_object(path: Path, *, label: str) -> dict[str, Any]:
    plain = assert_plain_c_path(path, label=label, must_exist=True)
    try:
        text = plain.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, f"unable to read {label}: {plain}") from exc
    return parse_json_in_yaml(text, source=str(plain))


@dataclass(frozen=True, slots=True)
class ProfileGateMetrics:
    """Empirical measurements consumed by the v1.1 mechanical Profile Gate."""

    host_prepare_pct: float
    launch_gap_pct: float
    bucket_coverage_8: float
    scheduler_prepare_pct: float
    gpu_idle_overlap_pct: float
    single_op_gpu_pct: float
    bucket_count: int = 8
    host_prepare_gpu_idle_correlated: bool = True
    existing_compile_meets_goal: bool = False
    profile_manifest_digest: str = "0" * 64
    caveats: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "host_prepare_pct", _require_pct(self.host_prepare_pct, "host_prepare_pct"))
        object.__setattr__(self, "launch_gap_pct", _require_pct(self.launch_gap_pct, "launch_gap_pct"))
        object.__setattr__(self, "bucket_coverage_8", _require_pct(self.bucket_coverage_8, "bucket_coverage_8"))
        object.__setattr__(self, "scheduler_prepare_pct", _require_pct(self.scheduler_prepare_pct, "scheduler_prepare_pct"))
        object.__setattr__(self, "gpu_idle_overlap_pct", _require_pct(self.gpu_idle_overlap_pct, "gpu_idle_overlap_pct"))
        object.__setattr__(self, "single_op_gpu_pct", _require_pct(self.single_op_gpu_pct, "single_op_gpu_pct"))
        if type(self.bucket_count) is not int or self.bucket_count < 1:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "bucket_count must be an integer >= 1")
        if type(self.host_prepare_gpu_idle_correlated) is not bool:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "host_prepare_gpu_idle_correlated must be bool")
        if type(self.existing_compile_meets_goal) is not bool:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "existing_compile_meets_goal must be bool")
        _require_hex64(self.profile_manifest_digest, "profile_manifest_digest")
        if not isinstance(self.caveats, tuple) or any(not isinstance(item, str) or not item for item in self.caveats):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "caveats must be a tuple of non-empty strings")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["caveats"] = list(self.caveats)
        return data


@dataclass(frozen=True, slots=True)
class ProfileGateDecision:
    """Mechanical 0..1 branch decision produced by ``evaluate_profile_gate``."""

    selected_branch: str | None
    candidate_mode: str | None
    triggered_branches: tuple[str, ...]
    trigger_evidence: dict[str, Any]
    caveats: tuple[str, ...]
    profile_gate_digest: str = ""

    def __post_init__(self) -> None:
        if self.selected_branch is not None and self.selected_branch not in VALID_M7_BRANCHES:
            raise IllmError(ErrorCode.UNSUPPORTED, f"invalid selected_branch {self.selected_branch!r}")
        if self.selected_branch == "m7b":
            if self.candidate_mode not in M7B_CANDIDATE_MODES:
                raise IllmError(ErrorCode.UNSUPPORTED, f"m7b candidate_mode must be one of {M7B_CANDIDATE_MODES}")
        elif self.candidate_mode is not None:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "candidate_mode is only valid for selected_branch='m7b'")
        if len(self.triggered_branches) > 4 or any(b not in VALID_M7_BRANCHES for b in self.triggered_branches):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "triggered_branches contains invalid branch ID")
        if self.selected_branch is None and self.triggered_branches:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "triggered_branches must be empty when selected_branch is None")
        if self.selected_branch is not None and self.selected_branch not in self.triggered_branches:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "selected_branch must be in triggered_branches")
        _require_mapping(self.trigger_evidence, "trigger_evidence")
        payload = {
            "selected_branch": self.selected_branch,
            "candidate_mode": self.candidate_mode,
            "triggered_branches": list(self.triggered_branches),
            "trigger_evidence": self.trigger_evidence,
            "caveats": list(self.caveats),
        }
        digest_val = _check_or_compute_digest(payload, self.profile_gate_digest, "profile_gate_digest")
        object.__setattr__(self, "profile_gate_digest", digest_val)

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_branch": self.selected_branch,
            "candidate_mode": self.candidate_mode,
            "triggered_branches": list(self.triggered_branches),
            "trigger_evidence": dict(self.trigger_evidence),
            "caveats": list(self.caveats),
            "profile_gate_digest": self.profile_gate_digest,
        }


def evaluate_profile_gate(metrics: ProfileGateMetrics) -> ProfileGateDecision:
    """Mechanically select 0 or 1 M7 branch strictly from Profile Gate thresholds."""
    if not isinstance(metrics, ProfileGateMetrics):
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "metrics must be ProfileGateMetrics")

    m7a_met = metrics.host_prepare_pct >= 10.0 and metrics.host_prepare_gpu_idle_correlated
    m7b_met = (
        metrics.launch_gap_pct >= 10.0
        and metrics.bucket_count <= 8
        and metrics.bucket_coverage_8 >= 80.0
    )
    m7c_met = metrics.scheduler_prepare_pct >= 10.0 and metrics.gpu_idle_overlap_pct >= 5.0
    m7d_met = metrics.single_op_gpu_pct >= 20.0 and not metrics.existing_compile_meets_goal

    candidates: list[tuple[float, str]] = []
    if m7a_met:
        candidates.append((metrics.host_prepare_pct, "m7a"))
    if m7b_met:
        candidates.append((metrics.launch_gap_pct, "m7b"))
    if m7c_met:
        candidates.append((metrics.scheduler_prepare_pct, "m7c"))
    if m7d_met:
        candidates.append((metrics.single_op_gpu_pct, "m7d"))

    triggered = tuple(branch for _score, branch in candidates)
    selected_branch: str | None = None
    if candidates:
        # Enforce 0..1 cardinality deterministically by selecting highest critical-path share.
        _best_score, selected_branch = max(candidates, key=lambda item: (item[0], item[1]))
    candidate_mode = "compile_only" if selected_branch == "m7b" else None

    evidence: dict[str, Any] = {
        "profile_manifest_digest": metrics.profile_manifest_digest,
        "measurements": metrics.to_dict(),
        "triggers": {
            "m7a": {
                "met": m7a_met,
                "threshold": "host_prepare_pct >= 10.0 and gpu_idle_correlated",
                "measured_pct": metrics.host_prepare_pct,
            },
            "m7b": {
                "met": m7b_met,
                "threshold": "launch_gap_pct >= 10.0 and bucket_count <= 8 and bucket_coverage_8 >= 80.0",
                "measured_launch_gap_pct": metrics.launch_gap_pct,
                "measured_bucket_count": metrics.bucket_count,
                "measured_bucket_coverage_8": metrics.bucket_coverage_8,
            },
            "m7c": {
                "met": m7c_met,
                "threshold": "scheduler_prepare_pct >= 10.0 and gpu_idle_overlap_pct >= 5.0",
                "measured_scheduler_prepare_pct": metrics.scheduler_prepare_pct,
                "measured_gpu_idle_overlap_pct": metrics.gpu_idle_overlap_pct,
            },
            "m7d": {
                "met": m7d_met,
                "threshold": "single_op_gpu_pct >= 20.0 and not existing_compile_meets_goal",
                "measured_single_op_gpu_pct": metrics.single_op_gpu_pct,
                "existing_compile_meets_goal": metrics.existing_compile_meets_goal,
            },
        },
        "selection_cardinality": 0 if selected_branch is None else 1,
    }
    return ProfileGateDecision(
        selected_branch=selected_branch,
        candidate_mode=candidate_mode,
        triggered_branches=triggered,
        trigger_evidence=evidence,
        caveats=metrics.caveats,
    )


@dataclass(frozen=True, slots=True)
class SelectionManifest:
    """Signed v1.1 SelectionManifest enforcing 0..1 branch cardinality."""

    selected_branch: str | None
    candidate_id: str | None
    outcome: str
    reference_config_digest: str
    profile_gate_digest: str
    trigger_evidence: dict[str, Any]
    revisit_trigger: dict[str, Any]
    schema_version: int = 1
    manifest_digest: str = ""

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, f"unsupported SelectionManifest schema_version: {self.schema_version!r}")
        if self.outcome not in VALID_OUTCOMES:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, f"invalid SelectionManifest outcome {self.outcome!r}")
        if self.selected_branch is None:
            if self.outcome != "NoCandidate":
                raise IllmError(ErrorCode.INVALID_ARGUMENT, "selected_branch=None requires outcome='NoCandidate'")
            if self.candidate_id is not None:
                raise IllmError(ErrorCode.INVALID_ARGUMENT, "selected_branch=None forbids candidate_id")
        else:
            if self.selected_branch not in VALID_M7_BRANCHES:
                raise IllmError(ErrorCode.UNSUPPORTED, f"invalid selected_branch {self.selected_branch!r}")
            if self.outcome not in {"Adopt", "No-go"}:
                raise IllmError(ErrorCode.INVALID_ARGUMENT, "non-null selected_branch requires outcome in {'Adopt', 'No-go'}")
            _require_nonempty_str(self.candidate_id, "candidate_id")

        _require_hex64(self.reference_config_digest, "reference_config_digest")
        _require_hex64(self.profile_gate_digest, "profile_gate_digest")
        _require_mapping(self.trigger_evidence, "trigger_evidence")
        _require_mapping(self.revisit_trigger, "revisit_trigger")

        payload = {
            "schema_version": self.schema_version,
            "selected_branch": self.selected_branch,
            "candidate_id": self.candidate_id,
            "outcome": self.outcome,
            "reference_config_digest": self.reference_config_digest,
            "profile_gate_digest": self.profile_gate_digest,
            "trigger_evidence": self.trigger_evidence,
            "revisit_trigger": self.revisit_trigger,
        }
        digest_val = _check_or_compute_digest(payload, self.manifest_digest, "manifest_digest")
        object.__setattr__(self, "manifest_digest", digest_val)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "selected_branch": self.selected_branch,
            "candidate_id": self.candidate_id,
            "outcome": self.outcome,
            "reference_config_digest": self.reference_config_digest,
            "profile_gate_digest": self.profile_gate_digest,
            "trigger_evidence": dict(self.trigger_evidence),
            "revisit_trigger": dict(self.revisit_trigger),
            "manifest_digest": self.manifest_digest,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> SelectionManifest:
        required = {
            "schema_version",
            "selected_branch",
            "candidate_id",
            "outcome",
            "reference_config_digest",
            "profile_gate_digest",
            "trigger_evidence",
            "revisit_trigger",
            "manifest_digest",
        }
        if set(raw.keys()) != required:
            raise IllmError(
                ErrorCode.UNSUPPORTED_SCHEMA,
                "SelectionManifest fields do not match schema v1",
                {"keys": sorted(raw.keys())},
            )
        return cls(
            schema_version=raw["schema_version"],
            selected_branch=raw["selected_branch"],
            candidate_id=raw["candidate_id"],
            outcome=raw["outcome"],
            reference_config_digest=raw["reference_config_digest"],
            profile_gate_digest=raw["profile_gate_digest"],
            trigger_evidence=raw["trigger_evidence"],
            revisit_trigger=raw["revisit_trigger"],
            manifest_digest=raw["manifest_digest"],
        )


@dataclass(frozen=True, slots=True)
class NoCandidateProof:
    """Zero-candidate / zero-dispatch proof when Profile Gate selects null."""

    schema_version: int = 1
    selected_branch: None = None
    outcome: str = "NoCandidate"
    candidate_code_paths: tuple[str, ...] = ()
    candidate_artifact_count: int = 0
    candidate_dispatch_count: int = 0
    recommended_config: str = "examples/v1.1/reference.yaml"
    proof_digest: str = ""

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "unsupported NoCandidateProof schema_version")
        if self.selected_branch is not None:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "NoCandidateProof requires selected_branch=None")
        if self.outcome != "NoCandidate":
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "NoCandidateProof requires outcome='NoCandidate'")
        if tuple(self.candidate_code_paths) != ():
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "NoCandidateProof requires candidate_code_paths=[]")
        if type(self.candidate_artifact_count) is not int or self.candidate_artifact_count != 0:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "NoCandidateProof requires candidate_artifact_count=0")
        if type(self.candidate_dispatch_count) is not int or self.candidate_dispatch_count != 0:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "NoCandidateProof requires candidate_dispatch_count=0")
        if self.recommended_config != "examples/v1.1/reference.yaml":
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "NoCandidateProof recommended_config must be examples/v1.1/reference.yaml")
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "selected_branch": None,
            "outcome": self.outcome,
            "candidate_code_paths": [],
            "candidate_artifact_count": 0,
            "candidate_dispatch_count": 0,
            "recommended_config": self.recommended_config,
        }
        digest_val = _check_or_compute_digest(payload, self.proof_digest, "proof_digest")
        object.__setattr__(self, "candidate_code_paths", ())
        object.__setattr__(self, "proof_digest", digest_val)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "selected_branch": None,
            "outcome": self.outcome,
            "candidate_code_paths": [],
            "candidate_artifact_count": 0,
            "candidate_dispatch_count": 0,
            "recommended_config": self.recommended_config,
            "proof_digest": self.proof_digest,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> NoCandidateProof:
        required = {
            "schema_version",
            "selected_branch",
            "outcome",
            "candidate_code_paths",
            "candidate_artifact_count",
            "candidate_dispatch_count",
            "recommended_config",
            "proof_digest",
        }
        if set(raw.keys()) != required:
            raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "NoCandidateProof fields do not match schema v1")
        paths = raw["candidate_code_paths"]
        if not isinstance(paths, (list, tuple)):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "candidate_code_paths must be a list")
        return cls(
            schema_version=raw["schema_version"],
            selected_branch=raw["selected_branch"],
            outcome=raw["outcome"],
            candidate_code_paths=tuple(paths),
            candidate_artifact_count=raw["candidate_artifact_count"],
            candidate_dispatch_count=raw["candidate_dispatch_count"],
            recommended_config=raw["recommended_config"],
            proof_digest=raw["proof_digest"],
        )


@dataclass(frozen=True, slots=True)
class ExperimentCard:
    """Pre-registered immutable ExperimentCard for a non-null M7 branch."""

    study_id: str
    question: str
    hypothesis: str
    selected_branch: str
    candidate_id: str
    reference_config_digest: str
    tuning_suite: str
    tuning_suite_digest: str
    held_out_suite: str
    held_out_suite_digest: str
    search_space: dict[str, Any]
    adopt_rule: str
    no_go_rule: str
    primary_metric: str = PRIMARY_METRIC_ID
    guardrails: tuple[str, ...] = FROZEN_GUARDRAILS
    budget: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_STUDY_BUDGET))
    schema_version: int = 1
    card_digest: str = ""

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "unsupported ExperimentCard schema_version")
        _require_nonempty_str(self.study_id, "study_id")
        _require_nonempty_str(self.question, "question")
        _require_nonempty_str(self.hypothesis, "hypothesis")
        if self.selected_branch not in VALID_M7_BRANCHES:
            raise IllmError(ErrorCode.UNSUPPORTED, f"ExperimentCard requires a valid non-null M7 branch, got {self.selected_branch!r}")
        _require_nonempty_str(self.candidate_id, "candidate_id")
        _require_hex64(self.reference_config_digest, "reference_config_digest")
        if self.primary_metric != PRIMARY_METRIC_ID:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, f"primary_metric must be {PRIMARY_METRIC_ID!r}")
        if tuple(self.guardrails) != FROZEN_GUARDRAILS:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "guardrails must match the 6 frozen v1.1 registry IDs")
        _require_nonempty_str(self.tuning_suite, "tuning_suite")
        _require_hex64(self.tuning_suite_digest, "tuning_suite_digest")
        _require_nonempty_str(self.held_out_suite, "held_out_suite")
        _require_hex64(self.held_out_suite_digest, "held_out_suite_digest")
        _require_mapping(self.search_space, "search_space")
        budget = _require_mapping(self.budget, "budget")
        if (
            type(budget.get("timebox_weeks")) is not int
            or not (1 <= budget["timebox_weeks"] <= 3)
            or isinstance(budget.get("max_gpu_hours"), bool)
            or not isinstance(budget.get("max_gpu_hours"), (int, float))
            or not (0 < float(budget["max_gpu_hours"]) <= 8.0)
            or type(budget.get("max_candidate_configs")) is not int
            or not (1 <= budget["max_candidate_configs"] <= 12)
            or type(budget.get("max_pilots")) is not int
            or not (1 <= budget["max_pilots"] <= 3)
            or type(budget.get("confirmation_runs")) is not int
            or budget["confirmation_runs"] < 5
        ):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "ExperimentCard budget violates frozen v1.1 limits")
        _require_nonempty_str(self.adopt_rule, "adopt_rule")
        _require_nonempty_str(self.no_go_rule, "no_go_rule")

        payload = {
            "schema_version": self.schema_version,
            "study_id": self.study_id,
            "question": self.question,
            "hypothesis": self.hypothesis,
            "selected_branch": self.selected_branch,
            "candidate_id": self.candidate_id,
            "reference_config_digest": self.reference_config_digest,
            "primary_metric": self.primary_metric,
            "guardrails": list(self.guardrails),
            "tuning_suite": self.tuning_suite,
            "tuning_suite_digest": self.tuning_suite_digest,
            "held_out_suite": self.held_out_suite,
            "held_out_suite_digest": self.held_out_suite_digest,
            "search_space": self.search_space,
            "budget": budget,
            "adopt_rule": self.adopt_rule,
            "no_go_rule": self.no_go_rule,
        }
        digest_val = _check_or_compute_digest(payload, self.card_digest, "card_digest")
        object.__setattr__(self, "guardrails", tuple(self.guardrails))
        object.__setattr__(self, "card_digest", digest_val)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "study_id": self.study_id,
            "question": self.question,
            "hypothesis": self.hypothesis,
            "selected_branch": self.selected_branch,
            "candidate_id": self.candidate_id,
            "reference_config_digest": self.reference_config_digest,
            "primary_metric": self.primary_metric,
            "guardrails": list(self.guardrails),
            "tuning_suite": self.tuning_suite,
            "tuning_suite_digest": self.tuning_suite_digest,
            "held_out_suite": self.held_out_suite,
            "held_out_suite_digest": self.held_out_suite_digest,
            "search_space": dict(self.search_space),
            "budget": dict(self.budget),
            "adopt_rule": self.adopt_rule,
            "no_go_rule": self.no_go_rule,
            "card_digest": self.card_digest,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ExperimentCard:
        required = {
            "schema_version",
            "study_id",
            "question",
            "hypothesis",
            "selected_branch",
            "candidate_id",
            "reference_config_digest",
            "primary_metric",
            "guardrails",
            "tuning_suite",
            "tuning_suite_digest",
            "held_out_suite",
            "held_out_suite_digest",
            "search_space",
            "budget",
            "adopt_rule",
            "no_go_rule",
            "card_digest",
        }
        if set(raw.keys()) != required:
            raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "ExperimentCard fields do not match schema v1")
        guardrails = raw["guardrails"]
        if not isinstance(guardrails, (list, tuple)):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "ExperimentCard guardrails must be a list")
        return cls(
            schema_version=raw["schema_version"],
            study_id=raw["study_id"],
            question=raw["question"],
            hypothesis=raw["hypothesis"],
            selected_branch=raw["selected_branch"],
            candidate_id=raw["candidate_id"],
            reference_config_digest=raw["reference_config_digest"],
            primary_metric=raw["primary_metric"],
            guardrails=tuple(guardrails),
            tuning_suite=raw["tuning_suite"],
            tuning_suite_digest=raw["tuning_suite_digest"],
            held_out_suite=raw["held_out_suite"],
            held_out_suite_digest=raw["held_out_suite_digest"],
            search_space=raw["search_space"],
            budget=raw["budget"],
            adopt_rule=raw["adopt_rule"],
            no_go_rule=raw["no_go_rule"],
            card_digest=raw["card_digest"],
        )


@dataclass(frozen=True, slots=True)
class CandidateStudyManifestV1:
    """Immutable run-plan binding SelectionManifest, ExperimentCard, configs, and suites."""

    study_id: str
    selected_branch: str
    candidate_id: str
    selection_manifest_digest: str
    experiment_card_digest: str
    reference_config_digest: str
    candidate_config_digest: str
    tuning_suite_digest: str
    held_out_suite_digest: str
    hardware_class: str
    budget: dict[str, Any]
    schema_version: int = 1
    study_digest: str = ""

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "unsupported CandidateStudyManifestV1 schema_version")
        _require_nonempty_str(self.study_id, "study_id")
        if self.selected_branch is None or self.selected_branch not in VALID_M7_BRANCHES:
            raise IllmError(
                ErrorCode.UNSUPPORTED,
                f"CandidateStudyManifestV1 requires a non-null M7 branch, got {self.selected_branch!r}",
            )
        _require_nonempty_str(self.candidate_id, "candidate_id")
        for digest_field in (
            "selection_manifest_digest",
            "experiment_card_digest",
            "reference_config_digest",
            "candidate_config_digest",
            "tuning_suite_digest",
            "held_out_suite_digest",
        ):
            _require_hex64(getattr(self, digest_field), digest_field)
        _require_nonempty_str(self.hardware_class, "hardware_class")
        _require_mapping(self.budget, "budget")

        payload = {
            "schema_version": self.schema_version,
            "study_id": self.study_id,
            "selected_branch": self.selected_branch,
            "candidate_id": self.candidate_id,
            "selection_manifest_digest": self.selection_manifest_digest,
            "experiment_card_digest": self.experiment_card_digest,
            "reference_config_digest": self.reference_config_digest,
            "candidate_config_digest": self.candidate_config_digest,
            "tuning_suite_digest": self.tuning_suite_digest,
            "held_out_suite_digest": self.held_out_suite_digest,
            "hardware_class": self.hardware_class,
            "budget": self.budget,
        }
        digest_val = _check_or_compute_digest(payload, self.study_digest, "study_digest")
        object.__setattr__(self, "study_digest", digest_val)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "study_id": self.study_id,
            "selected_branch": self.selected_branch,
            "candidate_id": self.candidate_id,
            "selection_manifest_digest": self.selection_manifest_digest,
            "experiment_card_digest": self.experiment_card_digest,
            "reference_config_digest": self.reference_config_digest,
            "candidate_config_digest": self.candidate_config_digest,
            "tuning_suite_digest": self.tuning_suite_digest,
            "held_out_suite_digest": self.held_out_suite_digest,
            "hardware_class": self.hardware_class,
            "budget": dict(self.budget),
            "study_digest": self.study_digest,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> CandidateStudyManifestV1:
        required = {
            "schema_version",
            "study_id",
            "selected_branch",
            "candidate_id",
            "selection_manifest_digest",
            "experiment_card_digest",
            "reference_config_digest",
            "candidate_config_digest",
            "tuning_suite_digest",
            "held_out_suite_digest",
            "hardware_class",
            "budget",
            "study_digest",
        }
        if set(raw.keys()) != required:
            raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "CandidateStudyManifestV1 fields do not match schema v1")
        return cls(
            schema_version=raw["schema_version"],
            study_id=raw["study_id"],
            selected_branch=raw["selected_branch"],
            candidate_id=raw["candidate_id"],
            selection_manifest_digest=raw["selection_manifest_digest"],
            experiment_card_digest=raw["experiment_card_digest"],
            reference_config_digest=raw["reference_config_digest"],
            candidate_config_digest=raw["candidate_config_digest"],
            tuning_suite_digest=raw["tuning_suite_digest"],
            held_out_suite_digest=raw["held_out_suite_digest"],
            hardware_class=raw["hardware_class"],
            budget=raw["budget"],
            study_digest=raw["study_digest"],
        )


@dataclass(frozen=True, slots=True)
class OptimizationOutcomeRecord:
    """Immutable DecisionRecord recording final NoCandidate / Adopt / No-go outcome."""

    selected_branch: str | None
    candidate_id: str | None
    outcome: str
    recommended_config_path: str
    revisit_trigger: dict[str, Any]
    evidence_digests: dict[str, str]
    schema_version: int = 1
    outcome_digest: str = ""

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "unsupported OptimizationOutcomeRecord schema_version")
        if self.outcome not in VALID_OUTCOMES:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, f"invalid outcome {self.outcome!r}")
        if self.selected_branch is None:
            if self.outcome != "NoCandidate" or self.candidate_id is not None:
                raise IllmError(ErrorCode.INVALID_ARGUMENT, "selected_branch=None requires outcome='NoCandidate' and candidate_id=None")
        else:
            if self.selected_branch not in VALID_M7_BRANCHES:
                raise IllmError(ErrorCode.UNSUPPORTED, f"invalid selected_branch {self.selected_branch!r}")
            if self.outcome not in {"Adopt", "No-go"}:
                raise IllmError(ErrorCode.INVALID_ARGUMENT, "non-null selected_branch requires outcome in {'Adopt', 'No-go'}")
            _require_nonempty_str(self.candidate_id, "candidate_id")

        _require_nonempty_str(self.recommended_config_path, "recommended_config_path")
        if self.outcome in {"NoCandidate", "No-go"} and self.recommended_config_path != "examples/v1.1/reference.yaml":
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                f"{self.outcome} requires recommended_config_path='examples/v1.1/reference.yaml'",
            )
        _require_mapping(self.revisit_trigger, "revisit_trigger")
        ev = _require_mapping(self.evidence_digests, "evidence_digests")
        for key, val in ev.items():
            _require_hex64(val, f"evidence_digests.{key}")

        payload = {
            "schema_version": self.schema_version,
            "selected_branch": self.selected_branch,
            "candidate_id": self.candidate_id,
            "outcome": self.outcome,
            "recommended_config_path": self.recommended_config_path,
            "revisit_trigger": self.revisit_trigger,
            "evidence_digests": ev,
        }
        digest_val = _check_or_compute_digest(payload, self.outcome_digest, "outcome_digest")
        object.__setattr__(self, "outcome_digest", digest_val)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "selected_branch": self.selected_branch,
            "candidate_id": self.candidate_id,
            "outcome": self.outcome,
            "recommended_config_path": self.recommended_config_path,
            "revisit_trigger": dict(self.revisit_trigger),
            "evidence_digests": dict(self.evidence_digests),
            "outcome_digest": self.outcome_digest,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> OptimizationOutcomeRecord:
        required = {
            "schema_version",
            "selected_branch",
            "candidate_id",
            "outcome",
            "recommended_config_path",
            "revisit_trigger",
            "evidence_digests",
            "outcome_digest",
        }
        if set(raw.keys()) != required:
            raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "OptimizationOutcomeRecord fields do not match schema v1")
        return cls(
            schema_version=raw["schema_version"],
            selected_branch=raw["selected_branch"],
            candidate_id=raw["candidate_id"],
            outcome=raw["outcome"],
            recommended_config_path=raw["recommended_config_path"],
            revisit_trigger=raw["revisit_trigger"],
            evidence_digests=raw["evidence_digests"],
            outcome_digest=raw["outcome_digest"],
        )


def verify_selection_manifest(path: Path) -> SelectionManifest:
    """Load and validate a SelectionManifest file fail-closed."""
    return SelectionManifest.from_dict(_read_yaml_or_json_object(path, label="selection_manifest"))


def verify_no_candidate_proof(path: Path) -> NoCandidateProof:
    """Load and validate a NoCandidateProof file fail-closed."""
    return NoCandidateProof.from_dict(_read_yaml_or_json_object(path, label="no_candidate_proof"))


def verify_experiment_card(path: Path) -> ExperimentCard:
    """Load and validate an ExperimentCard JSON-in-YAML file fail-closed."""
    return ExperimentCard.from_dict(_read_yaml_or_json_object(path, label="experiment_card"))


def verify_candidate_study_manifest(path: Path) -> CandidateStudyManifestV1:
    """Load and validate a CandidateStudyManifestV1 file fail-closed."""
    return CandidateStudyManifestV1.from_dict(_read_yaml_or_json_object(path, label="candidate_study_manifest"))


def verify_optimization_outcome(path: Path) -> OptimizationOutcomeRecord:
    """Load and validate an OptimizationOutcomeRecord file fail-closed."""
    return OptimizationOutcomeRecord.from_dict(_read_yaml_or_json_object(path, label="optimization_outcome"))
