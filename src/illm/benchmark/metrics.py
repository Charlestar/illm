"""Torch-free v1.1.0 benchmark metric registry, aggregation, bootstrap CI, and Adopt/No-go gate."""

from __future__ import annotations

import math
import random
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from illm.canonical import canonical_json_bytes, sha256_json
from illm.domain.errors import ErrorCode, IllmError, TERMINAL_OUTCOMES
from illm.metrics.registry import METRIC_IDS, metric_registry

__all__ = [
    "ALL_STUDY_METRIC_IDS",
    "EXTRA_STUDY_METRIC_IDS",
    "NON_CLIENT_CANCELLATION_REASONS",
    "PRIMARY_METRIC_ID",
    "STUDY_GUARDRAIL_IDS",
    "STUDY_METRIC_REGISTRY_ID",
    "StudyRequestRecord",
    "bootstrap_median_ci",
    "bootstrap_relative_improvement_ci",
    "compute_accepted_failure_rate",
    "compute_median",
    "compute_nearest_rank_p99",
    "compute_request_goodput",
    "evaluate_adopt_or_nogo",
    "study_metric_registry",
    "study_registry_digest",
    "summarize_run_metrics",
    "validate_study_metric_registry",
]

STUDY_METRIC_REGISTRY_ID = "illm.study-metric-registry.v1"
PRIMARY_METRIC_ID = "illm.benchmark.request_goodput.slo.v1"

EXTRA_STUDY_METRIC_IDS: tuple[str, ...] = (
    "illm.benchmark.request_goodput.slo.v1",
    "illm.correctness.request_result.v1",
    "illm.gpu.memory.peak_bytes.v1",
    "illm.request.terminal.failure_rate.accepted_request_weighted.v1",
)

ALL_STUDY_METRIC_IDS: tuple[str, ...] = (*METRIC_IDS, *EXTRA_STUDY_METRIC_IDS)

STUDY_GUARDRAIL_IDS: tuple[str, ...] = (
    "illm.correctness.request_result.v1",
    "illm.server.ttft.request_weighted.p99.v1",
    "illm.server.itl.token_weighted.p99.v1",
    "illm.client.e2e.request_weighted.p99.v1",
    "illm.gpu.memory.peak_bytes.v1",
    "illm.request.terminal.failure_rate.accepted_request_weighted.v1",
)

NON_CLIENT_CANCELLATION_REASONS: frozenset[str] = frozenset({
    "http-deadline-exceeded",
    "cli-deadline-exceeded",
    "slow-consumer-backpressure",
    "deadline-exceeded",
    "admission-timeout",
    "engine-shutdown",
    "engine-internal-cancel",
})


def _build_study_registry() -> dict[str, Any]:
    base = metric_registry()
    base_metrics = list(base["metrics"]) if isinstance(base["metrics"], list) else []
    extra_metrics: list[dict[str, Any]] = [
        {
            "id": "illm.benchmark.request_goodput.slo.v1",
            "stability": "experimental",
            "kind": "throughput_slo",
            "unit": "req/s",
            "measurement_boundary": "accepted FINISHED requests meeting all pre-registered correctness and latency SLO bounds divided by run wall seconds",
            "aggregation": {"kind": "ratio", "numerator": "slo_passing_finished_requests", "denominator": "wall_time_s"},
            "weighting": "request",
            "denominator": "run wall time seconds with all accepted requests retained in accounting",
            "censor_rule": "failed, timed-out, cancelled, and SLO-violating requests contribute 0 to numerator",
            "outcome_stratified": False,
        },
        {
            "id": "illm.correctness.request_result.v1",
            "stability": "experimental",
            "kind": "correctness_gate",
            "unit": "ratio",
            "measurement_boundary": "per-request differential/sampling/terminal correctness pass ratio over accepted requests",
            "aggregation": {"kind": "ratio", "numerator": "correct_requests", "denominator": "accepted_requests"},
            "weighting": "request",
            "denominator": "all accepted requests",
            "censor_rule": "any non-FINISHED or failed correctness check fails correctness gate",
            "outcome_stratified": False,
        },
        {
            "id": "illm.gpu.memory.peak_bytes.v1",
            "stability": "experimental",
            "kind": "resource_peak",
            "unit": "bytes",
            "measurement_boundary": "maximum GPU memory allocated/reserved bytes measured across run",
            "aggregation": {"kind": "max"},
            "weighting": "run",
            "denominator": "run",
            "censor_rule": "0 permitted on CPU-only fixture runs",
            "outcome_stratified": False,
        },
        {
            "id": "illm.request.terminal.failure_rate.accepted_request_weighted.v1",
            "stability": "experimental",
            "kind": "failure_rate",
            "unit": "ratio",
            "measurement_boundary": "(FAILED + DEADLINE_EXCEEDED + non_client_cancelled_CANCELLED) / accepted_requests",
            "aggregation": {"kind": "ratio", "numerator": "failed_plus_deadline_plus_non_client_cancelled", "denominator": "accepted_requests"},
            "weighting": "request",
            "denominator": "all accepted requests (non-client cancellations are never excluded from accepted_requests)",
            "censor_rule": "pre-accept rejections excluded from accepted_requests; non-client cancellations counted in numerator and denominator",
            "outcome_stratified": True,
        },
    ]
    return {
        "schema_version": 1,
        "registry_id": STUDY_METRIC_REGISTRY_ID,
        "base_registry_id": base["registry_id"],
        "base_registry_digest": sha256_json(base),
        "stability": "experimental",
        "metrics": [*base_metrics, *extra_metrics],
    }


_STUDY_REGISTRY: dict[str, Any] = _build_study_registry()


def study_metric_registry() -> dict[str, Any]:
    """Return an independent copy of the v1.1 study metric registry."""
    return deepcopy(_STUDY_REGISTRY)


def study_registry_digest() -> str:
    """Return the canonical SHA-256 digest of ``illm.study-metric-registry.v1``."""
    return sha256_json(_STUDY_REGISTRY)


def validate_study_metric_registry(value: Mapping[str, Any]) -> None:
    """Fail closed unless *value* matches ``illm.study-metric-registry.v1``."""
    if not isinstance(value, Mapping):
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "study metric registry must be a mapping")
    try:
        encoded = canonical_json_bytes(dict(value))
    except (TypeError, ValueError) as exc:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "study metric registry is not canonical JSON") from exc
    if encoded != canonical_json_bytes(_STUDY_REGISTRY):
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            "study metric registry does not match illm.study-metric-registry.v1",
        )


def _require_positive_finite(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise IllmError(ErrorCode.INVALID_ARGUMENT, f"{field_name} must be a positive number")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, f"{field_name} must be finite and > 0")
    return result


def _require_nonneg_finite(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise IllmError(ErrorCode.INVALID_ARGUMENT, f"{field_name} must be a non-negative number")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, f"{field_name} must be finite and >= 0")
    return result


@dataclass(frozen=True, slots=True)
class StudyRequestRecord:
    """Per-request timing, outcome, cancellation, and correctness observation."""

    request_id: str
    accepted: bool
    outcome: str | None = None
    cancel_reason: str | None = None
    is_non_client_cancellation: bool | None = None
    ttft_s: float | None = None
    itl_s: tuple[float, ...] = ()
    tpot_s: float | None = None
    server_e2e_s: float | None = None
    client_e2e_s: float | None = None
    correctness_passed: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id.strip():
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "request_id must be a non-empty string")
        if type(self.accepted) is not bool:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "accepted must be bool")
        if type(self.correctness_passed) is not bool:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "correctness_passed must be bool")
        if self.is_non_client_cancellation is not None and type(self.is_non_client_cancellation) is not bool:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "is_non_client_cancellation must be bool or None")
        if not self.accepted:
            if self.outcome is not None:
                raise IllmError(ErrorCode.INVALID_ARGUMENT, "pre-accept rejected record must have outcome=None")
        else:
            if self.outcome not in TERMINAL_OUTCOMES:
                raise IllmError(
                    ErrorCode.INVALID_ARGUMENT,
                    f"accepted record requires outcome in {TERMINAL_OUTCOMES}, got {self.outcome!r}",
                )
        for field_name in ("ttft_s", "tpot_s", "server_e2e_s", "client_e2e_s"):
            raw_val = getattr(self, field_name)
            if raw_val is not None:
                object.__setattr__(self, field_name, _require_nonneg_finite(raw_val, field_name))
        if not isinstance(self.itl_s, tuple):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "itl_s must be a tuple of floats")
        cleaned_itl = tuple(_require_nonneg_finite(item, "itl_s[]") for item in self.itl_s)
        object.__setattr__(self, "itl_s", cleaned_itl)

    @property
    def non_client_cancelled(self) -> bool:
        """Return True iff this accepted request was CANCELLED for a non-client reason."""
        if not self.accepted or self.outcome != "CANCELLED":
            return False
        if self.is_non_client_cancellation is not None:
            return self.is_non_client_cancellation
        if self.cancel_reason is None:
            return False
        return self.cancel_reason in NON_CLIENT_CANCELLATION_REASONS


def compute_accepted_failure_rate(records: Sequence[StudyRequestRecord]) -> dict[str, Any]:
    """Compute ``illm.request.terminal.failure_rate.accepted_request_weighted.v1``.

    Counts ``FAILED``, ``DEADLINE_EXCEEDED``, and non-client cancellations
    (such as ``http-deadline-exceeded``, ``cli-deadline-exceeded``, and
    ``slow-consumer-backpressure``) in the numerator while keeping ALL accepted
    requests in the ``accepted_requests`` denominator.
    """
    accepted_records = [rec for rec in records if rec.accepted]
    accepted_requests = len(accepted_records)
    preaccept_rejected = len(records) - accepted_requests

    finished_count = 0
    failed_count = 0
    deadline_exceeded_count = 0
    non_client_cancelled_count = 0
    client_cancelled_count = 0

    for rec in accepted_records:
        if rec.outcome == "FINISHED":
            finished_count += 1
        elif rec.outcome == "FAILED":
            failed_count += 1
        elif rec.outcome == "DEADLINE_EXCEEDED":
            deadline_exceeded_count += 1
        elif rec.outcome == "CANCELLED":
            if rec.non_client_cancelled:
                non_client_cancelled_count += 1
            else:
                client_cancelled_count += 1

    failure_numerator = failed_count + deadline_exceeded_count + non_client_cancelled_count
    failure_rate = (failure_numerator / accepted_requests) if accepted_requests > 0 else 0.0
    return {
        "metric_id": "illm.request.terminal.failure_rate.accepted_request_weighted.v1",
        "offered_requests": len(records),
        "preaccept_rejected": preaccept_rejected,
        "accepted_requests": accepted_requests,
        "finished_count": finished_count,
        "failed_count": failed_count,
        "deadline_exceeded_count": deadline_exceeded_count,
        "non_client_cancelled_count": non_client_cancelled_count,
        "client_cancelled_count": client_cancelled_count,
        "failure_numerator": failure_numerator,
        "failure_rate": failure_rate,
    }


def compute_request_goodput(
    records: Sequence[StudyRequestRecord],
    *,
    wall_time_s: float,
    slo_ttft_s: float | None = None,
    slo_itl_s: float | None = None,
    slo_e2e_s: float | None = None,
    slo_client_e2e_s: float | None = None,
) -> dict[str, Any]:
    """Compute ``illm.benchmark.request_goodput.slo.v1`` over accepted requests."""
    wall_s = _require_positive_finite(wall_time_s, "wall_time_s")
    if slo_ttft_s is not None:
        slo_ttft_s = _require_positive_finite(slo_ttft_s, "slo_ttft_s")
    if slo_itl_s is not None:
        slo_itl_s = _require_positive_finite(slo_itl_s, "slo_itl_s")
    if slo_e2e_s is not None:
        slo_e2e_s = _require_positive_finite(slo_e2e_s, "slo_e2e_s")
    if slo_client_e2e_s is not None:
        slo_client_e2e_s = _require_positive_finite(slo_client_e2e_s, "slo_client_e2e_s")

    accepted_records = [rec for rec in records if rec.accepted]
    slo_passing_finished = 0
    finished_count = 0

    for rec in accepted_records:
        if rec.outcome != "FINISHED":
            continue
        finished_count += 1
        if not rec.correctness_passed:
            continue
        if slo_ttft_s is not None and (rec.ttft_s is None or rec.ttft_s > slo_ttft_s):
            continue
        if slo_itl_s is not None and any(interval > slo_itl_s for interval in rec.itl_s):
            continue
        if slo_e2e_s is not None and (rec.server_e2e_s is None or rec.server_e2e_s > slo_e2e_s):
            continue
        if slo_client_e2e_s is not None and (rec.client_e2e_s is None or rec.client_e2e_s > slo_client_e2e_s):
            continue
        slo_passing_finished += 1

    goodput_rps = slo_passing_finished / wall_s
    return {
        "metric_id": PRIMARY_METRIC_ID,
        "unit": "req/s",
        "wall_time_s": wall_s,
        "accepted_requests": len(accepted_records),
        "finished_requests": finished_count,
        "slo_passing_finished": slo_passing_finished,
        "goodput_rps": goodput_rps,
    }


def compute_nearest_rank_p99(values: Sequence[float]) -> float | None:
    """Compute exact nearest-rank p99 (``ceil(0.99 * N)``) without interpolation."""
    if not values:
        return None
    cleaned = sorted(_require_nonneg_finite(v, "sample") for v in values)
    rank = (99 * len(cleaned) + 99) // 100
    return cleaned[rank - 1]


def compute_median(values: Sequence[float]) -> float:
    """Compute exact median of a non-empty sequence of finite numbers."""
    if not values:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "cannot compute median of empty sequence")
    cleaned = sorted(float(v) for v in values)
    for item in cleaned:
        if not math.isfinite(item):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "median input contains non-finite value")
    n = len(cleaned)
    mid = n // 2
    if n % 2 == 1:
        return cleaned[mid]
    return 0.5 * (cleaned[mid - 1] + cleaned[mid])


def bootstrap_median_ci(
    values: Sequence[float],
    *,
    seed: int = 20270101,
    num_resamples: int = 2000,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Compute deterministic seeded percentile bootstrap CI for the sample median."""
    if not values:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "bootstrap_median_ci requires at least 1 value")
    if type(seed) is not int:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "seed must be an integer")
    if type(num_resamples) is not int or num_resamples < 100:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "num_resamples must be an integer >= 100")
    if isinstance(confidence, bool) or not (0.5 < float(confidence) < 1.0):
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "confidence must be in (0.5, 1.0)")

    cleaned = [float(v) for v in values]
    for item in cleaned:
        if not math.isfinite(item):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "bootstrap input contains non-finite value")

    observed_median = compute_median(cleaned)
    rng = random.Random(seed)
    n = len(cleaned)
    boot_medians: list[float] = []
    for _ in range(num_resamples):
        resample = [cleaned[rng.randrange(n)] for _ in range(n)]
        boot_medians.append(compute_median(resample))
    boot_medians.sort()

    alpha = 1.0 - float(confidence)
    lo_idx = max(0, int(math.floor((alpha / 2.0) * num_resamples)))
    hi_idx = min(num_resamples - 1, int(math.ceil((1.0 - alpha / 2.0) * num_resamples)) - 1)
    return {
        "n": n,
        "seed": seed,
        "num_resamples": num_resamples,
        "confidence": float(confidence),
        "median": observed_median,
        "ci_low": boot_medians[lo_idx],
        "ci_high": boot_medians[hi_idx],
    }


def bootstrap_relative_improvement_ci(
    reference_values: Sequence[float],
    candidate_values: Sequence[float],
    *,
    higher_is_better: bool = True,
    seed: int = 20270101,
    num_resamples: int = 2000,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Compute deterministic seeded bootstrap 95% CI on relative median improvement (%).

    Positive percentages always represent improvement:
    - If ``higher_is_better`` is True (e.g. goodput): ``(cand - ref) / ref * 100``.
    - If ``higher_is_better`` is False (e.g. latency): ``(ref - cand) / ref * 100``.
    """
    if not reference_values or not candidate_values:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "reference_values and candidate_values must be non-empty")
    if type(seed) is not int:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "seed must be an integer")
    if type(num_resamples) is not int or num_resamples < 100:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "num_resamples must be an integer >= 100")
    if isinstance(confidence, bool) or not (0.5 < float(confidence) < 1.0):
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "confidence must be in (0.5, 1.0)")

    ref_clean = [_require_positive_finite(v, "reference_values[]") for v in reference_values]
    cand_clean = [_require_nonneg_finite(v, "candidate_values[]") for v in candidate_values]

    def _rel_pct(ref_med: float, cand_med: float) -> float:
        if higher_is_better:
            return ((cand_med - ref_med) / ref_med) * 100.0
        return ((ref_med - cand_med) / ref_med) * 100.0

    ref_median = compute_median(ref_clean)
    cand_median = compute_median(cand_clean)
    observed_pct = _rel_pct(ref_median, cand_median)

    rng = random.Random(seed)
    n_ref = len(ref_clean)
    n_cand = len(cand_clean)
    boot_pcts: list[float] = []
    for _ in range(num_resamples):
        r_sample = [ref_clean[rng.randrange(n_ref)] for _ in range(n_ref)]
        c_sample = [cand_clean[rng.randrange(n_cand)] for _ in range(n_cand)]
        boot_pcts.append(_rel_pct(compute_median(r_sample), compute_median(c_sample)))
    boot_pcts.sort()

    alpha = 1.0 - float(confidence)
    lo_idx = max(0, int(math.floor((alpha / 2.0) * num_resamples)))
    hi_idx = min(num_resamples - 1, int(math.ceil((1.0 - alpha / 2.0) * num_resamples)) - 1)
    return {
        "seed": seed,
        "num_resamples": num_resamples,
        "confidence": float(confidence),
        "higher_is_better": higher_is_better,
        "reference_median": ref_median,
        "candidate_median": cand_median,
        "median_improvement_pct": observed_pct,
        "ci_low_pct": boot_pcts[lo_idx],
        "ci_high_pct": boot_pcts[hi_idx],
    }


def summarize_run_metrics(
    records: Sequence[StudyRequestRecord],
    *,
    wall_time_s: float,
    peak_gpu_bytes: int = 0,
    slo_ttft_s: float | None = None,
    slo_itl_s: float | None = None,
    slo_e2e_s: float | None = None,
    slo_client_e2e_s: float | None = None,
) -> dict[str, Any]:
    """Summarize all v1.1 study metrics for a single benchmark run."""
    if type(peak_gpu_bytes) is not int or peak_gpu_bytes < 0:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "peak_gpu_bytes must be a non-negative integer")
    accepted = [rec for rec in records if rec.accepted]
    ttft_samples = [rec.ttft_s for rec in accepted if rec.ttft_s is not None]
    itl_samples = [val for rec in accepted for val in rec.itl_s]
    tpot_samples = [rec.tpot_s for rec in accepted if rec.tpot_s is not None]
    server_e2e_samples = [rec.server_e2e_s for rec in accepted if rec.server_e2e_s is not None]
    client_e2e_samples = [rec.client_e2e_s for rec in accepted if rec.client_e2e_s is not None]

    correct_count = sum(1 for rec in accepted if rec.correctness_passed and rec.outcome == "FINISHED")
    correctness_rate = (correct_count / len(accepted)) if accepted else 0.0

    goodput = compute_request_goodput(
        records,
        wall_time_s=wall_time_s,
        slo_ttft_s=slo_ttft_s,
        slo_itl_s=slo_itl_s,
        slo_e2e_s=slo_e2e_s,
        slo_client_e2e_s=slo_client_e2e_s,
    )
    failure = compute_accepted_failure_rate(records)

    return {
        "schema_version": 1,
        "registry_id": STUDY_METRIC_REGISTRY_ID,
        "registry_digest": study_registry_digest(),
        "wall_time_s": goodput["wall_time_s"],
        "request_totals": {
            "offered": len(records),
            "accepted": len(accepted),
            "preaccept": len(records) - len(accepted),
            "finished": goodput["finished_requests"],
            "slo_passing_finished": goodput["slo_passing_finished"],
        },
        "metrics": {
            "illm.benchmark.request_goodput.slo.v1": goodput["goodput_rps"],
            "illm.correctness.request_result.v1": correctness_rate,
            "illm.server.ttft.request_weighted.p99.v1": compute_nearest_rank_p99(ttft_samples),
            "illm.server.itl.token_weighted.p99.v1": compute_nearest_rank_p99(itl_samples),
            "illm.server.tpot.request_weighted.p99.v1": compute_nearest_rank_p99(tpot_samples),
            "illm.server.e2e.request_weighted.p99.v1": compute_nearest_rank_p99(server_e2e_samples),
            "illm.client.e2e.request_weighted.p99.v1": compute_nearest_rank_p99(client_e2e_samples),
            "illm.gpu.memory.peak_bytes.v1": peak_gpu_bytes,
            "illm.request.terminal.failure_rate.accepted_request_weighted.v1": failure["failure_rate"],
        },
        "failure_breakdown": failure,
    }


def _check_latency_guardrail(
    *,
    metric_id: str,
    ref_runs: Sequence[Mapping[str, Any]],
    cand_runs: Sequence[Mapping[str, Any]],
    max_regression_pct: float,
) -> dict[str, Any]:
    ref_vals = [float(r["metrics"][metric_id]) for r in ref_runs if r["metrics"].get(metric_id) is not None]
    cand_vals = [float(r["metrics"][metric_id]) for r in cand_runs if r["metrics"].get(metric_id) is not None]
    if not ref_vals and not cand_vals:
        return {"metric_id": metric_id, "passed": True, "reason": "no_samples"}
    if not ref_vals or not cand_vals:
        return {"metric_id": metric_id, "passed": False, "reason": "missing_samples"}
    ref_med = compute_median(ref_vals)
    cand_med = compute_median(cand_vals)
    allowed_max = ref_med * (1.0 + max_regression_pct / 100.0)
    passed = cand_med <= allowed_max
    return {
        "metric_id": metric_id,
        "reference_median_s": ref_med,
        "candidate_median_s": cand_med,
        "allowed_max_s": allowed_max,
        "passed": passed,
        "reason": "ok" if passed else "p99_regression_exceeded",
    }


def evaluate_adopt_or_nogo(
    *,
    reference_runs: Sequence[Mapping[str, Any]],
    candidate_runs: Sequence[Mapping[str, Any]],
    min_improvement_pct: float = 10.0,
    noise_floor_pct: float = 0.0,
    max_latency_regression_pct: float = 5.0,
    max_failure_rate: float = 0.0,
    memory_budget_bytes: int | None = None,
    max_memory_overhead_bytes: int | None = None,
    capacity_unchanged: bool = True,
    seed: int = 20270101,
    num_resamples: int = 2000,
) -> dict[str, Any]:
    """Mechanically decide ``Adopt`` vs ``No-go`` from held-out confirmation runs.

    Requires:
    1. At least 5 reference and 5 candidate runs (per ExperimentCard budget).
    2. Median ``illm.benchmark.request_goodput.slo.v1`` improvement >= ``min_improvement_pct`` (default 10%).
    3. 95% bootstrap CI lower bound strictly above ``noise_floor_pct`` (and > 0%).
    4. All 6 frozen guardrails passing + ``capacity_unchanged is True``.
    """
    if not reference_runs or not candidate_runs:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "reference_runs and candidate_runs must be non-empty")
    if len(reference_runs) < 5 or len(candidate_runs) < 5:
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            "held-out confirmation requires at least 5 reference and 5 candidate runs",
            {"reference_runs": len(reference_runs), "candidate_runs": len(candidate_runs)},
        )
    if type(capacity_unchanged) is not bool:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "capacity_unchanged must be bool")
    _require_nonneg_finite(min_improvement_pct, "min_improvement_pct")
    _require_nonneg_finite(noise_floor_pct, "noise_floor_pct")
    _require_nonneg_finite(max_latency_regression_pct, "max_latency_regression_pct")
    _require_nonneg_finite(max_failure_rate, "max_failure_rate")

    ref_goodput = [_require_nonneg_finite(run["metrics"][PRIMARY_METRIC_ID], "reference_goodput[]") for run in reference_runs]
    cand_goodput = [_require_nonneg_finite(run["metrics"][PRIMARY_METRIC_ID], "candidate_goodput[]") for run in candidate_runs]

    reasons: list[str] = []
    if all(val > 0.0 for val in ref_goodput):
        ci = bootstrap_relative_improvement_ci(
            ref_goodput,
            cand_goodput,
            higher_is_better=True,
            seed=seed,
            num_resamples=num_resamples,
        )
        improvement_met = ci["median_improvement_pct"] >= min_improvement_pct
        if not improvement_met:
            reasons.append(
                f"median {PRIMARY_METRIC_ID} improvement {ci['median_improvement_pct']:.2f}% < {min_improvement_pct:.2f}%"
            )

        ci_above_noise = ci["ci_low_pct"] > max(0.0, noise_floor_pct)
        if not ci_above_noise:
            reasons.append(
                f"95% CI lower bound {ci['ci_low_pct']:.2f}% is not strictly above noise floor {max(0.0, noise_floor_pct):.2f}%"
            )
    else:
        ref_median = compute_median(ref_goodput)
        cand_median = compute_median(cand_goodput)
        ci = {
            "seed": seed,
            "num_resamples": num_resamples,
            "confidence": 0.95,
            "higher_is_better": True,
            "reference_median": ref_median,
            "candidate_median": cand_median,
            "median_improvement_pct": 0.0,
            "ci_low_pct": 0.0,
            "ci_high_pct": 0.0,
            "zero_baseline_goodput": True,
        }
        improvement_met = False
        ci_above_noise = False
        reasons.append(
            f"reference {PRIMARY_METRIC_ID} includes 0.0 req/s under frozen SLO (median={ref_median:.4f}); relative improvement undefined"
        )

    # Guardrail 1: correctness == 1.0 across all candidate runs
    cand_correctness = [float(run["metrics"]["illm.correctness.request_result.v1"]) for run in candidate_runs]
    correctness_pass = all(val == 1.0 for val in cand_correctness)
    if not correctness_pass:
        reasons.append("correctness guardrail failed on at least one candidate run")

    # Guardrails 2-4: TTFT p99, ITL p99, Client E2E p99
    ttft_guard = _check_latency_guardrail(
        metric_id="illm.server.ttft.request_weighted.p99.v1",
        ref_runs=reference_runs,
        cand_runs=candidate_runs,
        max_regression_pct=max_latency_regression_pct,
    )
    itl_guard = _check_latency_guardrail(
        metric_id="illm.server.itl.token_weighted.p99.v1",
        ref_runs=reference_runs,
        cand_runs=candidate_runs,
        max_regression_pct=max_latency_regression_pct,
    )
    client_e2e_guard = _check_latency_guardrail(
        metric_id="illm.client.e2e.request_weighted.p99.v1",
        ref_runs=reference_runs,
        cand_runs=candidate_runs,
        max_regression_pct=max_latency_regression_pct,
    )
    for guard in (ttft_guard, itl_guard, client_e2e_guard):
        if not guard["passed"]:
            reasons.append(f"latency guardrail failed for {guard['metric_id']}: {guard['reason']}")

    # Guardrail 5: peak GPU memory <= budget and within overhead limit + unchanged KV capacity
    ref_peak = max(int(run["metrics"]["illm.gpu.memory.peak_bytes.v1"]) for run in reference_runs)
    cand_peak = max(int(run["metrics"]["illm.gpu.memory.peak_bytes.v1"]) for run in candidate_runs)
    mem_ok = capacity_unchanged
    if not capacity_unchanged:
        reasons.append("candidate changed KV capacity")
    if memory_budget_bytes is not None and cand_peak > memory_budget_bytes:
        mem_ok = False
        reasons.append(f"candidate peak GPU memory {cand_peak} exceeds budget {memory_budget_bytes}")
    if max_memory_overhead_bytes is not None and (cand_peak - ref_peak) > max_memory_overhead_bytes:
        mem_ok = False
        reasons.append(f"candidate GPU memory delta {cand_peak - ref_peak} exceeds limit {max_memory_overhead_bytes}")
    mem_guard = {
        "metric_id": "illm.gpu.memory.peak_bytes.v1",
        "reference_peak_bytes": ref_peak,
        "candidate_peak_bytes": cand_peak,
        "capacity_unchanged": capacity_unchanged,
        "passed": mem_ok,
    }

    # Guardrail 6: accepted-request failure rate
    cand_fail_rates = [
        float(run["metrics"]["illm.request.terminal.failure_rate.accepted_request_weighted.v1"])
        for run in candidate_runs
    ]
    ref_fail_rates = [
        float(run["metrics"]["illm.request.terminal.failure_rate.accepted_request_weighted.v1"])
        for run in reference_runs
    ]
    max_cand_fail = max(cand_fail_rates)
    max_ref_fail = max(ref_fail_rates)
    fail_ok = max_cand_fail <= max(max_failure_rate, max_ref_fail)
    if not fail_ok:
        reasons.append(
            f"failure rate guardrail failed: candidate max {max_cand_fail:.4f} > allowed {max(max_failure_rate, max_ref_fail):.4f}"
        )
    fail_guard = {
        "metric_id": "illm.request.terminal.failure_rate.accepted_request_weighted.v1",
        "reference_max_failure_rate": max_ref_fail,
        "candidate_max_failure_rate": max_cand_fail,
        "passed": fail_ok,
    }

    guardrails = {
        "illm.correctness.request_result.v1": {
            "metric_id": "illm.correctness.request_result.v1",
            "min_rate": min(cand_correctness),
            "passed": correctness_pass,
        },
        "illm.server.ttft.request_weighted.p99.v1": ttft_guard,
        "illm.server.itl.token_weighted.p99.v1": itl_guard,
        "illm.client.e2e.request_weighted.p99.v1": client_e2e_guard,
        "illm.gpu.memory.peak_bytes.v1": mem_guard,
        "illm.request.terminal.failure_rate.accepted_request_weighted.v1": fail_guard,
    }

    all_guardrails_pass = all(bool(item["passed"]) for item in guardrails.values())
    outcome = "Adopt" if (improvement_met and ci_above_noise and all_guardrails_pass) else "No-go"

    return {
        "schema_version": 1,
        "registry_id": STUDY_METRIC_REGISTRY_ID,
        "registry_digest": study_registry_digest(),
        "primary_metric": PRIMARY_METRIC_ID,
        "outcome": outcome,
        "reference_run_count": len(reference_runs),
        "candidate_run_count": len(candidate_runs),
        "min_improvement_pct": float(min_improvement_pct),
        "noise_floor_pct": float(noise_floor_pct),
        "primary_comparison": ci,
        "improvement_met": improvement_met,
        "ci_strictly_above_noise": ci_above_noise,
        "all_guardrails_pass": all_guardrails_pass,
        "guardrails": guardrails,
        "reasons": reasons if reasons else ["all adopt criteria and guardrails satisfied"],
    }
