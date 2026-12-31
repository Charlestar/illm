"""Pure numerical contracts shared by execution and portable evidence readers."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Sequence

from illm.model.spec import ModelError


DISTRIBUTION_EVALUATION_MODE = "distribution_and_greedy_v1"


@dataclass(frozen=True, slots=True)
class TensorTolerance:
    atol: float = 1e-4
    rtol: float = 1e-3
    profile_id: str = "tiny-fp32-op-v1"

    def __post_init__(self) -> None:
        if any(isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0 for value in (self.atol, self.rtol)):
            raise ModelError("INVALID_ARGUMENT", "tensor tolerances must be finite nonnegative numbers")
        if not isinstance(self.profile_id, str) or not self.profile_id:
            raise ModelError("INVALID_ARGUMENT", "tolerance profile ID is required")


@dataclass(frozen=True, slots=True)
class DistributionTolerance:
    kl_divergence_max: float
    cosine_similarity_min: float
    top_k: int = 10
    top_k_overlap_min: float = 0.8
    require_top1_exact: bool = True
    eps: float = 1e-12
    profile_id: str = "real-bf16-distribution-v1"

    def __post_init__(self) -> None:
        if (
            any(
                isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value)
                for value in (self.kl_divergence_max, self.cosine_similarity_min, self.top_k_overlap_min, self.eps)
            )
            or self.kl_divergence_max < 0
            or not 0 < self.cosine_similarity_min <= 1.0
            or not 0.0 <= self.top_k_overlap_min <= 1.0
            or self.eps <= 0
        ):
            raise ModelError("INVALID_ARGUMENT", "distribution tolerances must be valid finite bounds")
        if type(self.top_k) is not int or self.top_k < 1:
            raise ModelError("INVALID_ARGUMENT", "distribution top_k must be a positive integer")
        if type(self.require_top1_exact) is not bool:
            raise ModelError("INVALID_ARGUMENT", "require_top1_exact must be a boolean")
        if not isinstance(self.profile_id, str) or not self.profile_id:
            raise ModelError("INVALID_ARGUMENT", "distribution tolerance profile ID is required")


FIXED_PROMPTS = (
    "hello", "a", "The capital of France is", "1 + 1 =", "Explain a token",
    "Inference", "KV cache", "Qwen", "你好", "模型", "A B C", "0", "12345",
    "\n", " ", "python", "def f(x):", "Once upon a time", "CPU and GPU", "🌍",
)


def tensor_tolerances(dtype: str) -> tuple[TensorTolerance, TensorTolerance]:
    # ADR-005 thresholds are declared before numerical qualification.
    if dtype == "bf16":
        return (TensorTolerance(0.0625, 0.02, "real-bf16-op-v1"),
                TensorTolerance(0.005, 0.02, "real-bf16-attention-probability-v1"))
    if dtype == "fp16":
        return (TensorTolerance(0.0078125, 0.01, "real-fp16-op-v1"),
                TensorTolerance(0.001, 0.01, "real-fp16-attention-probability-v1"))
    return TensorTolerance(), TensorTolerance()


def distribution_tolerances(dtype: str) -> DistributionTolerance:
    if dtype == "bf16":
        return DistributionTolerance(
            kl_divergence_max=1e-2,
            cosine_similarity_min=0.999,
            top_k=10,
            top_k_overlap_min=0.8,
            require_top1_exact=True,
            eps=1e-12,
            profile_id="real-bf16-distribution-v1",
        )
    if dtype == "fp16":
        return DistributionTolerance(
            kl_divergence_max=1e-3,
            cosine_similarity_min=0.9999,
            top_k=10,
            top_k_overlap_min=0.8,
            require_top1_exact=True,
            eps=1e-12,
            profile_id="real-fp16-distribution-v1",
        )
    raise ModelError("INVALID_ARGUMENT", f"distribution gate is only defined for bf16/fp16, got {dtype!r}")


def uses_distribution_gate(target: str, runtime_dtype: str) -> bool:
    return target == "real" and runtime_dtype in {"bf16", "fp16"}


def compute_distribution_metrics(
    expected: Sequence[float],
    actual: Sequence[float],
    *,
    top_k: int = 10,
    eps: float = 1e-12,
) -> dict[str, float | bool]:
    if not expected or len(expected) != len(actual):
        raise ModelError("INVALID_ARGUMENT", "logit vectors must be nonempty and of equal length")
    if type(top_k) is not int or top_k < 1:
        raise ModelError("INVALID_ARGUMENT", "top_k must be a positive integer")
    if eps <= 0 or not math.isfinite(eps):
        raise ModelError("INVALID_ARGUMENT", "eps must be finite and positive")

    n = len(expected)
    max_p = max(expected)
    exp_p = [math.exp(value - max_p) for value in expected]
    inv_sum_p = 1.0 / math.fsum(exp_p)
    p_clamped = [max(value * inv_sum_p, eps) for value in exp_p]
    p_norm = math.fsum(p_clamped)

    max_q = max(actual)
    exp_q = [math.exp(value - max_q) for value in actual]
    inv_sum_q = 1.0 / math.fsum(exp_q)
    q_clamped = [max(value * inv_sum_q, eps) for value in exp_q]
    q_norm = math.fsum(q_clamped)

    kl_raw = math.fsum(
        (pv / p_norm) * math.log((pv / p_norm) / (qv / q_norm))
        for pv, qv in zip(p_clamped, q_clamped)
    )
    kl_divergence = max(0.0, kl_raw)

    dot = math.fsum(left * right for left, right in zip(expected, actual))
    norm_a = math.sqrt(math.fsum(left * left for left in expected))
    norm_b = math.sqrt(math.fsum(right * right for right in actual))
    cosine_similarity = min(1.0, dot / (norm_a * norm_b)) if norm_a > 0.0 and norm_b > 0.0 else 0.0

    k = min(top_k, n)
    top_expected = heapq.nlargest(k, range(n), key=lambda index: (expected[index], -index))
    top_actual = heapq.nlargest(k, range(n), key=lambda index: (actual[index], -index))
    top_k_overlap = len(set(top_expected) & set(top_actual)) / float(k)
    top1_exact = top_expected[0] == top_actual[0]
    return {
        "kl_divergence": kl_divergence,
        "cosine_similarity": cosine_similarity,
        "top_k_overlap": top_k_overlap,
        "top1_exact": top1_exact,
    }

