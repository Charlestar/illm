"""Recompute a native-precision comparison under the frozen V0.2 tolerances."""

from __future__ import annotations

from illm.numerical_contracts import tensor_tolerances
from illm.policy_tensor_evidence import EvidenceError, EvidenceTensor, compare_evidence


_ROLE_PAIRS = (("B", "C"), ("D-native", "B"), ("D-native", "C"), ("A", "B"), ("A", "C"))


def compare_policy_native_pair(
    expected: EvidenceTensor, actual: EvidenceTensor, *, runtime_dtype: str,
    expected_path: str, actual_path: str, tensor_kind: str,
) -> dict[str, object]:
    """Compare aligned storage-dtype boundaries, retaining legacy tolerance failures."""
    if runtime_dtype not in ("bf16", "fp16"):
        raise EvidenceError("native policy comparison requires a BF16 or FP16 runtime profile")
    if (expected_path, actual_path) not in _ROLE_PAIRS:
        raise EvidenceError("native policy comparison has an unsupported expected/actual path pair")
    if tensor_kind not in ("activation", "attention_probability"):
        raise EvidenceError("native policy comparison has an unsupported tensor kind")
    if expected.dtype == actual.dtype and expected.dtype != runtime_dtype:
        raise EvidenceError("native policy comparison tensor dtype differs from the runtime profile")

    activation, probability = tensor_tolerances(runtime_dtype)
    tolerance = probability if tensor_kind == "attention_probability" else activation
    comparison = compare_evidence(expected, actual, atol=tolerance.atol, rtol=tolerance.rtol)
    # The first mismatch may precede a later nonfinite value or overflow.
    finite_legacy_exceedance = (
        expected_path == "A" and comparison["reason"] == "outside_tolerance"
        and comparison["nonfinite_count"] == 0 and comparison["mismatch_count"] is not None
    )
    return {
        **comparison,
        "scope": "native-tensor-comparison-only",
        "runtime_dtype": runtime_dtype,
        "expected_path": expected_path,
        "actual_path": actual_path,
        "tensor_kind": tensor_kind,
        "tolerance_profile_id": tolerance.profile_id,
        "hard_failure": comparison["status"] != "pass" and not finite_legacy_exceedance,
    }
