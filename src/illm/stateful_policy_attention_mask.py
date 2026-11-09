"""Verify a captured native additive causal mask without a tensor runtime."""

from __future__ import annotations

import math
import struct

from illm.policy_tensor_evidence import EvidenceError, EvidenceTensor


_NATIVE_MIN = {"bf16": -float.fromhex("0x1.fep127"), "fp16": -65504.0}


def _round_native_sum(value: float, dtype: str) -> float:
    # The native addition accumulates in FP32 before rounding to storage.
    try:
        fp32 = struct.pack("<f", value)
        if dtype == "fp16":
            return float(struct.unpack("<e", struct.pack("<e", struct.unpack("<f", fp32)[0]))[0])
    except OverflowError:
        return math.copysign(math.inf, value)
    bits = int(struct.unpack("<I", fp32)[0])
    # Round the low 16 bits to nearest, choosing an even BF16 word at ties.
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return float(struct.unpack("<f", struct.pack("<I", rounded))[0])


def verify_causal_additive_mask(scores: EvidenceTensor, unmasked: EvidenceTensor, mask: EvidenceTensor) -> None:
    """Check the actual broadcast mask and its native addition at every head.

    The caller can pair this check with the separately captured probabilities.
    """
    if any(type(tensor) is not EvidenceTensor for tensor in (scores, unmasked, mask)):
        raise EvidenceError("causal mask needs validated tensor evidence")
    dtype = scores.dtype
    if dtype not in _NATIVE_MIN or unmasked.dtype != dtype or mask.dtype != dtype:
        raise EvidenceError("causal mask and scores require one BF16 or FP16 storage dtype")
    shape = scores.shape
    if len(shape) != 4 or shape[0] != 1 or shape[2] != shape[3] or unmasked.shape != shape:
        raise EvidenceError("causal mask needs matching dense scores with shape [1,Hq,T,T]")
    width = shape[2]
    if mask.shape != (1, 1, width, width):
        raise EvidenceError("causal mask must have broadcast shape [1,1,T,T]")

    sentinel = _NATIVE_MIN[dtype]
    for offset, value in enumerate(mask.values):
        query, key = divmod(offset, width)
        if value != (0.0 if key <= query else sentinel):
            raise EvidenceError(f"causal mask differs at query {query}, key {key}")

    head_size = width * width
    for index, (raw, actual) in enumerate(zip(unmasked.values, scores.values, strict=True)):
        head, offset = divmod(index, head_size)
        if not math.isfinite(raw):
            raise EvidenceError(f"unmasked attention score is non-finite at head {head}, offset {offset}")
        added = mask.values[offset]
        expected = raw if added == 0.0 else _round_native_sum(raw + added, dtype)
        if actual != expected:
            raise EvidenceError(f"masked attention score differs from native addition at head {head}, offset {offset}")
