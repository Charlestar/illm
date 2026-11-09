"""Check dense native mask operands and storage rounding from known bytes."""

from __future__ import annotations

import struct

import pytest

from illm.policy_tensor_evidence import EvidenceError, EvidenceTensor, _tensor_from_raw
from illm.stateful_policy_attention_mask import verify_causal_additive_mask


def _words(dtype: str, shape: tuple[int, ...], words: tuple[int, ...]) -> EvidenceTensor:
    return _tensor_from_raw(dtype, shape, struct.pack(f"<{len(words)}H", *words))


def _replace_word(tensor: EvidenceTensor, offset: int, word: int) -> EvidenceTensor:
    raw = bytearray(tensor.raw)
    struct.pack_into("<H", raw, 2 * offset, word)
    return _tensor_from_raw(tensor.dtype, tensor.shape, bytes(raw))


@pytest.mark.parametrize(("dtype", "minimum", "one", "negative_inf", "unmasked_future", "masked_future"), [
    # Add +2**119 (half an ulp at min), +2**118 (below half), -2**119 (ties to infinity).
    ("bf16", 0xFF7F, 0x3F80, 0xFF80, (0x7B00, 0x7A80, 0xFB00), (0xFF7E, 0xFF7F, 0xFF80)),
    # Add +16, -15, -16 to -65504. The midpoints round to even and infinity.
    ("fp16", 0xFBFF, 0x3C00, 0xFC00, (0x4C00, 0xCB80, 0xCC00), (0xFBFE, 0xFBFF, 0xFC00)),
])
def test_broadcast_mask_recomputes_native_rounding_and_overflow_for_each_head(
    dtype: str, minimum: int, one: int, negative_inf: int,
    unmasked_future: tuple[int, int, int], masked_future: tuple[int, int, int],
) -> None:
    left, middle, right = unmasked_future
    out_left, out_middle, out_right = masked_future
    # At head 1, finite extreme operands cause accumulator overflow or cancel the mask.
    maximum = minimum & 0x7FFF
    shape = (1, 2, 3, 3)
    unmasked = _words(dtype, shape, (one, left, middle, 0x8000, one, right, one, one, one,
                                     one, minimum, maximum, one, one, 0, one, one, one))
    post = _words(dtype, shape, (one, out_left, out_middle, 0, one, out_right, one, one, one,
                                 one, negative_inf, 0, one, one, minimum, one, one, one))
    mask = _words(dtype, (1, 1, 3, 3), (0, minimum, minimum, 0, 0, minimum, 0, 0, 0))

    verify_causal_additive_mask(post, unmasked, mask)
    with pytest.raises(EvidenceError, match="head 1, offset 1"):
        verify_causal_additive_mask(_replace_word(post, 10, minimum), unmasked, mask)


def _bf16_mask() -> tuple[EvidenceTensor, EvidenceTensor, EvidenceTensor]:
    shape = (1, 2, 2, 2)
    return (_words("bf16", shape, (0x3F80, 0xFF7F, 0x3F80, 0x3F80) * 2),
            _words("bf16", shape, (0x3F80, 0x3F00, 0x3F80, 0x3F80) * 2),
            _words("bf16", (1, 1, 2, 2), (0, 0xFF7F, 0, 0)))


@pytest.mark.parametrize(("index", "word"), [(1, 0), (1, 0xFF80), (1, 0xFF7E), (2, 0xFF7F), (3, 0x3F80)])
def test_rejects_wrong_actual_mask_even_when_post_scores_look_causal(index: int, word: int) -> None:
    post, unmasked, mask = _bf16_mask()
    query, key = divmod(index, 2)

    with pytest.raises(EvidenceError, match=f"mask differs at query {query}, key {key}"):
        verify_causal_additive_mask(post, unmasked, _replace_word(mask, index, word))


@pytest.mark.parametrize(("index", "word"), [(0, 0x7F80), (1, 0xFF80), (5, 0x7FC0)])
def test_rejects_nonfinite_unmasked_scores_even_at_future_positions(index: int, word: int) -> None:
    post, unmasked, mask = _bf16_mask()

    with pytest.raises(EvidenceError, match="unmasked attention score is non-finite"):
        verify_causal_additive_mask(post, _replace_word(unmasked, index, word), mask)


@pytest.mark.parametrize(("index", "word"), [(0, 0xFF80), (0, 0x3F00), (1, 0x3F00), (1, 0x7FC0), (1, 0xFF80)])
def test_post_mask_scores_must_equal_the_addition_not_just_look_smaller(index: int, word: int) -> None:
    post, unmasked, mask = _bf16_mask()

    with pytest.raises(EvidenceError, match="masked attention score differs from native addition"):
        verify_causal_additive_mask(_replace_word(post, index, word), unmasked, mask)


def test_rejects_non_native_mixed_dtype_and_nonbroadcast_shapes() -> None:
    post, unmasked, mask = _bf16_mask()
    other = _words("fp16", mask.shape, (0, 0xFBFF, 0, 0))
    fp32 = _tensor_from_raw("fp32", (1, 1, 1, 1), b"\0" * 4)

    with pytest.raises(EvidenceError, match="one BF16 or FP16"):
        verify_causal_additive_mask(post, unmasked, other)
    with pytest.raises(EvidenceError, match="one BF16 or FP16"):
        verify_causal_additive_mask(fp32, fp32, fp32)
    with pytest.raises(EvidenceError, match="matching dense scores"):
        verify_causal_additive_mask(post, _words("bf16", (1, 2, 1, 4), (0,) * 8), mask)
    with pytest.raises(EvidenceError, match="matching dense scores"):
        verify_causal_additive_mask(mask, post, mask)
    with pytest.raises(EvidenceError, match="broadcast shape"):
        verify_causal_additive_mask(post, unmasked, _words("bf16", post.shape, (0, 0xFF7F, 0, 0) * 2))


def test_single_token_accepts_numerically_equal_signed_zeros() -> None:
    negative = _words("fp16", (1, 1, 1, 1), (0x8000,))
    positive = _words("fp16", (1, 1, 1, 1), (0,))

    verify_causal_additive_mask(negative, positive, positive)
    verify_causal_additive_mask(positive, negative, negative)
