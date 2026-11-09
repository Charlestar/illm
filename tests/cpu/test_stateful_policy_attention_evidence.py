"""Verify native attention support and exact GQA routing with CPU-only fixtures."""

from __future__ import annotations

import json
import struct
from dataclasses import replace

import pytest

from illm.canonical import sha256_bytes
from illm.model.spec import SupportedModelSpec
from illm.policy_tensor_evidence import EvidenceError, EvidenceTensor
from illm.stateful_policy_attention_evidence import AttentionTrace, GQARouting, compare_attention_rows, verify_attention_gqa
from test_stateful_policy_memory_projection import _inputs


_CONTEXT = (14990, 101, 201)
_HEADS = 14
_KV_HEADS = 2
_HEAD_DIM = 64
_GQA = (0,) * 7 + (1,) * 7
_DENSE_SCORES = (0x0000, 0xFF80, 0xBF80, 0x0000, 0x3F80, 0xBF80, 0x0000, 0x3F80, 0x4000)
_DENSE_PROBABILITIES = (0x3F80, 0x8000, 0x0000, 0x0001, 0x3F80, 0x0000, 0x0000, 0x3F00, 0x3F00)


def _load_spec(dtype: str) -> SupportedModelSpec:
    _, metadata, spec_pin, _ = _inputs(dtype)
    raw = (metadata / "model-spec.json").read_bytes()
    assert sha256_bytes(raw) == spec_pin
    fields = json.loads(raw)
    identity = fields.pop("spec_id")
    model = SupportedModelSpec(**fields)
    assert model.spec_id == identity
    assert (model.num_attention_heads, model.num_kv_heads, model.head_dim) == (_HEADS, _KV_HEADS, _HEAD_DIM)
    return model


@pytest.fixture(scope="module")
def spec() -> SupportedModelSpec:
    return _load_spec("bf16")


def _tensor(shape: tuple[int, ...], words: tuple[int, ...], *, dtype: str = "bf16") -> EvidenceTensor:
    raw = struct.pack(f"<{len(words)}H", *words)
    if dtype == "bf16":
        values = tuple(struct.unpack("<f", struct.pack("<I", word << 16))[0] for word in words)
    else:
        values = tuple(item[0] for item in struct.iter_unpack("<e", raw))
    return EvidenceTensor(dtype, shape, values, sha256_bytes(raw), raw)


def _dense(spec: SupportedModelSpec, *, path_id: str = "D-native") -> AttentionTrace:
    return AttentionTrace(spec=spec, path_id=path_id, layer=0, context_token_ids=_CONTEXT,
                          scores=_tensor((1, _HEADS, 3, 3), _DENSE_SCORES * _HEADS),
                          probabilities=_tensor((1, _HEADS, 3, 3), _DENSE_PROBABILITIES * _HEADS))


def _ragged(spec: SupportedModelSpec, *, position: int = 1, path_id: str = "B") -> AttentionTrace:
    begin, end = position * 3, position * 3 + position + 1
    shape = (1, _HEADS, 1, position + 1)
    return AttentionTrace(spec=spec, path_id=path_id, layer=0, context_token_ids=_CONTEXT, position=position,
                          scores=_tensor(shape, _DENSE_SCORES[begin:end] * _HEADS),
                          probabilities=_tensor(shape, _DENSE_PROBABILITIES[begin:end] * _HEADS))


def _routing(length: int, *, key_heads: tuple[int, int] = (0x0000, 0x8000), dtype: str = "bf16") -> GQARouting:
    head_values = length * _HEAD_DIM
    value_heads = (0x3C00 if dtype == "fp16" else 0x3F80, 0x4000)
    base_shape = (1, _KV_HEADS, length, _HEAD_DIM)
    routed_shape = (1, _HEADS, length, _HEAD_DIM)
    return GQARouting(
        key_prefix=_tensor(base_shape, tuple(word for word in key_heads for _ in range(head_values)), dtype=dtype),
        value_prefix=_tensor(base_shape, tuple(word for word in value_heads for _ in range(head_values)), dtype=dtype),
        routed_key=_tensor(routed_shape, tuple(key_heads[head] for head in _GQA for _ in range(head_values)), dtype=dtype),
        routed_value=_tensor(routed_shape, tuple(value_heads[head] for head in _GQA for _ in range(head_values)), dtype=dtype),
    )


def test_dense_prevalidated_rows_match_candidate_absolute_prefix_and_allow_underflow(spec: SupportedModelSpec) -> None:
    dense = _dense(spec)
    candidate = _ragged(spec)
    score_row, probability_row = dense.rows(1)
    assert score_row.shape == probability_row.shape == (1, _HEADS, 1, 2)
    assert score_row.raw == candidate.scores.raw and probability_row.raw == candidate.probabilities.raw
    assert probability_row.values[:2] == (2.0**-133, 1.0)
    assert dense.rows(2)[1].values[:3] == (0.0, 0.5, 0.5)
    assert candidate.rows(1) == (candidate.scores, candidate.probabilities)
    with pytest.raises(EvidenceError):
        candidate.rows(0)
    with pytest.raises(EvidenceError):
        dense.rows(True)


@pytest.mark.parametrize("masked_score", [0xFBFF, 0xFBFE, 0xFC00])
def test_fp16_finite_or_negative_infinite_future_mask_preserves_valid_rows(masked_score: int) -> None:
    spec = _load_spec("fp16")
    context = _CONTEXT[:2]
    dense_shape, row_shape = (1, _HEADS, 2, 2), (1, _HEADS, 1, 2)
    dense = AttentionTrace(spec, "D-native", 0, context,
                           _tensor(dense_shape, (0, masked_score, 0, 0) * _HEADS, dtype="fp16"),
                           _tensor(dense_shape, (0x3C00, 0x8000, 0x3800, 0x3800) * _HEADS, dtype="fp16"))
    row = AttentionTrace(spec, "C", 0, context, _tensor(row_shape, (0, 0) * _HEADS, dtype="fp16"),
                         _tensor(row_shape, (0x3800, 0x3800) * _HEADS, dtype="fp16"), position=1)
    routing = _routing(2, dtype="fp16")
    result = compare_attention_rows(dense, row, position=1, expected_routing=routing, actual_routing=routing)
    assert result["status"] == "pass" and result["hard_failure"] is False


@pytest.mark.parametrize(("field", "word", "key"), [
    ("probabilities", 0x3E80, 2),  # Future probability in an earlier query, even if the final row will be compared.
    ("scores", 0x0000, 2),         # Future score ties the highest legal score.
    ("scores", 0x7F80, 2),         # Future +Inf.
    ("scores", 0x7FC1, 2),         # Future NaN.
    ("scores", 0xFF80, 0),         # -Inf within legal support.
    ("probabilities", 0x7FC1, 0),  # NaN within legal support.
    ("probabilities", 0xBF00, 0),  # Negative legal probability.
    ("probabilities", 0x4000, 0),  # Legal probability >1.
])
def test_dense_corruption_outside_selected_final_row_is_rejected_before_slice(
    spec: SupportedModelSpec, field: str, word: int, key: int,
) -> None:
    dense = _dense(spec)
    original = _DENSE_SCORES if field == "scores" else _DENSE_PROBABILITIES
    words = list(original * _HEADS)
    words[(_HEADS - 1) * 9 + key] = word
    assert tuple(words[-3:]) == original[-3:]
    corrupted = _tensor((1, _HEADS, 3, 3), tuple(words))
    with pytest.raises(EvidenceError):
        if field == "scores":
            replace(dense, scores=corrupted)
        else:
            replace(dense, probabilities=corrupted)


@pytest.mark.parametrize(("position", "words"), [(0, (0x3F00,)), (1, (0x0000, 0x8000))])
def test_legal_softmax_needs_positive_mass_and_singleton_one(
    spec: SupportedModelSpec, position: int, words: tuple[int, ...],
) -> None:
    trace = _ragged(spec, position=position)
    with pytest.raises(EvidenceError, match="invalid probability mass"):
        replace(trace, probabilities=_tensor(trace.probabilities.shape, words * _HEADS))


@pytest.mark.parametrize("fault", ["padded", "truncated", "wrong-heads", "wrong-dtype", "missing-position", "bool-position",
                                   "past-context", "unexpected-dense-position", "invalid-token", "invalid-layer", "legal-inf"])
def test_candidate_requires_exact_dtype_model_context_and_ragged_geometry(spec: SupportedModelSpec, fault: str) -> None:
    trace = _ragged(spec, path_id="C")
    with pytest.raises(EvidenceError):
        if fault == "padded":
            replace(trace, scores=_tensor((1, _HEADS, 1, 3), (0,) * (_HEADS * 3)))
        elif fault == "truncated":
            replace(trace, probabilities=_tensor((1, _HEADS, 1, 1), (0,) * _HEADS))
        elif fault == "wrong-heads":
            replace(trace, scores=_tensor((1, _KV_HEADS, 1, 2), (0,) * (_KV_HEADS * 2)))
        elif fault == "wrong-dtype":
            replace(trace, scores=_tensor(trace.scores.shape, (0,) * (_HEADS * 2), dtype="fp16"))
        elif fault == "missing-position":
            replace(trace, position=None)
        elif fault == "bool-position":
            replace(trace, position=True)
        elif fault == "past-context":
            replace(trace, position=3)
        elif fault == "unexpected-dense-position":
            replace(_dense(spec), position=0)
        elif fault == "invalid-token":
            replace(trace, context_token_ids=(14990, 151936, 201))
        elif fault == "invalid-layer":
            replace(trace, layer=24)
        else:
            replace(trace, scores=_tensor(trace.scores.shape, (0xFF80, 0) * _HEADS))


def test_gqa_recomputes_canonical_head_map_for_dense_and_ragged(spec: SupportedModelSpec) -> None:
    assert verify_attention_gqa(_dense(spec), _routing(3)) == _GQA
    assert verify_attention_gqa(_ragged(spec), _routing(2)) == _GQA


@pytest.mark.parametrize("fault", ["signed-zero-key", "swapped-values", "wrong-prefix-length", "nonfinite-matching-bytes"])
def test_gqa_requires_exact_routed_bytes_and_finite_prefixes(spec: SupportedModelSpec, fault: str) -> None:
    trace = _ragged(spec)
    routing = _routing(2)
    head_values = 2 * _HEAD_DIM
    if fault == "signed-zero-key":
        changed = (0x8000,) * head_values + (0,) * (6 * head_values) + (0x8000,) * (7 * head_values)
        routed_key = _tensor(routing.routed_key.shape, changed)
        assert routed_key.values == routing.routed_key.values
        assert routed_key.raw != routing.routed_key.raw
        routing = replace(routing, routed_key=routed_key)
    elif fault == "swapped-values":
        changed = (0x4000,) * (7 * head_values) + (0x3F80,) * (7 * head_values)
        routing = replace(routing, routed_value=_tensor(routing.routed_value.shape, changed))
    elif fault == "wrong-prefix-length":
        routing = _routing(3)
    else:
        routing = _routing(2, key_heads=(0x7FC1, 0x8000))
    with pytest.raises(EvidenceError):
        verify_attention_gqa(trace, routing)


def test_matching_dense_oracle_and_ragged_candidate_compare_after_full_routing(spec: SupportedModelSpec) -> None:
    expected, actual = _dense(spec), _ragged(spec)
    expected_routing, actual_routing = _routing(3), _routing(2)
    result = compare_attention_rows(expected, actual, position=1,
                                    expected_routing=expected_routing, actual_routing=actual_routing)
    assert result["scope"] == "native-attention-row-comparison-only"
    assert result["position"] == 1
    assert result["trace_sha256"] == {
        "expected": {"scores": expected.scores.raw_sha256, "probabilities": expected.probabilities.raw_sha256},
        "actual": {"scores": actual.scores.raw_sha256, "probabilities": actual.probabilities.raw_sha256},
    }
    assert result["gqa_scope"] == "supplied-operand-byte-relation"
    assert result["gqa_operands_sha256"] == {
        "expected": {name: getattr(expected_routing, name).raw_sha256 for name in ("key_prefix", "value_prefix", "routed_key", "routed_value")},
        "actual": {name: getattr(actual_routing, name).raw_sha256 for name in ("key_prefix", "value_prefix", "routed_key", "routed_value")},
    }
    assert result["query_to_kv_heads"] in (_GQA, list(_GQA))
    assert result["status"] == "pass" and result["hard_failure"] is False
    scores, probabilities = result["scores"], result["probabilities"]
    assert isinstance(scores, dict) and scores["bitwise_equal"] is True
    assert isinstance(probabilities, dict) and probabilities["bitwise_equal"] is True


@pytest.mark.parametrize("fault", ["context", "layer", "expected-routing", "actual-routing"])
def test_pair_comparison_requires_same_context_layer_and_both_routings(spec: SupportedModelSpec, fault: str) -> None:
    expected, actual = _dense(spec), _ragged(spec)
    left, right = _routing(3), _routing(2)
    if fault == "context":
        actual = replace(actual, context_token_ids=(14990, 102, 201))
    elif fault == "layer":
        actual = replace(actual, layer=1)
    elif fault == "expected-routing":
        left = _routing(2)
    else:
        right = _routing(3)
    with pytest.raises(EvidenceError):
        compare_attention_rows(expected, actual, position=1, expected_routing=left, actual_routing=right)


def test_legacy_finite_score_drift_remains_a_report_only_failure(spec: SupportedModelSpec) -> None:
    expected, actual = _dense(spec, path_id="A"), _ragged(spec)
    actual = replace(actual, scores=_tensor(actual.scores.shape, (0x3F80, 0x3F80) * _HEADS))
    result = compare_attention_rows(expected, actual, position=1, expected_routing=_routing(3), actual_routing=_routing(2))
    assert result["status"] == "fail" and result["hard_failure"] is False
    scores, probabilities = result["scores"], result["probabilities"]
    assert isinstance(scores, dict) and scores["status"] == "fail" and scores["reason"] == "outside_tolerance"
    assert isinstance(probabilities, dict) and probabilities["status"] == "pass"
