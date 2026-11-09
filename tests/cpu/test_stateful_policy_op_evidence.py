"""Verify canonical per-op rows and routed operands with small native-dtype tensors."""

from __future__ import annotations

import struct
from dataclasses import dataclass, replace
from math import prod
from typing import Any

import pytest

from illm.model.spec import SupportedModelSpec
from illm.policy_cpu_numerical_contract import canonical_tiny_ops
from illm.policy_tensor_evidence import EvidenceError, EvidenceTensor
from illm.stateful_policy_decode_evidence import DecodePathEvidence, NativeOracleLogitsStep
from illm.stateful_policy_op_evidence import verify_policy_op_case
from test_stateful_policy_decode_evidence import _loader, _replace_step, _tapes
from test_stateful_policy_kv_evidence import _CASE_ID, _ONE_WORD, _change_word, _encode, _kv_tensor
from test_stateful_policy_kv_evidence import tiny as tiny
from test_stateful_policy_native_oracle_logits import _d_steps


_Key = tuple[str, int, str, int | None]
_Q_OPS = {"q_projection", "rope_q", "attention_context"}
_KV_OPS = {"k_projection", "v_projection", "rope_k"}
_BASE_KV = {"v_projection", "rope_k"}
_MLP_OPS = {"mlp_gate", "mlp_up", "mlp_silu", "mlp_product"}
_ATTENTION = {"attention_scores", "attention_probabilities"}
_NEGINF = {"bf16": 0xFF80, "fp16": 0xFC00}
_FOUR = {"bf16": 0x4080, "fp16": 0x4400}


def _row_or_dense(spec: SupportedModelSpec, suffix: str, length: int, position: int | None) -> EvidenceTensor:
    dtype = spec.runtime_dtype
    one = _ONE_WORD[dtype]
    positions = tuple(range(length)) if position is None else (position,)
    queries = len(positions)
    if suffix in _ATTENTION:
        width = length if position is None else position + 1
        probabilities = {"bf16": (one, 0x3F00, 0x3EAB), "fp16": (one, 0x3800, 0x3555)}[dtype]
        words = tuple(
            (probabilities[query] if key <= query else 0) if suffix == "attention_probabilities"
            else (0 if key <= query else _NEGINF[dtype])
            for query in positions for key in range(width)
        )
        return _encode(dtype, (1, spec.num_attention_heads, queries, width), words * spec.num_attention_heads)
    shape: tuple[int, ...]
    if suffix in _Q_OPS | _KV_OPS:
        heads = spec.num_attention_heads if suffix in _Q_OPS else spec.num_kv_heads
        shape = (1, heads, queries, spec.head_dim)
        words = tuple(one + query * 24 + head for head in range(heads) for query in positions for _ in range(spec.head_dim))
    else:
        width = spec.intermediate_size if suffix in _MLP_OPS else spec.hidden_size
        shape = (1, queries, width) if position is None else (1, width)
        words = tuple(one + query * 24 for query in positions for _ in range(width))
    return _encode(dtype, shape, words)


def _route(spec: SupportedModelSpec, base: EvidenceTensor, *, swapped: bool = False) -> EvidenceTensor:
    _, heads, length, width = base.shape
    words = tuple(word[0] for word in struct.iter_unpack("<H", base.raw))
    stride = length * width
    chunks = [words[head * stride:(head + 1) * stride] for head in range(heads)]
    if swapped:
        chunks.reverse()
    group = spec.num_attention_heads // spec.num_kv_heads
    return _encode(base.dtype, (1, spec.num_attention_heads, length, width),
                   tuple(word for head in range(spec.num_attention_heads) for word in chunks[head // group]))


@dataclass
class _Fixture:
    spec: SupportedModelSpec
    b: DecodePathEvidence
    c: DecodePathEvidence
    d: tuple[NativeOracleLogitsStep, ...]
    records: dict[_Key, EvidenceTensor]

    def verify(self, *, check_declared_shapes: bool = False) -> tuple[dict[str, Any], list[_Key]]:
        calls: list[_Key] = []

        def load(role: str, case_id: str, step: int, op: str, position: int | None, shape: tuple[int, ...]) -> EvidenceTensor:
            assert case_id == _CASE_ID
            key = role, step, op, position
            calls.append(key)
            tensor = self.records[key]
            if check_declared_shapes:
                assert tensor.shape == shape
            return tensor

        result = verify_policy_op_case(self.spec, case_id=_CASE_ID, b_path=self.b, c_path=self.c, d_steps=self.d, load=load)
        return result, calls


def _near_tied_prefill(spec: SupportedModelSpec, path: DecodePathEvidence, winner: int, runner: int) -> DecodePathEvidence:
    step = path.steps[0]
    original = step.load_logits()
    prior = tuple(word[0] for word in struct.iter_unpack("<H", original.raw))[:-spec.vocab_size]
    final = [0] * spec.vocab_size
    final[winner] = _ONE_WORD[spec.runtime_dtype] + 1
    final[runner] = _ONE_WORD[spec.runtime_dtype]
    logits = _encode(spec.runtime_dtype, original.shape, (*prior, *final))
    return _replace_step(path, 0, replace(step, load_logits=_loader(logits)))


def _fixture(
    tiny: SupportedModelSpec, dtype: str = "bf16", *, outputs: tuple[int, ...] = (6, 7, 8),
    c_outputs: tuple[int, ...] | None = None,
) -> _Fixture:
    spec = replace(tiny, runtime_dtype=dtype)
    b, c = _tapes(spec, outputs=outputs)
    if c_outputs is not None:
        _, c = _tapes(spec, outputs=c_outputs)
        if outputs[0] != c_outputs[0]:
            b = _near_tied_prefill(spec, b, outputs[0], c_outputs[0])
            c = _near_tied_prefill(spec, c, c_outputs[0], outputs[0])
    records: dict[_Key, EvidenceTensor] = {}
    for role, path in (("B", b), ("C", c), ("D-native", b)):
        for index, step in enumerate(path.steps[:2]):
            length = len(step.kv.context_token_ids)
            positions: tuple[int | None, ...] = (None,) if role == "D-native" else step.kv.query_positions
            for position in positions:
                for name in canonical_tiny_ops():
                    suffix = name.split(".")[-1]
                    if name == "logits" or (role != "D-native" and suffix in _BASE_KV):
                        continue
                    if suffix in _BASE_KV:
                        layer = int(name.split(".")[1])
                        record = _kv_tensor(spec, layer, int(suffix == "v_projection"), range(length))
                    else:
                        record = _row_or_dense(spec, suffix, length, position)
                    records[role, index, name, position] = record
                prefix_length = length if position is None else position + 1
                for layer in range(spec.num_layers):
                    for kind, operand in enumerate(("key", "value")):
                        base = _kv_tensor(spec, layer, kind, range(prefix_length))
                        records[role, index, f"layer.{layer}.routed_{operand}", position] = _route(spec, base)
    return _Fixture(spec, b, c, _d_steps(b), records)


@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
def test_computes_all_canonical_ops_for_prefill_and_first_decode_only(tiny: SupportedModelSpec, dtype: str) -> None:
    fixture = _fixture(tiny, dtype)
    report, calls = fixture.verify(check_declared_shapes=True)
    assert report["status"] == "pass" and report["hard_failure"] is False
    assert report["steps"] == 2 and report["aligned_positions"] == 3
    assert set(calls) == set(fixture.records)
    assert ("B", 1, "layer.0.attention_scores", 0) in calls
    assert ("D-native", 1, "layer.0.rope_k", None) in calls
    assert all(role == "D-native" for role, _, op, _ in calls if op.endswith((".rope_k", ".v_projection")))
    assert not any(op == "logits" or step > 1 for _, step, op, _ in calls)
    for axis in ("b_to_c", "d_to_b", "d_to_c"):
        assert report[axis]["comparisons"] == len(canonical_tiny_ops()) * 3
        assert report[axis]["failures"] == 0 and report[axis]["first_failure"] is None


def test_older_b_decode_activation_is_loaded_but_not_numerically_compared(tiny: SupportedModelSpec) -> None:
    fixture = _fixture(tiny)
    old = ("B", 1, "embedding", 0)
    fixture.records[old] = _change_word(fixture.records[old], 0, _FOUR["bf16"])
    report, calls = fixture.verify()
    assert old in calls and report["status"] == "pass"
    assert report["b_to_c"]["failures"] == report["d_to_b"]["failures"] == 0


def test_material_first_op_drift_fails_only_affected_aligned_axes(tiny: SupportedModelSpec) -> None:
    fixture = _fixture(tiny)
    for key in (("C", 0, "embedding", 0), ("C", 0, "layer.0.input_norm", 0)):
        fixture.records[key] = _change_word(fixture.records[key], 0, _FOUR["bf16"])
    report, _ = fixture.verify()
    assert report["status"] == "fail" and report["hard_failure"] is True
    assert report["d_to_b"]["failures"] == 0
    for axis in ("b_to_c", "d_to_c"):
        assert report[axis]["failures"] == 2
        assert report[axis]["first_failure"]["op"] == "embedding"


def test_probability_boundary_uses_its_tighter_frozen_tolerance(tiny: SupportedModelSpec) -> None:
    fixture = _fixture(tiny)
    key = ("C", 0, "layer.0.attention_probabilities", 1)
    updated = _change_word(fixture.records[key], 0, 0x3F08)  # .53125 instead of .5
    fixture.records[key] = _change_word(updated, 1, 0x3EF0)  # .46875, preserving total mass
    report, _ = fixture.verify()
    assert report["hard_failure"] is True
    for axis in ("b_to_c", "d_to_c"):
        assert report[axis]["failures"] == 1
        assert report[axis]["first_failure"]["op"] == "layer.0.attention_probabilities"


def test_measured_routing_cannot_be_substituted_with_a_swapped_group(tiny: SupportedModelSpec) -> None:
    fixture = _fixture(tiny)
    key = ("C", 1, "layer.0.routed_key", 2)
    base = _kv_tensor(fixture.spec, 0, 0, range(3))
    fixture.records[key] = _route(fixture.spec, base, swapped=True)
    with pytest.raises(EvidenceError):
        fixture.verify()


def test_c_routing_uses_actual_committed_prefix_not_a_rebuilt_prefix(tiny: SupportedModelSpec) -> None:
    fixture = _fixture(tiny)
    decode = fixture.c.steps[1]
    layer = decode.kv.layers[0]
    assert layer.key_prefix is not None
    changed = replace(layer, key_prefix=_change_word(layer.key_prefix, 0, _FOUR["bf16"]))
    kv = replace(decode.kv, layers=(changed, *decode.kv.layers[1:]))
    fixture.c = _replace_step(fixture.c, 1, replace(decode, kv=kv))
    with pytest.raises(EvidenceError):
        fixture.verify()


@pytest.mark.parametrize(("key", "index", "word"), [
    (("D-native", 1, "layer.0.attention_probabilities", None), 1, 0x3F00),  # Future key of earlier query.
    (("D-native", 1, "layer.0.attention_scores", None), 1, 0x0000),         # Invalid future score tied with legal max.
    (("B", 1, "layer.0.attention_probabilities", 0), 0, 0x7FC1),             # Old B row still needs valid support.
])
def test_attention_support_validation_covers_full_captured_geometry(
    tiny: SupportedModelSpec, key: _Key, index: int, word: int,
) -> None:
    fixture = _fixture(tiny)
    fixture.records[key] = _change_word(fixture.records[key], index, word)
    with pytest.raises(EvidenceError):
        fixture.verify()


@pytest.mark.parametrize("fault", ["dtype", "ragged-padding"])
def test_requires_native_storage_and_exact_causal_row_shape(tiny: SupportedModelSpec, fault: str) -> None:
    fixture = _fixture(tiny)
    if fault == "dtype":
        key = ("B", 0, "embedding", 0)
        shape = fixture.records[key].shape
        fixture.records[key] = _encode("fp32", shape, (0,) * prod(shape))
    else:
        key = ("B", 1, "layer.0.attention_scores", 2)
        shape = (1, fixture.spec.num_attention_heads, 1, 4)
        fixture.records[key] = _encode("bf16", shape, (0,) * prod(shape))
    with pytest.raises(EvidenceError):
        fixture.verify()


def test_full_d_ordinary_adapter_equality_includes_uncompared_earlier_row(tiny: SupportedModelSpec) -> None:
    fixture = _fixture(tiny)
    step = fixture.d[1]
    changed = _change_word(step.load_adapter_logits(), 0, _FOUR["bf16"])
    fixture.d = (fixture.d[0], replace(step, load_adapter_logits=_loader(changed)), *fixture.d[2:])
    report, _ = fixture.verify()
    assert report["status"] == "fail" and report["hard_failure"] is True
    assert report["ordinary_to_adapter"]["failures"] == 1


@pytest.mark.parametrize("outputs", [(9, 7, 8), (2,)])
def test_still_compares_prefill_if_first_decode_histories_cannot_align(
    tiny: SupportedModelSpec, outputs: tuple[int, ...],
) -> None:
    fixture = _fixture(tiny, c_outputs=outputs)
    report, _ = fixture.verify()
    assert report["status"] == "incomplete" and report["hard_failure"] is True
    assert report["steps"] == 1 and report["aligned_positions"] == 2
    assert report["b_to_c"]["comparisons"] == len(canonical_tiny_ops()) * 2
    assert report["b_to_c"]["failures"] == 0


def test_both_paths_naturally_ending_at_prefill_need_no_decode_ops(tiny: SupportedModelSpec) -> None:
    fixture = _fixture(tiny, outputs=(tiny.eos_token_id,))
    report, calls = fixture.verify()
    assert report["status"] == "pass" and report["hard_failure"] is False
    assert report["steps"] == 1 and report["aligned_positions"] == 2
    assert {step for _, step, _, _ in calls} == {0}
