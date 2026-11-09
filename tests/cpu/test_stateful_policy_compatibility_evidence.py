"""Verify legacy numerical compatibility on independently replayed A history."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import pytest

from illm.model.spec import SupportedModelSpec
from illm.policy_cpu_numerical_contract import canonical_tiny_ops
from illm.policy_tensor_evidence import EvidenceError, EvidenceTensor
from illm.stateful_policy_decode_evidence import DecodePathEvidence
from illm.stateful_policy_op_evidence import TeacherForcedStep, verify_policy_compatibility_case
from test_stateful_policy_decode_evidence import _loader, _replace_step
from test_stateful_policy_decode_path import _as_a
from test_stateful_policy_kv_evidence import _CASE_ID, _PROMPT, _change_word, _encode, _kv_tensor
from test_stateful_policy_kv_evidence import tiny as tiny
from test_stateful_policy_op_evidence import _FOUR, _NEGINF, _Key, _fixture, _near_tied_prefill, _route


_FINITE_MIN = {"bf16": 0xFF7F, "fp16": 0xFBFF}
_TeacherSteps = tuple[TeacherForcedStep, ...]


@dataclass
class _Compatibility:
    spec: SupportedModelSpec
    a: DecodePathEvidence
    b: _TeacherSteps
    c: _TeacherSteps
    records: dict[_Key, EvidenceTensor]

    def verify(self) -> tuple[dict[str, Any], list[_Key]]:
        calls: list[_Key] = []

        def load(role: str, case_id: str, step: int, op: str, position: int | None, shape: tuple[int, ...]) -> EvidenceTensor:
            assert case_id == _CASE_ID
            key = role, step, op, position
            calls.append(key)
            tensor = self.records[key]
            assert tensor.shape == shape
            return tensor

        result = verify_policy_compatibility_case(self.spec, case_id=_CASE_ID, a_path=self.a, b_steps=self.b,
                                                  c_steps=self.c, load=load)
        return result, calls


def _case(
    tiny: SupportedModelSpec, dtype: str = "bf16", *, outputs: tuple[int, ...] | None = None,
    candidate_argmax_eos: bool = False,
) -> _Compatibility:
    sequence = (6, 7, tiny.eos_token_id) if outputs is None else outputs
    base = _fixture(replace(tiny, max_position_embeddings=512), dtype, outputs=sequence)
    a_logits = base.b
    b, c = base.b, base.c
    if candidate_argmax_eos:
        first = sequence[0]
        eos = tiny.eos_token_id
        a_logits = _near_tied_prefill(base.spec, a_logits, first, eos)
        b = _near_tied_prefill(base.spec, b, eos, first)
        c = _near_tied_prefill(base.spec, c, eos, first)
    records = {("A" if role == "D-native" else role, step, op, position): tensor
               for (role, step, op, position), tensor in base.records.items()}
    a = _as_a(base.spec, a_logits)
    heads = base.spec.num_attention_heads
    for index, step in enumerate(a.steps[:2]):
        length = len(step.kv.context_token_ids)
        mask_words = tuple(_FINITE_MIN[dtype] if key > query else 0 for query in range(length) for key in range(length))
        shape = (1, heads, length, length)
        for layer in range(base.spec.num_layers):
            prefix = f"layer.{layer}"
            records["A", index, f"{prefix}.attention_mask", None] = _encode(dtype, (1, 1, length, length), mask_words)
            records["A", index, f"{prefix}.attention_unmasked_scores", None] = _encode(dtype, shape, (0,) * (heads * length**2))
            records["A", index, f"{prefix}.attention_scores", None] = _encode(dtype, shape, mask_words * heads)
    forced = tuple(tuple(TeacherForcedStep(step.kv, step.load_logits) for step in path.steps) for path in (b, c))
    return _Compatibility(base.spec, a, forced[0], forced[1], records)


def _at_step(steps: _TeacherSteps, index: int, step: TeacherForcedStep) -> _TeacherSteps:
    return (*steps[:index], step, *steps[index + 1:])


@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
def test_forced_steps_use_a_history_even_if_b_c_logits_prefer_immediate_eos(tiny: SupportedModelSpec, dtype: str) -> None:
    case = _case(tiny, dtype, candidate_argmax_eos=True)
    for path in (case.b, case.c):
        prefill = path[0].load_logits().values[-case.spec.vocab_size:]
        assert max(range(len(prefill)), key=prefill.__getitem__) == tiny.eos_token_id
        assert path[0].kv.output_token_id == 6 and path[1].kv.context_token_ids == (*_PROMPT, 6)
    report, calls = case.verify()
    assert report["status"] == report["legacy_elementwise_compatibility"] == "pass"
    assert report["hard_failure"] is False and report["steps"] == 3
    assert report["captured_steps"] == 2 and report["aligned_positions"] == 4
    assert report["per_op_aligned_positions"] == 3
    assert set(calls) == set(case.records)
    assert not any(step >= 2 or op == "logits" for _, step, op, _ in calls)
    for axis in ("a_to_b", "a_to_c"):
        assert report[axis]["comparisons"] == len(canonical_tiny_ops()) * 3 + 1
        assert report[axis]["failures"] == 0 and report[axis]["hard_failure"] is False


def test_later_full_vocab_drift_is_report_only_and_preserves_a_terminal_history(tiny: SupportedModelSpec) -> None:
    case = _case(tiny)
    step = case.b[2]
    logits = step.load_logits()
    last_row_start = (step.kv.query_tokens - 1) * tiny.vocab_size
    changed = _change_word(logits, last_row_start, _FOUR["bf16"])
    case.b = _at_step(case.b, 2, replace(step, load_logits=_loader(changed)))
    report, _ = case.verify()
    assert report["status"] == report["legacy_elementwise_compatibility"] == "fail"
    assert report["hard_failure"] is False and report["steps"] == 3
    b, c = report["a_to_b"], report["a_to_c"]
    assert b["failures"] == b["element_mismatches"] == 1 and b["max_absolute_error"] == 4.0
    assert b["first_failure"]["op"] == "logits" and b["hard_failure"] is False
    assert c["failures"] == 0 and c["first_failure"] is None


def test_finite_prefill_op_drift_is_reported_on_the_affected_path(tiny: SupportedModelSpec) -> None:
    case = _case(tiny)
    key = ("C", 0, "embedding", 0)
    case.records[key] = _change_word(case.records[key], 0, _FOUR["bf16"])
    report, _ = case.verify()
    assert report["legacy_elementwise_compatibility"] == "fail" and report["hard_failure"] is False
    assert report["a_to_b"]["failures"] == 0
    c = report["a_to_c"]
    assert c["failures"] == c["element_mismatches"] == 1 and c["first_failure"]["op"] == "embedding"


@pytest.mark.parametrize("fault", ["mask-value", "masked-future-does-not-recompute", "future-probability", "unmasked-nan"])
def test_a_dense_attention_requires_raw_additive_mask_witness(tiny: SupportedModelSpec, fault: str) -> None:
    case = _case(tiny)
    # Index 1 is future key 1 of query 0. It isn't compared at this decode
    # step, but the entire dense A trace and additive mask must be valid.
    changes = {
        "mask-value": ("attention_mask", 0x0000),
        "masked-future-does-not-recompute": ("attention_scores", _NEGINF["bf16"]),
        "future-probability": ("attention_probabilities", 0x3F00),
        "unmasked-nan": ("attention_unmasked_scores", 0x7FC1),
    }
    op, word = changes[fault]
    key = ("A", 1, f"layer.0.{op}", None)
    case.records[key] = _change_word(case.records[key], 1, word)
    with pytest.raises(EvidenceError):
        case.verify()


@pytest.mark.parametrize("fault", ["measured-routing", "committed-prefix"])
def test_gqa_and_cached_prefix_are_hard_evidence_boundaries(tiny: SupportedModelSpec, fault: str) -> None:
    case = _case(tiny)
    if fault == "measured-routing":
        base = _kv_tensor(case.spec, 0, 0, range(3))
        case.records["A", 1, "layer.0.routed_key", None] = _route(case.spec, base, swapped=True)
    else:
        step = case.c[1]
        layer = step.kv.layers[0]
        assert layer.key_prefix is not None
        changed = replace(layer, key_prefix=_change_word(layer.key_prefix, 0, _FOUR["bf16"]))
        case.c = _at_step(case.c, 1, replace(step, kv=replace(step.kv, layers=(changed, *step.kv.layers[1:]))))
    with pytest.raises(EvidenceError):
        case.verify()


@pytest.mark.parametrize("fault", ["foreign-history", "wrong-forced-output", "missing-later-step", "hidden-nonfinite", "forged-a-state",
                                   "continued-after-a-eos", "short-a-without-eos"])
def test_forced_claims_and_all_full_logit_rows_are_checked(tiny: SupportedModelSpec, fault: str) -> None:
    invalid_a = {"continued-after-a-eos": (6, tiny.eos_token_id, 7), "short-a-without-eos": (6, 7, 8)}.get(fault)
    case = _case(tiny, outputs=invalid_a)
    if fault == "foreign-history":
        step = case.c[1]
        case.c = _at_step(case.c, 1, replace(step, kv=replace(step.kv, context_token_ids=(*_PROMPT, 9))))
    elif fault == "wrong-forced-output":
        step = case.b[2]
        case.b = _at_step(case.b, 2, replace(step, kv=replace(step.kv, output_token_id=8)))
    elif fault == "missing-later-step":
        case.c = case.c[:-1]
    elif fault == "hidden-nonfinite":
        step = case.b[2]
        changed = _change_word(step.load_logits(), 0, 0x7FC1)
        case.b = _at_step(case.b, 2, replace(step, load_logits=_loader(changed)))
    elif fault == "forged-a-state":
        anchor = case.a.steps[1]
        case.a = _replace_step(case.a, 1, replace(anchor, state_before=case.a.steps[0].state_before))
    with pytest.raises(EvidenceError):
        case.verify()


def test_natural_a_eos_at_prefill_bounds_forced_capture(tiny: SupportedModelSpec) -> None:
    case = _case(tiny, outputs=(tiny.eos_token_id,))
    report, calls = case.verify()
    assert report["status"] == "pass" and report["hard_failure"] is False
    assert report["steps"] == report["captured_steps"] == 1
    assert {step for _, step, _, _ in calls} == {0}


def test_no_eos_requires_all_eight_a_history_steps(tiny: SupportedModelSpec) -> None:
    case = _case(tiny, outputs=tuple(range(6, 14)))
    report, calls = case.verify()
    assert report["status"] == "pass" and report["steps"] == 8
    assert report["aligned_positions"] == 9 and report["per_op_aligned_positions"] == 3
    assert report["a_to_b"]["comparisons"] == len(canonical_tiny_ops()) * 3 + 6
    assert {step for _, step, _, _ in calls} == {0, 1}
