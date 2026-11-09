"""Compare the independent ordinary and adapter logits against aligned B/C rows."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import cast

import pytest

from illm.model.spec import SupportedModelSpec
from illm.policy_tensor_evidence import EvidenceError, EvidenceTensor
from illm.sampling import SamplingSpec
from illm.stateful_policy_decode_evidence import (
    DecodePathEvidence,
    NativeOracleLogitsStep,
    verify_policy_decode_sequence,
)
from test_stateful_policy_decode_evidence import _GREEDY, _SAMPLE, _loader, _replace_logits, _tapes
from test_stateful_policy_kv_evidence import _CASE_ID, _PROMPT, _change_word, _encode
from test_stateful_policy_kv_evidence import bf16 as bf16
from test_stateful_policy_kv_evidence import fp16 as fp16
from test_stateful_policy_kv_evidence import tiny as tiny


_NativeSteps = tuple[NativeOracleLogitsStep, ...]


def _d_steps(b: DecodePathEvidence) -> _NativeSteps:
    return tuple(NativeOracleLogitsStep(step.kv.step_index, step.kv.context_token_ids, step.kv.query_positions,
                                       step.load_logits, step.load_logits)
                 for step in b.steps)


def _verify(
    spec: SupportedModelSpec, b: DecodePathEvidence, c: DecodePathEvidence, d: _NativeSteps | None, *,
    sampling: SamplingSpec = _GREEDY,
) -> dict[str, object]:
    maximum = len(b.steps)
    return verify_policy_decode_sequence(spec, case_id=_CASE_ID, input_token_ids=_PROMPT, max_new_tokens=maximum,
                                         capacity_tokens=len(_PROMPT) + maximum, sampling_spec=sampling,
                                         b_path=b, c_path=c, d_steps=d)


def _record(value: object) -> Mapping[str, object]:
    return cast(Mapping[str, object], value)


def _metrics(result: dict[str, object], name: str) -> Mapping[str, object]:
    return _record(_record(result["native_oracle"])[name])


def _at_step(d: _NativeSteps, index: int, replacement: NativeOracleLogitsStep) -> _NativeSteps:
    return (*d[:index], replacement, *d[index + 1:])


def test_full_native_adapter_check_and_aligned_comparisons_load_each_record_once(tiny: SupportedModelSpec) -> None:
    b, c = _tapes(tiny, outputs=(9, 6), sampling=_SAMPLE)
    calls: list[tuple[str, int]] = []

    def counted(role: str, step: int, load: Callable[[], EvidenceTensor]) -> Callable[[], EvidenceTensor]:
        def read() -> EvidenceTensor:
            calls.append((role, step))
            return load()

        return read

    d = tuple(replace(step, load_ordinary_logits=counted("ordinary", step.step_index, step.load_ordinary_logits),
                      load_adapter_logits=counted("adapter", step.step_index, step.load_adapter_logits)) for step in _d_steps(b))
    result = _verify(tiny, b, c, d, sampling=_SAMPLE)
    assert result["status"] == "pass" and result["hard_failure"] is False
    assert result["output_token_ids"] == [9, 6]
    assert sorted(calls) == [("adapter", 0), ("adapter", 1), ("ordinary", 0), ("ordinary", 1)]
    pins = [step.load_logits().raw_sha256 for step in b.steps]
    oracle = _record(result["native_oracle"])
    assert oracle["full_logits_sha256"] == {"ordinary": pins, "adapter": pins}
    assert oracle["context_scope"] == "aligned-candidate-history" and oracle["expected_logits"] == "ordinary"
    for name, comparisons in (("ordinary_to_adapter", 2), ("d_to_b_logits", 3), ("d_to_c_logits", 3)):
        metrics = _metrics(result, name)
        assert metrics["comparisons"] == comparisons and metrics["failures"] == metrics["bitwise_mismatches"] == 0
        assert metrics["first_failure"] is None
    assert "native_oracle" not in _verify(tiny, b, c, None, sampling=_SAMPLE)


@pytest.mark.parametrize(("modify_b", "modify_c"), [(True, True), (True, False), (False, True)])
def test_d_native_hard_failure_is_independent_from_b_c_parity(
    tiny: SupportedModelSpec, modify_b: bool, modify_c: bool,
) -> None:
    b, c = _tapes(tiny)
    d = _d_steps(b)
    if modify_b:
        full = b.steps[1].load_logits()
        b = _replace_logits(b, 1, _change_word(full, 2 * tiny.vocab_size, 0x3F000000))
    if modify_c:
        c = _replace_logits(c, 1, _change_word(c.steps[1].load_logits(), 0, 0x3F000000))

    result = _verify(tiny, b, c, d)
    assert result["status"] == "fail" and result["hard_failure"] is True
    assert result["output_token_ids"] == [6, 7]
    assert _record(result["b_to_c_logits"])["failures"] == int(modify_b != modify_c)
    assert _metrics(result, "ordinary_to_adapter")["failures"] == 0
    for role, modified in (("b", modify_b), ("c", modify_c)):
        checks = _metrics(result, f"d_to_{role}_logits")
        assert checks["failures"] == checks["bitwise_mismatches"] == int(modified)
        assert (checks["first_failure"] is not None) is modified


@pytest.mark.parametrize("absolute_position", [0, 2])
def test_adapter_check_covers_full_decode_tensor_and_keeps_ordinary_as_expected(
    tiny: SupportedModelSpec, absolute_position: int,
) -> None:
    b, c = _tapes(tiny)
    d = _d_steps(b)
    old = d[1].load_adapter_logits()
    # Position zero is never compared to B/C at this decode step.
    changed = _change_word(old, absolute_position * tiny.vocab_size, 0x40800000)
    d = _at_step(d, 1, replace(d[1], load_adapter_logits=_loader(changed)))

    result = _verify(tiny, b, c, d)
    assert result["status"] == "fail" and result["hard_failure"] is True
    assert _metrics(result, "ordinary_to_adapter")["failures"] == 1
    assert _metrics(result, "d_to_b_logits")["failures"] == _metrics(result, "d_to_c_logits")["failures"] == 0


@pytest.mark.parametrize(("fixture", "sign", "hard_failure"), [
    ("tiny", 0x80000000, True), ("bf16", 0x8000, False), ("fp16", 0x8000, False),
])
def test_adapter_signed_zero_uses_exact_value_for_low_precision_and_bytes_for_tiny(
    request: pytest.FixtureRequest, fixture: str, sign: int, hard_failure: bool,
) -> None:
    spec = request.getfixturevalue(fixture)
    b, c = _tapes(spec, outputs=(6,))
    d = _d_steps(b)
    ordinary = d[0].load_ordinary_logits()
    signed = _change_word(ordinary, 0, sign)
    assert signed.values == ordinary.values and signed.raw != ordinary.raw
    d = (replace(d[0], load_adapter_logits=_loader(signed)),)

    result = _verify(spec, b, c, d)
    assert result["status"] == ("fail" if hard_failure else "pass")
    assert result["hard_failure"] is hard_failure
    exact = _metrics(result, "ordinary_to_adapter")
    assert exact["bitwise_mismatches"] == 1 and exact["failures"] == int(hard_failure)


def test_d_is_expected_side_of_bf16_directional_tolerance(bf16: SupportedModelSpec) -> None:
    b, c = _tapes(bf16, outputs=(6,))
    b_value = _change_word(b.steps[0].load_logits(), 0, 0x3DC2)
    d_value = _change_word(b.steps[0].load_logits(), 0, 0x3D00)
    delta = b_value.values[0] - d_value.values[0]
    assert 0.0625 + 0.02 * d_value.values[0] < delta <= 0.0625 + 0.02 * b_value.values[0]
    b = _replace_logits(b, 0, b_value)
    c = _replace_logits(c, 0, b_value)
    d = (replace(_d_steps(b)[0], load_ordinary_logits=_loader(d_value), load_adapter_logits=_loader(d_value)),)

    result = _verify(bf16, b, c, d)
    assert result["hard_failure"] is True
    assert _record(result["b_to_c_logits"])["failures"] == 0
    assert _metrics(result, "d_to_b_logits")["failures"] == _metrics(result, "d_to_c_logits")["failures"] == 1


def test_fp16_native_drift_within_frozen_tolerance_is_reported_but_passes(fp16: SupportedModelSpec) -> None:
    b, c = _tapes(fp16, outputs=(6,))
    d = _d_steps(b)
    changed = _change_word(d[0].load_ordinary_logits(), 0, 0x1C00)  # 0.00390625
    d = (replace(d[0], load_ordinary_logits=_loader(changed), load_adapter_logits=_loader(changed)),)

    result = _verify(fp16, b, c, d)
    assert result["status"] == "pass" and result["hard_failure"] is False
    for role in ("b", "c"):
        metrics = _metrics(result, f"d_to_{role}_logits")
        assert metrics["bitwise_mismatches"] == 1 and metrics["failures"] == 0


@pytest.mark.parametrize("fault", ["missing-step", "wrong-index", "bool-index", "other-history", "shifted-positions",
                                   "bool-position", "padded-full-logits", "wrong-dtype", "old-row-ordinary-inf",
                                   "old-row-adapter-nan"])
def test_native_d_requires_exact_context_storage_and_all_finite_full_rows(tiny: SupportedModelSpec, fault: str) -> None:
    b, c = _tapes(tiny)
    d = _d_steps(b)
    if fault == "missing-step":
        d = d[:1]
    else:
        step = d[1]
        if fault == "wrong-index":
            step = replace(step, step_index=0)
        elif fault == "bool-index":
            step = replace(step, step_index=True)
        elif fault == "other-history":
            step = replace(step, context_token_ids=(*_PROMPT, 9))
        elif fault == "shifted-positions":
            step = replace(step, query_positions=(1, 2, 3))
        elif fault == "bool-position":
            step = replace(step, query_positions=(False, 1, 2))
        elif fault == "padded-full-logits":
            shape = (1, 4, tiny.vocab_size)
            step = replace(step, load_ordinary_logits=_loader(_encode("fp32", shape, (0,) * (4 * tiny.vocab_size))))
        elif fault == "wrong-dtype":
            native = step.load_adapter_logits()
            step = replace(step, load_adapter_logits=_loader(_encode("bf16", native.shape, (0,) * len(native.values))))
        elif fault == "old-row-ordinary-inf":
            step = replace(step, load_ordinary_logits=_loader(_change_word(step.load_ordinary_logits(), 0, 0x7F800000)))
        else:
            step = replace(step, load_adapter_logits=_loader(_change_word(step.load_adapter_logits(), 0, 0x7FC00001)))
        d = _at_step(d, 1, step)
    with pytest.raises(EvidenceError):
        _verify(tiny, b, c, d)
