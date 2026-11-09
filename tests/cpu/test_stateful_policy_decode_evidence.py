"""Replay native full-vocabulary logits and canonical sampling state offline."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import replace
from typing import cast

import pytest

from illm.canonical import sha256_json
from illm.model.spec import SupportedModelSpec
from illm.policy_inputs import GREEDY_SAMPLING_DIGEST, SAMPLE_SAMPLING_DIGEST
from illm.policy_tensor_evidence import EvidenceError, EvidenceTensor
from illm.sampling import SamplingSpec
from illm.stateful_policy_decode_evidence import DecodePathEvidence, DecodeStepEvidence, verify_policy_decode_sequence
from test_stateful_policy_kv_evidence import _CASE_ID, _ONE_WORD, _PROMPT, _change_word, _encode, _steps
from test_stateful_policy_kv_evidence import bf16 as bf16
from test_stateful_policy_kv_evidence import fp16 as fp16
from test_stateful_policy_kv_evidence import tiny as tiny


_GREEDY = SamplingSpec(actual_seed=7)
_SAMPLE = SamplingSpec(mode="sample", temperature=0.8, top_k=50, top_p=0.9, actual_seed=7)


def _state(sampling: SamplingSpec, position: int) -> dict[str, object]:
    addresses = [
        {"absolute_output_pos": output, "draw_kind": 0, "draw_index": 0}
        for output in range(position) if sampling.mode == "sample"
    ]
    value = {
        "request_id": _CASE_ID, "sampling_spec_digest": sampling.digest, "next_output_position": position,
        "rng_draws_consumed": len(addresses), "committed_draw_addresses": addresses,
    }
    return {"digest": sha256_json(value), "value": value}


def _logits(spec: SupportedModelSpec, queries: int, token: int, sampling: SamplingSpec) -> EvidenceTensor:
    vocab = spec.vocab_size
    dtype = spec.runtime_dtype
    one = _ONE_WORD[dtype]
    initial = [0] * vocab
    initial[1] = one
    if sampling.mode == "sample":
        # Seed 7 lane0 uniforms at positions 0 and 1 are >0.5 and <0.5.
        # Equal mass on IDs 6 and 9 therefore selects 9, then 6.
        assert dtype == "fp32"
        last = [0xC3000000] * vocab  # -128, negligible compared to the two retained candidates.
        last[6] = last[9] = one
    else:
        last = [0] * vocab
        last[token] = last[token + 1] = one  # Canonical greedy selects the lower ID on a tie.
    return _encode(dtype, (1, queries, vocab), tuple(initial * (queries - 1) + last))


def _loader(logits: EvidenceTensor) -> Callable[[], EvidenceTensor]:
    return lambda: logits


def _tapes(
    spec: SupportedModelSpec, *, outputs: tuple[int, ...] = (6, 7), sampling: SamplingSpec = _GREEDY,
) -> tuple[DecodePathEvidence, DecodePathEvidence]:
    b, c = _steps(spec, outputs)
    finish = "EOS" if outputs[-1] == spec.eos_token_id else "MAX_NEW_TOKENS"
    tapes: list[DecodePathEvidence] = []
    for trace in (b, c):
        steps: list[DecodeStepEvidence] = []
        for index, kv in enumerate(trace):
            logits = _logits(spec, kv.query_tokens, kv.output_token_id, sampling)
            steps.append(DecodeStepEvidence(kv, _loader(logits), _state(sampling, index),
                                            _state(sampling, index + 1)))
        tapes.append(DecodePathEvidence(tuple(steps), outputs, finish))
    return tapes[0], tapes[1]


def _replace_step(path: DecodePathEvidence, index: int, step: DecodeStepEvidence) -> DecodePathEvidence:
    steps = path.steps
    return replace(path, steps=(*steps[:index], step, *steps[index + 1:]))


def _replace_logits(path: DecodePathEvidence, index: int, logits: EvidenceTensor) -> DecodePathEvidence:
    return _replace_step(path, index, replace(path.steps[index], load_logits=_loader(logits)))


def _verify(
    spec: SupportedModelSpec, b: DecodePathEvidence, c: DecodePathEvidence, *, sampling: SamplingSpec = _GREEDY,
    maximum: int | None = None,
) -> dict[str, object]:
    limit = len(b.steps) if maximum is None else maximum
    return verify_policy_decode_sequence(spec, case_id=_CASE_ID, input_token_ids=_PROMPT, max_new_tokens=limit,
                                         capacity_tokens=len(_PROMPT) + limit, sampling_spec=sampling, b_path=b, c_path=c)


def _record(value: object) -> Mapping[str, object]:
    return cast(Mapping[str, object], value)


@pytest.mark.parametrize(("sampling", "outputs", "draws", "digest"), [
    (_GREEDY, (6, 7), 0, GREEDY_SAMPLING_DIGEST),
    (_SAMPLE, (9, 6), 2, SAMPLE_SAMPLING_DIGEST),
])
def test_replays_last_vocab_row_and_exact_committed_state(
    tiny: SupportedModelSpec, sampling: SamplingSpec, outputs: tuple[int, ...], draws: int, digest: str,
) -> None:
    b, c = _tapes(tiny, outputs=outputs, sampling=sampling)
    result = _verify(tiny, b, c, sampling=sampling)
    assert result["status"] == "pass" and result["hard_failure"] is False
    assert result["output_token_ids"] == list(outputs) and result["finish_reason"] == "MAX_NEW_TOKENS"
    assert result["sampling_spec_digest"] == digest
    by_path = _record(result["path_evidence"])
    assert set(by_path) == {"B", "C"}
    for role, path in (("B", b), ("C", c)):
        report = _record(by_path[role])
        assert report["full_logits_sha256"] == [step.load_logits().raw_sha256 for step in path.steps]
        assert report["final_state_digest"] == _state(sampling, len(outputs))["digest"]
        assert report["rng_draws_consumed"] == draws
    logits = _record(result["b_to_c_logits"])
    assert logits["comparisons"] == 3 and logits["failures"] == logits["bitwise_mismatches"] == 0
    assert _record(result["kv"])["status"] == "pass"
    assert result["verification_digest"] == sha256_json({
        key: value for key, value in result.items() if key != "verification_digest"
    })


def test_loads_each_native_logits_tensor_once_in_step_order(tiny: SupportedModelSpec) -> None:
    b, c = _tapes(tiny)
    reads: list[tuple[str, int]] = []

    def counted(role: str, step: DecodeStepEvidence) -> DecodeStepEvidence:
        def load() -> EvidenceTensor:
            reads.append((role, step.kv.step_index))
            return step.load_logits()

        return replace(step, load_logits=load)

    b = replace(b, steps=tuple(counted("B", step) for step in b.steps))
    c = replace(c, steps=tuple(counted("C", step) for step in c.steps))
    assert _verify(tiny, b, c)["status"] == "pass"
    assert reads == [("B", 0), ("C", 0), ("B", 1), ("C", 1)]


@pytest.mark.parametrize("row", ["prefill-first", "decode-old", "decode-last"])
def test_b_c_compare_all_prefill_rows_but_only_last_decode_row(tiny: SupportedModelSpec, row: str) -> None:
    b, c = _tapes(tiny)
    index = 0 if row == "prefill-first" else 1
    baseline = b.steps[index].load_logits()
    # Raise a non-winning last-row token only if it is still below the winner.
    # For a historical row, choose a large value which would change its argmax.
    offset = (b.steps[index].kv.query_tokens - 1) * tiny.vocab_size if row == "decode-last" else 0
    changed = _change_word(baseline, offset, 0x3F000000 if row == "decode-last" else 0x40800000)
    b = _replace_logits(b, index, changed)
    result = _verify(tiny, b, c)
    metrics = _record(result["b_to_c_logits"])
    mismatch = row != "decode-old"
    assert result["hard_failure"] is mismatch
    assert metrics["comparisons"] == 3
    assert metrics["bitwise_mismatches"] == metrics["failures"] == int(mismatch)
    assert (metrics["first_failure"] is not None) is mismatch


@pytest.mark.parametrize(("role", "index", "offset", "word"), [
    ("B", 1, 0, 0x7F800000),   # Earlier full-context B row is never compared at decode.
    ("C", 0, 0, 0x7FC00001),  # Earlier prefill row is not the sampling row.
    ("C", 1, 0, 0xFF800000),
])
def test_nonfinite_logit_anywhere_in_native_tensor_is_invalid(
    tiny: SupportedModelSpec, role: str, index: int, offset: int, word: int,
) -> None:
    b, c = _tapes(tiny)
    original = b if role == "B" else c
    changed = _replace_logits(original, index, _change_word(original.steps[index].load_logits(), offset, word))
    with pytest.raises(EvidenceError):
        _verify(tiny, changed if role == "B" else b, changed if role == "C" else c)


@pytest.mark.parametrize("fault", ["bool-position", "bool-address", "rehash-stale-address", "wrong-digest", "foreign-request"])
def test_state_tape_requires_canonical_committed_addresses(tiny: SupportedModelSpec, fault: str) -> None:
    b, c = _tapes(tiny, outputs=(9, 6), sampling=_SAMPLE)
    index = 0 if fault == "bool-position" else 1
    state = deepcopy(dict(c.steps[index].state_before))
    value = cast(dict[str, object], state["value"])
    if fault == "bool-position":
        value["next_output_position"] = False
    elif fault in {"bool-address", "rehash-stale-address"}:
        addresses = cast(list[dict[str, object]], value["committed_draw_addresses"])
        addresses[0]["absolute_output_pos"] = False if fault == "bool-address" else 1
    elif fault == "foreign-request":
        value["request_id"] = "other-request"
    if fault in {"rehash-stale-address", "foreign-request"}:
        state["digest"] = sha256_json(value)
    elif fault == "wrong-digest":
        state["digest"] = "0" * 64
    changed = _replace_step(c, index, replace(c.steps[index], state_before=state))
    with pytest.raises(EvidenceError):
        _verify(tiny, b, changed, sampling=_SAMPLE)


def test_commit_tape_cannot_report_unchanged_state_after_a_sample(tiny: SupportedModelSpec) -> None:
    b, c = _tapes(tiny, outputs=(9, 6), sampling=_SAMPLE)
    changed = _replace_step(c, 0, replace(c.steps[0], state_after=c.steps[0].state_before))
    with pytest.raises(EvidenceError):
        _verify(tiny, b, changed, sampling=_SAMPLE)


@pytest.mark.parametrize("fault", ["chosen-token", "path-tokens", "wrong-finish", "early-stop", "wrong-sampling-seed", "short-vocab"])
def test_token_selection_and_completion_are_derived_from_full_vocab(
    tiny: SupportedModelSpec, fault: str,
) -> None:
    b, c = _tapes(tiny)
    sampling = _GREEDY if fault != "wrong-sampling-seed" else replace(_GREEDY, actual_seed=8)
    if fault == "chosen-token":
        c = _replace_logits(c, 1, _logits(tiny, 1, 8, sampling))
    elif fault == "path-tokens":
        c = replace(c, output_token_ids=(6, 8))
    elif fault == "wrong-finish":
        c = replace(c, finish_reason="EOS")
    elif fault == "short-vocab":
        shorter = _encode("fp32", (1, 1, tiny.vocab_size - 1), (0,) * (tiny.vocab_size - 1))
        c = _replace_logits(c, 1, shorter)
    with pytest.raises(EvidenceError):
        _verify(tiny, b, c, sampling=sampling, maximum=3 if fault == "early-stop" else 2)


def test_natural_eos_ends_before_maximum_without_a_second_step(tiny: SupportedModelSpec) -> None:
    b, c = _tapes(tiny, outputs=(tiny.eos_token_id,))
    result = _verify(tiny, b, c, maximum=3)
    assert result["status"] == "pass" and result["finish_reason"] == "EOS"
    assert result["output_token_ids"] == [tiny.eos_token_id]


@pytest.mark.parametrize(("fixture", "drift", "hard_failure"), [
    ("bf16", 0x3D00, False),  # 0.03125
    ("bf16", 0x3E00, True),   # 0.125
    ("fp16", 0x1C00, False),  # 0.00390625
    ("fp16", 0x2400, True),   # 0.015625
])
def test_native_full_vocab_logits_use_registered_dtype_tolerances(
    request: pytest.FixtureRequest, fixture: str, drift: int, hard_failure: bool,
) -> None:
    spec = request.getfixturevalue(fixture)
    b, c = _tapes(spec, outputs=(6,))
    original = c.steps[0].load_logits()
    c = _replace_logits(c, 0, _change_word(original, spec.vocab_size, drift))
    result = _verify(spec, b, c)
    metrics = _record(result["b_to_c_logits"])
    assert result["hard_failure"] is hard_failure
    assert result["status"] == ("fail" if hard_failure else "pass")
    assert metrics["bitwise_mismatches"] == 1 and metrics["failures"] == int(hard_failure)


def test_rejects_fp32_substitution_for_native_bf16_logits_and_sample_mode(bf16: SupportedModelSpec) -> None:
    b, c = _tapes(bf16, outputs=(6,))
    original = c.steps[0].load_logits()
    wrong_dtype = _encode("fp32", original.shape, (0,) * len(original.values))
    with pytest.raises(EvidenceError):
        _verify(bf16, b, _replace_logits(c, 0, wrong_dtype))
    with pytest.raises(EvidenceError):
        _verify(bf16, b, c, sampling=_SAMPLE)
