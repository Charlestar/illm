"""Replay each numerical policy path against its own generated context."""

from __future__ import annotations

from dataclasses import replace
from typing import Never

import pytest

from illm.canonical import sha256_json
from illm.model.spec import SupportedModelSpec
from illm.numerical_policy import candidate_policy, legacy_policy
from illm.policy_tensor_evidence import EvidenceError
from illm.sampling import SamplingSpec
from illm.stateful_policy_decode_evidence import DecodePathEvidence, verify_policy_decode_path
from illm.stateful_policy_kv_evidence import KVStepEvidence
from test_stateful_policy_decode_evidence import _GREEDY, _SAMPLE, _replace_logits, _replace_step, _state, _tapes
from test_stateful_policy_kv_evidence import _CASE_ID, _PROMPT, _change_word, _encode
from test_stateful_policy_kv_evidence import bf16 as bf16
from test_stateful_policy_kv_evidence import tiny as tiny


def _as_a(spec: SupportedModelSpec, full: DecodePathEvidence) -> DecodePathEvidence:
    digest = legacy_policy(spec.runtime_dtype).digest
    return replace(full, steps=tuple(replace(step, kv=replace(step.kv, policy_digest=digest, layers=())) for step in full.steps))


def _replace_kv(path: DecodePathEvidence, index: int, kv: KVStepEvidence) -> DecodePathEvidence:
    return _replace_step(path, index, replace(path.steps[index], kv=kv))


def _verify(
    spec: SupportedModelSpec, role: str, path: DecodePathEvidence, *, sampling: SamplingSpec = _GREEDY,
    maximum: int = 2, capacity: int | None = None,
) -> dict[str, object]:
    return verify_policy_decode_path(
        spec, case_id=_CASE_ID, input_token_ids=_PROMPT, max_new_tokens=maximum,
        capacity_tokens=len(_PROMPT) + maximum if capacity is None else capacity,
        sampling_spec=sampling, path_id=role, path=path,
    )


def test_free_running_paths_use_own_outputs_when_a_and_candidates_diverge(tiny: SupportedModelSpec) -> None:
    full_a, _ = _tapes(tiny, outputs=(9, 10))
    a = _as_a(tiny, full_a)
    b, c = _tapes(tiny, outputs=(6, 7))
    for role, path, expected in (("A", a, [9, 10]), ("B", b, [6, 7]), ("C", c, [6, 7])):
        report = _verify(tiny, role, path)
        assert report["path_id"] == role
        assert report["output_token_ids"] == expected
        assert report["finish_reason"] == "MAX_NEW_TOKENS" and report["rng_draws_consumed"] == 0
        assert report["final_state_digest"] == _state(_GREEDY, 2)["digest"]
        assert report["full_logits_sha256"] == [step.load_logits().raw_sha256 for step in path.steps]
        assert report["verification_digest"] == sha256_json({
            key: value for key, value in report.items() if key != "verification_digest"
        })

    forced_context = replace(a.steps[1].kv, context_token_ids=b.steps[1].kv.context_token_ids)
    with pytest.raises(EvidenceError):
        _verify(tiny, "A", _replace_kv(a, 1, forced_context))


def test_a_native_bf16_logits_use_legacy_policy_for_that_dtype(bf16: SupportedModelSpec) -> None:
    full, _ = _tapes(bf16, outputs=(6,))
    a = _as_a(bf16, full)
    assert _verify(bf16, "A", a, maximum=1)["output_token_ids"] == [6]
    wrong = replace(a.steps[0].kv, policy_digest=legacy_policy("fp16").digest)
    with pytest.raises(EvidenceError):
        _verify(bf16, "A", _replace_kv(a, 0, wrong), maximum=1)


@pytest.mark.parametrize("role", ["A", "B", "C"])
def test_natural_eos_completes_path_before_requested_limit(tiny: SupportedModelSpec, role: str) -> None:
    b, c = _tapes(tiny, outputs=(tiny.eos_token_id,))
    path = {"A": _as_a(tiny, b), "B": b, "C": c}[role]
    result = _verify(tiny, role, path, maximum=3)
    assert result["output_token_ids"] == [tiny.eos_token_id]
    assert result["finish_reason"] == "EOS" and result["rng_draws_consumed"] == 0
    assert result["final_state_digest"] == _state(_GREEDY, 1)["digest"]


def test_stochastic_path_replays_committed_draws_independent_of_b_c(tiny: SupportedModelSpec) -> None:
    b, _ = _tapes(tiny, outputs=(9, 6), sampling=_SAMPLE)
    a = _as_a(tiny, b)
    result = _verify(tiny, "A", a, sampling=_SAMPLE)
    assert result["output_token_ids"] == [9, 6] and result["rng_draws_consumed"] == 2
    assert result["final_state_digest"] == _state(_SAMPLE, 2)["digest"]
    stale = replace(a.steps[1], state_before=a.steps[0].state_before)
    with pytest.raises(EvidenceError):
        _verify(tiny, "A", _replace_step(a, 1, stale), sampling=_SAMPLE)


def test_cached_path_replay_accepts_geometry_without_per_layer_capture(tiny: SupportedModelSpec) -> None:
    _, c = _tapes(tiny)
    c = replace(c, steps=tuple(replace(step, kv=replace(step.kv, layers=())) for step in c.steps))
    report = _verify(tiny, "C", c)
    assert report["output_token_ids"] == [6, 7] and report["finish_reason"] == "MAX_NEW_TOKENS"


@pytest.mark.parametrize("fault", ["candidate-as-a", "legacy-as-b", "a-kv", "a-layers", "c-policy", "c-position", "c-fence",
                                   "path-id"])
def test_role_geometry_and_policy_are_bound_before_loading_logits(tiny: SupportedModelSpec, fault: str) -> None:
    b, c = _tapes(tiny)
    a = _as_a(tiny, b)
    role, path = "A", a
    if fault == "candidate-as-a":
        path = _replace_kv(a, 1, replace(a.steps[1].kv, policy_digest=candidate_policy("fp32").digest))
    elif fault == "legacy-as-b":
        role, path = "B", a
    elif fault == "a-kv":
        path = _replace_kv(a, 1, replace(a.steps[1].kv, kv_after=1))
    elif fault == "a-layers":
        path = _replace_kv(a, 1, replace(a.steps[1].kv, layers=b.steps[1].kv.layers))
    elif fault in {"c-policy", "c-position", "c-fence"}:
        role = "C"
        step = c.steps[1].kv
        if fault == "c-policy":
            step = replace(step, policy_digest=legacy_policy("fp32").digest)
        elif fault == "c-position":
            step = replace(step, query_positions=(0,))
        else:
            step = replace(step, fence_complete=False)
        path = _replace_kv(c, 1, step)
    else:
        role = "D-native"

    def unexpected_load() -> Never:
        pytest.fail("malformed step tried to load logits")

    index = 0 if fault == "path-id" else 1
    path = _replace_step(path, index, replace(path.steps[index], load_logits=unexpected_load))
    with pytest.raises(EvidenceError):
        _verify(tiny, role, path)


@pytest.mark.parametrize("fault", ["prefill-width", "decode-width", "hidden-row-nonfinite", "selected-token", "claimed-output",
                                   "wrong-finish", "overrun", "early-stop", "capacity", "continued-after-eos"])
def test_rejects_raw_or_terminal_claims_that_disagree_with_replay(tiny: SupportedModelSpec, fault: str) -> None:
    outputs = (tiny.eos_token_id, 7) if fault == "continued-after-eos" else (6, 7)
    b, _ = _tapes(tiny, outputs=outputs)
    a = _as_a(tiny, b)
    maximum = {"overrun": 1, "early-stop": 3}.get(fault, 2)
    capacity = len(_PROMPT) + maximum - 1 if fault == "capacity" else None
    if fault in {"prefill-width", "decode-width"}:
        step = 0 if fault == "prefill-width" else 1
        replacement = _encode("fp32", (1, 1, tiny.vocab_size), (0,) * tiny.vocab_size)
        a = _replace_logits(a, step, replacement)
    elif fault == "hidden-row-nonfinite":
        full = a.steps[1].load_logits()
        a = _replace_logits(a, 1, _change_word(full, 0, 0x7F800000))
    elif fault == "selected-token":
        full = a.steps[1].load_logits()
        a = _replace_logits(a, 1, _change_word(full, 2 * tiny.vocab_size + 8, 0x40800000))
    elif fault == "claimed-output":
        a = replace(a, output_token_ids=(6, 8))
    elif fault == "wrong-finish":
        a = replace(a, finish_reason="EOS")
    with pytest.raises(EvidenceError):
        _verify(tiny, "A", a, maximum=maximum, capacity=capacity)
