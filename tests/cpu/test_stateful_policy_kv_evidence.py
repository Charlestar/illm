"""Exercise native KV continuity and B's independent same-step recomputation."""

from __future__ import annotations

import json
import struct
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from illm.canonical import sha256_bytes, sha256_json
from illm.model.spec import SupportedModelSpec
from illm.numerical_policy import candidate_policy, legacy_policy
from illm.policy_tensor_evidence import EvidenceError, EvidenceTensor
from illm.stateful_policy_kv_evidence import KVLayerEvidence, KVStepEvidence, verify_policy_kv_sequence
from test_stateful_policy_attention_evidence import _load_spec, _tensor


_PROMPT = (4, 5)
_OUTPUT = (6, 7, 8)
_CASE_ID = "fixed-00"
_ONE_WORD = {"fp32": 0x3F800000, "bf16": 0x3F80, "fp16": 0x3C00}
_STATS = ("committed_prefix_continuity", "b_to_c_prefix", "b_to_c_appended")
_Steps = tuple[KVStepEvidence, ...]


@pytest.fixture(scope="module")
def tiny() -> SupportedModelSpec:
    root = Path(__file__).resolve().parents[2]
    record = json.loads((root / "fixtures/tiny-decoder/supported-model-spec.json").read_bytes())
    identity = record.pop("spec_id")
    spec = SupportedModelSpec(**record)
    assert spec.spec_id == identity
    return spec


@pytest.fixture(scope="module")
def bf16() -> SupportedModelSpec:
    return _load_spec("bf16")


@pytest.fixture(scope="module")
def fp16() -> SupportedModelSpec:
    return _load_spec("fp16")


def _encode(dtype: str, shape: tuple[int, ...], words: tuple[int, ...]) -> EvidenceTensor:
    if dtype != "fp32":
        return _tensor(shape, words, dtype=dtype)
    raw = struct.pack(f"<{len(words)}I", *words)
    values = tuple(item[0] for item in struct.iter_unpack("<f", raw))
    return EvidenceTensor(dtype, shape, values, sha256_bytes(raw), raw)


def _word(dtype: str, layer: int, kind: int, head: int, position: int, coordinate: int) -> int:
    if kind == 0 and head == 1 and position == 0 and coordinate == 0:
        return 0
    return _ONE_WORD[dtype] + layer + 3 * kind + 5 * head + 7 * position + coordinate


def _kv_tensor(spec: SupportedModelSpec, layer: int, kind: int, positions: range) -> EvidenceTensor:
    # The wire layout is [batch, KV head, token, head dimension], including for committed prefixes.
    shape = (1, spec.num_kv_heads, len(positions), spec.head_dim)
    words = tuple(
        _word(spec.runtime_dtype, layer, kind, head, position, coordinate)
        for head in range(spec.num_kv_heads)
        for position in positions
        for coordinate in range(spec.head_dim)
    )
    return _encode(spec.runtime_dtype, shape, words)


def _steps(spec: SupportedModelSpec, outputs: tuple[int, ...] = _OUTPUT, *, captured: int | None = None) -> tuple[_Steps, _Steps]:
    capture_count = (len(outputs) if spec.runtime_dtype == "fp32" else 2) if captured is None else captured
    b_steps: list[KVStepEvidence] = []
    c_steps: list[KVStepEvidence] = []
    digest = candidate_policy(spec.runtime_dtype).digest
    for index, output in enumerate(outputs):
        context = _PROMPT + outputs[:index]
        length = len(context)
        before = length - 1 if index else 0
        b_layers: list[KVLayerEvidence] = []
        c_layers: list[KVLayerEvidence] = []
        for layer in range(spec.num_layers if index < capture_count else 0):
            keys = tuple(_kv_tensor(spec, layer, 0, range(pos, pos + 1)) for pos in range(length))
            values = tuple(_kv_tensor(spec, layer, 1, range(pos, pos + 1)) for pos in range(length))
            b_layers.append(KVLayerEvidence(layer, keys, values))
            c_layers.append(KVLayerEvidence(
                layer, keys[before:], values[before:],
                _kv_tensor(spec, layer, 0, range(before)) if before else None,
                _kv_tensor(spec, layer, 1, range(before)) if before else None,
            ))
        b_steps.append(KVStepEvidence(index, context, output, length, 0, 0, None, digest,
                                      query_positions=tuple(range(length)), layers=tuple(b_layers)))
        c_steps.append(KVStepEvidence(index, context, output, length - before, before, length, True, digest,
                                      query_positions=tuple(range(before, length)), layers=tuple(c_layers)))
    return tuple(b_steps), tuple(c_steps)


def _change_word(tensor: EvidenceTensor, index: int, word: int | None = None) -> EvidenceTensor:
    form = "I" if tensor.dtype == "fp32" else "H"
    words = [item[0] for item in struct.iter_unpack(f"<{form}", tensor.raw)]
    words[index] = words[index] + 1 if word is None else word
    return _encode(tensor.dtype, tensor.shape, tuple(words))


def _layer_at(steps: _Steps, step: int, layer: int, updated: KVLayerEvidence) -> _Steps:
    layers = steps[step].layers
    return steps[:step] + (replace(steps[step], layers=layers[:layer] + (updated,) + layers[layer + 1:]),) + steps[step + 1:]


def _verify(
    spec: SupportedModelSpec, b: _Steps, c: _Steps, *, max_new_tokens: int = 3, capacity_tokens: int | None = None,
) -> dict[str, object]:
    capacity = len(_PROMPT) + max_new_tokens if capacity_tokens is None else capacity_tokens
    return verify_policy_kv_sequence(spec, case_id=_CASE_ID, input_token_ids=_PROMPT, max_new_tokens=max_new_tokens,
                                     capacity_tokens=capacity, b_steps=b, c_steps=c)


def _stats(result: dict[str, object], category: str) -> dict[str, object]:
    return cast(dict[str, object], result[category])


def test_same_empty_bytes_cannot_bypass_tensor_validation(tiny: SupportedModelSpec) -> None:
    b, c = _steps(tiny, (_OUTPUT[0],))
    shape = b[0].layers[0].key_rows[0].shape
    forged = cast(EvidenceTensor, SimpleNamespace(dtype="fp32", shape=shape, raw=b"", values=(), raw_sha256="forged"))
    left, right = b[0].layers[0], c[0].layers[0]
    b = _layer_at(b, 0, 0, replace(left, key_rows=(forged, *left.key_rows[1:])))
    c = _layer_at(c, 0, 0, replace(right, key_rows=(forged, *right.key_rows[1:])))
    with pytest.raises(EvidenceError, match="validated tensor evidence"):
        _verify(tiny, b, c, max_new_tokens=1)


@pytest.mark.parametrize("fixture", ["tiny", "bf16", "fp16"])
def test_head_major_continuity_and_direct_reference_pass_at_required_coverage(
    request: pytest.FixtureRequest, fixture: str,
) -> None:
    spec = request.getfixturevalue(fixture)
    b, c = _steps(spec)
    result = _verify(spec, b, c)
    assert result == _verify(spec, b, c)
    assert result["scope"] == "kv-prefix-sequence-evidence-only"
    assert result["status"] == "pass" and result["hard_failure"] is False
    capture_count = 3 if fixture == "tiny" else 2
    assert result["captured_step_count"] == capture_count and result["step_count"] == 3
    assert tuple(cast(list[int], result["output_token_ids"])) == _OUTPUT
    assert result["finish_reason"] == "MAX_NEW_TOKENS"
    assert result["final_kv_tokens"] == len(_PROMPT) + len(_OUTPUT) - 1
    assert result["verification_digest"] == sha256_json({
        key: value for key, value in result.items() if key != "verification_digest"
    })
    prior_positions = sum(len(_PROMPT) + index for index in range(capture_count - 1))
    appended_positions = len(_PROMPT) + capture_count - 1
    for category, positions in zip(_STATS, (prior_positions, prior_positions, appended_positions), strict=True):
        stats = _stats(result, category)
        assert stats["comparisons"] == spec.num_layers * 2 * positions
        assert stats["failures"] == stats["bitwise_mismatches"] == 0
        assert stats["first_failure"] is None


def test_changed_committed_value_fails_even_when_current_b_matches_mutated_prefix(bf16: SupportedModelSpec) -> None:
    b, c = _steps(bf16)
    layer, position, head = bf16.num_layers - 1, 1, 1
    width = bf16.head_dim
    old = c[1].layers[layer]
    prefix = old.value_prefix
    assert prefix is not None
    word = 0x4080
    index_in_prefix = (head * c[1].kv_before + position) * width + width - 1
    c = _layer_at(c, 1, layer, replace(old, value_prefix=_change_word(prefix, index_in_prefix, word)))
    reference = b[1].layers[layer]
    rows = reference.value_rows
    matching = _change_word(rows[position], head * width + width - 1, word)
    b = _layer_at(b, 1, layer, replace(reference, value_rows=rows[:position] + (matching,) + rows[position + 1:]))

    result = _verify(bf16, b, c)
    assert result["status"] == "fail" and result["hard_failure"] is True
    continuity = _stats(result, "committed_prefix_continuity")
    assert continuity["failures"] == continuity["bitwise_mismatches"] == 1
    failure = cast(dict[str, object], continuity["first_failure"])
    assert (failure["step"], failure["layer"], failure["kind"], failure["position"]) == (1, layer, "value", position)
    assert _stats(result, "b_to_c_prefix")["failures"] == 0
    assert _stats(result, "b_to_c_appended")["failures"] == 0


def test_signed_zero_drift_fails_only_exact_committed_continuity(bf16: SupportedModelSpec) -> None:
    b, c = _steps(bf16)
    old = c[1].layers[0]
    prefix = old.key_prefix
    assert prefix is not None
    changed = _change_word(prefix, c[1].kv_before * bf16.head_dim, 0x8000)
    assert changed.values == prefix.values and changed.raw != prefix.raw
    c = _layer_at(c, 1, 0, replace(old, key_prefix=changed))

    result = _verify(bf16, b, c)
    assert result["hard_failure"] is True
    assert _stats(result, "committed_prefix_continuity")["failures"] == 1
    reference = _stats(result, "b_to_c_prefix")
    assert reference["bitwise_mismatches"] == 1 and reference["failures"] == 0


@pytest.mark.parametrize(("fixture", "hard_failure"), [("tiny", True), ("bf16", False), ("fp16", False)])
def test_direct_current_reference_has_dtype_specific_tolerance(
    request: pytest.FixtureRequest, fixture: str, hard_failure: bool,
) -> None:
    spec = request.getfixturevalue(fixture)
    b, c = _steps(spec)
    old = b[1].layers[0]
    rows = old.key_rows
    b = _layer_at(b, 1, 0, replace(old, key_rows=(_change_word(rows[0], 0),) + rows[1:]))
    result = _verify(spec, b, c)
    assert result["hard_failure"] is hard_failure
    assert result["status"] == ("fail" if hard_failure else "pass")
    prefix = _stats(result, "b_to_c_prefix")
    assert prefix["bitwise_mismatches"] == 1 and prefix["failures"] == int(hard_failure)
    assert _stats(result, "committed_prefix_continuity")["failures"] == 0


def test_tiny_prefill_appended_ulp_drift_uses_activation_tolerance(tiny: SupportedModelSpec) -> None:
    b, c = _steps(tiny, _OUTPUT[:1])
    old = b[0].layers[0]
    rows = old.key_rows
    b = _layer_at(b, 0, 0, replace(old, key_rows=(_change_word(rows[0], 0), rows[1])))
    result = _verify(tiny, b, c, max_new_tokens=1)
    assert result["status"] == "pass" and result["hard_failure"] is False
    assert result["b_to_c_prefix_mode"] == "bitwise"
    assert result["b_to_c_appended_mode"] == "frozen-activation-tolerance"
    appended = _stats(result, "b_to_c_appended")
    assert appended["bitwise_mismatches"] == 1 and appended["failures"] == 0


@pytest.mark.parametrize("target", ["prefix", "appended"])
def test_material_b_row_drift_fails_its_directional_comparison(bf16: SupportedModelSpec, target: str) -> None:
    b, c = _steps(bf16)
    old = b[1].layers[0]
    rows = old.value_rows
    pos = 0 if target == "prefix" else len(rows) - 1
    b = _layer_at(b, 1, 0, replace(old, value_rows=rows[:pos] + (_change_word(rows[pos], 0, 0x4080),) + rows[pos + 1:]))
    result = _verify(bf16, b, c)
    assert result["status"] == "fail" and result["hard_failure"] is True
    assert _stats(result, f"b_to_c_{target}")["failures"] == 1
    assert _stats(result, "committed_prefix_continuity")["failures"] == 0


@pytest.mark.parametrize("fault", ["wrong-shape", "wrong-storage", "nonfinite", "value-prefix-missing", "b-prefix",
                                   "wrong-append-length", "layer-reordered", "layer-omitted"])
def test_requires_complete_ordered_native_layers_and_exact_row_geometry(tiny: SupportedModelSpec, fault: str) -> None:
    b, c = _steps(tiny)
    old = c[1].layers[0]
    row = old.key_rows[0]
    with pytest.raises(EvidenceError):
        if fault == "wrong-shape":
            wrong = _encode("fp32", (1, 1, 1, tiny.head_dim * 2), (0,) * (tiny.head_dim * 2))
            c = _layer_at(c, 1, 0, replace(old, key_rows=(wrong,)))
        elif fault == "wrong-storage":
            wrong = _encode("bf16", row.shape, (0,) * len(row.values))
            c = _layer_at(c, 1, 0, replace(old, key_rows=(wrong,)))
        elif fault == "nonfinite":
            c = _layer_at(c, 1, 0, replace(old, key_rows=(_change_word(row, 0, 0x7F800000),)))
        elif fault == "value-prefix-missing":
            c = _layer_at(c, 1, 0, replace(old, value_prefix=None))
        elif fault == "b-prefix":
            b = _layer_at(b, 1, 0, replace(b[1].layers[0], key_prefix=old.key_prefix))
        elif fault == "wrong-append-length":
            c = _layer_at(c, 1, 0, replace(old, key_rows=old.key_rows * 2))
        elif fault == "layer-reordered":
            c = (c[0], replace(c[1], layers=c[1].layers[::-1]), c[2])
        else:
            c = (c[0], replace(c[1], layers=c[1].layers[:-1]), c[2])
        _verify(tiny, b, c)


@pytest.mark.parametrize("fault", ["step-index", "bool-offset", "kv-before", "kv-after", "candidate-query", "full-query",
                                   "incomplete-fence", "b-fence", "wrong-policy", "other-history", "bool-output"])
def test_rejects_wrong_step_geometry_policy_history_and_fence(tiny: SupportedModelSpec, fault: str) -> None:
    b, c = _steps(tiny)
    with pytest.raises(EvidenceError):
        if fault == "full-query":
            b = (b[0], replace(b[1], query_tokens=1), b[2])
        elif fault == "b-fence":
            b = (b[0], replace(b[1], fence_complete=True), b[2])
        else:
            edits: dict[str, dict[str, Any]] = {
                "step-index": {"step_index": 2}, "bool-offset": {"kv_before": True},
                "kv-before": {"kv_before": 1}, "kv-after": {"kv_after": 4},
                "candidate-query": {"query_tokens": 3}, "incomplete-fence": {"fence_complete": False},
                "wrong-policy": {"policy_digest": legacy_policy("fp32").digest},
                "other-history": {"context_token_ids": (*_PROMPT, 9)}, "bool-output": {"output_token_id": True},
            }
            c = (c[0], replace(c[1], **edits[fault]), c[2])
        _verify(tiny, b, c)


@pytest.mark.parametrize(("path", "step", "positions"), [
    ("B", 1, (0, 2, 1)),
    ("C", 0, (0, True)),
    ("C", 1, (1,)),
    ("C", 2, (0,)),
])
def test_requires_exact_absolute_query_positions_even_when_row_count_matches(
    tiny: SupportedModelSpec, path: str, step: int, positions: tuple[int, ...],
) -> None:
    b, c = _steps(tiny)
    trace = b if path == "B" else c
    altered = (*trace[:step], replace(trace[step], query_positions=positions), *trace[step + 1:])
    with pytest.raises(EvidenceError):
        _verify(tiny, altered if path == "B" else b, altered if path == "C" else c)


def test_capacity_uses_request_limit_even_when_natural_eos_is_immediate(tiny: SupportedModelSpec) -> None:
    b, c = _steps(tiny, (tiny.eos_token_id,))
    minimum = len(_PROMPT) + len(_OUTPUT)
    assert _verify(tiny, b, c, capacity_tokens=minimum)["status"] == "pass"
    assert _verify(tiny, b, c, capacity_tokens=tiny.max_position_embeddings)["status"] == "pass"
    for invalid in (minimum - 1, tiny.max_position_embeddings + 1):
        with pytest.raises(EvidenceError):
            _verify(tiny, b, c, capacity_tokens=invalid)


@pytest.mark.parametrize("eos_at", [0, 1, 2])
def test_natural_eos_at_any_captured_or_uncaptured_step(bf16: SupportedModelSpec, eos_at: int) -> None:
    outputs = _OUTPUT[:eos_at] + (bf16.eos_token_id,)
    b, c = _steps(bf16, outputs)
    result = _verify(bf16, b, c)
    assert result["status"] == "pass" and result["finish_reason"] == "EOS"
    assert result["step_count"] == eos_at + 1 and result["captured_step_count"] == min(eos_at + 1, 2)
    assert tuple(cast(list[int], result["output_token_ids"])) == outputs


@pytest.mark.parametrize("fault", ["early-stop", "post-eos", "terminal-output", "missing-second-capture", "resume-after-gap",
                                   "unequal-coverage"])
def test_rejects_partial_sequence_or_invalid_capture_coverage(
    tiny: SupportedModelSpec, bf16: SupportedModelSpec, fault: str,
) -> None:
    with pytest.raises(EvidenceError):
        if fault == "early-stop":
            b, c = _steps(tiny, _OUTPUT[:2])
            _verify(tiny, b, c)
        elif fault == "post-eos":
            b, c = _steps(tiny, (6, tiny.eos_token_id, 8))
            _verify(tiny, b, c)
        elif fault == "terminal-output":
            b, c = _steps(tiny)
            _verify(tiny, b, (*c[:-1], replace(c[-1], output_token_id=9)))
        elif fault == "missing-second-capture":
            b, c = _steps(tiny, captured=1)
            _verify(tiny, b, c)
        elif fault == "resume-after-gap":
            b, c = _steps(bf16, _OUTPUT + (9,), captured=4)
            b = (*b[:2], replace(b[2], layers=()), b[3])
            c = (*c[:2], replace(c[2], layers=()), c[3])
            _verify(bf16, b, c, max_new_tokens=4)
        else:
            b, _ = _steps(tiny, captured=3)
            _, c = _steps(tiny, captured=2)
            _verify(tiny, b, c)


def test_contiguous_extra_capture_extends_full_committed_history(bf16: SupportedModelSpec) -> None:
    b, c = _steps(bf16, captured=3)
    result = _verify(bf16, b, c)
    assert result["status"] == "pass" and result["captured_step_count"] == 3
    assert _stats(result, "committed_prefix_continuity")["comparisons"] == bf16.num_layers * 2 * (2 + 3)


def test_tiny_requires_capture_beyond_first_decode(tiny: SupportedModelSpec) -> None:
    b, c = _steps(tiny, captured=2)
    with pytest.raises(EvidenceError):
        _verify(tiny, b, c)
