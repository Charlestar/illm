"""Bind decode metadata to the exact versioned tensor records before replay."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pytest

from illm.canonical import sha256_bytes
from illm.model.spec import SupportedModelSpec
from illm.policy_cpu_numerical_contract import tensor_id
from illm.policy_tensor_evidence import EvidenceError, EvidenceTensor, TensorPack, TensorPackWriter
from illm.stateful_policy_decode_archive_tapes import DecodeArchiveTapes
from illm.stateful_policy_decode_evidence import DecodePathEvidence, verify_policy_decode_path, verify_policy_decode_sequence
from test_stateful_policy_decode_evidence import _GREEDY, _tapes
from test_stateful_policy_decode_path import _as_a
from test_stateful_policy_kv_evidence import _CASE_ID, _PROMPT, _encode
from test_stateful_policy_kv_evidence import tiny as tiny


@dataclass(frozen=True)
class _Archive:
    candidate: TensorPack
    native: TensorPack
    metadata: dict[str, dict[str, Any]]
    d_metadata: list[dict[str, Any]]
    operands: dict[str, EvidenceTensor]


def _metadata(path: DecodePathEvidence) -> dict[str, Any]:
    return {
        "output_token_ids": list(path.output_token_ids), "finish_reason": path.finish_reason,
        "steps": [
            {"step_index": step.kv.step_index, "context_token_ids": list(step.kv.context_token_ids),
             "query_positions": list(step.kv.query_positions), "query_tokens": step.kv.query_tokens,
             "kv_before": step.kv.kv_before, "kv_after": step.kv.kv_after, "fence_complete": step.kv.fence_complete,
             "policy_digest": step.kv.policy_digest, "output_token_id": step.kv.output_token_id,
             "state_before": dict(step.state_before), "state_after": dict(step.state_after),
             "kv_captured": bool(step.kv.layers)}
            for step in path.steps
        ],
    }


def _write_pack(root: Path, records: dict[str, EvidenceTensor]) -> TensorPack:
    writer = TensorPackWriter(root, schema_version=2)
    for identity, tensor in records.items():
        writer.write_tensor(identity, tensor.dtype, tensor.shape, tensor.raw)
    writer.finalize()
    return TensorPack.open_native(root, expected_manifest_sha256=sha256_bytes((root / "manifest.json").read_bytes()))


def _build(
    spec: SupportedModelSpec, root: Path, *, alias: tuple[str, str] | None = None,
    replacements: dict[str, EvidenceTensor] | None = None, extra: str | None = None,
) -> _Archive:
    b, c = _tapes(spec)
    a = _as_a(spec, b)
    all_records: dict[str, EvidenceTensor] = {}
    for role, path in (("A", a), ("B", b), ("C", c)):
        for index, step in enumerate(path.steps):
            op = "logits" if role == "A" else "full_logits"
            all_records[tensor_id(role, _CASE_ID, index, op, None)] = step.load_logits()
            for layer in step.kv.layers:
                for operation, rows in (("rope_k", layer.key_rows), ("v_projection", layer.value_rows)):
                    for position, row in zip(step.kv.query_positions, rows, strict=True):
                        all_records[tensor_id(role, _CASE_ID, index, f"layer.{layer.layer}.{operation}", position)] = row
                for kind, prefix in (("key", layer.key_prefix), ("value", layer.value_prefix)):
                    if prefix is not None:
                        all_records[tensor_id(role, _CASE_ID, index, f"prefix.layer.{layer.layer}.{kind}", None)] = prefix

    d_metadata: list[dict[str, Any]] = []
    for index, step in enumerate(b.steps):
        tensor = step.load_logits()
        for name in ("logits", "ordinary_logits"):
            all_records[tensor_id("D-native", _CASE_ID, index, name, None)] = tensor
        d_metadata.append({"step_index": index, "context_token_ids": list(step.kv.context_token_ids),
                           "query_positions": list(step.kv.query_positions)})

    candidate_records = {name: tensor for name, tensor in all_records.items() if name.split("/", 1)[0] in {"B", "C"}}
    native_records = {name: tensor for name, tensor in all_records.items() if name not in candidate_records}
    if alias is not None:
        original, alternate = alias
        source = candidate_records if original in candidate_records else native_records
        source[alternate] = source.pop(original)
    for identity, tensor in (replacements or {}).items():
        target = candidate_records if identity in candidate_records else native_records
        assert identity in target
        target[identity] = tensor
    if extra is not None:
        target = candidate_records if extra.startswith(("B/", "C/")) else native_records
        target[extra] = b.steps[0].load_logits()

    return _Archive(_write_pack(root / "candidate", candidate_records), _write_pack(root / "native", native_records),
                    {role: _metadata(path) for role, path in (("A", a), ("B", b), ("C", c))}, d_metadata, all_records)


@pytest.fixture
def archive(tiny: SupportedModelSpec, tmp_path: Path) -> _Archive:
    return _build(tiny, tmp_path)


def _bind_all(
    tapes: DecodeArchiveTapes, archive: _Archive,
) -> tuple[DecodePathEvidence, DecodePathEvidence, DecodePathEvidence]:
    a = tapes.decode_path(_CASE_ID, "A", archive.metadata["A"])
    b = tapes.decode_path(_CASE_ID, "B", archive.metadata["B"])
    c = tapes.decode_path(_CASE_ID, "C", archive.metadata["C"])
    return a, b, c


def test_binds_full_v2_tape_to_geometry_and_existing_cpu_replay(
    tiny: SupportedModelSpec, archive: _Archive, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    read = TensorPack.tensor

    def record(pack: TensorPack, identity: str) -> EvidenceTensor:
        calls.append(identity)
        return read(pack, identity)

    monkeypatch.setattr(TensorPack, "tensor", record)
    tapes = DecodeArchiveTapes(tiny, archive.candidate, archive.native)
    a, b, c = _bind_all(tapes, archive)
    d = tapes.native_steps(_CASE_ID, archive.d_metadata)
    tapes.require_complete_inventory()
    logit_ids = {identity for identity in archive.operands if identity.split("/")[-2] in {"logits", "ordinary_logits", "full_logits"}}
    assert not logit_ids.intersection(calls)

    assert a.steps[1].kv.layers == ()
    assert b.steps[1].kv.query_positions == (0, 1, 2)
    c_layer = c.steps[1].kv.layers[1]
    assert c_layer.key_rows[0] == archive.operands["C/fixed-00/001/layer.1.rope_k/002"]
    assert c_layer.value_rows[0] == archive.operands["C/fixed-00/001/layer.1.v_projection/002"]
    assert c_layer.key_prefix == archive.operands["C/fixed-00/001/prefix.layer.1.key/full"]
    assert c_layer.value_prefix == archive.operands["C/fixed-00/001/prefix.layer.1.value/full"]

    a_result = verify_policy_decode_path(tiny, case_id=_CASE_ID, input_token_ids=_PROMPT, max_new_tokens=2,
                                         capacity_tokens=4, sampling_spec=_GREEDY, path_id="A", path=a)
    result = verify_policy_decode_sequence(tiny, case_id=_CASE_ID, input_token_ids=_PROMPT, max_new_tokens=2,
                                           capacity_tokens=4, sampling_spec=_GREEDY, b_path=b, c_path=c, d_steps=d)
    assert a_result["output_token_ids"] == result["output_token_ids"] == [6, 7]
    assert result["status"] == "pass" and result["hard_failure"] is False
    assert sorted(identity for identity in calls if identity in logit_ids) == sorted(logit_ids)


@pytest.mark.parametrize(("role", "original", "alternate"), [
    ("B", "B/fixed-00/000/full_logits/full", "B/foreign-case/000/full_logits/full"),
    ("C", "C/fixed-00/001/layer.1.rope_k/002", "C/fixed-00/001/layer.1.rope_k/001"),
    ("C", "C/fixed-00/001/prefix.layer.1.key/full", "C/fixed-00/001/prefix.layer.1.key/000"),
    ("A", "A/fixed-00/000/logits/full", "A/fixed-00/000/full_logits/full"),
    ("D-native", "D-native/fixed-00/001/ordinary_logits/full", "D-native/fixed-00/001/trace_logits/full"),
])
def test_matching_bytes_cannot_substitute_for_wrong_semantic_record_id(
    tiny: SupportedModelSpec, tmp_path: Path, role: str, original: str, alternate: str,
) -> None:
    archive = _build(tiny, tmp_path, alias=(original, alternate))
    tapes = DecodeArchiveTapes(tiny, archive.candidate, archive.native)
    with pytest.raises(EvidenceError):
        if role == "D-native":
            tapes.native_steps(_CASE_ID, archive.d_metadata)
        else:
            tapes.decode_path(_CASE_ID, role, archive.metadata[role])


@pytest.mark.parametrize("extra", ["B/foreign-case/000/full_logits/full", "D-native/fixed-00/002/ordinary_logits/full"])
def test_pinned_pack_with_extra_unreferenced_records_cannot_close_inventory(
    tiny: SupportedModelSpec, tmp_path: Path, extra: str,
) -> None:
    archive = _build(tiny, tmp_path, extra=extra)
    tapes = DecodeArchiveTapes(tiny, archive.candidate, archive.native)
    _bind_all(tapes, archive)
    tapes.native_steps(_CASE_ID, archive.d_metadata)
    with pytest.raises(EvidenceError):
        tapes.require_complete_inventory()


def test_pack_role_and_semantic_record_claims_cannot_be_reused(tiny: SupportedModelSpec, archive: _Archive) -> None:
    with pytest.raises(EvidenceError):
        DecodeArchiveTapes(tiny, archive.candidate, archive.candidate)
    tapes = DecodeArchiveTapes(tiny, archive.candidate, archive.native)
    _bind_all(tapes, archive)
    tapes.native_steps(_CASE_ID, archive.d_metadata)
    with pytest.raises(EvidenceError):
        tapes.decode_path(_CASE_ID, "B", archive.metadata["B"])
    with pytest.raises(EvidenceError):
        tapes.native_steps(_CASE_ID, archive.d_metadata)
    tapes.require_complete_inventory()


def test_normalized_tape_does_not_retain_mutable_input_state(tiny: SupportedModelSpec, archive: _Archive) -> None:
    tapes = DecodeArchiveTapes(tiny, archive.candidate, archive.native)
    metadata = deepcopy(archive.metadata["B"])
    b = tapes.decode_path(_CASE_ID, "B", metadata)
    metadata["steps"][0]["state_after"]["value"]["committed_draw_addresses"].append({
        "absolute_output_pos": 0, "draw_kind": 0, "draw_index": 0,
    })
    assert b.steps[0].state_after == archive.metadata["B"]["steps"][0]["state_after"]


@pytest.mark.parametrize(("identity", "dtype", "shape"), [
    ("B/fixed-00/000/full_logits/full", "fp32", (1, 1, 259)),
    ("B/fixed-00/000/full_logits/full", "bf16", (1, 2, 259)),
    ("C/fixed-00/001/layer.1.v_projection/002", "fp32", (1, 1, 1, 16)),
    ("D-native/fixed-00/001/ordinary_logits/full", "fp32", (1, 1, 259)),
])
def test_record_shape_and_dtype_checked_before_lazy_logits_are_read(
    tiny: SupportedModelSpec, tmp_path: Path, identity: str, dtype: str, shape: tuple[int, ...],
) -> None:
    size = 1
    for dimension in shape:
        size *= dimension
    replacement = _encode(dtype, shape, (0,) * size)
    archive = _build(tiny, tmp_path, replacements={identity: replacement})
    tapes = DecodeArchiveTapes(tiny, archive.candidate, archive.native)
    role = identity.split("/", 1)[0]
    with pytest.raises(EvidenceError):
        if role == "D-native":
            tapes.native_steps(_CASE_ID, archive.d_metadata)
        else:
            tapes.decode_path(_CASE_ID, role, archive.metadata[role])


@pytest.mark.parametrize("fault", ["extra-path-field", "claimed-logits-id", "a-claims-kv", "bool-capture", "bool-index",
                                   "bool-token", "state-with-extra-field", "case-id-alias", "role-alias"])
def test_strict_metadata_has_no_tensor_alias_or_primitive_coercion(
    tiny: SupportedModelSpec, archive: _Archive, fault: str,
) -> None:
    tapes = DecodeArchiveTapes(tiny, archive.candidate, archive.native)
    role, case_id = ("A" if fault == "a-claims-kv" else "B"), _CASE_ID
    raw = deepcopy(archive.metadata[role])
    step = raw["steps"][0]
    if fault == "extra-path-field":
        raw["path_id"] = role
    elif fault == "claimed-logits-id":
        step["logits_id"] = "A/fixed-00/000/logits/full"
    elif fault == "a-claims-kv":
        step["kv_captured"] = True
    elif fault == "bool-capture":
        step["kv_captured"] = 1
    elif fault == "bool-index":
        step["step_index"] = False
    elif fault == "bool-token":
        step["context_token_ids"][0] = False
    elif fault == "state-with-extra-field":
        step["state_before"]["request_id"] = _CASE_ID
    elif fault == "case-id-alias":
        case_id = "fixed-00/../other"
    else:
        role = "D-native"
    with pytest.raises(EvidenceError):
        tapes.decode_path(case_id, role, raw)


@pytest.mark.parametrize("fault", ["extra-field", "wrong-positions", "bool-index"])
def test_native_step_geometry_and_closed_fields(tiny: SupportedModelSpec, archive: _Archive, fault: str) -> None:
    tapes = DecodeArchiveTapes(tiny, archive.candidate, archive.native)
    metadata = deepcopy(archive.d_metadata)
    if fault == "extra-field":
        metadata[0]["logits_id"] = "D-native/fixed-00/000/logits/full"
    elif fault == "wrong-positions":
        metadata[0]["query_positions"] = [1, 0]
    else:
        metadata[0]["step_index"] = False
    with pytest.raises(EvidenceError):
        tapes.native_steps(_CASE_ID, metadata)


def test_lazy_logits_loader_rechecks_pinned_payload_on_read(tiny: SupportedModelSpec, archive: _Archive, tmp_path: Path) -> None:
    tapes = DecodeArchiveTapes(tiny, archive.candidate, archive.native)
    b = tapes.decode_path(_CASE_ID, "B", archive.metadata["B"])
    offset = cast(int, archive.candidate.records["B/fixed-00/000/full_logits/full"]["offset"])
    with (tmp_path / "candidate/data.bin").open("r+b") as stream:
        stream.seek(offset)
        original = stream.read(1)
        stream.seek(offset)
        stream.write(bytes([original[0] ^ 1]))
    with pytest.raises(EvidenceError):
        b.steps[0].load_logits()


@pytest.mark.parametrize("forged_field", [None, "output_token_id", "state_before", "state_after"])
def test_teacher_forced_metadata_excludes_candidate_tokens_and_sampler_state(
    tiny: SupportedModelSpec, archive: _Archive, forged_field: str | None,
) -> None:
    tapes = DecodeArchiveTapes(tiny, archive.candidate, archive.native)
    original = archive.metadata["C"]["steps"]
    steps = [{key: value for key, value in row.items() if key not in {"output_token_id", "state_before", "state_after"}}
             for row in original]
    outputs = tuple(archive.metadata["A"]["output_token_ids"])
    if forged_field is not None:
        steps[0][forged_field] = original[0][forged_field]
        with pytest.raises(EvidenceError, match="teacher-forced step fields"):
            tapes.forced_steps(_CASE_ID, "C", steps, outputs)
        return
    forced = tapes.forced_steps(_CASE_ID, "C", steps, outputs)
    assert tuple(step.kv.output_token_id for step in forced) == outputs
    assert forced[1].kv.context_token_ids == (*_PROMPT, outputs[0])
    assert forced[1].load_logits().raw == archive.operands[tensor_id("C", _CASE_ID, 1, "full_logits", None)].raw
