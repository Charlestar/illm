"""Exercise fixed-00 operator reproduction with compact native tensor packs."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from illm import stateful_policy_correctness_plan as cli
from illm import stateful_policy_decode_archive as archive
from illm.canonical import sha256_json
from illm.policy_cpu_numerical_contract import tensor_id
from illm.policy_tensor_evidence import EvidenceError, EvidenceTensor, _tensor_from_raw
from test_stateful_policy_decode_archive import _SOURCE
from test_stateful_policy_decode_archive_tapes import _metadata
from test_stateful_policy_decode_reproduction import _FIXED, _Primary, _companion, _pack_pair, _state_request, _write_manifest
from test_stateful_policy_decode_reproduction import compact as compact
from test_stateful_policy_decode_reproduction import primary as primary
from test_stateful_policy_kv_evidence import _change_word
from test_stateful_policy_kv_evidence import tiny as tiny
from test_stateful_policy_op_evidence import _fixture
from test_stateful_policy_real_golden import _INPUT, _RELEASE


_BINDINGS = ("protocol_sha256", "runtime_dtype", "model_spec_id", "weight_manifest_digest",
             "source_identity", "environment_manifest_digest")
_DRIFT = tensor_id("B", _FIXED, 1, "embedding", 0)
_FOREIGN = tensor_id("B", "fixed-greedy-01", 1, "embedding", 0)


@dataclass(frozen=True)
class _Sealed:
    root: Path
    value: dict[str, Any]
    pin: str


@dataclass(frozen=True)
class _Operands:
    primary: _Primary
    per_op: _Sealed
    decode: _Sealed
    fixed_records: dict[str, EvidenceTensor]

    def options(self) -> dict[str, Any]:
        return {
            "manifest_sha256": self.primary.pin, "input_path": _INPUT, "v01_release_root": _RELEASE,
            "expected_source_identity": _SOURCE,
            "per_op_root": self.per_op.root, "per_op_manifest_sha256": self.per_op.pin,
            "reproduction_root": self.decode.root, "reproduction_manifest_sha256": self.decode.pin,
        }

    def verify(self, repeated: _Sealed | None = None, **overrides: Any) -> dict[str, Any]:
        options = self.options()
        if repeated is not None:
            options.update(per_op_reproduction_root=repeated.root, per_op_reproduction_manifest_sha256=repeated.pin)
        options.update(overrides)
        return archive.verify_policy_real_decode_archive(self.primary.root, **options)


def _op_archive(
    primary: _Primary, root: Path, records: dict[str, EvidenceTensor], *, kind: str, **pins: str,
) -> _Sealed:
    root.mkdir()
    value = {
        "schema_version": 1, "report_kind": kind, "primary_manifest_sha256": primary.pin,
        **{key: deepcopy(primary.value[key]) for key in _BINDINGS},
        "packs": _pack_pair(root, records), **pins,
    }
    return _Sealed(root, value, _write_manifest(root, value))


def _operands(primary: _Primary, root: Path, *, aligned: bool = True) -> _Operands:
    fixture = _fixture(primary.spec, outputs=(6, 7), c_outputs=None if aligned else (8, 7))
    records: dict[str, EvidenceTensor] = {}
    for case in primary.value["cases"]:
        case_id = case["case_id"]
        records.update({tensor_id(role, case_id, step, op, pos): tensor
                        for (role, step, op, pos), tensor in fixture.records.items()
                        if aligned or case_id != _FIXED or step == 0})
    per_op = _op_archive(primary, root / "per-op", records, kind=archive.PER_OP_ARCHIVE_KIND)
    decode_root = root / "decode-reproduction"
    value, pin = _companion(primary, decode_root)
    fixed = {name: tensor for name, tensor in records.items() if name.split("/", 2)[1] == _FIXED}
    return _Operands(primary, per_op, _Sealed(decode_root, value, pin), fixed)


@pytest.fixture(scope="module")
def packed(compact: _Primary, tmp_path_factory: pytest.TempPathFactory) -> _Operands:
    return _operands(compact, tmp_path_factory.mktemp("operator-operands"))


@pytest.fixture
def operands(primary: _Primary, packed: _Operands) -> _Operands:
    assert primary is packed.primary
    return packed


def _repeat(
    operands: _Operands, root: Path, records: dict[str, EvidenceTensor] | None = None,
) -> _Sealed:
    # Reverse the physical serialization order, while retaining semantic IDs.
    if records is None:
        records = dict(reversed(operands.fixed_records.items()))
    return _op_archive(
        operands.primary, root, records, kind=archive.PER_OP_REPRODUCTION_ARCHIVE_KIND,
        primary_per_op_manifest_sha256=operands.per_op.pin, decode_reproduction_manifest_sha256=operands.decode.pin,
    )


def test_cli_compares_reordered_fixed00_bytes_without_rewriting_existing_reports(
    operands: _Operands, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    baseline = operands.verify()
    repeated = _repeat(operands, tmp_path / "repeat")
    args = ["check-raw-decode", str(_INPUT), str(_RELEASE), str(operands.primary.root),
            "--archive-manifest-sha256", operands.primary.pin,
            "--per-op", str(operands.per_op.root), "--per-op-manifest-sha256", operands.per_op.pin,
            "--reproduction", str(operands.decode.root), "--reproduction-manifest-sha256", operands.decode.pin,
            "--per-op-reproduction", str(repeated.root)]
    assert cli.main([*args, "--per-op-reproduction-manifest-sha256", repeated.pin]) == 0
    captured = capsys.readouterr()
    assert not captured.err
    result = json.loads(captured.out)
    report = result["per_op_reproduction"]
    assert report["case_id"] == _FIXED and report["status"] == "pass"
    assert report["hard_failure"] is False and report["first_tensor_failure"] is None
    assert report["tensor_comparisons"] == len(operands.fixed_records) and report["tensor_failures"] == 0
    assert report["primary_per_op_manifest_sha256"] == operands.per_op.pin
    assert report["decode_reproduction_manifest_sha256"] == operands.decode.pin
    assert report["pack_manifest_sha256"] == repeated.value["packs"]
    assert report["process_independence_verified"] is report["runtime_provenance_verified"] is False
    assert {key: value for key, value in result.items() if key not in {"per_op_reproduction", "verification_digest"}} == {
        key: value for key, value in baseline.items() if key != "verification_digest"
    }
    for derived in (report, result):
        assert derived["verification_digest"] == sha256_json({key: value for key, value in derived.items()
                                                              if key != "verification_digest"})
    assert cli.main(args) == 1
    assert "root and manifest byte pin are both required" in capsys.readouterr().err


@pytest.mark.parametrize(("fault", "reason", "identity"), [
    ("finite-uncompared-row", "native_bytes", _DRIFT),
    ("wrong-storage-dtype", "layout", _DRIFT),
    ("wrong-shape", "layout", _DRIFT),
    ("missing", "missing_reproduction_tensor", _DRIFT),
    ("foreign", "extra_reproduction_tensor", _FOREIGN),
])
def test_new_axis_is_exact_even_if_primary_per_op_and_decode_reproduction_pass(
    operands: _Operands, tmp_path: Path, fault: str, reason: str, identity: str,
) -> None:
    records = dict(operands.fixed_records)
    tensor = records[_DRIFT]
    if fault == "finite-uncompared-row":
        # The older B row is outside first-decode numerical alignment.
        records[_DRIFT] = _change_word(tensor, 0, 0x4080)
    elif fault == "wrong-storage-dtype":
        records[_DRIFT] = _tensor_from_raw("fp16", tensor.shape, tensor.raw)
    elif fault == "wrong-shape":
        records[_DRIFT] = _tensor_from_raw(tensor.dtype, (1, *tensor.shape), tensor.raw)
    elif fault == "missing":
        del records[_DRIFT]
    else:
        records[_FOREIGN] = tensor
    repeated = _repeat(operands, tmp_path / "repeat", records)
    result = operands.verify(repeated)
    assert result["sequence_comparison"]["status"] == result["per_op"]["status"] == result["reproduction"]["status"] == "pass"
    assert result["status"] == "fail" and result["hard_failure"] is True
    report = result["per_op_reproduction"]
    assert report["status"] == "fail" and report["hard_failure"] is True and report["tensor_failures"] == 1
    first = report["first_tensor_failure"]
    assert (first["pack"], first["tensor_id"], first["reason"]) == ("candidate", identity, reason)
    if reason == "native_bytes":
        assert first["expected_sha256"] == tensor.raw_sha256
        assert first["actual_sha256"] == records[_DRIFT].raw_sha256 != tensor.raw_sha256


@pytest.mark.parametrize("field", ["primary_manifest_sha256", "primary_per_op_manifest_sha256",
                                  "decode_reproduction_manifest_sha256", "environment_manifest_digest"])
def test_rehashed_manifest_cannot_rebind_reproduction(
    operands: _Operands, tmp_path: Path, field: str,
) -> None:
    repeated = _repeat(operands, tmp_path / "repeat")
    value = {**repeated.value, field: "0" * 64}
    pin = _write_manifest(repeated.root, value)
    with pytest.raises(EvidenceError, match="binding differs"):
        operands.verify(repeated, per_op_reproduction_manifest_sha256=pin)


@pytest.mark.parametrize("dependency", ["per_op", "reproduction"])
def test_requires_each_independently_pinned_parent(
    operands: _Operands, tmp_path: Path, dependency: str,
) -> None:
    repeated = _repeat(operands, tmp_path / "repeat")
    with pytest.raises(EvidenceError, match="requires primary per-op and decode reproduction"):
        operands.verify(repeated, **{f"{dependency}_root": None, f"{dependency}_manifest_sha256": None})


@pytest.mark.parametrize("parent", ["per_op", "decode"])
def test_repeat_root_cannot_reuse_a_parent_root(operands: _Operands, parent: str) -> None:
    repeated = operands.per_op if parent == "per_op" else operands.decode
    with pytest.raises(EvidenceError, match="other companion roots must be separate"):
        operands.verify(repeated)


def test_repeat_pack_manifest_requires_its_exact_pin(operands: _Operands, tmp_path: Path) -> None:
    repeated = _repeat(operands, tmp_path / "repeat")
    value = deepcopy(repeated.value)
    value["packs"]["native"] = "0" * 64
    pin = _write_manifest(repeated.root, value)
    with pytest.raises(EvidenceError, match="tensor pack manifest bytes differ"):
        operands.verify(repeated, per_op_reproduction_manifest_sha256=pin)


def test_matching_prefill_only_stays_incomplete_when_candidates_commit_different_tokens(
    primary: _Primary, tmp_path: Path,
) -> None:
    fixture = _fixture(primary.spec, outputs=(6, 7), c_outputs=(8, 7))
    root = tmp_path / "unaligned"
    root.mkdir()
    value = deepcopy(primary.value)
    value["cases"][0]["paths"]["C"] = _state_request(_metadata(fixture.c), _FIXED)
    fixed = dict(primary.fixed_records)
    for role, path in (("B", fixture.b), ("C", fixture.c)):
        for index, step in enumerate(path.steps):
            fixed[tensor_id(role, _FIXED, index, "full_logits", None)] = step.load_logits()
    for index, oracle in enumerate(fixture.d):
        fixed[tensor_id("D-native", _FIXED, index, "logits", None)] = oracle.load_adapter_logits()
        fixed[tensor_id("D-native", _FIXED, index, "ordinary_logits", None)] = oracle.load_ordinary_logits()
    records = {
        name.replace(f"/{_FIXED}/", f"/{case['case_id']}/", 1): tensor
        for case in primary.value["cases"] for name, tensor in primary.fixed_records.items()
    }
    records.update(fixed)
    value["packs"] = _pack_pair(root, records)
    unaligned = _Primary(root, _write_manifest(root, value), primary.spec, value, primary.golden, fixed)
    operands = _operands(unaligned, tmp_path, aligned=False)
    repeated = _repeat(operands, tmp_path / "repeat")

    result = operands.verify(repeated)

    report = result["per_op_reproduction"]
    assert result["status"] == "fail" and result["reproduction"]["status"] == "pass"
    assert result["per_op"]["cases"][0]["status"] == "incomplete"
    assert report["status"] == "incomplete" and report["hard_failure"] is True
    assert report["alignment_incomplete_reason"] == "first_decode_histories_diverged"
    assert report["tensor_comparisons"] == len(operands.fixed_records) and report["tensor_failures"] == 0
