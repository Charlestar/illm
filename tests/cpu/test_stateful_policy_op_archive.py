"""Check per-op companion admission and its integration with fixed-20 decode."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest

from illm import stateful_policy_correctness_plan as cli
from illm import stateful_policy_decode_archive as archive
from illm.canonical import canonical_json_bytes, sha256_bytes, sha256_json
from illm.model.spec import SupportedModelSpec
from illm.policy_tensor_evidence import EvidenceError, EvidenceTensor, TensorPack, TensorPackWriter
from illm.stateful_policy_decode_evidence import DecodePathEvidence, NativeOracleLogitsStep
from test_stateful_policy_decode_archive import _Archive, _SOURCE, _make_archive, _mock_tapes_and_replay
from test_stateful_policy_decode_archive import golden as golden
from test_stateful_policy_real_golden import _INPUT, _RELEASE


_PACKS = ("candidate", "native")
_BINDINGS = ("protocol_sha256", "runtime_dtype", "model_spec_id", "weight_manifest_digest",
             "source_identity", "environment_manifest_digest")
_Load = Callable[[str, str, int, str, int | None, tuple[int, ...]], EvidenceTensor]


@dataclass(frozen=True)
class _Primary:
    archive: _Archive
    pin: str

    def verify(self, *, root: Path | None = None, pin: str | None = None) -> dict[str, Any]:
        return archive.verify_policy_real_decode_archive(
            self.archive.root, manifest_sha256=self.pin, input_path=_INPUT, v01_release_root=_RELEASE,
            expected_source_identity=_SOURCE, per_op_root=root, per_op_manifest_sha256=pin,
        )


@dataclass(frozen=True)
class _Companion:
    root: Path
    value: dict[str, Any]

    def write(self) -> str:
        raw = canonical_json_bytes(self.value) + b"\n"
        (self.root / "manifest.json").write_bytes(raw)
        return sha256_bytes(raw)


@pytest.fixture
def primary(golden: dict[str, Any]) -> Iterator[_Primary]:
    with TemporaryDirectory(prefix="illm-op-archive-") as directory:
        root = Path(directory) / "primary"
        root.mkdir()
        main = _make_archive(root, golden)
        yield _Primary(main, main.write())


def _record(role: str, case_id: str) -> str:
    return f"{role}/{case_id}/000/embedding/000" if role == "B" else f"{role}/{case_id}/000/embedding/full"


def _companion(primary: _Primary, *, fault: str = "") -> _Companion:
    root = primary.archive.root.with_name("per-op")
    root.mkdir()
    packs = {}
    for pack, role in zip(_PACKS, ("B", "D-native"), strict=True):
        writer = TensorPackWriter(root / pack, schema_version=2)
        for index, case in enumerate(primary.archive.approved):
            altered = pack == "candidate" and index == 19
            case_id = "different-case" if altered and fault == "renamed-record" else case["case_id"]
            dtype = "fp16" if altered and fault == "wrong-dtype" else "bf16"
            shape = (1, 1, 1) if altered and fault == "wrong-shape" else (1, 1)
            writer.write_tensor(_record(role, case_id), dtype, shape, b"\x00\x00")
        if pack == "candidate" and fault == "extra-record":
            writer.write_tensor(_record(role, "foreign-case"), "bf16", (1, 1), b"\x00\x00")
        writer.finalize()
        packs[pack] = sha256_bytes((root / pack / "manifest.json").read_bytes())
    return _Companion(root, {
        "schema_version": 1, "report_kind": "illm-v02-policy-real-op-archive-v1", "primary_manifest_sha256": primary.pin,
        "packs": packs, **{key: deepcopy(primary.archive.value[key]) for key in _BINDINGS},
    })


@dataclass
class _Trace:
    case_ids: list[str] = field(default_factory=list)
    opened_pins: list[tuple[str, str]] = field(default_factory=list)


def _mock_verifiers(primary: _Primary, monkeypatch: pytest.MonkeyPatch, *, last_status: str = "pass") -> _Trace:
    native_open = TensorPack.open_native
    _mock_tapes_and_replay(monkeypatch, primary.archive)
    main_open = TensorPack.open_native
    trace = _Trace()

    def open_pack(root: Path, *, expected_manifest_sha256: str) -> TensorPack:
        if root.parent.samefile(primary.archive.root):
            return main_open(root, expected_manifest_sha256=expected_manifest_sha256)
        trace.opened_pins.append((root.name, expected_manifest_sha256))
        return native_open(root, expected_manifest_sha256=expected_manifest_sha256)

    approved = {case["case_id"]: case for case in primary.archive.approved}
    last_case = primary.archive.approved[-1]["case_id"]

    def check_case(spec: SupportedModelSpec, *, case_id: str, b_path: DecodePathEvidence, c_path: DecodePathEvidence,
                   d_steps: tuple[NativeOracleLogitsStep, ...], load: _Load) -> dict[str, object]:
        assert spec == primary.archive.spec
        expected = approved[case_id]
        contexts = [tuple(expected["input_token_ids"] + expected["output_token_ids"][:index])
                    for index in range(len(expected["output_token_ids"]))]
        assert [step.kv.context_token_ids for step in b_path.steps] == contexts
        assert [step.kv.context_token_ids for step in c_path.steps] == contexts
        assert [step.context_token_ids for step in d_steps] == contexts
        trace.case_ids.append(case_id)
        for role, position in (("B", 0), ("D-native", None)):
            assert load(role, case_id, 0, "embedding", position, (1, 1)).raw == b"\x00\x00"
        status = last_status if case_id == last_case else "pass"
        return {"case_id": case_id, "status": status, "hard_failure": status != "pass"}

    monkeypatch.setattr(TensorPack, "open_native", open_pack)
    monkeypatch.setattr(archive, "verify_policy_op_case", check_case)
    return trace


def test_optional_per_op_companion_verifies_all_fixed_cases_without_reinterpreting_baseline(
    primary: _Primary, monkeypatch: pytest.MonkeyPatch,
) -> None:
    companion = _companion(primary)
    pin = companion.write()
    trace = _mock_verifiers(primary, monkeypatch)
    baseline = primary.verify()
    assert "per_op" not in baseline and not trace.case_ids and not trace.opened_pins

    result = primary.verify(root=companion.root, pin=pin)

    report = result["per_op"]
    assert report["scope"] == "pinned-real-fixed20-per-op-archive-only"
    assert report["archive_manifest_sha256"] == pin and report["pack_manifest_sha256"] == companion.value["packs"]
    assert report["runtime_provenance_verified"] is False and result["qualification_granted"] is False
    assert trace.opened_pins == list(companion.value["packs"].items())
    case_ids = [case["case_id"] for case in primary.archive.approved]
    assert trace.case_ids == case_ids == [case["case_id"] for case in report["cases"]]
    assert report["status"] == "pass" and report["hard_failure"] is False
    assert {key: item for key, item in result.items() if key not in {"per_op", "verification_digest"}} == {
        key: item for key, item in baseline.items() if key != "verification_digest"
    }
    for checked in (result, report):
        assert checked["verification_digest"] == sha256_json({key: item for key, item in checked.items()
                                                               if key != "verification_digest"})


@pytest.mark.parametrize("status", ["fail", "incomplete"])
def test_per_op_hard_failure_propagates_even_if_the_decode_axis_passed(
    primary: _Primary, monkeypatch: pytest.MonkeyPatch, status: str,
) -> None:
    companion = _companion(primary)
    _mock_verifiers(primary, monkeypatch, last_status=status)

    result = primary.verify(root=companion.root, pin=companion.write())

    assert result["sequence_comparison"]["status"] == "pass"
    assert all(case["hard_failure"] is False for case in result["cases"])
    assert result["status"] == "fail" and result["hard_failure"] is True
    assert result["per_op"]["status"] == status and result["per_op"]["hard_failure"] is True
    assert result["per_op"]["cases"][-1]["case_id"] == "fixed-greedy-19"


@pytest.mark.parametrize(("fault", "message"), [
    ("wrong-pack-pin", "tensor pack manifest bytes differ"), ("extra-record", "unreferenced or foreign records"),
    ("renamed-record", "per-op archive tensor is missing"), ("wrong-shape", "tensor shape or storage dtype differs"),
    ("wrong-dtype", "tensor shape or storage dtype differs"),
])
def test_native_pack_bytes_must_match_pins_and_semantic_inventory(
    primary: _Primary, monkeypatch: pytest.MonkeyPatch, fault: str, message: str,
) -> None:
    companion = _companion(primary, fault=fault)
    if fault == "wrong-pack-pin":
        companion.value["packs"]["native"] = "0" * 64
    trace = _mock_verifiers(primary, monkeypatch)

    with pytest.raises(EvidenceError, match=message):
        primary.verify(root=companion.root, pin=companion.write())
    assert len(trace.case_ids) == (0 if fault == "wrong-pack-pin" else 20)


@pytest.mark.parametrize("field_name", ["primary_manifest_sha256", *_BINDINGS])
def test_refuses_rehashed_companion_from_wrong_primary_or_execution_identity(
    primary: _Primary, monkeypatch: pytest.MonkeyPatch, field_name: str,
) -> None:
    companion = _companion(primary)
    if field_name == "source_identity":
        companion.value[field_name]["base_lock_digest"] = "0" * 64
    else:
        companion.value[field_name] = "fp16" if field_name == "runtime_dtype" else "0" * 64
    trace = _mock_verifiers(primary, monkeypatch)

    with pytest.raises(EvidenceError, match="binding differs"):
        primary.verify(root=companion.root, pin=companion.write())
    assert not trace.opened_pins and not trace.case_ids


@pytest.mark.parametrize(("fault", "message"), [
    ("missing-root", "both required"), ("missing-pin", "both required"), ("same-root", "must be separate"),
    ("nested-root", "must be separate"), ("raw-pin", "manifest bytes differ from the external pin"),
    ("unknown-field", "manifest fields differ"), ("bool-schema", "unsupported per-op schema or kind"),
    ("wrong-kind", "unsupported per-op schema or kind"), ("extra-root-entry", "exactly the manifest and two role packs"),
])
def test_requires_exact_companion_layout_kind_and_external_byte_pin(
    primary: _Primary, monkeypatch: pytest.MonkeyPatch, fault: str, message: str,
) -> None:
    companion = _companion(primary)
    root: Path | None = companion.root
    if fault == "unknown-field":
        companion.value["qualification_granted"] = True
    elif fault == "bool-schema":
        companion.value["schema_version"] = True
    elif fault == "wrong-kind":
        companion.value["report_kind"] = archive.REPRODUCTION_ARCHIVE_KIND
    elif fault == "extra-root-entry":
        (companion.root / "unlisted.json").touch()
    pin: str | None = companion.write()
    if fault == "missing-root":
        root = None
    elif fault == "missing-pin":
        pin = None
    elif fault in {"same-root", "nested-root"}:
        root = primary.archive.root if fault == "same-root" else primary.archive.root / "candidate"
    elif fault == "raw-pin":
        pin = sha256_json(companion.value)  # The manifest bytes include a newline.
    trace = _mock_verifiers(primary, monkeypatch)

    with pytest.raises(EvidenceError, match=message):
        primary.verify(root=root, pin=pin)
    assert not trace.opened_pins and not trace.case_ids


def test_cli_accepts_per_op_pair_and_rejects_unpaired_option(
    primary: _Primary, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    companion = _companion(primary)
    pin = companion.write()
    _mock_verifiers(primary, monkeypatch)
    args = ["check-raw-decode", str(_INPUT), str(_RELEASE), str(primary.archive.root),
            "--archive-manifest-sha256", primary.pin, "--per-op", str(companion.root)]

    assert cli.main([*args, "--per-op-manifest-sha256", pin]) == 0
    captured = capsys.readouterr()
    assert not captured.err and json.loads(captured.out)["per_op"]["archive_manifest_sha256"] == pin
    assert cli.main(args) == 1
    captured = capsys.readouterr()
    assert not captured.out and json.loads(captured.err)["status"] == "invalid_input"
