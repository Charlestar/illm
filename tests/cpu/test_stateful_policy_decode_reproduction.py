"""Compare a pinned fixed-00 companion using real, compact v2 tensor packs."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest

from illm import stateful_policy_correctness_plan as cli
from illm import stateful_policy_decode_archive as archive
from illm.canonical import canonical_json_bytes, sha256_bytes, sha256_json
from illm.model.spec import SupportedModelSpec
from illm.policy_inputs import REAL_SUITE_DIGEST
from illm.policy_tensor_evidence import EvidenceError, EvidenceTensor
from illm.stateful_policy_gate_contract import INPUT_MANIFEST_DIGEST, PROTOCOL_SHA256
from test_stateful_policy_decode_archive import _SOURCE
from test_stateful_policy_decode_archive_tapes import _build, _metadata, _write_pack
from test_stateful_policy_decode_evidence import _GREEDY, _tapes
from test_stateful_policy_decode_path import _as_a
from test_stateful_policy_kv_evidence import _CASE_ID, _PROMPT, _change_word
from test_stateful_policy_kv_evidence import tiny as tiny
from test_stateful_policy_real_golden import _INPUT, _RELEASE


_FIXED = "fixed-greedy-00"
_ROLES = ("A", "B", "C")
_PACKS = ("candidate", "native")
_WEIGHT = sha256_json("fixture weight manifest")


@dataclass(frozen=True)
class _Primary:
    root: Path
    pin: str
    spec: SupportedModelSpec
    value: dict[str, Any]
    golden: dict[str, Any]
    fixed_records: dict[str, EvidenceTensor]


def _write_manifest(root: Path, value: dict[str, Any]) -> str:
    raw = canonical_json_bytes(value) + b"\n"
    (root / "manifest.json").write_bytes(raw)
    return sha256_bytes(raw)


def _pack_pair(root: Path, records: dict[str, EvidenceTensor]) -> dict[str, str]:
    candidate = {name: tensor for name, tensor in records.items() if name.startswith(("B/", "C/"))}
    native = {name: tensor for name, tensor in records.items() if name not in candidate}
    for role, tensors in zip(_PACKS, (candidate, native), strict=True):
        _write_pack(root / role, tensors)
    return {role: sha256_bytes((root / role / "manifest.json").read_bytes()) for role in _PACKS}


def _state_request(value: dict[str, Any], case_id: str) -> dict[str, Any]:
    result = deepcopy(value)
    for step in result["steps"]:
        for key in ("state_before", "state_after"):
            envelope = step[key]
            envelope["value"]["request_id"] = case_id
            envelope["digest"] = sha256_json(envelope["value"])
    return result


@pytest.fixture(scope="module")
def compact(tiny: SupportedModelSpec, tmp_path_factory: pytest.TempPathFactory) -> _Primary:
    # Keep the actual manifest/pack/replay code active, using a tiny BF16 model
    # and synthetic authority to avoid storing twenty Qwen-vocabulary tapes.
    spec = replace(tiny, runtime_dtype="bf16", max_position_embeddings=512)
    seed = _build(spec, tmp_path_factory.mktemp("seed"))
    root = tmp_path_factory.mktemp("primary")
    approved = []
    cases = []
    records = {}
    for index in range(20):
        case_id = f"fixed-greedy-{index:02d}"
        identity = {"case_id": case_id, "sampling_spec_digest": _GREEDY.digest,
                    "input_digest": sha256_json({"schema_version": 1, "input_token_ids": list(_PROMPT)})}
        approved.append({**identity, "input_token_ids": list(_PROMPT), "max_new_tokens": 2,
                         "output_token_ids": [6, 7], "finish_reason": "MAX_NEW_TOKENS"})
        cases.append({**identity, "paths": {role: _state_request(seed.metadata[role], case_id) for role in _ROLES},
                      "d_steps": deepcopy(seed.d_metadata)})
        records.update({name.replace(f"/{_CASE_ID}/", f"/{case_id}/", 1): tensor for name, tensor in seed.operands.items()})
    value = {
        "schema_version": 1, "report_kind": archive.ARCHIVE_KIND, "protocol_sha256": PROTOCOL_SHA256,
        "input_manifest_digest": INPUT_MANIFEST_DIGEST, "real_suite_digest": REAL_SUITE_DIGEST, "runtime_dtype": "bf16",
        "model_spec": spec.to_dict(), "model_spec_id": spec.spec_id, "weight_manifest_digest": _WEIGHT,
        "source_identity": dict(_SOURCE), "environment_manifest_digest": sha256_json("fixture environment"),
        "packs": _pack_pair(root, records), "cases": cases,
    }
    golden = {"cases_by_dtype": {"bf16": {"cases": approved}}, "authority_digest": sha256_json(approved)}
    fixed = {name: tensor for name, tensor in records.items() if name.split("/")[1] == _FIXED}
    return _Primary(root, _write_manifest(root, value), spec, value, golden, fixed)


@pytest.fixture
def primary(compact: _Primary, monkeypatch: pytest.MonkeyPatch) -> _Primary:
    monkeypatch.setattr(archive, "REAL_POLICY_MODEL_AUTHORITIES", {"bf16": (compact.spec.spec_id, _WEIGHT)})
    monkeypatch.setattr(archive, "load_policy_real_golden", lambda *_: compact.golden)
    return compact


def _companion(primary: _Primary, root: Path, *, fault: str = "") -> tuple[dict[str, Any], str]:
    root.mkdir()
    case = deepcopy(primary.value["cases"][0])
    records = dict(primary.fixed_records)
    if fault == "native-drift":
        # A hidden old row in a full B decode tensor is outside aligned logits
        # comparison. Reproduction requires exact bytes for the entire tensor.
        identity = f"B/{_FIXED}/001/full_logits/full"
        records[identity] = _change_word(records[identity], 0, 0x3F00)
    elif fault == "metadata-drift":
        b, _ = _tapes(primary.spec, outputs=(8, 7))
        a = _as_a(primary.spec, b)
        case["paths"]["A"] = _state_request(_metadata(a), _FIXED)
        for index, step in enumerate(a.steps):
            records[f"A/{_FIXED}/{index:03d}/logits/full"] = step.load_logits()
    elif fault == "unreferenced":
        records["B/foreign-case/000/full_logits/full"] = records[f"B/{_FIXED}/000/full_logits/full"]

    value = {
        "schema_version": 1, "report_kind": archive.REPRODUCTION_ARCHIVE_KIND, "primary_manifest_sha256": primary.pin,
        **{key: deepcopy(primary.value[key]) for key in ("protocol_sha256", "runtime_dtype", "model_spec_id",
                                                         "weight_manifest_digest", "source_identity", "environment_manifest_digest")},
        "packs": _pack_pair(root, records), "case": case,
    }
    return value, _write_manifest(root, value)


def _verify(primary: _Primary, root: Path | None = None, pin: str | None = None) -> dict[str, Any]:
    return archive.verify_policy_real_decode_archive(
        primary.root, manifest_sha256=primary.pin, input_path=_INPUT, v01_release_root=_RELEASE,
        expected_source_identity=_SOURCE, reproduction_root=root, reproduction_manifest_sha256=pin,
    )


def test_optional_companion_matches_every_fixed00_native_tensor_and_metadata(
    primary: _Primary, tmp_path: Path,
) -> None:
    baseline = _verify(primary)
    assert baseline["status"] == "pass" and "reproduction" not in baseline
    root = tmp_path / "reproduction"
    _, pin = _companion(primary, root)
    result = _verify(primary, root, pin)
    assert result["status"] == "pass" and result["hard_failure"] is False
    report = result["reproduction"]
    assert report["case_id"] == _FIXED and report["status"] == "pass" and report["hard_failure"] is False
    assert report["tensor_comparisons"] == len(primary.fixed_records) and report["tensor_failures"] == 0
    assert report["metadata_mismatches"] == [] and report["first_tensor_failure"] is None
    assert set(report["primary_tape_digests"]) == {"A", "B", "C", "D-native"}
    assert report["primary_tape_digests"] == report["reproduction_tape_digests"]
    assert report["process_independence_verified"] is report["runtime_provenance_verified"] is False
    for verified in (report, result):
        assert verified["verification_digest"] == sha256_json({key: value for key, value in verified.items()
                                                               if key != "verification_digest"})
    assert {key: value for key, value in result.items() if key not in {"reproduction", "verification_digest"}} == {
        key: value for key, value in baseline.items() if key != "verification_digest"
    }


@pytest.mark.parametrize(("fault", "pack", "tensor_id", "mismatches"), [
    ("native-drift", "candidate", f"B/{_FIXED}/001/full_logits/full", []),
    ("metadata-drift", "native", f"A/{_FIXED}/000/logits/full", ["A"]),
])
def test_reproduction_mismatch_fails_even_when_primary_golden_and_alignment_pass(
    primary: _Primary, tmp_path: Path, fault: str, pack: str, tensor_id: str, mismatches: list[str],
) -> None:
    root = tmp_path / "reproduction"
    _, pin = _companion(primary, root, fault=fault)
    result = _verify(primary, root, pin)
    assert result["sequence_comparison"]["status"] == "pass"
    assert result["cases"][0]["alignment"]["status"] == "pass"
    assert result["status"] == "fail" and result["hard_failure"] is True
    report = result["reproduction"]
    assert report["status"] == "fail" and report["tensor_failures"] == 1
    assert report["metadata_mismatches"] == mismatches
    assert report["first_tensor_failure"]["pack"] == pack
    assert report["first_tensor_failure"]["tensor_id"] == tensor_id
    assert report["first_tensor_failure"]["reason"] == "native_bytes"


@pytest.mark.parametrize("fault", ["missing-root", "missing-pin", "same-root", "wrong-raw-pin", "wrong-primary", "wrong-environment",
                                   "wrong-case", "wrong-source", "wrong-dtype", "wrong-input", "extra-field", "unreferenced"])
def test_companion_must_have_independent_root_pins_exact_bindings_and_closed_inventory(
    primary: _Primary, tmp_path: Path, fault: str,
) -> None:
    root = tmp_path / "reproduction"
    value, pin = _companion(primary, root, fault=fault)
    if fault in {"wrong-primary", "wrong-environment", "wrong-dtype"}:
        fields = {"wrong-primary": "primary_manifest_sha256", "wrong-environment": "environment_manifest_digest",
                  "wrong-dtype": "runtime_dtype"}
        value[fields[fault]] = "fp16" if fault == "wrong-dtype" else "0" * 64
    elif fault == "wrong-source":
        value["source_identity"]["project_root_digest"] = "0" * 64
    elif fault == "wrong-case":
        value["case"]["case_id"] = "fixed-greedy-01"
    elif fault == "wrong-input":
        value["case"]["input_digest"] = "0" * 64
    elif fault == "extra-field":
        value["process_independence_verified"] = True
    if (fault.startswith("wrong-") and fault != "wrong-raw-pin") or fault == "extra-field":
        pin = _write_manifest(root, value)
    if fault == "wrong-raw-pin":
        pin = "0" * 64
    elif fault == "same-root":
        root, pin = primary.root, primary.pin
    with pytest.raises(EvidenceError):
        _verify(primary, None if fault == "missing-root" else root, None if fault == "missing-pin" else pin)


def test_cli_supports_optional_reproduction_and_rejects_unpaired_arguments(
    primary: _Primary, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    root = tmp_path / "reproduction"
    _, pin = _companion(primary, root)
    args = ["check-raw-decode", str(_INPUT), str(_RELEASE), str(primary.root), "--archive-manifest-sha256", primary.pin,
            "--reproduction", str(root)]
    assert cli.main([*args, "--reproduction-manifest-sha256", pin]) == 0
    assert json.loads(capsys.readouterr().out)["reproduction"]["status"] == "pass"
    assert cli.main(args) == 1
    assert "reproduction root and manifest byte pin are both required" in capsys.readouterr().err
