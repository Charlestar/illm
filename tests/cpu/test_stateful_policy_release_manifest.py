"""Schema 3 release headers bind frozen identities and do not verify a bundle."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import illm.cli as cli
from illm.canonical import canonical_json_bytes, sha256_bytes, sha256_json
from illm.domain.errors import ErrorCode, IllmError
from illm.policy_cpu_numerical_contract import TINY_ORACLE_MANIFEST_DIGEST, TINY_SPEC_ID, TINY_WEIGHTS_DIGEST
from illm.policy_inputs import GREEDY_SAMPLING_DIGEST
from illm.release import verify_release_bundle
from illm.release_transport import TransportLimits, pack_transport
from illm.stateful_policy_gate_contract import (
    APPROVAL_SHA256,
    CAPTURE_EVENT_CATALOG,
    CAPTURE_EVENT_ENVELOPE_VERSION,
    INPUT_MANIFEST_DIGEST,
    METRIC_REGISTRY_DIGEST,
    POLICY_PROFILE_RUNTIME_IDS,
    PROTOCOL_SHA256,
    REAL_GOLDEN_REPORT_DIGESTS,
    REAL_POLICY_MODEL_AUTHORITIES,
    REQUIRED_POLICY_CAPTURE_IDS,
    V01_REAL_PROFILE_EVIDENCE_DIGEST,
)
from illm.stateful_policy_qualification import policy_registry_snapshot
from illm.stateful_policy_release_manifest import inspect_policy_release_manifest, parse_policy_release_manifest_bytes


_PRIMARY = "state-machine-cpu-v1"
_SOURCE = {
    key: sha256_json(key) for key in ("project_root_digest", "bootstrap_digest", "base_lock_digest")
}
_LIMITS = TransportLimits(1024 * 1024, 1024 * 1024)


def _header() -> dict[str, Any]:
    return {
        "schema_version": 3, "report_kind": "illm-v02-policy-release-v1",
        "release_version": "0.2.0", "release_tag": "v0.2.0",
        "spec_status": "implemented", "release_stage": "release_candidate",
        "qualification_tier": "functionally_qualified", "performance_outcome": "not_applicable", "lts_state": "not_applicable",
        "source_identity": dict(_SOURCE), "protocol_sha256": PROTOCOL_SHA256, "cpu_approval_sha256": APPROVAL_SHA256,
        "policy_registry_digest": policy_registry_snapshot()["registry_digest"], "input_manifest_digest": INPUT_MANIFEST_DIGEST,
        "oracle_digests": {"tiny_manifest_digest": TINY_ORACLE_MANIFEST_DIGEST,
                           "real_profile_evidence_digest": V01_REAL_PROFILE_EVIDENCE_DIGEST,
                           "real_report_digests": dict(REAL_GOLDEN_REPORT_DIGESTS)},
        "real_model_identities": {
            dtype: {"model_spec_id": spec, "weight_manifest_digest": weights}
            for dtype, (spec, weights) in REAL_POLICY_MODEL_AUTHORITIES.items()
        },
        "occupancy_ledger_sha256": sha256_json("occupancy"), "metric_registry_digest": METRIC_REGISTRY_DIGEST,
        "primary_profile_id": _PRIMARY,
        "qualification_profiles": [
            {"profile_id": profile, "runtime_profile_id": runtime, **{
                field: sha256_json((profile, field)) for field in
                ("profile_digest", "evidence_digest", "environment_manifest_digest", "execution_binding_digest")
            }}
            for profile, runtime in sorted(POLICY_PROFILE_RUNTIME_IDS.items())
        ],
        "capture_manifest_digest": sha256_json("primary-capture"),
        "capture_manifests": {name: sha256_json(("exercise", name)) for name in REQUIRED_POLICY_CAPTURE_IDS},
        "primary_capture_identity": {
            "model_spec_id": TINY_SPEC_ID, "weights_digest": TINY_WEIGHTS_DIGEST,
            "memory_plan_digest": sha256_json("memory-plan"), "sampling_spec_digest": GREEDY_SAMPLING_DIGEST,
            "event_stream_sha256": sha256_json("events"),
            "event_catalog": CAPTURE_EVENT_CATALOG, "event_envelope_version": CAPTURE_EVENT_ENVELOPE_VERSION,
            "capabilities": ["R0"],
        },
        "numerical_report_digest": sha256_json("numerical"),
        "numerical_result_axes": {"hard_gate_result": "pass", "sequence_compatibility": "pass",
                                  "legacy_elementwise_compatibility": "fail"},
        "benchmark_report_digests": {
            f"{dtype}-{suite}": sha256_json((dtype, suite)) for dtype in ("bf16", "fp16") for suite in ("tuning", "heldout")
        },
        "rollback_report_digest": sha256_json("rollback"), "documentation_digest": sha256_json("documents"),
        "test_report_digest": sha256_json("tests"),
    }


def _seal(header: dict[str, Any]) -> bytes:
    header["manifest_digest"] = sha256_json({key: value for key, value in header.items() if key != "manifest_digest"})
    return canonical_json_bytes(header) + b"\n"


def _write_header(directory: Path) -> Path:
    directory.mkdir(exist_ok=True)
    path = directory / "manifest.json"
    path.write_bytes(_seal(_header()))
    return path


@pytest.mark.parametrize(("spec_status", "stage", "legacy"), [
    ("implemented", "release_candidate", "fail"), ("released", "released", "pass"),
])
def test_exact_manifest_and_inspection_scope(tmp_path: Path, spec_status: str, stage: str, legacy: str) -> None:
    header = _header()
    header.update(spec_status=spec_status, release_stage=stage)
    header["numerical_result_axes"]["legacy_elementwise_compatibility"] = legacy
    raw = _seal(header)
    assert parse_policy_release_manifest_bytes(raw, expected_source_identity=_SOURCE) == header
    manifest = tmp_path / "manifest.json"
    manifest.write_bytes(raw)
    result = inspect_policy_release_manifest(manifest, expected_source_identity=_SOURCE)
    assert result["scope"] == "policy-release-manifest-structure-only"
    assert result["manifest"] == header and result["bundle_verified"] is False
    assert result["manifest_sha256"] == sha256_bytes(raw)
    assert result["inspection_digest"] == sha256_json({key: value for key, value in result.items() if key != "inspection_digest"})


@pytest.mark.parametrize(("keys", "value"), [
    (("schema_version",), 3.0),
    (("report_kind",), "illm-v02-release-v1"),
    (("release_tag",), "v0.2.0.dev0"),
    (("spec_status",), "released"),
    (("qualification_tier",), "stable_released"),
    (("performance_outcome",), "Adopt"),
    (("source_identity", "project_root_digest"), "ABC"),
    (("protocol_sha256",), "0" * 64),
    (("cpu_approval_sha256",), "0" * 64),
    (("policy_registry_digest",), "0" * 64),
    (("input_manifest_digest",), "0" * 64),
    (("oracle_digests", "real_report_digests", "bf16"), "0" * 64),
    (("real_model_identities", "fp16", "weight_manifest_digest"), "0" * 64),
    (("primary_profile_id",), "clean-room-release-v1"),
    (("primary_capture_identity", "weights_digest"), "0" * 64),
    (("primary_capture_identity", "event_stream_sha256"), "not-a-digest"),
    (("primary_capture_identity", "event_envelope_version"), True),
    (("primary_capture_identity", "capabilities"), ["R0", "R1_REFERENCE"]),
    (("numerical_result_axes", "hard_gate_result"), "incomplete"),
    (("numerical_result_axes", "sequence_compatibility"), "fail"),
    (("numerical_result_axes", "legacy_elementwise_compatibility"), "incomplete"),
    (("metric_registry_digest",), "0" * 64),
    (("occupancy_ledger_sha256",), "not-a-digest"),
])
def test_rehashing_cannot_change_frozen_release_identity_or_axes(keys: tuple[str, ...], value: object) -> None:
    header = _header()
    target = header
    for key in keys[:-1]:
        target = target[key]
    target[keys[-1]] = value
    with pytest.raises(IllmError):
        parse_policy_release_manifest_bytes(_seal(header))


@pytest.mark.parametrize("fault", ["profile-order", "missing-profile", "duplicate-environment", "duplicate-evidence", "wrong-runtime",
                                   "extra-profile-field", "missing-capture", "missing-benchmark", "missing-digest", "extra-field"])
def test_closed_complete_ordered_inventory_is_required(fault: str) -> None:
    header = _header()
    profiles = header["qualification_profiles"]
    if fault == "profile-order":
        profiles.reverse()
    elif fault == "missing-profile":
        profiles.pop()
    elif fault in {"duplicate-environment", "duplicate-evidence"}:
        field = "environment_manifest_digest" if fault == "duplicate-environment" else "evidence_digest"
        profiles[1][field] = profiles[0][field]
    elif fault == "wrong-runtime":
        profiles[1]["runtime_profile_id"] = profiles[0]["runtime_profile_id"]
    elif fault == "extra-profile-field":
        profiles[0]["result"] = "pass"
    elif fault == "missing-capture":
        header["capture_manifests"].pop("no-kv")
    elif fault == "missing-benchmark":
        header["benchmark_report_digests"].pop("fp16-heldout")
    elif fault == "missing-digest":
        header.pop("documentation_digest")
    else:
        header["gpu_authorized"] = True
    with pytest.raises(IllmError):
        parse_policy_release_manifest_bytes(_seal(header))


def test_exact_source_pin_is_separate_from_self_digest_and_applies_to_full_dispatch(tmp_path: Path) -> None:
    manifest = _write_header(tmp_path)
    different = {**_SOURCE, "project_root_digest": "0" * 64}
    for reader in (inspect_policy_release_manifest, verify_release_bundle):
        with pytest.raises(IllmError) as caught:
            reader(manifest, expected_source_identity=different)
        assert caught.value.code == ErrorCode.TOOLCHAIN_MISMATCH
    with pytest.raises(IllmError) as caught:
        verify_release_bundle(manifest, expected_source_identity=_SOURCE)
    assert caught.value.code == ErrorCode.CAPTURE_INCOMPLETE


def test_duplicate_field_or_stale_digest_does_not_pass_structure() -> None:
    header = _header()
    raw = _seal(header)
    duplicate = raw.replace(b'"schema_version":3', b'"schema_version":3,"schema_version":3')
    assert duplicate != raw
    with pytest.raises(IllmError):
        parse_policy_release_manifest_bytes(duplicate)
    header["test_report_digest"] = sha256_json("new tests")
    with pytest.raises(IllmError):
        parse_policy_release_manifest_bytes(canonical_json_bytes(header))


def test_policy_reader_rejects_oversized_header_before_interpreting_it(tmp_path: Path) -> None:
    raw = _seal(_header()) + b" " * (512 * 1024)
    path = tmp_path / "manifest.json"
    path.write_bytes(raw)
    with pytest.raises(IllmError):
        parse_policy_release_manifest_bytes(raw)
    with pytest.raises(IllmError):
        inspect_policy_release_manifest(path)


def test_cli_structure_inspection_and_full_verify_are_separate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    manifest = _write_header(tmp_path)
    output = tmp_path / "verified-state.json"
    monkeypatch.setattr(cli, "reference_source_identity", lambda _: dict(_SOURCE))
    assert cli.main(["release", "inspect-policy", str(manifest)]) == 0
    capture = capsys.readouterr()
    assert not capture.err
    assert json.loads(capture.out)["bundle_verified"] is False
    args = ["release", "verify", str(manifest), "--require-current-source", "--output", str(output)]
    assert cli.main(args) == 74
    capture = capsys.readouterr()
    assert not capture.out and json.loads(capture.err)["code"] == "CAPTURE_INCOMPLETE"
    assert not output.exists()


def test_pinned_transport_restoration_still_refuses_full_schema3_verification(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    source = tmp_path / "source"
    _write_header(source)
    archive, scratch = tmp_path / "archive", tmp_path / "scratch"
    scratch.mkdir()
    pin = pack_transport(source, archive, limits=_LIMITS)
    args = ["release", "verify-transport", str(archive), "--manifest-sha256", pin,
            "--max-expanded-bytes", str(_LIMITS.max_expanded_bytes), "--max-packed-bytes", str(_LIMITS.max_packed_bytes),
            "--scratch-parent", str(scratch)]
    assert cli.main(args) == 74
    capture = capsys.readouterr()
    assert not capture.out and json.loads(capture.err)["code"] == "CAPTURE_INCOMPLETE"
    assert not list(scratch.iterdir())
    assert sha256_bytes((archive / "manifest.json").read_bytes()) == pin
