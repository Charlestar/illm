"""Unit fixtures exercise admission routing without making synthetic releases."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from illm import stateful_policy_release_admission as admission
from illm.canonical import sha256_bytes, sha256_json
from illm.domain.errors import IllmError
from illm.release_transport import TransportLimits, pack_transport
from illm.stateful_policy_cpu_preflight import CPU_PROFILE_ORDER
from illm.stateful_policy_gpu_process_archive import WORKER_SOURCE_PATH, PolicyGpuProcessEvidence
from illm.stateful_policy_qualification import CONTRACT_REVISION, PROFILE_KIND, SCHEMA_VERSION
from illm.stateful_policy_rollback import REPORT_KIND as ROLLBACK_KIND, REPORT_SCHEMA_VERSION as ROLLBACK_SCHEMA_VERSION
from test_stateful_policy_budget_history import _archive, _unknown
from test_stateful_policy_release_documents import _DocumentsFixture, _ROLES, _seal_provenance, _write_json, documents
from test_stateful_policy_release_manifest import _header, _seal


_ROOT = Path(__file__).resolve().parents[2]
_GPU_COMMIT = "a" * 40
_INDIVIDUAL_CPU_INPUTS = ("windows_profile", "linux_profile", "rollback")


@dataclass(frozen=True)
class _AdmissionFixture:
    inputs: dict[str, Any]
    metadata: dict[str, Any]
    cpu_calls: list[dict[str, Any]]
    cpu_report: dict[str, Any]


@pytest.fixture
def evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, documents: _DocumentsFixture, request: pytest.FixtureRequest,
) -> _AdmissionFixture:
    final = getattr(request, "param", "final") == "final"
    source = tmp_path / "source"
    spec = source / _ROLES["spec.md"]
    spec.parent.mkdir(parents=True)
    spec.write_bytes((documents.root / "spec.md" if final else _ROOT / _ROLES["spec.md"]).read_bytes())
    package_version = "0.2.0" if final else "0.2.0.dev0"
    project = f'[project]\nname = "illm"\nversion = "{package_version}"\n'.encode()
    (source / "pyproject.toml").write_bytes(project)

    windows, linux, rollback = (tmp_path / name for name in ("windows", "linux", "rollback"))
    for root in (windows, linux, rollback):
        root.mkdir()
    metadata: dict[str, Any] = json.loads(documents.provenance.read_bytes())
    metadata["project_version"] = package_version
    metadata["project_files"]["pyproject.toml"] = sha256_bytes(project)
    metadata["project_files"][_ROLES["spec.md"]] = sha256_bytes(spec.read_bytes())
    identity = _seal_provenance(windows / "source-provenance.json", metadata)
    metadata["source_identity"] = identity
    (linux / "source-provenance.json").write_bytes((windows / "source-provenance.json").read_bytes())
    for root, profile_id in zip((windows, linux), CPU_PROFILE_ORDER, strict=True):
        _write_json(root / "profile-result.json", {
            "schema_version": SCHEMA_VERSION, "contract_revision": CONTRACT_REVISION, "report_kind": PROFILE_KIND,
            "profile_id": profile_id, "source_identity": identity,
        })
    _write_json(rollback / "rollback-report.json", {
        "schema_version": ROLLBACK_SCHEMA_VERSION, "report_kind": ROLLBACK_KIND, "source_identity": identity,
    })
    ledger, receipts, digest = _archive(tmp_path, unknown=(_unknown("unretained-failure"),), coverage="incomplete")
    inputs: dict[str, Any] = {
        "source_root": source, "windows_profile": windows, "linux_profile": linux, "rollback": rollback,
        "occupancy_ledger": ledger, "occupancy_receipts": receipts, "expected_ledger_sha256": digest,
    }
    if final:
        inputs["documentation_root"] = documents.root

    cpu_calls: list[dict[str, Any]] = []
    cpu_report = {"scope": "cpu-prerequisites-only", "status": "pass", "source_identity": identity,
                  "release_candidate_created": False, "global_qualification_granted": False, "gpu_qualification_granted": False,
                  "release_artifacts": {"scope": "cpu-release-artifacts-only", "artifacts_digest": "a" * 64}}
    cpu_report["report_digest"] = sha256_json(cpu_report)

    def source_provenance(root: Path) -> dict[str, Any]:
        assert root.samefile(source)
        return metadata

    def verify_cpu(**kwargs: Any) -> dict[str, Any]:
        for name in ("windows_profile", "linux_profile", "rollback"):
            assert kwargs[name].samefile(inputs[name])
        assert kwargs["expected_source_identity"] == identity
        assert kwargs["include_release_artifacts"] is True
        cpu_calls.append(kwargs)
        return cpu_report

    monkeypatch.setattr(admission, "_source_provenance", source_provenance)
    monkeypatch.setattr(admission, "verify_policy_cpu_prerequisites", verify_cpu)
    return _AdmissionFixture(inputs, metadata, cpu_calls, cpu_report)


def _assert_no_go(result: dict[str, Any]) -> None:
    assert result["scope"] == "release-admission-only"
    assert result["result"] == "no_go"
    assert result["candidate_sealable"] is False
    assert result["release_candidate_created"] is False
    assert result["gpu_authorized"] is False
    assert result["admission_digest"] == sha256_json({key: value for key, value in result.items() if key != "admission_digest"})


@pytest.fixture
def release_manifest(evidence: _AdmissionFixture, tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    path = tmp_path / "manifest.json"
    header = _header()
    header["source_identity"] = dict(evidence.metadata["source_identity"])
    header["occupancy_ledger_sha256"] = evidence.inputs["expected_ledger_sha256"]
    artifacts = {
        **evidence.cpu_report["release_artifacts"],
        "qualification_profiles": [
            dict(profile) for profile in header["qualification_profiles"] if profile["profile_id"] in CPU_PROFILE_ORDER
        ],
        "capture_manifest_digest": header["capture_manifest_digest"],
        "capture_manifests": dict(header["capture_manifests"]),
        "primary_capture_identity": dict(header["primary_capture_identity"]),
        "rollback_report_digest": header["rollback_report_digest"],
    }
    artifacts["artifacts_digest"] = sha256_json({key: value for key, value in artifacts.items() if key != "artifacts_digest"})
    evidence.cpu_report["release_artifacts"] = artifacts
    evidence.cpu_report["report_digest"] = sha256_json({
        key: value for key, value in evidence.cpu_report.items() if key != "report_digest"
    })
    path.write_bytes(_seal(header))
    return path, header


@dataclass(frozen=True)
class _CpuStage:
    root: Path
    roots: tuple[Path, Path, Path]
    inputs: dict[str, Any]
    calls: list[Path]
    report: dict[str, Any]


@pytest.fixture
def cpu_stage(evidence: _AdmissionFixture, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _CpuStage:
    stage_root = tmp_path / "expanded"
    roots = (stage_root / "windows", stage_root / "linux", stage_root / "rollback")
    for role, root, header in zip(
        _INDIVIDUAL_CPU_INPUTS, roots, ("profile-result.json", "profile-result.json", "rollback-report.json"),
        strict=True,
    ):
        root.mkdir(parents=True)
        (root / header).write_bytes((evidence.inputs[role] / header).read_bytes())
    inputs = {key: value for key, value in evidence.inputs.items() if key not in _INDIVIDUAL_CPU_INPUTS}
    inputs["cpu_components_root"] = stage_root
    calls: list[Path] = []
    report = {
        "scope": "cpu-release-components-only", "verification_digest": "b" * 64,
        "cpu_prerequisites": evidence.cpu_report,
    }

    def resolve(root: Path) -> tuple[Path, Path, Path]:
        assert root.samefile(stage_root)
        return roots

    def verify(root: Path, *, expected_source_identity: dict[str, str]) -> dict[str, Any]:
        assert root.samefile(stage_root)
        assert expected_source_identity == evidence.metadata["source_identity"]
        calls.append(root)
        return report

    monkeypatch.setattr(admission, "_cpu_release_component_roots", resolve)
    monkeypatch.setattr(admission, "verify_policy_cpu_release_components", verify)
    return _CpuStage(stage_root, roots, inputs, calls, report)


def test_admission_verifies_expanded_cpu_components_after_source_check(
    evidence: _AdmissionFixture, cpu_stage: _CpuStage,
) -> None:
    result = admission.evaluate_policy_release_admission(**cpu_stage.inputs)
    _assert_no_go(result)
    assert len(cpu_stage.calls) == 1 and not evidence.cpu_calls
    assert result["cpu_prerequisites"] == {
        "status": "verified", "report_digest": evidence.cpu_report["report_digest"], "facts": evidence.cpu_report,
        "expanded_components": {name: cpu_stage.report[name] for name in ("scope", "verification_digest")},
    }


def test_stale_expanded_cpu_header_skips_full_readback(
    evidence: _AdmissionFixture, cpu_stage: _CpuStage,
) -> None:
    path = cpu_stage.roots[1] / "profile-result.json"
    raw = json.loads(path.read_bytes())
    raw["source_identity"]["project_root_digest"] = "f" * 64
    _write_json(path, raw)
    result = admission.evaluate_policy_release_admission(**cpu_stage.inputs)
    _assert_no_go(result)
    assert result["cpu_prerequisites"] == {
        "status": "source_mismatch", "mismatched_roles": ["clean-room-release-v1"], "report_digest": None,
    }
    assert "cpu_prerequisite_source_mismatch" in result["blockers"]
    assert not cpu_stage.calls and not evidence.cpu_calls


@pytest.mark.parametrize(("individual", "expanded"), [
    ((), False),
    (("windows_profile", "linux_profile"), False),
    (("rollback",), True),
    (_INDIVIDUAL_CPU_INPUTS, True),
])
def test_admission_rejects_missing_partial_and_mixed_cpu_inputs(
    evidence: _AdmissionFixture, cpu_stage: _CpuStage, individual: tuple[str, ...], expanded: bool,
) -> None:
    inputs = dict(cpu_stage.inputs)
    if not expanded:
        del inputs["cpu_components_root"]
    inputs.update({name: evidence.inputs[name] for name in individual})
    with pytest.raises(ValueError, match="one expanded CPU components root or all three individual"):
        admission.evaluate_policy_release_admission(**inputs)
    assert not cpu_stage.calls and not evidence.cpu_calls


@pytest.mark.parametrize(("role", "location"), [
    ("gpu_profile", "nested"), ("gpu_components_root", "parent"), ("gpu_process_root", "nested"),
])
def test_gpu_roots_must_be_disjoint_from_entire_expanded_cpu_stage(
    evidence: _AdmissionFixture, cpu_stage: _CpuStage, tmp_path: Path, role: str, location: str,
) -> None:
    offered = cpu_stage.root / "screenshots" / "gpu" if location == "nested" else cpu_stage.root.parent
    inputs = {**cpu_stage.inputs, role: offered}
    if role != "gpu_profile":
        inputs.update(gpu_components_manifest_sha256="a" * 64, gpu_qualification_commit=_GPU_COMMIT)
    if role == "gpu_process_root":
        evidence.metadata["project_files"][WORKER_SOURCE_PATH] = "e" * 64
        inputs.update(gpu_components_root=tmp_path / "gpu", gpu_process_manifest_sha256="b" * 64)
    with pytest.raises(ValueError, match="expanded CPU components and GPU roots must be separate"):
        admission.evaluate_policy_release_admission(**inputs)
    assert not cpu_stage.calls and not evidence.cpu_calls


def test_same_source_calls_raw_cpu_reader_and_frozen_docs_still_cannot_seal(evidence: _AdmissionFixture) -> None:
    result = admission.evaluate_policy_release_admission(**evidence.inputs)
    _assert_no_go(result)
    assert len(evidence.cpu_calls) == 1
    assert result["source_identity"] == evidence.metadata["source_identity"]
    assert result["source_package_version"] == "0.2.0"
    assert result["source_spec"] == {
        "status": "frozen", "sha256": evidence.metadata["project_files"][_ROLES["spec.md"]],
    }
    assert result["cpu_prerequisites"] == {"status": "verified", "report_digest": evidence.cpu_report["report_digest"],
                                           "facts": evidence.cpu_report}
    assert result["documentation"]["status"] == "source_matched"
    assert set(result["documentation"]["documents"]) == set(_ROLES)
    assert result["documentation"]["document_roles_digest"] == sha256_json(result["documentation"]["documents"])
    assert result["gpu_profile"]["status"] == "missing"
    assert result["budget"]["ledger_sha256"] == evidence.inputs["expected_ledger_sha256"]
    assert result["budget"]["unknown_attempt_count"] == 1
    assert result["budget"]["remaining_ns"] is None
    assert "gpu_budget_unreconciled" in result["blockers"]
    assert "release_manifest" not in result


@pytest.mark.parametrize("expanded", [False, True])
def test_builder_binds_manifest_cpu_rollback_and_ledger_references(
    evidence: _AdmissionFixture, cpu_stage: _CpuStage, release_manifest: tuple[Path, dict[str, Any]],
    capsys: pytest.CaptureFixture[str], expanded: bool,
) -> None:
    path, header = release_manifest
    inputs = cpu_stage.inputs if expanded else evidence.inputs
    assert _builder().main(_admission_cli_args({**inputs, "release_manifest": path})) == 2
    captured = capsys.readouterr()
    assert not captured.err
    report = json.loads(captured.out)
    _assert_no_go(report)
    assert report["release_manifest"] == {
        "scope": "cpu-rollback-ledger-references-only", "status": "matched", "bundle_verified": False,
        "manifest_digest": header["manifest_digest"], "manifest_sha256": sha256_bytes(path.read_bytes()),
        "checked_fields": ["capture_manifest_digest", "capture_manifests", "occupancy_ledger_sha256",
                           "primary_capture_identity", "qualification_profiles", "rollback_report_digest"],
        "checked_profile_ids": sorted(CPU_PROFILE_ORDER),
    }
    assert len(cpu_stage.calls) == int(expanded) and len(evidence.cpu_calls) == int(not expanded)


@pytest.mark.parametrize(("keys", "message"), [
    (("qualification_profiles", 0, "environment_manifest_digest"), "CPU qualification profiles"),
    (("qualification_profiles", 1, "evidence_digest"), "CPU qualification profiles"),
    (("capture_manifest_digest",), "capture_manifest_digest"),
    (("capture_manifests", "no-kv"), "capture_manifests"),
    (("primary_capture_identity", "event_stream_sha256"), "primary_capture_identity"),
    (("rollback_report_digest",), "rollback_report_digest"),
    (("occupancy_ledger_sha256",), "occupancy_ledger_sha256"),
])
def test_admission_rejects_resealed_manifest_references_that_differ_from_verified_bytes(
    evidence: _AdmissionFixture, release_manifest: tuple[Path, dict[str, Any]], keys: tuple[str | int, ...], message: str,
) -> None:
    path, header = release_manifest
    target: Any = header
    for key in keys[:-1]:
        target = target[key]
    target[keys[-1]] = "f" * 64
    path.write_bytes(_seal(header))
    with pytest.raises(ValueError, match=message):
        admission.evaluate_policy_release_admission(**evidence.inputs, release_manifest=path)
    assert len(evidence.cpu_calls) == 1


def test_manifest_reference_checks_skip_stale_cpu_evidence(
    evidence: _AdmissionFixture, release_manifest: tuple[Path, dict[str, Any]],
) -> None:
    path, header = release_manifest
    cpu_header_path = evidence.inputs["linux_profile"] / "profile-result.json"
    raw = json.loads(cpu_header_path.read_bytes())
    raw["source_identity"]["project_root_digest"] = "f" * 64
    _write_json(cpu_header_path, raw)
    report = admission.evaluate_policy_release_admission(**evidence.inputs, release_manifest=path)
    _assert_no_go(report)
    assert report["release_manifest"] == {
        "scope": "cpu-rollback-ledger-references-only", "status": "not_checked", "bundle_verified": False,
        "manifest_digest": header["manifest_digest"], "manifest_sha256": sha256_bytes(path.read_bytes()),
        "checked_fields": [], "reason": "cpu_prerequisite_source_mismatch",
    }
    assert not evidence.cpu_calls


def test_manifest_source_pin_rejects_wrong_source_before_cpu_readback(
    evidence: _AdmissionFixture, release_manifest: tuple[Path, dict[str, Any]],
) -> None:
    path, header = release_manifest
    header["source_identity"]["project_root_digest"] = "f" * 64
    path.write_bytes(_seal(header))
    with pytest.raises(IllmError, match="manifest belongs to a different source"):
        admission.evaluate_policy_release_admission(**evidence.inputs, release_manifest=path)
    assert not evidence.cpu_calls


@pytest.mark.parametrize("evidence", ["dev"], indirect=True)
def test_current_accepted_spec_and_development_package_remain_visible_blockers(evidence: _AdmissionFixture) -> None:
    result = admission.evaluate_policy_release_admission(**evidence.inputs)
    _assert_no_go(result)
    assert result["source_package_version"] == "0.2.0.dev0"
    assert result["source_spec"]["status"] == "not_frozen"
    assert result["source_spec"]["sha256"] == evidence.metadata["project_files"][_ROLES["spec.md"]]
    assert result["documentation"] == {"status": "missing"}
    assert {"source_spec_not_frozen", "source_package_not_final", "documentation_inventory_missing"} <= set(result["blockers"])


@pytest.mark.parametrize(("argument", "leaf", "role"), [
    ("windows_profile", "profile-result.json", "state-machine-cpu-v1"),
    ("linux_profile", "profile-result.json", "clean-room-release-v1"),
    ("rollback", "rollback-report.json", "rollback-v2"),
])
def test_stale_header_skips_expensive_cpu_reader(evidence: _AdmissionFixture, argument: str, leaf: str, role: str) -> None:
    path = evidence.inputs[argument] / leaf
    raw = json.loads(path.read_bytes())
    raw["source_identity"]["project_root_digest"] = "f" * 64
    _write_json(path, raw)
    result = admission.evaluate_policy_release_admission(**evidence.inputs)
    _assert_no_go(result)
    assert result["cpu_prerequisites"] == {"status": "source_mismatch", "mismatched_roles": [role], "report_digest": None}
    assert "cpu_prerequisite_source_mismatch" in result["blockers"]
    assert not evidence.cpu_calls


@pytest.mark.parametrize(("argument", "leaf", "field", "value"), [
    ("windows_profile", "profile-result.json", "schema_version", 2),
    ("linux_profile", "profile-result.json", "contract_revision", 2.0),
    ("linux_profile", "profile-result.json", "profile_id", "stateful-streaming-single-gpu-v1"),
    ("rollback", "rollback-report.json", "report_kind", "illm-v02-rollback-v1"),
])
def test_cpu_and_rollback_slots_refuse_old_or_spoofed_headers(
    evidence: _AdmissionFixture, argument: str, leaf: str, field: str, value: object,
) -> None:
    path = evidence.inputs[argument] / leaf
    raw = json.loads(path.read_bytes())
    raw[field] = value
    _write_json(path, raw)
    with pytest.raises(ValueError):
        admission.evaluate_policy_release_admission(**evidence.inputs)
    assert not evidence.cpu_calls


def test_copied_spec_bytes_must_match_source_provenance(evidence: _AdmissionFixture) -> None:
    path = evidence.inputs["documentation_root"] / "spec.md"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises((IllmError, ValueError), match="differs from source provenance"):
        admission.evaluate_policy_release_admission(**evidence.inputs)


def test_frozen_authority_drift_refuses_before_cpu_verification(evidence: _AdmissionFixture) -> None:
    evidence.metadata["project_files"][_ROLES["v0.2-policy-approval.json"]] = "0" * 64
    arguments = {key: value for key, value in evidence.inputs.items() if key != "documentation_root"}
    with pytest.raises(ValueError, match="differs from the frozen authority"):
        admission.evaluate_policy_release_admission(**arguments)
    assert not evidence.cpu_calls


def test_budget_ledger_raw_pin_cannot_be_substituted(evidence: _AdmissionFixture) -> None:
    with pytest.raises(ValueError, match="SHA-256 differs from its pin"):
        admission.evaluate_policy_release_admission(**{**evidence.inputs, "expected_ledger_sha256": "0" * 64})


@pytest.mark.parametrize("exists", [False, True])
def test_offered_gpu_slot_is_inert_even_with_a_forged_pass(evidence: _AdmissionFixture, tmp_path: Path, exists: bool) -> None:
    bogus = tmp_path / "not-a-verified-gpu-bundle"
    if exists:
        bogus.mkdir()
        _write_json(bogus / "profile-result.json", {
            "profile_id": "stateful-streaming-single-gpu-v1", "result": "pass", "gpu_qualification_granted": True,
        })
    result = admission.evaluate_policy_release_admission(**evidence.inputs, gpu_profile=bogus)
    _assert_no_go(result)
    assert result["gpu_profile"]["status"] == "rejected_unverified"
    assert bogus.exists() is exists


@pytest.mark.parametrize("status", ["pass", "fail", "incomplete"])
def test_gpu_components_are_read_under_the_current_source_without_admission(
    evidence: _AdmissionFixture, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str,
) -> None:
    root = tmp_path / "gpu-components"
    root.mkdir()
    pin = "a" * 64
    facts = {
        "scope": "gpu-release-components-only", "verification_digest": "b" * 64, "components_result": status,
        "hard_gate_result": "fail" if status == "fail" else "incomplete", "sequence_compatibility": "pass",
        "legacy_elementwise_compatibility": "fail", "benchmark_report_digests": {"bf16-tuning": "c" * 64},
        "remaining_gpu_gates": ["worker_provenance_and_process_independence"],
        "git_commit": _GPU_COMMIT, "git_commit_binding": "external_pin",
    }
    calls: list[dict[str, Any]] = []

    def verify(path: Path, **kwargs: Any) -> dict[str, Any]:
        assert path.samefile(root)
        calls.append(kwargs)
        return {**facts, "internal_detail": "kept in the component report"}

    monkeypatch.setattr(admission, "verify_policy_gpu_components", verify)
    result = admission.evaluate_policy_release_admission(
        **evidence.inputs, gpu_components_root=root, gpu_components_manifest_sha256=pin, gpu_qualification_commit=_GPU_COMMIT,
    )
    _assert_no_go(result)
    assert result["gpu_components"] == facts and result["gpu_profile"]["status"] == "missing"
    assert calls == [{
        "manifest_sha256": pin, "expected_source_identity": evidence.metadata["source_identity"],
        "v01_release_root": evidence.inputs["source_root"] / "release" / "v0.1.0",
        "process_evidence": None, "expected_git_commit": _GPU_COMMIT,
    }]
    assert ("gpu_component_readback_" + status in result["blockers"]) is (status != "pass")


@pytest.mark.parametrize("only_pin", [False, True])
def test_gpu_components_root_and_pin_are_an_explicit_pair(
    evidence: _AdmissionFixture, tmp_path: Path, only_pin: bool,
) -> None:
    kwargs: dict[str, Any] = (
        {"gpu_components_manifest_sha256": "a" * 64} if only_pin else {"gpu_components_root": tmp_path / "gpu"}
    )
    with pytest.raises(ValueError, match="root and external manifest byte pin are both required"):
        admission.evaluate_policy_release_admission(**evidence.inputs, **kwargs)
    assert not evidence.cpu_calls


@pytest.mark.parametrize(("offer", "commit", "message"), [
    (True, None, "require an independent qualification commit pin"),
    (False, _GPU_COMMIT, "require an independent qualification commit pin"),
    (True, "a" * 12, "full lowercase Git SHA"),
])
def test_gpu_components_require_a_full_independent_qualification_commit(
    evidence: _AdmissionFixture, tmp_path: Path, offer: bool, commit: str | None, message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        admission.evaluate_policy_release_admission(
            **evidence.inputs, gpu_components_root=tmp_path / "gpu" if offer else None,
            gpu_components_manifest_sha256="a" * 64 if offer else None, gpu_qualification_commit=commit,
        )
    assert not evidence.cpu_calls


def test_process_records_require_current_worker_source_authority(
    evidence: _AdmissionFixture, tmp_path: Path,
) -> None:
    process_args: dict[str, Any] = {"gpu_process_root": tmp_path / "process", "gpu_process_manifest_sha256": "a" * 64}
    with pytest.raises(ValueError, match="process records require GPU components"):
        admission.evaluate_policy_release_admission(**evidence.inputs, **process_args)
    with pytest.raises(ValueError, match="GPU worker source is absent"):
        admission.evaluate_policy_release_admission(
            **evidence.inputs, **process_args, gpu_components_root=tmp_path / "gpu", gpu_components_manifest_sha256="b" * 64,
            gpu_qualification_commit=_GPU_COMMIT,
        )
    assert not evidence.cpu_calls


def test_admission_binds_process_records_to_source_and_existing_budget_receipts(
    evidence: _AdmissionFixture, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    components_root = tmp_path / "gpu"
    process_root = tmp_path / "process"
    worker_sha = "e" * 64
    evidence.metadata["project_files"][WORKER_SOURCE_PATH] = worker_sha
    records = {"verification_digest": "d" * 64, "recorded_process_isolation_consistent": True,
               "worker_count": 8, "occupancy": {"remaining_ns": None, "gpu_authorized": False}}

    def verify(root: Path, **kwargs: Any) -> dict[str, Any]:
        assert root.name == components_root.name
        assert kwargs["process_evidence"] == PolicyGpuProcessEvidence(
            process_root, "a" * 64, worker_sha, evidence.inputs["occupancy_ledger"],
            evidence.inputs["occupancy_receipts"], evidence.inputs["expected_ledger_sha256"],
        )
        return {"scope": "gpu-release-components-only", "verification_digest": "b" * 64,
                "components_result": "pass", "hard_gate_result": "incomplete", "sequence_compatibility": "pass",
                "legacy_elementwise_compatibility": "fail", "benchmark_report_digests": {}, "remaining_gpu_gates": [],
                "git_commit": _GPU_COMMIT, "git_commit_binding": "external_pin",
                "process_records": records}

    monkeypatch.setattr(admission, "verify_policy_gpu_components", verify)
    result = admission.evaluate_policy_release_admission(
        **evidence.inputs, gpu_components_root=components_root, gpu_components_manifest_sha256="c" * 64,
        gpu_qualification_commit=_GPU_COMMIT,
        gpu_process_root=process_root, gpu_process_manifest_sha256="a" * 64,
    )
    _assert_no_go(result)
    assert result["gpu_components"]["process_records"] == records


def _builder() -> ModuleType:
    spec = importlib.util.spec_from_file_location("v02_build_admission_unit", _ROOT / "scripts/build_v02_release.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _admission_cli_args(inputs: dict[str, Any]) -> list[str]:
    args = ["policy-admission"]
    for key, value in inputs.items():
        name = "ledger-sha256" if key == "expected_ledger_sha256" else key.replace("_", "-")
        args.extend((f"--{name}", str(value)))
    return args


def test_builder_dispatches_explicit_policy_admission_and_returns_no_go_json(
    evidence: _AdmissionFixture, capsys: pytest.CaptureFixture[str],
) -> None:
    builder = _builder()
    args = _admission_cli_args(evidence.inputs)
    assert builder.main(args) == 2
    captured = capsys.readouterr()
    assert not captured.err
    _assert_no_go(json.loads(captured.out))
    args[args.index("--ledger-sha256") + 1] = "0" * 64
    assert builder.main(args) == 1
    captured = capsys.readouterr()
    assert not captured.out
    assert json.loads(captured.err)["status"] == "invalid_input"
    args[args.index("--ledger-sha256") + 1] = evidence.inputs["expected_ledger_sha256"]
    args.extend(("--gpu-qualification-commit", _GPU_COMMIT))
    assert builder.main(args) == 1
    captured = capsys.readouterr()
    assert "independent qualification commit pin" in json.loads(captured.err)["error"]


def test_builder_dispatches_expanded_cpu_components_and_refuses_mixed_flags(
    cpu_stage: _CpuStage, capsys: pytest.CaptureFixture[str],
) -> None:
    builder = _builder()
    args = _admission_cli_args(cpu_stage.inputs)
    assert builder.main(args) == 2
    captured = capsys.readouterr()
    assert not captured.err
    result = json.loads(captured.out)
    _assert_no_go(result)
    assert result["cpu_prerequisites"]["expanded_components"]["verification_digest"] == "b" * 64

    assert builder.main([*args, "--rollback", str(cpu_stage.roots[2])]) == 1
    captured = capsys.readouterr()
    assert not captured.out
    assert "one expanded CPU components root or all three individual" in json.loads(captured.err)["error"]


@dataclass(frozen=True)
class _CpuTransport:
    inputs: dict[str, Any]
    archive: Path
    scratch: Path


@pytest.fixture
def cpu_transport(cpu_stage: _CpuStage, tmp_path: Path) -> _CpuTransport:
    archive, scratch = tmp_path / "packed", tmp_path / "scratch"
    scratch.mkdir()
    limits = TransportLimits(65536, 65536)
    manifest_pin = pack_transport(cpu_stage.root, archive, limits=limits)
    inputs = {key: value for key, value in cpu_stage.inputs.items() if key != "cpu_components_root"}
    inputs.update(cpu_transport=archive, cpu_transport_manifest_sha256=manifest_pin,
                  max_expanded_bytes=limits.max_expanded_bytes, max_packed_bytes=limits.max_packed_bytes,
                  scratch_parent=scratch)
    return _CpuTransport(inputs, archive, scratch)


@pytest.mark.parametrize("reader_error", [False, True])
def test_builder_reads_pinned_cpu_transport_and_reclaims_scratch(
    evidence: _AdmissionFixture, cpu_stage: _CpuStage, cpu_transport: _CpuTransport, reader_error: bool,
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    builder = _builder()
    assert builder.main(_admission_cli_args(cpu_stage.inputs)) == 2
    expanded = capsys.readouterr()
    assert not expanded.err
    _assert_no_go(json.loads(expanded.out))
    seen: list[Path] = []

    def resolve(root: Path) -> tuple[Path, Path, Path]:
        assert root.parent.parent.samefile(cpu_transport.scratch)
        roots = (root / "windows", root / "linux", root / "rollback")
        for original, restored, header in zip(
            cpu_stage.roots, roots, ("profile-result.json", "profile-result.json", "rollback-report.json"), strict=True,
        ):
            assert (restored / header).read_bytes() == (original / header).read_bytes()
        return roots

    def verify(root: Path, *, expected_source_identity: dict[str, str]) -> dict[str, Any]:
        assert root.is_dir()
        assert expected_source_identity == evidence.metadata["source_identity"]
        seen.append(root)
        if reader_error:
            raise ValueError("reader rejected restored CPU evidence")
        return cpu_stage.report

    monkeypatch.setattr(admission, "_cpu_release_component_roots", resolve)
    monkeypatch.setattr(admission, "verify_policy_cpu_release_components", verify)
    assert builder.main(_admission_cli_args(cpu_transport.inputs)) == (1 if reader_error else 2)
    packed = capsys.readouterr()
    if reader_error:
        assert not packed.out
        error = json.loads(packed.err)
        assert error["status"] == "invalid_input"
        assert "reader rejected restored CPU evidence" in error["error"]
    else:
        assert packed == expanded
    assert len(seen) == 1 and not seen[0].exists()
    assert not list(cpu_transport.scratch.iterdir())
    assert cpu_transport.archive.is_dir()


@pytest.mark.parametrize(("key", "value"), [
    ("cpu_transport", None),
    ("cpu_transport_manifest_sha256", None),
    ("max_expanded_bytes", None),
    ("max_packed_bytes", None),
    ("scratch_parent", None),
    ("cpu_transport_manifest_sha256", "0" * 64),
    ("max_expanded_bytes", 1),
    ("max_packed_bytes", 1),
    ("cpu_components_root", "mixed"),
    ("rollback", "mixed"),
])
def test_builder_rejects_invalid_cpu_transport_inputs_before_admission(
    cpu_transport: _CpuTransport, key: str, value: object, capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = {**cpu_transport.inputs, key: value}
    if value is None:
        del inputs[key]

    def unexpected(**kwargs: Any) -> dict[str, Any]:
        pytest.fail(f"invalid transport reached admission: {kwargs}")

    monkeypatch.setattr(admission, "evaluate_policy_release_admission", unexpected)
    assert _builder().main(_admission_cli_args(inputs)) == 1
    captured = capsys.readouterr()
    assert not captured.out
    assert json.loads(captured.err)["status"] == "invalid_input"
    assert not list(cpu_transport.scratch.iterdir())
