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
from illm.stateful_policy_cpu_preflight import CPU_PROFILE_ORDER
from illm.stateful_policy_gpu_process_archive import WORKER_SOURCE_PATH, PolicyGpuProcessEvidence
from illm.stateful_policy_qualification import CONTRACT_REVISION, PROFILE_KIND, SCHEMA_VERSION
from illm.stateful_policy_rollback import REPORT_KIND as ROLLBACK_KIND, REPORT_SCHEMA_VERSION as ROLLBACK_SCHEMA_VERSION
from test_stateful_policy_budget_history import _archive, _unknown
from test_stateful_policy_release_documents import _DocumentsFixture, _ROLES, _seal_provenance, _write_json, documents


_ROOT = Path(__file__).resolve().parents[2]
_GPU_COMMIT = "a" * 40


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


def test_builder_dispatches_explicit_policy_admission_and_returns_no_go_json(
    evidence: _AdmissionFixture, capsys: pytest.CaptureFixture[str],
) -> None:
    builder = _builder()
    args = ["policy-admission"]
    for key, value in evidence.inputs.items():
        name = "ledger-sha256" if key == "expected_ledger_sha256" else key.replace("_", "-")
        args.extend((f"--{name}", str(value)))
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
