"""Unit tests for joins of already verified CPU evidence, not synthetic releases."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from illm.canonical import sha256_json
from illm.policy_cpu_numerical_contract import NumericalEvidenceError
from illm import stateful_policy_cpu_preflight as preflight
from illm.stateful_policy_gate_contract import (
    APPROVAL_SHA256, INPUT_MANIFEST_DIGEST, POLICY_PROFILE_RUNTIME_IDS, PROTOCOL_SHA256, REQUIRED_RESULT_AXES,
)


IDENTITY = {"project_root_digest": "1" * 64, "bootstrap_digest": "2" * 64, "base_lock_digest": "3" * 64}


@pytest.fixture
def joins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    paths = [tmp_path / name for name in ("win", "linux", "rollback")]
    profiles = [{
        "profile_id": profile_id, "source_identity": dict(IDENTITY), "protocol_sha256": PROTOCOL_SHA256,
        "approval_sha256": APPROVAL_SHA256, "input_manifest_digest": INPUT_MANIFEST_DIGEST,
        "scope": "cpu-profile-only", "evidence_mode": "formal", "result": "pass",
        "qualification_tier": "unqualified", "global_qualification_granted": False, "gpu_qualification_granted": False,
        "profile_digest": f"profile-{i}", "evidence_digest": f"evidence-{i}",
        "environment_manifest_digest": f"manifest-{i}", "execution_binding_digest": f"binding-{i}",
        "execution_binding": {"toolchain": {"environment_id": f"environment-{i}"}},
        "policy_registry_digest": "same-registry",
        "cpu_results": {axis: "pass" for axis in REQUIRED_RESULT_AXES},
        **{axis: "incomplete" for axis in REQUIRED_RESULT_AXES},
    } for i, profile_id in enumerate(preflight.CPU_PROFILE_ORDER)]
    rollback = {
        "source_identity": dict(IDENTITY), "protocol_sha256": PROTOCOL_SHA256,
        "current_toolchain_manifest_digest": "manifest-0", "current_environment_id": "environment-0",
        "execution_binding_digest": "binding-0", "evidence_mode": "release", "status": "pass",
        "qualification_status": "unqualified", "global_qualification_granted": False, "gpu_qualification_granted": False,
        "report_digest": "rollback", "captures": {"candidate_c": {"manifest_digest": "its-own-candidate-c"}},
        "old_runtime_identity": {"tag": "v0.1.0"},
    }

    def read_profile(path: Path, *, expected_source_identity: dict[str, str]) -> tuple[dict[str, Any], dict[str, Any]]:
        assert expected_source_identity == IDENTITY
        index = paths.index(path)
        assert index in (0, 1)
        return profiles[index], {"runtime_profile_id": POLICY_PROFILE_RUNTIME_IDS[preflight.CPU_PROFILE_ORDER[index]]}

    def read_rollback(path: Path) -> dict[str, Any]:
        assert path == paths[2]
        return rollback

    monkeypatch.setattr(preflight, "verify_policy_stateful_profile_evidence", read_profile)
    monkeypatch.setattr(preflight, "verify_stateful_policy_rollback", read_rollback)
    return {"windows_profile": paths[0], "linux_profile": paths[1], "rollback": paths[2],
            "expected_source_identity": IDENTITY}, profiles, rollback


def test_cpu_prerequisites_keep_global_axes_incomplete_and_do_not_create_release(
    joins: tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]],
) -> None:
    kwargs, _, _ = joins
    result = preflight.verify_policy_cpu_prerequisites(**kwargs)
    assert result["status"] == "pass" and result["scope"] == "cpu-prerequisites-only"
    assert result["evidence_stage"] == "DEVELOPMENT_ONLY" and result["qualification_tier"] == "unqualified"
    assert all(result[axis] == "incomplete" for axis in REQUIRED_RESULT_AXES)
    assert result["gpu_qualification_granted"] is result["global_qualification_granted"] is False
    assert result["release_candidate_created"] is False
    assert "release_artifacts" not in result
    assert result["rollback"]["candidate_capture_manifest_digest"] == "its-own-candidate-c"
    assert result["report_digest"] == sha256_json({key: value for key, value in result.items() if key != "report_digest"})
    assert not any(kwargs[key].exists() for key in ("windows_profile", "linux_profile", "rollback"))


def test_release_artifacts_use_verified_profile_indexes_and_rollback(
    joins: tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    from illm import stateful_policy_cpu_release_artifacts as artifacts

    kwargs, profiles, rollback = joins
    projected = {"scope": "cpu-release-artifacts-only", "artifacts_digest": "a" * 64}

    def derive(
        evidence: dict[str, Any], *, rollback_root: Path, rollback_report: Mapping[str, Any],
    ) -> dict[str, Any]:
        assert rollback_root == kwargs["rollback"]
        assert rollback_report is rollback
        assert evidence == {
            profile_id: (kwargs[role], profile, {"runtime_profile_id": POLICY_PROFILE_RUNTIME_IDS[profile_id]})
            for profile_id, role, profile in zip(
                preflight.CPU_PROFILE_ORDER, ("windows_profile", "linux_profile"), profiles, strict=True,
            )
        }
        return projected

    monkeypatch.setattr(artifacts, "_derive_policy_cpu_release_artifacts", derive)
    default = preflight.verify_policy_cpu_prerequisites(**kwargs)
    checked = preflight.verify_policy_cpu_prerequisites(**kwargs, include_release_artifacts=True)
    assert checked["release_artifacts"] == projected
    assert checked["report_digest"] == sha256_json({key: value for key, value in checked.items() if key != "report_digest"})
    assert {key: value for key, value in checked.items() if key not in {"release_artifacts", "report_digest"}} == {
        key: value for key, value in default.items() if key != "report_digest"
    }
    assert checked["release_candidate_created"] is checked["global_qualification_granted"] is False


@pytest.mark.parametrize("field,value,reason", [
    ("profile_id", "state-machine-cpu-v1", "placement"),
    ("source_identity", {}, "authority"),
    ("environment_manifest_digest", "manifest-0", "separate fresh environment"),
    ("execution_binding", {"toolchain": {"environment_id": "environment-0"}}, "separate fresh environment"),
    ("hard_gate_result", "pass", "global evidence boundary"),
    ("cpu_results", {axis: "incomplete" for axis in REQUIRED_RESULT_AXES}, "global evidence boundary"),
    ("policy_registry_digest", "other-registry", "registries differ"),
])
def test_rejects_nonmatching_or_overclaimed_cpu_facts(
    joins: tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]], field: str, value: Any, reason: str,
) -> None:
    kwargs, profiles, _ = joins
    profiles[1][field] = value
    with pytest.raises(NumericalEvidenceError, match=reason):
        preflight.verify_policy_cpu_prerequisites(**kwargs)


@pytest.mark.parametrize("field", ["source_identity", "current_toolchain_manifest_digest", "current_environment_id",
                                   "execution_binding_digest", "qualification_status"])
def test_rejects_rollback_from_other_source_or_environment(
    joins: tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]], field: str,
) -> None:
    kwargs, _, rollback = joins
    rollback[field] = "not-a-matching-fact"
    with pytest.raises(NumericalEvidenceError, match="rollback"):
        preflight.verify_policy_cpu_prerequisites(**kwargs)


def test_actual_incomplete_input_is_not_accepted(tmp_path: Path) -> None:
    win = tmp_path / "win"
    win.mkdir()
    (win / "INCOMPLETE").write_bytes(b"incomplete\n")
    with pytest.raises(NumericalEvidenceError, match="profile is incomplete"):
        preflight.verify_policy_cpu_prerequisites(windows_profile=win, linux_profile=tmp_path / "linux",
                                                 rollback=tmp_path / "rollback", expected_source_identity=IDENTITY)


def test_component_roots_must_not_overlap(tmp_path: Path) -> None:
    with pytest.raises(NumericalEvidenceError, match="separate"):
        preflight.verify_policy_cpu_prerequisites(windows_profile=tmp_path / "win", linux_profile=tmp_path / "win/nested",
                                                 rollback=tmp_path / "rollback", expected_source_identity=IDENTITY)
