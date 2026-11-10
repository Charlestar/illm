"""Transport checks for extracting release references from verified CPU facts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from illm.canonical import canonical_json_bytes, sha256_bytes, sha256_json
from illm.policy_cpu_numerical_contract import NumericalEvidenceError, TINY_SPEC_ID, TINY_WEIGHTS_DIGEST
from illm.stateful_policy_cpu_release_artifacts import _derive_policy_cpu_release_artifacts
from illm.stateful_policy_gate_contract import (
    CAPTURE_CAPABILITIES,
    CAPTURE_EVENT_CATALOG,
    CAPTURE_EVENT_ENVELOPE_VERSION,
    CAPTURE_MANIFEST_SCHEMA_VERSION,
    POLICY_PROFILE_RUNTIME_IDS,
    PROTOCOL_SHA256,
    REQUIRED_POLICY_CAPTURE_IDS,
)
from illm.stateful_release import PRIMARY


_CLEANROOM = "clean-room-release-v1"
_SOURCE = {field: sha256_bytes(field.encode()) for field in ("project_root_digest", "bootstrap_digest", "base_lock_digest")}
_ROLLBACK = sha256_bytes(b"verified rollback")
_SUCCESS = "exercise/captures/success"
_ROLLBACK_CAPTURE = "captures/candidate-c"
_PROFILE_DIGESTS = ("profile_digest", "evidence_digest", "environment_manifest_digest", "execution_binding_digest")
_Profiles = dict[str, tuple[Path, dict[str, Any], dict[str, Any]]]
_VerifiedProfiles = tuple[_Profiles, dict[str, dict[str, Any]]]
_VerifiedRollback = tuple[Path, dict[str, Any], dict[str, Any]]


def _write(root: Path, relative: str, raw: bytes) -> str:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return sha256_bytes(raw)


def _manifest_bytes(manifest: dict[str, Any]) -> bytes:
    manifest["manifest_digest"] = sha256_json({key: value for key, value in manifest.items() if key != "manifest_digest"})
    return canonical_json_bytes(manifest) + b"\n"


@pytest.fixture
def verified_profiles(tmp_path: Path) -> _VerifiedProfiles:
    # This fixture stands at the output of the complete CPU profile verifier.
    # It exercises the bounded byte re-read and pin join, not event replay.
    profiles: _Profiles = {}
    manifests: dict[str, dict[str, Any]] = {}
    for profile_id in (PRIMARY, _CLEANROOM):
        root = tmp_path / profile_id
        profile: dict[str, Any] = {
            "profile_id": profile_id,
            "source_identity": dict(_SOURCE),
            "components": {"learning": sha256_bytes((profile_id + " learning").encode())},
            **{field: sha256_bytes((profile_id + field).encode()) for field in _PROFILE_DIGESTS},
        }
        files = {
            "policy-cpu/junit.xml": _write(
                root,
                "policy-cpu/junit.xml",
                ('<testsuite tests="1" failures="0" errors="0" skipped="0">'
                 f'<testcase name="{profile_id}"/></testsuite>').encode(),
            ),
            "policy-cpu/quality.json": _write(
                root, "policy-cpu/quality.json", canonical_json_bytes({"status": "pass", "profile": profile_id}) + b"\n",
            ),
        }
        if profile_id == PRIMARY:
            for capture_id in REQUIRED_POLICY_CAPTURE_IDS:
                prefix = f"exercise/captures/{capture_id}"
                events_path = prefix + "/events.jsonl"
                files[events_path] = _write(root, events_path, canonical_json_bytes({"capture_id": capture_id}) + b"\n")
                manifest: dict[str, Any] = {
                    "schema_version": CAPTURE_MANIFEST_SCHEMA_VERSION,
                    "request_id": "policy-capture-" + capture_id,
                    "finalized": True,
                    "replayable": True,
                    "non_replayable_reasons": [],
                    "critical_event_drop_count": 0,
                    "event_catalog": CAPTURE_EVENT_CATALOG,
                    "event_envelope_version": CAPTURE_EVENT_ENVELOPE_VERSION,
                    "capabilities": list(CAPTURE_CAPABILITIES),
                    "protocol_sha256": PROTOCOL_SHA256,
                    "execution_binding_digest": profile["execution_binding_digest"],
                    "identity": {"model_spec_id": TINY_SPEC_ID, "weights_digest": TINY_WEIGHTS_DIGEST},
                    "memory_plan_digest": sha256_bytes((capture_id + " plan").encode()),
                    "sampling_spec_digest": sha256_bytes((capture_id + " sampling").encode()),
                    "files": {"events.jsonl": files[events_path]},
                }
                manifest_path = prefix + "/capture-manifest.json"
                files[manifest_path] = _write(root, manifest_path, _manifest_bytes(manifest))
                manifests[capture_id] = manifest
        profiles[profile_id] = (root, profile, {"runtime_profile_id": POLICY_PROFILE_RUNTIME_IDS[profile_id], "files": files})
    return profiles, manifests


@pytest.fixture
def verified_rollback(tmp_path: Path, verified_profiles: _VerifiedProfiles) -> _VerifiedRollback:
    root = tmp_path / "rollback"
    profiles, manifests = verified_profiles
    events_path = f"{_ROLLBACK_CAPTURE}/events.jsonl"
    files = {events_path: _write(root, events_path, b'{"capture_id":"rollback-v2-candidate-c"}\n')}
    manifest = {
        **manifests["success"],
        "request_id": "rollback-v2-candidate-c",
        "files": {"events.jsonl": files[events_path]},
    }
    manifest_path = f"{_ROLLBACK_CAPTURE}/capture-manifest.json"
    files[manifest_path] = _write(root, manifest_path, _manifest_bytes(manifest))
    report = {
        "report_digest": _ROLLBACK,
        "source_identity": dict(_SOURCE),
        "execution_binding_digest": profiles[PRIMARY][1]["execution_binding_digest"],
        "files": files,
        "captures": {"candidate_c": {
            "relative_path": _ROLLBACK_CAPTURE,
            "schema_version": CAPTURE_MANIFEST_SCHEMA_VERSION,
            "manifest_digest": manifest["manifest_digest"],
            "memory_plan_digest": manifest["memory_plan_digest"],
        }},
    }
    return root, report, manifest


def _derive(profiles: _Profiles, verified_rollback: _VerifiedRollback) -> dict[str, Any]:
    root, report, _ = verified_rollback
    return _derive_policy_cpu_release_artifacts(profiles, rollback_root=root, rollback_report=report)


def test_extracts_bound_cpu_release_references(
    verified_profiles: _VerifiedProfiles, verified_rollback: _VerifiedRollback,
) -> None:
    profiles, manifests = verified_profiles
    result = _derive(profiles, verified_rollback)
    _, _, primary = verified_rollback
    assert set(result) == {
        "schema_version", "report_kind", "scope", "source_identity", "qualification_profiles", "capture_manifests",
        "capture_manifest_digest", "primary_capture_identity", "test_artifacts", "rollback_report_digest",
        "learning_digest", "artifacts_digest",
    }
    assert result["schema_version"] == 2
    assert result["report_kind"] == "illm-v02-policy-cpu-release-artifacts-v2"
    assert result["scope"] == "cpu-release-artifacts-only"
    assert result["source_identity"] == _SOURCE
    assert result["qualification_profiles"] == [
        {"profile_id": profile_id, "runtime_profile_id": POLICY_PROFILE_RUNTIME_IDS[profile_id],
         **{field: profiles[profile_id][1][field] for field in _PROFILE_DIGESTS}}
        for profile_id in sorted(profiles)
    ]
    assert result["capture_manifests"] == {name: manifest["manifest_digest"] for name, manifest in manifests.items()}
    assert result["capture_manifest_digest"] == primary["manifest_digest"]
    assert result["capture_manifest_digest"] != result["capture_manifests"]["success"]
    assert result["primary_capture_identity"] == {
        **primary["identity"],
        **{field: primary[field] for field in ("memory_plan_digest", "sampling_spec_digest", "event_catalog",
                                              "event_envelope_version", "capabilities")},
        "event_stream_sha256": primary["files"]["events.jsonl"],
    }
    assert result["primary_capture_identity"]["event_stream_sha256"] != manifests["success"]["files"]["events.jsonl"]
    assert result["test_artifacts"] == {
        profile_id: {"junit_sha256": index["files"]["policy-cpu/junit.xml"],
                     "quality_sha256": index["files"]["policy-cpu/quality.json"]}
        for profile_id, (_, _, index) in profiles.items()
    }
    assert result["rollback_report_digest"] == _ROLLBACK
    assert result["learning_digest"] == profiles[PRIMARY][1]["components"]["learning"]
    assert result["artifacts_digest"] == sha256_json({key: value for key, value in result.items() if key != "artifacts_digest"})
    assert result == _derive(dict(reversed(profiles.items())), verified_rollback)


@pytest.mark.parametrize("profile_id,relative", [
    (PRIMARY, _SUCCESS + "/events.jsonl"),
    (PRIMARY, "policy-cpu/junit.xml"),
    (_CLEANROOM, "policy-cpu/quality.json"),
])
def test_rejects_file_substitution_after_profile_verification(
    verified_profiles: _VerifiedProfiles, verified_rollback: _VerifiedRollback, profile_id: str, relative: str,
) -> None:
    profiles, _ = verified_profiles
    path = profiles[profile_id][0] / relative
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(NumericalEvidenceError, match="bytes differ from the verified index"):
        _derive(profiles, verified_rollback)


def test_rejects_resealed_manifest_without_matching_verified_pin(
    verified_profiles: _VerifiedProfiles, verified_rollback: _VerifiedRollback,
) -> None:
    profiles, manifests = verified_profiles
    root, _, _ = profiles[PRIMARY]
    manifest = manifests["success"]
    manifest["memory_plan_digest"] = sha256_bytes(b"unverified memory plan")
    _write(root, _SUCCESS + "/capture-manifest.json", _manifest_bytes(manifest))
    with pytest.raises(NumericalEvidenceError, match="bytes differ from the verified index"):
        _derive(profiles, verified_rollback)


@pytest.mark.parametrize(("field", "reason"), [
    ("execution_binding_digest", "complete, source-bound R0 contract"),
    ("files", "event, MemoryPlan or sampling digest differs"),
])
def test_rejects_pinned_capture_with_inconsistent_profile_facts(
    verified_profiles: _VerifiedProfiles, verified_rollback: _VerifiedRollback, field: str, reason: str,
) -> None:
    profiles, manifests = verified_profiles
    root, _, index = profiles[PRIMARY]
    manifest = manifests["success"]
    digest = sha256_bytes(b"unbound value")
    manifest[field] = {"events.jsonl": digest} if field == "files" else digest
    relative = _SUCCESS + "/capture-manifest.json"
    index["files"][relative] = _write(root, relative, _manifest_bytes(manifest))
    with pytest.raises(NumericalEvidenceError, match=reason):
        _derive(profiles, verified_rollback)


@pytest.mark.parametrize("filename", ["capture-manifest.json", "events.jsonl"])
def test_rejects_rollback_capture_byte_substitution(
    verified_profiles: _VerifiedProfiles, verified_rollback: _VerifiedRollback, filename: str,
) -> None:
    profiles, _ = verified_profiles
    root, _, _ = verified_rollback
    path = root / _ROLLBACK_CAPTURE / filename
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(NumericalEvidenceError, match="bytes differ from the verified index"):
        _derive(profiles, verified_rollback)


@pytest.mark.parametrize(("field", "value"), [
    ("relative_path", _SUCCESS),
    ("schema_version", 2),
    ("manifest_digest", sha256_bytes(b"another capture")),
    ("memory_plan_digest", sha256_bytes(b"another memory plan")),
])
def test_rejects_inconsistent_rollback_capture_receipt(
    verified_profiles: _VerifiedProfiles, verified_rollback: _VerifiedRollback, field: str, value: object,
) -> None:
    profiles, _ = verified_profiles
    _, report, _ = verified_rollback
    report["captures"]["candidate_c"][field] = value
    with pytest.raises(NumericalEvidenceError, match="rollback"):
        _derive(profiles, verified_rollback)


def test_rejects_rollback_capture_with_different_profile_execution_binding(
    verified_profiles: _VerifiedProfiles, verified_rollback: _VerifiedRollback,
) -> None:
    profiles, _ = verified_profiles
    root, report, manifest = verified_rollback
    manifest["execution_binding_digest"] = sha256_bytes(b"another execution binding")
    relative = f"{_ROLLBACK_CAPTURE}/capture-manifest.json"
    report["files"][relative] = _write(root, relative, _manifest_bytes(manifest))
    report["captures"]["candidate_c"]["manifest_digest"] = manifest["manifest_digest"]
    with pytest.raises(NumericalEvidenceError, match="complete, source-bound R0 contract"):
        _derive(profiles, verified_rollback)
