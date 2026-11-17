"""Exercise CPU release packing and expanded readback with synthetic evidence."""

from __future__ import annotations

import json
import runpy
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

import illm.stateful_policy_cpu_release_transport as transport
from illm.canonical import canonical_json_bytes, sha256_bytes, sha256_json
from illm.domain.errors import EXIT_CODE, ErrorCode
from illm.policy_cpu_numerical_contract import NumericalEvidenceError
from illm.reference_qualification import _fs
from illm.release_transport import TransportLimits, restore_transport
from illm.stateful_policy_gate_contract import REQUIRED_POLICY_CAPTURE_IDS
from illm.stateful_release import PRIMARY
from illm.streaming_learning import LEARNING_FILES


_ROOT = Path(__file__).resolve().parents[2]
_CLEANROOM = "clean-room-release-v1"
_SOURCE = {field: sha256_json(field) for field in ("project_root_digest", "bootstrap_digest", "base_lock_digest")}
_LIMITS = TransportLimits(64 * 1024, 64 * 1024)
_CAPTURE_FILES = ("capture-manifest.json", "checksums.json", "events.jsonl")
_Profile = tuple[Path, dict[str, Any], dict[str, Any]]


def _json(value: object) -> bytes:
    return canonical_json_bytes(value) + b"\n"


def _write_members(root: Path, members: Mapping[str, bytes]) -> None:
    for name, raw in members.items():
        path = _fs(root / name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)


def _pins(members: Mapping[str, bytes]) -> dict[str, str]:
    return {name: sha256_bytes(raw) for name, raw in members.items()}


@dataclass(frozen=True)
class _Components:
    root: Path
    windows: Path
    linux: Path
    rollback: Path
    profile_roots: dict[str, str]
    capture_roots: dict[str, str]
    members: dict[str, bytes]
    prerequisites: dict[str, Any]

    def pack(self, output: Path, *, source: Mapping[str, str] = _SOURCE) -> dict[str, Any]:
        return transport.pack_policy_cpu_release_components(
            windows_profile=self.windows, linux_profile=self.linux, rollback=self.rollback,
            output=output, expected_source_identity=source, limits=_LIMITS,
        )


@pytest.fixture
def components(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> _Components:
    # Keep the outer path short enough for Windows pytest cleanup. The restored
    # release layout includes a 64-character evidence digest directory.
    fixture_root = tmp_path_factory.mktemp("ct")
    windows, linux, rollback = (fixture_root / name for name in ("win", "linux", "rollback"))
    profiles: dict[str, _Profile] = {}
    members: dict[str, bytes] = {}
    profile_roots: dict[str, str] = {}
    capture_roots = {name: f"capture/{name}" for name in (*REQUIRED_POLICY_CAPTURE_IDS, "incomplete-exporter")}

    def add_members(prefix: str, files: Mapping[str, bytes]) -> None:
        members.update({f"{prefix}/{name}": raw for name, raw in files.items()})

    for profile_id, root in ((PRIMARY, windows), (_CLEANROOM, linux)):
        files = {"policy-cpu/junit.xml": f"<fixture name='{profile_id}'/>\n".encode()}
        if profile_id == PRIMARY:
            for name, destination in capture_roots.items():
                incomplete = name == "incomplete-exporter"
                source = "required-write-failure" if incomplete else name
                marker = "INCOMPLETE" if incomplete else "COMPLETE"
                capture = {item: f"{source}: {item}\n".encode() for item in (*_CAPTURE_FILES, marker)}
                files.update({f"exercise/captures/{source}/{item}": raw for item, raw in capture.items()})
                add_members(destination, capture)
            learning = {name: f"synthetic learning {name}\n".encode() for name in LEARNING_FILES}
            files.update({f"learning/{name}": raw for name, raw in learning.items()})
            add_members("screenshots", learning)

        profile = {"profile_id": profile_id, "evidence_digest": sha256_json([profile_id, "files"])}
        profile["profile_digest"] = sha256_json(profile)
        index = {"files": _pins(files)}
        files.update({"profile-result.json": _json(profile), "evidence-index.json": _json(index),
                      "COMPLETE": (profile["profile_digest"] + "\n").encode("ascii")})
        files["SHA256SUMS.json"] = _json(_pins(files))
        _write_members(root, files)
        profiles[profile_id] = (root, profile, index)
        prefix = f"qualification/profiles/{profile_id}/evidence/{profile['evidence_digest']}"
        profile_roots[profile_id] = prefix
        add_members(prefix, files)

    rollback_files = {"captures/candidate-c/events.jsonl": b'{"capture":"synthetic-rollback-primary"}\n'}
    rollback_report: dict[str, Any] = {"files": _pins(rollback_files)}
    report_digest = sha256_json(rollback_report)
    rollback_report["report_digest"] = report_digest
    rollback_files["rollback-report.json"] = _json(rollback_report)
    rollback_files["checksums.json"] = _json(_pins(rollback_files))
    rollback_files["COMPLETE"] = (report_digest + "\n").encode("ascii")
    _write_members(rollback, {**rollback_files, "local-only/cache.txt": b"excluded\n"})
    add_members("rollback", rollback_files)

    prerequisites: dict[str, Any] = {
        "source_identity": dict(_SOURCE),
        "release_artifacts": {"rollback_report_digest": report_digest},
    }
    prerequisites["report_digest"] = sha256_json(prerequisites)

    def verify_prerequisites(
        *, windows_profile: Path, linux_profile: Path, rollback: Path,
        expected_source_identity: Mapping[str, str], include_release_artifacts: bool,
    ) -> tuple[dict[str, Any], dict[str, _Profile], tuple[Path, dict[str, Any]]]:
        if expected_source_identity != _SOURCE:
            raise NumericalEvidenceError("fixture source differs from verified profiles")
        assert (windows_profile, linux_profile, rollback) == (windows, linux, fixture_root / "rollback")
        assert include_release_artifacts is True
        return prerequisites, profiles, (rollback, rollback_report)

    monkeypatch.setattr(transport, "_verify_policy_cpu_prerequisites", verify_prerequisites)
    return _Components(fixture_root, windows, linux, rollback, profile_roots, capture_roots, members, prerequisites)


def test_pack_and_restore_exact_cpu_release_members(components: _Components) -> None:
    archive, restored = components.root / "p", components.root / "o"
    report = components.pack(archive)
    raw = (archive / "manifest.json").read_bytes()
    members = json.loads(raw)["files"]
    assert report["transport_manifest_sha256"] == sha256_bytes(raw)
    assert report["report_digest"] == sha256_json({key: value for key, value in report.items() if key != "report_digest"})
    assert report["scope"] == "cpu-release-components-only"
    assert report["source_identity"] == _SOURCE
    assert report["profile_roots"] == components.profile_roots
    assert report["capture_roots"] == components.capture_roots
    assert report["rollback_root"] == "rollback" and report["learning_root"] == "screenshots"
    assert report["cpu_prerequisites_report_digest"] == components.prerequisites["report_digest"]
    assert report["release_artifacts"] == components.prerequisites["release_artifacts"]
    assert not any(report[key] for key in (
        "release_candidate_created", "gpu_qualification_granted", "global_qualification_granted",
    ))
    assert report["member_count"] == len(members) == len(components.members)
    assert [member["path"] for member in members] == sorted(components.members)
    for member in members:
        expected = components.members[member["path"]]
        assert member["decoded"] == {"size": len(expected), "sha256": sha256_bytes(expected)}

    restore_transport(archive, restored, manifest_sha256=report["transport_manifest_sha256"], limits=_LIMITS)
    root = _fs(restored)
    restored_files = {path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    assert restored_files == components.members
    assert (root / "capture/incomplete-exporter/INCOMPLETE").is_file()
    assert not (root / "capture/incomplete-exporter/COMPLETE").exists()
    assert not (root / "rollback/local-only").exists()
    assert not (root / "manifest.json").exists() and not (root / "COMPLETE").exists()
    assert (components.rollback / "local-only/cache.txt").read_bytes() == b"excluded\n"
    assert components.pack(components.root / "a")["transport_manifest_sha256"] == report["transport_manifest_sha256"]


@pytest.fixture
def restored_components(
    components: _Components, monkeypatch: pytest.MonkeyPatch,
) -> tuple[_Components, Path]:
    archive, restored = components.root / "p", components.root / "o"
    packed = components.pack(archive)
    restore_transport(archive, restored, manifest_sha256=packed["transport_manifest_sha256"], limits=_LIMITS)
    original_verify = getattr(transport, "_verify_policy_cpu_prerequisites")

    def verify_restored_prerequisites(
        *, windows_profile: Path, linux_profile: Path, rollback: Path,
        expected_source_identity: Mapping[str, str], include_release_artifacts: bool,
    ) -> tuple[dict[str, Any], dict[str, _Profile], tuple[Path, dict[str, Any]]]:
        prerequisites, original_profiles, (_, rollback_report) = original_verify(
            windows_profile=components.windows, linux_profile=components.linux, rollback=components.rollback,
            expected_source_identity=expected_source_identity, include_release_artifacts=include_release_artifacts,
        )
        profiles: dict[str, _Profile] = {}
        for role, path in ((PRIMARY, windows_profile), (_CLEANROOM, linux_profile)):
            assert path.parent.samefile(_fs(restored / components.profile_roots[role]).parent)
            _, profile, index = original_profiles[role]
            profiles[role] = (path, profile, index)
        assert rollback.samefile(_fs(restored / "rollback"))
        return prerequisites, profiles, (rollback, rollback_report)

    monkeypatch.setattr(transport, "_verify_policy_cpu_prerequisites", verify_restored_prerequisites)
    return components, restored


def test_verifies_restored_cpu_release_members(restored_components: tuple[_Components, Path]) -> None:
    components, restored = restored_components
    report = transport.verify_policy_cpu_release_components(restored, expected_source_identity=_SOURCE)
    assert report["status"] == "pass"
    assert report["scope"] == "cpu-release-components-only"
    assert report["source_identity"] == _SOURCE
    assert report["profile_roots"] == components.profile_roots
    assert report["capture_roots"] == components.capture_roots
    assert report["rollback_root"] == "rollback" and report["learning_root"] == "screenshots"
    assert report["cpu_prerequisites"] == components.prerequisites
    assert report["member_count"] == len(components.members)
    assert not any(report[key] for key in (
        "release_candidate_created", "gpu_qualification_granted", "global_qualification_granted",
    ))
    assert report["verification_digest"] == sha256_json({
        name: value for name, value in report.items() if name != "verification_digest"
    })


@pytest.mark.parametrize("member", [
    "capture/success/events.jsonl",
    "capture/incomplete-exporter/INCOMPLETE",
    "screenshots/request-story.png",
])
def test_rejects_changed_alias_bytes(restored_components: tuple[_Components, Path], member: str) -> None:
    components, restored = restored_components
    path = _fs(restored / member)
    original = path.read_bytes()
    assert original == components.members[member]
    path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
    with pytest.raises(NumericalEvidenceError, match="alias"):
        transport.verify_policy_cpu_release_components(restored, expected_source_identity=_SOURCE)


@pytest.mark.parametrize("extra", ["COMPLETE", "rollback/local-only/cache.txt"])
def test_rejects_extra_expanded_member(restored_components: tuple[_Components, Path], extra: str) -> None:
    _, restored = restored_components
    _write_members(restored, {extra: b"unexpected\n"})
    with pytest.raises(NumericalEvidenceError):
        transport.verify_policy_cpu_release_components(restored, expected_source_identity=_SOURCE)


def test_rejects_missing_expanded_member(restored_components: tuple[_Components, Path]) -> None:
    _, restored = restored_components
    _fs(restored / "capture/success/events.jsonl").unlink()
    with pytest.raises(NumericalEvidenceError):
        transport.verify_policy_cpu_release_components(restored, expected_source_identity=_SOURCE)


def test_rejects_mislocated_profile(restored_components: tuple[_Components, Path]) -> None:
    components, restored = restored_components
    original = _fs(restored / components.profile_roots[PRIMARY])
    original.rename(original.with_name("a" * 64))
    with pytest.raises(NumericalEvidenceError, match="profile evidence directory differs from its digest"):
        transport.verify_policy_cpu_release_components(restored, expected_source_identity=_SOURCE)


def test_rejects_other_source_before_creating_archive(components: _Components) -> None:
    output = components.root / "p"
    with pytest.raises(NumericalEvidenceError, match="fixture source differs"):
        components.pack(output, source={**_SOURCE, "project_root_digest": "0" * 64})
    assert not output.exists()


@pytest.mark.parametrize("seal", ["profile-result.json", "evidence-index.json", "SHA256SUMS.json", "COMPLETE"])
def test_rejects_mutated_profile_seal_before_creating_archive(components: _Components, seal: str) -> None:
    (components.windows / seal).write_bytes(b"{}\n" if seal.endswith(".json") else b"0" * 64 + b"\n")
    output = components.root / "p"
    with pytest.raises(NumericalEvidenceError, match="changed after"):
        components.pack(output)
    assert not output.exists()


def test_cli_routes_cpu_pack_and_requires_explicit_limits(
    components: _Components, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    main = runpy.run_path(str(_ROOT / "scripts/build_v02_release.py"))["main"]
    output = components.root / "p"

    def source_identity(path: Path) -> dict[str, str]:
        assert path == _ROOT
        return dict(_SOURCE)

    monkeypatch.setattr(transport, "stateful_source_identity", source_identity)
    args = ["policy-pack-cpu", "--windows-profile", str(components.windows), "--linux-profile", str(components.linux),
            "--rollback", str(components.rollback), "--output", str(output)]
    for other_limit, missing in (("--max-expanded-bytes", "--max-packed-bytes"),
                                 ("--max-packed-bytes", "--max-expanded-bytes")):
        with pytest.raises(SystemExit) as error:
            main([*args, other_limit, "65536"])
        assert error.value.code == 2
        assert missing in capsys.readouterr().err
        assert not output.exists()

    assert main([*args, "--max-expanded-bytes", "1", "--max-packed-bytes", "65536"]) == EXIT_CODE[ErrorCode.INVALID_ARGUMENT]
    assert "expanded-byte limit" in capsys.readouterr().err
    assert not output.exists()
    assert main([*args, "--max-expanded-bytes", "65536", "--max-packed-bytes", "65536"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["transport_manifest_sha256"] == sha256_bytes((output / "manifest.json").read_bytes())
