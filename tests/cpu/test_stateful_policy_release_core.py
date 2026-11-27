"""Verify scoped Schema 3 release members and refuse a full release verdict."""

from __future__ import annotations

import copy
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from illm import cli, stateful_policy_release_core as core
from illm.canonical import canonical_json_bytes, sha256_bytes, sha256_json
from illm.domain.errors import ErrorCode, IllmError
from illm.reference_qualification import _fs
from illm.release import verify_release_bundle
from illm.release_transport import _snapshot
from illm.stateful_policy_cpu_preflight import CPU_PROFILE_ORDER
from illm.stateful_policy_release_documents import verify_policy_release_documents
from illm.stateful_release import PRIMARY, _profile_root

from test_stateful_policy_budget_history import _archive, _receipt
from test_stateful_policy_release_documents import _DocumentsFixture, documents as documents
from test_stateful_policy_release_manifest import _header, _seal


_SYNTHETIC_UNCHECKED_MEMBER = "benchmark/no-kv-vs-contiguous.json"


@dataclass(slots=True)
class _CoreFixture:
    root: Path
    header: dict[str, Any]
    cpu_artifacts: dict[str, Any]
    cpu_pins: dict[str, str]
    receipt: Path

    @property
    def manifest(self) -> Path:
        return self.root / "manifest.json"

    def write(self, relative: str, data: bytes) -> Path:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def seal(self) -> None:
        self.write("manifest.json", _seal(self.header))
        self.write("COMPLETE", (self.header["manifest_digest"] + "\n").encode("ascii"))
        self.write_checksums()

    def write_checksums(self) -> None:
        checksums = {
            path.relative_to(self.root).as_posix(): sha256_bytes(path.read_bytes())
            for path in self.root.rglob("*") if path.is_file() and path != self.root / "SHA256SUMS.json"
        }
        self.write("SHA256SUMS.json", canonical_json_bytes(checksums) + b"\n")


@pytest.fixture
def release_core(tmp_path: Path, documents: _DocumentsFixture, monkeypatch: pytest.MonkeyPatch) -> _CoreFixture:
    root = _fs(tmp_path / "r")
    root.mkdir()
    for document in documents.root.iterdir():
        (root / document.name).write_bytes(document.read_bytes())
    report = verify_policy_release_documents(documents.root, documents.provenance,
                                             expected_source_identity=documents.expected)
    occupancy = root / "qualification" / "occupancy"
    occupancy.mkdir(parents=True)
    _, receipts, ledger_digest = _archive(occupancy, _receipt("synthetic-cpu-fixture", 7, 10))
    receipt, = receipts.iterdir()
    manifest = _header()
    manifest.update(source_identity=documents.expected, occupancy_ledger_sha256=ledger_digest,
                    documentation_digest=report["documentation_digest"])
    cpu_profiles = [p for p in manifest["qualification_profiles"] if p["profile_id"] in CPU_PROFILE_ORDER]
    artifacts = {
        "qualification_profiles": copy.deepcopy(cpu_profiles),
        **{name: copy.deepcopy(manifest[name]) for name in (
            "capture_manifest_digest", "capture_manifests", "primary_capture_identity", "rollback_report_digest",
        )},
    }
    fixture = _CoreFixture(root, manifest, artifacts, {}, receipt)
    paths: dict[str, Path] = {}
    for profile in cpu_profiles:
        path = _profile_root(root, profile)
        paths[profile["profile_id"]] = path
        prefix = path.relative_to(root).as_posix()
        members = {
            "profile-result.json": canonical_json_bytes(profile) + b"\n",
            "locks/pyproject.toml": b'[project]\nname = "illm"\nversion = "0.2.0"\n',
            "toolchain.json": canonical_json_bytes({"installed_packages": {"illm": "0.2.0"}}) + b"\n",
        }
        if profile["profile_id"] == PRIMARY:
            members["source-provenance.json"] = documents.provenance.read_bytes()
        for name, data in members.items():
            relative = f"{prefix}/{name}"
            fixture.write(relative, data)
            fixture.cpu_pins[relative] = sha256_bytes(data)
    for name, data in (
        ("capture/success/capture-manifest.json", b"synthetic verified capture\n"),
        ("rollback/manifest.json", b"synthetic verified rollback\n"),
        ("screenshots/request-story.png", b"synthetic verified screenshot\n"),
    ):
        fixture.write(name, data)
        fixture.cpu_pins[name] = sha256_bytes(data)
    fixture.write(_SYNTHETIC_UNCHECKED_MEMBER, b"a separate benchmark claim for a future reader\n")
    fixture.seal()

    def fake_cpu(
        bundle: Path, roots: tuple[Path, Path, Path], before: Mapping[str, os.stat_result],
        *, expected_source_identity: Mapping[str, str],
    ) -> tuple[dict[str, Any], dict[str, str]]:
        assert bundle == root
        assert roots == (paths[CPU_PROFILE_ORDER[0]], paths[CPU_PROFILE_ORDER[1]], root / "rollback")
        assert expected_source_identity == documents.expected
        assert fixture.cpu_pins.keys() <= before.keys()
        return {
            "cpu_prerequisites": {"release_artifacts": fixture.cpu_artifacts},
            "verification_digest": sha256_json(fixture.cpu_artifacts),
        }, fixture.cpu_pins

    # Expensive profile, capture and rollback byte replay already has its own tests.
    # Keep the manifest, documentation, ledger and outer inventory readers real.
    monkeypatch.setattr(core, "_verify_cpu_tree_members", fake_cpu)
    return fixture


def test_core_verifies_portable_members_and_full_dispatch_stays_incomplete(release_core: _CoreFixture) -> None:
    report = core.verify_policy_release_core(release_core.manifest,
                                             expected_source_identity=release_core.header["source_identity"])
    assert report["status"] == "verified_core"
    assert report["scope"] == "policy-release-core-only"
    assert report["bundle_verified"] is False
    assert report["gpu_qualification_granted"] is False
    assert report["occupancy"]["gpu_authorized"] is False
    assert report["occupancy"]["ledger_sha256"] == release_core.header["occupancy_ledger_sha256"]
    assert report["manifest_digest"] == release_core.header["manifest_digest"]
    assert report["unverified_members"] == [_SYNTHETIC_UNCHECKED_MEMBER]
    assert report["verification_digest"] == sha256_json({
        key: value for key, value in report.items() if key != "verification_digest"
    })
    with pytest.raises(IllmError) as caught:
        verify_release_bundle(release_core.manifest, expected_source_identity=release_core.header["source_identity"])
    assert caught.value.code == ErrorCode.CAPTURE_INCOMPLETE
    assert caught.value.details is not None
    assert caught.value.details["manifest_digest"] == report["manifest_digest"]
    assert caught.value.details["core_verification_digest"] == report["verification_digest"]
    assert caught.value.details["bundle_verified"] is False
    assert "GPU" in caught.value.message


def test_cli_verify_policy_core_pins_current_source(
    release_core: _CoreFixture, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    source = dict(release_core.header["source_identity"])
    monkeypatch.setattr(cli, "reference_source_identity", lambda _: source)
    args = ["release", "verify-policy-core", str(release_core.manifest), "--require-current-source"]
    assert cli.main(args) == 0
    capture = capsys.readouterr()
    assert not capture.err
    report = json.loads(capture.out)
    assert report["scope"] == "policy-release-core-only"
    assert report["bundle_verified"] is False
    assert report["source_identity"] == source

    source["project_root_digest"] = "0" * 64
    assert cli.main(args) == 70
    capture = capsys.readouterr()
    assert not capture.out
    assert json.loads(capture.err)["code"] == "TOOLCHAIN_MISMATCH"


@pytest.mark.parametrize("field", ["capture_manifest_digest", "rollback_report_digest", "documentation_digest"])
def test_outer_reseal_cannot_change_verified_references(release_core: _CoreFixture, field: str) -> None:
    release_core.header[field] = "1" * 64
    release_core.seal()
    with pytest.raises(IllmError, match=field):
        core.verify_policy_release_core(release_core.manifest)


def test_outer_reseal_cannot_change_cpu_profile_reference(release_core: _CoreFixture) -> None:
    profile = next(p for p in release_core.header["qualification_profiles"] if p["profile_id"] == PRIMARY)
    profile["evidence_digest"] = "1" * 64
    release_core.seal()
    with pytest.raises(IllmError, match="profile"):
        core.verify_policy_release_core(release_core.manifest)


def test_outer_reseal_cannot_replace_document_bytes(release_core: _CoreFixture) -> None:
    release_core.write("teach-back.md", b"A different teaching document, absent from the qualified source.\n")
    release_core.write_checksums()
    with pytest.raises(IllmError, match="differs from source provenance"):
        core.verify_policy_release_core(release_core.manifest)


def test_outer_reseal_cannot_replace_an_occupancy_receipt(release_core: _CoreFixture) -> None:
    release_core.receipt.write_bytes(release_core.receipt.read_bytes() + b" ")
    release_core.write_checksums()
    with pytest.raises(IllmError, match="occupancy receipt SHA-256 differs from its pin"):
        core.verify_policy_release_core(release_core.manifest)


def test_outer_reseal_cannot_replace_verified_member_pin(release_core: _CoreFixture) -> None:
    release_core.write("capture/success/capture-manifest.json", b"changed even though the outer table was resealed\n")
    release_core.write_checksums()
    with pytest.raises(IllmError, match="SHA256SUMS differs from verified core bytes"):
        core.verify_policy_release_core(release_core.manifest)


def test_requires_complete_marker_and_exact_checksum_inventory(release_core: _CoreFixture) -> None:
    release_core.write("another.json", b"{}\n")
    with pytest.raises(IllmError, match="checksum|inventory"):
        core.verify_policy_release_core(release_core.manifest)
    (release_core.root / "another.json").unlink()
    release_core.write("COMPLETE", b"wrong digest\n")
    release_core.write_checksums()
    with pytest.raises(IllmError, match="COMPLETE|completion"):
        core.verify_policy_release_core(release_core.manifest)


def test_rejects_incomplete_marker_in_first_census(release_core: _CoreFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    def interrupted_snapshot(root: Path, raw_limit: int) -> dict[str, os.stat_result]:
        release_core.write("INCOMPLETE", b"interrupted\n")
        release_core.write_checksums()
        return _snapshot(root, raw_limit)

    monkeypatch.setattr(core, "_snapshot", interrupted_snapshot)
    with pytest.raises(IllmError) as caught:
        core.verify_policy_release_core(release_core.manifest)
    assert caught.value.code == ErrorCode.INVALID_ARGUMENT
    assert "transport member path is not portable" in caught.value.message


def test_rejects_malformed_installed_packages(release_core: _CoreFixture) -> None:
    profile = next(p for p in release_core.header["qualification_profiles"] if p["profile_id"] == PRIMARY)
    toolchain = _profile_root(release_core.root, profile) / "toolchain.json"
    toolchain.write_bytes(b'{"installed_packages":null}\n')
    release_core.write_checksums()
    with pytest.raises(IllmError, match="invalid package metadata") as caught:
        core.verify_policy_release_core(release_core.manifest)
    assert caught.value.code == ErrorCode.INVALID_ARGUMENT


def test_rejects_development_package_in_release_tree(release_core: _CoreFixture) -> None:
    profile = next(p for p in release_core.header["qualification_profiles"] if p["profile_id"] == PRIMARY)
    toolchain = _profile_root(release_core.root, profile) / "toolchain.json"
    raw = canonical_json_bytes({"installed_packages": {"illm": "0.2.0.dev0"}}) + b"\n"
    toolchain.write_bytes(raw)
    release_core.cpu_pins[toolchain.relative_to(release_core.root).as_posix()] = sha256_bytes(raw)
    release_core.write_checksums()
    with pytest.raises(IllmError, match="development package"):
        core.verify_policy_release_core(release_core.manifest)
