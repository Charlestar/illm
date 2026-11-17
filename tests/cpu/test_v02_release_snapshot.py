"""CI routing/metadata checks; mocked reports are unit-only, never evidence."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import subprocess
from types import ModuleType
from typing import Any

import pytest

from illm.domain.errors import ErrorCode, IllmError


ROOT = Path(__file__).resolve().parents[2]
SOURCE = {name: "c" * 64 for name in ("project_root_digest", "bootstrap_digest", "base_lock_digest")}


def _module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("v02_release_snapshot_unit", ROOT / "scripts/check_v02_release_snapshot.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _project(tmp_path: Path, version: str) -> tuple[Path, Path]:
    project = tmp_path / "unit-project-not-published"
    project.mkdir()
    (project / "pyproject.toml").write_text(f'[project]\nname="illm"\nversion="{version}"\n', encoding="utf-8")
    manifest = project / "release/v0.2.0/manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{"unit_only_not_evidence":true}', encoding="utf-8")
    return project, manifest


def _mock_report() -> dict[str, Any]:
    return {"release_tag": "v0.2.0", "release_stage": "released", "spec_status": "released",
            "manifest_digest": "a" * 64, "verification_digest": "b" * 64, "unit_only_not_evidence": True}


def _git(project: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=project, check=True, capture_output=True, text=True,
    ).stdout.strip()


def _commit_project(project: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    _git(project, "init", "--quiet", "--template=", "--object-format=sha1")
    _git(project, "config", "user.name", "Snapshot Unit Test")
    _git(project, "config", "user.email", "snapshot-unit@example.invalid")
    _git(project, "config", "core.autocrlf", "false")
    _git(project, "config", "commit.gpgsign", "false")
    _git(project, "add", "--all")
    _git(project, "commit", "--quiet", "-m", "Synthetic snapshot test fixture")
    return _git(project, "rev-parse", "HEAD")


def _unexpected_verify(*args: object, **kwargs: object) -> dict[str, Any]:
    pytest.fail("a snapshot preflight failure must prevent bundle verification")


@pytest.mark.parametrize("version,ci,event_ref,binding", [
    ("0.2.0", False, "", "current"),
    ("0.2.0", True, "refs/heads/main", "current"),
    ("0.2.0", True, "refs/tags/v0.2.0", "current"),
    ("0.3.0.dev0", True, "refs/heads/main", "historical"),
    ("0.2.0.dev0", True, "refs/pull/1/merge", "historical"),
])
def test_ci_does_not_break_historical_versions_or_skip_exact_release_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str, ci: bool, event_ref: str, binding: str,
) -> None:
    module = _module()
    project, manifest = _project(tmp_path, version)
    calls: list[object] = []

    def source(root: Path) -> dict[str, str]:
        assert root == project
        assert binding == "current", "historical verification must not compute a current source identity"
        return SOURCE

    def verify(path: Path, *, expected_source_identity: object = None) -> dict[str, Any]:
        assert path == manifest
        calls.append(expected_source_identity)
        return _mock_report()

    monkeypatch.setattr(module, "stateful_source_identity", source)
    monkeypatch.setattr(module, "verify_release_bundle", verify)
    event_sha = _commit_project(project, monkeypatch) if ci else ""
    result = module.check_snapshot(manifest, project, ci=ci, event_ref=event_ref, event_sha=event_sha)
    assert result["source_binding"] == binding and result["git_tag_verified"] is False
    if ci and binding == "current":
        assert result["verified_commit"] == event_sha
    assert calls == [SOURCE if binding == "current" else None]


@pytest.mark.parametrize("version,ci,event_ref", [
    ("0.2.0.dev0", False, ""), ("0.3.0.dev0", False, ""),
    ("0.3.0.dev0", True, "refs/tags/v0.2.0"), ("0.2.0.dev0", True, "refs/tags/v0.2.0"),
])
def test_publication_and_tag_event_never_fall_back_to_historical(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str, ci: bool, event_ref: str,
) -> None:
    module = _module()
    project, manifest = _project(tmp_path, version)
    event_sha = _commit_project(project, monkeypatch) if ci else ""
    with pytest.raises(IllmError) as error:
        module.check_snapshot(manifest, project, ci=ci, event_ref=event_ref, event_sha=event_sha)
    assert error.value.code is ErrorCode.TOOLCHAIN_MISMATCH
    assert "requires final package0.2.0" in error.value.message


def test_rc_is_rejected_even_if_the_bundle_reader_accepts_valid_candidates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = _module()
    project, manifest = _project(tmp_path, "0.3.0.dev0")
    event_sha = _commit_project(project, monkeypatch)
    candidate = {**_mock_report(), "release_stage": "release_candidate", "spec_status": "implemented"}
    monkeypatch.setattr(module, "verify_release_bundle", lambda *args, **kwargs: candidate)
    with pytest.raises(IllmError, match="candidate"):
        module.check_snapshot(manifest, project, ci=True, event_sha=event_sha)


def test_public_reader_still_rejects_unit_only_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = _module()
    project, manifest = _project(tmp_path, "0.3.0.dev0")
    event_sha = _commit_project(project, monkeypatch)
    with pytest.raises(IllmError) as error:
        module.check_snapshot(manifest, project, ci=True, event_sha=event_sha)
    assert error.value.code is not ErrorCode.TOOLCHAIN_MISMATCH


@pytest.mark.parametrize("event_ref", ["refs/heads/main", "refs/tags/v0.2.0"])
def test_final_ci_event_with_missing_bundle_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, event_ref: str) -> None:
    module = _module()
    project, manifest = _project(tmp_path, "0.2.0")
    manifest.unlink()
    manifest.parent.rmdir()
    event_sha = _commit_project(project, monkeypatch)
    with pytest.raises(IllmError) as error:
        module.check_snapshot(manifest, project, ci=True, event_ref=event_ref, event_sha=event_sha)
    assert error.value.code is ErrorCode.CAPTURE_INCOMPLETE


@pytest.mark.parametrize("version", ["0.2.0.dev0", "0.3.0.dev0"])
def test_nonfinal_ci_without_bundle_can_skip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str) -> None:
    module = _module()
    project, manifest = _project(tmp_path, version)
    manifest.unlink()
    manifest.parent.rmdir()
    event_sha = _commit_project(project, monkeypatch)
    monkeypatch.setattr(module, "verify_release_bundle", _unexpected_verify)
    result = module.check_snapshot(manifest, project, ci=True, event_ref="refs/heads/main", event_sha=event_sha)
    assert result["status"] == "not_applicable"
    with pytest.raises(IllmError, match="requires final package0.2.0"):
        module.check_snapshot(manifest, project, ci=True, event_ref="refs/tags/v0.2.0", event_sha=event_sha)


def test_nonfinal_ci_rejects_bundle_directory_without_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = _module()
    project, manifest = _project(tmp_path, "0.3.0.dev0")
    manifest.unlink()
    event_sha = _commit_project(project, monkeypatch)
    with pytest.raises(IllmError) as error:
        module.check_snapshot(manifest, project, ci=True, event_ref="refs/heads/main", event_sha=event_sha)
    assert error.value.code is ErrorCode.CAPTURE_INCOMPLETE


def test_dirty_version_downgrade_cannot_skip_missing_final_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _module()
    project, manifest = _project(tmp_path, "0.2.0")
    manifest.unlink()
    manifest.parent.rmdir()
    event_sha = _commit_project(project, monkeypatch)
    (project / "pyproject.toml").write_text('[project]\nname="illm"\nversion="0.2.0.dev0"\n', encoding="utf-8")
    with pytest.raises(IllmError, match="requires a clean Git checkout"):
        module.check_snapshot(manifest, project, ci=True, event_ref="refs/heads/main", event_sha=event_sha)


@pytest.mark.parametrize("input_kind", ["missing", "abbreviated", "uppercase", "stale"])
def test_final_ci_rejects_anything_but_exact_event_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, input_kind: str,
) -> None:
    module = _module()
    project, manifest = _project(tmp_path, "0.2.0")
    event_sha = _commit_project(project, monkeypatch)
    if input_kind == "stale":
        # Identical source and bundle bytes at a different commit still do not match the event.
        _git(project, "commit", "--allow-empty", "--quiet", "-m", "Same bytes, different commit")
    invalid = {"missing": "", "abbreviated": event_sha[:12], "uppercase": "A" + event_sha[1:], "stale": event_sha}
    monkeypatch.setattr(module, "verify_release_bundle", _unexpected_verify)
    with pytest.raises(IllmError, match="event commit"):
        module.check_snapshot(manifest, project, ci=True, event_ref="refs/heads/main", event_sha=invalid[input_kind])


@pytest.mark.parametrize("mutation", ["tracked", "staged", "untracked", "ignored"])
def test_final_ci_rejects_dirty_source_or_extra_bundle_members(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str,
) -> None:
    module = _module()
    project, manifest = _project(tmp_path, "0.2.0")
    (project / ".gitignore").write_text("/release/v0.2.0/ignored.txt\n", encoding="ascii")
    event_sha = _commit_project(project, monkeypatch)
    if mutation in {"tracked", "staged"}:
        metadata = project / "pyproject.toml"
        metadata.write_text(metadata.read_text(encoding="utf-8") + "# Uncommitted source\n", encoding="utf-8")
        if mutation == "staged":
            _git(project, "add", "pyproject.toml")
    else:
        (manifest.parent / f"{mutation}.txt").write_text("Uncommitted member\n", encoding="ascii")
    monkeypatch.setattr(module, "verify_release_bundle", _unexpected_verify)
    with pytest.raises(IllmError, match="clean Git checkout|untracked files"):
        module.check_snapshot(manifest, project, ci=True, event_ref="refs/heads/main", event_sha=event_sha)


@pytest.mark.parametrize("index_flag", ["--assume-unchanged", "--skip-worktree"])
def test_final_ci_rejects_index_flags_that_hide_worktree_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, index_flag: str,
) -> None:
    module = _module()
    project, manifest = _project(tmp_path, "0.2.0")
    event_sha = _commit_project(project, monkeypatch)
    _git(project, "update-index", index_flag, "release/v0.2.0/manifest.json")
    manifest.write_bytes(manifest.read_bytes() + b"\n")
    assert _git(project, "status", "--porcelain") == ""
    monkeypatch.setattr(module, "verify_release_bundle", _unexpected_verify)
    with pytest.raises(IllmError, match="ordinary complete Git index"):
        module.check_snapshot(manifest, project, ci=True, event_ref="refs/heads/main", event_sha=event_sha)


@pytest.mark.parametrize("mutation", ["dirty_bundle", "different_head"])
def test_final_ci_rechecks_event_checkout_after_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str,
) -> None:
    module = _module()
    project, manifest = _project(tmp_path, "0.2.0")
    event_sha = _commit_project(project, monkeypatch)
    calls: list[object] = []

    def verify(path: Path, *, expected_source_identity: object = None) -> dict[str, Any]:
        assert path == manifest
        calls.append(expected_source_identity)
        if mutation == "dirty_bundle":
            path.write_bytes(path.read_bytes() + b"\n")
        else:
            _git(project, "commit", "--allow-empty", "--quiet", "-m", "Concurrent head change")
        return _mock_report()

    monkeypatch.setattr(module, "stateful_source_identity", lambda path: SOURCE)
    monkeypatch.setattr(module, "verify_release_bundle", verify)
    with pytest.raises(IllmError, match="clean Git checkout|event commit"):
        module.check_snapshot(manifest, project, ci=True, event_ref="refs/heads/main", event_sha=event_sha)
    assert calls == [SOURCE]


def test_noncanonical_manifest_is_rejected(tmp_path: Path) -> None:
    module = _module()
    project, _ = _project(tmp_path, "0.3.0.dev0")
    with pytest.raises(IllmError, match="ordinary"):
        module.check_snapshot(project / "out/other-manifest.json", project, ci=True)


def test_ci_keeps_old_bundles_historical_and_checks_v02_released_source_mode() -> None:
    workflow = (ROOT / ".github/workflows/cpu.yml").read_text(encoding="utf-8")
    assert "hashFiles('release/v0.2.0/manifest.json')" not in workflow
    lines = workflow.splitlines()
    v02 = [index for index, line in enumerate(lines) if "check_v02_release_snapshot.py" in line]
    assert len(v02) == 1
    [index] = v02
    assert "--ci" in lines[index] and "release/v0.2.0/manifest.json" in lines[index]
    step = next(i for i in range(index - 1, -1, -1) if lines[i].strip().startswith("- name:"))
    assert all(not line.strip().startswith("if:") for line in lines[step:index])
    old = [line for line in workflow.splitlines() if "illm release verify release/v0." in line]
    assert old and all("--require-current-source" not in line for line in old)


def test_ci_uploads_dedicated_attempt_bound_snapshot() -> None:
    workflow = (ROOT / ".github/workflows/cpu.yml").read_text(encoding="utf-8")
    assert "name: legacy-format-contract (${{ matrix.os }})" in workflow
    assert "name: reference (${{ matrix.profile }})" in workflow
    assert "id: v02_release_snapshot" in workflow
    upload = workflow.split("- name: Upload V0.2 release snapshot\n", 1)[1].split("\n      - ", 1)[0]
    assert "if: ${{ steps.v02_release_snapshot.outputs.release_snapshot == 'true' }}" in upload
    assert "uses: actions/upload-artifact@v4" in upload
    assert "name: v02-release-snapshot-${{ matrix.profile }}-attempt-${{ github.run_attempt }}" in upload
    assert "path: out/v0.1/v02-release-ci.json" in upload
    assert "if-no-files-found: error" in upload
    assert "name: v0.1-${{ matrix.profile }}-checks" in workflow
