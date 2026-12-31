"""Exercise the native wrapper boundary without building a runtime or running a gate."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import run_v02_linux_cleanroom as launcher


def _write(path: Path, data: bytes = b"fixture\n") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def test_requires_exclusive_named_child_and_rejects_receipt_collision(tmp_path: Path) -> None:
    project = tmp_path / "project"
    output = project / "out/r3"
    _, receipt = launcher._fresh_output(project, output, "r3")
    assert receipt == project / "out/r3.native-cleanroom"
    for unsafe in (tmp_path / "r3", project / "out/nested/r3", project / "out/r4"):
        with pytest.raises(ValueError, match="out/<profile>"):
            launcher._fresh_output(project, unsafe, "r3")
    receipt.mkdir(parents=True)
    with pytest.raises(FileExistsError, match="already exists"):
        launcher._fresh_output(project, output, "r3")
    assert not output.exists()


def test_archive_preserves_bytes_excluding_only_root_scratch(tmp_path: Path) -> None:
    native = tmp_path / "native"
    output = tmp_path / "archive"
    _write(native / "COMPLETE", b"cpu-profile-complete;global-unqualified;gpu-not-run\n")
    _write(native / "qualification/COMPLETE", b"exact certificate bytes\n")
    _write(native / "phase/stdout.txt", b"Linux log\n")
    _write(native / launcher.EXCLUDED_SCRATCH / "temporary")
    _write(native / "phase" / launcher.EXCLUDED_SCRATCH / "not-the-root-scratch")
    (native / "empty").mkdir()
    archived = launcher._archive(native, output)
    assert launcher._inventory(output) == archived
    assert archived.files == launcher._inventory(native, exclude_scratch=True).files
    assert not (output / launcher.EXCLUDED_SCRATCH).exists()
    assert (native / launcher.EXCLUDED_SCRATCH / "temporary").is_file()
    assert (output / "phase" / launcher.EXCLUDED_SCRATCH / "not-the-root-scratch").is_file()
    assert (output / "empty").is_dir()
    with pytest.raises(FileExistsError):
        launcher._archive(native, output)
    assert launcher._inventory(output) == archived


def test_archive_rejects_hardlink_before_output_creation(tmp_path: Path) -> None:
    native = tmp_path / "native"
    output = tmp_path / "archive"
    _write(native / "report")
    try:
        os.link(native / "report", native / "alias")
    except OSError:
        pytest.skip("test filesystem does not support hard links")
    with pytest.raises(ValueError, match="unshared"):
        launcher._archive(native, output)
    assert not output.exists()


def test_archive_refuses_symlink_even_when_it_names_excluded_scratch(tmp_path: Path) -> None:
    native = tmp_path / "native"
    outside = tmp_path / "outside"
    _write(native / "report")
    _write(outside / "keep")
    try:
        (native / launcher.EXCLUDED_SCRATCH).symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("test account cannot create symlinks")
    with pytest.raises(ValueError, match="link or reparse"):
        launcher._archive(native, tmp_path / "archive")
    assert (outside / "keep").is_file()


def test_archive_enforces_byte_bound_without_creating_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    native = tmp_path / "native"
    _write(native / "report", b"too large")
    monkeypatch.setattr(launcher, "ARCHIVE_MAX_BYTES", 3)
    with pytest.raises(ValueError, match="byte limit"):
        launcher._archive(native, tmp_path / "archive")
    assert not (tmp_path / "archive").exists()


def test_local_clone_preserves_annotated_tag_and_pinned_checkout(tmp_path: Path) -> None:
    if shutil.which("git") is None:
        pytest.skip("Git not installed")
    source = tmp_path / "source"
    for path in (
        "README.md", "requirements-bootstrap.lock", "requirements-dev.lock", "vendor/wheels/local.whl",
        "scripts/bootstrap.py", "scripts/_toolchain_common.py", "scripts/_runtime_artifacts.py",
    ):
        _write(source / path)
    launcher._git(source, "init")
    launcher._git(source, "add", "--", ".")
    author = ("-c", "user.name=Unit", "-c", "user.email=unit@example.invalid")
    launcher._git(source, *author, "commit", "-m", "fixture")
    launcher._git(source, *author, "tag", "-a", "v0.1.0", "-m", "fixture")
    commit = launcher._git(source, "rev-parse", "HEAD").decode("ascii").strip()
    clone = tmp_path / "clone"
    identity = launcher._identity(source)
    launcher._assert_checkout(source, commit)
    launcher._clone(source, clone, commit, identity)
    assert launcher._identity(clone) == identity
    assert launcher._git(clone, "rev-parse", "refs/tags/v0.1.0") == launcher._git(source, "rev-parse", "refs/tags/v0.1.0")
    assert not (clone / ".git/objects/info/alternates").exists()
    assert all(path.stat().st_nlink == 1 for path in (clone / ".git/objects").rglob("*") if path.is_file())
    _write(source / "untracked")
    with pytest.raises(ValueError, match="clean checkout"):
        launcher._assert_checkout(source, commit)


@pytest.mark.parametrize("transfer_failure", [False, True])
def test_failed_gate_preserves_diagnostics_before_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, transfer_failure: bool,
) -> None:
    project = tmp_path / "project"
    (project / ".illm/cache/runtime").mkdir(parents=True)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    output = project / "out/r3"
    receipt = project / "out/r3.native-cleanroom"
    cleaned: list[Path] = []
    monkeypatch.setattr(launcher, "PROJECT", project)
    monkeypatch.setattr(launcher, "SCRATCH_MIN_BYTES", 0)
    monkeypatch.setattr(launcher, "_assert_linux_host", lambda: None)
    monkeypatch.setattr(launcher, "_probe_native_fifo", lambda owned: None)
    monkeypatch.setattr(launcher, "_assert_checkout", lambda root, commit: None)
    monkeypatch.setattr(launcher, "_identity", lambda root: {"source": "test"})
    monkeypatch.setattr(launcher, "_clone", lambda root, clone, commit, identity: clone.mkdir())

    def gate(command: list[str], *, cwd: Path, env: dict[str, str], check: bool) -> subprocess.CompletedProcess[bytes]:
        assert command[command.index("--profile-id") + 1] == "clean-room-release-v1"
        assert env["CUDA_VISIBLE_DEVICES"] == "" and env["PIP_NO_INDEX"] == "1"
        assert env["GIT_ALLOW_PROTOCOL"] == "file"
        assert env["TMPDIR"] == str(cwd.parent / "tmp")
        assert check is False
        native = Path(command[command.index("--output") + 1])
        _write(native / "INCOMPLETE", b"real gate failure marker\n")
        _write(native / "logs/pytest.stderr.txt", b"failure\n")
        _write(native / launcher.EXCLUDED_SCRATCH / "temporary")
        _write(cwd / ".illm/envs/r3/pyvenv.cfg", b"original metadata\n")
        return subprocess.CompletedProcess(command, 7)

    def cleanup(owned: Path, base: Path, original: os.stat_result) -> None:
        assert base == scratch and owned.parent == scratch
        assert os.path.samestat(owned.lstat(), original)
        persisted = json.loads((receipt / "result.json").read_bytes())
        assert persisted["archive_verified"] is (not transfer_failure)
        assert (receipt / "pyvenv.cfg").read_bytes() == b"original metadata\n"
        if not transfer_failure:
            assert (output / "logs/pytest.stderr.txt").read_bytes() == b"failure\n"
            assert not (output / "COMPLETE").exists()
        cleaned.append(owned)
        shutil.rmtree(owned)

    def fail_transfer(source: Path, destination: Path) -> launcher._Inventory:
        raise OSError("transfer fault")

    monkeypatch.setattr(subprocess, "run", gate)
    monkeypatch.setattr(launcher, "_cleanup", cleanup)
    if transfer_failure:
        monkeypatch.setattr(launcher, "_archive", fail_transfer)
        with pytest.raises(OSError, match="transfer fault"):
            launcher._run("r3", "a" * 40, output, scratch)
        assert len(cleaned) == 1 and not list(scratch.iterdir()) and not output.exists()
        assert json.loads((receipt / "cleanup.json").read_bytes()) == {"native_cleaned": True}
    else:
        assert launcher._run("r3", "a" * 40, output, scratch) == 1
        assert len(cleaned) == 1 and not list(scratch.iterdir())
        assert json.loads((receipt / "cleanup.json").read_bytes()) == {"native_cleaned": True}
        assert not (output / launcher.EXCLUDED_SCRATCH).exists()
    result = json.loads((receipt / "result.json").read_bytes())
    assert result["archive_verified"] is not transfer_failure and result["gate_returncode"] == 7


def test_cleanup_failure_does_not_mask_primary_transfer_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = tmp_path / "project"
    (project / ".illm/cache/runtime").mkdir(parents=True)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    output = project / "out/r3"
    receipt = project / "out/r3.native-cleanroom"
    monkeypatch.setattr(launcher, "PROJECT", project)
    monkeypatch.setattr(launcher, "SCRATCH_MIN_BYTES", 0)
    monkeypatch.setattr(launcher, "_assert_linux_host", lambda: None)
    monkeypatch.setattr(launcher, "_probe_native_fifo", lambda owned: None)
    monkeypatch.setattr(launcher, "_assert_checkout", lambda root, commit: None)
    monkeypatch.setattr(launcher, "_identity", lambda root: {"source": "test"})
    monkeypatch.setattr(launcher, "_clone", lambda root, clone, commit, identity: clone.mkdir())
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda command, *, cwd, env, check: subprocess.CompletedProcess(command, 7),
    )
    monkeypatch.setattr(launcher, "_archive", lambda source, destination: (_ for _ in ()).throw(OSError("primary transfer fault")))
    monkeypatch.setattr(launcher, "_cleanup", lambda owned, base, original: (_ for _ in ()).throw(ValueError("cleanup fault")))

    with pytest.raises(OSError, match="primary transfer fault"):
        launcher._run("r3", "a" * 40, output, scratch)

    result = json.loads((receipt / "result.json").read_bytes())
    cleanup_receipt = json.loads((receipt / "cleanup.json").read_bytes())
    assert result["archive_verified"] is False and "primary transfer fault" in str(result["error"])
    assert cleanup_receipt == {"native_cleaned": False, "error": "cleanup fault"}
