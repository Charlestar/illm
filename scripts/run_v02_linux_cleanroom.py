"""Run the fixed Linux CPU profile on native storage, then archive its bytes.

The original gate owns qualification. This wrapper never runs a GPU phase,
fetches dependencies, modifies prior attempts, or grants release status.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Sequence

from _toolchain_common import (
    PROFILE_PATTERN, ToolchainFailure, bootstrap_digest, canonical_bytes, lock_digest, project_digest, sha256_bytes,
)
from run_v02_policy_gate import _plain


PROJECT = Path(__file__).absolute().parents[1]
PROFILE_ID = "clean-room-release-v1"
SCRATCH_MIN_BYTES = 5 * 1024**3
ARCHIVE_MAX_BYTES = 5 * 1024**3
ARCHIVE_MAX_ENTRIES = 10_000
EXCLUDED_SCRATCH = "policy-cpu-pytest-scratch"
ENV_METADATA = (".illm-toolchain.json", "pyvenv.cfg", "INCOMPLETE", ".runtime-requirements.txt")


def _identity(project: Path) -> dict[str, str]:
    return {
        "project_root_digest": project_digest(project),
        "bootstrap_digest": bootstrap_digest(project),
        "base_lock_digest": lock_digest(project),
    }


def _environment() -> dict[str, str]:
    env = {
        key: value for key, value in os.environ.items()
        if not key.startswith(("GIT_", "PIP_", "ILLM_")) and key not in {"PYTHONPATH", "PYTHONHOME"}
    }
    env.update(
        GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1",
        GIT_ALLOW_PROTOCOL="file", GIT_TERMINAL_PROMPT="0", GIT_OPTIONAL_LOCKS="0",
        PYTHONDONTWRITEBYTECODE="1", PIP_NO_INDEX="1", PIP_CONFIG_FILE=os.devnull,
        PIP_DISABLE_PIP_VERSION_CHECK="1",
        CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
    )
    return env


def _git(root: Path, *argv: str) -> bytes:
    result = subprocess.run(
        ["git", "-c", "core.hooksPath=" + os.devnull, "-c", "core.autocrlf=false", *argv],
        cwd=root, env=_environment(), capture_output=True, check=False,
    )
    if result.returncode != 0:
        raise RuntimeError("local Git command failed: " + result.stderr.decode("utf-8", errors="replace").strip())
    return result.stdout


def _assert_checkout(project: Path, commit: str) -> None:
    actual = _git(project, "rev-parse", "--verify", "HEAD").decode("ascii").strip()
    top = Path(os.fsdecode(_git(project, "rev-parse", "--show-toplevel").strip()))
    if actual != commit or top != project or _git(project, "status", "--porcelain=v1", "-z", "--untracked-files=all"):
        raise ValueError("clean-room source must be a clean checkout of the exact requested commit")


def _clone(project: Path, clone: Path, commit: str, identity: dict[str, str]) -> None:
    # File transport copies objects rather than sharing inodes or alternates.
    # Do not run submodule commands, hooks or remote transport.
    _git(project, "clone", "--no-local", "--no-checkout", "--no-recurse-submodules",
         "--template=", "--", str(project), str(clone))
    _git(clone, "checkout", "--detach", commit)
    _assert_checkout(clone, commit)
    if _identity(clone) != identity:
        raise ValueError("native clone source/bootstrap/base-lock digests differ from the primary checkout")


def _fresh_output(project: Path, output: Path, profile: str) -> tuple[Path, Path]:
    output = _plain(output)
    if (output.parent != project / "out" or output.name != profile
            or PROFILE_PATTERN.fullmatch(profile) is None or not _portable_component(profile)):
        raise ValueError("output must be the fresh direct out/<profile> child of the primary checkout")
    receipt = _plain(output.with_name(output.name + ".native-cleanroom"))
    if output.exists() or receipt.exists():
        raise FileExistsError("clean-room output or receipt already exists; existing attempts are preserved")
    return output, receipt


def _portable_component(name: str) -> bool:
    base = name.split(".", 1)[0].upper()
    reserved = {"CON", "PRN", "AUX", "NUL", *(f"{kind}{i}" for kind in ("COM", "LPT") for i in range(1, 10))}
    return (bool(name) and not name.endswith((".", " ")) and base not in reserved
            and not any(ord(char) < 32 or char in '<>:"/\\|?*' for char in name))


def _safe_stat(path: Path) -> os.stat_result:
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
        raise ValueError(f"archive cannot follow a link or reparse point: {path}")
    if not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode) and info.st_nlink == 1):
        raise ValueError(f"archive member is not an ordinary unshared file or directory: {path}")
    return info


def _open_file(path: Path) -> BinaryIO:
    expected = _safe_stat(path)
    if not stat.S_ISREG(expected.st_mode):
        raise ValueError(f"archive member is not a file: {path}")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
                 | getattr(os, "O_BINARY", 0))
    stream = os.fdopen(fd, "rb")
    opened = os.fstat(stream.fileno())
    if not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1 or not os.path.samestat(expected, opened):
        stream.close()
        raise ValueError(f"archive member changed while opening: {path}")
    return stream


def _fingerprint(path: Path, destination: Path | None = None) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with _open_file(path) as reader:
        with destination.open("xb") if destination is not None else nullcontext(None) as writer:
            for chunk in iter(lambda: reader.read(1024 * 1024), b""):
                size += len(chunk)
                if size > ARCHIVE_MAX_BYTES:
                    raise ValueError("archive file grew past the CPU archive byte limit")
                digest.update(chunk)
                if writer is not None:
                    writer.write(chunk)
        if os.fstat(reader.fileno()).st_size != size:
            raise ValueError("archive file changed size while reading")
    return size, digest.hexdigest()


@dataclass(frozen=True)
class _Inventory:
    dirs: frozenset[str]
    files: dict[str, tuple[int, str]]
    size: int


def _inventory(root: Path, *, exclude_scratch: bool = False) -> _Inventory:
    root = _plain(root)
    if not stat.S_ISDIR(_safe_stat(root).st_mode):
        raise ValueError("archive root must be a directory")
    pending = [root]
    dirs: set[str] = set()
    files: dict[str, tuple[int, str]] = {}
    size = 0
    while pending:
        parent = pending.pop()
        sibling_names: set[str] = set()
        for item in sorted(parent.iterdir()):
            relative = item.relative_to(root).as_posix()
            info = _safe_stat(item)
            folded = item.name.casefold()
            if folded in sibling_names or not _portable_component(item.name):
                raise ValueError(f"nonportable or aliased archive path: {relative}")
            sibling_names.add(folded)
            if exclude_scratch and relative == EXCLUDED_SCRATCH:
                if not stat.S_ISDIR(info.st_mode):
                    raise ValueError("excluded scratch must be an ordinary directory")
                continue
            if len(dirs) + len(files) >= ARCHIVE_MAX_ENTRIES:
                raise ValueError("CPU archive entry limit exceeded")
            if stat.S_ISDIR(info.st_mode):
                dirs.add(relative)
                pending.append(item)
            else:
                if size + info.st_size > ARCHIVE_MAX_BYTES:
                    raise ValueError("CPU archive byte limit exceeded")
                files[relative] = _fingerprint(item)
                size += files[relative][0]
                if size > ARCHIVE_MAX_BYTES:
                    raise ValueError("CPU archive byte limit exceeded")
    return _Inventory(frozenset(dirs), files, size)


def _archive(source: Path, destination: Path) -> _Inventory:
    expected = _inventory(source, exclude_scratch=True)
    if shutil.disk_usage(destination.parent).free < expected.size:
        raise OSError("insufficient primary disk space for the CPU evidence archive")
    _plain(destination).mkdir(exist_ok=False)
    for relative in sorted(expected.dirs):
        _plain(destination / relative).mkdir(exist_ok=False)
    # Root COMPLETE is copied only after all other files were verified.
    for relative, facts in sorted(expected.files.items()):
        if relative != "COMPLETE" and _fingerprint(source / relative, _plain(destination / relative)) != facts:
            raise ValueError(f"archive source changed during transfer: {relative}")
    incomplete = _inventory(destination)
    if incomplete.dirs != expected.dirs or incomplete.files != {
        name: facts for name, facts in expected.files.items() if name != "COMPLETE"
    }:
        raise ValueError("copied CPU archive differs from native evidence")
    if _inventory(source, exclude_scratch=True) != expected:
        raise ValueError("native evidence tree changed during transfer")
    if "COMPLETE" in expected.files:
        marker = _plain(destination / "COMPLETE")
        owned_marker = False
        try:
            with _open_file(source / "COMPLETE") as reader:
                payload = reader.read(1024)
            if (len(payload), sha256_bytes(payload)) != expected.files["COMPLETE"]:
                raise ValueError("native root COMPLETE is oversized or changed")
            with marker.open("xb") as writer:
                owned_marker = True
                writer.write(payload)
            if _fingerprint(marker) != expected.files["COMPLETE"]:
                raise ValueError("copied root COMPLETE differs from native evidence")
        except BaseException:
            if owned_marker:
                marker.unlink(missing_ok=True)
            raise
    return expected


def _metadata(environment: Path, receipt: Path) -> dict[str, str]:
    facts: dict[str, str] = {}
    for name in ENV_METADATA:
        source = _plain(environment / name)
        if source.exists():
            if _safe_stat(source).st_size > 1024**2:
                raise ValueError("environment identity metadata exceeds its byte limit")
            _, digest = _fingerprint(source, _plain(receipt / name))
            if _fingerprint(receipt / name)[1] != digest:
                raise ValueError("copied environment identity metadata differs")
            facts[name] = digest
    return facts


def _write_receipt(path: Path, value: dict[str, object]) -> None:
    with _plain(path).open("xb") as stream:
        stream.write(canonical_bytes(value) + b"\n")


def _assert_linux_host() -> None:
    if (platform.system(), platform.machine(), platform.python_implementation(), platform.python_version()) != (
        "Linux", "x86_64", "CPython", "3.12.3",
    ) or sys.prefix != sys.base_prefix:
        raise ValueError("run the wrapper with the pinned Linux CPython 3.12.3 base interpreter")


def _probe_native_fifo(owned: Path) -> None:
    # Prove actual local filesystem semantics, not just the presence of os.mkfifo.
    mkfifo = getattr(os, "mkfifo", None)
    if not callable(mkfifo):
        raise ValueError("native scratch requires POSIX FIFO support")
    fifo = owned / "native-fifo-probe"
    mkfifo(fifo, 0o600)
    if not stat.S_ISFIFO(fifo.lstat().st_mode):
        raise ValueError("native scratch did not create a real FIFO")
    fifo.unlink()


def _cleanup(owned: Path, base: Path, original: os.stat_result) -> None:
    if (not getattr(shutil.rmtree, "avoids_symlink_attacks", False) or _plain(owned).parent != base
            or not os.path.samestat(original, owned.lstat())):
        raise ValueError("native cleanup cannot prove ownership of the scratch directory")
    shutil.rmtree(owned)


def _run(profile: str, commit: str, output: Path, scratch_base: Path) -> int:
    _assert_linux_host()
    if re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", commit) is None:
        raise ValueError("commit must be a full lowercase object ID")
    project = _plain(PROJECT)
    output, receipt = _fresh_output(project, output, profile)
    scratch_base = _plain(scratch_base)
    if scratch_base.is_relative_to(project) or project.is_relative_to(scratch_base):
        raise ValueError("native scratch and the primary checkout must be disjoint")
    if shutil.disk_usage(scratch_base).free < SCRATCH_MIN_BYTES:
        raise ValueError("native scratch needs at least 5 GiB free for the locked CPU gate")
    cache = _plain(project / ".illm/cache/runtime")
    if not cache.is_dir():
        raise ValueError("the pinned primary offline wheel cache is absent")
    _assert_checkout(project, commit)
    identity = _identity(project)
    _plain(output.parent).mkdir(parents=True, exist_ok=True)
    _plain(receipt).mkdir(exist_ok=False)
    owned = Path(tempfile.mkdtemp(prefix="illm-cleanroom-", dir=scratch_base))
    owned_stat = owned.lstat()
    clone = owned / "source"
    native_output = clone / "out" / profile
    command = [sys.executable, str(clone / "scripts/run_v02_policy_gate.py"),
               "--profile", profile, "--profile-id", PROFILE_ID, "--output", str(native_output),
               "--artifact-cache", str(cache)]
    _write_receipt(receipt / "attempt.json", {
        "kind": "illm-native-cpu-cleanroom-transfer-v1", "commit": commit,
        "source_identity": identity, "native_root": str(owned), "argv": command,
        "excluded_scratch": EXCLUDED_SCRATCH, "qualification_effect": "none",
    })
    result: dict[str, object] = {"gate_returncode": None, "archive_verified": False}
    code = 1
    primary_error: BaseException | None = None
    try:
        _probe_native_fifo(owned)
        _clone(project, clone, commit, identity)
        temp = owned / "tmp"
        temp.mkdir()
        env = _environment()
        env["TMPDIR"] = str(temp)
        code = subprocess.run(command, cwd=clone, env=env, check=False).returncode
        result["gate_returncode"] = code
        result["environment_metadata"] = _metadata(clone / ".illm/envs" / profile, receipt)
        inventory = _archive(native_output, output)
        result.update(
            archive_verified=True, archived_files=len(inventory.files), archived_bytes=inventory.size,
            inventory_sha256=sha256_bytes(canonical_bytes([sorted(inventory.dirs), inventory.files])),
        )
    except BaseException as exc:
        primary_error = exc
        result["error"] = str(exc)
        raise
    finally:
        _write_receipt(receipt / "result.json", result)
        cleanup_error: BaseException | None = None
        try:
            _cleanup(owned, scratch_base, owned_stat)
        except (OSError, ValueError) as exc:
            _write_receipt(receipt / "cleanup.json", {"native_cleaned": False, "error": str(exc)})
            cleanup_error = exc
        else:
            _write_receipt(receipt / "cleanup.json", {"native_cleaned": True})
        if cleanup_error is not None and primary_error is None:
            raise cleanup_error
    return 0 if code == 0 else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch-base", type=Path, default=Path("/dev/shm"))
    args = parser.parse_args(argv)
    try:
        return _run(args.profile, args.commit, args.output, args.scratch_base)
    except (OSError, RuntimeError, ValueError, ToolchainFailure) as exc:
        print(json.dumps({"status": "fail", "message": str(exc)}, sort_keys=True), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
