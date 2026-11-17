"""Audit committed V0.2 released metadata, not Git tags or fresh GPU execution.

Default mode requires this final V0.2 source. CI may audit the bundle as a
historical artifact on later source versions; a V0.2 tag event never gets that
exception. Final V0.2 CI requires a committed bundle and the event commit.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tomllib
from typing import Any, Sequence

from illm.domain.errors import ErrorCode, IllmError
from illm.release import verify_release_bundle
from illm.stateful_qualification import stateful_source_identity
from illm.stateful_release import TAG, VERSION


PROJECT = Path(__file__).resolve().parents[1]


def _git(project: Path, *args: str) -> bytes:
    try:
        return subprocess.check_output(
            ["git", "--no-optional-locks", "-c", "core.longpaths=true", *args], cwd=project, stderr=subprocess.PIPE,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise IllmError(ErrorCode.TOOLCHAIN_MISMATCH, "cannot verify the Git checkout for V0.2 CI") from exc


def _require_ci_checkout(project: Path, event_sha: str) -> None:
    if re.fullmatch(r"[0-9a-f]{40}", event_sha) is None:
        raise IllmError(ErrorCode.TOOLCHAIN_MISMATCH, "V0.2 CI requires a full GitHub event commit SHA")
    top = Path(os.fsdecode(_git(project, "rev-parse", "--show-toplevel").rstrip(b"\r\n")))
    head = _git(project, "rev-parse", "--verify", "HEAD").strip()
    if top != project or head != event_sha.encode("ascii"):
        raise IllmError(ErrorCode.TOOLCHAIN_MISMATCH, "V0.2 CI checkout differs from the GitHub event commit")
    # Some index flags can hide tracked file edits even when status is empty.
    entries = _git(project, "ls-files", "-v", "-z").split(b"\0")
    if any(entry and not entry.startswith(b"H ") for entry in entries):
        raise IllmError(ErrorCode.TOOLCHAIN_MISMATCH, "V0.2 CI requires an ordinary complete Git index")
    if _git(project, "status", "--porcelain=v1", "--untracked-files=normal", "--ignore-submodules=none"):
        raise IllmError(ErrorCode.TOOLCHAIN_MISMATCH, "V0.2 CI requires a clean Git checkout")


def _require_ci_bundle(project: Path, target: Path) -> None:
    # Without exclude options, ls-files also lists ignored untracked members.
    if _git(project, "ls-files", "--others", "-z", "--", target.parent.relative_to(project).as_posix()):
        raise IllmError(ErrorCode.TOOLCHAIN_MISMATCH, "V0.2 CI bundle contains untracked files")
    _git(project, "ls-files", "--error-unmatch", "--", target.relative_to(project).as_posix())


def check_snapshot(
    manifest: Path, project: Path, *, ci: bool = False, event_ref: str = "", event_sha: str = "",
) -> dict[str, Any]:
    """Revalidate all facts, released axes and the appropriate source boundary."""
    project = project.absolute()
    target = project / "release" / TAG / "manifest.json"
    if (project.resolve() != project or manifest.absolute() != target or target.parent.resolve() != target.parent
            or target.is_symlink()):
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "snapshot check requires this checkout's ordinary release/v0.2.0/manifest.json")
    # Validate before reading the version that selects the release or historical path.
    if ci:
        _require_ci_checkout(project, event_sha)
    metadata = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    version = metadata.get("version")
    if metadata.get("name") != "illm" or not isinstance(version, str) or not version:
        raise IllmError(ErrorCode.TOOLCHAIN_MISMATCH, "snapshot source project identity is invalid")
    current = not ci or version == VERSION or event_ref == f"refs/tags/{TAG}"
    if current and version != VERSION:
        raise IllmError(ErrorCode.TOOLCHAIN_MISMATCH, "V0.2 publication requires final package0.2.0, not development or later source")
    if not target.is_file():
        if not current and not target.parent.exists():
            _require_ci_checkout(project, event_sha)
            return {"status": "not_applicable", "release_tag": TAG, "released_metadata": False}
        raise IllmError(ErrorCode.CAPTURE_INCOMPLETE, "V0.2 release bundle manifest is missing")
    if ci:
        _require_ci_bundle(project, target)
    expected = stateful_source_identity(project) if current else None
    result = verify_release_bundle(target, expected_source_identity=expected)
    if result["release_tag"] != TAG or result["release_stage"] != "released" or result["spec_status"] != "released":
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "a candidate is not committed released V0.2 metadata")
    verified = {"status": "pass", "release_tag": TAG, "released_metadata": True,
                "source_binding": "current" if current else "historical", "git_tag_verified": False,
                "manifest_digest": result["manifest_digest"], "verification_digest": result["verification_digest"]}
    if ci:
        _require_ci_checkout(project, event_sha)
        _require_ci_bundle(project, target)
        if current:
            verified["verified_commit"] = event_sha
    return verified


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--ci", action="store_true", help="bind final V0.2 checks to GITHUB_SHA and allow historical audits on other source")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(check_snapshot(
            args.manifest, PROJECT, ci=args.ci, event_ref=os.environ.get("GITHUB_REF", ""),
            event_sha=os.environ.get("GITHUB_SHA", ""),
        ), sort_keys=True))
        return 0
    except IllmError as exc:
        print(json.dumps(exc.to_dict(), sort_keys=True), file=sys.stderr)
        return exc.exit_code
    except (OSError, ValueError, TypeError, KeyError) as exc:
        failure = IllmError(ErrorCode.INVALID_ARGUMENT, "release snapshot could not be verified",
                            {"exception_type": type(exc).__name__})
        print(json.dumps(failure.to_dict(), sort_keys=True), file=sys.stderr)
        return failure.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
