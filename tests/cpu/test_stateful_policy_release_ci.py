"""Read back the GitHub Actions evidence required before a V0.2 tag."""

from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from illm.canonical import canonical_json_bytes, sha256_bytes, sha256_json
from illm.domain.errors import ErrorCode, IllmError
from illm.stateful_policy_release_ci import verify_policy_release_ci


_REPOSITORY = "Charlestar/illm"
_REPO_ID = 12345
_RUN_ID = 902
_ATTEMPT = 3
_COMMIT = "a" * 40
_OTHER_COMMIT = "b" * 40
_PROFILES = ("v01-ci-windows", "v01-ci-linux")
_JOBS = (
    "legacy-format-contract (windows-latest)",
    "legacy-format-contract (ubuntu-latest)",
    "reference (v01-ci-windows)",
    "reference (v01-ci-linux)",
)
_STEPS = (
    "Verify V0.2 bundle and bind final V0.2 to the event commit",
    "Upload V0.2 release snapshot",
)
_RECEIPT_NAME = "v02-release-ci.json"
_SNAPSHOT: dict[str, Any] = {
    "status": "pass",
    "release_tag": "v0.2.0",
    "released_metadata": True,
    "source_binding": "current",
    "git_tag_verified": False,
    "manifest_digest": "c" * 64,
    "verification_digest": "d" * 64,
    "verified_commit": _COMMIT,
}


def _json(path: Path, value: object) -> None:
    path.write_bytes(canonical_json_bytes(value) + b"\n")


def _replace(path: Path, /, **changes: Any) -> None:
    _json(path, {**json.loads(path.read_bytes()), **changes})


def _pin_artifact(path: Path, archive: Path) -> None:
    raw = archive.read_bytes()
    _replace(path, digest="sha256:" + sha256_bytes(raw), size_in_bytes=len(raw))


def _receipt(profile: str) -> dict[str, Any]:
    return {"schema_version": 1, "repository": _REPOSITORY, "run_id": _RUN_ID,
            "run_attempt": _ATTEMPT, "profile": profile, "snapshot": dict(_SNAPSHOT)}


def _zip(path: Path, files: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)


@dataclass(frozen=True)
class _Exports:
    run: Path
    jobs: Path
    windows: tuple[Path, Path]
    linux: tuple[Path, Path]

    def verify(self, **changes: Any) -> dict[str, Any]:
        inputs = {
            "run_metadata": self.run, "jobs_metadata": self.jobs, "windows_artifact": self.windows,
            "linux_artifact": self.linux, "repository": _REPOSITORY, "run_id": _RUN_ID,
            "run_attempt": _ATTEMPT, "local_snapshot": dict(_SNAPSHOT), **changes,
        }
        return verify_policy_release_ci(**inputs)


@pytest.fixture
def exports(tmp_path: Path) -> _Exports:
    run, jobs = tmp_path / "run.json", tmp_path / "jobs.json"
    repo = {"id": _REPO_ID, "full_name": _REPOSITORY}
    _json(run, {"id": _RUN_ID, "run_attempt": _ATTEMPT, "head_sha": _COMMIT, "event": "push",
                "name": "reference-cpu-clean-room", "path": ".github/workflows/cpu.yml@main",
                "status": "completed", "conclusion": "success", "repository": repo, "head_repository": repo})
    records = [
        {"id": index, "name": name, "run_id": _RUN_ID, "head_sha": _COMMIT, "status": "completed",
         "conclusion": "success", "run_url": f"https://api.github.com/repos/{_REPOSITORY}/actions/runs/{_RUN_ID}",
         "steps": [{"name": step, "status": "completed", "conclusion": "success"} for step in _STEPS]
         if name.startswith("reference (") else []}
        for index, name in enumerate(_JOBS, start=100)
    ]
    # The attempt API can omit run_attempt on job records. If it is present it must agree.
    records[2]["run_attempt"] = _ATTEMPT
    _json(jobs, {"total_count": len(records), "jobs": records})

    def artifact(profile: str, identifier: int) -> tuple[Path, Path]:
        metadata, archive = (tmp_path / f"{profile}.{suffix}" for suffix in ("json", "zip"))
        _json(metadata, {"id": identifier, "name": f"v02-release-snapshot-{profile}-attempt-{_ATTEMPT}",
                         "expired": False, "workflow_run": {"id": _RUN_ID, "repository_id": _REPO_ID,
                         "head_repository_id": _REPO_ID, "head_sha": _COMMIT}})
        _zip(archive, {_RECEIPT_NAME: canonical_json_bytes(_receipt(profile))})
        _pin_artifact(metadata, archive)
        return metadata, archive

    return _Exports(run, jobs, artifact(_PROFILES[0], 314), artifact(_PROFILES[1], 315))


def test_verifies_exact_run_attempt_reports_and_digest(exports: _Exports) -> None:
    report = exports.verify()
    assert report["status"] == "pass" and report["scope"] == "supplied-github-actions-exports"
    assert (report["repository"], report["run_id"], report["run_attempt"]) == (_REPOSITORY, _RUN_ID, _ATTEMPT)
    for field in ("verified_commit", "manifest_digest", "verification_digest"):
        assert report[field] == _SNAPSHOT[field]
    assert report["job_ids"] == dict(zip(_JOBS, range(100, 104), strict=True))
    assert report["artifacts"] == {
        profile: {"artifact_id": identifier, "archive_sha256": sha256_bytes(archive.read_bytes()),
                  "receipt_digest": sha256_json(_receipt(profile))}
        for profile, identifier, archive in zip(
            _PROFILES, (314, 315), (exports.windows[1], exports.linux[1]), strict=True,
        )
    }
    assert report["report_digest"] == sha256_json({key: value for key, value in report.items() if key != "report_digest"})


@pytest.mark.parametrize(("field", "value", "message"), [
    ("head_sha", _OTHER_COMMIT, "release commit"),
    ("id", _RUN_ID + 1, "workflow attempt"),
    ("run_attempt", _ATTEMPT - 1, "workflow attempt"),
    ("event", "pull_request", "workflow attempt"),
    ("path", ".github/workflows/other.yml@main", "workflow attempt"),
    ("conclusion", "cancelled", "workflow attempt"),
    ("status", "in_progress", "workflow attempt"),
    ("head_repository", {"id": _REPO_ID + 1, "full_name": "Fork/illm"}, "repository differs"),
])
def test_rejects_other_run_or_unsuccessful_workflow(exports: _Exports, field: str, value: object, message: str) -> None:
    _replace(exports.run, **{field: value})
    with pytest.raises(IllmError, match=message):
        exports.verify()


@pytest.mark.parametrize(("field", "value"), [
    ("verified_commit", _COMMIT[:12]), ("source_binding", "historical"), ("status", "not_applicable"),
    ("released_metadata", 1), ("verification_digest", "not-a-digest"),
])
def test_rejects_local_snapshot_without_current_release_binding(exports: _Exports, field: str, value: object) -> None:
    snapshot = {**_SNAPSHOT, field: value}
    with pytest.raises(IllmError) as caught:
        exports.verify(local_snapshot=snapshot)
    assert caught.value.code is (ErrorCode.TOOLCHAIN_MISMATCH if field == "verified_commit" else ErrorCode.INVALID_ARGUMENT)


@pytest.mark.parametrize(("field", "value", "message"), [
    ("name", _JOBS[0], "unexpected or duplicated"),
    ("id", 100, "unexpected or duplicated"),
    ("run_id", _RUN_ID + 1, "requested run and commit"),
    ("run_attempt", _ATTEMPT - 1, "another attempt"),
    ("head_sha", _OTHER_COMMIT, "requested run and commit"),
    ("run_url", None, "requested run and commit"),
    ("conclusion", "failure", "requested run and commit"),
])
def test_rejects_mismatched_matrix_job(exports: _Exports, field: str, value: object, message: str) -> None:
    jobs = json.loads(exports.jobs.read_bytes())
    jobs["jobs"][2][field] = value
    _json(exports.jobs, jobs)
    with pytest.raises(IllmError, match=message):
        exports.verify()


def test_rejects_incomplete_matrix(exports: _Exports) -> None:
    jobs = json.loads(exports.jobs.read_bytes())
    jobs["jobs"].pop()
    _json(exports.jobs, jobs)
    with pytest.raises(IllmError, match="all four jobs"):
        exports.verify()


@pytest.mark.parametrize(("step_index", "conclusion"), [(0, "skipped"), (1, "failure")])
def test_rejects_required_snapshot_or_upload_step(exports: _Exports, step_index: int, conclusion: str) -> None:
    jobs = json.loads(exports.jobs.read_bytes())
    jobs["jobs"][3]["steps"][step_index]["conclusion"] = conclusion
    _json(exports.jobs, jobs)
    with pytest.raises(IllmError, match=f"did not pass step {_STEPS[step_index]}"):
        exports.verify()


@pytest.mark.parametrize(("changes", "message"), [
    ({"expired": True}, "identity differs or has expired"),
    ({"id": 314}, "identity differs or has expired"),
    ({"name": f"v02-release-snapshot-v01-ci-linux-attempt-{_ATTEMPT - 1}"}, "identity differs or has expired"),
    ({"workflow_run": {"id": _RUN_ID + 1}}, "another run, repository or commit"),
    ({"digest": "sha256:" + "0" * 64}, "GitHub digest or length"),
])
def test_rejects_mismatched_github_artifact_metadata(exports: _Exports, changes: dict[str, Any], message: str) -> None:
    _replace(exports.linux[0], **changes)
    with pytest.raises(IllmError, match=message):
        exports.verify()


@pytest.mark.parametrize(("field", "value"), [
    ("run_attempt", _ATTEMPT - 1), ("profile", _PROFILES[0]),
    ("snapshot", {**_SNAPSHOT, "verified_commit": _OTHER_COMMIT}),
    ("snapshot", {**_SNAPSHOT, "manifest_digest": "e" * 64}),
    ("snapshot", {**_SNAPSHOT, "verification_digest": "f" * 64}),
    ("schema_version", True),
])
def test_rejects_repacked_wrong_receipt_with_matching_artifact_digest(exports: _Exports, field: str, value: object) -> None:
    metadata, archive = exports.linux
    _zip(archive, {_RECEIPT_NAME: canonical_json_bytes({**_receipt(_PROFILES[1]), field: value})})
    _pin_artifact(metadata, archive)
    with pytest.raises(IllmError, match="receipt differs"):
        exports.verify()


@pytest.mark.parametrize("case", ["bad ZIP", "corrupt deflate", "extra member", "wrong member", "oversized receipt"])
def test_rejects_malformed_archive_with_matching_artifact_digest(exports: _Exports, case: str) -> None:
    metadata, archive = exports.windows
    if case == "bad ZIP":
        archive.write_bytes(b"not a ZIP archive")
    elif case == "corrupt deflate":
        raw = bytearray(archive.read_bytes())
        # The fixture writes a single local header with no ZIP extra fields.
        start = 30 + len(_RECEIPT_NAME)
        raw[start] |= 0b110
        archive.write_bytes(raw)
    else:
        receipt = canonical_json_bytes(_receipt(_PROFILES[0]))
        files = {
            "extra member": {_RECEIPT_NAME: receipt, "extra": b"extra"},
            "wrong member": {f"other/{_RECEIPT_NAME}": receipt},
            "oversized receipt": {_RECEIPT_NAME: b" " * (65 * 1024)},
        }
        _zip(archive, files[case])
    _pin_artifact(metadata, archive)
    with pytest.raises(IllmError, match="invalid artifact ZIP|exactly one bounded receipt"):
        exports.verify()
