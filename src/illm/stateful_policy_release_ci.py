"""Verify supplied GitHub Actions exports against a locally verified release."""

from __future__ import annotations

import io
import re
import zipfile
import zlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from illm.canonical import canonical_json_bytes, sha256_bytes, sha256_json
from illm.domain.errors import ErrorCode, IllmError
from illm.policy_cpu_numerical_contract import strict_json
from illm.reference_qualification import _digest
from illm.stateful_policy_release_documents import _json_object, _read_bounded
from illm.stateful_release import TAG


_WORKFLOW_PATH = ".github/workflows/cpu.yml"
_WORKFLOW_NAME = "reference-cpu-clean-room"
_SNAPSHOT_STEP = "Verify V0.2 bundle and bind final V0.2 to the event commit"
_UPLOAD_STEP = "Upload V0.2 release snapshot"
_PROFILES = ("v01-ci-windows", "v01-ci-linux")
_JOBS = {
    "legacy-format-contract (windows-latest)", "legacy-format-contract (ubuntu-latest)",
    *(f"reference ({profile})" for profile in _PROFILES),
}
_ARCHIVE_MEMBER = "v02-release-ci.json"
_METADATA_LIMIT = 512 * 1024
_ARTIFACT_LIMIT = 64 * 1024
_SNAPSHOT_FIELDS = {
    "status", "release_tag", "released_metadata", "source_binding", "git_tag_verified",
    "manifest_digest", "verification_digest", "verified_commit",
}


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "V0.2 release CI: " + reason)


def _positive_int(value: object) -> bool:
    return type(value) is int and value > 0


def _verified_commit(snapshot: Mapping[str, Any]) -> str:
    commit = snapshot.get("verified_commit")
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise IllmError(ErrorCode.TOOLCHAIN_MISMATCH, "V0.2 release CI requires a full verified commit")
    _require(snapshot.keys() == _SNAPSHOT_FIELDS and snapshot["status"] == "pass"
             and snapshot["source_binding"] == "current" and snapshot["release_tag"] == TAG
             and snapshot["released_metadata"] is True and snapshot["git_tag_verified"] is False
             and _digest(snapshot["manifest_digest"]) and _digest(snapshot["verification_digest"]),
             "local snapshot does not verify the released bundle for the current commit")
    return commit


def _verify_run(run: Mapping[str, Any], *, repository: str, run_id: int, attempt: int, commit: str) -> int:
    path = run.get("path")
    _require(type(run.get("id")) is int and run["id"] == run_id
             and type(run.get("run_attempt")) is int and run["run_attempt"] == attempt
             and run.get("head_sha") == commit and run.get("event") == "push"
             and run.get("name") == _WORKFLOW_NAME and isinstance(path, str) and path.split("@", 1)[0] == _WORKFLOW_PATH
             and run.get("status") == "completed" and run.get("conclusion") == "success",
             "run is not the requested successful workflow attempt on the release commit")
    repo = run.get("repository")
    head_repo = run.get("head_repository")
    if not isinstance(repo, dict) or not isinstance(head_repo, dict):
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "V0.2 release CI: run repository metadata is missing")
    repo_id = repo.get("id")
    _require(_positive_int(repo_id) and type(head_repo.get("id")) is int and head_repo["id"] == repo_id
             and repo.get("full_name") == head_repo.get("full_name") == repository,
             "run or head repository differs from the release repository")
    return cast(int, repo_id)


def _verify_jobs(jobs: Mapping[str, Any], *, repository: str, run_id: int, attempt: int, commit: str) -> dict[str, int]:
    records = jobs.get("jobs")
    _require(type(jobs.get("total_count")) is int and jobs["total_count"] == len(_JOBS)
             and isinstance(records, list) and len(records) == len(_JOBS), "expected all four jobs from one attempt")
    run_url = f"https://api.github.com/repos/{repository}/actions/runs/{run_id}"
    matched: dict[str, int] = {}
    for job in cast(list[object], records):
        if not isinstance(job, dict) or not isinstance(job.get("name"), str):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "V0.2 release CI: malformed job record")
        name, job_id = job["name"], job.get("id")
        _require(name in _JOBS and name not in matched and _positive_int(job_id) and job_id not in matched.values(),
                 "job identities are unexpected or duplicated")
        job_url = job.get("run_url")
        _require(type(job.get("run_id")) is int and job["run_id"] == run_id
                 and isinstance(job_url, str) and job_url.lower() == run_url.lower() and job.get("head_sha") == commit
                 and job.get("status") == "completed" and job.get("conclusion") == "success",
                 f"{name} did not pass for the requested run and commit")
        if "run_attempt" in job:
            _require(type(job["run_attempt"]) is int and job["run_attempt"] == attempt, f"{name} is from another attempt")
        if name.startswith("reference ("):
            steps = job.get("steps")
            _require(isinstance(steps, list) and all(isinstance(step, dict) for step in steps), f"{name} lacks step metadata")
            for required in (_SNAPSHOT_STEP, _UPLOAD_STEP):
                matching = [step for step in cast(list[dict[str, Any]], steps) if step.get("name") == required]
                _require(len(matching) == 1 and matching[0].get("status") == "completed"
                         and matching[0].get("conclusion") == "success", f"{name} did not pass step {required}")
        matched[name] = cast(int, job_id)
    return matched


def _read_snapshot_archive(archive: Path, artifact: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    raw = _read_bounded(archive, _ARTIFACT_LIMIT, label="V0.2 CI artifact ZIP")
    pin = sha256_bytes(raw)
    _require(artifact.get("digest") == "sha256:" + pin and type(artifact.get("size_in_bytes")) is int
             and artifact["size_in_bytes"] == len(raw), "artifact ZIP differs from the GitHub digest or length")
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as zipped:
            members = zipped.infolist()
            _require(len(members) == 1 and members[0].orig_filename == _ARCHIVE_MEMBER
                     and 0 < members[0].file_size <= _ARTIFACT_LIMIT, "artifact ZIP must contain exactly one bounded receipt")
            with zipped.open(members[0]) as stream:
                receipt = strict_json(stream.read(_ARTIFACT_LIMIT + 1), label="V0.2 release snapshot receipt")
    except (zipfile.BadZipFile, RuntimeError, EOFError, ValueError, zlib.error) as exc:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "V0.2 release CI: invalid artifact ZIP or receipt") from exc
    if not isinstance(receipt, dict):
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "V0.2 release CI: receipt is not a JSON object")
    return receipt, pin


def verify_policy_release_ci(
    *, run_metadata: Path, jobs_metadata: Path, windows_artifact: tuple[Path, Path], linux_artifact: tuple[Path, Path],
    repository: str, run_id: int, run_attempt: int, local_snapshot: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare operator-exported run, attempt jobs and artifact ZIPs to the release readback."""
    commit = _verified_commit(local_snapshot)
    _require(isinstance(repository, str) and bool(re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository))
             and _positive_int(run_id) and _positive_int(run_attempt), "repository, run ID or attempt is invalid")
    run = _json_object(run_metadata, _METADATA_LIMIT)
    repo_id = _verify_run(run, repository=repository, run_id=run_id, attempt=run_attempt, commit=commit)
    jobs = _verify_jobs(_json_object(jobs_metadata, _METADATA_LIMIT), repository=repository,
                        run_id=run_id, attempt=run_attempt, commit=commit)
    receipts: dict[str, Any] = {}
    artifact_ids: set[int] = set()
    for profile, (metadata, archive) in zip(_PROFILES, (windows_artifact, linux_artifact), strict=True):
        artifact = _json_object(metadata, _METADATA_LIMIT)
        artifact_id, linked = artifact.get("id"), artifact.get("workflow_run")
        expected_name = f"v02-release-snapshot-{profile}-attempt-{run_attempt}"
        _require(_positive_int(artifact_id) and artifact_id not in artifact_ids and artifact.get("name") == expected_name
                 and artifact.get("expired") is False, f"{profile} artifact identity differs or has expired")
        _require(isinstance(linked, dict) and type(linked.get("id")) is int and linked["id"] == run_id
                 and type(linked.get("repository_id")) is int and type(linked.get("head_repository_id")) is int
                 and linked["repository_id"] == linked["head_repository_id"] == repo_id and linked.get("head_sha") == commit,
                 f"{profile} artifact comes from another run, repository or commit")
        receipt, pin = _read_snapshot_archive(archive, artifact)
        expected = {"schema_version": 1, "repository": repository, "run_id": run_id, "run_attempt": run_attempt,
                    "profile": profile, "snapshot": local_snapshot}
        _require(canonical_json_bytes(receipt) == canonical_json_bytes(expected),
                 f"{profile} receipt differs from the requested run, attempt, profile or local release snapshot")
        artifact_ids.add(cast(int, artifact_id))
        receipts[profile] = {"artifact_id": artifact_id, "archive_sha256": pin, "receipt_digest": sha256_json(receipt)}
    result = {
        "schema_version": 1, "report_kind": "illm-v02-policy-release-ci-readback-v1", "status": "pass",
        "scope": "supplied-github-actions-exports", "repository": repository, "workflow_path": _WORKFLOW_PATH,
        "run_id": run_id, "run_attempt": run_attempt, "verified_commit": commit, "manifest_digest": local_snapshot["manifest_digest"],
        "verification_digest": local_snapshot["verification_digest"], "job_ids": jobs, "artifacts": receipts,
    }
    return {**result, "report_digest": sha256_json(result)}
