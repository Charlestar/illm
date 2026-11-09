"""Join byte-pinned GPU worker records, raw pack outputs and recorded occupancy."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any, cast

from illm.canonical import sha256_bytes, sha256_json
from illm.policy_cpu_numerical_contract import NumericalEvidenceError, plain_path, strict_json
from illm.reference_qualification import SOURCE_FIELDS, _digest, _fs
from illm.stateful_policy_gate_contract import PROTOCOL_SHA256
from illm.stateful_policy_gpu_process_occupancy import verify_policy_process_occupancy
from illm.stateful_policy_gpu_process_records import WORKER_SLOTS, verify_recorded_processes
from illm.stateful_policy_release_documents import _read_bounded


ARCHIVE_KIND = "illm-v02-policy-gpu-process-archive-v1"
WORKER_SOURCE_PATH = "src/illm/stateful_policy_gpu_worker.py"
_COMMIT = re.compile(r"[0-9a-f]{40}")
_MANIFEST_FIELDS = {
    "schema_version", "report_kind", "protocol_sha256", "stage", "source_identity", "git_commit",
    "gpu_components_manifest_sha256", "toolchain_manifest_digest", "occupancy_attempt_id", "occupancy_receipt_sha256",
    "supervisor", "workers",
}


@dataclass(frozen=True, slots=True)
class PolicyGpuProcessEvidence:
    """External pins and receipt locations for an optional component readback."""

    root: Path
    manifest_sha256: str
    worker_source_sha256: str
    occupancy_ledger: Path
    occupancy_receipts: Path
    ledger_sha256: str


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise NumericalEvidenceError("GPU process archive: " + message)


def _directory(path: Path, expected: set[str]) -> Path:
    path = plain_path(_fs(path))
    _require(path.is_dir() and {item.name for item in islice(path.iterdir(), len(expected) + 1)} == expected,
             f"{path.name} directory inventory differs")
    return path


def _pinned(path: Path, pin: object, limit: int) -> bytes:
    _require(_digest(pin), f"{path.name} requires a byte SHA-256 pin")
    raw = _read_bounded(path, limit, label="GPU process archive")
    _require(sha256_bytes(raw) == pin, f"{path.name} bytes differ from the pin")
    return raw


def verify_policy_gpu_process_archive(
    root: Path, *, manifest_sha256: str, expected_source_identity: Mapping[str, str], expected_git_commit: str,
    expected_components_manifest_sha256: str, expected_toolchain_manifest_digest: str, expected_worker_source_sha256: str,
    expected_launch_paths: Mapping[str, str], expected_outputs: Mapping[str, Mapping[str, str]],
    occupancy_ledger: Path, occupancy_receipts: Path,
    expected_ledger_sha256: str,
) -> dict[str, Any]:
    """Verify agreement of recorded facts using independent archive and source pins."""
    source = dict(expected_source_identity)
    _require(source.keys() == SOURCE_FIELDS and all(_digest(value) for value in source.values()),
             "an independently supplied source identity is required")
    _require(isinstance(expected_git_commit, str) and _COMMIT.fullmatch(expected_git_commit) is not None,
             "an independently supplied Git commit identity is required")
    _require(all(_digest(value) for value in (expected_components_manifest_sha256, expected_toolchain_manifest_digest,
                                              expected_worker_source_sha256, expected_ledger_sha256)),
             "external component, worker, toolchain and ledger pins are required")
    root = _directory(root, {"manifest.json", "logs"})
    manifest = strict_json(_pinned(root / "manifest.json", manifest_sha256, 256 * 1024), label="GPU process manifest")
    if not isinstance(manifest, dict) or manifest.keys() != _MANIFEST_FIELDS:
        raise NumericalEvidenceError("GPU process archive: manifest fields differ")
    _require(type(manifest["schema_version"]) is int and manifest["schema_version"] == 1
             and manifest["report_kind"] == ARCHIVE_KIND and manifest["stage"] == "gpu-correctness"
             and manifest["protocol_sha256"] == PROTOCOL_SHA256, "manifest schema, stage or protocol differs")
    _require(manifest["source_identity"] == source and manifest["git_commit"] == expected_git_commit
             and manifest["gpu_components_manifest_sha256"] == expected_components_manifest_sha256
             and manifest["toolchain_manifest_digest"] == expected_toolchain_manifest_digest,
             "manifest source, commit, components or toolchain binding differs")
    workers = manifest["workers"]
    _require(isinstance(workers, list) and len(workers) == len(WORKER_SLOTS), "worker coverage differs")
    slot_ids = tuple("-".join(slot) for slot in WORKER_SLOTS)
    logs = _directory(root / "logs", {f"{slot}.{suffix}" for slot in slot_ids for suffix in ("stdout.json", "stderr.log")})
    worker_reports = {}
    for slot, row in zip(slot_ids, workers, strict=True):
        if not isinstance(row, dict):
            raise NumericalEvidenceError("GPU process archive: worker record is not an object")
        stdout = _pinned(logs / f"{slot}.stdout.json", row.get("stdout_sha256"), 128 * 1024)
        _pinned(logs / f"{slot}.stderr.log", row.get("stderr_sha256"), 512 * 1024)
        worker_reports[slot] = strict_json(stdout, label=f"{slot} stdout")
    records = verify_recorded_processes(
        manifest["supervisor"], workers, worker_reports=worker_reports, expected_outputs=expected_outputs,
        expected_worker_source_sha256=expected_worker_source_sha256,
        expected_toolchain_manifest_digest=expected_toolchain_manifest_digest,
    )
    supervisor = cast(dict[str, Any], records["supervisor"])
    _require(expected_launch_paths == {name: supervisor[name] for name in ("project_root", "python_executable")},
             "supervisor launch paths differ from the locked toolchain")
    occupancy = verify_policy_process_occupancy(
        occupancy_ledger, occupancy_receipts, expected_ledger_sha256=expected_ledger_sha256,
        attempt_id=manifest["occupancy_attempt_id"], receipt_sha256=manifest["occupancy_receipt_sha256"],
        clock_domain=supervisor["clock_domain"], started_ns=supervisor["started_ns"], ended_ns=supervisor["ended_ns"],
    )
    result: dict[str, Any] = {
        **records, "schema_version": 1, "scope": "gpu-process-records-only", "status": "pass",
        "manifest_sha256": manifest_sha256, "source_identity": source, "git_commit": expected_git_commit,
        "gpu_components_manifest_sha256": expected_components_manifest_sha256,
        "toolchain_manifest_digest": expected_toolchain_manifest_digest, "worker_source_sha256": expected_worker_source_sha256,
        "occupancy": occupancy, "runtime_provenance_verified": False, "process_independence_verified": False,
        "gpu_authorized": False, "gpu_qualification_granted": False,
    }
    result["verification_digest"] = sha256_json(result)
    return result
