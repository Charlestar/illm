"""Read back the CPU, documentation and ledger members of a Schema 3 bundle."""

from __future__ import annotations

import sys
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from illm.canonical import sha256_bytes, sha256_json
from illm.domain.errors import ErrorCode, IllmError
from illm.reference_qualification import _digest
from illm.release_transport import _plain, _snapshot, _stat_identity
from illm.stateful_policy_budget_history import verify_policy_budget_history
from illm.stateful_policy_cpu_preflight import CPU_PROFILE_ORDER
from illm.stateful_policy_cpu_release_transport import _expanded_profile_root, _verify_cpu_tree_members
from illm.stateful_policy_release_documents import _json_object, _read_bounded, _verify_policy_release_document_members
from illm.stateful_policy_release_manifest import _verify_policy_manifest_references, inspect_policy_release_manifest
from illm.stateful_release import VERSION


_CHECKSUMS = "SHA256SUMS.json"
_OCCUPANCY = "qualification/occupancy"
_RECEIPT_PREFIX = f"{_OCCUPANCY}/receipts/"
_LEDGER = f"{_OCCUPANCY}/ledger.json"


def _require(condition: bool, message: str, *, code: ErrorCode = ErrorCode.INVALID_ARGUMENT) -> None:
    if not condition:
        raise IllmError(code, "policy release core: " + message)


def verify_policy_release_core(
    path: Path, *, expected_source_identity: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Verify available bundle members without qualifying or promoting the release."""
    try:
        return _verify_core(path, expected_source_identity)
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError, RecursionError) as exc:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "policy release core: invalid bundle members",
                        {"reason": str(exc)}) from exc


def _verify_core(path: Path, expected_source_identity: Mapping[str, str] | None) -> dict[str, Any]:
    path = _plain(path)
    _require(path.name == "manifest.json", "expected manifest.json")
    root = path.parent
    manifest_stat = path.lstat()
    inspection = inspect_policy_release_manifest(path, expected_source_identity=expected_source_identity)
    manifest = inspection["manifest"]
    _require(_plain(root / "COMPLETE").is_file() and not _plain(root / "INCOMPLETE").exists(),
             "bundle is incomplete or missing COMPLETE", code=ErrorCode.CAPTURE_INCOMPLETE)
    before = _snapshot(root, sys.maxsize)
    _require("COMPLETE" in before and "INCOMPLETE" not in before,
             "bundle is incomplete or missing COMPLETE", code=ErrorCode.CAPTURE_INCOMPLETE)
    _require(_stat_identity(manifest_stat) == _stat_identity(before["manifest.json"]), "manifest changed during verification")
    complete = _read_bounded(root / "COMPLETE", 65, label="policy release completion marker")
    _require(complete == (manifest["manifest_digest"] + "\n").encode("ascii"), "COMPLETE disagrees with manifest digest")
    checksums = _json_object(root / _CHECKSUMS, 4 * 1024**2)
    _require(checksums.keys() == before.keys() - {_CHECKSUMS} and all(_digest(pin) for pin in checksums.values()),
             "outer SHA256SUMS inventory differs from the bundle")
    pins = {"manifest.json": inspection["manifest_sha256"], "COMPLETE": sha256_bytes(complete)}
    _require(all(checksums[name] == pin for name, pin in pins.items()), "manifest or completion marker bytes differ from SHA256SUMS")

    source = manifest["source_identity"]
    profiles = root / "qualification/profiles"
    windows_id, linux_id = CPU_PROFILE_ORDER
    windows = _expanded_profile_root(profiles, windows_id)
    linux = _expanded_profile_root(profiles, linux_id)
    for profile in (windows, linux):
        package = _read_bounded(profile / "locks/pyproject.toml", 512 * 1024, label="policy release package metadata")
        toolchain = _json_object(profile / "toolchain.json", 4 * 1024**2)
        project = tomllib.loads(package.decode("utf-8")).get("project")
        packages = toolchain.get("installed_packages")
        if not isinstance(project, dict) or not isinstance(packages, dict):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "policy release core: invalid package metadata")
        _require(project.get("version") == VERSION and packages.get("illm") == VERSION,
                 "a development package cannot qualify for v0.2.0")
    rollback = root / "rollback"
    _require(not _plain(rollback / "local-only").exists(), "rollback inventory contains local-only")

    docs = _verify_policy_release_document_members(
        root, windows / "source-provenance.json", expected_source_identity=source,
    )
    _require(docs["documentation_digest"] == manifest["documentation_digest"],
             "documentation_digest differs from verified documents")
    pins.update({name: record["sha256"] for name, record in docs["documents"].items()})

    history = verify_policy_budget_history(
        root / _LEDGER, root / _OCCUPANCY / "receipts", expected_ledger_sha256=manifest["occupancy_ledger_sha256"],
    )
    ledger_pins = {name: Path(name).stem for name in before if name.startswith(_RECEIPT_PREFIX)}
    ledger_pins[_LEDGER] = history["ledger_sha256"]
    _require(ledger_pins.keys() == {name for name in before if name.startswith(_OCCUPANCY + "/")},
             "occupancy inventory has unexpected members")
    pins.update(ledger_pins)

    cpu, cpu_pins = _verify_cpu_tree_members(root, (windows, linux, rollback), before, expected_source_identity=source)
    checked_fields = _verify_policy_manifest_references(
        manifest, cpu["cpu_prerequisites"]["release_artifacts"], history["ledger_sha256"],
    )
    pins.update(cpu_pins)
    _require(all(checksums.get(name) == pin for name, pin in pins.items()), "outer SHA256SUMS differs from verified core bytes")
    after = _snapshot(root, sys.maxsize)
    _require(before.keys() == after.keys() and all(
        _stat_identity(info) == _stat_identity(after[name]) for name, info in before.items()
    ), "bundle members changed during verification")

    result = {
        "schema_version": 1, "report_kind": "illm-v02-policy-release-core-readback-v1",
        "scope": "policy-release-core-only", "status": "verified_core", "bundle_verified": False,
        "gpu_qualification_granted": False, "source_identity": source,
        "manifest_digest": manifest["manifest_digest"], "manifest_sha256": inspection["manifest_sha256"],
        "checked_manifest_fields": sorted((*checked_fields, "documentation_digest")),
        "verified_member_count": len(pins), "unverified_members": sorted(checksums.keys() - pins.keys()),
        "cpu_verification_digest": cpu["verification_digest"],
        "documentation_digest": docs["documentation_digest"],
        "occupancy": {name: history[name] for name in (
            "ledger_sha256", "coverage", "measured_attempt_count", "unknown_attempts", "conditional_remaining_ns",
            "remaining_ns", "gpu_authorized",
        )},
    }
    return {**result, "verification_digest": sha256_json(result)}
