"""Audit policy-aware V0.2 release admission without staging a candidate.

This entry point verifies available CPU, occupancy and GPU component evidence.
Full GPU qualification and release assembly remain gated. A valid refusal exits 2.
"""

from __future__ import annotations

import argparse
import sys
import tomllib
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Any, cast

from illm.canonical import canonical_json_text, sha256_bytes, sha256_json
from illm.domain.errors import IllmError
from illm.policy_cpu_numerical_contract import NumericalEvidenceError, plain_path
from illm.reference_qualification import SOURCE_FIELDS, _digest, _fs, _source_provenance
from illm.release_transport import TransportLimits, materialized_transport
from illm.stateful_policy_budget_preflight import evaluate_policy_budget_preflight
from illm.stateful_policy_cpu_preflight import CPU_PROFILE_ORDER, verify_policy_cpu_prerequisites
from illm.stateful_policy_cpu_release_transport import _cpu_release_component_roots, verify_policy_cpu_release_components
from illm.stateful_policy_gate_contract import (
    APPROVAL_SHA256, POLICY_GPU_DEFERRED_REASON, POLICY_GPU_PROFILE_ID, PROTOCOL_SHA256,
)
from illm.stateful_policy_gpu_components import _GIT_COMMIT, verify_policy_gpu_components
from illm.stateful_policy_gpu_process_archive import WORKER_SOURCE_PATH, PolicyGpuProcessEvidence
from illm.stateful_policy_qualification import CONTRACT_REVISION, PROFILE_KIND, SCHEMA_VERSION
from illm.stateful_policy_release_documents import _FROZEN_DIGESTS, _bound_document_snapshot, _json_object, _read_bounded
from illm.stateful_policy_release_manifest import inspect_policy_release_manifest
from illm.stateful_policy_release_spec import verify_frozen_v02_policy_spec_bytes
from illm.stateful_policy_rollback import REPORT_KIND as ROLLBACK_KIND, REPORT_SCHEMA_VERSION as ROLLBACK_SCHEMA_VERSION
from illm.stateful_qualification import _V02_VERSION
from illm.stateful_release import DOCUMENT_SOURCES, VERSION


REPORT_KIND = "illm-v02-policy-release-admission-v1"
_MAX_HEADER_BYTES = 512 * 1024


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise NumericalEvidenceError("policy release admission: " + message)


def _source_matches(header: Mapping[str, Any], expected: Mapping[str, str]) -> bool:
    identity = header.get("source_identity")
    if not isinstance(identity, dict) or identity.keys() != SOURCE_FIELDS or not all(_digest(value) for value in identity.values()):
        raise NumericalEvidenceError("policy release admission: component header lacks a complete source identity")
    return identity == expected


def _cpu_source_mismatches(roots: tuple[Path, Path, Path], expected: Mapping[str, str]) -> list[str]:
    """Use small declarations only to refuse stale inputs before the raw reads."""
    mismatches = []
    for profile_id, root in zip(CPU_PROFILE_ORDER, roots[:2], strict=True):
        profile = _json_object(root / "profile-result.json", _MAX_HEADER_BYTES)
        _require(type(profile.get("schema_version")) is int and profile["schema_version"] == SCHEMA_VERSION
                 and type(profile.get("contract_revision")) is int and profile["contract_revision"] == CONTRACT_REVISION
                 and profile.get("report_kind") == PROFILE_KIND and profile.get("profile_id") == profile_id,
                 "CPU slot requires the matching policy schema3 profile")
        if not _source_matches(profile, expected):
            mismatches.append(profile_id)
    rollback = _json_object(roots[2] / "rollback-report.json", _MAX_HEADER_BYTES)
    _require(type(rollback.get("schema_version")) is int and rollback["schema_version"] == ROLLBACK_SCHEMA_VERSION
             and rollback.get("report_kind") == ROLLBACK_KIND, "rollback slot requires policy rollback-v2 evidence")
    if not _source_matches(rollback, expected):
        mismatches.append("rollback-v2")
    return mismatches


def _package_version(source_root: Path, files: Mapping[str, str]) -> str:
    raw = _read_bounded(source_root / "pyproject.toml", _MAX_HEADER_BYTES)
    _require(sha256_bytes(raw) == files.get("pyproject.toml"), "package metadata changed after hashing source")
    project = tomllib.loads(raw.decode("utf-8"))["project"]
    version = project.get("version")
    if project.get("name") != "illm" or not isinstance(version, str) or _V02_VERSION.fullmatch(version) is None:
        raise NumericalEvidenceError("policy release admission: source must describe an iLLM V0.2 package")
    return version


def _bind_manifest_references(
    inspection: Mapping[str, Any], cpu: Mapping[str, Any], ledger_sha256: str,
) -> dict[str, Any]:
    manifest = inspection["manifest"]
    receipt = {
        "scope": "cpu-rollback-ledger-references-only", "manifest_digest": manifest["manifest_digest"],
        "manifest_sha256": inspection["manifest_sha256"], "bundle_verified": False,
    }
    if cpu["status"] != "verified":
        return {**receipt, "status": "not_checked", "reason": "cpu_prerequisite_source_mismatch", "checked_fields": []}

    artifacts = cpu["facts"]["release_artifacts"]
    profiles = [profile for profile in manifest["qualification_profiles"] if profile["profile_id"] in CPU_PROFILE_ORDER]
    _require(profiles == artifacts["qualification_profiles"],
             "release manifest CPU qualification profiles differ from verified evidence")
    fields = ("capture_manifest_digest", "capture_manifests", "primary_capture_identity", "rollback_report_digest")
    for field in fields:
        _require(manifest[field] == artifacts[field], f"release manifest {field} differs from verified evidence")
    _require(manifest["occupancy_ledger_sha256"] == ledger_sha256,
             "release manifest occupancy_ledger_sha256 differs from verified history")
    return {**receipt, "status": "matched", "checked_fields": sorted((*fields, "occupancy_ledger_sha256", "qualification_profiles")),
            "checked_profile_ids": sorted(CPU_PROFILE_ORDER)}


def evaluate_policy_release_admission(
    *, source_root: Path, occupancy_ledger: Path, occupancy_receipts: Path, expected_ledger_sha256: str,
    windows_profile: Path | None = None, linux_profile: Path | None = None, rollback: Path | None = None,
    cpu_components_root: Path | None = None,
    documentation_root: Path | None = None, gpu_profile: Path | None = None,
    gpu_components_root: Path | None = None, gpu_components_manifest_sha256: str | None = None,
    gpu_qualification_commit: str | None = None,
    gpu_process_root: Path | None = None, gpu_process_manifest_sha256: str | None = None,
    release_manifest: Path | None = None,
) -> dict[str, Any]:
    """Read source-bound evidence and explain why policy assembly cannot proceed."""
    individual_roots = (windows_profile, linux_profile, rollback)
    _require(
        all(root is not None for root in individual_roots) if cpu_components_root is None
        else all(root is None for root in individual_roots),
        "provide one expanded CPU components root or all three individual CPU and rollback roots",
    )
    _require((gpu_components_root is None) == (gpu_components_manifest_sha256 is None),
             "GPU components root and external manifest byte pin are both required")
    _require((gpu_components_root is None) == (gpu_qualification_commit is None),
             "GPU components require an independent qualification commit pin")
    if gpu_qualification_commit is not None:
        _require(isinstance(gpu_qualification_commit, str) and _GIT_COMMIT.fullmatch(gpu_qualification_commit) is not None,
                 "the qualification commit pin must be a full lowercase Git SHA")
    _require((gpu_process_root is None) == (gpu_process_manifest_sha256 is None),
             "GPU process root and external manifest byte pin are both required")
    _require(gpu_process_root is None or gpu_components_root is not None, "GPU process records require GPU components")
    source_root = plain_path(source_root)
    provenance = _source_provenance(source_root)
    expected = cast(dict[str, str], provenance["source_identity"])
    files = cast(dict[str, str], provenance["project_files"])
    process_evidence = None
    if gpu_process_root is not None and gpu_process_manifest_sha256 is not None:
        worker_source = files.get(WORKER_SOURCE_PATH)
        if not _digest(worker_source):
            raise NumericalEvidenceError("policy release admission: GPU worker source is absent from the source authority")
        process_evidence = PolicyGpuProcessEvidence(
            gpu_process_root, gpu_process_manifest_sha256, cast(str, worker_source),
            occupancy_ledger, occupancy_receipts, expected_ledger_sha256,
        )
    _require(all(files.get(path) == digest for path, digest in _FROZEN_DIGESTS.items()),
             "source protocol, approval or input snapshot differs from the frozen authority")
    version = _package_version(source_root, files)
    manifest_inspection = (inspect_policy_release_manifest(release_manifest, expected_source_identity=expected)
                           if release_manifest is not None else None)

    documentation: dict[str, Any] = {"status": "missing"}
    if documentation_root is None:
        spec_path = DOCUMENT_SOURCES["spec.md"]
        spec = _read_bounded(source_root / spec_path, _MAX_HEADER_BYTES)
        _require(sha256_bytes(spec) == files.get(spec_path), "SPEC changed after hashing source")
    else:
        documents, spec = _bound_document_snapshot(documentation_root, files)
        documentation = {"status": "source_matched", "documents": documents, "document_roles_digest": sha256_json(documents)}
    source_spec = {"status": "frozen", "sha256": sha256_bytes(spec)}
    try:
        verify_frozen_v02_policy_spec_bytes(spec)
    except IllmError as exc:
        source_spec.update(status="not_frozen", reason=exc.message)

    budget_preflight = evaluate_policy_budget_preflight(
        occupancy_ledger, occupancy_receipts, expected_ledger_sha256=expected_ledger_sha256,
    )
    history = budget_preflight["history"]
    if cpu_components_root is None:
        windows, linux, rollback_root = cast(tuple[Path, Path, Path], individual_roots)
        roots = (plain_path(_fs(windows)), plain_path(_fs(linux)), plain_path(_fs(rollback_root)))
    else:
        cpu_components_root = plain_path(_fs(cpu_components_root))
        for offered in (gpu_profile, gpu_components_root, gpu_process_root):
            if offered is not None:
                gpu_root = plain_path(_fs(offered))
                _require(not gpu_root.is_relative_to(cpu_components_root) and not cpu_components_root.is_relative_to(gpu_root),
                         "expanded CPU components and GPU roots must be separate")
        roots = _cpu_release_component_roots(cpu_components_root)
    _require(all(not left.is_relative_to(right) for i, left in enumerate(roots)
                 for j, right in enumerate(roots) if i != j), "CPU and rollback roots must be separate")
    mismatches = _cpu_source_mismatches(roots, expected)
    cpu: dict[str, Any]
    if mismatches:
        cpu = {"status": "source_mismatch", "mismatched_roles": mismatches, "report_digest": None}
    elif cpu_components_root is None:
        checked = verify_policy_cpu_prerequisites(
            windows_profile=roots[0], linux_profile=roots[1], rollback=roots[2], expected_source_identity=expected,
            include_release_artifacts=True,
        )
        cpu = {"status": "verified", "report_digest": checked["report_digest"], "facts": checked}
    else:
        stage = verify_policy_cpu_release_components(cpu_components_root, expected_source_identity=expected)
        checked = stage["cpu_prerequisites"]
        cpu = {"status": "verified", "report_digest": checked["report_digest"], "facts": checked,
               "expanded_components": {"scope": stage["scope"], "verification_digest": stage["verification_digest"]}}

    # A full profile offer is reserved for the eventual qualification reader.
    gpu = {"profile_id": POLICY_GPU_PROFILE_ID,
           "status": "missing" if gpu_profile is None else "rejected_unverified",
           "reason": POLICY_GPU_DEFERRED_REASON if gpu_profile is None else "policy_gpu_profile_reader_unavailable"}
    blockers = [POLICY_GPU_DEFERRED_REASON, "gpu_budget_unreconciled", "policy_gpu_profile_reader_unavailable",
                "policy_release_assembler_unavailable", "exact_commit_release_ci_unverified"]
    if mismatches:
        blockers.append("cpu_prerequisite_source_mismatch")
    if documentation_root is None:
        blockers.append("documentation_inventory_missing")
    if source_spec["status"] != "frozen":
        blockers.append("source_spec_not_frozen")
    if version != VERSION:
        blockers.append("source_package_not_final")
    result: dict[str, Any] = {
        "schema_version": 1, "report_kind": REPORT_KIND, "scope": "release-admission-only", "result": "no_go",
        "source_identity": expected, "source_package_version": version, "source_spec": source_spec,
        "protocol_sha256": PROTOCOL_SHA256, "approval_sha256": APPROVAL_SHA256,
        "cpu_prerequisites": cpu, "documentation": documentation, "gpu_profile": gpu,
        "budget": {"ledger_sha256": history["ledger_sha256"], "remaining_ns": budget_preflight["remaining_ns"],
                   "conditional_remaining_ns": history["conditional_remaining_ns"],
                   "unknown_attempt_count": len(history["unknown_attempts"]), "measured_attempt_count": history["measured_attempt_count"],
                   "unresolved_reasons": history["unresolved_reasons"], "preflight_digest": budget_preflight["preflight_digest"]},
        "blockers": blockers, "gpu_authorized": False, "candidate_sealable": False, "release_candidate_created": False,
    }
    if manifest_inspection is not None:
        result["release_manifest"] = _bind_manifest_references(manifest_inspection, cpu, history["ledger_sha256"])
    if gpu_components_root is not None and gpu_components_manifest_sha256 is not None:
        components_root = plain_path(_fs(gpu_components_root))
        _require(all(not components_root.is_relative_to(path) and not path.is_relative_to(components_root) for path in roots),
                 "GPU components, CPU and rollback roots must be separate")
        components = verify_policy_gpu_components(
            components_root, manifest_sha256=gpu_components_manifest_sha256,
            expected_source_identity=expected, v01_release_root=source_root / "release" / "v0.1.0",
            process_evidence=process_evidence, expected_git_commit=gpu_qualification_commit,
        )
        result["gpu_components"] = {name: components[name] for name in (
            "scope", "verification_digest", "components_result", "hard_gate_result", "sequence_compatibility",
            "legacy_elementwise_compatibility", "benchmark_report_digests", "remaining_gpu_gates",
            "git_commit", "git_commit_binding",
        )}
        if components["components_result"] != "pass":
            blockers.append("gpu_component_readback_" + components["components_result"])
        if "process_records" in components:
            result["gpu_components"]["process_records"] = {name: components["process_records"][name] for name in (
                "verification_digest", "recorded_process_isolation_consistent", "worker_count", "occupancy",
            )}
    result["admission_digest"] = sha256_json(result)
    return result


def main(argv: Sequence[str] | None = None, *, default_source_root: Path | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=default_source_root, required=default_source_root is None)
    for name in ("windows-profile", "linux-profile", "rollback"):
        parser.add_argument(f"--{name}", type=Path, help="Individual evidence path, used with the other two individual paths")
    parser.add_argument("--cpu-components-root", type=Path, help="Expanded policy-pack-cpu directory")
    parser.add_argument("--cpu-transport", type=Path, help="Compressed policy-pack-cpu archive")
    parser.add_argument("--cpu-transport-manifest-sha256", help="Independent SHA-256 of the CPU transport manifest")
    parser.add_argument("--max-expanded-bytes", type=int, help="Maximum expanded bytes for the CPU transport")
    parser.add_argument("--max-packed-bytes", type=int, help="Maximum compressed part bytes for the CPU transport")
    parser.add_argument("--scratch-parent", type=Path, help="Existing parent for the temporary CPU transport restoration")
    for name in ("occupancy-ledger", "occupancy-receipts"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--ledger-sha256", required=True)
    parser.add_argument("--documentation-root", type=Path)
    parser.add_argument("--release-manifest", type=Path, help="Schema 3 manifest for CPU, rollback and ledger reference checks")
    parser.add_argument("--gpu-profile", type=Path, help="An offered GPU evidence slot. No file is opened without a reader.")
    parser.add_argument("--gpu-components", type=Path, help="Read the archived numerical, environment and benchmark components")
    parser.add_argument("--gpu-components-manifest-sha256", help="External pin for the GPU component manifest bytes")
    parser.add_argument("--gpu-qualification-commit", help="External full Git SHA of the source used for GPU qualification")
    parser.add_argument("--gpu-process", type=Path, help="Read worker records for the supplied GPU components")
    parser.add_argument("--gpu-process-manifest-sha256", help="External pin for the GPU process manifest bytes")
    args = parser.parse_args(argv)
    try:
        transport_options = (args.cpu_transport_manifest_sha256, args.max_expanded_bytes, args.max_packed_bytes, args.scratch_parent)
        with ExitStack() as scratch:
            cpu_root = args.cpu_components_root
            if args.cpu_transport is not None:
                _require(all(option is not None for option in transport_options),
                         "CPU transport requires its manifest byte pin, both byte limits and a scratch parent")
                _require(all(path is None for path in (cpu_root, args.windows_profile, args.linux_profile, args.rollback)),
                         "CPU transport cannot be combined with expanded or individual CPU roots")
                cpu_root = scratch.enter_context(materialized_transport(
                    args.cpu_transport, manifest_sha256=args.cpu_transport_manifest_sha256,
                    limits=TransportLimits(args.max_expanded_bytes, args.max_packed_bytes),
                    scratch_parent=args.scratch_parent,
                ))
            else:
                _require(all(option is None for option in transport_options), "CPU transport options require --cpu-transport")
            result = evaluate_policy_release_admission(
                source_root=args.source_root, windows_profile=args.windows_profile, linux_profile=args.linux_profile,
                rollback=args.rollback, occupancy_ledger=args.occupancy_ledger, occupancy_receipts=args.occupancy_receipts,
                cpu_components_root=cpu_root,
                expected_ledger_sha256=args.ledger_sha256, documentation_root=args.documentation_root, gpu_profile=args.gpu_profile,
                gpu_components_root=args.gpu_components, gpu_components_manifest_sha256=args.gpu_components_manifest_sha256,
                gpu_qualification_commit=args.gpu_qualification_commit,
                gpu_process_root=args.gpu_process, gpu_process_manifest_sha256=args.gpu_process_manifest_sha256,
                release_manifest=args.release_manifest,
            )
    except (OSError, ValueError, TypeError, KeyError, IllmError) as exc:
        print(canonical_json_text({"status": "invalid_input", "error": str(exc), "candidate_sealable": False}), file=sys.stderr)
        return 1
    print(canonical_json_text(result))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
