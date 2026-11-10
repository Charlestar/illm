"""Read and join the CPU prerequisites of the policy-aware V0.2 release.

This is a scoped development checkpoint, not a release assembler. It verifies
the original sealed components with their own readers, never rewrites them, and
cannot grant global or GPU qualification.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Mapping

from illm.canonical import sha256_json
from illm.policy_cpu_numerical_contract import NumericalEvidenceError, plain_path
from illm.stateful_policy_gate_contract import (
    APPROVAL_SHA256,
    INPUT_MANIFEST_DIGEST,
    POLICY_PROFILE_RUNTIME_IDS,
    PROTOCOL_SHA256,
    REQUIRED_RESULT_AXES,
)
from illm.stateful_policy_qualification import verify_policy_stateful_profile_evidence
from illm.stateful_policy_rollback import verify_stateful_policy_rollback


REPORT_KIND = "illm-v02-policy-cpu-prerequisites-v1"
CPU_PROFILE_ORDER = ("state-machine-cpu-v1", "clean-room-release-v1")
_SOURCE_FIELDS = frozenset({"project_root_digest", "bootstrap_digest", "base_lock_digest"})
_VerifiedProfile = tuple[Path, Mapping[str, Any], Mapping[str, Any]]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise NumericalEvidenceError("CPU release prerequisites: " + message)


def verify_policy_cpu_prerequisites(
    *, windows_profile: Path, linux_profile: Path, rollback: Path,
    expected_source_identity: Mapping[str, str], include_release_artifacts: bool = False,
) -> dict[str, Any]:
    """Recompute CPU and rollback facts and optionally derive release references."""
    result, _, _ = _verify_policy_cpu_prerequisites(
        windows_profile=windows_profile, linux_profile=linux_profile, rollback=rollback,
        expected_source_identity=expected_source_identity, include_release_artifacts=include_release_artifacts,
    )
    return result


def _verify_policy_cpu_prerequisites(
    *, windows_profile: Path, linux_profile: Path, rollback: Path,
    expected_source_identity: Mapping[str, str], include_release_artifacts: bool,
) -> tuple[dict[str, Any], dict[str, _VerifiedProfile], tuple[Path, dict[str, Any]]]:
    """Keep verified member inventories in memory for the release packer."""
    _require(type(include_release_artifacts) is bool, "release artifact selection must be a boolean")
    expected = dict(expected_source_identity)
    _require(set(expected) == _SOURCE_FIELDS and all(
        type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None
        for value in expected.values()
    ), "expected source identity must contain all three SHA-256 digests")
    roots = tuple(plain_path(path) for path in (windows_profile, linux_profile, rollback))
    _require(all(not left.is_relative_to(right) for i, left in enumerate(roots)
                 for j, right in enumerate(roots) if i != j), "component roots must be separate")
    records: list[dict[str, Any]] = []
    verified_profiles: dict[str, _VerifiedProfile] = {}
    for profile_id, path in zip(CPU_PROFILE_ORDER, roots[:2], strict=True):
        profile, index = verify_policy_stateful_profile_evidence(path, expected_source_identity=expected)
        _require(profile["profile_id"] == profile_id and index["runtime_profile_id"] == POLICY_PROFILE_RUNTIME_IDS[profile_id],
                 "Windows/Linux profile placement or runtime differs")
        _require(profile["source_identity"] == expected and profile["protocol_sha256"] == PROTOCOL_SHA256
                 and profile["approval_sha256"] == APPROVAL_SHA256
                 and profile["input_manifest_digest"] == INPUT_MANIFEST_DIGEST, "profile authority differs")
        _require(profile["scope"] == "cpu-profile-only" and profile["evidence_mode"] == "formal"
                 and profile["result"] == "pass" and profile["qualification_tier"] == "unqualified"
                 and profile["global_qualification_granted"] is False
                 and profile["gpu_qualification_granted"] is False
                 and all(profile[axis] == "incomplete" and profile["cpu_results"][axis] == "pass"
                         for axis in REQUIRED_RESULT_AXES), "profile changes the scoped CPU/global evidence boundary")
        if include_release_artifacts:
            verified_profiles[profile_id] = (path, profile, index)
        records.append({
            "profile_id": profile_id, "runtime_profile_id": index["runtime_profile_id"],
            "profile_digest": profile["profile_digest"], "evidence_digest": profile["evidence_digest"],
            "environment_manifest_digest": profile["environment_manifest_digest"],
            "environment_id": profile["execution_binding"]["toolchain"]["environment_id"],
            "execution_binding_digest": profile["execution_binding_digest"],
            "policy_registry_digest": profile["policy_registry_digest"],
            "cpu_results": {axis: profile["cpu_results"][axis] for axis in REQUIRED_RESULT_AXES},
        })
    primary, cleanroom = records
    _require(all(primary[key] != cleanroom[key] for key in ("environment_id", "environment_manifest_digest")),
             "clean room must be a separate fresh environment")
    _require(primary["policy_registry_digest"] == cleanroom["policy_registry_digest"], "CPU policy registries differ")
    report = verify_stateful_policy_rollback(roots[2])
    _require(report["source_identity"] == expected and report["protocol_sha256"] == PROTOCOL_SHA256
             and report["current_toolchain_manifest_digest"] == primary["environment_manifest_digest"]
             and report["current_environment_id"] == primary["environment_id"]
             and report["execution_binding_digest"] == primary["execution_binding_digest"],
             "rollback did not use the primary CPU profile's source and environment")
    _require(report["evidence_mode"] == "release" and report["status"] == "pass"
             and report["qualification_status"] == "unqualified"
             and report["global_qualification_granted"] is False and report["gpu_qualification_granted"] is False,
             "rollback does not prove an actual scoped CPU rehearsal")
    result: dict[str, Any] = {
        "schema_version": 1, "report_kind": REPORT_KIND, "scope": "cpu-prerequisites-only", "status": "pass",
        "evidence_stage": "DEVELOPMENT_ONLY", "source_identity": expected,
        "protocol_sha256": PROTOCOL_SHA256, "approval_sha256": APPROVAL_SHA256,
        "input_manifest_digest": INPUT_MANIFEST_DIGEST, "profiles": records,
        "rollback": {
            "report_digest": report["report_digest"],
            # The rehearsal made its own candidate request, not the profile demo.
            "candidate_capture_manifest_digest": report["captures"]["candidate_c"]["manifest_digest"],
            "current_environment_id": report["current_environment_id"],
            "old_runtime_identity": report["old_runtime_identity"],
        },
        "qualification_tier": "unqualified", "global_qualification_granted": False,
        "gpu_qualification_granted": False, "release_candidate_created": False,
        **{axis: "incomplete" for axis in REQUIRED_RESULT_AXES},
    }
    if include_release_artifacts:
        from illm.stateful_policy_cpu_release_artifacts import _derive_policy_cpu_release_artifacts

        result["release_artifacts"] = _derive_policy_cpu_release_artifacts(
            verified_profiles, rollback_root=roots[2], rollback_report=report,
        )
    result["report_digest"] = sha256_json(result)
    return result, verified_profiles, (roots[2], report)
