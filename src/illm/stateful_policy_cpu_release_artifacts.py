"""Project release references from already verified policy-aware CPU profiles."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from illm.canonical import sha256_bytes, sha256_json
from illm.capture.policy_streaming import MANIFEST_FILE, _ARCHIVE_FILE_LIMITS
from illm.domain.errors import IllmError
from illm.policy_cpu_numerical_contract import (
    NumericalEvidenceError,
    TINY_SPEC_ID,
    TINY_WEIGHTS_DIGEST,
    strict_json,
)
from illm.reference_qualification import SOURCE_FIELDS, _digest
from illm.stateful_policy_gate_contract import (
    CAPTURE_CAPABILITIES,
    CAPTURE_EVENT_CATALOG,
    CAPTURE_EVENT_ENVELOPE_VERSION,
    CAPTURE_MANIFEST_SCHEMA_VERSION,
    POLICY_CPU_PROFILE_IDS,
    POLICY_PROFILE_RUNTIME_IDS,
    PROTOCOL_SHA256,
    REQUIRED_POLICY_CAPTURE_IDS,
)
from illm.stateful_policy_release_documents import _read_bounded
from illm.stateful_policy_rollback import CAPTURE_PATHS
from illm.stateful_release import MAX_FILE_BYTES, PRIMARY


_REPORT_KIND = "illm-v02-policy-cpu-release-artifacts-v2"
_PROFILE_DIGEST_FIELDS = (
    "profile_digest", "evidence_digest", "environment_manifest_digest", "execution_binding_digest",
)
_EVENTS_FILE = "events.jsonl"
_TEST_FILES = {
    "junit_sha256": ("policy-cpu/junit.xml", MAX_FILE_BYTES),
    "quality_sha256": ("policy-cpu/quality.json", 512 * 1024),
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise NumericalEvidenceError("CPU release artifacts: " + message)


def _pinned_bytes(root: Path, files: Mapping[str, Any], relative: str, limit: int) -> tuple[bytes, str]:
    pin = files.get(relative)
    _require(_digest(pin), f"verified index lacks a SHA-256 pin for {relative}")
    try:
        raw = _read_bounded(root / relative, limit, label="CPU release artifact")
    except (OSError, IllmError, ValueError) as exc:
        raise NumericalEvidenceError(f"CPU release artifacts: cannot safely read {relative}: {exc}") from exc
    _require(bool(raw) and sha256_bytes(raw) == pin, f"bytes differ from the verified index for {relative}")
    return raw, cast(str, pin)


def _capture_reference(
    root: Path, files: Mapping[str, Any], relative: str, binding_digest: str,
) -> tuple[str, dict[str, Any]]:
    raw, _ = _pinned_bytes(root, files, f"{relative}/{MANIFEST_FILE}", _ARCHIVE_FILE_LIMITS[MANIFEST_FILE])
    _, event_pin = _pinned_bytes(root, files, f"{relative}/{_EVENTS_FILE}", _ARCHIVE_FILE_LIMITS[_EVENTS_FILE])
    manifest = strict_json(raw, label=f"CPU release capture manifest {relative}")
    _require(
        type(manifest) is dict and type(manifest.get("schema_version")) is int
        and manifest["schema_version"] == CAPTURE_MANIFEST_SCHEMA_VERSION
        and manifest.get("finalized") is True and manifest.get("replayable") is True
        and manifest.get("non_replayable_reasons") == []
        and type(manifest.get("critical_event_drop_count")) is int and manifest["critical_event_drop_count"] == 0
        and type(manifest.get("event_envelope_version")) is int
        and manifest["event_envelope_version"] == CAPTURE_EVENT_ENVELOPE_VERSION
        and manifest.get("event_catalog") == CAPTURE_EVENT_CATALOG
        and manifest.get("capabilities") == list(CAPTURE_CAPABILITIES)
        and manifest.get("protocol_sha256") == PROTOCOL_SHA256
        and manifest.get("execution_binding_digest") == binding_digest,
        f"capture {relative} differs from the complete, source-bound R0 contract",
    )
    digest = manifest.get("manifest_digest")
    _require(
        _digest(digest) and digest == sha256_json({key: value for key, value in manifest.items() if key != "manifest_digest"}),
        f"capture {relative} canonical manifest digest differs",
    )
    identity, members = manifest.get("identity"), manifest.get("files")
    _require(
        type(identity) is dict and identity.get("model_spec_id") == TINY_SPEC_ID
        and identity.get("weights_digest") == TINY_WEIGHTS_DIGEST,
        f"capture {relative} does not bind the Tiny model and weights",
    )
    _require(
        type(members) is dict and members.get(_EVENTS_FILE) == event_pin
        and _digest(manifest.get("memory_plan_digest")) and _digest(manifest.get("sampling_spec_digest")),
        f"capture {relative} event, MemoryPlan or sampling digest differs",
    )
    return cast(str, digest), {
        "model_spec_id": identity["model_spec_id"], "weights_digest": identity["weights_digest"],
        "memory_plan_digest": manifest["memory_plan_digest"], "sampling_spec_digest": manifest["sampling_spec_digest"],
        "event_stream_sha256": event_pin, "event_catalog": manifest["event_catalog"],
        "event_envelope_version": manifest["event_envelope_version"], "capabilities": manifest["capabilities"],
    }


def _derive_policy_cpu_release_artifacts(
    profiles: Mapping[str, tuple[Path, Mapping[str, Any], Mapping[str, Any]]],
    *, rollback_root: Path, rollback_report: Mapping[str, Any],
) -> dict[str, Any]:
    """Re-pin relevant bytes against the rederived indexes before exporting references."""
    _require(profiles.keys() == POLICY_CPU_PROFILE_IDS, "both verified CPU profiles are required")
    primary_root, primary, primary_index = profiles[PRIMARY]
    source = primary.get("source_identity")
    _require(
        isinstance(source, Mapping) and source.keys() == SOURCE_FIELDS and all(_digest(value) for value in source.values()),
        "primary source identity is incomplete",
    )
    components = primary.get("components")
    _require(isinstance(components, Mapping) and _digest(components.get("learning")), "primary learning digest is missing")
    rollback_report_digest = rollback_report.get("report_digest")
    _require(_digest(rollback_report_digest), "verified rollback report digest is missing")
    references = []
    tests = {}
    for profile_id in sorted(profiles):
        root, profile, index = profiles[profile_id]
        runtime_id = POLICY_PROFILE_RUNTIME_IDS[profile_id]
        _require(
            profile.get("profile_id") == profile_id and profile.get("source_identity") == source
            and index.get("runtime_profile_id") == runtime_id
            and all(_digest(profile.get(field)) for field in _PROFILE_DIGEST_FIELDS),
            f"verified profile identity differs for {profile_id}",
        )
        files = index.get("files")
        _require(isinstance(files, Mapping), f"verified index file pins are missing for {profile_id}")
        references.append({
            "profile_id": profile_id,
            "runtime_profile_id": runtime_id,
            **{field: profile[field] for field in _PROFILE_DIGEST_FIELDS},
        })
        tests[profile_id] = {
            field: _pinned_bytes(root, cast(Mapping[str, str], files), relative, limit)[1]
            for field, (relative, limit) in _TEST_FILES.items()
        }
    binding = primary["execution_binding_digest"]
    captures = {
        capture_id: _capture_reference(
            primary_root, primary_index["files"], f"exercise/captures/{capture_id}", binding,
        )[0]
        for capture_id in REQUIRED_POLICY_CAPTURE_IDS
    }
    # Rollback runs a fresh primary request. The profile exercise success is
    # a separate lifecycle capture, even when both use the same execution binding.
    rollback_path = CAPTURE_PATHS["candidate_c"]
    primary_digest, primary_identity = _capture_reference(
        rollback_root, rollback_report["files"], rollback_path, binding,
    )
    _require(rollback_report["captures"].get("candidate_c") == {
        "relative_path": rollback_path, "schema_version": CAPTURE_MANIFEST_SCHEMA_VERSION,
        "manifest_digest": primary_digest, "memory_plan_digest": primary_identity["memory_plan_digest"],
    }, "release primary capture differs from the verified rollback receipt")
    result = {
        "schema_version": 2,
        "report_kind": _REPORT_KIND,
        "scope": "cpu-release-artifacts-only",
        "source_identity": dict(cast(Mapping[str, str], source)),
        "qualification_profiles": references,
        "capture_manifests": captures,
        "capture_manifest_digest": primary_digest,
        "primary_capture_identity": primary_identity,
        "test_artifacts": tests,
        "rollback_report_digest": rollback_report_digest,
        "learning_digest": cast(Mapping[str, str], components)["learning"],
    }
    return {**result, "artifacts_digest": sha256_json(result)}
