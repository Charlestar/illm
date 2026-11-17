"""Validate the identity references in a policy-aware V0.2 release manifest."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from illm.canonical import sha256_bytes, sha256_json
from illm.domain.errors import ErrorCode, IllmError
from illm.policy_cpu_numerical_contract import (
    NumericalEvidenceError, TINY_ORACLE_MANIFEST_DIGEST, TINY_SPEC_ID, TINY_WEIGHTS_DIGEST, strict_json,
)
from illm.reference_qualification import SOURCE_FIELDS, _digest
from illm.stateful_policy_cpu_preflight import CPU_PROFILE_ORDER
from illm.stateful_policy_gate_contract import (
    APPROVAL_SHA256, CAPTURE_CAPABILITIES, CAPTURE_EVENT_CATALOG, CAPTURE_EVENT_ENVELOPE_VERSION,
    INPUT_MANIFEST_DIGEST, METRIC_REGISTRY_DIGEST, POLICY_PROFILE_RUNTIME_IDS, PROTOCOL_SHA256,
    REAL_GOLDEN_REPORT_DIGESTS, REAL_POLICY_MODEL_AUTHORITIES, REQUIRED_POLICY_CAPTURE_IDS, REQUIRED_RESULT_AXES,
    V01_REAL_PROFILE_EVIDENCE_DIGEST,
)
from illm.stateful_policy_qualification import policy_registry_snapshot
from illm.stateful_policy_release_documents import _read_bounded
from illm.stateful_release import BENCHMARKS, PRIMARY, TAG, VERSION


SCHEMA_VERSION = 3
REPORT_KIND = "illm-v02-policy-release-v1"
MAX_MANIFEST_BYTES = 512 * 1024

_ARTIFACT_DIGESTS = {
    "occupancy_ledger_sha256", "capture_manifest_digest", "numerical_report_digest", "rollback_report_digest",
    "documentation_digest", "test_report_digest",
}
_MANIFEST_FIELDS = {
    "schema_version", "report_kind", "release_version", "release_tag", "spec_status", "release_stage",
    "qualification_tier", "performance_outcome", "lts_state", "source_identity", "protocol_sha256",
    "cpu_approval_sha256", "policy_registry_digest", "input_manifest_digest", "oracle_digests", "metric_registry_digest",
    "primary_profile_id", "qualification_profiles", "capture_manifests", "primary_capture_identity",
    "real_model_identities", "numerical_result_axes", "benchmark_report_digests", "manifest_digest", *_ARTIFACT_DIGESTS,
}
_PROFILE_DIGESTS = {"profile_digest", "evidence_digest", "environment_manifest_digest", "execution_binding_digest"}
_PROFILE_FIELDS = {"profile_id", "runtime_profile_id", *_PROFILE_DIGESTS}
_CAPTURE_DIGESTS = {"memory_plan_digest", "sampling_spec_digest", "event_stream_sha256"}
_CAPTURE_FIELDS = {
    "model_spec_id", "weights_digest", "event_catalog", "event_envelope_version", "capabilities", *_CAPTURE_DIGESTS,
}


def _require(condition: bool, message: str, code: ErrorCode = ErrorCode.INVALID_ARGUMENT) -> None:
    if not condition:
        raise IllmError(code, "policy release manifest: " + message)


def _closed(value: object, fields: set[str] | frozenset[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or value.keys() != fields:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, f"policy release manifest: {label} fields differ")
    return cast(dict[str, Any], value)


def _digest_map(value: object, fields: set[str] | frozenset[str], label: str) -> dict[str, Any]:
    result = _closed(value, fields, label)
    _require(all(_digest(item) for item in result.values()), f"{label} must contain SHA-256 digests")
    return result


def parse_policy_release_manifest_bytes(
    raw: bytes, *, expected_source_identity: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Read schema3 reference metadata. Opening the referenced evidence is a separate gate."""
    _require(type(raw) is bytes and 0 < len(raw) <= MAX_MANIFEST_BYTES, "manifest must be bounded UTF-8 JSON")
    try:
        parsed = strict_json(raw.decode("utf-8"), label="policy release manifest")
    except ValueError as exc:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "policy release manifest is not strict UTF-8 JSON") from exc
    if not isinstance(parsed, dict) or type(parsed.get("schema_version")) is not int or parsed["schema_version"] != SCHEMA_VERSION:
        raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "unsupported policy release manifest schema")
    if parsed.get("report_kind") != REPORT_KIND:
        raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "unsupported policy release manifest kind")
    value = _closed(parsed, _MANIFEST_FIELDS, "manifest")
    _require(value["manifest_digest"] == sha256_json({key: item for key, item in value.items() if key != "manifest_digest"}),
             "canonical digest differs")
    _require(value["release_version"] == VERSION and value["release_tag"] == TAG and value["primary_profile_id"] == PRIMARY,
             "version, tag or primary profile differs")
    _require((value["spec_status"], value["release_stage"]) in (("implemented", "release_candidate"), ("released", "released"))
             and value["qualification_tier"] == "functionally_qualified"
             and value["performance_outcome"] == value["lts_state"] == "not_applicable", "invalid release state declarations")
    source = _digest_map(value["source_identity"], SOURCE_FIELDS, "source identity")
    if expected_source_identity is not None:
        expected = _digest_map(dict(expected_source_identity), SOURCE_FIELDS, "expected source identity")
        _require(source == expected, "manifest belongs to a different source", ErrorCode.TOOLCHAIN_MISMATCH)

    pins = {"protocol_sha256": PROTOCOL_SHA256, "cpu_approval_sha256": APPROVAL_SHA256,
            "input_manifest_digest": INPUT_MANIFEST_DIGEST, "metric_registry_digest": METRIC_REGISTRY_DIGEST,
            "policy_registry_digest": policy_registry_snapshot()["registry_digest"]}
    _require(all(value[key] == digest for key, digest in pins.items()), "protocol, registry, CPU approval or input identity differs")
    _require(value["oracle_digests"] == {
        "tiny_manifest_digest": TINY_ORACLE_MANIFEST_DIGEST, "real_profile_evidence_digest": V01_REAL_PROFILE_EVIDENCE_DIGEST,
        "real_report_digests": REAL_GOLDEN_REPORT_DIGESTS,
    }, "oracle identities differ from the frozen authorities")
    _require(value["real_model_identities"] == {
        dtype: {"model_spec_id": spec_id, "weight_manifest_digest": weights}
        for dtype, (spec_id, weights) in REAL_POLICY_MODEL_AUTHORITIES.items()
    }, "real model identities differ from the frozen profiles")
    _require(all(_digest(value[name]) for name in _ARTIFACT_DIGESTS), "invalid artifact digest")

    profiles = value["qualification_profiles"]
    _require(isinstance(profiles, list) and len(profiles) == len(POLICY_PROFILE_RUNTIME_IDS), "all three profiles are required")
    for profile_id, raw_profile in zip(sorted(POLICY_PROFILE_RUNTIME_IDS), profiles, strict=True):
        profile = _closed(raw_profile, _PROFILE_FIELDS, "profile reference")
        _require(profile["profile_id"] == profile_id and profile["runtime_profile_id"] == POLICY_PROFILE_RUNTIME_IDS[profile_id],
                 "profile identities must match the registered runtime and canonical order")
        _require(all(_digest(profile[name]) for name in _PROFILE_DIGESTS), "invalid profile evidence digest")
    for field in _PROFILE_DIGESTS:
        _require(len({profile[field] for profile in profiles}) == len(profiles), "profiles must have distinct evidence identities")

    _digest_map(value["capture_manifests"], set(REQUIRED_POLICY_CAPTURE_IDS), "lifecycle capture references")
    primary = _closed(value["primary_capture_identity"], _CAPTURE_FIELDS, "primary capture identity")
    _require(primary["model_spec_id"] == TINY_SPEC_ID and primary["weights_digest"] == TINY_WEIGHTS_DIGEST
             and primary["event_catalog"] == CAPTURE_EVENT_CATALOG and type(primary["event_envelope_version"]) is int
             and primary["event_envelope_version"] == CAPTURE_EVENT_ENVELOPE_VERSION
             and primary["capabilities"] == list(CAPTURE_CAPABILITIES)
             and all(_digest(primary[name]) for name in _CAPTURE_DIGESTS), "primary capture identity differs from the R0 contract")
    _digest_map(value["benchmark_report_digests"], BENCHMARKS, "benchmark references")
    axes = _closed(value["numerical_result_axes"], set(REQUIRED_RESULT_AXES), "numerical result axes")
    _require(axes["hard_gate_result"] == axes["sequence_compatibility"] == "pass"
             and axes["legacy_elementwise_compatibility"] in ("pass", "fail"), "numerical gate declarations are incomplete or failing")
    return value


def inspect_policy_release_manifest(
    path: Path, *, expected_source_identity: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Inspect the declared manifest without opening any bundle members."""
    try:
        raw = _read_bounded(path, MAX_MANIFEST_BYTES, label="policy release manifest")
    except (OSError, ValueError) as exc:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "policy release manifest is not a readable plain file") from exc
    manifest = parse_policy_release_manifest_bytes(raw, expected_source_identity=expected_source_identity)
    result: dict[str, Any] = {
        "scope": "policy-release-manifest-structure-only", "manifest": manifest,
        "manifest_sha256": sha256_bytes(raw), "bundle_verified": False,
    }
    result["inspection_digest"] = sha256_json(result)
    return result


def _verify_policy_manifest_references(
    manifest: Mapping[str, Any], artifacts: Mapping[str, Any], ledger_sha256: str,
) -> list[str]:
    """Match manifest declarations to verified CPU, rollback and ledger facts."""
    profiles = [profile for profile in manifest["qualification_profiles"] if profile["profile_id"] in CPU_PROFILE_ORDER]
    if profiles != artifacts["qualification_profiles"]:
        raise NumericalEvidenceError("release manifest CPU qualification profiles differ from verified evidence")
    fields = ("capture_manifest_digest", "capture_manifests", "primary_capture_identity", "rollback_report_digest")
    for field in fields:
        if manifest[field] != artifacts[field]:
            raise NumericalEvidenceError(f"release manifest {field} differs from verified evidence")
    if manifest["occupancy_ledger_sha256"] != ledger_sha256:
        raise NumericalEvidenceError("release manifest occupancy_ledger_sha256 differs from verified history")
    return sorted((*fields, "occupancy_ledger_sha256", "qualification_profiles"))
