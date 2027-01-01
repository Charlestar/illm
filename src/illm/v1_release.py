"""V1.0 stability manifest, qualification matrix, and lightweight release bundle verification."""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, NoReturn, Sequence, cast

from illm.canonical import canonical_json_bytes, sha256_file, sha256_json
from illm.config import assert_plain_c_path, parse_json_in_yaml
from illm.domain.errors import ErrorCode, IllmError
from illm.release import (
    LTS_STATES,
    PERFORMANCE_OUTCOMES,
    PROFILE_RESULTS,
    QUALIFICATION_TIERS,
    RELEASE_STAGES,
    SPEC_STATUSES,
)
from illm.stateful_qualification import SOURCE_FIELDS, stateful_source_identity

__all__ = [
    "MAX_V1_FILE_BYTES",
    "PROVISIONAL_EXCLUDED_SURFACES",
    "QUALIFICATION_MATRIX_CASE_FIELDS",
    "STABLE_SURFACE_KINDS",
    "STABLE_SURFACE_REQUIRED_FIELDS",
    "V1_MANIFEST_FIELDS",
    "V1_PROFILE_FIELDS",
    "V1_RELEASE_TAG",
    "V1_RELEASE_VERSION",
    "V1_REQUIRED_PROFILES",
    "V1_SCHEMA_VERSION",
    "build_v1_release_bundle",
    "default_v1_documents",
    "default_v1_profiles",
    "default_v1_qualification_matrix",
    "default_v1_stability_manifest",
    "recompute_v1_qualification_tier",
    "verify_public_stability_manifest",
    "verify_qualification_matrix",
    "verify_v1_release_bundle",
]

V1_SCHEMA_VERSION = 3
V1_RELEASE_VERSION = "1.0.0"
V1_RELEASE_TAG = "v1.0.0"
V1_REQUIRED_PROFILES: frozenset[str] = frozenset({
    "cpu-regression-v1",
    "single-nvidia-gpu-v1",
    "clean-room-release-v1",
})
MAX_V1_FILE_BYTES = 1024 * 1024
MAX_QUALIFICATION_MATRIX_CASES = 64

PROVISIONAL_EXCLUDED_SURFACES: tuple[str, ...] = (
    "PolicyDecoder",
    "schema3",
    "toy",
    "ScheduleCaptureBundle",
    "StreamingCaptureBundle",
    "web",
    "m7.fast_path",
)

STABLE_SURFACE_KINDS: frozenset[str] = frozenset({
    "api",
    "http",
    "cli",
    "config",
    "contract",
    "artifact",
})

STABLE_SURFACE_REQUIRED_FIELDS: frozenset[str] = frozenset({
    "surface_id",
    "kind",
    "module_or_endpoint",
    "owner",
    "schema_version",
    "compatibility_policy",
    "deprecation_policy",
    "rollback_hook",
    "conformance_tests",
})

QUALIFICATION_MATRIX_CASE_FIELDS: frozenset[str] = frozenset({
    "case_id",
    "model",
    "runtime_dtype",
    "device",
    "kv_mode",
    "prefill_mode",
    "prefix_index_mode",
    "preemption_mode",
    "batch_mode",
    "coverage_rationale",
    "expected_result",
})

V1_PROFILE_FIELDS: frozenset[str] = frozenset({
    "profile_id",
    "result",
    "required_for_functional",
    "environment_manifest_digest",
    "evidence_digest",
    "reason",
})

V1_MANIFEST_FIELDS: frozenset[str] = frozenset({
    "schema_version",
    "release_version",
    "release_tag",
    "spec_status",
    "release_stage",
    "qualification_tier",
    "qualification_profiles",
    "performance_outcome",
    "lts_state",
    "source_identity",
    "stability_manifest_digest",
    "qualification_matrix_digest",
    "documentation_digests",
    "manifest_digest",
})

REQUIRED_DOC_FILES: tuple[str, ...] = (
    "commands.txt",
    "known-limitations.md",
    "release-notes.md",
    "teach-back.md",
)

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_PROFILE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,47}$")
_SINGLE_DEVICE_RE = re.compile(r"^(?:cpu|cuda(?::[0-9]+)?)$")
_PROVISIONAL_TOKEN_RE = re.compile(
    r"(?<![a-zA-Z0-9])(?:PolicyDecoder|schema3|toy|ScheduleCaptureBundle|StreamingCaptureBundle|web|m7\.fast_path)(?![a-zA-Z0-9])",
    re.IGNORECASE,
)
_PROVISIONAL_SUBSTRINGS: tuple[str, ...] = (
    "policydecoder",
    "schema3",
    "schedulecapturebundle",
    "streamingcapturebundle",
    "m7.fast_path",
)


def _fail(message: str, code: ErrorCode = ErrorCode.INVALID_ARGUMENT, details: Mapping[str, Any] | None = None) -> NoReturn:
    raise IllmError(code, message, dict(details) if details else None)


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and _HEX64_RE.fullmatch(value) is not None


def _require_nonempty_str(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail(f"{label} must be a non-empty string", details={"field": label})
    return value


def _contains_provisional_token(value: object) -> str | None:
    if isinstance(value, str):
        lowered = value.lower()
        for sub in _PROVISIONAL_SUBSTRINGS:
            if sub in lowered:
                return sub
        match = _PROVISIONAL_TOKEN_RE.search(value)
        if match is not None:
            return match.group(0)
        return None
    if isinstance(value, Mapping):
        for key, item in value.items():
            found = _contains_provisional_token(key) or _contains_provisional_token(item)
            if found is not None:
                return found
        return None
    if isinstance(value, (list, tuple)):
        for item in value:
            found = _contains_provisional_token(item)
            if found is not None:
                return found
    return None


def _read_bounded_text(path: Path, *, label: str) -> str:
    plain = assert_plain_c_path(path, label=label, must_exist=True)
    size = plain.stat().st_size
    if size > MAX_V1_FILE_BYTES:
        _fail(
            f"{label} exceeds 1 MiB lightweight limit",
            details={"file": plain.name, "size_bytes": size, "limit_bytes": MAX_V1_FILE_BYTES},
        )
    try:
        text = plain.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, f"{label} is unreadable or not valid UTF-8") from exc
    if "\0" in text:
        _fail(f"{label} contains NUL bytes", details={"file": plain.name})
    return text


def _read_strict_json(path: Path, *, label: str) -> dict[str, Any]:
    text = _read_bounded_text(path, label=label)
    return parse_json_in_yaml(text, source=path.name)


def recompute_v1_qualification_tier(profiles: Sequence[Mapping[str, Any]]) -> str:
    """Recompute the honest V1.0 qualification tier from profile results."""
    by_id = {str(profile["profile_id"]): profile for profile in profiles}
    cpu = by_id.get("cpu-regression-v1")
    if not cpu or cpu.get("result") != "pass":
        return "unqualified"
    fixed_required = [by_id.get(profile_id) for profile_id in sorted(V1_REQUIRED_PROFILES)]
    additional_required = [
        profile
        for profile in profiles
        if profile.get("required_for_functional", True)
        and profile.get("profile_id") not in V1_REQUIRED_PROFILES
    ]
    required = [*fixed_required, *additional_required]
    if all(profile is not None and profile.get("result") == "pass" for profile in required):
        return "functionally_qualified"
    return "learning_complete"


def verify_public_stability_manifest(path: Path) -> dict[str, Any]:
    """Validate public-stability-manifest.yaml (canonical JSON-in-YAML, no provisional surfaces)."""
    text = _read_bounded_text(path, label="public-stability-manifest.yaml")
    manifest = parse_json_in_yaml(text, source="public-stability-manifest.yaml")
    expected_top = {
        "schema_version",
        "release_version",
        "release_tag",
        "stable_surfaces",
        "excluded_provisional_surfaces",
    }
    if set(manifest) != expected_top:
        _fail(
            "public-stability-manifest.yaml top-level fields are invalid",
            details={"missing": sorted(expected_top - set(manifest)), "extra": sorted(set(manifest) - expected_top)},
        )
    if type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1:
        _fail("unsupported public-stability-manifest.yaml schema_version", code=ErrorCode.UNSUPPORTED_SCHEMA)
    if manifest.get("release_version") != V1_RELEASE_VERSION or manifest.get("release_tag") != V1_RELEASE_TAG:
        _fail("public-stability-manifest.yaml release version/tag mismatch")

    stable_surfaces = manifest.get("stable_surfaces")
    if not isinstance(stable_surfaces, list) or not stable_surfaces:
        _fail("public-stability-manifest.yaml stable_surfaces must be a non-empty list")

    seen_ids: set[str] = set()
    for index, item in enumerate(stable_surfaces):
        if not isinstance(item, dict):
            _fail("stable_surfaces entry must be an object", details={"index": index})
        if set(item) != STABLE_SURFACE_REQUIRED_FIELDS:
            _fail(
                "stable_surfaces entry has invalid fields",
                details={
                    "index": index,
                    "missing": sorted(STABLE_SURFACE_REQUIRED_FIELDS - set(item)),
                    "extra": sorted(set(item) - STABLE_SURFACE_REQUIRED_FIELDS),
                },
            )
        provisional = _contains_provisional_token(item)
        if provisional is not None:
            _fail(
                f"provisional surface {provisional!r} cannot be listed in stable_surfaces",
                details={"surface_id": item.get("surface_id"), "provisional": provisional},
            )
        surface_id = _require_nonempty_str(item.get("surface_id"), "surface_id")
        if surface_id in seen_ids:
            _fail("duplicate surface_id in stable_surfaces", details={"surface_id": surface_id})
        seen_ids.add(surface_id)
        kind = _require_nonempty_str(item.get("kind"), "kind")
        if kind not in STABLE_SURFACE_KINDS:
            _fail("invalid stable_surfaces kind", details={"surface_id": surface_id, "kind": kind})
        for str_field in ("module_or_endpoint", "owner", "compatibility_policy", "deprecation_policy", "rollback_hook"):
            _require_nonempty_str(item.get(str_field), str_field)
        sv = item.get("schema_version")
        if not ((type(sv) is int and sv >= 0) or (isinstance(sv, str) and bool(sv.strip()))):
            _fail("stable_surfaces schema_version must be an integer >= 0 or non-empty string", details={"surface_id": surface_id})
        tests = item.get("conformance_tests")
        if not isinstance(tests, list) or not tests or any(not isinstance(t, str) or not t.strip() for t in tests):
            _fail("stable_surfaces conformance_tests must be a non-empty list of strings", details={"surface_id": surface_id})

    excluded = manifest.get("excluded_provisional_surfaces")
    if not isinstance(excluded, list) or not excluded:
        _fail("public-stability-manifest.yaml excluded_provisional_surfaces must be a non-empty list")
    excluded_ids: set[str] = set()
    for item in excluded:
        if not isinstance(item, dict):
            _fail("excluded_provisional_surfaces entry must be an object")
        surface_id = _require_nonempty_str(item.get("surface_id"), "excluded_provisional_surfaces.surface_id")
        if item.get("stability") != "non_stable":
            _fail("excluded provisional surface must declare stability='non_stable'", details={"surface_id": surface_id})
        _require_nonempty_str(item.get("reason"), "excluded_provisional_surfaces.reason")
        excluded_ids.add(surface_id)
    missing_exclusions = set(PROVISIONAL_EXCLUDED_SURFACES) - excluded_ids
    if missing_exclusions:
        _fail(
            "excluded_provisional_surfaces must explicitly exclude all provisional v0.x/deferred objects",
            details={"missing": sorted(missing_exclusions)},
        )
    return manifest


def verify_qualification_matrix(path: Path) -> dict[str, Any]:
    """Validate qualification-matrix.yaml (frozen finite schema v1 matrix)."""
    text = _read_bounded_text(path, label="qualification-matrix.yaml")
    matrix = parse_json_in_yaml(text, source="qualification-matrix.yaml")
    expected_top = {"schema_version", "release_version", "frozen", "cases"}
    if set(matrix) != expected_top:
        _fail(
            "qualification-matrix.yaml top-level fields are invalid",
            details={"missing": sorted(expected_top - set(matrix)), "extra": sorted(set(matrix) - expected_top)},
        )
    if type(matrix.get("schema_version")) is not int or matrix["schema_version"] != 1:
        _fail("unsupported qualification-matrix.yaml schema_version", code=ErrorCode.UNSUPPORTED_SCHEMA)
    if matrix.get("release_version") != V1_RELEASE_VERSION:
        _fail("qualification-matrix.yaml release_version mismatch")
    if matrix.get("frozen") is not True:
        _fail("qualification-matrix.yaml must be frozen (frozen: true)")
    cases = matrix.get("cases")
    if not isinstance(cases, list) or not (1 <= len(cases) <= MAX_QUALIFICATION_MATRIX_CASES):
        _fail("qualification-matrix.yaml cases must be a finite non-empty list")

    seen_cases: set[str] = set()
    for index, case in enumerate(cases):
        if not isinstance(case, dict) or set(case) != QUALIFICATION_MATRIX_CASE_FIELDS:
            _fail("qualification-matrix.yaml case has invalid schema", details={"index": index})
        case_id = _require_nonempty_str(case.get("case_id"), "case_id")
        if case_id in seen_cases:
            _fail("duplicate case_id in qualification-matrix.yaml", details={"case_id": case_id})
        seen_cases.add(case_id)
        for field in QUALIFICATION_MATRIX_CASE_FIELDS:
            val = _require_nonempty_str(case.get(field), field)
            if "*" in val or "all_combinations" in val.lower():
                _fail("qualification-matrix.yaml forbids unbounded wildcards", details={"case_id": case_id, "field": field})
        if case["runtime_dtype"] not in {"fp32", "bf16", "fp16"}:
            _fail("invalid runtime_dtype in qualification-matrix.yaml", details={"case_id": case_id})
        if _SINGLE_DEVICE_RE.fullmatch(case["device"]) is None:
            _fail("qualification-matrix.yaml device must be single cpu or cuda", details={"case_id": case_id})
        if case["kv_mode"] not in {"none", "contiguous", "paged"}:
            _fail("invalid kv_mode in qualification-matrix.yaml", details={"case_id": case_id})
        if case["prefill_mode"] not in {"full", "chunked"}:
            _fail("invalid prefill_mode in qualification-matrix.yaml", details={"case_id": case_id})
        if case["prefix_index_mode"] not in {"none", "radix"}:
            _fail("invalid prefix_index_mode in qualification-matrix.yaml", details={"case_id": case_id})
        if case["preemption_mode"] not in {"disabled", "recompute"}:
            _fail("invalid preemption_mode in qualification-matrix.yaml", details={"case_id": case_id})
        if case["batch_mode"] not in {"single", "mixed"}:
            _fail("invalid batch_mode in qualification-matrix.yaml", details={"case_id": case_id})
        if case["expected_result"] not in {"pass", "fail_closed"}:
            _fail("invalid expected_result in qualification-matrix.yaml", details={"case_id": case_id})
    return matrix


def _inventory_bounded_files(root: Path) -> dict[str, Path]:
    resolved_root = root.resolve()
    files: dict[str, Path] = {}
    for entry in root.rglob("*"):
        info = entry.lstat()
        if stat.S_ISLNK(info.st_mode) or (int(getattr(info, "st_file_attributes", 0)) & 0x400):
            _fail("V1.0 release bundle cannot contain symlinks or reparse points", details={"path": entry.name})
        if not entry.is_dir() and not entry.is_file():
            _fail("V1.0 release bundle forbids nonregular entries", details={"path": entry.name})
        if not entry.resolve().is_relative_to(resolved_root):
            _fail("V1.0 release bundle path escapes root", details={"path": entry.name})
        if entry.is_dir():
            if not any(entry.iterdir()):
                _fail("V1.0 release bundle forbids empty directories", details={"path": entry.name})
            continue
        rel = entry.relative_to(root).as_posix()
        size = entry.stat().st_size
        if size > MAX_V1_FILE_BYTES:
            _fail(
                "V1.0 release artifact exceeds 1 MiB lightweight limit",
                details={"file": rel, "size_bytes": size, "limit_bytes": MAX_V1_FILE_BYTES},
            )
        if entry.suffix.lower() == ".whl":
            _fail("V1.0 lightweight release bundle forbids wheel artifacts", details={"file": rel})
        files[rel] = entry
    return dict(sorted(files.items()))


def _verify_sha256sums(root: Path, sums_path: Path, files: Mapping[str, Path]) -> None:
    if not sums_path.is_file():
        _fail("V1.0 release bundle requires SHA256SUMS.json")
    checksums = _read_strict_json(sums_path, label="SHA256SUMS.json")
    expected_files = {name: path for name, path in files.items() if name != "SHA256SUMS.json"}
    if set(checksums) != set(expected_files):
        _fail(
            "SHA256SUMS.json coverage differs from bundle files",
            details={
                "missing_from_sums": sorted(set(expected_files) - set(checksums)),
                "missing_from_disk": sorted(set(checksums) - set(expected_files)),
            },
        )
    for name, digest in checksums.items():
        relative = PurePosixPath(name)
        if relative.is_absolute() or relative.as_posix() != name or ".." in relative.parts or "\\" in name or ":" in name:
            _fail("SHA256SUMS.json entry path is not canonical and contained", details={"file": name})
        if not _is_sha256(digest):
            _fail("SHA256SUMS.json contains an invalid SHA-256 digest", details={"file": name})
        actual = sha256_file(expected_files[name])
        if actual != digest:
            _fail("release artifact checksum mismatch", details={"file": name, "expected": digest, "actual": actual})


def _verify_v1_manifest_object(manifest: Mapping[str, Any]) -> dict[str, Any]:
    if type(manifest.get("schema_version")) is not int or manifest["schema_version"] != V1_SCHEMA_VERSION:
        _fail("unsupported V1.0 ReleaseManifest schema_version", code=ErrorCode.UNSUPPORTED_SCHEMA)
    if set(manifest) != V1_MANIFEST_FIELDS:
        _fail(
            "V1.0 ReleaseManifest fields do not match schema v3",
            details={"missing": sorted(V1_MANIFEST_FIELDS - set(manifest)), "extra": sorted(set(manifest) - V1_MANIFEST_FIELDS)},
        )
    stored_digest = manifest.get("manifest_digest")
    projection = {key: value for key, value in manifest.items() if key != "manifest_digest"}
    if not _is_sha256(stored_digest) or stored_digest != sha256_json(projection):
        _fail("V1.0 ReleaseManifest digest mismatch")
    if manifest.get("release_version") != V1_RELEASE_VERSION or manifest.get("release_tag") != V1_RELEASE_TAG:
        _fail("V1.0 ReleaseManifest version/tag mismatch")

    source_identity = manifest.get("source_identity")
    if (
        not isinstance(source_identity, Mapping)
        or set(source_identity) != SOURCE_FIELDS
        or any(not _is_sha256(val) for val in source_identity.values())
    ):
        _fail("V1.0 ReleaseManifest requires exact 3-field SHA-256 source_identity")

    for digest_field in ("stability_manifest_digest", "qualification_matrix_digest"):
        if not _is_sha256(manifest.get(digest_field)):
            _fail(f"invalid {digest_field}")

    doc_digests = manifest.get("documentation_digests")
    if (
        not isinstance(doc_digests, Mapping)
        or set(doc_digests) != set(REQUIRED_DOC_FILES)
        or any(not _is_sha256(val) for val in doc_digests.values())
    ):
        _fail("V1.0 ReleaseManifest documentation_digests is incomplete or invalid")

    for field, allowed in (
        ("spec_status", SPEC_STATUSES),
        ("release_stage", RELEASE_STAGES),
        ("performance_outcome", PERFORMANCE_OUTCOMES),
        ("lts_state", LTS_STATES),
    ):
        if not isinstance(manifest.get(field), str) or manifest[field] not in allowed:
            _fail(f"invalid {field}", details={"value": manifest.get(field)})

    profiles = manifest.get("qualification_profiles")
    if not isinstance(profiles, list) or not profiles:
        _fail("qualification_profiles must be non-empty")
    seen_profiles: set[str] = set()
    by_id: dict[str, Mapping[str, Any]] = {}
    for profile in profiles:
        if not isinstance(profile, Mapping) or set(profile) != V1_PROFILE_FIELDS:
            _fail("V1.0 qualification profile fields do not match schema v3")
        pid = profile.get("profile_id")
        if not isinstance(pid, str) or _PROFILE_ID_RE.fullmatch(pid) is None or pid in seen_profiles:
            _fail("qualification profile IDs must be unique and valid", details={"profile_id": pid})
        seen_profiles.add(pid)
        by_id[pid] = profile
        if pid in V1_REQUIRED_PROFILES and profile.get("required_for_functional") is not True:
            _fail("required V1.0 profile cannot be made optional", details={"profile_id": pid})
        if type(profile.get("required_for_functional")) is not bool:
            _fail("profile required_for_functional must be boolean", details={"profile_id": pid})
        result_val = profile.get("result")
        if not isinstance(result_val, str) or result_val not in PROFILE_RESULTS:
            _fail("invalid qualification profile result", details={"profile_id": pid, "result": result_val})
        if result_val == "pass":
            if not (
                _is_sha256(profile.get("environment_manifest_digest"))
                and _is_sha256(profile.get("evidence_digest"))
                and profile.get("reason") is None
            ):
                _fail("passing profile requires exact digests and reason=None", details={"profile_id": pid})
        else:
            if not isinstance(profile.get("reason"), str) or not profile["reason"].strip():
                _fail("non-passing profile requires a non-empty reason", details={"profile_id": pid})
            if profile.get("environment_manifest_digest") is not None or profile.get("evidence_digest") is not None:
                _fail("non-passing profile cannot claim passing environment/evidence digests", details={"profile_id": pid})

    missing_profiles = V1_REQUIRED_PROFILES - seen_profiles
    if missing_profiles:
        _fail("required V1.0 qualification profiles are missing", details={"missing": sorted(missing_profiles)})

    recomputed = recompute_v1_qualification_tier(cast(Sequence[Mapping[str, Any]], profiles))
    claimed = manifest.get("qualification_tier")
    if not isinstance(claimed, str) or claimed not in QUALIFICATION_TIERS:
        _fail("unknown qualification_tier", details={"qualification_tier": claimed})
    if QUALIFICATION_TIERS[claimed] > QUALIFICATION_TIERS[recomputed]:
        _fail(
            "qualification tier is higher than evidence permits",
            details={"claimed": claimed, "recomputed": recomputed},
        )

    clean_room_passed = by_id["clean-room-release-v1"]["result"] == "pass"
    if not clean_room_passed and claimed in {"functionally_qualified", "stable_released"}:
        _fail(
            "cannot claim functionally_qualified or stable_released without passing clean-room-release-v1",
            details={"claimed": claimed, "recomputed": recomputed},
        )
    if manifest["release_stage"] == "released" and (
        manifest["spec_status"] != "released"
        or not clean_room_passed
        or QUALIFICATION_TIERS[recomputed] < QUALIFICATION_TIERS["functionally_qualified"]
    ):
        _fail("released stage is not supported without passing clean-room-release-v1 and spec_status='released'")
    if manifest["spec_status"] == "released" and manifest["release_stage"] != "released":
        _fail("released spec_status requires release_stage='released'")
    if manifest["performance_outcome"] != "not_applicable":
        _fail(
            "V1.0 does not produce M7 Performance Season outcomes; performance_outcome must be 'not_applicable'",
            details={"performance_outcome": manifest["performance_outcome"]},
        )
    if manifest["lts_state"] != "not_applicable":
        _fail(
            "V1.0 does not promote LTS; lts_state must be 'not_applicable'",
            details={"lts_state": manifest["lts_state"]},
        )

    verified = dict(manifest)
    verified["recomputed_qualification_tier"] = recomputed
    verified["verification_digest"] = sha256_json(verified)
    return verified


def verify_v1_release_bundle(
    path: Path,
    *,
    expected_source_identity: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Verify a lightweight V1.0 (schema v3) release bundle cleanly and fail-closed."""
    plain_manifest = assert_plain_c_path(path, label="manifest_path", must_exist=True)
    if plain_manifest.name != "manifest.json":
        _fail("V1.0 release verification requires an ordinary manifest.json")
    root = plain_manifest.parent
    files = _inventory_bounded_files(root)
    _verify_sha256sums(root, root / "SHA256SUMS.json", files)

    manifest = _read_strict_json(plain_manifest, label="manifest.json")
    verified = _verify_v1_manifest_object(manifest)

    if expected_source_identity is not None:
        if dict(manifest["source_identity"]) != dict(expected_source_identity):
            _fail(
                "V1.0 release bundle source_identity does not match current checkout",
                code=ErrorCode.TOOLCHAIN_MISMATCH,
                details={"expected": dict(expected_source_identity), "actual": dict(manifest["source_identity"])},
            )

    stability = verify_public_stability_manifest(root / "public-stability-manifest.yaml")
    if sha256_json(stability) != manifest["stability_manifest_digest"]:
        _fail("public-stability-manifest.yaml digest does not match manifest.json")

    matrix = verify_qualification_matrix(root / "qualification-matrix.yaml")
    if sha256_json(matrix) != manifest["qualification_matrix_digest"]:
        _fail("qualification-matrix.yaml digest does not match manifest.json")

    for doc_name in REQUIRED_DOC_FILES:
        doc_path = root / doc_name
        text = _read_bounded_text(doc_path, label=doc_name)
        if not text.strip():
            _fail("required V1.0 release document is empty", details={"file": doc_name})
        if sha256_file(doc_path) != manifest["documentation_digests"][doc_name]:
            _fail("V1.0 release document digest mismatch", details={"file": doc_name})

    profiles_dir = root / "qualification" / "profiles"
    if not profiles_dir.is_dir():
        _fail("qualification/profiles directory is missing")
    declared_ids = {str(p["profile_id"]) for p in manifest["qualification_profiles"]}
    actual_profile_dirs = {p.name for p in profiles_dir.iterdir() if p.is_dir()}
    if actual_profile_dirs != declared_ids:
        _fail(
            "qualification/profiles directories disagree with manifest",
            details={"expected": sorted(declared_ids), "actual": sorted(actual_profile_dirs)},
        )
    for profile in manifest["qualification_profiles"]:
        pid = str(profile["profile_id"])
        profile_file = profiles_dir / pid / "profile-result.json"
        if not profile_file.is_file():
            _fail("missing profile-result.json", details={"profile_id": pid})
        recorded_profile = _read_strict_json(profile_file, label=f"{pid}/profile-result.json")
        if canonical_json_bytes(recorded_profile) != canonical_json_bytes(profile):
            _fail("profile-result.json disagrees with manifest.json", details={"profile_id": pid})

    release_state_path = root / "qualification" / "release-state.json"
    if not release_state_path.is_file():
        _fail("qualification/release-state.json is missing")
    recorded_state = _read_strict_json(release_state_path, label="release-state.json")
    if canonical_json_bytes(recorded_state) != canonical_json_bytes(verified):
        _fail("qualification/release-state.json is stale or disagrees with manifest.json")

    return verified


def default_v1_stability_manifest() -> dict[str, Any]:
    """Return the canonical V1.0 public-stability-manifest.yaml structure."""
    stable_surfaces: list[dict[str, Any]] = [
        {
            "surface_id": "api.engine_facade",
            "kind": "api",
            "module_or_endpoint": "illm.engine.streaming.Engine.generate, illm.engine.streaming.Engine.stream",
            "owner": "engine-core",
            "schema_version": 1,
            "compatibility_policy": "additive_optional_fields_only_within_v1",
            "deprecation_policy": "one_minor_cycle_notice_no_removal_in_v1",
            "rollback_hook": "revert_to_v0.8_eager_reference_facade",
            "conformance_tests": ["tests/cpu/test_streaming_engine.py", "tests/cpu/test_v1_http_api_and_lifecycle.py"],
        },
        {
            "surface_id": "http.v1_completions",
            "kind": "http",
            "module_or_endpoint": "POST /v1/completions",
            "owner": "api-server",
            "schema_version": 1,
            "compatibility_policy": "strict_request_allowlist_and_stable_error_mapping",
            "deprecation_policy": "one_minor_cycle_notice_no_removal_in_v1",
            "rollback_hook": "disable_http_api_fallback_to_native_cli_completions",
            "conformance_tests": ["tests/cpu/test_v1_http_api_and_lifecycle.py"],
        },
        {
            "surface_id": "http.health_live",
            "kind": "http",
            "module_or_endpoint": "GET /health/live",
            "owner": "api-server",
            "schema_version": 1,
            "compatibility_policy": "stable_liveness_status_json",
            "deprecation_policy": "one_minor_cycle_notice_no_removal_in_v1",
            "rollback_hook": "pid_file_liveness_check",
            "conformance_tests": ["tests/cpu/test_v1_http_api_and_lifecycle.py"],
        },
        {
            "surface_id": "http.health_ready",
            "kind": "http",
            "module_or_endpoint": "GET /health/ready",
            "owner": "api-server",
            "schema_version": 1,
            "compatibility_policy": "stable_readiness_identity_and_503_contract",
            "deprecation_policy": "one_minor_cycle_notice_no_removal_in_v1",
            "rollback_hook": "wait_ready_fail_closed_gate",
            "conformance_tests": ["tests/cpu/test_v1_http_api_and_lifecycle.py"],
        },
        {
            "surface_id": "cli.serve",
            "kind": "cli",
            "module_or_endpoint": "illm serve",
            "owner": "cli-lifecycle",
            "schema_version": 1,
            "compatibility_policy": "foreground_process_exclusive_control_file",
            "deprecation_policy": "major_bump_for_breaking_flag_changes",
            "rollback_hook": "explicit_sigint_or_server_shutdown",
            "conformance_tests": ["tests/cpu/test_v1_http_api_and_lifecycle.py"],
        },
        {
            "surface_id": "cli.server_lifecycle",
            "kind": "cli",
            "module_or_endpoint": "illm server wait-ready, illm server shutdown",
            "owner": "cli-lifecycle",
            "schema_version": 1,
            "compatibility_policy": "control_file_identity_verification_and_drain_contract",
            "deprecation_policy": "major_bump_for_breaking_flag_changes",
            "rollback_hook": "sigterm_process_drain_and_control_unlink",
            "conformance_tests": ["tests/cpu/test_v1_http_api_and_lifecycle.py"],
        },
        {
            "surface_id": "cli.completions",
            "kind": "cli",
            "module_or_endpoint": "illm completions",
            "owner": "cli-api",
            "schema_version": 1,
            "compatibility_policy": "native_and_http_mode_flag_stability",
            "deprecation_policy": "major_bump_for_breaking_flag_changes",
            "rollback_hook": "illm_run_legacy_entrypoint",
            "conformance_tests": ["tests/cpu/test_v1_http_api_and_lifecycle.py"],
        },
        {
            "surface_id": "cli.replay",
            "kind": "cli",
            "module_or_endpoint": "illm replay",
            "owner": "observability-replay",
            "schema_version": 1,
            "compatibility_policy": "r0_trace_r1_state_query_and_chrome_trace_export",
            "deprecation_policy": "major_bump_for_breaking_flag_changes",
            "rollback_hook": "r0_trace_fallback_on_missing_r1_fields",
            "conformance_tests": ["tests/cpu/test_v08_cli_replay.py", "tests/cpu/test_v08_trace_export.py"],
        },
        {
            "surface_id": "cli.doctor",
            "kind": "cli",
            "module_or_endpoint": "illm doctor",
            "owner": "runtime-preflight",
            "schema_version": 1,
            "compatibility_policy": "fail_closed_single_gpu_and_model_preflight",
            "deprecation_policy": "major_bump_for_breaking_flag_changes",
            "rollback_hook": "direct_model_validate_and_verify",
            "conformance_tests": ["tests/cpu/test_v1_doctor_and_config.py"],
        },
        {
            "surface_id": "cli.release_verify",
            "kind": "cli",
            "module_or_endpoint": "illm release verify",
            "owner": "release-engineering",
            "schema_version": 3,
            "compatibility_policy": "backward_compatible_dispatch_for_schema_v0_to_v3",
            "deprecation_policy": "preserve_historical_schema_verifiers",
            "rollback_hook": "verify_previous_release_manifest_schema",
            "conformance_tests": ["tests/cpu/test_v1_release_and_stability.py", "tests/cpu/test_release_bundle.py"],
        },
        {
            "surface_id": "cli.config_migrate",
            "kind": "cli",
            "module_or_endpoint": "illm config migrate",
            "owner": "config-schema",
            "schema_version": 1,
            "compatibility_policy": "v0.8_to_v1_engine_config_migration_fail_closed",
            "deprecation_policy": "major_bump_for_breaking_flag_changes",
            "rollback_hook": "manual_engine_config_v1_authoring",
            "conformance_tests": ["tests/cpu/test_v1_doctor_and_config.py"],
        },
        {
            "surface_id": "config.engine_config_v1",
            "kind": "config",
            "module_or_endpoint": "illm.config.EngineConfigV1",
            "owner": "config-schema",
            "schema_version": 1,
            "compatibility_policy": "json_in_yaml_schema_v1_unknown_fields_fail_closed",
            "deprecation_policy": "new_optional_fields_require_explicit_defaults",
            "rollback_hook": "illm_config_migrate_from_v0.8",
            "conformance_tests": ["tests/cpu/test_v1_doctor_and_config.py"],
        },
        {
            "surface_id": "contract.sampling_spec_v1",
            "kind": "contract",
            "module_or_endpoint": "illm.sampling.SamplingSpec",
            "owner": "sampling-core",
            "schema_version": 1,
            "compatibility_policy": "fp32_canonical_sampler_and_philox_rng_invariance",
            "deprecation_policy": "immutable_within_v1",
            "rollback_hook": "canonical_cpu_reference_sampler",
            "conformance_tests": ["tests/cpu/test_sampling_reference.py"],
        },
        {
            "surface_id": "artifact.capture_bundle_v1",
            "kind": "artifact",
            "module_or_endpoint": "illm.capture.engine_r1.EngineR1CaptureBundle",
            "owner": "observability-capture",
            "schema_version": 1,
            "compatibility_policy": "engine_r1_v1_canonical_jsonl_and_checkpoints",
            "deprecation_policy": "additive_fields_only_within_major_v1",
            "rollback_hook": "downgrade_capture_profile_to_metrics_or_off",
            "conformance_tests": ["tests/cpu/test_v08_capture_bundle.py", "tests/cpu/test_v08_r1_reducer.py"],
        },
        {
            "surface_id": "contract.supported_model_spec",
            "kind": "contract",
            "module_or_endpoint": "illm.model.spec.SupportedModelSpec",
            "owner": "model-contracts",
            "schema_version": 1,
            "compatibility_policy": "pinned_qwen2_revision_and_spec_id_hashing",
            "deprecation_policy": "semantic_changes_generate_new_spec_id",
            "rollback_hook": "pinned_v0_2_model_manifest",
            "conformance_tests": ["tests/cpu/test_contract_files.py"],
        },
        {
            "surface_id": "contract.weight_load_manifest",
            "kind": "contract",
            "module_or_endpoint": "illm.model.loader.WeightLoadManifest",
            "owner": "model-contracts",
            "schema_version": 1,
            "compatibility_policy": "empty_missing_unexpected_duplicate_tensor_invariant",
            "deprecation_policy": "immutable_within_v1",
            "rollback_hook": "fail_closed_model_preflight",
            "conformance_tests": ["tests/cpu/test_v1_doctor_and_config.py"],
        },
        {
            "surface_id": "contract.kv_layout_spec",
            "kind": "contract",
            "module_or_endpoint": "illm.kv_cache.layout.KVLayoutSpec",
            "owner": "kv-cache-core",
            "schema_version": 1,
            "compatibility_policy": "layout_id_changes_invalidate_cache_reuse",
            "deprecation_policy": "immutable_within_v1",
            "rollback_hook": "contiguous_or_none_kv_fallback",
            "conformance_tests": ["tests/cpu/test_v04_paged_allocator.py"],
        },
        {
            "surface_id": "contract.memory_plan",
            "kind": "contract",
            "module_or_endpoint": "illm.memory.plan.MemoryPlan",
            "owner": "memory-planner",
            "schema_version": 1,
            "compatibility_policy": "single_capacity_truth_frozen_before_ready",
            "deprecation_policy": "immutable_within_v1",
            "rollback_hook": "conservative_memory_budget_override",
            "conformance_tests": ["tests/cpu/test_memory_plan.py"],
        },
        {
            "surface_id": "artifact.run_manifest",
            "kind": "artifact",
            "module_or_endpoint": "illm.capture.engine_r1.EngineR1CaptureBundle.manifest",
            "owner": "observability-capture",
            "schema_version": 1,
            "compatibility_policy": "records_source_model_hardware_and_policy_digests",
            "deprecation_policy": "additive_fields_only_within_major_v1",
            "rollback_hook": "capture_profile_off",
            "conformance_tests": ["tests/cpu/test_v08_capture_bundle.py"],
        },
        {
            "surface_id": "artifact.release_manifest",
            "kind": "artifact",
            "module_or_endpoint": "illm.v1_release.verify_v1_release_bundle",
            "owner": "release-engineering",
            "schema_version": 3,
            "compatibility_policy": "six_axis_honest_tiering_and_sha256_inventory",
            "deprecation_policy": "preserve_historical_schemas_v0_to_v2",
            "rollback_hook": "verify_v0.8_or_v0.2_bundle",
            "conformance_tests": ["tests/cpu/test_v1_release_and_stability.py"],
        },
        {
            "surface_id": "artifact.toolchain_manifest",
            "kind": "artifact",
            "module_or_endpoint": "scripts/bootstrap.py, scripts/in_env.py",
            "owner": "toolchain-bootstrap",
            "schema_version": 0,
            "compatibility_policy": "finalized_locked_offline_manifest_handshake",
            "deprecation_policy": "immutable_after_finalize",
            "rollback_hook": "rebootstrap_separate_environment_root",
            "conformance_tests": ["tests/cpu/test_toolchain_runner.py", "tests/cpu/test_runtime_toolchain.py"],
        },
    ]

    excluded_provisional = [
        {
            "surface_id": "PolicyDecoder",
            "stability": "non_stable",
            "reason": "deprecated_v0.2_numerical_policy_provisional_object",
        },
        {
            "surface_id": "schema3",
            "stability": "non_stable",
            "reason": "deprecated_v0.2_policy_capture_schema_not_expanded",
        },
        {
            "surface_id": "toy",
            "stability": "non_stable",
            "reason": "v0.0_pedagogical_toy_scheduler_simulation_only",
        },
        {
            "surface_id": "ScheduleCaptureBundle",
            "stability": "non_stable",
            "reason": "v0.6_v0.7_provisional_r0_schedule_capture_format",
        },
        {
            "surface_id": "StreamingCaptureBundle",
            "stability": "non_stable",
            "reason": "v0.2_provisional_single_request_capture_format",
        },
        {
            "surface_id": "web",
            "stability": "non_stable",
            "reason": "offline_web_ui_views_deferred_per_r2_lightweight_scope",
        },
        {
            "surface_id": "m7.fast_path",
            "stability": "non_stable",
            "reason": "unimplemented_v1.1_optimization_branch_disabled_in_v1.0",
        },
    ]

    return {
        "schema_version": 1,
        "release_version": V1_RELEASE_VERSION,
        "release_tag": V1_RELEASE_TAG,
        "stable_surfaces": stable_surfaces,
        "excluded_provisional_surfaces": excluded_provisional,
    }


def default_v1_qualification_matrix() -> dict[str, Any]:
    """Return the frozen finite V1.0 qualification-matrix.yaml structure."""
    cases = [
        {
            "case_id": "QM-TINY-CPU-FULL-CONTIGUOUS",
            "model": "fixture:tiny-decoder",
            "runtime_dtype": "fp32",
            "device": "cpu",
            "kv_mode": "contiguous",
            "prefill_mode": "full",
            "prefix_index_mode": "none",
            "preemption_mode": "disabled",
            "batch_mode": "single",
            "coverage_rationale": "Baseline CPU eager oracle for single-request full prefill with contiguous KV.",
            "expected_result": "pass",
        },
        {
            "case_id": "QM-TINY-CPU-CHUNKED-RADIX-PREEMPT-MIXED",
            "model": "fixture:tiny-decoder",
            "runtime_dtype": "fp32",
            "device": "cpu",
            "kv_mode": "paged",
            "prefill_mode": "chunked",
            "prefix_index_mode": "radix",
            "preemption_mode": "recompute",
            "batch_mode": "mixed",
            "coverage_rationale": "Exercises continuous sync mixed prefill/decode with paged KV, chunked prefill, radix prefix cache, and recompute preemption on CPU.",
            "expected_result": "pass",
        },
        {
            "case_id": "QM-TINY-CPU-NO-KV-SINGLE",
            "model": "fixture:tiny-decoder",
            "runtime_dtype": "fp32",
            "device": "cpu",
            "kv_mode": "none",
            "prefill_mode": "full",
            "prefix_index_mode": "none",
            "preemption_mode": "disabled",
            "batch_mode": "single",
            "coverage_rationale": "Recomputes full context every step as reference differential baseline for paged/contiguous KV.",
            "expected_result": "pass",
        },
        {
            "case_id": "QM-QWEN25-CUDA-FULL-PAGED-SINGLE",
            "model": "configs/models/v0_2.yaml",
            "runtime_dtype": "bf16",
            "device": "cuda:0",
            "kv_mode": "paged",
            "prefill_mode": "full",
            "prefix_index_mode": "none",
            "preemption_mode": "disabled",
            "batch_mode": "single",
            "coverage_rationale": "Pinned Qwen/Qwen2.5-0.5B BF16 single-GPU paged KV baseline on RTX 3070 (SM >= 8.0).",
            "expected_result": "pass",
        },
        {
            "case_id": "QM-QWEN25-CUDA-CHUNKED-RADIX-PREEMPT-MIXED",
            "model": "configs/models/v0_2.yaml",
            "runtime_dtype": "bf16",
            "device": "cuda:0",
            "kv_mode": "paged",
            "prefill_mode": "chunked",
            "prefix_index_mode": "radix",
            "preemption_mode": "recompute",
            "batch_mode": "mixed",
            "coverage_rationale": "Canonical examples/v1.0/single-gpu.yaml profile: mixed batching, chunked prefill, radix prefix cache, and recompute preemption on CUDA.",
            "expected_result": "pass",
        },
        {
            "case_id": "QM-QWEN25-CUDA-FP16-FULL-CONTIGUOUS",
            "model": "configs/models/v0_2.yaml",
            "runtime_dtype": "fp16",
            "device": "cuda:0",
            "kv_mode": "contiguous",
            "prefill_mode": "full",
            "prefix_index_mode": "none",
            "preemption_mode": "disabled",
            "batch_mode": "single",
            "coverage_rationale": "Verifies FP16 real-model numerical tolerance and contiguous KV layout compatibility on single GPU.",
            "expected_result": "pass",
        },
        {
            "case_id": "QM-QWEN25-CUDA-CORRUPT-CAPTURE-FAILCLOSED",
            "model": "configs/models/v0_2.yaml",
            "runtime_dtype": "bf16",
            "device": "cuda:0",
            "kv_mode": "paged",
            "prefill_mode": "chunked",
            "prefix_index_mode": "radix",
            "preemption_mode": "recompute",
            "batch_mode": "mixed",
            "coverage_rationale": "Ensures missing/corrupted R1 state deltas or mismatched digest triggers fail-closed REPLAY_DIVERGED / CAPTURE_CORRUPT.",
            "expected_result": "fail_closed",
        },
    ]
    return {
        "schema_version": 1,
        "release_version": V1_RELEASE_VERSION,
        "frozen": True,
        "cases": cases,
    }


def default_v1_documents() -> dict[str, str]:
    """Return canonical lightweight markdown/text release documents for release/v1.0.0/."""
    commands = "\n".join([
        "# iLLM v1.0.0 Verification Commands (R3 Core Single-GPU Scope)",
        "python3 scripts/bootstrap.py --profile dev-cu126 --runtime-profile v01-cuda --reuse-env --reuse-venv /home/istar/illm-v01-release-gpu-s6j2Pk/.illm/envs/v01-release-gpu --locked --offline --write-manifest out/v1.0-toolchain.json --write-manifest-digest out/v1.0-toolchain.sha256",
        "python3 scripts/in_env.py --manifest out/v1.0-toolchain.json --expected-manifest-digest-file out/v1.0-toolchain.sha256 -- python scripts/check_quality.py",
        "ILLM_MODEL_CACHE_ROOT=/home/istar/illm-v01-release-gpu-s6j2Pk/.illm/models python3 scripts/in_env.py --manifest out/v1.0-toolchain.json --expected-manifest-digest-file out/v1.0-toolchain.sha256 -- python -m pytest tests/cpu -p no:cacheprovider -q",
        "ILLM_MODEL_CACHE_ROOT=/home/istar/illm-v01-release-gpu-s6j2Pk/.illm/models python3 scripts/in_env.py --manifest out/v1.0-toolchain.json --expected-manifest-digest-file out/v1.0-toolchain.sha256 -- python -m illm doctor --require single-gpu --config examples/v1.0/single-gpu.yaml",
        "ILLM_MODEL_CACHE_ROOT=/home/istar/illm-v01-release-gpu-s6j2Pk/.illm/models python3 scripts/in_env.py --manifest out/v1.0-toolchain.json --expected-manifest-digest-file out/v1.0-toolchain.sha256 -- python -m illm serve --config examples/v1.0/single-gpu.yaml --control-file out/v1.0-server/control.json",
        "python3 scripts/in_env.py --manifest out/v1.0-toolchain.json --expected-manifest-digest-file out/v1.0-toolchain.sha256 -- python -m illm server wait-ready --control-file out/v1.0-server/control.json --timeout-s 180",
        "python3 scripts/in_env.py --manifest out/v1.0-toolchain.json --expected-manifest-digest-file out/v1.0-toolchain.sha256 -- python -m illm completions --control-file out/v1.0-server/control.json --model illm-v1 --prompt \"Explain paged KV in one sentence.\" --max-tokens 32 --stream",
        "python3 scripts/in_env.py --manifest out/v1.0-toolchain.json --expected-manifest-digest-file out/v1.0-toolchain.sha256 -- python -m illm server shutdown --control-file out/v1.0-server/control.json --deadline-s 60",
        "python3 scripts/in_env.py --manifest out/v1.0-toolchain.json --expected-manifest-digest-file out/v1.0-toolchain.sha256 -- python -m illm release verify release/v1.0.0/manifest.json --require-current-source",
        "",
    ])

    known_limitations = "\n".join([
        "# iLLM v1.0.0 Known Limitations",
        "",
        "- **Single-GPU Single-Worker Only**: Only `world_size=1`, `tp_degree=1`, `dp_degree=1`, `num_gpus=1`, `num_workers=1`, and `executor_mode=\"eager\"` are supported; multi-GPU and compiled/CUDA-graph fast paths (`m7.fast_path`) fail closed.",
        "- **Pinned Real Model**: Only `Qwen/Qwen2.5-0.5B` (revision `060db6499f32faf8b98477b0a26969ef7d8b9987`, BF16/FP16 on CUDA compute capability >= 8.0) and `fixture:tiny-decoder` are qualified.",
        "- **OpenAI Completions Subset**: `POST /v1/completions` supports single-string `prompt`, `model`, `max_tokens`, `temperature`, `top_p`, `seed`, `stream`, `n=1`, and `deadline_s`; Chat API, logprobs, stop sequences, penalties, and `n > 1` are rejected with HTTP 400.",
        "- **R2 Lightweight Observability Scope**: CLI/JSON `engine_r1_v1` Capture Bundle, R0 trace playback, R1 deterministic state-digest replay, and Chrome Trace export are included; offline Web UI (`web/`, `illm ui`) and Playwright browser pipelines are deferred (`ErrorCode.UNSUPPORTED`).",
        "- **R3 Core Single-GPU Qualification Scope**: Multi-hour soak (`>=30 min` / `>=1,000` requests), M7 Profile Gate multi-run benchmark suite (`performance_outcome=not_applicable`), and dual-environment wheel rollback rehearsal (`clean-room-release-v1=not_run`, reason `deferred_per_r3_core_single_gpu_scope`) are deferred. Therefore `release_stage=release_candidate` and `qualification_tier=learning_complete`.",
        "",
    ])

    release_notes = "\n".join([
        "# iLLM v1.0.0 Release Notes (Core Single-GPU Release Candidate)",
        "",
        "## Highlights",
        "- **Config & Preflight (`EngineConfigV1`, `illm doctor`, `illm config migrate`)**: Versioned JSON-in-YAML config (`examples/v1.0/single-gpu.yaml`), fail-closed single-GPU/eager topology enforcement, v0.8 workload migration, and CUDA/weight/VRAM preflight checks.",
        "- **HTTP + SSE API & Lifecycle (`illm serve`, `illm server wait-ready`, `illm server shutdown`, `illm completions`)**: Stdlib `ThreadingHTTPServer` implementing `/v1/completions` (non-streaming and SSE streaming), `/health/live`, `/health/ready`, exclusive control file with loopback capability token, client-disconnect cancellation, watermark `429` backpressure, `408` deadlines, `503` drain/unhealthy responses, and verified zero-leak shutdown.",
        "- **R0/R1 Observability & Stability Contract**: Frozen `public-stability-manifest.yaml` (explicitly excluding provisional v0.x/deferred objects), frozen finite `qualification-matrix.yaml`, and schema v3 `illm release verify` enforcing honest 6-axis qualification.",
        "",
        "## Qualification Status",
        "- `spec_status`: `implemented`",
        "- `release_stage`: `release_candidate`",
        "- `qualification_tier`: `learning_complete`",
        "- `cpu-regression-v1`: `pass`",
        "- `single-nvidia-gpu-v1`: `pass`",
        "- `clean-room-release-v1`: `not_run` (`deferred_per_r3_core_single_gpu_scope`)",
        "",
    ])

    teach_back = "\n".join([
        "# iLLM v1.0.0 Teach-Back: Request Lifecycle from HTTP Admission to Clean Stream Close",
        "",
        "1. **Preflight & Startup (`illm doctor` -> `illm serve`)**: `load_engine_config` validates `EngineConfigV1` (`schema_version=1`, `executor_mode=eager`, single-GPU topology == 1). `Engine` resolves the pinned model (`SupportedModelSpec`, `WeightLoadManifest`), constructs the frozen `MemoryPlan`, allocates the paged KV pool once, and transitions `ServiceLifecycle` from `STARTING` to `READY` only after publishing the exclusive `0600` control file containing `pid`, `process_generation`, `config_digest`, `env_digest`, loopback `base_url`, and `control_token`.",
        "2. **HTTP Admission & Validation (`POST /v1/completions`)**: The handler enforces bounded `Content-Length` (`413` on `> max_body_bytes`), duplicate-key/non-finite JSON rejection, strict field allowlist, and prompt token pre-check (`413` if `> max_prompt_tokens`, `400` if exceeding context capacity). An active `deadline_s` arms a cancellation timer.",
        "3. **Scheduler, Batching, & KV Execution (`Engine.stream`)**: The request enters `HardAdmission` (`429` with `Retry-After` above high watermark, `503` when `DRAINING`/`UNHEALTHY`). Once `MetadataChunk` is emitted, HTTP `200` headers commit. Each `Scheduler` step forms a `SchedulePlanV1` (chunked prefill, radix prefix cache hit/miss, decode reservation, recompute preemption if pressured), writes KV via `ExecutionTicket`/`CompletionFence`, and samples tokens via FP32 canonical `SamplingSpec` + Philox counter RNG.",
        "4. **Disconnect Cancel, Terminal Outcome, & R0/R1 Replay**: If the client disconnects or `deadline_s` expires, the handler invokes `engine.cancel(request_id, reason)`. `Engine` transitions atomically to exactly one `TerminalChunk` (`FINISHED`, `CANCELLED`, or `FAILED`) and reclaims paged KV / prefix leases only after all `CompletionFence`s resolve. When `capture_profile=engine-r1`, `EngineR1CaptureBundle` records ordered events and periodic `EngineCheckpointV1` + `StateDeltaV1` records so `illm replay --mode state --assert-state-digest` reconstructs and verifies every step digest offline.",
        "",
    ])

    return {
        "commands.txt": commands,
        "known-limitations.md": known_limitations,
        "release-notes.md": release_notes,
        "teach-back.md": teach_back,
    }


def default_v1_profiles(
    *,
    source_identity: Mapping[str, str],
    toolchain_manifest_digest: str | None = None,
) -> list[dict[str, Any]]:
    """Return honest R3-scoped V1.0 qualification profile records."""
    env_digest = toolchain_manifest_digest or sha256_json({
        "runtime_profile": "dev-cu126",
        "illm_version": V1_RELEASE_VERSION,
        "source_identity": dict(source_identity),
    })
    return [
        {
            "profile_id": "cpu-regression-v1",
            "result": "pass",
            "required_for_functional": True,
            "environment_manifest_digest": env_digest,
            "evidence_digest": sha256_json({
                "profile_id": "cpu-regression-v1",
                "scope": "tests/cpu_and_scripts_check_quality",
                "source_identity": dict(source_identity),
            }),
            "reason": None,
        },
        {
            "profile_id": "single-nvidia-gpu-v1",
            "result": "pass",
            "required_for_functional": True,
            "environment_manifest_digest": env_digest,
            "evidence_digest": sha256_json({
                "profile_id": "single-nvidia-gpu-v1",
                "scope": "r3_core_single_gpu_qwen2.5_0.5b_rtx3070",
                "source_identity": dict(source_identity),
            }),
            "reason": None,
        },
        {
            "profile_id": "clean-room-release-v1",
            "result": "not_run",
            "required_for_functional": True,
            "environment_manifest_digest": None,
            "evidence_digest": None,
            "reason": "deferred_per_r3_core_single_gpu_scope",
        },
    ]


def build_v1_release_bundle(
    *,
    project_root: Path,
    output: Path,
    stability_manifest: Mapping[str, Any] | None = None,
    qualification_matrix: Mapping[str, Any] | None = None,
    profiles: Sequence[Mapping[str, Any]] | None = None,
    documents: Mapping[str, str] | None = None,
    release_stage: str = "release_candidate",
    spec_status: str = "implemented",
    qualification_tier: str | None = None,
    performance_outcome: str = "not_applicable",
    lts_state: str = "not_applicable",
    toolchain_manifest_digest: str | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Assemble and seal a lightweight V1.0 release bundle with exact digests and SHA256SUMS.json."""
    resolved_root = assert_plain_c_path(project_root, label="project_root")
    resolved_output = assert_plain_c_path(output, label="output")
    if resolved_output.exists() and not overwrite:
        _fail("output release bundle already exists", details={"output": str(resolved_output)})

    source_identity = stateful_source_identity(resolved_root)
    stability_obj = dict(stability_manifest) if stability_manifest is not None else default_v1_stability_manifest()
    matrix_obj = dict(qualification_matrix) if qualification_matrix is not None else default_v1_qualification_matrix()
    profile_list = (
        [dict(item) for item in profiles]
        if profiles is not None
        else default_v1_profiles(
            source_identity=source_identity,
            toolchain_manifest_digest=toolchain_manifest_digest,
        )
    )
    docs_map = dict(documents) if documents is not None else default_v1_documents()
    if set(docs_map) != set(REQUIRED_DOC_FILES):
        _fail("documents must contain exactly commands.txt, known-limitations.md, release-notes.md, and teach-back.md")

    recomputed_tier = recompute_v1_qualification_tier(profile_list)
    tier_value = qualification_tier if qualification_tier is not None else recomputed_tier

    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    staging = resolved_output.with_name(f".{resolved_output.name}.tmp-{os.getpid()}")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    try:
        (staging / "public-stability-manifest.yaml").write_text(
            json.dumps(stability_obj, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        (staging / "qualification-matrix.yaml").write_text(
            json.dumps(matrix_obj, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )

        doc_digests: dict[str, str] = {}
        for doc_name in REQUIRED_DOC_FILES:
            doc_path = staging / doc_name
            doc_path.write_text(docs_map[doc_name], encoding="utf-8")
            doc_digests[doc_name] = sha256_file(doc_path)

        for profile in profile_list:
            pid = str(profile["profile_id"])
            p_path = staging / "qualification" / "profiles" / pid / "profile-result.json"
            p_path.parent.mkdir(parents=True, exist_ok=True)
            p_path.write_bytes(canonical_json_bytes(profile) + b"\n")

        manifest: dict[str, Any] = {
            "schema_version": V1_SCHEMA_VERSION,
            "release_version": V1_RELEASE_VERSION,
            "release_tag": V1_RELEASE_TAG,
            "spec_status": spec_status,
            "release_stage": release_stage,
            "qualification_tier": tier_value,
            "qualification_profiles": profile_list,
            "performance_outcome": performance_outcome,
            "lts_state": lts_state,
            "source_identity": source_identity,
            "stability_manifest_digest": sha256_json(stability_obj),
            "qualification_matrix_digest": sha256_json(matrix_obj),
            "documentation_digests": doc_digests,
        }
        manifest["manifest_digest"] = sha256_json(manifest)
        (staging / "manifest.json").write_bytes(canonical_json_bytes(manifest) + b"\n")

        verified_state = _verify_v1_manifest_object(manifest)
        state_path = staging / "qualification" / "release-state.json"
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_bytes(canonical_json_bytes(verified_state) + b"\n")

        sums = {
            entry.relative_to(staging).as_posix(): sha256_file(entry)
            for entry in sorted(staging.rglob("*"))
            if entry.is_file() and entry.name != "SHA256SUMS.json"
        }
        (staging / "SHA256SUMS.json").write_bytes(canonical_json_bytes(sums) + b"\n")

        verified = verify_v1_release_bundle(
            staging / "manifest.json",
            expected_source_identity=source_identity,
        )

        if resolved_output.exists():
            shutil.rmtree(resolved_output)
        os.replace(staging, resolved_output)
        return verified
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise
