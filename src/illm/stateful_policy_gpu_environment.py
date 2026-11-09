"""Read a copied V0.2 CUDA bootstrap receipt using caller-pinned identities."""

from __future__ import annotations

import re
from collections.abc import Mapping
from itertools import islice
from pathlib import Path, PurePosixPath
from typing import Any, cast
from uuid import RFC_4122, UUID

from illm.policy_cpu_numerical_contract import NumericalEvidenceError, plain_path, strict_json
from illm.reference_qualification import BASE_LOCKS, SOURCE_FIELDS, _digest, _fs, _verify_toolchain
from illm.stateful_policy_gate_contract import POLICY_GPU_PROFILE_ID, POLICY_PROFILE_RUNTIME_IDS
from illm.stateful_policy_release_documents import _read_bounded
from illm.stateful_qualification import _verify_v02_source


_RUNTIME_ID = POLICY_PROFILE_RUNTIME_IDS[POLICY_GPU_PROFILE_ID]
_ROOT_FILES = {"source-provenance.json", "toolchain.json", "toolchain.sha256", "locks"}
_LOCK_FILES = {*BASE_LOCKS, "pyproject.toml", "runtime-lock.json"}
_TOOLCHAIN_FIELDS = {
    "schema_version", "finalized", "profile", "os", "arch", "python_version",
    "project_root", "environment_root", "python_executable", "entrypoints",
    "installed_packages", "environment_id", "bootstrap_digest", "lock_digest",
    "project_root_digest", "manifest_digest", "runtime_profile_id", "runtime_lock_digest",
    "runtime_artifacts", "artifact_cache", "runtime_probe",
}
_PROBE_FIELDS = {
    "torch", "transformers", "safetensors", "tokenizers", "cuda_build", "smoke_sum",
    "device", "gpu_name", "device_capability", "compiled_arches",
}
_PROFILE = re.compile(r"[a-z0-9][a-z0-9-]{0,47}")
_MAX_PROVENANCE_BYTES = 4 * 1024**2
_MAX_RECEIPT_BYTES = 512 * 1024


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise NumericalEvidenceError("policy GPU environment: " + message)


def _directory(path: Path, expected: set[str]) -> Path:
    root = plain_path(_fs(path))
    _require(root.is_dir(), "receipt root and locks must be ordinary directories")
    names = {item.name for item in islice(root.iterdir(), len(expected) + 1)}
    _require(names == expected, "receipt or lock inventory differs")
    return root


def _json(raw: bytes, label: str) -> dict[str, Any]:
    value = strict_json(raw, label=label)
    if not isinstance(value, dict):
        raise NumericalEvidenceError(f"policy GPU environment: {label} must be an object")
    return cast(dict[str, Any], value)


def _linux_path(value: object) -> PurePosixPath:
    if (not isinstance(value, str) or not value.startswith("/") or value.startswith("//")
            or "\\" in value or any(ord(character) < 32 for character in value)):
        raise NumericalEvidenceError("policy GPU environment: recorded path is not an absolute Linux path")
    path = PurePosixPath(value)
    _require(path.as_posix() == value and ".." not in path.parts, "recorded path is not canonical")
    return path


def _environment_id(value: object) -> str:
    try:
        if not isinstance(value, str):
            raise ValueError
        parsed = UUID(value)
    except ValueError as exc:
        raise NumericalEvidenceError("policy GPU environment: environment ID must be a canonical UUID4") from exc
    _require(parsed.version == 4 and parsed.variant == RFC_4122 and str(parsed) == value,
             "environment ID must be a canonical UUID4")
    return value


def _verify_manifest_shape(toolchain: Mapping[str, Any], expected_digest: str) -> None:
    _require(toolchain.keys() == _TOOLCHAIN_FIELDS, "toolchain receipt fields differ")
    _require(toolchain["manifest_digest"] == expected_digest, "toolchain differs from the externally pinned manifest")
    _require(toolchain["runtime_profile_id"] == _RUNTIME_ID and toolchain["os"] == "Linux" and toolchain["arch"] == "x86_64",
             "toolchain must use the pinned Linux x86_64 CUDA runtime")
    _environment_id(toolchain["environment_id"])
    profile = toolchain["profile"]
    if not isinstance(profile, str) or _PROFILE.fullmatch(profile) is None:
        raise NumericalEvidenceError("policy GPU environment: bootstrap profile is invalid")
    project = _linux_path(toolchain["project_root"])
    environment = _linux_path(toolchain["environment_root"])
    python = _linux_path(toolchain["python_executable"])
    _linux_path(toolchain["artifact_cache"])
    _require(environment == project / ".illm" / "envs" / profile and python == environment / "bin" / "python"
             and toolchain["entrypoints"] == {"illm": str(environment / "bin" / "illm")},
             "recorded bootstrap paths are inconsistent")


def _verify_probe(value: object) -> dict[str, Any]:
    if not isinstance(value, dict) or value.keys() != _PROBE_FIELDS:
        raise NumericalEvidenceError("policy GPU environment: recorded runtime probe fields differ")
    arches = value["compiled_arches"]
    _require(value["device"] == "cuda" and value["cuda_build"] == "12.6"
             and type(value["smoke_sum"]) is float and value["smoke_sum"] == 3.0
             and isinstance(value["gpu_name"], str) and bool(value["gpu_name"].strip())
             and value["device_capability"] == [8, 6] and isinstance(arches, list)
             and all(isinstance(arch, str) and arch for arch in arches) and "sm_86" in arches
             and len(set(arches)) == len(arches), "recorded CUDA probe differs from the locked bootstrap contract")
    return cast(dict[str, Any], value)


def verify_policy_gpu_environment(
    root: Path, *, expected_source_identity: Mapping[str, str], expected_toolchain_manifest_digest: str,
    include_launch_paths: bool = False,
) -> dict[str, Any]:
    """Verify portable receipt bytes without accessing the producer host."""
    expected_source = dict(expected_source_identity)
    _require(expected_source.keys() == SOURCE_FIELDS and all(_digest(value) for value in expected_source.values()),
             "an independently pinned source identity is required")
    _require(_digest(expected_toolchain_manifest_digest), "an independently pinned toolchain digest is required")
    root = _directory(root, _ROOT_FILES)
    locks = _directory(root / "locks", _LOCK_FILES)
    limits = {
        root / "source-provenance.json": _MAX_PROVENANCE_BYTES,
        root / "toolchain.json": _MAX_RECEIPT_BYTES,
        root / "toolchain.sha256": 65,
        **{locks / name: _MAX_RECEIPT_BYTES for name in _LOCK_FILES},
    }
    # Both semantic readers consume the same bounded bytes that were checked here.
    snapshot = {path: _read_bounded(path, limit, label="policy GPU environment receipt") for path, limit in limits.items()}
    _directory(root, _ROOT_FILES)
    _directory(locks, _LOCK_FILES)
    _require(snapshot[root / "toolchain.sha256"] == (expected_toolchain_manifest_digest + "\n").encode("ascii"),
             "toolchain digest sidecar differs")
    provenance = _json(snapshot[root / "source-provenance.json"], "source provenance")
    manifest = _json(snapshot[root / "toolchain.json"], "toolchain manifest")
    _verify_manifest_shape(manifest, expected_toolchain_manifest_digest)
    probe = _verify_probe(manifest["runtime_probe"])
    try:
        identity, versions = _verify_v02_source(root, expected_source, read_bytes=snapshot.__getitem__)
        toolchain = _verify_toolchain(root, identity, versions, read_bytes=snapshot.__getitem__)
    except (KeyError, TypeError, ValueError) as exc:
        raise NumericalEvidenceError("policy GPU environment: embedded source or lock evidence is malformed") from exc
    result = {
        "source_identity": identity,
        "project_version": provenance["project_version"],
        "toolchain_manifest_digest": toolchain["manifest_digest"],
        "environment_id": toolchain["environment_id"],
        "lock_digest": toolchain["lock_digest"],
        "runtime_profile_id": toolchain["runtime_profile_id"],
        "runtime_probe": probe,
    }
    if include_launch_paths:
        result["launch_paths"] = {name: toolchain[name] for name in ("project_root", "python_executable")}
    return result
