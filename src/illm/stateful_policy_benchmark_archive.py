"""Read a byte-pinned formal V0.2 policy benchmark archive without a GPU runtime."""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Mapping, Sequence
from itertools import islice
from pathlib import Path
from typing import Any, cast

from illm.canonical import canonical_json_text, sha256_bytes, sha256_json
from illm.domain.errors import IllmError
from illm.policy_capture_contract import validate_execution_binding
from illm.policy_cpu_numerical_contract import NumericalEvidenceError, plain_path, strict_json
from illm.reference_qualification import SOURCE_FIELDS, _digest, _fs
from illm.stateful_policy_benchmark_allocator import PolicyMemoryAuthority
from illm.stateful_policy_benchmark_formal import derive_formal_benchmark
from illm.stateful_policy_gate_contract import (
    METRIC_REGISTRY_DIGEST, POLICY_GPU_PROFILE_ID, POLICY_PROFILE_RUNTIME_IDS, PROTOCOL_SHA256,
)
from illm.stateful_policy_release_documents import _read_bounded
from illm.stateful_qualification import _V02_VERSION


ARCHIVE_KIND = "illm-v02-policy-formal-benchmark-archive-v1"
_DTYPES = ("bf16", "fp16")
_INPUT_FILES = ("timing.json", "allocator.json", "requests.json")
_MODEL_FILES = {"profile.yaml", "model-spec.json", "weight-load-manifest.json"}
_ROOT_FILES = {"manifest.json", "models", "captures", *_INPUT_FILES}
_MANIFEST_FIELDS = {
    "schema_version", "report_kind", "protocol_sha256", "metric_registry_digest", "git_commit", "engine_version",
    "source_identity", "execution_binding", "hardware", "memory_budget_bytes", "files",
}
_HARDWARE_FIELDS = {
    "device", "cpu_threads", "torch_version", "python_version", "platform", "machine", "processor", "cuda_runtime",
    "live_free_memory_queried", "driver", "driver_digest", "hardware_digest", "gpu_name", "total_device_memory_bytes",
    "compute_capability", "multiprocessor_count",
}
_MODEL_FILE_LIMIT = 512 * 1024
_MANIFEST_LIMIT = 256 * 1024
_INPUT_LIMIT = 4 * 1024**2
_GIT_COMMIT = re.compile(r"[0-9a-f]{40}")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise NumericalEvidenceError("formal policy benchmark archive: " + message)


def _closed(value: object, fields: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or value.keys() != fields:
        raise NumericalEvidenceError(f"formal policy benchmark archive: {label} fields differ")
    return cast(dict[str, Any], value)


def _directory(path: Path, members: set[str] | None = None) -> Path:
    path = plain_path(_fs(path))
    _require(path.is_dir(), f"{path.name} must be an ordinary directory")
    if members is not None:
        _require({entry.name for entry in islice(path.iterdir(), len(members) + 1)} == members,
                 f"{path.name} does not contain exactly its required artifacts")
    return path


def _pinned_bytes(path: Path, pin: str, limit: int) -> bytes:
    raw = _read_bounded(path, limit, label="formal policy benchmark artifact")
    _require(bool(raw) and sha256_bytes(raw) == pin, f"{path.name} bytes differ from the pin")
    return raw


def _text(value: object) -> bool:
    return type(value) is str and bool(value.strip())


def _check_hardware(hardware: dict[str, Any], environment: Mapping[str, Any], budget: object) -> None:
    driver = _closed(hardware["driver"], {"kind", "reported_versions"}, "hardware driver")
    versions = driver["reported_versions"]
    capability = hardware["compute_capability"]
    total_bytes = hardware["total_device_memory_bytes"]
    sm_count = hardware["multiprocessor_count"]
    _require(hardware["device"] == "cuda:0" and type(hardware["cpu_threads"]) is int and hardware["cpu_threads"] == 1
             and hardware["live_free_memory_queried"] is False, "hardware device or runtime settings differ")
    _require(all(hardware[field] == environment[field] for field in ("python_version", "torch_version", "platform", "machine")),
             "hardware software identity differs from the execution binding")
    _require(_text(hardware["gpu_name"]) and hardware["cuda_runtime"] == "12.6"
             and (hardware["processor"] is None or _text(hardware["processor"]))
             and type(total_bytes) is int and 6 * 1024**3 <= total_bytes < 2**63
             and type(sm_count) is int and sm_count > 0
             and isinstance(capability, list) and len(capability) == 2
             and all(type(item) is int and item >= 0 for item in capability) and capability >= [8, 0],
             "required physical GPU facts are invalid")
    _require(driver["kind"] == "nvidia" and isinstance(versions, list) and bool(versions)
             and all(_text(version) for version in versions)
             and hardware["driver_digest"] == sha256_json(driver)
             and hardware["hardware_digest"] == sha256_json({key: value for key, value in hardware.items() if key != "hardware_digest"}),
             "hardware or driver digest differs from the recorded facts")
    _require(type(budget) is int and 0 < budget <= total_bytes, "configured memory budget is outside the recorded device capacity")


def _check_expected_environment(
    manifest: Mapping[str, Any], binding: Mapping[str, Any], hardware: Mapping[str, Any], expected: Mapping[str, Any],
) -> None:
    _require(expected.get("source_identity") == manifest["source_identity"], "portable environment source identity differs")
    _require(expected.get("runtime_profile_id") == POLICY_PROFILE_RUNTIME_IDS[POLICY_GPU_PROFILE_ID]
             and expected.get("project_version") == manifest["engine_version"], "portable environment runtime or project version differs")
    toolchain = binding["toolchain"]
    _require(toolchain["manifest_digest"] == expected.get("toolchain_manifest_digest")
             and toolchain["environment_id"] == expected.get("environment_id")
             and toolchain["lock_digest"] == expected.get("lock_digest"), "portable environment toolchain identity differs")
    probe = expected.get("runtime_probe")
    _require(isinstance(probe, Mapping) and probe.get("device") == "cuda"
             and probe.get("gpu_name") == hardware["gpu_name"]
             and probe.get("device_capability") == hardware["compute_capability"]
             and probe.get("cuda_build") == hardware["cuda_runtime"]
             and probe.get("torch") == hardware["torch_version"], "benchmark hardware or software differs from the portable environment probe")


def verify_formal_benchmark_archive(
    root: Path, *, manifest_sha256: str, expected_source_identity: Mapping[str, str] | None = None,
    expected_toolchain_manifest_digest: str | None = None,
    expected_environment: Mapping[str, Any] | None = None, expected_git_commit: str | None = None,
) -> dict[str, Any]:
    """Derive formal benchmark facts, optionally joining a verified portable environment."""
    _require(_digest(manifest_sha256), "an external manifest byte SHA-256 is required")
    root = _directory(root, _ROOT_FILES)
    raw = _pinned_bytes(root / "manifest.json", manifest_sha256, _MANIFEST_LIMIT)
    manifest = _closed(strict_json(raw.decode("utf-8"), label="benchmark archive manifest"), _MANIFEST_FIELDS, "manifest")
    _require(type(manifest["schema_version"]) is int and manifest["schema_version"] == 1
             and manifest["report_kind"] == ARCHIVE_KIND, "unsupported manifest schema or kind")
    _require(manifest["protocol_sha256"] == PROTOCOL_SHA256 and manifest["metric_registry_digest"] == METRIC_REGISTRY_DIGEST,
             "protocol or metric registry differs")
    _require(type(manifest["git_commit"]) is str and _GIT_COMMIT.fullmatch(manifest["git_commit"]) is not None
             and type(manifest["engine_version"]) is str and _V02_VERSION.fullmatch(manifest["engine_version"]) is not None,
             "git commit or engine version is invalid")
    if expected_git_commit is not None:
        _require(manifest["git_commit"] == expected_git_commit, "benchmark archive belongs to a different git commit")

    source = _closed(manifest["source_identity"], SOURCE_FIELDS, "source identity")
    _require(all(_digest(pin) for pin in source.values()), "source identity must contain three SHA-256 digests")
    if expected_source_identity is not None:
        _require(source == dict(expected_source_identity), "archive belongs to a different source")
    binding = validate_execution_binding(manifest["execution_binding"], archived_cuda=True)
    _require(binding["implementation_source_digest"] == source["project_root_digest"], "execution binding belongs to a different source")
    if expected_toolchain_manifest_digest is not None:
        _require(binding["toolchain"]["manifest_digest"] == expected_toolchain_manifest_digest,
                 "execution binding belongs to a different toolchain")
    hardware = _closed(manifest["hardware"], _HARDWARE_FIELDS, "hardware")
    _check_hardware(hardware, binding["environment"], manifest["memory_budget_bytes"])
    if expected_environment is not None:
        _check_expected_environment(manifest, binding, hardware, expected_environment)

    file_paths = {*_INPUT_FILES, *(f"models/{dtype}/{name}" for dtype in _DTYPES for name in _MODEL_FILES)}
    files = _closed(manifest["files"], file_paths, "file pins")
    _require(all(_digest(pin) for pin in files.values()), "file pins must be lowercase SHA-256 digests")
    models_root = _directory(root / "models", set(_DTYPES))
    authorities: dict[str, PolicyMemoryAuthority] = {}
    for dtype in _DTYPES:
        model = _directory(models_root / dtype, _MODEL_FILES)
        model_pins = {name: files[f"models/{dtype}/{name}"] for name in sorted(_MODEL_FILES)}
        for name, pin in model_pins.items():
            _pinned_bytes(model / name, pin, _MODEL_FILE_LIMIT)
        authorities[dtype] = PolicyMemoryAuthority(model / "profile.yaml", model, model_pins["model-spec.json"],
                                                    model_pins["weight-load-manifest.json"], manifest["memory_budget_bytes"])

    timing, allocator, requests = (
        strict_json(_pinned_bytes(root / name, files[name], _INPUT_LIMIT).decode("utf-8"), label=name) for name in _INPUT_FILES
    )
    _require(isinstance(allocator, dict) and allocator.get("device") == hardware["device"]
             and allocator.get("device_total_bytes") == hardware["total_device_memory_bytes"],
             "allocator and hardware device capacity differ")
    report = derive_formal_benchmark(_directory(root / "captures"), timing_input=timing, allocator_input=allocator,
                                     request_input=requests, memory_authorities=authorities, identity=manifest)
    result = {**report, "archive_manifest_sha256": manifest_sha256}
    result["verification_digest"] = sha256_json({key: value for key, value in result.items() if key != "verification_digest"})
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        report = verify_formal_benchmark_archive(args.root, manifest_sha256=args.manifest_sha256)
    except (OSError, ValueError, IllmError) as exc:
        print(canonical_json_text({"status": "invalid_input", "error": str(exc), "gpu_authorized": False}), file=sys.stderr)
        return 1
    print(canonical_json_text(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
