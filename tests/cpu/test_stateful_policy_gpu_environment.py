"""Exercise offline CUDA receipt checks using a synthetic V0.2 source binding."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from illm.canonical import canonical_json_bytes, sha256_bytes, sha256_json
from illm.domain.errors import IllmError
from illm.policy_cpu_numerical_contract import NumericalEvidenceError
from illm.reference_qualification import BASE_LOCKS, _entries_digest, _fs
from illm.stateful_policy_gate_contract import V01_REAL_PROFILE_EVIDENCE_DIGEST
from illm.stateful_policy_gpu_environment import verify_policy_gpu_environment


_ROOT = Path(__file__).resolve().parents[2]
_PUBLISHED = _fs(_ROOT / "release/v0.1.0/qualification/profiles/real-model-single-gpu-v1/evidence"
                 / V01_REAL_PROFILE_EVIDENCE_DIGEST)
_PROJECT_METADATA = b'[project]\nname = "illm"\nversion = "0.2.0.dev0"\n'
_RECORDED_SOURCE = "/nonexistent/portable-receipt-source"
_PROFILE = "unit-portable-receipt"


def _seal(root: Path, manifest: dict[str, Any]) -> str:
    digest = sha256_json({key: value for key, value in manifest.items() if key != "manifest_digest"})
    manifest["manifest_digest"] = digest
    (root / "toolchain.json").write_bytes(canonical_json_bytes(manifest) + b"\n")
    (root / "toolchain.sha256").write_bytes((digest + "\n").encode("ascii"))
    return digest


@pytest.fixture
def receipt(tmp_path: Path) -> tuple[Path, dict[str, str], dict[str, Any]]:
    root = tmp_path / "receipt"
    locks = root / "locks"
    locks.mkdir(parents=True)
    for name in (*BASE_LOCKS, "runtime-lock.json"):
        (locks / name).write_bytes((_PUBLISHED / "locks" / name).read_bytes())
    (locks / "pyproject.toml").write_bytes(_PROJECT_METADATA)
    provenance = json.loads((_PUBLISHED / "source-provenance.json").read_bytes())
    provenance["project_files"]["pyproject.toml"] = sha256_bytes(_PROJECT_METADATA)
    source: dict[str, str] = provenance["source_identity"]
    source["project_root_digest"] = _entries_digest(provenance["project_files"])
    provenance["project_version"] = "0.2.0.dev0"
    (root / "source-provenance.json").write_bytes(canonical_json_bytes(provenance) + b"\n")
    manifest: dict[str, Any] = json.loads((_PUBLISHED / "toolchain.json").read_bytes())
    environment = f"{_RECORDED_SOURCE}/.illm/envs/{_PROFILE}"
    manifest.update(project_root=_RECORDED_SOURCE, environment_root=environment, profile=_PROFILE,
                    python_executable=environment + "/bin/python", entrypoints={"illm": environment + "/bin/illm"},
                    artifact_cache="/nonexistent/runtime-cache", project_root_digest=source["project_root_digest"])
    manifest["installed_packages"]["illm"] = provenance["project_version"]
    _seal(root, manifest)
    return root, source, manifest


def test_reads_exact_receipt_without_accessing_recorded_host_paths(receipt: tuple[Path, dict[str, str], dict[str, Any]]) -> None:
    root, source, manifest = receipt
    report = verify_policy_gpu_environment(root, expected_source_identity=source,
                                           expected_toolchain_manifest_digest=manifest["manifest_digest"])
    assert report == {
        "source_identity": source, "project_version": "0.2.0.dev0",
        "toolchain_manifest_digest": manifest["manifest_digest"],
        "environment_id": manifest["environment_id"], "lock_digest": manifest["lock_digest"],
        "runtime_profile_id": "py312-linux-x86_64-cu126", "runtime_probe": manifest["runtime_probe"],
    }
    with_paths = verify_policy_gpu_environment(
        root, expected_source_identity=source, expected_toolchain_manifest_digest=manifest["manifest_digest"],
        include_launch_paths=True,
    )
    assert with_paths.pop("launch_paths") == {name: manifest[name] for name in ("project_root", "python_executable")}
    assert with_paths == report


@pytest.mark.parametrize("fault", ["source-pin", "toolchain-pin", "sidecar", "extra-lock", "lock-bytes", "hard-link", "size"])
def test_refuses_wrong_pins_or_file_inventory(receipt: tuple[Path, dict[str, str], dict[str, Any]], fault: str) -> None:
    root, source, manifest = receipt
    digest = manifest["manifest_digest"]
    if fault == "source-pin":
        source["bootstrap_digest"] = "0" * 64
    elif fault == "toolchain-pin":
        digest = "0" * 64
    elif fault == "sidecar":
        (root / "toolchain.sha256").write_bytes(b"0" * 64 + b"\n")
    elif fault == "extra-lock":
        (root / "locks/extra.json").write_bytes(b"{}")
    elif fault == "lock-bytes":
        path = root / "locks/runtime-lock.json"
        path.write_bytes(path.read_bytes() + b" ")
    elif fault == "hard-link":
        os.link(root / "toolchain.json", root.parent / "alias.json")
    else:
        (root / "toolchain.json").write_bytes(b"x" * (512 * 1024 + 1))
    with pytest.raises((NumericalEvidenceError, IllmError)):
        verify_policy_gpu_environment(root, expected_source_identity=source, expected_toolchain_manifest_digest=digest)


@pytest.mark.parametrize(("fault", "message"), [
    ("runtime", "pinned Linux"),
    ("path", "bootstrap paths"),
    ("uuid", "UUID4"),
    ("capability", "bootstrap contract"),
    ("toolchain-fields", "receipt fields"),
    ("probe-fields", "probe fields"),
])
def test_refuses_rehashed_inconsistent_cuda_claims(
    receipt: tuple[Path, dict[str, str], dict[str, Any]], fault: str, message: str,
) -> None:
    root, source, manifest = receipt
    if fault == "runtime":
        manifest["runtime_profile_id"] = "py312-linux-x86_64-cpu"
    elif fault == "path":
        manifest["python_executable"] = "/unrelated/bin/python"
    elif fault == "uuid":
        manifest["environment_id"] = "a-reused-environment"
    elif fault == "capability":
        manifest["runtime_probe"]["device_capability"] = [8, 0]
    elif fault == "toolchain-fields":
        manifest["extra"] = False
    else:
        manifest["runtime_probe"]["extra"] = False
    digest = _seal(root, manifest)
    with pytest.raises(NumericalEvidenceError, match=message):
        verify_policy_gpu_environment(root, expected_source_identity=source, expected_toolchain_manifest_digest=digest)
