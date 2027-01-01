"""CPU unit and contract tests for V1.0 stability manifest, qualification matrix, and release verification."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from illm.canonical import canonical_json_bytes, sha256_file, sha256_json
from illm.cli import main as cli_main
from illm.domain.errors import ErrorCode, IllmError
from illm.release import verify_release_bundle
from illm.stateful_qualification import _source_provenance, stateful_source_identity
from illm.v1_release import (
    MAX_V1_FILE_BYTES,
    PROVISIONAL_EXCLUDED_SURFACES,
    V1_REQUIRED_PROFILES,
    build_v1_release_bundle,
    recompute_v1_qualification_tier,
    verify_public_stability_manifest,
    verify_qualification_matrix,
    verify_v1_release_bundle,
)

ROOT = Path(__file__).resolve().parents[2]


def _resign_copied_bundle(bundle_root: Path) -> None:
    manifest_path = bundle_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    stability = json.loads((bundle_root / "public-stability-manifest.yaml").read_text(encoding="utf-8"))
    matrix = json.loads((bundle_root / "qualification-matrix.yaml").read_text(encoding="utf-8"))
    manifest["stability_manifest_digest"] = sha256_json(stability)
    manifest["qualification_matrix_digest"] = sha256_json(matrix)
    manifest["documentation_digests"] = {
        name: sha256_file(bundle_root / name)
        for name in ("commands.txt", "known-limitations.md", "release-notes.md", "teach-back.md")
    }
    manifest.pop("manifest_digest", None)
    manifest["manifest_digest"] = sha256_json(manifest)
    manifest_path.write_bytes(canonical_json_bytes(manifest) + b"\n")

    for profile in manifest["qualification_profiles"]:
        pid = str(profile["profile_id"])
        p_path = bundle_root / "qualification" / "profiles" / pid / "profile-result.json"
        p_path.parent.mkdir(parents=True, exist_ok=True)
        p_path.write_bytes(canonical_json_bytes(profile) + b"\n")

    recomputed = recompute_v1_qualification_tier(manifest["qualification_profiles"])
    state = dict(manifest)
    state["recomputed_qualification_tier"] = recomputed
    state["verification_digest"] = sha256_json(state)
    (bundle_root / "qualification" / "release-state.json").write_bytes(
        canonical_json_bytes(state) + b"\n"
    )

    sums = {
        entry.relative_to(bundle_root).as_posix(): sha256_file(entry)
        for entry in sorted(bundle_root.rglob("*"))
        if entry.is_file() and entry.name != "SHA256SUMS.json"
    }
    (bundle_root / "SHA256SUMS.json").write_bytes(canonical_json_bytes(sums) + b"\n")


def test_v1_required_profiles_and_recompute_tier() -> None:
    assert V1_REQUIRED_PROFILES == {
        "cpu-regression-v1",
        "single-nvidia-gpu-v1",
        "clean-room-release-v1",
    }

    def p(pid: str, result: str) -> dict[str, Any]:
        return {
            "profile_id": pid,
            "result": result,
            "required_for_functional": True,
            "environment_manifest_digest": "a" * 64 if result == "pass" else None,
            "evidence_digest": "b" * 64 if result == "pass" else None,
            "reason": None if result == "pass" else "not_run",
        }

    assert recompute_v1_qualification_tier([
        p("cpu-regression-v1", "fail"),
        p("single-nvidia-gpu-v1", "pass"),
        p("clean-room-release-v1", "pass"),
    ]) == "unqualified"

    assert recompute_v1_qualification_tier([
        p("cpu-regression-v1", "pass"),
        p("single-nvidia-gpu-v1", "pass"),
        p("clean-room-release-v1", "not_run"),
    ]) == "learning_complete"

    assert recompute_v1_qualification_tier([
        p("cpu-regression-v1", "pass"),
        p("single-nvidia-gpu-v1", "not_run"),
        p("clean-room-release-v1", "not_run"),
    ]) == "learning_complete"

    assert recompute_v1_qualification_tier([
        p("cpu-regression-v1", "pass"),
        p("single-nvidia-gpu-v1", "pass"),
        p("clean-room-release-v1", "pass"),
    ]) == "functionally_qualified"


def test_checked_in_v1_release_bundle_verifies_with_current_source() -> None:
    manifest_path = ROOT / "release" / "v1.0.0" / "manifest.json"
    assert manifest_path.is_file()
    expected_source = stateful_source_identity(ROOT)

    verified = verify_v1_release_bundle(manifest_path, expected_source_identity=expected_source)
    assert verified["schema_version"] == 3
    assert verified["release_version"] == "1.0.0"
    assert verified["release_tag"] == "v1.0.0"
    assert verified["spec_status"] == "implemented"
    assert verified["release_stage"] == "release_candidate"
    assert verified["qualification_tier"] == "learning_complete"
    assert verified["recomputed_qualification_tier"] == "learning_complete"
    assert verified["performance_outcome"] == "not_applicable"
    assert verified["lts_state"] == "not_applicable"

    by_id = {p["profile_id"]: p for p in verified["qualification_profiles"]}
    assert by_id["cpu-regression-v1"]["result"] == "pass"
    assert by_id["single-nvidia-gpu-v1"]["result"] == "pass"
    assert by_id["clean-room-release-v1"]["result"] == "not_run"
    assert by_id["clean-room-release-v1"]["reason"] == "deferred_per_r3_core_single_gpu_scope"

    # Dispatch through illm.release.verify_release_bundle and CLI
    assert verify_release_bundle(manifest_path, expected_source_identity=expected_source) == verified
    assert cli_main(["release", "verify", str(manifest_path), "--require-current-source"]) == 0

    # Lightweight R4 compliance: zero wheels, every file <= 1 MiB
    for entry in (ROOT / "release" / "v1.0.0").rglob("*"):
        if entry.is_file():
            assert entry.suffix.lower() != ".whl"
            assert entry.stat().st_size <= MAX_V1_FILE_BYTES

    # Verify docs/ and release/ are excluded from stateful_source_identity
    provenance_files = _source_provenance(ROOT)["project_files"]
    assert not any(key.startswith("docs/") or key.startswith("release/") for key in provenance_files)


@pytest.mark.parametrize(
    ("field", "forged_value"),
    [
        ("qualification_tier", "stable_released"),
        ("qualification_tier", "functionally_qualified"),
        ("release_stage", "released"),
        ("spec_status", "released"),
        ("performance_outcome", "Adopt"),
        ("lts_state", "promoted"),
    ],
)
def test_honest_tiering_rejects_forged_claims_without_clean_room_pass(
    tmp_path: Path,
    field: str,
    forged_value: str,
) -> None:
    bundle_copy = tmp_path / "v1.0.0"
    shutil.copytree(ROOT / "release" / "v1.0.0", bundle_copy)
    manifest_path = bundle_copy / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest[field] = forged_value
    if field == "release_stage" and forged_value == "released":
        manifest["spec_status"] = "released"
    manifest_path.write_bytes(canonical_json_bytes(manifest) + b"\n")
    _resign_copied_bundle(bundle_copy)

    with pytest.raises(IllmError) as exc:
        verify_v1_release_bundle(manifest_path)
    assert exc.value.code is ErrorCode.INVALID_ARGUMENT


def test_honest_tiering_rejects_learning_complete_when_cpu_fails(tmp_path: Path) -> None:
    bundle_copy = tmp_path / "v1.0.0"
    shutil.copytree(ROOT / "release" / "v1.0.0", bundle_copy)
    manifest_path = bundle_copy / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for profile in manifest["qualification_profiles"]:
        if profile["profile_id"] == "cpu-regression-v1":
            profile["result"] = "fail"
            profile["environment_manifest_digest"] = None
            profile["evidence_digest"] = None
            profile["reason"] = "cpu_failure"
    manifest["qualification_tier"] = "learning_complete"
    manifest_path.write_bytes(canonical_json_bytes(manifest) + b"\n")
    _resign_copied_bundle(bundle_copy)

    with pytest.raises(IllmError) as exc:
        verify_v1_release_bundle(manifest_path)
    assert exc.value.code is ErrorCode.INVALID_ARGUMENT


@pytest.mark.parametrize("provisional", PROVISIONAL_EXCLUDED_SURFACES)
def test_stability_manifest_rejects_provisional_objects_in_stable_surfaces(
    tmp_path: Path,
    provisional: str,
) -> None:
    bundle_copy = tmp_path / "v1.0.0"
    shutil.copytree(ROOT / "release" / "v1.0.0", bundle_copy)
    stability_path = bundle_copy / "public-stability-manifest.yaml"
    stability = json.loads(stability_path.read_text(encoding="utf-8"))
    stability["stable_surfaces"].append({
        "surface_id": f"bad.{provisional}",
        "kind": "api",
        "module_or_endpoint": f"illm.{provisional}",
        "owner": "nobody",
        "schema_version": 1,
        "compatibility_policy": "none",
        "deprecation_policy": "none",
        "rollback_hook": "none",
        "conformance_tests": ["tests/cpu/test_v1_release_and_stability.py"],
    })
    stability_path.write_text(json.dumps(stability, indent=2), encoding="utf-8")
    _resign_copied_bundle(bundle_copy)

    with pytest.raises(IllmError) as exc:
        verify_v1_release_bundle(bundle_copy / "manifest.json")
    assert exc.value.code is ErrorCode.INVALID_ARGUMENT
    assert "provisional" in exc.value.message.lower()


def test_stability_manifest_validates_schema_and_rejects_missing_fields(tmp_path: Path) -> None:
    real_stability = ROOT / "release" / "v1.0.0" / "public-stability-manifest.yaml"
    parsed = verify_public_stability_manifest(real_stability)
    assert parsed["schema_version"] == 1
    assert len(parsed["stable_surfaces"]) >= 15

    bad_path = tmp_path / "public-stability-manifest.yaml"
    bad = json.loads(real_stability.read_text(encoding="utf-8"))
    del bad["stable_surfaces"][0]["rollback_hook"]
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(IllmError) as exc:
        verify_public_stability_manifest(bad_path)
    assert exc.value.code is ErrorCode.INVALID_ARGUMENT


def test_qualification_matrix_schema_and_rejections(tmp_path: Path) -> None:
    real_matrix = ROOT / "release" / "v1.0.0" / "qualification-matrix.yaml"
    parsed = verify_qualification_matrix(real_matrix)
    assert parsed["schema_version"] == 1
    assert parsed["frozen"] is True
    assert 1 <= len(parsed["cases"]) <= 64

    bad_path = tmp_path / "qualification-matrix.yaml"
    bad = json.loads(real_matrix.read_text(encoding="utf-8"))
    bad["frozen"] = False
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(IllmError):
        verify_qualification_matrix(bad_path)

    dup = json.loads(real_matrix.read_text(encoding="utf-8"))
    dup["cases"].append(dict(dup["cases"][0]))
    bad_path.write_text(json.dumps(dup), encoding="utf-8")
    with pytest.raises(IllmError, match="duplicate"):
        verify_qualification_matrix(bad_path)

    wildcard = json.loads(real_matrix.read_text(encoding="utf-8"))
    wildcard["cases"][0]["model"] = "*"
    bad_path.write_text(json.dumps(wildcard), encoding="utf-8")
    with pytest.raises(IllmError, match="wildcards"):
        verify_qualification_matrix(bad_path)


def test_bundle_rejects_checksum_tamper_unindexed_and_oversize_files(tmp_path: Path) -> None:
    bundle_copy = tmp_path / "v1.0.0"
    shutil.copytree(ROOT / "release" / "v1.0.0", bundle_copy)

    # 1. Checksum tamper
    (bundle_copy / "teach-back.md").write_text("tampered content\n", encoding="utf-8")
    with pytest.raises(IllmError, match="checksum mismatch"):
        verify_v1_release_bundle(bundle_copy / "manifest.json")

    # 2. Unindexed file
    bundle_unindexed = tmp_path / "unindexed"
    shutil.copytree(ROOT / "release" / "v1.0.0", bundle_unindexed)
    (bundle_unindexed / "stray.txt").write_text("unindexed\n", encoding="utf-8")
    with pytest.raises(IllmError, match="coverage"):
        verify_v1_release_bundle(bundle_unindexed / "manifest.json")

    # 3. Oversize (> 1 MiB) file
    bundle_big = tmp_path / "oversize"
    shutil.copytree(ROOT / "release" / "v1.0.0", bundle_big)
    (bundle_big / "commands.txt").write_bytes(b"x" * (MAX_V1_FILE_BYTES + 1))
    _resign_copied_bundle(bundle_big)
    with pytest.raises(IllmError, match="1 MiB"):
        verify_v1_release_bundle(bundle_big / "manifest.json")

    # 4. Wheel file rejected
    bundle_whl = tmp_path / "wheel"
    shutil.copytree(ROOT / "release" / "v1.0.0", bundle_whl)
    (bundle_whl / "illm-1.0.0-py3-none-any.whl").write_bytes(b"not-allowed")
    with pytest.raises(IllmError, match="wheel"):
        verify_v1_release_bundle(bundle_whl / "manifest.json")

    # 5. Source identity mismatch
    with pytest.raises(IllmError) as src_exc:
        verify_v1_release_bundle(
            ROOT / "release" / "v1.0.0" / "manifest.json",
            expected_source_identity={
                "project_root_digest": "0" * 64,
                "bootstrap_digest": "0" * 64,
                "base_lock_digest": "0" * 64,
            },
        )
    assert src_exc.value.code is ErrorCode.TOOLCHAIN_MISMATCH


def test_build_v1_release_bundle_helper_creates_verifiable_bundle(tmp_path: Path) -> None:
    out_dir = tmp_path / "built-v1.0.0"
    result = build_v1_release_bundle(project_root=ROOT, output=out_dir)
    assert result["schema_version"] == 3
    assert result["qualification_tier"] == "learning_complete"
    assert verify_v1_release_bundle(
        out_dir / "manifest.json",
        expected_source_identity=stateful_source_identity(ROOT),
    ) == result


def test_v1_release_module_imports_no_tensor_libraries() -> None:
    program = (
        "import sys; from illm.v1_release import verify_v1_release_bundle; "
        "assert not any(name.split('.')[0] in {'torch', 'transformers', 'safetensors', 'tokenizers'} for name in sys.modules); "
        "print('ok')"
    )
    proc = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"
