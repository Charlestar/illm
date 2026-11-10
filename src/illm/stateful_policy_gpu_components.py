"""Read the same-source numerical and benchmark components of a V0.2 GPU profile."""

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
from illm.policy_cpu_numerical_contract import NumericalEvidenceError, plain_path, strict_json
from illm.reference_qualification import SOURCE_FIELDS, _digest, _fs
from illm.stateful_policy_benchmark_archive import verify_formal_benchmark_archive
from illm.stateful_policy_decode_archive import verify_policy_real_decode_archive
from illm.stateful_policy_gate_contract import INPUT_BYTES_SHA256, INPUT_MANIFEST_DIGEST, POLICY_GPU_PROFILE_ID, PROTOCOL_SHA256
from illm.stateful_policy_gpu_environment import verify_policy_gpu_environment
from illm.stateful_policy_gpu_process_archive import PolicyGpuProcessEvidence, verify_policy_gpu_process_archive
from illm.stateful_policy_gpu_process_records import WORKER_SLOTS
from illm.stateful_policy_release_documents import _read_bounded
from illm.stateful_release import BENCHMARKS


ARCHIVE_KIND = "illm-v02-policy-gpu-components-v1"
_RESULT_KIND = "illm-v02-policy-gpu-components-readback-v1"
_DTYPES = ("bf16", "fp16")
_COMPONENTS = ("decode", "reproduction", "per-op", "compatibility", "per-op-reproduction")
_MANIFEST_FIELDS = {
    "schema_version", "report_kind", "protocol_sha256", "input_manifest_digest", "source_identity",
    "git_commit", "toolchain_manifest_digest", "numerical_manifest_sha256", "benchmark_manifest_sha256",
}
_GIT_COMMIT = re.compile(r"[0-9a-f]{40}")


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise NumericalEvidenceError("policy GPU components: " + reason)


def _closed(value: object, fields: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or value.keys() != fields:
        raise NumericalEvidenceError(f"policy GPU components: {label} fields differ")
    return cast(dict[str, Any], value)


def _directory(root: Path, members: set[str]) -> Path:
    root = plain_path(_fs(root))
    _require(root.is_dir() and {path.name for path in islice(root.iterdir(), len(members) + 1)} == members,
             f"{root.name} directory inventory differs")
    return root


def _join_status(statuses: Sequence[str]) -> str:
    _require(all(status in {"pass", "fail", "incomplete"} for status in statuses), "unrecognized component status")
    if "fail" in statuses:
        return "fail"
    return "incomplete" if "incomplete" in statuses else "pass"


def _hard_status(report: Mapping[str, Any]) -> str:
    paths_failed = any(case["hard_failure"] is True for case in report["cases"])
    compatibility_failed = report["compatibility"]["hard_failure"] is True
    statuses = [report["sequence_comparison"]["status"], "fail" if paths_failed or compatibility_failed else "pass"]
    statuses.extend(report[name]["status"] for name in ("reproduction", "per_op", "per_op_reproduction"))
    status = _join_status(statuses)
    _require(report["hard_failure"] is (status != "pass"), "decode and component hard results disagree")
    return status


def _worker_outputs(numerical: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, str]]:
    outputs: dict[str, dict[str, str]] = {}
    for dtype, phase, role in WORKER_SLOTS:
        report = numerical[dtype]
        packs = {
            "decode": report["pack_manifest_sha256"],
            "per-op": report["per_op"]["pack_manifest_sha256"],
            "compatibility": report["compatibility"]["pack_manifest_sha256"],
        } if phase == "primary" else {
            "reproduction": report["reproduction"]["pack_manifest_sha256"],
            "per-op-reproduction": report["per_op_reproduction"]["pack_manifest_sha256"],
        }
        outputs[f"{dtype}-{phase}-{role}"] = {name: pins[role] for name, pins in packs.items()}
    return outputs


def verify_policy_gpu_components(
    root: Path, *, manifest_sha256: str, expected_source_identity: Mapping[str, str], v01_release_root: Path,
    process_evidence: PolicyGpuProcessEvidence | None = None, expected_git_commit: str | None = None,
) -> dict[str, Any]:
    """Verify the component bytes and joins without launching a worker or granting qualification."""
    expected_source = dict(expected_source_identity)
    _require(set(expected_source) == SOURCE_FIELDS and all(_digest(pin) for pin in expected_source.values()),
             "an independently supplied source identity is required")
    _require(_digest(manifest_sha256), "an external manifest byte SHA-256 is required")
    if expected_git_commit is not None:
        _require(isinstance(expected_git_commit, str) and _GIT_COMMIT.fullmatch(expected_git_commit) is not None,
                 "the external qualification commit must be a full lowercase Git SHA")
    root = _directory(root, {"manifest.json", "inputs.json", "environment", "numerical", "benchmark"})
    raw = _read_bounded(root / "manifest.json", 256 * 1024, label="GPU components manifest")
    _require(sha256_bytes(raw) == manifest_sha256, "manifest bytes differ from the external pin")
    manifest = _closed(strict_json(raw, label="GPU components manifest"), _MANIFEST_FIELDS, "manifest")
    _require(type(manifest["schema_version"]) is int and manifest["schema_version"] == 1
             and manifest["report_kind"] == ARCHIVE_KIND, "unsupported manifest schema or kind")
    _require(manifest["protocol_sha256"] == PROTOCOL_SHA256 and manifest["input_manifest_digest"] == INPUT_MANIFEST_DIGEST,
             "frozen protocol or input identity differs")
    _require(manifest["source_identity"] == expected_source, "manifest belongs to a different source")
    commit = manifest["git_commit"]
    toolchain_pin = manifest["toolchain_manifest_digest"]
    benchmark_pin = manifest["benchmark_manifest_sha256"]
    _require(isinstance(commit, str) and _GIT_COMMIT.fullmatch(commit) is not None, "expected a full Git commit identity")
    _require(expected_git_commit is None or commit == expected_git_commit,
             "manifest belongs to a different qualification commit")
    _require(_digest(toolchain_pin) and _digest(benchmark_pin), "toolchain or benchmark manifest pin is invalid")
    pins = _closed(manifest["numerical_manifest_sha256"], set(_DTYPES), "numerical manifests")
    numerical_root = _directory(root / "numerical", set(_DTYPES))
    for dtype in _DTYPES:
        pins[dtype] = _closed(pins[dtype], set(_COMPONENTS), f"{dtype} manifest pins")
        _require(all(_digest(pin) for pin in pins[dtype].values()), f"{dtype} manifest byte pin is invalid")
        _directory(numerical_root / dtype, set(_COMPONENTS))

    input_path = root / "inputs.json"
    _require(sha256_bytes(_read_bounded(input_path, 512 * 1024, label="GPU components inputs")) == INPUT_BYTES_SHA256,
             "input bytes differ from the human-approved snapshot")
    environment = verify_policy_gpu_environment(
        root / "environment", expected_source_identity=expected_source, expected_toolchain_manifest_digest=toolchain_pin,
        include_launch_paths=process_evidence is not None,
    )
    launch_paths = environment.pop("launch_paths", None)
    benchmark = verify_formal_benchmark_archive(
        root / "benchmark", manifest_sha256=benchmark_pin, expected_source_identity=expected_source,
        expected_toolchain_manifest_digest=toolchain_pin, expected_environment=environment, expected_git_commit=commit,
    )
    cells = benchmark["cell_reports"]
    _require(benchmark["status"] == "pass" and set(cells) == BENCHMARKS,
             "the complete formal benchmark matrix is required")
    numerical: dict[str, dict[str, Any]] = {}
    for dtype in _DTYPES:
        folder = numerical_root / dtype
        dtype_pins = pins[dtype]
        report = verify_policy_real_decode_archive(
            folder / "decode", manifest_sha256=dtype_pins["decode"], input_path=input_path, v01_release_root=v01_release_root,
            expected_source_identity=expected_source, expected_environment_manifest_digest=toolchain_pin, expected_runtime_dtype=dtype,
            reproduction_root=folder / "reproduction", reproduction_manifest_sha256=dtype_pins["reproduction"],
            per_op_root=folder / "per-op", per_op_manifest_sha256=dtype_pins["per-op"],
            compatibility_root=folder / "compatibility", compatibility_manifest_sha256=dtype_pins["compatibility"],
            per_op_reproduction_root=folder / "per-op-reproduction", per_op_reproduction_manifest_sha256=dtype_pins["per-op-reproduction"],
        )
        for suite in ("tuning", "heldout"):
            cell = cells[f"{dtype}-{suite}"]
            _require(cell["runtime_dtype"] == dtype and cell["suite"] == suite
                     and cell["model"]["model_spec_id"] == report["model_spec_id"]
                     and cell["model"]["load_manifest_digest"] == report["weight_manifest_digest"],
                     f"{dtype} {suite} benchmark model differs from numerical evidence")
        numerical[dtype] = report

    component_status = _join_status([_hard_status(report) for report in numerical.values()])
    sequence = _join_status([report["sequence_comparison"]["status"] for report in numerical.values()])
    compatibility = _join_status([report["compatibility"]["legacy_elementwise_compatibility"] for report in numerical.values()])
    result: dict[str, Any] = {
        "schema_version": 1, "report_kind": _RESULT_KIND, "scope": "gpu-release-components-only",
        "profile_id": POLICY_GPU_PROFILE_ID, "source_identity": expected_source, "git_commit": commit,
        "git_commit_binding": "manifest_only" if expected_git_commit is None else "external_pin",
        "protocol_sha256": PROTOCOL_SHA256, "input_manifest_digest": INPUT_MANIFEST_DIGEST,
        "archive_manifest_sha256": manifest_sha256, "environment": environment, "numerical": numerical, "benchmark": benchmark,
        "benchmark_report_digests": {name: cell["report_digest"] for name, cell in cells.items()},
        "components_result": component_status, "hard_gate_result": "fail" if component_status == "fail" else "incomplete",
        "sequence_compatibility": sequence, "legacy_elementwise_compatibility": compatibility,
        "remaining_gpu_gates": ["authorized_budget_and_occupancy", "worker_provenance_and_process_independence", "gpu_lifecycle_and_faults"],
        "runtime_provenance_verified": False, "process_independence_verified": False,
        "gpu_authorized": False, "gpu_qualification_granted": False, "global_qualification_granted": False,
    }
    if process_evidence is not None:
        process_root = plain_path(_fs(process_evidence.root))
        _require(not process_root.is_relative_to(root) and not root.is_relative_to(process_root),
                 "process and component archive roots must be separate")
        if launch_paths is None:
            raise NumericalEvidenceError("policy GPU components: verified launch paths are required for worker records")
        result["process_records"] = verify_policy_gpu_process_archive(
            process_root, manifest_sha256=process_evidence.manifest_sha256,
            expected_source_identity=expected_source, expected_git_commit=commit,
            expected_components_manifest_sha256=manifest_sha256, expected_toolchain_manifest_digest=toolchain_pin,
            expected_worker_source_sha256=process_evidence.worker_source_sha256,
            expected_launch_paths=launch_paths, expected_outputs=_worker_outputs(numerical),
            occupancy_ledger=process_evidence.occupancy_ledger, occupancy_receipts=process_evidence.occupancy_receipts,
            expected_ledger_sha256=process_evidence.ledger_sha256,
        )
    result["verification_digest"] = sha256_json(result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--expected-git-commit", help="External full Git SHA of the qualification source")
    parser.add_argument("--v01-release", type=Path, required=True)
    for name in sorted(SOURCE_FIELDS):
        parser.add_argument("--" + name.replace("_", "-"), required=True)
    args = parser.parse_args(argv)
    try:
        report = verify_policy_gpu_components(
            args.root, manifest_sha256=args.manifest_sha256, v01_release_root=args.v01_release,
            expected_source_identity={name: getattr(args, name) for name in SOURCE_FIELDS},
            expected_git_commit=args.expected_git_commit,
        )
    except (OSError, ValueError, IllmError) as exc:
        print(canonical_json_text({"status": "invalid_input", "error": str(exc), "gpu_authorized": False}), file=sys.stderr)
        return 1
    print(canonical_json_text(report))
    return 0 if report["components_result"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
