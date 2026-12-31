"""Portable readers cannot import tensor runtimes or equate booleans to counts."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from illm.canonical import canonical_json_bytes, sha256_file, sha256_json
from illm.domain.errors import IllmError
from illm.stateful_validation import verify_stateful_output


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def stateful_evidence(tmp_path_factory: pytest.TempPathFactory) -> Path:
    output = tmp_path_factory.mktemp("portable-stateful") / "evidence"
    environment = dict(os.environ, PYTHONPATH=str(ROOT / "src"), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    process = subprocess.run([
        sys.executable, "scripts/validate_stateful.py", "--development-no-manifest", "--output", str(output),
    ], cwd=ROOT, env=environment, capture_output=True, text=True, check=False)
    assert process.returncode == 0, process.stdout + process.stderr
    return output


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


def _write(path: Path, value: dict[str, Any]) -> None:
    path.write_bytes(canonical_json_bytes(value) + b"\n")


def _resign(root: Path) -> None:
    report_path = root / "report/stateful-validation-report.json"
    report = _read(report_path)
    raw_digests: dict[str, str] = {}
    for name, key in (("differential-cases", "differential"), ("fixed-prompts", "fixed_greedy")):
        path = root / f"raw/{name}.json"
        raw = _read(path)
        raw.pop("suite_digest", None)
        raw["suite_digest"] = sha256_json(raw)
        _write(path, raw)
        raw_digests[key] = raw["suite_digest"]
    report["raw_digests"] = raw_digests
    report.pop("report_digest", None)
    report["report_digest"] = sha256_json(report)
    _write(report_path, report)
    _write(root / "DEVELOPMENT_ONLY", {
        "qualification_tier": "unqualified", "formal_evidence_eligible": False, "report_digest": report["report_digest"],
    })
    ignored = {"checksums.json", "COMPLETE", "INCOMPLETE", "DEVELOPMENT_ONLY"}
    files = {path.relative_to(root).as_posix(): sha256_file(path) for path in sorted(root.rglob("*"))
             if path.is_file() and path.name not in ignored}
    _write(root / "checksums.json", {"schema_version": 1, "files": files, "inventory_digest": sha256_json(files)})


def test_reader_verifies_actual_evidence_without_any_tensor_runtime(stateful_evidence: Path) -> None:
    # -S also removes installed site packages; this works with the stdlib only.
    program = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "from pathlib import Path; from illm.stateful_validation import verify_stateful_output; "
        "r=verify_stateful_output(Path(sys.argv[2]), require_formal=False); "
        "assert r['actual_counts']=={'differential':50,'fixed_greedy':20}; "
        "assert not {'torch','transformers','safetensors','tokenizers'} & set(sys.modules)"
    )
    process = subprocess.run([sys.executable, "-I", "-S", "-c", program, str(ROOT / "src"), str(stateful_evidence)],
                             capture_output=True, text=True, check=False)
    assert process.returncode == 0, process.stdout + process.stderr


@pytest.mark.parametrize("mutation", [
    "report-schema-bool", "raw-schema-bool", "query-bool", "position-bool", "extra-file", "golden-token", "golden-authority",
])
def test_resigned_type_and_inventory_mutations_fail_closed(stateful_evidence: Path, tmp_path: Path, mutation: str) -> None:
    root = tmp_path / "evidence"
    shutil.copytree(stateful_evidence, root)
    report_path = root / "report/stateful-validation-report.json"
    raw_path = root / ("raw/fixed-prompts.json" if mutation.startswith("golden-") else "raw/differential-cases.json")
    report, raw = _read(report_path), _read(raw_path)
    if mutation == "report-schema-bool":
        report["schema_version"] = True
    elif mutation == "raw-schema-bool":
        raw["schema_version"] = True
    elif mutation == "query-bool":
        raw["cases"][0]["steps"][0]["query_tokens"]["contiguous"] = True
    elif mutation == "position-bool":
        raw["cases"][0]["steps"][0]["position"] = False
    elif mutation == "golden-token":
        changed = raw["cases"][0]["generated_tokens"][0] + 1
        raw["cases"][0]["generated_tokens"][0] = changed
        raw["cases"][0]["steps"][0]["chosen_token"] = {"none": changed, "contiguous": changed}
    elif mutation == "golden-authority":
        oracle_path = root / "authority/tiny-oracle.json"
        oracle = _read(oracle_path)
        oracle["greedy_cases"][0]["expected_tokens"][0] += 1
        oracle.pop("manifest_digest")
        oracle["manifest_digest"] = sha256_json(oracle)
        raw["tiny_oracle_manifest_digest"] = oracle["manifest_digest"]
        _write(oracle_path, oracle)
    else:
        _write(root / "unexpected.json", {"not_evidence": True})
    _write(report_path, report)
    _write(raw_path, raw)
    _resign(root)
    with pytest.raises(IllmError):
        verify_stateful_output(root, require_formal=False)


def test_duplicate_json_fields_fail_even_when_bytes_are_checksummed(stateful_evidence: Path, tmp_path: Path) -> None:
    root = tmp_path / "evidence"
    shutil.copytree(stateful_evidence, root)
    report = root / "report/stateful-validation-report.json"
    report.write_bytes(b'{"schema_version":1,' + report.read_bytes().lstrip()[1:])
    checksums = _read(root / "checksums.json")
    checksums["files"]["report/stateful-validation-report.json"] = sha256_file(report)
    checksums["inventory_digest"] = sha256_json(checksums["files"])
    _write(root / "checksums.json", checksums)
    with pytest.raises(IllmError, match="unreadable"):
        verify_stateful_output(root, require_formal=False)


def test_shared_numerical_contract_has_not_changed() -> None:
    from illm.model.validation import FIXED_PROMPTS, TensorTolerance, _tolerances
    from illm.numerical_contracts import FIXED_PROMPTS as portable_prompts
    from illm.numerical_contracts import TensorTolerance as portable_tolerance
    from illm.numerical_contracts import distribution_tolerances, tensor_tolerances

    assert FIXED_PROMPTS is portable_prompts
    assert TensorTolerance is portable_tolerance
    for dtype in ("fp32", "bf16", "fp16"):
        assert _tolerances(dtype) == tensor_tolerances(dtype)
    assert distribution_tolerances("bf16").kl_divergence_max == 1e-2
    assert distribution_tolerances("bf16").cosine_similarity_min == 0.999
    assert distribution_tolerances("fp16").kl_divergence_max == 1e-3
    assert distribution_tolerances("fp16").cosine_similarity_min == 0.9999


@pytest.mark.parametrize("mutation", [
    "valid", "kl-exceeded", "cosine-too-low", "topk-too-low", "top1-false", "missing-legacy", "wrong-eval-mode",
])
def test_reader_validates_and_rejects_distribution_gate_evidence_without_torch(
    stateful_evidence: Path,
    tmp_path: Path,
    mutation: str,
) -> None:
    from dataclasses import asdict
    from illm.numerical_contracts import (
        DISTRIBUTION_EVALUATION_MODE,
        distribution_tolerances,
        tensor_tolerances,
    )

    root = tmp_path / "real-bf16-evidence"
    shutil.copytree(stateful_evidence, root)
    (root / "authority").rmdir() if False else shutil.rmtree(root / "authority")
    report_path = root / "report/stateful-validation-report.json"
    diff_path = root / "raw/differential-cases.json"
    fixed_path = root / "raw/fixed-prompts.json"
    report = _read(report_path)
    diff = _read(diff_path)
    fixed = _read(fixed_path)

    bf16_tol, bf16_prob_tol = tensor_tolerances("bf16")
    bf16_dist = distribution_tolerances("bf16")

    diff["scope"] = "real-smoke"
    diff["case_count"] = 0
    diff["cases"] = []
    fixed["scope"] = "real-smoke"
    fixed["tiny_oracle_manifest_digest"] = None
    for case in fixed["cases"]:
        for step in case["steps"]:
            logits = step["logits"]
            logits["evaluation_mode"] = DISTRIBUTION_EVALUATION_MODE
            logits["kl_divergence"] = 0.001
            logits["cosine_similarity"] = 0.9995
            logits["top_k"] = 10
            logits["top_k_overlap"] = 0.9
            logits["top1_exact"] = True
            logits["legacy_elementwise"] = {
                "status": "fail",
                "reason": "outside_frozen_tolerance",
                "max_absolute_error": logits["max_absolute_error"],
                "max_relative_error": logits["max_relative_error"],
                "mismatch_count": 3,
                "first_mismatch_index": 0,
            }

    report["scope"] = "real-smoke"
    report["target"] = "real"
    report["qualification_role"] = "real-model-cpu-smoke-diagnostic-not-gpu"
    report["expected_counts"] = {"differential": 0, "fixed_greedy": 20}
    report["actual_counts"] = {"differential": 0, "fixed_greedy": 20}
    report["identity"]["fixture_id"] = None
    report["identity"]["runtime_dtype"] = "bf16"
    report["identity"]["tolerance"] = asdict(bf16_tol)
    report["identity"]["attention_probability_tolerance_recorded_not_used_for_last_row"] = asdict(bf16_prob_tol)
    report["identity"]["distribution_tolerance"] = asdict(bf16_dist)
    report["contract"]["evaluation_mode"] = DISTRIBUTION_EVALUATION_MODE
    report["coverage"]["length_1"] = False
    report["coverage"]["length_2"] = False
    report["coverage"]["capacity_minus_1_max_new_1"] = False
    report["coverage"]["eos_input"] = False
    report["coverage"]["tiny_natural_eos_first"] = False
    report["coverage"]["max_new_1"] = False
    report["coverage"]["sampled_case_count"] = 0

    first_logits = fixed["cases"][0]["steps"][0]["logits"]
    if mutation == "kl-exceeded":
        first_logits["kl_divergence"] = 0.02
    elif mutation == "cosine-too-low":
        first_logits["cosine_similarity"] = 0.998
    elif mutation == "topk-too-low":
        first_logits["top_k_overlap"] = 0.7
    elif mutation == "top1-false":
        first_logits["top1_exact"] = False
    elif mutation == "missing-legacy":
        del first_logits["legacy_elementwise"]
    elif mutation == "wrong-eval-mode":
        first_logits["evaluation_mode"] = "legacy_elementwise"

    _write(diff_path, diff)
    _write(fixed_path, fixed)
    _write(report_path, report)
    _resign(root)

    if mutation == "valid":
        program = (
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "from pathlib import Path; from illm.stateful_validation import verify_stateful_output; "
            "r=verify_stateful_output(Path(sys.argv[2]), require_formal=False); "
            "assert r['contract']['evaluation_mode']=='distribution_and_greedy_v1'; "
            "assert not {'torch','transformers','safetensors','tokenizers'} & set(sys.modules)"
        )
        process = subprocess.run([sys.executable, "-I", "-S", "-c", program, str(ROOT / "src"), str(root)],
                                 capture_output=True, text=True, check=False)
        assert process.returncode == 0, process.stdout + process.stderr
    else:
        with pytest.raises(IllmError):
            verify_stateful_output(root, require_formal=False)
