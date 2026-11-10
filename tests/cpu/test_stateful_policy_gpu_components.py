"""Exercise the closed GPU component join without a GPU runtime."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from illm import stateful_policy_decode_archive as decode
from illm import stateful_policy_gpu_components as components
from illm.canonical import canonical_json_bytes, sha256_bytes, sha256_json
from illm.policy_cpu_numerical_contract import NumericalEvidenceError
from illm.policy_tensor_evidence import EvidenceError
from illm.stateful_policy_gate_contract import INPUT_MANIFEST_DIGEST, POLICY_GPU_PROFILE_ID, PROTOCOL_SHA256
from illm.stateful_policy_gpu_process_archive import PolicyGpuProcessEvidence
from test_stateful_policy_decode_reproduction import _Primary, compact as compact, primary as primary
from test_stateful_policy_kv_evidence import tiny as tiny
from test_stateful_policy_real_golden import _INPUT, _RELEASE


_DTYPES = ("bf16", "fp16")
_SUITES = ("tuning", "heldout")
_SOURCE = {name: sha256_json(name) for name in ("project_root_digest", "bootstrap_digest", "base_lock_digest")}
_COMMIT = "a" * 40
_TOOLCHAIN = sha256_json("environment")
_BENCHMARK = sha256_json("benchmark manifest bytes")
_COMPANIONS = {
    "reproduction": "reproduction", "per_op": "per-op", "compatibility": "compatibility",
    "per_op_reproduction": "per-op-reproduction",
}


@dataclass
class _Archive:
    root: Path
    manifest: dict[str, Any]
    environment: dict[str, Any]
    benchmark: dict[str, Any]
    numerical: dict[str, dict[str, Any]]
    calls: list[str]

    def pin(self) -> str:
        raw = canonical_json_bytes(self.manifest) + b"\n"
        (self.root / "manifest.json").write_bytes(raw)
        return sha256_bytes(raw)

    def verify(
        self, *, process_evidence: PolicyGpuProcessEvidence | None = None, expected_git_commit: str | None = None,
    ) -> dict[str, Any]:
        return components.verify_policy_gpu_components(
            self.root, manifest_sha256=self.pin(), expected_source_identity=_SOURCE, v01_release_root=_RELEASE,
            process_evidence=process_evidence, expected_git_commit=expected_git_commit,
        )

    def cli(self, pin: str, *, expected_git_commit: str | None = None) -> int:
        args = [
            str(self.root), "--manifest-sha256", pin, "--v01-release", str(_RELEASE),
            "--project-root-digest", _SOURCE["project_root_digest"], "--bootstrap-digest", _SOURCE["bootstrap_digest"],
            "--base-lock-digest", _SOURCE["base_lock_digest"],
        ]
        if expected_git_commit is not None:
            args.extend(("--expected-git-commit", expected_git_commit))
        return components.main(args)


@pytest.fixture
def archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Archive:
    (tmp_path / "inputs.json").write_bytes(_INPUT.read_bytes())
    (tmp_path / "environment").mkdir()
    (tmp_path / "benchmark").mkdir()
    pins = {
        dtype: {role: sha256_json([dtype, role]) for role in ("decode", *_COMPANIONS.values())}
        for dtype in _DTYPES
    }
    for dtype, roles in pins.items():
        for role in roles:
            (tmp_path / "numerical" / dtype / role).mkdir(parents=True)
    manifest = {
        "schema_version": 1, "report_kind": components.ARCHIVE_KIND, "protocol_sha256": PROTOCOL_SHA256,
        "input_manifest_digest": INPUT_MANIFEST_DIGEST, "source_identity": dict(_SOURCE), "git_commit": _COMMIT,
        "toolchain_manifest_digest": _TOOLCHAIN, "benchmark_manifest_sha256": _BENCHMARK,
        "numerical_manifest_sha256": pins,
    }
    environment = {
        "source_identity": _SOURCE, "project_version": "0.2.0.dev0", "toolchain_manifest_digest": _TOOLCHAIN,
        "environment_id": "environment-record", "lock_digest": sha256_json("lock"),
        "runtime_profile_id": "py312-linux-x86_64-cu126",
        "runtime_probe": {"device": "cuda", "cuda_build": "12.6", "gpu_name": "recorded device", "device_capability": [8, 6]},
    }
    numerical = {
        dtype: {
            "runtime_dtype": dtype, "model_spec_id": sha256_json([dtype, "model"]),
            "weight_manifest_digest": sha256_json([dtype, "weights"]),
            "hard_failure": False, "cases": [{"hard_failure": False}],
            "sequence_comparison": {"status": "pass"}, "reproduction": {"status": "pass"},
            "per_op": {"status": "pass"}, "per_op_reproduction": {"status": "pass"},
            "compatibility": {
                "legacy_elementwise_compatibility": "fail" if dtype == "bf16" else "pass",
                "hard_failure": False,
            },
        }
        for dtype in _DTYPES
    }
    cells = {
        f"{dtype}-{suite}": {
            "runtime_dtype": dtype, "suite": suite, "report_digest": sha256_json([dtype, suite]),
            "model": {
                "model_spec_id": numerical[dtype]["model_spec_id"],
                "load_manifest_digest": numerical[dtype]["weight_manifest_digest"],
            },
        }
        for dtype in _DTYPES for suite in _SUITES
    }
    benchmark = {"status": "pass", "cell_reports": cells}
    calls: list[str] = []

    def verify_environment(root: Path, **kwargs: Any) -> dict[str, Any]:
        assert root.samefile(tmp_path / "environment")
        paths_requested = kwargs.pop("include_launch_paths", False)
        assert kwargs == {"expected_source_identity": _SOURCE, "expected_toolchain_manifest_digest": _TOOLCHAIN}
        calls.append("environment")
        return {**environment, "launch_paths": {"project_root": "/repo", "python_executable": "/env/bin/python"}} if paths_requested else environment

    def verify_benchmark(root: Path, **kwargs: Any) -> dict[str, Any]:
        assert root.samefile(tmp_path / "benchmark")
        assert kwargs == {
            "manifest_sha256": _BENCHMARK, "expected_source_identity": _SOURCE,
            "expected_toolchain_manifest_digest": _TOOLCHAIN, "expected_environment": environment,
            "expected_git_commit": _COMMIT,
        }
        calls.append("benchmark")
        return benchmark

    def verify_numerical(root: Path, **kwargs: Any) -> dict[str, Any]:
        dtype = root.parent.name
        assert root.samefile(tmp_path / "numerical" / dtype / "decode")
        assert kwargs.pop("input_path").samefile(tmp_path / "inputs.json")
        assert kwargs.pop("v01_release_root").samefile(_RELEASE)
        for argument, role in _COMPANIONS.items():
            assert kwargs.pop(f"{argument}_root").samefile(tmp_path / "numerical" / dtype / role)
            assert kwargs.pop(f"{argument}_manifest_sha256") == pins[dtype][role]
        assert kwargs == {
            "manifest_sha256": pins[dtype]["decode"], "expected_source_identity": _SOURCE,
            "expected_environment_manifest_digest": _TOOLCHAIN, "expected_runtime_dtype": dtype,
        }
        calls.append(dtype)
        return numerical[dtype]

    monkeypatch.setattr(components, "verify_policy_gpu_environment", verify_environment)
    monkeypatch.setattr(components, "verify_formal_benchmark_archive", verify_benchmark)
    monkeypatch.setattr(components, "verify_policy_real_decode_archive", verify_numerical)
    return _Archive(tmp_path, manifest, environment, benchmark, numerical, calls)


def test_worker_outputs_join_individual_verified_pack_pins(
    archive: _Archive, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Siblings are distinct from the fixture's closed component root.
    root = tmp_path.with_name(tmp_path.name + "-process")
    ledger = tmp_path.with_name(tmp_path.name + "-ledger.json")
    receipts = tmp_path.with_name(tmp_path.name + "-receipts")
    evidence = PolicyGpuProcessEvidence(root, "a" * 64, "b" * 64, ledger, receipts, "c" * 64)
    by_phase: dict[str, dict[str, str | None]] = {
        "primary": {"decode": None, "per-op": "per_op", "compatibility": "compatibility"},
        "reproduction": {"reproduction": "reproduction", "per-op-reproduction": "per_op_reproduction"},
    }
    outputs = {}
    for dtype, report in archive.numerical.items():
        for phase, scopes in by_phase.items():
            for name, field in scopes.items():
                target = report if field is None else report[field]
                target["pack_manifest_sha256"] = {role: sha256_json([dtype, phase, name, role]) for role in ("native", "candidate")}
            for role in ("native", "candidate"):
                outputs[f"{dtype}-{phase}-{role}"] = {name: sha256_json([dtype, phase, name, role]) for name in scopes}
    facts = {"recorded_process_isolation_consistent": True, "process_independence_verified": False}

    def verify(path: Path, **kwargs: Any) -> dict[str, Any]:
        assert path.name == root.name
        assert kwargs == {
            "manifest_sha256": evidence.manifest_sha256, "expected_source_identity": _SOURCE, "expected_git_commit": _COMMIT,
            "expected_components_manifest_sha256": archive.pin(), "expected_toolchain_manifest_digest": _TOOLCHAIN,
            "expected_worker_source_sha256": evidence.worker_source_sha256, "expected_outputs": outputs,
            "expected_launch_paths": {"project_root": "/repo", "python_executable": "/env/bin/python"},
            "occupancy_ledger": ledger, "occupancy_receipts": receipts, "expected_ledger_sha256": evidence.ledger_sha256,
        }
        archive.calls.append("process")
        return facts

    monkeypatch.setattr(components, "verify_policy_gpu_process_archive", verify)
    result = archive.verify(process_evidence=evidence, expected_git_commit=_COMMIT)
    assert archive.calls == ["environment", "benchmark", "bf16", "fp16", "process"]
    assert result["process_records"] == facts
    assert result["process_independence_verified"] is False
    assert result["hard_gate_result"] == "incomplete" and result["gpu_authorized"] is False


def test_component_pass_preserves_advisory_and_grants_no_qualification(archive: _Archive) -> None:
    result = archive.verify()
    assert archive.calls == ["environment", "benchmark", "bf16", "fp16"]
    assert result["profile_id"] == POLICY_GPU_PROFILE_ID
    assert result["scope"] == "gpu-release-components-only"
    assert result["git_commit"] == _COMMIT and result["git_commit_binding"] == "manifest_only"
    assert result["components_result"] == result["sequence_compatibility"] == "pass"
    assert result["legacy_elementwise_compatibility"] == "fail"
    assert result["hard_gate_result"] == "incomplete"
    assert result["environment"] == archive.environment and result["numerical"] == archive.numerical
    assert result["benchmark_report_digests"] == {
        name: cell["report_digest"] for name, cell in archive.benchmark["cell_reports"].items()
    }
    assert result["verification_digest"] == sha256_json({
        key: value for key, value in result.items() if key != "verification_digest"
    })
    assert all(result[key] is False for key in (
        "runtime_provenance_verified", "process_independence_verified", "gpu_authorized",
        "gpu_qualification_granted", "global_qualification_granted",
    ))


@pytest.mark.parametrize(("failure", "hard_gate", "sequence", "exit_code"), [
    ("none", "incomplete", "pass", 0),
    ("per_op_reproduction", "incomplete", "pass", 2),
    ("sequence", "fail", "fail", 2),
    ("compatibility_hard_failure", "fail", "pass", 2),
    ("decode_path", "fail", "pass", 2),
])
def test_cli_keeps_incomplete_and_hard_failure_separate(
    archive: _Archive, capsys: pytest.CaptureFixture[str], failure: str, hard_gate: str, sequence: str, exit_code: int,
) -> None:
    fp16 = archive.numerical["fp16"]
    if failure == "per_op_reproduction":
        fp16["per_op_reproduction"]["status"] = "incomplete"
    elif failure == "sequence":
        fp16["sequence_comparison"]["status"] = "fail"
    elif failure == "compatibility_hard_failure":
        fp16["compatibility"].update(hard_failure=True, legacy_elementwise_compatibility="fail")
    elif failure == "decode_path":
        fp16["cases"][0]["hard_failure"] = True
    fp16["hard_failure"] = failure != "none"
    assert archive.cli(archive.pin(), expected_git_commit=_COMMIT) == exit_code
    output = capsys.readouterr()
    assert output.err == ""
    result = json.loads(output.out)
    assert result["git_commit"] == _COMMIT and result["git_commit_binding"] == "external_pin"
    assert result["components_result"] == ("pass" if failure == "none" else hard_gate)
    assert result["hard_gate_result"] == hard_gate and result["sequence_compatibility"] == sequence
    assert result["legacy_elementwise_compatibility"] == "fail"


@pytest.mark.parametrize(("field", "value"), [
    ("model_spec_id", sha256_json(["bf16", "model"])),
    ("load_manifest_digest", sha256_json(["bf16", "weights"])),
])
def test_crossed_benchmark_and_numerical_model_are_rejected(archive: _Archive, field: str, value: str) -> None:
    archive.benchmark["cell_reports"]["fp16-heldout"]["model"][field] = value
    with pytest.raises(NumericalEvidenceError, match="fp16 heldout benchmark model differs"):
        archive.verify()


def test_benchmark_matrix_must_be_complete_before_numerical_readback(archive: _Archive) -> None:
    archive.benchmark["cell_reports"].pop("bf16-tuning")
    with pytest.raises(NumericalEvidenceError, match="complete formal benchmark matrix"):
        archive.verify()
    assert archive.calls == ["environment", "benchmark"]


def test_component_hard_status_cannot_disagree_with_decode_summary(archive: _Archive) -> None:
    archive.numerical["fp16"]["per_op"]["status"] = "fail"
    with pytest.raises(NumericalEvidenceError, match="component hard results disagree"):
        archive.verify()


@pytest.mark.parametrize(("fault", "message"), [
    ("source", "different source"), ("inputs", "human-approved snapshot"),
    ("foreign-companion", "directory inventory differs"), ("missing-companion", "directory inventory differs"),
    ("missing-pin", "manifest pins fields differ"), ("foreign-field", "manifest fields differ"),
])
def test_invalid_envelope_is_rejected_before_downstream_readers(archive: _Archive, fault: str, message: str) -> None:
    if fault == "source":
        archive.manifest["source_identity"]["bootstrap_digest"] = "e" * 64
    elif fault == "inputs":
        (archive.root / "inputs.json").write_bytes(b"{}\n")
    elif fault == "foreign-companion":
        (archive.root / "numerical" / "fp16" / "extra").mkdir()
    elif fault == "missing-companion":
        (archive.root / "numerical" / "bf16" / "compatibility").rmdir()
    elif fault == "missing-pin":
        archive.manifest["numerical_manifest_sha256"]["bf16"].pop("reproduction")
    elif fault == "foreign-field":
        archive.manifest["global_qualification_granted"] = True
    with pytest.raises(NumericalEvidenceError, match=message):
        archive.verify()
    assert archive.calls == []


def test_external_manifest_pin_is_required_before_join(archive: _Archive, capsys: pytest.CaptureFixture[str]) -> None:
    archive.pin()
    assert archive.cli("b" * 64) == 1
    output = capsys.readouterr()
    assert output.out == "" and json.loads(output.err)["status"] == "invalid_input"
    assert archive.calls == []


def test_re_pinned_outer_manifest_with_foreign_commit_is_rejected(archive: _Archive) -> None:
    archive.manifest["git_commit"] = "f" * 40
    with pytest.raises(NumericalEvidenceError, match="different qualification commit"):
        archive.verify(expected_git_commit=_COMMIT)
    assert archive.calls == []


@pytest.mark.parametrize("pin", ["", "A" * 40, "a" * 12])
def test_malformed_expected_commit_is_rejected_before_join(archive: _Archive, pin: str) -> None:
    with pytest.raises(NumericalEvidenceError, match="full lowercase Git SHA"):
        archive.verify(expected_git_commit=pin)
    assert archive.calls == []


@pytest.mark.parametrize(("environment", "dtype", "message"), [
    ("0" * 64, None, "different environment"),
    (None, "fp16", "different runtime dtype"),
])
def test_decode_rejects_crossed_environment_and_dtype_before_reading_golden(
    primary: _Primary, monkeypatch: pytest.MonkeyPatch, environment: str | None, dtype: str | None, message: str,
) -> None:
    def load_golden(*_: Any) -> None:
        pytest.fail("decode read beyond the independently pinned primary manifest")

    monkeypatch.setattr(decode, "load_policy_real_golden", load_golden)
    with pytest.raises(EvidenceError, match=message):
        decode.verify_policy_real_decode_archive(
            primary.root, manifest_sha256=primary.pin, input_path=_INPUT, v01_release_root=_RELEASE,
            expected_environment_manifest_digest=environment, expected_runtime_dtype=dtype,
        )
