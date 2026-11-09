"""Read back synthetic GPU worker archives with CPU-only validation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from illm import stateful_policy_gpu_process_archive as process
from illm.canonical import canonical_json_bytes, sha256_bytes, sha256_json
from illm.domain.errors import IllmError
from illm.numerical_policy import candidate_policy
from illm.policy_cpu_numerical_contract import NumericalEvidenceError
from illm.stateful_benchmark import RESOURCE_FIELDS
from illm.stateful_policy_budget_history import CAP_NS
from illm.stateful_policy_gate_contract import PROTOCOL_SHA256
from test_stateful_policy_budget_history import _archive, _receipt, _unknown


_SOURCE = {"project_root_digest": "1" * 64, "bootstrap_digest": "2" * 64, "base_lock_digest": "3" * 64}
_COMMIT = "4" * 40
_COMPONENTS_PIN = "5" * 64
_TOOLCHAIN_PIN = "6" * 64
_WORKER_PIN = "7" * 64
_BOOT_ID = "f3c3e3b1-ac86-4f62-ac3f-d2d5235f76b1"
_CLOCK = "host:boot-f3c3e3b1"
_ATTEMPT = "gpu-correctness-a"
_PROJECT = "/recording/source"
_PYTHON = f"{_PROJECT}/.illm/envs/archive/bin/python"
_OUTPUT = f"{_PROJECT}/out/gpu-correctness"
_SLOTS = tuple((dtype, phase, role) for dtype in ("bf16", "fp16") for phase in ("primary", "reproduction")
               for role in ("native", "candidate"))


def _write_json(path: Path, value: object) -> str:
    raw = canonical_json_bytes(value) + b"\n"
    path.write_bytes(raw)
    return sha256_bytes(raw)


@dataclass
class ProcessArchiveFixture:
    root: Path
    manifest: dict[str, Any]
    ledger: Path
    receipts: Path
    ledger_sha256: str
    expected_outputs: dict[str, dict[str, str]]

    def seal(self) -> str:
        return _write_json(self.root / "manifest.json", self.manifest)

    def verify(self, **overrides: Any) -> dict[str, Any]:
        arguments: dict[str, Any] = {
            "manifest_sha256": self.seal(), "expected_source_identity": _SOURCE,
            "expected_git_commit": _COMMIT, "expected_components_manifest_sha256": _COMPONENTS_PIN,
            "expected_toolchain_manifest_digest": _TOOLCHAIN_PIN, "expected_worker_source_sha256": _WORKER_PIN,
            "expected_launch_paths": {"project_root": _PROJECT, "python_executable": _PYTHON},
            "expected_outputs": self.expected_outputs, "occupancy_ledger": self.ledger,
            "occupancy_receipts": self.receipts, "expected_ledger_sha256": self.ledger_sha256,
        }
        arguments.update(overrides)
        return process.verify_policy_gpu_process_archive(self.root, **arguments)

    def reseal_stdout(self, index: int, **changed: Any) -> None:
        row = self.manifest["workers"][index]
        slot = f"{row['runtime_dtype']}-{row['phase']}-{row['role']}"
        path = self.root / "logs" / f"{slot}.stdout.json"
        value = json.loads(path.read_bytes())
        value.update(changed)
        row["stdout_sha256"] = _write_json(path, value)

    def replace_history(self, directory: Path, value: dict[str, Any], *, complete: bool = False) -> None:
        directory.mkdir()
        self.ledger, self.receipts, self.ledger_sha256 = _archive(
            directory, value, unknown=() if complete else (_unknown("prior-unretained-attempt"),),
            coverage="complete" if complete else "incomplete",
        )
        member, = self.receipts.iterdir()
        self.manifest["occupancy_receipt_sha256"] = member.stem


@pytest.fixture
def process_archive(tmp_path: Path) -> ProcessArchiveFixture:
    root = tmp_path / "worker-archive"
    logs = root / "logs"
    logs.mkdir(parents=True)
    supervisor = {
        "pid": 51, "clock_domain": _CLOCK, "boot_id": _BOOT_ID, "started_ns": 100, "ended_ns": 700,
        "project_root": _PROJECT, "python_executable": _PYTHON, "output_root": _OUTPUT,
    }
    workers: list[dict[str, Any]] = []
    expected_outputs: dict[str, dict[str, str]] = {}
    for index, (dtype, phase, role) in enumerate(_SLOTS):
        slot = f"{dtype}-{phase}-{role}"
        names = ("decode", "per-op", "compatibility") if phase == "primary" else ("reproduction", "per-op-reproduction")
        outputs = {name: sha256_json({"slot": slot, "archive": name}) for name in names}
        expected_outputs[slot] = outputs
        start = 150 + 50 * index
        rows = 20 if phase == "primary" else 1
        role_fields = {
            "pid": 100 + index, "parent_pid": supervisor["pid"], "clock_domain": _CLOCK, "boot_id": _BOOT_ID,
            "runtime_dtype": dtype, "phase": phase, "role": role,
        }
        native = role == "native"
        stdout = {
            "schema_version": 1, "report_kind": "illm-v02-policy-gpu-worker-observation-v1",
            "protocol_sha256": PROTOCOL_SHA256, **role_fields, "worker_source_sha256": _WORKER_PIN,
            "toolchain_manifest_digest": _TOOLCHAIN_PIN, "case_ids": [f"fixed-greedy-{i:02d}" for i in range(rows)],
            "path_roles": ["A", "D-native"] if native else ["B", "C"], "outputs": outputs,
            "flags": {"tf32_matmul": False, "tf32_cudnn": False} if native else candidate_policy(dtype).to_dict()["flags"],
            "cuda_initialized_before": False, "cuda_initialized_after": True, "native_policy_module_loaded": not native,
            "resources_at_entry": dict.fromkeys(RESOURCE_FIELDS, 0), "resources_at_exit": dict.fromkeys(RESOURCE_FIELDS, 0),
            "fence_synchronized": True,
            "oracle": {
                "implementation": "transformers.models.qwen2.modeling_qwen2.Qwen2ForCausalLM",
                "transformers_version": "4.57.1", "attention_implementation": "eager", "use_cache": False,
                "parameter_storage_dtype": dtype, "rope_inv_freq_dtype": "fp32",
            } if native else None,
        }
        stdout_sha256 = _write_json(logs / f"{slot}.stdout.json", stdout)
        (logs / f"{slot}.stderr.log").write_bytes(b"")
        workers.append({
            **role_fields, "started_ns": start, "ended_ns": start + 20, "returncode": 0,
            "argv": [_PYTHON, "-I", "-B", "-m", "illm.stateful_policy_gpu_worker", "--slot", slot,
                     "--output", f"{_OUTPUT}/{slot}"],
            "cwd": _PROJECT, "stdout_sha256": stdout_sha256, "stderr_sha256": sha256_bytes(b""),
        })
    manifest = {
        "schema_version": 1, "report_kind": process.ARCHIVE_KIND, "protocol_sha256": PROTOCOL_SHA256,
        "stage": "gpu-correctness", "source_identity": dict(_SOURCE), "git_commit": _COMMIT,
        "gpu_components_manifest_sha256": _COMPONENTS_PIN, "toolchain_manifest_digest": _TOOLCHAIN_PIN,
        "occupancy_attempt_id": _ATTEMPT, "supervisor": supervisor, "workers": workers,
    }
    fixture = ProcessArchiveFixture(root, manifest, tmp_path / "ledger.json", tmp_path / "receipts", "", expected_outputs)
    fixture.replace_history(tmp_path / "history", _receipt(_ATTEMPT, 80, 800, domain=_CLOCK))
    return fixture


def test_full_process_archive_preserves_declared_isolation_and_whole_occupancy(
    process_archive: ProcessArchiveFixture,
) -> None:
    result = process_archive.verify()
    assert result["status"] == "pass" and result["scope"] == "gpu-process-records-only"
    assert result["worker_count"] == 8 and result["recorded_process_isolation_consistent"] is True
    assert [row["slot_id"] for row in result["workers"]] == ["-".join(slot) for slot in _SLOTS]
    assert {row["slot_id"]: row["outputs"] for row in result["workers"]} == process_archive.expected_outputs
    assert result["worker_interval_subtotal_ns"] == 160
    occupancy = result["occupancy"]
    assert occupancy["attempt_id"] == _ATTEMPT and occupancy["clock_domain"] == _CLOCK
    assert (occupancy["start_ns"], occupancy["end_ns"], occupancy["occupancy_ns"]) == (80, 800, 720)
    assert occupancy["unknown_attempt_count"] == 1 and occupancy["coverage"] == "incomplete"
    assert occupancy["remaining_ns"] is occupancy["conditional_remaining_ns"] is None
    assert result["runtime_provenance_verified"] is False
    assert result["process_independence_verified"] is False
    assert result["gpu_authorized"] is False
    assert result["verification_digest"] == sha256_json({key: value for key, value in result.items() if key != "verification_digest"})


@pytest.mark.parametrize("field", ["source_identity", "git_commit", "gpu_components_manifest_sha256", "toolchain_manifest_digest"])
def test_resealing_does_not_override_independent_archive_identities(process_archive: ProcessArchiveFixture, field: str) -> None:
    process_archive.manifest[field] = {**_SOURCE, "project_root_digest": "a" * 64} if field == "source_identity" else (
        "a" * (40 if field == "git_commit" else 64)
    )
    with pytest.raises((NumericalEvidenceError, IllmError)):
        process_archive.verify()


@pytest.mark.parametrize("field", ["project_root", "python_executable"])
def test_consistent_but_wrong_launch_paths_conflict_with_toolchain(
    process_archive: ProcessArchiveFixture, field: str,
) -> None:
    wrong = f"/unrelated/{field}"
    process_archive.manifest["supervisor"][field] = wrong
    for worker in process_archive.manifest["workers"]:
        if field == "project_root":
            worker["cwd"] = wrong
        else:
            worker["argv"][0] = wrong
    with pytest.raises((NumericalEvidenceError, IllmError)):
        process_archive.verify()


@pytest.mark.parametrize("fault", ["missing-log", "extra-log", "changed-stdout", "changed-stderr", "wrong-manifest-pin"])
def test_process_archive_inventory_and_exact_log_bytes_are_pinned(process_archive: ProcessArchiveFixture, fault: str) -> None:
    logs = process_archive.root / "logs"
    if fault == "missing-log":
        (logs / "bf16-primary-native.stdout.json").unlink()
    elif fault == "extra-log":
        (logs / "unrelated.log").write_bytes(b"")
    elif fault == "changed-stdout":
        path = logs / "bf16-primary-native.stdout.json"
        path.write_bytes(path.read_bytes() + b" ")
    elif fault == "changed-stderr":
        (logs / "bf16-primary-native.stderr.log").write_bytes(b"tampered")
    overrides = {"manifest_sha256": "0" * 64} if fault == "wrong-manifest-pin" else {}
    with pytest.raises((NumericalEvidenceError, IllmError)):
        process_archive.verify(**overrides)


@pytest.mark.parametrize("fault", ["pid-reuse", "overlap", "wrong-cwd", "wrong-slot-argv", "nonzero-exit", "dropped-slot"])
def test_resealed_supervisor_records_reject_inconsistent_worker_isolation(
    process_archive: ProcessArchiveFixture, fault: str,
) -> None:
    workers = process_archive.manifest["workers"]
    if fault == "pid-reuse":
        workers[1]["pid"] = workers[0]["pid"]
        process_archive.reseal_stdout(1, pid=workers[0]["pid"])
    elif fault == "overlap":
        workers[1]["started_ns"] = workers[0]["ended_ns"] - 1
    elif fault == "wrong-cwd":
        workers[0]["cwd"] = "/unrelated/source"
    elif fault == "wrong-slot-argv":
        workers[0]["argv"][6] = "bf16-primary-candidate"
    elif fault == "nonzero-exit":
        workers[0]["returncode"] = 1
    else:
        workers.pop()
    with pytest.raises((NumericalEvidenceError, IllmError)):
        process_archive.verify()


@pytest.mark.parametrize("fault", ["pack", "fence", "resource", "cuda-reuse", "oracle", "case-list", "source"])
def test_resealed_worker_observation_still_requires_matching_outputs_and_clean_state(
    process_archive: ProcessArchiveFixture, fault: str,
) -> None:
    changes: dict[str, dict[str, Any]] = {
        "pack": {"outputs": {**process_archive.expected_outputs["bf16-primary-native"], "decode": "a" * 64}},
        "fence": {"fence_synchronized": False},
        "resource": {"resources_at_exit": {**dict.fromkeys(RESOURCE_FIELDS, 0), "active_tickets": 1}},
        "cuda-reuse": {"cuda_initialized_before": True},
        "oracle": {"oracle": None},
        "case-list": {"case_ids": ["fixed-greedy-00"]},
        "source": {"worker_source_sha256": "a" * 64},
    }
    process_archive.reseal_stdout(0, **changes[fault])
    with pytest.raises((NumericalEvidenceError, IllmError)):
        process_archive.verify()


@pytest.mark.parametrize(("start", "end", "domain", "outcome"), [
    (101, 800, _CLOCK, "pass"), (80, 699, _CLOCK, "pass"), (80, 800, "other-boot", "pass"), (80, 800, _CLOCK, "fail"),
])
def test_pinned_history_must_cover_a_successful_whole_supervisor_interval(
    process_archive: ProcessArchiveFixture, tmp_path: Path, start: int, end: int, domain: str, outcome: str,
) -> None:
    process_archive.replace_history(tmp_path / "other-history", _receipt(_ATTEMPT, start, end, domain=domain, outcome=outcome))
    with pytest.raises((NumericalEvidenceError, IllmError)):
        process_archive.verify()


def test_complete_synthetic_history_keeps_gpu_authorization_separate(process_archive: ProcessArchiveFixture, tmp_path: Path) -> None:
    process_archive.replace_history(tmp_path / "complete-history", _receipt(_ATTEMPT, 0, CAP_NS, domain=_CLOCK), complete=True)
    result = process_archive.verify()
    assert result["gpu_authorized"] is False and result["runtime_provenance_verified"] is False
    assert result["occupancy"]["conditional_remaining_ns"] == 0
    assert result["occupancy"]["remaining_ns"] is None
