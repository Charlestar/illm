"""Validate the recorded supervisor and workers of a numerical GPU archive."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import Any, cast
from uuid import UUID

from illm.numerical_policy import candidate_policy
from illm.policy_cpu_numerical_contract import NumericalEvidenceError
from illm.reference_qualification import _digest
from illm.stateful_benchmark import RESOURCE_FIELDS
from illm.stateful_policy_gate_contract import PROTOCOL_SHA256


WORKER_SLOTS = tuple(
    (dtype, phase, role)
    for dtype in ("bf16", "fp16")
    for phase in ("primary", "reproduction")
    for role in ("native", "candidate")
)
WORKER_OBSERVATION_KIND = "illm-v02-policy-gpu-worker-observation-v1"
_CLOCK_DOMAIN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}")
_MAX_NS = (1 << 63) - 1
_SUPERVISOR_FIELDS = {
    "pid", "clock_domain", "boot_id", "started_ns", "ended_ns",
    "project_root", "python_executable", "output_root",
}
_IDENTITY_FIELDS = {"runtime_dtype", "phase", "role", "pid", "parent_pid", "clock_domain", "boot_id"}
_WORKER_FIELDS = _IDENTITY_FIELDS | {
    "started_ns", "ended_ns", "returncode", "argv", "cwd", "stdout_sha256", "stderr_sha256",
}
_OBSERVATION_FIELDS = _IDENTITY_FIELDS | {
    "schema_version", "report_kind", "protocol_sha256", "worker_source_sha256", "toolchain_manifest_digest",
    "case_ids", "path_roles", "outputs", "flags", "oracle", "cuda_initialized_before", "cuda_initialized_after",
    "native_policy_module_loaded", "resources_at_entry", "resources_at_exit", "fence_synchronized",
}


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise NumericalEvidenceError("policy GPU process records: " + reason)


def _closed(value: object, fields: set[str], label: str) -> dict[str, Any]:
    if type(value) is not dict or value.keys() != fields:
        raise NumericalEvidenceError(f"policy GPU process records: {label} fields differ")
    return cast(dict[str, Any], value)


def _same_fields(observed: object, expected: Mapping[str, object]) -> bool:
    # Equality alone would equate a JSON boolean with an integer flag or PID.
    return (type(observed) is dict and observed.keys() == expected.keys()
            and all(type(observed[name]) is type(value) and observed[name] == value
                    for name, value in expected.items()))


def _is_pid(value: object) -> bool:
    return type(value) is int and 0 < value < (1 << 31)


def _interval(record: Mapping[str, Any], label: str) -> tuple[int, int]:
    start, end = record["started_ns"], record["ended_ns"]
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= _MAX_NS:
        raise NumericalEvidenceError(f"policy GPU process records: {label} interval must be forward integer nanoseconds")
    return start, end


def _absolute_path(value: object, label: str) -> PurePosixPath:
    if (not isinstance(value, str) or not value.startswith("/") or value.startswith("//")
            or "\\" in value or any(ord(character) < 32 or ord(character) == 127 for character in value)):
        raise NumericalEvidenceError(f"policy GPU process records: {label} must be a canonical absolute Linux path")
    path = PurePosixPath(value)
    _require(str(path) == value and ".." not in path.parts, f"{label} must be a canonical absolute Linux path")
    return path


def _boot_id_is_canonical(value: object) -> bool:
    if not isinstance(value, str):
        return False
    try:
        return str(UUID(value)) == value
    except ValueError:
        return False


def _verify_worker_observation(
    value: object, worker: Mapping[str, Any], *, dtype: str, phase: str, role: str,
    expected_outputs: Mapping[str, str], expected_worker_source_sha256: str, expected_toolchain_manifest_digest: str,
) -> None:
    observed = _closed(value, _OBSERVATION_FIELDS, "worker observation")
    _require(type(observed["schema_version"]) is int and observed["schema_version"] == 1
             and observed["report_kind"] == WORKER_OBSERVATION_KIND and observed["protocol_sha256"] == PROTOCOL_SHA256,
             "worker observation schema, kind or frozen protocol differs")
    _require(_same_fields({name: observed[name] for name in _IDENTITY_FIELDS},
                          {name: worker[name] for name in _IDENTITY_FIELDS}),
             "worker observation process identity differs from supervisor record")
    _require(observed["worker_source_sha256"] == expected_worker_source_sha256
             and observed["toolchain_manifest_digest"] == expected_toolchain_manifest_digest,
             "worker observation source or toolchain identity differs")
    case_count = 20 if phase == "primary" else 1
    native = role == "native"
    path_roles = ["A", "D-native"] if native else ["B", "C"]
    _require(observed["case_ids"] == [f"fixed-greedy-{index:02d}" for index in range(case_count)]
             and observed["path_roles"] == path_roles, "worker observation case or path-role coverage differs")
    pack_names = {"decode", "per-op", "compatibility"} if phase == "primary" else {"reproduction", "per-op-reproduction"}
    _require(isinstance(expected_outputs, Mapping) and expected_outputs.keys() == pack_names
             and all(_digest(pin) for pin in expected_outputs.values())
             and _same_fields(observed["outputs"], expected_outputs),
             "worker outputs differ from independently pinned archive members")
    flags: Mapping[str, object] = (
        {"tf32_matmul": False, "tf32_cudnn": False}
        if native else cast(Mapping[str, object], candidate_policy(dtype).to_dict()["flags"])
    )
    _require(_same_fields(observed["flags"], flags), "worker flags differ from the frozen role")
    if native:
        _require(_same_fields(observed["oracle"], {
            "implementation": "transformers.models.qwen2.modeling_qwen2.Qwen2ForCausalLM",
            "transformers_version": "4.57.1", "attention_implementation": "eager", "use_cache": False,
            "parameter_storage_dtype": dtype, "rope_inv_freq_dtype": "fp32",
        }), "native oracle facts differ from the frozen Transformers contract")
    else:
        _require(observed["oracle"] is None, "candidate worker cannot declare native oracle execution")
    _require(observed["cuda_initialized_before"] is False and observed["cuda_initialized_after"] is True
             and observed["native_policy_module_loaded"] is (not native),
             "worker CUDA or candidate module isolation differs")
    _require(observed["fence_synchronized"] is True, "worker exit lacks a synchronized fence")
    zero_resources = dict.fromkeys(RESOURCE_FIELDS, 0)
    for field in ("resources_at_entry", "resources_at_exit"):
        _require(_same_fields(observed[field], zero_resources), f"worker {field} must contain exact zero resource counts")


def verify_recorded_processes(
    supervisor: object, workers: object, *,
    worker_reports: Mapping[str, object], expected_outputs: Mapping[str, Mapping[str, str]],
    expected_worker_source_sha256: str, expected_toolchain_manifest_digest: str,
) -> dict[str, Any]:
    """Check archived isolation facts without inspecting or launching live workers."""
    _require(_digest(expected_worker_source_sha256) and _digest(expected_toolchain_manifest_digest),
             "independent source and toolchain pins are required")
    slot_ids = {f"{dtype}-{phase}-{role}" for dtype, phase, role in WORKER_SLOTS}
    _require(worker_reports.keys() == expected_outputs.keys() == slot_ids, "worker report or output inventory differs")
    parent = _closed(supervisor, _SUPERVISOR_FIELDS, "supervisor")
    clock_domain = parent["clock_domain"]
    _require(_is_pid(parent["pid"]), "supervisor PID is invalid")
    _require(isinstance(clock_domain, str) and _CLOCK_DOMAIN.fullmatch(clock_domain) is not None
             and _boot_id_is_canonical(parent["boot_id"]), "supervisor clock domain or boot identity is invalid")
    _absolute_path(parent["project_root"], "supervisor project root")
    _absolute_path(parent["python_executable"], "supervisor Python executable")
    output_root = _absolute_path(parent["output_root"], "supervisor output root")
    parent_start, parent_end = _interval(parent, "supervisor")
    if type(workers) is not list or len(workers) != len(WORKER_SLOTS):
        raise NumericalEvidenceError("policy GPU process records: worker inventory differs")

    seen_pids = {parent["pid"]}
    summaries: list[dict[str, Any]] = []
    worker_interval_subtotal_ns = 0
    previous_end = parent_start
    for value, (dtype, phase, role) in zip(workers, WORKER_SLOTS, strict=True):
        slot_id = f"{dtype}-{phase}-{role}"
        worker = _closed(value, _WORKER_FIELDS, f"{slot_id} supervisor worker row")
        _require((worker["runtime_dtype"], worker["phase"], worker["role"]) == (dtype, phase, role),
                 "worker rows must cover canonical dtype, phase and role order")
        pid = worker["pid"]
        _require(_is_pid(pid) and pid not in seen_pids, "worker PID is invalid or reused")
        seen_pids.add(pid)
        _require(_is_pid(worker["parent_pid"]) and worker["parent_pid"] == parent["pid"]
                 and worker["clock_domain"] == clock_domain and worker["boot_id"] == parent["boot_id"],
                 "worker parent PID, clock domain or boot identity differs")
        start, end = _interval(worker, slot_id)
        _require(previous_end <= start and end <= parent_end,
                 "worker intervals overlap, are out of order, or fall outside the supervisor interval")
        previous_end = end
        _require(type(worker["returncode"]) is int and worker["returncode"] == 0, "worker did not exit successfully")
        argv = [parent["python_executable"], "-I", "-B", "-m", "illm.stateful_policy_gpu_worker",
                "--slot", slot_id, "--output", str(output_root / slot_id)]
        _require(type(worker["argv"]) is list and worker["argv"] == argv and worker["cwd"] == parent["project_root"],
                 "worker argv or working directory differs from the fixed launch contract")
        _require(_digest(worker["stdout_sha256"]) and _digest(worker["stderr_sha256"]), "worker log SHA-256 is invalid")
        outputs = expected_outputs[slot_id]
        _verify_worker_observation(
            worker_reports[slot_id], worker, dtype=dtype, phase=phase, role=role, expected_outputs=outputs,
            expected_worker_source_sha256=expected_worker_source_sha256,
            expected_toolchain_manifest_digest=expected_toolchain_manifest_digest,
        )
        summaries.append({
            "slot_id": slot_id, "runtime_dtype": dtype, "phase": phase, "role": role,
            "pid": pid, "parent_pid": parent["pid"], "started_ns": start, "ended_ns": end,
            "stdout_sha256": worker["stdout_sha256"], "stderr_sha256": worker["stderr_sha256"], "outputs": dict(outputs),
        })
        worker_interval_subtotal_ns += end - start

    return {
        "supervisor": parent, "worker_count": len(summaries), "workers": summaries,
        "worker_interval_subtotal_ns": worker_interval_subtotal_ns, "recorded_process_isolation_consistent": True,
    }
