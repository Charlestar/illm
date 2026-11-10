"""Capture and replay V0.2 evidence using isolated CPU workers."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic_ns
from typing import Any, cast

from illm.canonical import canonical_json_bytes, sha256_bytes, sha256_file, sha256_json
from illm.policy_cpu_numerical_contract import plain_path, strict_json, write_json_exclusive
from illm.policy_tensor_evidence import EvidenceError, _read_small_file
from illm.reference_qualification import SOURCE_FIELDS, _digest, _fs
from illm.stateful_policy_cpu_worker_wire import CPU_WORKER_SCOPE, CpuWorkerRequest, write_cpu_worker_request
from illm.stateful_policy_gate_contract import REAL_POLICY_MODEL_AUTHORITIES
from illm.stateful_policy_gpu_decode_assembly import assemble_cpu_decode_archives
from illm.stateful_policy_gpu_process_records import WORKER_SLOTS
from illm.stateful_policy_gpu_worker import WorkerCase
from illm.stateful_policy_gpu_worker_intake import CpuWorkerOutput, open_cpu_worker_output
from illm.stateful_policy_real_golden import load_policy_real_golden


_SOURCE_ROOT = Path(__file__).resolve().parents[1]
_ENTRYPOINT = (
    "import runpy, sys; sys.path.insert(0, sys.argv.pop(1)); "
    "runpy.run_module('illm.stateful_policy_cpu_worker', run_name='__main__', alter_sys=True)"
)
_OBSERVATION_FIELDS = {
    "schema_version", "scope", "slot_id", "request_sha256", "worker_pid", "parent_pid", "worker_receipt", "execution",
}
_EXECUTION_FIELDS = {
    "device", "torch_version", "runtime_dtype", "model_spec_id", "weight_manifest_digest", "flags", "native_oracle",
}
_CPU_FLAGS = {
    "cpu_threads": 1, "cpu_autocast": False, "float32_matmul_precision": "highest",
    "deterministic_algorithms": True, "deterministic_warn_only": False,
}
_LOG_LIMIT = 256 * 1024


def _child_environment() -> dict[str, str]:
    environment = {
        key: value for key, value in os.environ.items()
        if not key.upper().startswith(("PYTHON", "ILLM_", "HF_", "TRANSFORMERS_", "CUDA_", "HIP_"))
        and key.upper() not in {"LD_PRELOAD", "LD_LIBRARY_PATH", "VIRTUAL_ENV", "__PYVENV_LAUNCHER__"}
    }
    environment.update({
        "CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
    })
    return environment


def _stop_worker(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    if sys.platform == "win32":
        # The retained Windows venv has a launcher and a separate Python PID.
        taskkill = Path(os.environ.get("SystemRoot", "C:/Windows")) / "System32/taskkill.exe"
        stopped = subprocess.run(
            [str(taskkill), "/PID", str(process.pid), "/T", "/F"],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15, check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if stopped.returncode != 0 and process.poll() is None:
            raise EvidenceError("cannot stop the CPU worker process tree")
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.wait(timeout=15)


def _check_execution(value: object, request: CpuWorkerRequest) -> None:
    if type(value) is not dict or value.keys() != _EXECUTION_FIELDS:
        raise EvidenceError("CPU worker execution observation fields differ")
    torch_version = value["torch_version"]
    if (
        value["device"] != "cpu" or not isinstance(torch_version, str) or torch_version.split("+", 1)[0] != "2.8.0"
        or value["runtime_dtype"] != request.runtime_dtype or value["model_spec_id"] != request.model_spec_id
        or value["weight_manifest_digest"] != request.weight_manifest_digest
        or canonical_json_bytes(value["flags"]) != canonical_json_bytes(_CPU_FLAGS)
    ):
        raise EvidenceError("CPU worker execution identity or flags differ from the launch request")
    oracle = value["native_oracle"]
    if request.role != "native":
        if oracle is not None:
            raise EvidenceError("candidate CPU worker cannot report a native oracle")
        return
    expected = {
        "implementation": "transformers.models.qwen2.modeling_qwen2.Qwen2ForCausalLM",
        "transformers_version": "4.57.1", "torch_version": torch_version, "device": "cpu",
        "attention_implementation": "eager", "use_cache": False, "parameter_storage_dtype": request.runtime_dtype,
        "rope_inv_freq_dtype": "fp32", "model_spec_id": request.model_spec_id,
        "weight_manifest_digest": request.weight_manifest_digest,
    }
    digests = {"modeling_sha256", "weights_digest", "config_sha256"}
    if (
        type(oracle) is not dict or oracle.keys() != {*expected, *digests, "source_shards"}
        or canonical_json_bytes({key: oracle[key] for key in expected}) != canonical_json_bytes(expected)
        or any(not _digest(oracle[key]) for key in digests)
    ):
        raise EvidenceError("CPU worker native oracle identity differs from the launch request")
    shards = oracle["source_shards"]
    if (
        type(shards) is not list or len(shards) != 1 or type(shards[0]) is not dict
        or shards[0].keys() != {"shard", "sha256"} or shards[0]["shard"] != "model.safetensors"
        or not _digest(shards[0]["sha256"])
    ):
        raise EvidenceError("CPU worker native oracle source shard identity is invalid")


def _read_observation(raw: bytes, *, request: CpuWorkerRequest, pin: str, launch_pid: int) -> dict[str, Any]:
    value = strict_json(raw, label="CPU worker observation")
    if (type(value) is not dict or value.keys() != _OBSERVATION_FIELDS or canonical_json_bytes(value) + b"\n" != raw
            or type(value["schema_version"]) is not int or value["schema_version"] != 2
            or value["scope"] != CPU_WORKER_SCOPE or value["slot_id"] != request.slot_id or value["request_sha256"] != pin
            or type(value["worker_pid"]) is not int or type(value["parent_pid"]) is not int
            or value["worker_pid"] <= 0 or value["worker_pid"] == os.getpid() or type(value["worker_receipt"]) is not dict):
        raise EvidenceError("CPU worker observation does not match its launch request")
    pid, parent = value["worker_pid"], value["parent_pid"]
    direct = pid == launch_pid and parent == os.getpid()
    redirected = sys.platform == "win32" and pid != launch_pid and parent == launch_pid
    if not (direct or redirected):
        raise EvidenceError("CPU worker observation does not match the launched process")
    _check_execution(value["execution"], request)
    return cast(dict[str, Any], value)


def _launch_worker(
    request: CpuWorkerRequest, *, launch_root: Path, timeout_seconds: float,
) -> tuple[dict[str, Any], CpuWorkerOutput]:
    launch_root.mkdir()
    request_path = launch_root / "request.json"
    pin = write_cpu_worker_request(request_path, request)
    stdout_path, stderr_path = launch_root / "stdout.json", launch_root / "stderr.log"
    argv = [
        sys.executable, "-I", "-B", "-c", _ENTRYPOINT, str(_SOURCE_ROOT),
        "--request", str(request_path), "--request-sha256", pin, "--slot", request.slot_id,
    ]
    with stdout_path.open("xb") as stdout, stderr_path.open("xb") as stderr:
        started = monotonic_ns()
        process = subprocess.Popen(
            argv, cwd=_SOURCE_ROOT.parent, env=_child_environment(), stdin=subprocess.DEVNULL,
            stdout=stdout, stderr=stderr, start_new_session=sys.platform != "win32",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            status = process.wait(timeout=timeout_seconds)
        except BaseException:
            _stop_worker(process)
            raise
        ended = monotonic_ns()
    if status != 0:
        raise EvidenceError(f"CPU worker {request.slot_id} exited {status}; see {stderr_path.name}")
    stdout_raw = _read_small_file(stdout_path, _LOG_LIMIT)
    observation = _read_observation(stdout_raw, request=request, pin=pin, launch_pid=process.pid)
    output = open_cpu_worker_output(request.output, expected_slot_id=request.slot_id, receipt=observation["worker_receipt"])
    record = {
        **observation, "launch_pid": process.pid, "started_monotonic_ns": started, "ended_monotonic_ns": ended,
        "stdout_sha256": sha256_bytes(stdout_raw), "stderr_sha256": sha256_bytes(_read_small_file(stderr_path, _LOG_LIMIT)),
    }
    return record, output


def _committed_outputs(
    capture: CpuWorkerOutput, cases: tuple[WorkerCase, ...], *, role: str,
) -> dict[str, tuple[int, ...]]:
    histories = {}
    for case, row in zip(cases, capture.cases, strict=True):
        expected_digest = sha256_json({"schema_version": 1, "input_token_ids": list(case.input_token_ids)})
        if row["case_id"] != case.case_id or row["input_digest"] != expected_digest:
            raise EvidenceError("CPU worker case input differs from its launch request")
        path = row["paths"][role]
        values = path.get("output_token_ids") if isinstance(path, dict) else None
        if (type(values) is not list or not 1 <= len(values) <= case.max_new_tokens
                or any(type(token) is not int or token < 0 for token in values)):
            raise EvidenceError("CPU worker did not record a bounded committed history")
        histories[case.case_id] = tuple(values)
    return histories


def run_cpu_worker_slots(
    output: Path, *, project_root: Path, model: str, runtime_dtype: str, model_spec_id: str, weight_manifest_digest: str,
    cases: Sequence[WorkerCase], expected_b_outputs: Mapping[str, tuple[int, ...]], timeout_seconds: float = 300,
) -> dict[str, Any]:
    """Capture one dtype's four slots and retain the requests, logs and raw packs."""
    slots = tuple((phase, role) for dtype, phase, role in WORKER_SLOTS if dtype == runtime_dtype)
    cases = tuple(cases)
    b_plan = dict(expected_b_outputs)
    case_ids = tuple(f"fixed-greedy-{index:02d}" for index in range(20))
    if (not slots or not _digest(model_spec_id) or not _digest(weight_manifest_digest)
            or type(timeout_seconds) not in (int, float) or not math.isfinite(timeout_seconds) or timeout_seconds <= 0):
        raise EvidenceError("CPU supervisor requires a supported dtype, model pins and a finite positive timeout")
    if (any(type(case) is not WorkerCase for case in cases) or tuple(case.case_id for case in cases) != case_ids
            or b_plan.keys() != set(case_ids)):
        raise EvidenceError("CPU supervisor requires the exact ordered fixed-20 cases and B histories")
    output = plain_path(_fs(Path(os.path.abspath(output))))
    project_root = plain_path(_fs(Path(os.path.abspath(project_root))))
    if output.exists() or not output.parent.is_dir() or not project_root.is_dir():
        raise EvidenceError("CPU supervisor requires an existing project and a fresh output directory")
    output.mkdir()
    marker = output / "INCOMPLETE"
    write_json_exclusive(marker, {"scope": CPU_WORKER_SCOPE, "runtime_dtype": runtime_dtype})
    workers, launches = output / "workers", output / "launches"
    workers.mkdir()
    launches.mkdir()
    records = {}
    pids: set[int] = set()
    a_outputs: dict[str, tuple[int, ...]] | None = None
    for phase, role in slots:
        slot = f"{runtime_dtype}-{phase}-{role}"
        primary = phase == "primary"
        selected = cases if primary else cases[:1]
        b_history = {case.case_id: b_plan[case.case_id] for case in selected}
        request = CpuWorkerRequest(
            slot_id=slot, project_root=project_root, output=workers / slot, model=model,
            model_spec_id=model_spec_id, weight_manifest_digest=weight_manifest_digest, cases=selected,
            a_outputs=a_outputs if primary and role == "candidate" else None,
            b_outputs=b_history if role == "native" else None,
        )
        record, capture = _launch_worker(request, launch_root=launches / slot, timeout_seconds=timeout_seconds)
        process_ids = {record["launch_pid"], record["worker_pid"]}
        if pids & process_ids:
            raise EvidenceError("CPU supervisor observed a reused process identity")
        pids.update(process_ids)
        histories = _committed_outputs(capture, selected, role="A" if role == "native" else "B")
        if role == "candidate" and histories != b_history:
            raise EvidenceError("committed B history differs from the history captured by D-native")
        if primary and role == "native":
            a_outputs = histories
        records[slot] = record
    result = {"schema_version": 1, "scope": CPU_WORKER_SCOPE, "runtime_dtype": runtime_dtype, "slots": records}
    write_json_exclusive(output / "supervisor.json", result)
    marker.unlink()
    return result


def run_cpu_decode_workflow(
    output: Path, *, project_root: Path, model: Path, runtime_dtype: str, input_path: Path, v01_release_root: Path,
    source_identity: Mapping[str, str], environment_manifest_digest: str, timeout_seconds: float = 300,
) -> dict[str, Any]:
    """Run the approved Real fixed-20 input set offline on a retained CPU runtime."""
    from illm.stateful_qualification import stateful_source_identity

    pins = REAL_POLICY_MODEL_AUTHORITIES.get(runtime_dtype)
    source = dict(source_identity)
    if (pins is None or set(source) != SOURCE_FIELDS
            or not all(_digest(pin) for pin in (*source.values(), environment_manifest_digest))):
        raise EvidenceError("CPU decode workflow requires the approved dtype and source/environment pins")
    if stateful_source_identity(_SOURCE_ROOT.parent) != source:
        raise EvidenceError("CPU decode workflow source pin differs from the launched checkout")
    model_spec_id, weight_pin = pins
    model = plain_path(_fs(Path(os.path.abspath(model))))
    output = plain_path(_fs(Path(os.path.abspath(output))))
    v01_release_root = plain_path(_fs(Path(os.path.abspath(v01_release_root))))
    if output.is_relative_to(v01_release_root):
        raise EvidenceError("CPU decode workflow output must be separate from the released authority")
    golden = load_policy_real_golden(input_path, v01_release_root)["cases_by_dtype"][runtime_dtype]["cases"]
    cases = tuple(WorkerCase(row["case_id"], tuple(row["input_token_ids"]), row["max_new_tokens"]) for row in golden)
    expected_b = {row["case_id"]: tuple(row["output_token_ids"]) for row in golden}
    from illm.stateful_policy_cpu_worker_execution import resolve_cpu_worker_spec

    spec = resolve_cpu_worker_spec(
        project_root, model, runtime_dtype=runtime_dtype, model_spec_id=model_spec_id, weight_manifest_digest=weight_pin,
    )
    capture = run_cpu_worker_slots(
        output, project_root=project_root, model=str(model), runtime_dtype=runtime_dtype,
        model_spec_id=model_spec_id, weight_manifest_digest=weight_pin, cases=cases,
        expected_b_outputs=expected_b, timeout_seconds=timeout_seconds,
    )
    result = assemble_cpu_decode_archives(
        output / "numerical", slots={slot: (output / "workers" / slot, record["worker_receipt"])
                                    for slot, record in capture["slots"].items()},
        spec=spec, weight_manifest_digest=weight_pin, source_identity=source,
        environment_manifest_digest=environment_manifest_digest, input_path=input_path, v01_release_root=v01_release_root,
    )
    if stateful_source_identity(_SOURCE_ROOT.parent) != source:
        raise EvidenceError("CPU decode workflow source changed during capture or assembly")
    write_json_exclusive(output / "workflow.json", {
        "schema_version": 1, "scope": CPU_WORKER_SCOPE, "runtime_dtype": runtime_dtype,
        "source_identity": source, "declared_environment_manifest_digest": environment_manifest_digest,
        "supervisor_sha256": sha256_file(output / "supervisor.json"),
        "assembly_sha256": sha256_file(output / "numerical" / "assembly.json"),
        "status": result["readback"]["status"], "hard_failure": result["readback"]["hard_failure"],
    })
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--runtime-dtype", required=True, choices=tuple(REAL_POLICY_MODEL_AUTHORITIES))
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--v01-release", required=True, type=Path)
    parser.add_argument("--environment-manifest-digest", required=True)
    parser.add_argument("--timeout-seconds", type=float, default=300)
    for field in sorted(SOURCE_FIELDS):
        parser.add_argument("--" + field.replace("_", "-"), required=True)
    args = parser.parse_args(argv)
    try:
        result = run_cpu_decode_workflow(
            args.output, project_root=_SOURCE_ROOT.parent, model=args.model, runtime_dtype=args.runtime_dtype,
            input_path=args.input, v01_release_root=args.v01_release, environment_manifest_digest=args.environment_manifest_digest,
            source_identity={field: getattr(args, field) for field in SOURCE_FIELDS}, timeout_seconds=args.timeout_seconds,
        )
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        print(f"CPU_SUPERVISOR_FAILED: {exc}", file=sys.stderr)
        return 2
    sys.stdout.buffer.write(canonical_json_bytes({
        "scope": CPU_WORKER_SCOPE, "runtime_dtype": args.runtime_dtype, "manifest_sha256": result["manifest_sha256"],
        "status": result["readback"]["status"], "hard_failure": result["readback"]["hard_failure"],
    }) + b"\n")
    return 1 if result["readback"]["hard_failure"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
