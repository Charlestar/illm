"""Exercise the CPU supervisor's request, process, and receipt boundaries."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from textwrap import dedent
from typing import Any

import pytest

from illm.canonical import canonical_json_bytes, sha256_bytes
from illm.model.spec import SupportedModelSpec
from illm.policy_tensor_evidence import EvidenceError
from illm.stateful_policy_cpu_worker_wire import CpuWorkerRequest, load_cpu_worker_request, write_cpu_worker_request
from illm.stateful_policy_gate_contract import REAL_POLICY_MODEL_AUTHORITIES
from illm.stateful_policy_gpu_worker import WorkerCase
from illm.stateful_policy_gpu_worker_intake import CpuWorkerOutput
from illm.stateful_policy_real_golden import load_policy_real_golden
from illm.stateful_qualification import stateful_source_identity
from test_stateful_policy_attention_evidence import _load_spec
from test_stateful_policy_real_golden import _INPUT, _RELEASE


_ROOT = Path(__file__).resolve().parents[2]
_SLOTS = tuple(f"bf16-{phase}-{role}" for phase in ("primary", "reproduction") for role in ("native", "candidate"))
_CASES = tuple(WorkerCase(f"fixed-greedy-{index:02d}", (1, 10 + index), 2) for index in range(20))
_EXPECTED_B = {case.case_id: (114, 114) for case in _CASES}
_OBSERVED_A = {case.case_id: [42, 43] for case in _CASES}
_MODEL_SPEC_ID = "1" * 64
_WEIGHT_MANIFEST_DIGEST = "2" * 64

_CHILD = dedent(
    """
    import argparse
    import hashlib
    import json
    import os
    from pathlib import Path
    import sys
    import time

    def canonical(value):
        return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\\n").encode()

    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--request-sha256", required=True)
    parser.add_argument("--slot", required=True)
    args = parser.parse_args()
    raw = args.request.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == args.request_sha256
    request = json.loads(raw)
    assert request["slot_id"] == args.slot
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert os.environ["HF_HUB_OFFLINE"] == os.environ["TRANSFORMERS_OFFLINE"] == "1"
    root = Path(request["output"])
    root.mkdir()
    if Path(__file__).with_name("hang").exists():
        (root / "started").write_bytes(str(os.getpid()).encode("ascii"))
        time.sleep(60)
        raise AssertionError("timed-out worker was left running")
    native = request["role"] == "native"
    primary = request["phase"] == "primary"
    components = ("decode", "per-op", "compatibility") if primary else ("reproduction", "per-op-reproduction")
    rows = []
    for case in request["cases"]:
        case_id = case["case_id"]
        input_ids = case["input_token_ids"]
        a = [42, 43]
        b = [114, 114]
        row = {
            "case_id": case_id,
            "input_digest": hashlib.sha256(canonical({"schema_version": 1, "input_token_ids": input_ids})[:-1]).hexdigest(),
        }
        if native:
            assert request["a_outputs"] is None
            assert request["b_outputs"][case_id] == b
            row["paths"] = {"A": {"output_token_ids": a}}
            row["d_steps"] = [{"context_token_ids": input_ids}, {"context_token_ids": input_ids + b[:1]}]
        else:
            assert request["b_outputs"] is None
            if primary:
                assert request["a_outputs"][case_id] == a
            else:
                assert request["a_outputs"] is None
            if primary and Path(__file__).with_name("diverge").exists():
                b = [114, 115]
            row["paths"] = {"B": {"output_token_ids": b}, "C": {"output_token_ids": b}}
        rows.append(row)
    metadata = canonical(rows)
    (root / "cases.json").write_bytes(metadata)
    worker_receipt = {
        "scope": "cpu-development", "slot_id": args.slot, "case_count": len(rows),
        "cases_sha256": hashlib.sha256(metadata).hexdigest(),
        "pack_manifest_sha256": dict.fromkeys(components, "a" * 64),
    }
    native_oracle = {
        "implementation": "transformers.models.qwen2.modeling_qwen2.Qwen2ForCausalLM",
        "transformers_version": "4.57.1",
        "torch_version": "2.8.0+cpu",
        "modeling_sha256": "b" * 64,
        "device": "cpu",
        "attention_implementation": "eager",
        "use_cache": False,
        "parameter_storage_dtype": request["runtime_dtype"],
        "rope_inv_freq_dtype": "fp32",
        "model_spec_id": request["model_spec_id"],
        "weight_manifest_digest": request["weight_manifest_digest"],
        "weights_digest": "c" * 64,
        "config_sha256": "d" * 64,
        "source_shards": [{"shard": "model.safetensors", "sha256": "a" * 64}],
    } if native else None
    execution = {
        "device": "cpu", "torch_version": "2.8.0+cpu", "runtime_dtype": request["runtime_dtype"],
        "model_spec_id": request["model_spec_id"], "weight_manifest_digest": request["weight_manifest_digest"],
        "flags": {
            "cpu_threads": 1, "cpu_autocast": False, "float32_matmul_precision": "highest",
            "deterministic_algorithms": True, "deterministic_warn_only": False,
        },
        "native_oracle": native_oracle,
    }
    if Path(__file__).with_name("wrong-dtype").exists():
        execution["runtime_dtype"] = "fp16"
    if Path(__file__).with_name("wrong-flags").exists():
        execution["flags"]["cpu_autocast"] = True
    if Path(__file__).with_name("wrong-oracle").exists():
        native_oracle["attention_implementation"] = "sdpa"
    worker_pid = os.getppid() if Path(__file__).with_name("wrong-pid").exists() else os.getpid()
    sys.stdout.buffer.write(canonical({
        "schema_version": 2, "scope": "cpu-development", "slot_id": args.slot,
        "worker_pid": worker_pid, "parent_pid": os.getppid(),
        "request_sha256": args.request_sha256, "worker_receipt": worker_receipt, "execution": execution,
    }))
    """
)


@pytest.fixture
def request_file(tmp_path: Path) -> tuple[Path, str, CpuWorkerRequest]:
    request = CpuWorkerRequest(
        _SLOTS[2], _ROOT, tmp_path / "worker", "fixture:tiny-decoder", _MODEL_SPEC_ID, _WEIGHT_MANIFEST_DIGEST,
        _CASES[:1], b_outputs={"fixed-greedy-00": (114, 114)},
    )
    path = tmp_path / "request.json"
    pin = write_cpu_worker_request(path, request)
    assert load_cpu_worker_request(path, expected_sha256=pin, expected_slot_id=request.slot_id) == request
    return path, pin, request


@pytest.mark.parametrize("mutation", ["bytes", "extra-field", "forbidden-history", "bool-token"])
def test_request_refuses_tampered_or_invalid_wire(
    request_file: tuple[Path, str, CpuWorkerRequest], mutation: str,
) -> None:
    path, pin, request = request_file
    if mutation == "bytes":
        path.write_bytes(path.read_bytes() + b" ")
    else:
        body = json.loads(path.read_bytes())
        if mutation == "extra-field":
            body["allow_gpu"] = True
        elif mutation == "forbidden-history":
            body["a_outputs"] = body["b_outputs"]
        else:
            body["cases"][0]["input_token_ids"] = [True]
        altered = canonical_json_bytes(body) + b"\n"
        path.write_bytes(altered)
        pin = sha256_bytes(altered)
    with pytest.raises(EvidenceError, match="CPU worker request"):
        load_cpu_worker_request(path, expected_sha256=pin, expected_slot_id=request.slot_id)
    assert not request.output.exists()


@pytest.mark.parametrize("diagnostic", ["external SHA-256", "isolated, offline CPU launch"])
def test_worker_cli_fails_closed_before_importing_tensors(
    request_file: tuple[Path, str, CpuWorkerRequest], diagnostic: str,
) -> None:
    path, pin, request = request_file
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    if diagnostic == "external SHA-256":
        path.write_bytes(path.read_bytes() + b" ")
    else:
        env["HF_HUB_OFFLINE"] = "0"
    source = dedent(
        """
        import importlib.abc
        import runpy
        import sys

        class NoTensorRuntime(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.partition(".")[0] in {"torch", "transformers", "numpy", "safetensors"}:
                    raise AssertionError("unexpected tensor import: " + fullname)

        sys.meta_path.insert(0, NoTensorRuntime())
        sys.path.insert(0, sys.argv.pop(1))
        runpy.run_module("illm.stateful_policy_cpu_worker", run_name="__main__", alter_sys=True)
        """
    )
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", source, str(_ROOT / "src"),
         "--slot", request.slot_id, "--request", str(path), "--request-sha256", pin],
        env=env, capture_output=True, text=True, timeout=20,
    )
    assert result.returncode == 2
    assert diagnostic in result.stderr
    assert "unexpected tensor import" not in result.stderr
    assert result.stdout == ""
    assert not request.output.exists()


@pytest.fixture
def fake_worker_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from illm import stateful_policy_cpu_supervisor as supervisor

    source = tmp_path / "source"
    package = source / "illm"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "stateful_policy_cpu_worker.py").write_text(_CHILD, encoding="utf-8")
    monkeypatch.setattr(supervisor, "_SOURCE_ROOT", source)

    def open_worker(root: Path, *, expected_slot_id: str, receipt: dict[str, Any]) -> CpuWorkerOutput:
        raw = (root / "cases.json").read_bytes()
        assert sha256_bytes(raw) == receipt["cases_sha256"]
        dtype, phase, role = expected_slot_id.split("-")
        return CpuWorkerOutput(root, expected_slot_id, dtype, phase, role, receipt["cases_sha256"],
                               tuple(json.loads(raw)), receipt["pack_manifest_sha256"])

    monkeypatch.setattr(supervisor, "open_cpu_worker_output", open_worker)
    return package


def _run(output: Path, *, timeout_seconds: float = 300) -> dict[str, Any]:
    from illm.stateful_policy_cpu_supervisor import run_cpu_worker_slots

    return run_cpu_worker_slots(
        output, project_root=_ROOT, model="fixture:tiny-decoder", runtime_dtype="bf16",
        model_spec_id=_MODEL_SPEC_ID, weight_manifest_digest=_WEIGHT_MANIFEST_DIGEST,
        cases=_CASES, expected_b_outputs=_EXPECTED_B, timeout_seconds=timeout_seconds,
    )


def test_supervisor_launches_distinct_children_and_binds_history_and_receipts(
    tmp_path: Path, fake_worker_source: Path,
) -> None:
    output = tmp_path / "supervision"
    report = _run(output)
    assert report["scope"] == "cpu-development"
    assert report["runtime_dtype"] == "bf16"
    assert tuple(report["slots"]) == _SLOTS
    assert not (output / "INCOMPLETE").exists()
    assert json.loads((output / "supervisor.json").read_bytes()) == report
    worker_pids = set()
    for slot_id in _SLOTS:
        launch = output / "launches" / slot_id
        request_bytes = (launch / "request.json").read_bytes()
        request = json.loads(request_bytes)
        stdout = json.loads((launch / "stdout.json").read_bytes())
        assert (launch / "stderr.log").read_bytes() == b""
        assert stdout["worker_pid"] != os.getpid()
        worker_pids.add(stdout["worker_pid"])
        assert stdout["request_sha256"] == sha256_bytes(request_bytes)
        assert stdout["schema_version"] == 2
        assert report["slots"][slot_id]["worker_receipt"] == stdout["worker_receipt"]
        assert report["slots"][slot_id]["execution"] == stdout["execution"]
        assert stdout["execution"]["runtime_dtype"] == request["runtime_dtype"]
        oracle = stdout["execution"]["native_oracle"]
        if request["role"] == "native":
            assert oracle["attention_implementation"] == "eager"
        else:
            assert oracle is None
        assert (output / "workers" / slot_id / "cases.json").is_file()
        if slot_id == _SLOTS[1]:
            assert request["a_outputs"] == _OBSERVED_A
    assert len(worker_pids) == len(_SLOTS)


def test_supervisor_keeps_failed_handoff_and_stops_before_reproduction(
    tmp_path: Path, fake_worker_source: Path,
) -> None:
    output = tmp_path / "supervision"
    (fake_worker_source / "diverge").touch()
    with pytest.raises(EvidenceError):
        _run(output)
    assert (output / "INCOMPLETE").is_file()
    assert not (output / "supervisor.json").exists()
    assert {item.name for item in (output / "launches").iterdir()} == set(_SLOTS[:2])
    assert (output / "launches" / _SLOTS[1] / "stdout.json").is_file()
    assert (output / "workers" / _SLOTS[1] / "cases.json").is_file()
    with pytest.raises(EvidenceError):
        _run(output)


def test_supervisor_refuses_child_receipt_with_forged_pid(
    tmp_path: Path, fake_worker_source: Path,
) -> None:
    output = tmp_path / "supervision"
    (fake_worker_source / "wrong-pid").touch()
    with pytest.raises(EvidenceError):
        _run(output)
    assert (output / "INCOMPLETE").is_file()
    assert not (output / "supervisor.json").exists()
    assert {item.name for item in (output / "launches").iterdir()} == {_SLOTS[0]}
    first_stdout = json.loads((output / "launches" / _SLOTS[0] / "stdout.json").read_bytes())
    assert first_stdout["worker_pid"] == first_stdout["parent_pid"]


@pytest.mark.parametrize("mutation", ["wrong-dtype", "wrong-flags", "wrong-oracle"])
def test_supervisor_refuses_altered_execution_before_opening_worker_pack(
    tmp_path: Path, fake_worker_source: Path, monkeypatch: pytest.MonkeyPatch, mutation: str,
) -> None:
    from illm import stateful_policy_cpu_supervisor as supervisor

    def unexpected_open(*args: Any, **kwargs: Any) -> None:
        pytest.fail("the supervisor opened the worker pack before validating execution")

    monkeypatch.setattr(supervisor, "open_cpu_worker_output", unexpected_open)
    output = tmp_path / "supervision"
    (fake_worker_source / mutation).touch()
    with pytest.raises(EvidenceError, match=r"CPU worker (execution|native oracle)"):
        _run(output)
    assert (output / "INCOMPLETE").is_file()
    assert not (output / "supervisor.json").exists()
    assert {item.name for item in (output / "launches").iterdir()} == {_SLOTS[0]}


def _assert_worker_stopped(pid: int) -> None:
    if sys.platform != "win32":
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        return

    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel.CloseHandle.restype = wintypes.BOOL
    synchronize = 0x00100000
    invalid_pid = 87
    wait_object_0 = 0
    handle = kernel.OpenProcess(synchronize, False, pid)
    if not handle:
        assert ctypes.get_last_error() == invalid_pid
        return
    try:
        assert kernel.WaitForSingleObject(handle, 5000) == wait_object_0
    finally:
        kernel.CloseHandle(handle)


def test_supervisor_timeout_stops_the_worker_and_retains_diagnostics(
    tmp_path: Path, fake_worker_source: Path,
) -> None:
    output = tmp_path / "supervision"
    (fake_worker_source / "hang").touch()
    with pytest.raises(subprocess.TimeoutExpired):
        _run(output, timeout_seconds=5)
    started = output / "workers" / _SLOTS[0] / "started"
    _assert_worker_stopped(int(started.read_bytes()))
    assert (output / "INCOMPLETE").is_file()
    assert not (output / "supervisor.json").exists()
    assert {item.name for item in (output / "launches").iterdir()} == {_SLOTS[0]}
    assert (output / "launches" / _SLOTS[0] / "stderr.log").is_file()


def test_real_workflow_binds_released_inputs_checkout_and_child_receipts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from illm import stateful_policy_cpu_supervisor as supervisor
    from illm import stateful_policy_cpu_worker_execution as execution

    model = tmp_path / "local-profile.json"
    model.write_bytes(b"{}")
    output = tmp_path / "workflow"
    spec = _load_spec("bf16")
    spec_id, weight_pin = REAL_POLICY_MODEL_AUTHORITIES["bf16"]
    assert spec.spec_id == spec_id
    source = stateful_source_identity(_ROOT)
    environment = "3" * 64
    golden = load_policy_real_golden(_INPUT, _RELEASE)["cases_by_dtype"]["bf16"]["cases"]
    expected_cases = tuple(
        WorkerCase(row["case_id"], tuple(row["input_token_ids"]), row["max_new_tokens"]) for row in golden
    )
    expected_b = {row["case_id"]: tuple(row["output_token_ids"]) for row in golden}
    worker_receipts = {slot: {"slot_id": slot} for slot in _SLOTS}
    capture = {"slots": {slot: {"worker_receipt": receipt} for slot, receipt in worker_receipts.items()}}
    assembled = {"readback": {"status": "pass", "hard_failure": False}}
    stages: list[str] = []

    def resolve(root: Path, profile: Path, **kwargs: Any) -> SupportedModelSpec:
        assert root.samefile(_ROOT) and profile.samefile(model)
        assert kwargs == {"runtime_dtype": "bf16", "model_spec_id": spec_id, "weight_manifest_digest": weight_pin}
        stages.append("resolve")
        return spec

    def run_slots(root: Path, **kwargs: Any) -> dict[str, Any]:
        assert kwargs["cases"] == expected_cases and kwargs["expected_b_outputs"] == expected_b
        assert kwargs["model_spec_id"] == spec_id and kwargs["weight_manifest_digest"] == weight_pin
        root.mkdir()
        (root / "supervisor.json").write_bytes(canonical_json_bytes(capture) + b"\n")
        stages.append("capture")
        return capture

    def assemble(root: Path, **kwargs: Any) -> dict[str, Any]:
        assert root.parent.samefile(output) and root.name == "numerical"
        assert kwargs["input_path"].samefile(_INPUT) and kwargs["v01_release_root"].samefile(_RELEASE)
        assert kwargs["spec"] == spec and kwargs["weight_manifest_digest"] == weight_pin
        assert kwargs["source_identity"] == source and kwargs["environment_manifest_digest"] == environment
        assert set(kwargs["slots"]) == set(_SLOTS)
        for slot, (worker_root, receipt) in kwargs["slots"].items():
            assert worker_root == root.parent / "workers" / slot
            assert receipt == worker_receipts[slot]
        root.mkdir()
        (root / "assembly.json").write_bytes(canonical_json_bytes(assembled) + b"\n")
        stages.append("assemble")
        return assembled

    monkeypatch.setattr(execution, "resolve_cpu_worker_spec", resolve)
    monkeypatch.setattr(supervisor, "run_cpu_worker_slots", run_slots)
    monkeypatch.setattr(supervisor, "assemble_cpu_decode_archives", assemble)
    def run_workflow(source_pin: dict[str, str]) -> dict[str, Any]:
        return supervisor.run_cpu_decode_workflow(
            output, project_root=_ROOT, model=model, runtime_dtype="bf16", input_path=_INPUT,
            v01_release_root=_RELEASE, source_identity=source_pin, environment_manifest_digest=environment,
        )

    with pytest.raises(EvidenceError, match="source pin"):
        run_workflow({**source, "project_root_digest": "0" * 64})
    assert not stages and not output.exists()

    result = run_workflow(source)
    assert result == assembled
    assert stages == ["resolve", "capture", "assemble"]
    receipt = json.loads((output / "workflow.json").read_bytes())
    assert receipt["scope"] == "cpu-development" and receipt["source_identity"] == source
    assert receipt["declared_environment_manifest_digest"] == environment
    assert receipt["supervisor_sha256"] == sha256_bytes((output / "supervisor.json").read_bytes())
    assert receipt["assembly_sha256"] == sha256_bytes((output / "numerical" / "assembly.json").read_bytes())
