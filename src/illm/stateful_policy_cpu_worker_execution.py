"""Load the pinned local model and run one isolated CPU evidence worker."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import replace
import hashlib
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NoReturn, cast

from illm.canonical import sha256_bytes, sha256_json
from illm.model.loader import PINNED_REAL_ARTIFACTS, ModelSource, build_weight_manifest, resolve_model
from illm.model.spec import ModelError, SupportedModelSpec
from illm.policy_cpu_numerical_contract import TINY_SPEC_ID, plain_path, strict_json, write_json_exclusive
from illm.policy_tensor_evidence import EvidenceError, _read_small_file
from illm.reference_qualification import _fs
from illm.stateful_policy_gate_contract import REAL_POLICY_MODEL_AUTHORITIES
from illm.stateful_policy_gpu_worker import _SLOTS, _validate_histories, capture_cpu_worker_packs
from illm.stateful_policy_kv_evidence import validate_policy_request_geometry

if TYPE_CHECKING:
    from illm.model.reference import ReferenceDecoder
    from illm.stateful_policy_cpu_worker_wire import CpuWorkerRequest
    from illm.stateful_policy_gpu_native_oracle import NativeOracle


TINY_CPU_WORKER_AUTHORITIES: Mapping[str, tuple[str, str]] = MappingProxyType({
    "bf16": (
        "7985a6512aa5034c63697101229533fd2d29ec7f484eee2d424c55bdb6ba8794",
        "9824835db853b4f002ab3d45edbf7ac3252b30aed7f46c3e970cc4e28e2c0d95",
    ),
    "fp16": (
        "496bfa163e198eafdad7e7acc710568faf2987a5f291c0627062ff6bdedffe09",
        "9984730c4cf41474462ed7bf3c7d68286fe41d5e61dd48707f262dc03a020440",
    ),
})
_TINY_FIXTURE_MANIFEST_DIGEST = "4733493e2b57ce218545762f6ef1418dd6b47b5cd5c0cdc40bd1b17d033be38b"
_REHEARSAL_CAPACITY = 512
_CPU_ENVIRONMENT = {"CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
_FORBIDDEN_CUDA_CALLS = (
    "init", "_lazy_init", "current_device", "set_device", "get_device_capability",
    "get_device_properties", "mem_get_info", "synchronize",
)


def _local_path(path: Path) -> Path:
    drive = path.drive
    if drive.startswith("\\\\") and (not drive.startswith("\\\\?\\") or drive.lower().startswith("\\\\?\\unc\\")):
        raise EvidenceError("CPU worker model paths must use local files")
    return plain_path(_fs(Path(os.path.abspath(path))))


def _resolve_source(
    project_root: Path, model: str | Path, *, runtime_dtype: str, model_spec_id: str, weight_manifest_digest: str,
) -> tuple[ModelSource, dict[str, Any] | None]:
    tiny = model == "fixture:tiny-decoder"
    authorities = TINY_CPU_WORKER_AUTHORITIES if tiny else REAL_POLICY_MODEL_AUTHORITIES
    if authorities.get(runtime_dtype) != (model_spec_id, weight_manifest_digest):
        raise ModelError("INVALID_WEIGHTS", "CPU worker model and weight pins differ from the local profile authority")
    root = _local_path(project_root)
    if not root.is_dir():
        raise EvidenceError("CPU worker project root must be a local ordinary directory")
    config: dict[str, Any] | None = None
    if tiny:
        fixture = root / "fixtures" / "tiny-decoder"
        raw = _read_small_file(fixture / "fixture-manifest.json", 64 * 1024)
        index = strict_json(raw, label="CPU worker Tiny fixture manifest")
        if (not isinstance(index, dict) or index.get("manifest_digest") != _TINY_FIXTURE_MANIFEST_DIGEST
                or sha256_json({key: value for key, value in index.items() if key != "manifest_digest"})
                != _TINY_FIXTURE_MANIFEST_DIGEST):
            raise ModelError("INVALID_WEIGHTS", "CPU worker Tiny fixture manifest differs from its frozen authority")
        for name in index["files"]:
            _local_path(fixture / name)
        source = resolve_model("fixture:tiny-decoder", project_root=root)
        if _local_path(source.assets_directory) != fixture or source.spec.spec_id != TINY_SPEC_ID:
            raise ModelError("INVALID_MODEL_CONFIG", "CPU worker Tiny source differs from the project fixture")
        raw_config = _read_small_file(fixture / "config.json", 64 * 1024)
        if sha256_bytes(raw_config) != index["files"]["config.json"]:
            raise ModelError("INVALID_MODEL_CONFIG", "CPU worker Tiny config differs from the frozen fixture")
        value = strict_json(raw_config, label="CPU worker Tiny config")
        if not isinstance(value, dict):
            raise ModelError("INVALID_MODEL_CONFIG", "CPU worker Tiny config must be an object")
        config = value
        config["max_position_embeddings"] = _REHEARSAL_CAPACITY
        source = replace(
            source, max_context_tokens=_REHEARSAL_CAPACITY,
            spec=replace(source.spec, runtime_dtype=runtime_dtype, max_position_embeddings=_REHEARSAL_CAPACITY),
        )
    else:
        profile = Path(model)
        if not profile.is_absolute():
            raise EvidenceError("CPU worker requires an absolute local model profile")
        profile = _local_path(profile)
        row = strict_json(_read_small_file(profile, 64 * 1024), label="CPU worker model profile")
        if not isinstance(row, dict) or not isinstance(row.get("assets_directory"), str) or not row["assets_directory"]:
            raise ModelError("INVALID_MODEL_CONFIG", "CPU worker profile must specify its local assets directory")
        assets = _local_path(project_root / row["assets_directory"])
        for name in PINNED_REAL_ARTIFACTS:
            _local_path(assets / name)
        source = resolve_model(profile, project_root=root)
        if _local_path(source.assets_directory) != assets:
            raise ModelError("INVALID_MODEL_CONFIG", "CPU worker assets directory differs from its local profile")
    if source.spec.runtime_dtype != runtime_dtype or source.spec.spec_id != model_spec_id:
        raise ModelError("INVALID_MODEL_CONFIG", "CPU worker resolved model differs from its pinned slot")
    return source, config


def resolve_cpu_worker_spec(
    project_root: Path, model: str | Path, *, runtime_dtype: str, model_spec_id: str, weight_manifest_digest: str,
) -> SupportedModelSpec:
    """Verify local model metadata and authority pins without importing Torch."""
    source, _ = _resolve_source(
        project_root, model, runtime_dtype=runtime_dtype, model_spec_id=model_spec_id,
        weight_manifest_digest=weight_manifest_digest,
    )
    return source.spec


@contextmanager
def _cpu_runtime() -> Iterator[None]:
    if any(os.environ.get(name) != value for name, value in _CPU_ENVIRONMENT.items()):
        raise EvidenceError("CPU worker must start with CUDA hidden and Transformers offline")
    import torch

    if str(torch.__version__).split("+", 1)[0] != "2.8.0":
        raise EvidenceError("CPU worker requires pinned Torch 2.8.0")
    if sys.byteorder != "little" or getattr(torch.cuda, "_initialized", False):
        raise EvidenceError("CPU worker requires a little-endian process without CUDA initialization")

    def forbidden(name: str) -> Callable[..., NoReturn]:
        # Dynamo indexes Torch entry points by callable identity on import.
        def reject_cuda(*args: object, **kwargs: object) -> NoReturn:
            raise EvidenceError(f"CPU worker rejected CUDA device operation {name}")

        return reject_cuda

    disabled: dict[str, Callable[..., object]] = {name: forbidden(name) for name in _FORBIDDEN_CUDA_CALLS}
    disabled.update({"is_available": lambda: False, "device_count": lambda: 0})
    previous_calls = {name: getattr(torch.cuda, name) for name in disabled}
    previous_threads = torch.get_num_threads()
    previous_precision = torch.get_float32_matmul_precision()
    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        for name, function in disabled.items():
            setattr(torch.cuda, name, function)
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        torch.use_deterministic_algorithms(True)
        with torch.autocast(device_type="cpu", enabled=False):
            yield
    finally:
        torch.use_deterministic_algorithms(previous_deterministic, warn_only=previous_warn_only)
        torch.set_float32_matmul_precision(previous_precision)
        torch.set_num_threads(previous_threads)
        for name, function in previous_calls.items():
            setattr(torch.cuda, name, function)


def _checked_reference(source: ModelSource, weight_pin: str) -> ReferenceDecoder:
    import torch

    from illm.model.reference import load_reference

    manifest = build_weight_manifest(source.weight_paths, source.spec)
    finalized = manifest["finalized"]
    if finalized and manifest["manifest_digest"] != weight_pin:
        raise ModelError("INVALID_WEIGHTS", "CPU worker source storage differs from its pinned manifest")
    reference = load_reference(source.spec, source.weight_paths, device="cpu")
    for storage in manifest["storages"]:
        tensor = reference.canonical_weight(storage["canonical_name"])
        raw = tensor.detach().contiguous().view(torch.uint8).numpy()
        actual = hashlib.sha256(memoryview(cast(Any, raw))).hexdigest()
        if finalized and storage["final_storage_checksum"] != actual:
            raise ModelError("INVALID_WEIGHTS", "CPU worker loaded storage differs from its pinned bytes")
        storage["final_storage_checksum"] = actual
    manifest["finalized"] = True
    manifest.pop("manifest_digest")
    if sha256_json(manifest) != weight_pin:
        raise ModelError("INVALID_WEIGHTS", "CPU worker converted storage differs from its pinned manifest")
    return reference


def _load_oracle(
    source: ModelSource, config: dict[str, Any] | None, weight_pin: str, *, scratch_parent: Path,
) -> NativeOracle:
    from illm.stateful_policy_gpu_native_oracle import load_native_oracle

    if config is None:
        return load_native_oracle(source, device="cpu", expected_weight_manifest_digest=weight_pin)
    # The native Transformers loader reads its config from disk. Generate the
    # 512-position rehearsal descriptor separately from the frozen fixture.
    with TemporaryDirectory(prefix="illm-cpu-worker-tiny-config-", dir=scratch_parent) as directory:
        local = Path(directory)
        write_json_exclusive(local / "config.json", config)
        return load_native_oracle(replace(source, assets_directory=local), device="cpu",
                                  expected_weight_manifest_digest=weight_pin)


def _execution_observation(
    reference: ReferenceDecoder, request: CpuWorkerRequest, oracle: NativeOracle | None,
) -> dict[str, object]:
    import torch

    return {
        "device": str(reference.canonical_weight("model.embed_tokens.weight").device),
        "torch_version": str(torch.__version__),
        "runtime_dtype": reference.spec.runtime_dtype,
        "model_spec_id": reference.spec.spec_id,
        "weight_manifest_digest": request.weight_manifest_digest,
        "flags": {
            "cpu_threads": torch.get_num_threads(),
            "cpu_autocast": torch.is_autocast_enabled("cpu"),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        },
        "native_oracle": dict(oracle.identity) if oracle is not None else None,
    }


def execute_cpu_worker(
    request: CpuWorkerRequest, *, observe_execution: Callable[[dict[str, object]], None] | None = None,
) -> dict[str, Any]:
    """Run one pinned slot in a fresh offline CPU worker process."""
    if request.slot_id not in _SLOTS:
        raise EvidenceError("unknown CPU worker slot")
    native = request.role == "native"
    if native and "illm.model.policy" in sys.modules:
        raise EvidenceError("CPU native worker requires isolation from the candidate decoder")
    if not native and ("transformers" in sys.modules or "illm.stateful_policy_gpu_native_oracle" in sys.modules):
        raise EvidenceError("CPU candidate worker requires isolation from the native oracle")
    output = _local_path(request.output)
    if output.exists() or not output.parent.is_dir():
        raise EvidenceError("CPU worker requires a new output under an existing local directory")
    source, config = _resolve_source(
        request.project_root, request.model, runtime_dtype=request.runtime_dtype,
        model_spec_id=request.model_spec_id, weight_manifest_digest=request.weight_manifest_digest,
    )
    capacity = min(_REHEARSAL_CAPACITY, source.max_context_tokens, source.spec.max_position_embeddings)
    for case in request.cases:
        validate_policy_request_geometry(
            source.spec, case_id=case.case_id, input_token_ids=case.input_token_ids,
            max_new_tokens=case.max_new_tokens, capacity_tokens=capacity,
        )
    for histories in (request.a_outputs, request.b_outputs):
        if histories is not None:
            _validate_histories(histories, request.cases, source.spec)
    with _cpu_runtime():
        reference = _checked_reference(source, request.weight_manifest_digest)
        if native:
            oracle = _load_oracle(source, config, request.weight_manifest_digest, scratch_parent=output.parent)
            if observe_execution is not None:
                observe_execution(_execution_observation(reference, request, oracle))
            return capture_cpu_worker_packs(
                output, slot_id=request.slot_id, cases=request.cases, reference=reference,
                oracle=oracle, b_outputs=request.b_outputs,
            )
        from illm.model.policy import PolicyDecoder
        from illm.numerical_policy import candidate_policy

        decoder = PolicyDecoder(reference, candidate_policy(request.runtime_dtype))
        if observe_execution is not None:
            observe_execution(_execution_observation(reference, request, None))
        return capture_cpu_worker_packs(
            output, slot_id=request.slot_id, cases=request.cases, decoder=decoder, a_outputs=request.a_outputs,
        )
