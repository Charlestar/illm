"""V1.0 preflight doctor for CPU fixtures and single-GPU CUDA deployments."""

from __future__ import annotations

import importlib
import math
import os
import platform
import sys
from pathlib import Path
from typing import Any

import illm
from illm.config import (
    DEFAULT_MEMORY_BUDGET_BYTES,
    EngineConfigV1,
    assert_plain_c_path,
    load_engine_config,
    resolve_v1_1_release_outcome,
)
from illm.domain.errors import ErrorCode, IllmError
from illm.engine.facade import as_illm_error
from illm.memory.plan import MemoryPlan, build_candidate_memory_plan, build_memory_plan
from illm.model.loader import LoadedModel, build_weight_manifest, load_model, resolve_model

SUPPORTED_ILLM_VERSION = "1.1.0"

__all__ = ["SUPPORTED_ILLM_VERSION", "run_doctor"]


def _check_runtime_dependencies(*, require_real_runtime: bool) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    try:
        import torch
    except ImportError as exc:
        raise IllmError(
            ErrorCode.TOOLCHAIN_MISMATCH,
            "required runtime package 'torch' is not installed",
            {"missing_package": "torch"},
        ) from exc
    versions["torch"] = str(torch.__version__)
    for pkg in ("safetensors", "tokenizers", "transformers"):
        try:
            module = importlib.import_module(pkg)
            versions[pkg] = str(getattr(module, "__version__", "unknown"))
        except ImportError as exc:
            if require_real_runtime or pkg in {"safetensors", "tokenizers"}:
                raise IllmError(
                    ErrorCode.TOOLCHAIN_MISMATCH,
                    f"required runtime package {pkg!r} is not installed",
                    {"missing_package": pkg},
                ) from exc
            versions[pkg] = None
    return versions


def _build_doctor_memory_plan(
    loaded: LoadedModel,
    *,
    kv_mode: str,
    capacity: int,
    memory_budget_bytes: int,
    max_active_sequences: int,
    max_step_tokens: int | None,
    page_size_tokens: int | None,
    max_kv_pages: int | None,
    candidate_workspace_bytes: int = 0,
) -> MemoryPlan:
    if kv_mode == "paged" and max_kv_pages is None:
        eff_page_size = 16 if page_size_tokens is None else page_size_tokens
        budget_plan = build_memory_plan(
            loaded,
            kv_mode,
            capacity,
            memory_budget_bytes,
            max_active_sequences=max_active_sequences,
            max_step_tokens=max_step_tokens,
            page_size_tokens=eff_page_size,
            max_kv_pages=None,
        )
        assert budget_plan.max_kv_pages is not None
        cap_pages = max_active_sequences * math.ceil(capacity / eff_page_size)
        resolved_pages = min(budget_plan.max_kv_pages, cap_pages)
        if candidate_workspace_bytes > 0:
            return build_candidate_memory_plan(
                loaded,
                kv_mode,
                capacity,
                memory_budget_bytes,
                candidate_workspace_bytes=candidate_workspace_bytes,
                max_active_sequences=max_active_sequences,
                max_step_tokens=max_step_tokens,
                page_size_tokens=eff_page_size,
                max_kv_pages=resolved_pages,
            )
        return build_memory_plan(
            loaded,
            kv_mode,
            capacity,
            memory_budget_bytes,
            max_active_sequences=max_active_sequences,
            max_step_tokens=max_step_tokens,
            page_size_tokens=eff_page_size,
            max_kv_pages=resolved_pages,
        )
    if candidate_workspace_bytes > 0:
        return build_candidate_memory_plan(
            loaded,
            kv_mode,
            capacity,
            memory_budget_bytes,
            candidate_workspace_bytes=candidate_workspace_bytes,
            max_active_sequences=max_active_sequences,
            max_step_tokens=max_step_tokens,
            page_size_tokens=page_size_tokens,
            max_kv_pages=max_kv_pages,
        )
    return build_memory_plan(
        loaded,
        kv_mode,
        capacity,
        memory_budget_bytes,
        max_active_sequences=max_active_sequences,
        max_step_tokens=max_step_tokens,
        page_size_tokens=page_size_tokens,
        max_kv_pages=max_kv_pages,
    )


def run_doctor(
    *,
    require: str | None = None,
    config_path: Path | None = None,
    model: str | None = None,
    project_root: Path | None = None,
    release_outcome: str | None = None,
) -> dict[str, Any]:
    """Run fail-closed environment, topology, model, GPU, and MemoryPlan checks."""
    if require is not None and require != "single-gpu":
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            f"unsupported --require value {require!r}; expected 'single-gpu'",
            {"require": require},
        )

    checks: list[dict[str, Any]] = []

    if sys.version_info < (3, 11):
        raise IllmError(
            ErrorCode.TOOLCHAIN_MISMATCH,
            f"Python >= 3.11 is required, found {platform.python_version()}",
            {"python_version": platform.python_version()},
        )
    if illm.__version__ != SUPPORTED_ILLM_VERSION:
        raise IllmError(
            ErrorCode.TOOLCHAIN_MISMATCH,
            f"illm.__version__ must be {SUPPORTED_ILLM_VERSION!r}, found {illm.__version__!r}",
            {"expected": SUPPORTED_ILLM_VERSION, "actual": illm.__version__},
        )
    checks.append({
        "name": "python_and_package_version",
        "status": "pass",
        "python_version": platform.python_version(),
        "illm_version": illm.__version__,
    })

    cache_root_raw = os.environ.get("ILLM_MODEL_CACHE_ROOT")
    if cache_root_raw:
        assert_plain_c_path(cache_root_raw, label="ILLM_MODEL_CACHE_ROOT", must_exist=False)
    if project_root is not None:
        assert_plain_c_path(project_root, label="project_root", must_exist=False)
    checks.append({
        "name": "storage_paths",
        "status": "pass",
        "model_cache_root": cache_root_raw,
    })

    cfg: EngineConfigV1 | None = None
    if config_path is not None:
        eff_outcome = release_outcome if release_outcome is not None else resolve_v1_1_release_outcome(project_root)
        cfg = load_engine_config(config_path, release_outcome=eff_outcome)
        checks.append({
            "name": "config_topology",
            "status": "pass",
            "config_digest": cfg.digest,
            "executor_mode": cfg.executor_mode,
            "world_size": cfg.world_size,
            "tp_degree": cfg.tp_degree,
            "dp_degree": cfg.dp_degree,
            "num_gpus": cfg.num_gpus,
            "num_workers": cfg.num_workers,
            "optimization": cfg.optimization.to_dict() if cfg.optimization is not None else None,
        })

    if cfg is not None:
        target_model = model if model is not None else cfg.model
        target_device = cfg.device
        kv_mode = cfg.kv_mode
    elif require == "single-gpu":
        target_model = model if model is not None else "configs/models/v0_2.yaml"
        target_device = "cuda:0"
        kv_mode = "paged"
    else:
        target_model = model if model is not None else "fixture:tiny-decoder"
        target_device = "cpu"
        kv_mode = "contiguous"

    if not target_model.startswith("fixture:"):
        assert_plain_c_path(target_model, label="model", must_exist=False)

    require_cuda = require == "single-gpu" or target_device.startswith("cuda")
    if require == "single-gpu" and not target_device.startswith("cuda"):
        raise IllmError(
            ErrorCode.UNSUPPORTED,
            "single-gpu requirement forbids CPU fallback; device must be cuda or cuda:<index>",
            {"require": require, "device": target_device},
        )

    runtime_versions = _check_runtime_dependencies(
        require_real_runtime=require_cuda or not target_model.startswith("fixture:")
    )
    checks.append({
        "name": "runtime_dependencies",
        "status": "pass",
        "versions": runtime_versions,
    })

    import torch

    cuda_available = bool(torch.cuda.is_available())
    device_index = 0
    if require_cuda:
        if not cuda_available or torch.cuda.device_count() < 1:
            raise IllmError(
                ErrorCode.UNSUPPORTED_MODEL,
                "requested CUDA device is unavailable; no CPU fallback performed",
                {"require": require, "device": target_device, "cuda_available": cuda_available},
            )
        device_index = int(target_device.split(":", 1)[1]) if ":" in target_device else int(torch.cuda.current_device())
        if device_index < 0 or device_index >= int(torch.cuda.device_count()):
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "requested CUDA device index does not exist",
                {"device": target_device, "device_count": int(torch.cuda.device_count())},
            )
    checks.append({
        "name": "device_availability",
        "status": "pass",
        "device": target_device,
        "cuda_available": cuda_available,
    })

    try:
        source = resolve_model(target_model, project_root=project_root)
        weight_manifest = build_weight_manifest(source.weight_paths, source.spec)
    except Exception as exc:
        raise as_illm_error(exc) from exc

    if (
        weight_manifest.get("missing_keys") != []
        or weight_manifest.get("unexpected_keys") != []
        or weight_manifest.get("duplicate_keys") != []
    ):
        raise IllmError(
            ErrorCode.INVALID_WEIGHTS,
            "weight manifest reported missing, unexpected, or duplicate keys",
            {
                "missing_keys": weight_manifest.get("missing_keys"),
                "unexpected_keys": weight_manifest.get("unexpected_keys"),
                "duplicate_keys": weight_manifest.get("duplicate_keys"),
            },
        )
    checks.append({
        "name": "model_and_weights",
        "status": "pass",
        "model": target_model,
        "model_spec_id": source.spec.spec_id,
        "weights_digest": weight_manifest["weights_digest"],
    })

    if cfg is not None and cfg.max_context_tokens > source.max_context_tokens:
        raise IllmError(
            ErrorCode.CONTEXT_LIMIT_EXCEEDED,
            "configured max_context_tokens exceeds model profile max_context_tokens",
            {
                "config_max_context_tokens": cfg.max_context_tokens,
                "model_max_context_tokens": source.max_context_tokens,
            },
        )

    gpu_name: str | None = None
    compute_capability: list[int] | None = None
    total_vram_bytes: int | None = None
    if require_cuda:
        actual_cap = tuple(int(v) for v in torch.cuda.get_device_capability(device_index))
        props = torch.cuda.get_device_properties(device_index)
        gpu_name = str(props.name)
        compute_capability = [actual_cap[0], actual_cap[1]]
        total_vram_bytes = int(props.total_memory)
        if actual_cap < source.minimum_compute_capability:
            raise IllmError(
                ErrorCode.UNSUPPORTED_MODEL,
                "CUDA compute capability is below model profile requirement",
                {
                    "gpu_name": gpu_name,
                    "actual_compute_capability": compute_capability,
                    "minimum_compute_capability": list(source.minimum_compute_capability),
                },
            )
        if source.spec.runtime_dtype == "bf16" and actual_cap < (8, 0):
            raise IllmError(
                ErrorCode.UNSUPPORTED_MODEL,
                "BF16 requires native Ampere-or-newer CUDA capability >= [8, 0]",
                {"actual_compute_capability": compute_capability, "runtime_dtype": source.spec.runtime_dtype},
            )
        if total_vram_bytes < source.minimum_gpu_memory_bytes:
            raise IllmError(
                ErrorCode.RESOURCE_EXHAUSTED,
                "CUDA total device memory is below model profile minimum; no allocation attempted",
                {
                    "gpu_name": gpu_name,
                    "total_vram_bytes": total_vram_bytes,
                    "minimum_gpu_memory_bytes": source.minimum_gpu_memory_bytes,
                },
            )
        checks.append({
            "name": "gpu_hardware_preflight",
            "status": "pass",
            "gpu_name": gpu_name,
            "compute_capability": compute_capability,
            "total_vram_bytes": total_vram_bytes,
        })

    loaded: LoadedModel | None = None
    try:
        try:
            loaded = load_model(target_model, device=target_device, project_root=project_root)
            eff_capacity = cfg.max_context_tokens if cfg is not None else source.max_context_tokens
            eff_budget = (
                cfg.memory_budget_bytes
                if cfg is not None
                else max(source.minimum_gpu_memory_bytes, DEFAULT_MEMORY_BUDGET_BYTES)
            )
            candidate_workspace_bytes = 0
            if (
                cfg is not None
                and cfg.optimization is not None
                and cfg.optimization.candidate_enabled
                and cfg.optimization.branch_config is not None
            ):
                raw_ws = cfg.optimization.branch_config.get("candidate_workspace_bytes", 0)
                if type(raw_ws) is int and raw_ws > 0:
                    candidate_workspace_bytes = raw_ws
            memory_plan = _build_doctor_memory_plan(
                loaded,
                kv_mode=kv_mode,
                capacity=eff_capacity,
                memory_budget_bytes=eff_budget,
                max_active_sequences=cfg.max_active_sequences if cfg is not None else 1,
                max_step_tokens=cfg.max_step_tokens if cfg is not None else None,
                page_size_tokens=cfg.page_size_tokens if cfg is not None else (16 if kv_mode == "paged" else None),
                max_kv_pages=cfg.max_kv_pages if cfg is not None else None,
                candidate_workspace_bytes=candidate_workspace_bytes,
            )
        except Exception as exc:
            raise as_illm_error(exc) from exc

        if not memory_plan.fits_budget:
            raise IllmError(
                ErrorCode.RESOURCE_EXHAUSTED,
                "MemoryPlan required_bytes exceeds memory_budget_bytes",
                {
                    "required_bytes": memory_plan.required_bytes,
                    "memory_budget_bytes": memory_plan.memory_budget_bytes,
                    "memory_plan_digest": memory_plan.digest,
                },
            )

        if require_cuda:
            assert total_vram_bytes is not None
            required_floor = max(source.minimum_gpu_memory_bytes, memory_plan.required_bytes)
            if total_vram_bytes < required_floor:
                raise IllmError(
                    ErrorCode.RESOURCE_EXHAUSTED,
                    "CUDA total VRAM is below required memory floor",
                    {
                        "total_vram_bytes": total_vram_bytes,
                        "minimum_gpu_memory_bytes": source.minimum_gpu_memory_bytes,
                        "required_bytes": memory_plan.required_bytes,
                    },
                )

        checks.append({
            "name": "memory_plan",
            "status": "pass",
            "fits_budget": memory_plan.fits_budget,
            "required_bytes": memory_plan.required_bytes,
            "memory_budget_bytes": memory_plan.memory_budget_bytes,
            "memory_plan_digest": memory_plan.digest,
        })

        resolved_device = str(loaded.reference.canonical_weight("model.embed_tokens.weight").device)
        return {
            "schema_version": 1,
            "status": "pass",
            "require": require,
            "python_version": platform.python_version(),
            "illm_version": illm.__version__,
            "torch_version": str(torch.__version__),
            "cuda_available": cuda_available,
            "device": resolved_device,
            "gpu_name": gpu_name,
            "compute_capability": compute_capability,
            "total_vram_bytes": total_vram_bytes,
            "model_spec_id": loaded.spec.spec_id,
            "weights_digest": str(loaded.weight_manifest["weights_digest"]),
            "memory_plan_digest": memory_plan.digest,
            "checks": checks,
            "evidence_kind": "measured",
        }
    finally:
        del loaded
        if require_cuda and cuda_available:
            torch.cuda.empty_cache()
