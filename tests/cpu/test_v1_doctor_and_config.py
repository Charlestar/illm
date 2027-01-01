"""Unit and integration tests for V1.0 EngineConfigV1, config migration, and illm doctor."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import illm
from illm.config import (
    ENGINE_CONFIG_SCHEMA_VERSION,
    EngineConfigV1,
    load_engine_config,
    migrate_v08_config,
    parse_json_in_yaml,
    validate_engine_config,
)
from illm.doctor import run_doctor
from illm.domain.errors import ErrorCode, IllmError
from illm.model.loader import resolve_model

ROOT = Path(__file__).resolve().parents[2]


def test_parse_json_in_yaml_rejects_duplicates_and_nonfinite() -> None:
    with pytest.raises(IllmError) as dup_exc:
        parse_json_in_yaml('{"a": 1, "a": 2}', source="dup.yaml")
    assert dup_exc.value.code is ErrorCode.INVALID_ARGUMENT
    assert "duplicate" in dup_exc.value.message

    for bad in ('{"x": NaN}', '{"x": Infinity}', '{"x": -Infinity}'):
        with pytest.raises(IllmError) as const_exc:
            parse_json_in_yaml(bad, source="bad.yaml")
        assert const_exc.value.code is ErrorCode.INVALID_ARGUMENT

    with pytest.raises(IllmError):
        parse_json_in_yaml("[1, 2, 3]", source="list.yaml")


def test_example_single_gpu_yaml_loads_and_matches_contract() -> None:
    cfg_path = ROOT / "examples" / "v1.0" / "single-gpu.yaml"
    cfg = load_engine_config(cfg_path)
    assert isinstance(cfg, EngineConfigV1)
    assert cfg.schema_version == ENGINE_CONFIG_SCHEMA_VERSION == 1
    assert cfg.model == "configs/models/v0_2.yaml"
    assert cfg.model_alias == "illm-v1"
    assert cfg.device == "cuda:0"
    assert cfg.executor_mode == "eager"
    assert (cfg.world_size, cfg.tp_degree, cfg.dp_degree, cfg.num_gpus, cfg.num_workers) == (1, 1, 1, 1, 1)
    assert cfg.kv_mode == "paged"
    assert cfg.batching_mode == "continuous_sync"
    assert cfg.prefill_mode == "chunked"
    assert cfg.chunk_size_tokens == 32
    assert cfg.page_size_tokens == 16
    assert cfg.max_kv_pages == 128
    assert cfg.max_context_tokens == 512
    assert cfg.memory_budget_bytes == 6442450944
    assert cfg.max_active_sequences == 4
    assert cfg.max_queued_requests == 16
    assert cfg.max_queued_tokens == 2048
    assert cfg.high_watermark_requests == 12
    assert cfg.low_watermark_requests == 6
    assert cfg.high_watermark_tokens == 1536
    assert cfg.low_watermark_tokens == 768
    assert cfg.preemption_mode == "recompute"
    assert cfg.prefix_index_mode == "radix"
    assert cfg.prefix_cache_eviction == "lru_leaf_v1"
    assert cfg.prefix_cache_max_pages == 64
    assert cfg.prefix_tiebreak == "prefix_tiebreak_v1"
    assert cfg.capture_path is None
    assert len(cfg.digest) == 64
    kwargs = cfg.engine_kwargs()
    assert kwargs["model"] == "configs/models/v0_2.yaml"
    assert kwargs["capture_path"] is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("world_size", 2),
        ("tp_degree", 2),
        ("dp_degree", 2),
        ("num_gpus", 4),
        ("num_workers", 2),
        ("world_size", 0),
        ("tp_degree", True),
        ("executor_mode", "compile"),
        ("executor_mode", "cuda_graph"),
        ("executor_mode", "graph"),
    ],
)
def test_validate_engine_config_rejects_multi_gpu_and_non_eager(field: str, value: Any) -> None:
    raw: dict[str, Any] = {
        "schema_version": 1,
        "model": "fixture:tiny-decoder",
        "device": "cpu",
        field: value,
    }
    with pytest.raises(IllmError) as exc:
        validate_engine_config(raw)
    assert exc.value.code is ErrorCode.UNSUPPORTED


def test_validate_engine_config_rejects_unknown_fields_and_bad_schema() -> None:
    with pytest.raises(IllmError) as unknown_exc:
        validate_engine_config({
            "schema_version": 1,
            "model": "fixture:tiny-decoder",
            "unknown_future_flag": True,
        })
    assert unknown_exc.value.code is ErrorCode.UNSUPPORTED_SCHEMA

    for bad_schema in (0, 2, "1", True):
        with pytest.raises(IllmError) as schema_exc:
            validate_engine_config({
                "schema_version": bad_schema,
                "model": "fixture:tiny-decoder",
            })
        assert schema_exc.value.code is ErrorCode.UNSUPPORTED_SCHEMA


@pytest.mark.parametrize(
    "forbidden_path",
    [
        "D:/models/v0_2.yaml",
        "D:\\models\\v0_2.yaml",
        "/mnt/d/models/v0_2.yaml",
    ],
)
def test_validate_engine_config_rejects_d_drive_paths(forbidden_path: str) -> None:
    with pytest.raises(IllmError) as model_exc:
        validate_engine_config({
            "schema_version": 1,
            "model": forbidden_path,
        })
    assert model_exc.value.code is ErrorCode.INVALID_ARGUMENT

    with pytest.raises(IllmError) as cap_exc:
        validate_engine_config({
            "schema_version": 1,
            "model": "fixture:tiny-decoder",
            "capture_path": forbidden_path,
        })
    assert cap_exc.value.code is ErrorCode.INVALID_ARGUMENT


def test_load_engine_config_rejects_symlink_and_invalid_watermarks(tmp_path: Path) -> None:
    bad_wm = tmp_path / "bad_wm.yaml"
    bad_wm.write_text(
        json.dumps({
            "schema_version": 1,
            "model": "fixture:tiny-decoder",
            "max_queued_requests": 8,
            "high_watermark_requests": 4,
            "low_watermark_requests": 5,
        }),
        encoding="utf-8",
    )
    with pytest.raises(IllmError) as wm_exc:
        load_engine_config(bad_wm)
    assert wm_exc.value.code is ErrorCode.INVALID_ARGUMENT

    real_cfg = tmp_path / "real.yaml"
    real_cfg.write_text(
        json.dumps({"schema_version": 1, "model": "fixture:tiny-decoder"}),
        encoding="utf-8",
    )
    link_cfg = tmp_path / "link.yaml"
    try:
        link_cfg.symlink_to(real_cfg)
    except OSError:
        pytest.skip("host does not permit creating symbolic links")
    with pytest.raises(IllmError) as link_exc:
        load_engine_config(link_cfg)
    assert link_exc.value.code is ErrorCode.INVALID_ARGUMENT


@pytest.mark.parametrize(
    "fixture_name",
    [
        "v08-replay-demo.json",
        "v07-shared-prefix-demo.json",
        "v06-mixed-prefill-demo.json",
    ],
)
def test_migrate_v08_config_migrates_workload_fixtures(fixture_name: str) -> None:
    raw = json.loads((ROOT / "fixtures" / "workloads" / fixture_name).read_text(encoding="utf-8"))
    migrated = migrate_v08_config(raw)
    assert migrated["schema_version"] == 1
    assert migrated["executor_mode"] == "eager"
    assert migrated["world_size"] == 1
    assert migrated["tp_degree"] == 1
    assert migrated["dp_degree"] == 1
    assert migrated["num_gpus"] == 1
    assert migrated["num_workers"] == 1
    assert migrated["model"] == "fixture:tiny-decoder"
    validated = validate_engine_config(migrated)
    assert validated.to_dict() == migrated


def test_migrate_v08_config_maps_standalone_and_rejects_unsupported() -> None:
    standalone = {
        "model": "fixture:tiny-decoder",
        "kv_mode": "paged",
        "batching_mode": "continuous_sync",
        "enable_prefix_cache": True,
        "prefix_tiebreak": "on",
    }
    migrated = migrate_v08_config(standalone)
    assert migrated["prefix_index_mode"] == "radix"
    assert migrated["prefix_tiebreak"] == "prefix_tiebreak_v1"

    for bad in (
        {"model": "fixture:tiny-decoder", "unknown_v08_knob": 1},
        {"model": "fixture:tiny-decoder", "tp_degree": 2},
        {"model": "fixture:tiny-decoder", "world_size": 2},
        {"model": "fixture:tiny-decoder", "pp_degree": 2},
        {"model": "fixture:tiny-decoder", "executor_mode": "compile"},
        {"model": "fixture:tiny-decoder", "capture_profile": "request-r0"},
        {"schema_version": 99, "model": "fixture:tiny-decoder"},
    ):
        with pytest.raises(IllmError) as exc:
            migrate_v08_config(bad)
        assert exc.value.code is ErrorCode.UNSUPPORTED_SCHEMA


def test_doctor_cpu_default_and_config_pass() -> None:
    report = run_doctor(project_root=ROOT)
    assert report["schema_version"] == 1
    assert report["status"] == "pass"
    assert report["require"] is None
    assert report["illm_version"] == "1.1.0"
    assert report["device"] == "cpu"
    assert report["evidence_kind"] == "measured"
    assert len(report["model_spec_id"]) == 64
    assert len(report["weights_digest"]) == 64
    assert len(report["memory_plan_digest"]) == 64
    assert any(item["name"] == "memory_plan" and item["fits_budget"] is True for item in report["checks"])


def test_doctor_rejects_cpu_fallback_and_multi_gpu_configs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cpu_cfg = tmp_path / "cpu.yaml"
    cpu_cfg.write_text(
        json.dumps({"schema_version": 1, "model": "fixture:tiny-decoder", "device": "cpu"}),
        encoding="utf-8",
    )
    with pytest.raises(IllmError) as cpu_exc:
        run_doctor(require="single-gpu", config_path=cpu_cfg, project_root=ROOT)
    assert cpu_exc.value.code is ErrorCode.UNSUPPORTED

    multi_cfg = tmp_path / "multi.yaml"
    multi_cfg.write_text(
        json.dumps({
            "schema_version": 1,
            "model": "fixture:tiny-decoder",
            "device": "cuda:0",
            "world_size": 2,
        }),
        encoding="utf-8",
    )
    with pytest.raises(IllmError) as multi_exc:
        run_doctor(require="single-gpu", config_path=multi_cfg, project_root=ROOT)
    assert multi_exc.value.code is ErrorCode.UNSUPPORTED

    monkeypatch.setenv("ILLM_MODEL_CACHE_ROOT", "/mnt/d/illm-models")
    with pytest.raises(IllmError) as d_exc:
        run_doctor(project_root=ROOT)
    assert d_exc.value.code is ErrorCode.INVALID_ARGUMENT


def test_doctor_rejects_unavailable_cuda_and_insufficient_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(IllmError) as cuda_exc:
        run_doctor(require="single-gpu", project_root=ROOT)
    assert cuda_exc.value.code is ErrorCode.UNSUPPORTED_MODEL

    tiny_budget_cfg = tmp_path / "tiny_budget.yaml"
    tiny_budget_cfg.write_text(
        json.dumps({
            "schema_version": 1,
            "model": "fixture:tiny-decoder",
            "device": "cpu",
            "kv_mode": "contiguous",
            "batching_mode": "single_request",
            "max_active_sequences": 1,
            "max_context_tokens": 64,
            "memory_budget_bytes": 1024,
        }),
        encoding="utf-8",
    )
    with pytest.raises(IllmError) as mem_exc:
        run_doctor(config_path=tiny_budget_cfg, project_root=ROOT)
    assert mem_exc.value.code is ErrorCode.RESOURCE_EXHAUSTED


def test_doctor_rejects_low_compute_capability_and_wrong_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    monkeypatch.setattr(illm, "__version__", "0.2.0.dev0")
    with pytest.raises(IllmError) as ver_exc:
        run_doctor(project_root=ROOT)
    assert ver_exc.value.code is ErrorCode.TOOLCHAIN_MISMATCH
    monkeypatch.undo()

    try:
        resolve_model("configs/models/v0_2.yaml", project_root=ROOT)
    except Exception:
        pytest.skip("real model assets unavailable for capability preflight test")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _idx=0: (7, 5))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx=0: SimpleNamespace(name="Mock Turing", total_memory=8 * 1024**3),
    )
    with pytest.raises(IllmError) as cap_exc:
        run_doctor(require="single-gpu", config_path=ROOT / "examples" / "v1.0" / "single-gpu.yaml", project_root=ROOT)
    assert cap_exc.value.code is ErrorCode.UNSUPPORTED_MODEL


def test_doctor_single_gpu_real_model_when_cuda_available() -> None:
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable in this test environment")
    try:
        resolve_model("configs/models/v0_2.yaml", project_root=ROOT)
    except Exception:
        pytest.skip("Qwen/Qwen2.5-0.5B local cache unavailable")

    report = run_doctor(
        require="single-gpu",
        config_path=ROOT / "examples" / "v1.0" / "single-gpu.yaml",
        project_root=ROOT,
    )
    assert report["schema_version"] == 1
    assert report["status"] == "pass"
    assert report["require"] == "single-gpu"
    assert report["illm_version"] == "1.1.0"
    assert report["cuda_available"] is True
    assert str(report["device"]).startswith("cuda")
    assert isinstance(report["gpu_name"], str) and report["gpu_name"]
    assert tuple(report["compute_capability"]) >= (8, 0)
    assert int(report["total_vram_bytes"]) >= 6442450944
    assert report["evidence_kind"] == "measured"
