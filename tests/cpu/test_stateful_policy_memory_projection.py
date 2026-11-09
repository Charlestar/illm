"""Static projections use the small sealed Qwen metadata as real inputs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from illm.canonical import canonical_json_bytes, sha256_bytes, sha256_json
from illm.stateful_policy_gate_contract import CANDIDATE_POLICY_DIGESTS
from illm.stateful_policy_memory_projection import project_policy_memory


_ROOT = Path(__file__).resolve().parents[2]
_SEALED = (
    _ROOT / "release/v0.1.0/qualification/profiles/real-model-single-gpu-v1/evidence"
    / "7ec8f1bdfe38f6f5b1777ab348ce04ec04a770d5faa2e692a17f4986ea7d5f5c/validation"
)
_B_REQUIRED = 4_170_486_272
_C_REQUIRED = 4_177_406_976
_AUTHORITIES = {
    "bf16": (
        "v0_2.yaml", "model-0",
        "843e02f1f1ac9ecb8f71ffeaaef93b541f94240cf7365ec6d84fb63a4fd28efb",
        "23d4d984906b4767c22a0d49c237a26a057e587701404cd0a426472b71828523",
    ),
    "fp16": (
        "v0_2_fp16.yaml", "model-1",
        "d4d2f42adfe3fa2e871ac47a0af1e82c8f9b6a89bb741e6323e83faa09f70d2e",
        "f87c3914ec990e5e70cec4b225f2dd709ece2e2aa60364eccbe8639dcf70bca2",
    ),
}


def _inputs(dtype: str) -> tuple[Path, Path, str, str]:
    filename, model, spec_pin, weight_pin = _AUTHORITIES[dtype]
    return _ROOT / "configs/models" / filename, _SEALED / model, spec_pin, weight_pin


@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
def test_sealed_qwen_authorities_project_identical_bytes_for_both_dtypes(dtype: str) -> None:
    profile, metadata, spec_pin, weight_pin = _inputs(dtype)
    result = project_policy_memory(profile, metadata, expected_spec_sha256=spec_pin,
                                   expected_weight_manifest_sha256=weight_pin, memory_budget_bytes=6 * 1024**3)
    assert result["scope"] == "static-memory-projection-only"
    assert result["gpu_authorized"] is False
    assert result["runtime_dtype"] == dtype
    assert result["policy_digest"] == dict(CANDIDATE_POLICY_DIGESTS)[dtype]
    assert result["capacity_tokens"] == 512
    assert result["memory_budget_bytes"] == 6 * 1024**3
    assert result["projection_digest"] == sha256_json({
        key: value for key, value in result.items() if key != "projection_digest"
    })

    spec = json.loads((metadata / "model-spec.json").read_bytes())
    weights = json.loads((metadata / "weight-load-manifest.json").read_bytes())
    projections = result["projections"]
    assert [projection["kv_mode"] for projection in projections] == ["none", "contiguous"]
    for projection, kv_bytes, headroom, required in zip(
        projections, (0, 6_291_456), (379_135_232, 379_764_480), (_B_REQUIRED, _C_REQUIRED), strict=True,
    ):
        base = projection["base_plan"]
        assert base["model_spec_id"] == spec["spec_id"]
        assert base["weight_manifest_digest"] == weights["manifest_digest"]
        assert base["weights_digest"] == weights["weights_digest"]
        assert base["runtime_dtype"] == dtype
        assert base["device"] == "cuda:0"
        assert base["kv_mode"] == projection["kv_mode"]
        assert base["capacity_tokens"] == 512
        assert base["weights_bytes"] == 988_065_536
        assert base["kv_bytes"] == kv_bytes
        assert base["activation_bytes"] == 354_418_688
        assert base["workspace_bytes"] == 117_440_512
        assert base["io_bytes"] == 320_897_024
        assert base["telemetry_bytes"] == 33_554_432
        assert "execution_binding" not in base and "execution_binding" not in projection
        assert projection["sidecar_bytes"] == 1_976_131_072
        assert projection["prefix_scratch_bytes"] == 843_776
        assert projection["headroom_bytes"] == headroom
        assert projection["required_bytes"] == required
        assert projection["fits_configured_budget"] is True


@pytest.mark.parametrize(("budget", "fits"), [
    (_B_REQUIRED - 1, [False, False]), (_B_REQUIRED, [True, False]),
    (_C_REQUIRED - 1, [True, False]), (_C_REQUIRED, [True, True]),
])
def test_configured_budget_is_compared_at_exact_byte_boundaries(budget: int, fits: list[bool]) -> None:
    profile, metadata, spec_pin, weight_pin = _inputs("bf16")
    result = project_policy_memory(profile, metadata, expected_spec_sha256=spec_pin,
                                   expected_weight_manifest_sha256=weight_pin, memory_budget_bytes=budget)
    projections = result["projections"]
    assert result["memory_budget_bytes"] == budget
    assert [projection["required_bytes"] for projection in projections] == [_B_REQUIRED, _C_REQUIRED]
    assert [projection["fits_configured_budget"] for projection in projections] == fits


@pytest.mark.parametrize(("profile_dtype", "metadata_dtype"), [("bf16", "fp16"), ("fp16", "bf16")])
def test_pinned_metadata_cannot_be_swapped_across_dtypes(profile_dtype: str, metadata_dtype: str) -> None:
    profile, _, _, _ = _inputs(profile_dtype)
    _, metadata, spec_pin, weight_pin = _inputs(metadata_dtype)
    with pytest.raises(ValueError):
        project_policy_memory(profile, metadata, expected_spec_sha256=spec_pin,
                              expected_weight_manifest_sha256=weight_pin, memory_budget_bytes=_C_REQUIRED)


@pytest.mark.parametrize("pin", ["spec", "manifest"])
def test_rejects_wrong_exact_metadata_byte_pin(pin: str) -> None:
    profile, metadata, spec_pin, weight_pin = _inputs("bf16")
    with pytest.raises(ValueError):
        project_policy_memory(profile, metadata, expected_spec_sha256="0" * 64 if pin == "spec" else spec_pin,
                              expected_weight_manifest_sha256="0" * 64 if pin == "manifest" else weight_pin,
                              memory_budget_bytes=_C_REQUIRED)


def test_refuses_reformatted_profile_even_if_semantics_are_unchanged(tmp_path: Path) -> None:
    profile, metadata, spec_pin, weight_pin = _inputs("bf16")
    alternative = tmp_path / profile.name
    alternative.write_bytes(profile.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        project_policy_memory(alternative, metadata, expected_spec_sha256=spec_pin,
                              expected_weight_manifest_sha256=weight_pin, memory_budget_bytes=_C_REQUIRED)


@pytest.mark.parametrize("mutation", ["storage-size", "untied-alias", "duplicated-storage"])
def test_refuses_false_weight_facts_even_with_new_manifest_and_byte_digests(tmp_path: Path, mutation: str) -> None:
    profile, metadata, spec_pin, _ = _inputs("bf16")
    (tmp_path / "model-spec.json").write_bytes((metadata / "model-spec.json").read_bytes())
    manifest = json.loads((metadata / "weight-load-manifest.json").read_bytes())
    tied = manifest["storages"][0]
    assert tied["parameter_aliases"] == ["model.embed_tokens.weight", "lm_head.weight"]
    if mutation == "storage-size":
        tied["final_storage_bytes"] += 2
    elif mutation == "untied-alias":
        tied["parameter_aliases"] = [tied["canonical_name"]]
        tied["tied_weight_group"] = None
    else:
        copied = {**tied, "canonical_name": "lm_head.weight", "parameter_aliases": ["lm_head.weight"],
                  "tied_weight_group": None}
        manifest["storages"].insert(0, copied)
        manifest["canonical_storage_count"] += 1
        manifest["parameter_count"] += copied["final_storage_bytes"] // 2
        manifest["weights_digest"] = sha256_json([
            {"name": item["canonical_name"], "shape": item["shape"], "source_dtype": item["source_dtype"],
             "checksum": item["checksum"]} for item in manifest["storages"]
        ])
    manifest["manifest_digest"] = sha256_json({key: value for key, value in manifest.items() if key != "manifest_digest"})
    raw = canonical_json_bytes(manifest) + b"\n"
    (tmp_path / "weight-load-manifest.json").write_bytes(raw)
    with pytest.raises(ValueError):
        project_policy_memory(profile, tmp_path, expected_spec_sha256=spec_pin,
                              expected_weight_manifest_sha256=sha256_bytes(raw), memory_budget_bytes=_C_REQUIRED)


@pytest.mark.parametrize("invalid", [0, -1, True])
def test_memory_budget_requires_a_positive_exact_integer(invalid: int) -> None:
    profile, metadata, spec_pin, weight_pin = _inputs("bf16")
    with pytest.raises(ValueError):
        project_policy_memory(profile, metadata, expected_spec_sha256=spec_pin,
                              expected_weight_manifest_sha256=weight_pin, memory_budget_bytes=invalid)
