"""Project V0.2 policy memory from locked model metadata without a tensor runtime."""

from __future__ import annotations

import argparse
import os
import re
import stat
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from illm.canonical import canonical_json_text, sha256_bytes, sha256_json
from illm.memory.plan import build_memory_plan_from_metadata
from illm.memory.policy import policy_memory_costs
from illm.model.spec import SupportedModelSpec
from illm.numerical_policy import candidate_policy
from illm.policy_cpu_numerical_contract import NumericalEvidenceError, plain_path, strict_json
from illm.reference_qualification import _fs
from illm.stateful_benchmark import REAL_PROFILE_AUTHORITIES
from illm.stateful_policy_gate_contract import PROTOCOL_SHA256


_MAX_INPUT_BYTES = 512 * 1024
_SHA256 = re.compile(r"[0-9a-f]{64}")
_PROFILE_DTYPES = {row["profile_sha256"]: row["runtime_dtype"] for row in REAL_PROFILE_AUTHORITIES.values()}
# Canonical ModelSpec and load-manifest digests from the approved V0.2 protocol.
_MODEL_AUTHORITIES = {
    "bf16": (
        "5a7536aa81d022f97f0444b8dc62db0a01ee728210b53d0dd8c01d825a8fef2d",
        "28455d81be101e09a14e715c2cd00cc0ba0d896d49d621e33e758e4412ec1788",
    ),
    "fp16": (
        "9c59b7f10476a4c1999e18c4a00bb3c39b8fcb1d26eacf85633e7856deef95e5",
        "6c03078d12caf75d2e77fc8bf3899a970886b7d45e9cd6f0f00d0601e522e8c9",
    ),
}


def _read_bounded(path: Path) -> bytes:
    source = plain_path(_fs(Path(os.path.abspath(path))))
    before = source.lstat()
    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or not 0 < before.st_size <= _MAX_INPUT_BYTES:
        raise NumericalEvidenceError(f"{source.name} must be a bounded ordinary file")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(source, flags), "rb") as stream:
        opened = os.fstat(stream.fileno())
        if not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1 or not os.path.samestat(before, opened):
            raise NumericalEvidenceError(f"{source.name} changed before reading")
        raw = stream.read(_MAX_INPUT_BYTES + 1)
    if len(raw) != before.st_size:
        raise NumericalEvidenceError(f"{source.name} size changed while reading")
    return raw


def _read_pinned_object(path: Path, expected_sha256: str) -> dict[str, Any]:
    if not isinstance(expected_sha256, str) or not _SHA256.fullmatch(expected_sha256):
        raise NumericalEvidenceError(f"{path.name} requires an exact lowercase SHA-256 pin")
    raw = _read_bounded(path)
    if sha256_bytes(raw) != expected_sha256:
        raise NumericalEvidenceError(f"{path.name} bytes differ from the pin")
    value = strict_json(raw, label=path.name)
    if not isinstance(value, dict):
        raise NumericalEvidenceError(f"{path.name} must be a JSON object")
    return value


def project_policy_memory(
    model_profile: Path,
    model_metadata: Path,
    *,
    expected_spec_sha256: str,
    expected_weight_manifest_sha256: str,
    memory_budget_bytes: int,
) -> dict[str, Any]:
    """Compute static B and C plans for an approved Qwen profile at full capacity."""
    if type(memory_budget_bytes) is not int or memory_budget_bytes < 1:
        raise NumericalEvidenceError("memory budget must be a positive integer")
    profile_raw = _read_bounded(model_profile)
    profile_sha256 = sha256_bytes(profile_raw)
    runtime_dtype = _PROFILE_DTYPES.get(profile_sha256)
    if runtime_dtype is None:
        raise NumericalEvidenceError("model profile differs from the locked V0.2 profiles")
    profile = strict_json(profile_raw, label=model_profile.name)
    capacity = profile["max_context_tokens"]
    expected_spec_id, expected_manifest_digest = _MODEL_AUTHORITIES[runtime_dtype]

    spec_fields = _read_pinned_object(model_metadata / "model-spec.json", expected_spec_sha256)
    if spec_fields.pop("spec_id", None) != expected_spec_id or sha256_json(spec_fields) != expected_spec_id:
        raise NumericalEvidenceError("model spec differs from the approved V0.2 identity")
    spec = SupportedModelSpec(**spec_fields)
    if (spec.runtime_dtype != runtime_dtype or spec.model_revision != profile["model_revision"]
            or spec.tokenizer_revision != profile["tokenizer_revision"]):
        raise NumericalEvidenceError("model spec dtype or revisions differ from the locked profile")
    manifest = _read_pinned_object(model_metadata / "weight-load-manifest.json", expected_weight_manifest_sha256)
    if manifest.get("manifest_digest") != expected_manifest_digest:
        raise NumericalEvidenceError("weight manifest differs from the approved V0.2 identity")

    policy = candidate_policy(runtime_dtype)
    projections = []
    for mode in ("none", "contiguous"):
        # The runtime keeps the same default telemetry reserve in both KV modes.
        base = build_memory_plan_from_metadata(spec, manifest, mode, capacity, memory_budget_bytes,
                                               max_context_tokens=capacity, device="cuda:0")
        costs = policy_memory_costs(base, spec, policy)
        projections.append({
            "kv_mode": mode,
            "base_plan": base.to_dict(),
            "sidecar_bytes": costs.sidecar_bytes,
            "prefix_scratch_bytes": costs.prefix_scratch_bytes,
            "headroom_bytes": costs.headroom_bytes,
            "required_bytes": costs.required_bytes,
            "fits_configured_budget": costs.required_bytes <= memory_budget_bytes,
        })

    result = {
        "scope": "static-memory-projection-only",
        "protocol_sha256": PROTOCOL_SHA256,
        "runtime_dtype": runtime_dtype,
        "policy_digest": policy.digest,
        "model_profile_sha256": profile_sha256,
        "model_spec_sha256": expected_spec_sha256,
        "weight_manifest_sha256": expected_weight_manifest_sha256,
        "capacity_tokens": capacity,
        "memory_budget_bytes": memory_budget_bytes,
        "projections": projections,
        "gpu_authorized": False,
    }
    result["projection_digest"] = sha256_json(result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_profile", type=Path)
    parser.add_argument("model_metadata", type=Path)
    parser.add_argument("--spec-sha256", required=True)
    parser.add_argument("--weight-manifest-sha256", required=True)
    parser.add_argument("--memory-budget-bytes", type=int, required=True)
    args = parser.parse_args(argv)
    try:
        result = project_policy_memory(args.model_profile, args.model_metadata, expected_spec_sha256=args.spec_sha256,
                                       expected_weight_manifest_sha256=args.weight_manifest_sha256,
                                       memory_budget_bytes=args.memory_budget_bytes)
    except (OSError, ValueError) as exc:
        print(canonical_json_text({"status": "invalid_input", "error": str(exc), "gpu_authorized": False}), file=sys.stderr)
        return 1
    print(canonical_json_text(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
