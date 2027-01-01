"""V1.0 EngineConfigV1 schema, validation, plain-path checks, and v0.8 config migration."""

from __future__ import annotations

import json
import math
import os
import re
import stat
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, NoReturn

from illm.canonical import sha256_json
from illm.domain.errors import ErrorCode, IllmError
from illm.scheduler.continuous import (
    SUPPORTED_DECODE_RESERVATION_POLICIES,
    SUPPORTED_PREFIX_EVICTION_POLICIES,
    SUPPORTED_PREFIX_INDEX_MODES,
    SUPPORTED_PREFIX_TIEBREAK_POLICIES,
    SUPPORTED_PREFILL_MODES,
)
from illm.scheduler.preemption import SUPPORTED_PREEMPTION_MODES

__all__ = [
    "ALLOWED_ENGINE_CONFIG_FIELDS",
    "ALLOWED_OPTIMIZATION_FIELDS",
    "DEFAULT_MAX_BODY_BYTES",
    "DEFAULT_MAX_CONNECTIONS",
    "DEFAULT_MEMORY_BUDGET_BYTES",
    "ENGINE_CONFIG_SCHEMA_VERSION",
    "EngineConfigV1",
    "IMPLEMENTED_M7_BRANCHES",
    "M7B_CANDIDATE_MODES",
    "OptimizationConfigV1",
    "VALID_M7_BRANCHES",
    "assert_plain_c_path",
    "load_engine_config",
    "migrate_v08_config",
    "parse_json_in_yaml",
    "resolve_v1_1_release_outcome",
    "validate_engine_config",
]

ENGINE_CONFIG_SCHEMA_VERSION = 1
DEFAULT_MEMORY_BUDGET_BYTES = 6 * 1024**3
DEFAULT_MAX_BODY_BYTES = 1048576
DEFAULT_MAX_CONNECTIONS = 64

VALID_M7_BRANCHES: frozenset[str] = frozenset({"m7a", "m7b", "m7c", "m7d"})
IMPLEMENTED_M7_BRANCHES: frozenset[str] = frozenset({"m7b"})
M7B_CANDIDATE_MODES: tuple[str, ...] = ("compile_only", "compiler_cudagraph", "manual_cudagraph")
ALLOWED_OPTIMIZATION_FIELDS: frozenset[str] = frozenset({
    "selected_branch",
    "candidate_enabled",
    "candidate_id",
    "candidate_mode",
    "branch_config",
    "experimental_repro",
})

_DISALLOWED_DRIVE_RE = re.compile(r"^(?:\\\\\?\\)?[Dd]:(?:[/\\]|$)")
_DISALLOWED_WSL_MOUNT_RE = re.compile(r"^/mnt/[Dd](?:/|$)")
_DEVICE_RE = re.compile(r"^(?:cpu|cuda(?::[0-9]+)?)$")
_TOPOLOGY_FIELDS = ("world_size", "tp_degree", "dp_degree", "num_gpus", "num_workers")

ALLOWED_ENGINE_CONFIG_FIELDS: frozenset[str] = frozenset({
    "schema_version",
    "model",
    "model_alias",
    "device",
    "executor_mode",
    "kv_mode",
    "batching_mode",
    "max_context_tokens",
    "memory_budget_bytes",
    "world_size",
    "tp_degree",
    "dp_degree",
    "num_gpus",
    "num_workers",
    "max_active_sequences",
    "max_queued_requests",
    "max_queued_tokens",
    "max_step_tokens",
    "max_prefill_tokens_per_step",
    "low_watermark_requests",
    "high_watermark_requests",
    "low_watermark_tokens",
    "high_watermark_tokens",
    "page_size_tokens",
    "max_kv_pages",
    "prefill_mode",
    "chunk_size_tokens",
    "decode_reservation_policy",
    "preemption_mode",
    "max_preemptions_per_request",
    "min_residency_steps",
    "decode_protection",
    "aging_threshold_steps",
    "prefix_index_mode",
    "prefix_cache_eviction",
    "prefix_cache_max_pages",
    "prefix_tiebreak",
    "prefix_namespace",
    "capture_profile",
    "capture_path",
    "input_capture_mode",
    "max_body_bytes",
    "max_prompt_tokens",
    "max_output_tokens",
    "max_connections",
    "default_deadline_s",
    "admission_wait_s",
    "optimization",
})

_OUT_OF_SCOPE_V11_KEYS: frozenset[str] = frozenset({
    "world_size",
    "tp_degree",
    "dp_degree",
    "pp_degree",
    "num_gpus",
    "num_workers",
    "tensor_parallel",
    "tensor_parallel_size",
    "pipeline_parallel",
    "pipeline_parallel_size",
    "data_parallel",
    "data_parallel_size",
    "distributed",
    "nccl",
    "grammar",
    "grammar_spec",
    "dfa",
    "response_format",
    "json_schema",
    "regex",
    "guided_decoding",
    "draft_model",
    "speculative",
    "speculative_spec",
    "accept_residual",
    "num_speculative_tokens",
})

_CROSS_BRANCH_KEYS: dict[str, frozenset[str]] = {
    "m7a": frozenset({"input_rows", "persistent_input", "row_count", "dirty_mask"}),
    "m7b": frozenset({"token_buckets", "compile_backend", "compile_options", "max_compile_events", "max_fallback_events", "max_error_rate", "bucket_miss_limit"}),
    "m7c": frozenset({"overlap", "overlap_tickets", "pipeline_depth", "delayed_resolve"}),
    "m7d": frozenset({"attention_backend", "triton_kernel", "custom_op"}),
}

_V08_WORKLOAD_WRAPPER_FIELDS: frozenset[str] = frozenset({
    "schema_version",
    "workload_id",
    "description",
    "default_model",
    "engine",
    "requests",
})

_MULTI_GPU_OR_UNSUPPORTED_V08_FIELDS: frozenset[str] = frozenset({
    "pp_degree",
    "tensor_parallel",
    "tensor_parallel_size",
    "pipeline_parallel",
    "pipeline_parallel_size",
    "data_parallel",
    "data_parallel_size",
    "distributed",
    "nccl",
    "use_cuda_graph",
    "cuda_graph",
    "torch_compile",
    "compile_mode",
})


def _allowed_ci_roots() -> tuple[Path, ...]:
    if os.environ.get("GITHUB_ACTIONS") != "true":
        return ()
    roots: list[Path] = []
    for env_name in ("GITHUB_WORKSPACE", "RUNNER_TEMP"):
        raw = os.environ.get(env_name)
        if raw and _DISALLOWED_DRIVE_RE.match(raw):
            try:
                roots.append(Path(raw).resolve())
            except OSError:
                continue
    return tuple(roots)


def _is_allowed_ci_path(raw_text: str) -> bool:
    posix_text = raw_text.replace("\\", "/")
    if raw_text.startswith("\\\\?\\") or _DISALLOWED_WSL_MOUNT_RE.match(posix_text):
        return False
    roots = _allowed_ci_roots()
    if not roots:
        return False
    try:
        resolved = Path(raw_text).resolve()
    except OSError:
        return False
    for root in roots:
        try:
            resolved.relative_to(root)
            return True
        except ValueError:
            continue
    return False


def _check_disallowed_drive(raw_text: str, *, label: str) -> None:
    if _is_allowed_ci_path(raw_text):
        return
    posix_text = raw_text.replace("\\", "/")
    if (
        _DISALLOWED_DRIVE_RE.match(raw_text)
        or _DISALLOWED_WSL_MOUNT_RE.match(posix_text)
        or Path(raw_text).drive.upper() == "D:"
    ):
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            f"{label} must remain on C: / native Linux storage (D: and /mnt/d are forbidden)",
            {"label": label, "path": raw_text},
        )


def assert_plain_c_path(path: Path | str, *, label: str = "path", must_exist: bool = False) -> Path:
    """Validate that a path does not reference D:/mnt/d and traverses no symlinks or reparse points."""
    raw_str = os.fspath(path)
    if not isinstance(raw_str, str) or not raw_str or "\x00" in raw_str:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, f"{label} must be a non-empty plain path")
    _check_disallowed_drive(raw_str, label=label)
    absolute = Path(os.path.abspath(raw_str))
    _check_disallowed_drive(str(absolute), label=label)
    for candidate in (absolute, *absolute.parents):
        try:
            info = candidate.lstat()
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                f"{label} is unreadable",
                {"label": label, "path": str(candidate)},
            ) from exc
        if stat.S_ISLNK(info.st_mode) or (int(getattr(info, "st_file_attributes", 0)) & 0x400):
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                f"{label} cannot traverse a symlink or reparse point",
                {"label": label, "path": str(candidate)},
            )
    resolved = absolute.resolve()
    _check_disallowed_drive(str(resolved), label=label)
    if must_exist and not resolved.is_file():
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            f"{label} does not exist or is not a regular file",
            {"label": label, "path": str(resolved)},
        )
    return resolved


def parse_json_in_yaml(text: str, *, source: str = "config") -> dict[str, Any]:
    """Parse canonical JSON-in-YAML strictly rejecting duplicate keys and NaN/Infinity."""

    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in pairs:
            if key in out:
                raise IllmError(
                    ErrorCode.INVALID_ARGUMENT,
                    f"duplicate key {key!r} in {source}",
                    {"source": source, "key": key},
                )
            out[key] = value
        return out

    def reject_constant(constant: str) -> NoReturn:
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            f"non-finite JSON constant {constant!r} in {source}",
            {"source": source, "constant": constant},
        )

    try:
        parsed = json.loads(
            text,
            object_pairs_hook=unique_object,
            parse_constant=reject_constant,
        )
    except IllmError:
        raise
    except (ValueError, TypeError) as exc:
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            f"malformed JSON-in-YAML in {source}: {exc}",
            {"source": source},
        ) from exc
    if not isinstance(parsed, dict):
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            f"{source} must decode to a JSON object",
            {"source": source},
        )
    return parsed


def _require_nonempty_str(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value or not value.strip():
        raise IllmError(ErrorCode.INVALID_ARGUMENT, f"{field} must be a non-empty string", {"field": field})
    return value


def _require_int(value: Any, field: str, *, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            f"{field} must be an integer >= {minimum}",
            {"field": field, "value": value},
        )
    return value


def _require_optional_int(value: Any, field: str, *, minimum: int) -> int | None:
    if value is None:
        return None
    return _require_int(value, field, minimum=minimum)


def _require_bool(value: Any, field: str) -> bool:
    if type(value) is not bool:
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            f"{field} must be a boolean",
            {"field": field, "value": value},
        )
    return value


def _require_finite_float(value: Any, field: str, *, minimum: float, exclusive_min: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            f"{field} must be a finite number",
            {"field": field, "value": value},
        )
    result = float(value)
    if not math.isfinite(result):
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            f"{field} must be finite",
            {"field": field, "value": value},
        )
    if exclusive_min:
        if result <= minimum:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                f"{field} must be > {minimum}",
                {"field": field, "value": value},
            )
    elif result < minimum:
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            f"{field} must be >= {minimum}",
            {"field": field, "value": value},
        )
    return result


@dataclass(frozen=True, slots=True)
class OptimizationConfigV1:
    """Additive v1.1 optimization block bound to 0..1 Profile Gate branch."""

    selected_branch: str | None = None
    candidate_enabled: bool = False
    candidate_id: str | None = None
    candidate_mode: str | None = None
    branch_config: dict[str, Any] | None = None
    experimental_repro: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize to canonical JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class EngineConfigV1:
    """Frozen schema-v1 configuration for single-GPU single-worker iLLM."""

    schema_version: int = ENGINE_CONFIG_SCHEMA_VERSION
    model: str = "configs/models/v0_2.yaml"
    model_alias: str = "illm-v1"
    device: str = "cpu"
    executor_mode: str = "eager"
    kv_mode: str = "paged"
    batching_mode: str = "continuous_sync"
    max_context_tokens: int = 512
    memory_budget_bytes: int = DEFAULT_MEMORY_BUDGET_BYTES
    world_size: int = 1
    tp_degree: int = 1
    dp_degree: int = 1
    num_gpus: int = 1
    num_workers: int = 1
    max_active_sequences: int = 4
    max_queued_requests: int = 0
    max_queued_tokens: int = 0
    max_step_tokens: int | None = None
    max_prefill_tokens_per_step: int | None = None
    low_watermark_requests: int = 0
    high_watermark_requests: int = 0
    low_watermark_tokens: int = 0
    high_watermark_tokens: int = 0
    page_size_tokens: int | None = 16
    max_kv_pages: int | None = None
    prefill_mode: str = "full"
    chunk_size_tokens: int | None = None
    decode_reservation_policy: str = "one_token_per_eligible_decode_v1"
    preemption_mode: str = "disabled"
    max_preemptions_per_request: int = 2
    min_residency_steps: int = 2
    decode_protection: bool = True
    aging_threshold_steps: int = 4
    prefix_index_mode: str = "none"
    prefix_cache_eviction: str = "lru_leaf_v1"
    prefix_cache_max_pages: int | None = None
    prefix_tiebreak: str = "off"
    prefix_namespace: str = "engine-local-default"
    capture_profile: str = "metrics"
    capture_path: str | None = None
    input_capture_mode: str = "metadata_only"
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES
    max_prompt_tokens: int = 511
    max_output_tokens: int = 512
    max_connections: int = DEFAULT_MAX_CONNECTIONS
    default_deadline_s: float | None = None
    admission_wait_s: float = 0.0
    optimization: OptimizationConfigV1 | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to canonical JSON-compatible dictionary."""
        data = asdict(self)
        if self.optimization is None:
            data.pop("optimization", None)
        return data

    @property
    def digest(self) -> str:
        """Canonical SHA-256 digest of the EngineConfigV1 object."""
        return sha256_json(self.to_dict())

    def engine_kwargs(self) -> dict[str, Any]:
        """Return keyword arguments suitable for initializing ``illm.engine.streaming.Engine``."""
        kwargs: dict[str, Any] = {
            "model": self.model,
            "device": self.device,
            "kv_mode": self.kv_mode,
            "max_context_tokens": self.max_context_tokens,
            "memory_budget_bytes": self.memory_budget_bytes,
            "max_active_sequences": self.max_active_sequences,
            "max_queued_requests": self.max_queued_requests,
            "max_queued_tokens": self.max_queued_tokens,
            "max_step_tokens": self.max_step_tokens,
            "max_prefill_tokens_per_step": self.max_prefill_tokens_per_step,
            "batching_mode": self.batching_mode,
            "low_watermark_requests": self.low_watermark_requests,
            "high_watermark_requests": self.high_watermark_requests,
            "low_watermark_tokens": self.low_watermark_tokens,
            "high_watermark_tokens": self.high_watermark_tokens,
            "decode_protection": self.decode_protection,
            "aging_threshold_steps": self.aging_threshold_steps,
            "page_size_tokens": self.page_size_tokens,
            "max_kv_pages": self.max_kv_pages,
            "preemption_mode": self.preemption_mode,
            "max_preemptions_per_request": self.max_preemptions_per_request,
            "min_residency_steps": self.min_residency_steps,
            "prefill_mode": self.prefill_mode,
            "chunk_size_tokens": self.chunk_size_tokens,
            "decode_reservation_policy": self.decode_reservation_policy,
            "prefix_index_mode": self.prefix_index_mode,
            "prefix_cache_eviction": self.prefix_cache_eviction,
            "prefix_cache_max_pages": self.prefix_cache_max_pages,
            "prefix_tiebreak": self.prefix_tiebreak,
            "prefix_namespace": self.prefix_namespace,
            "capture_profile": self.capture_profile,
            "capture_path": Path(self.capture_path) if self.capture_path is not None else None,
            "input_capture_mode": self.input_capture_mode,
        }
        # M2 hook: emit executor_mode and optimization only when optimization is configured,
        # keeping all v1.0 Engine(**cfg.engine_kwargs()) callers 100% backward compatible.
        if self.optimization is not None:
            kwargs["executor_mode"] = self.executor_mode
            kwargs["optimization"] = self.optimization
        return kwargs


def _check_no_out_of_scope_keys(value: Any, *, path: str) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            key_str = str(key)
            if key_str in _OUT_OF_SCOPE_V11_KEYS:
                raise IllmError(
                    ErrorCode.UNSUPPORTED,
                    f"out-of-scope v1.2/v1.3/multi-GPU key {key_str!r} is forbidden in v1.1.0 at {path}",
                    {"field": f"{path}.{key_str}"},
                )
            _check_no_out_of_scope_keys(item, path=f"{path}.{key_str}")
    elif isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            _check_no_out_of_scope_keys(item, path=f"{path}[{idx}]")


def _validate_optimization_block(
    raw_opt: Any,
    *,
    executor_mode: str,
    release_outcome: str | None,
) -> OptimizationConfigV1 | None:
    if raw_opt is None:
        return None
    if not isinstance(raw_opt, Mapping):
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            "optimization block must be a mapping",
            {"field": "optimization"},
        )
    _check_no_out_of_scope_keys(raw_opt, path="optimization")
    unknown_opt = sorted(set(raw_opt.keys()) - ALLOWED_OPTIMIZATION_FIELDS)
    if unknown_opt:
        raise IllmError(
            ErrorCode.UNSUPPORTED_SCHEMA,
            f"unknown optimization config fields: {unknown_opt}",
            {"unknown_fields": unknown_opt},
        )

    raw_branch = raw_opt.get("selected_branch")
    selected_branch: str | None
    if raw_branch is None:
        selected_branch = None
    elif not isinstance(raw_branch, str):
        raise IllmError(
            ErrorCode.UNSUPPORTED,
            f"optimization.selected_branch must be null or a single M7 branch string, got {raw_branch!r}",
            {"field": "optimization.selected_branch", "value": raw_branch},
        )
    else:
        if any(sep in raw_branch for sep in (",", "|", ";", "+", " ")):
            raise IllmError(
                ErrorCode.UNSUPPORTED,
                f"optimization.selected_branch must select 0..1 branch only, got {raw_branch!r}",
                {"field": "optimization.selected_branch", "value": raw_branch},
            )
        if raw_branch not in VALID_M7_BRANCHES:
            raise IllmError(
                ErrorCode.UNSUPPORTED,
                f"unsupported optimization.selected_branch {raw_branch!r}",
                {"field": "optimization.selected_branch", "value": raw_branch},
            )
        selected_branch = raw_branch

    candidate_enabled = _require_bool(raw_opt.get("candidate_enabled", False), "optimization.candidate_enabled")
    experimental_repro = _require_bool(raw_opt.get("experimental_repro", False), "optimization.experimental_repro")

    raw_candidate_id = raw_opt.get("candidate_id")
    candidate_id: str | None = None
    if raw_candidate_id is not None:
        candidate_id = _require_nonempty_str(raw_candidate_id, "optimization.candidate_id")

    raw_candidate_mode = raw_opt.get("candidate_mode")
    candidate_mode: str | None = None
    if raw_candidate_mode is not None:
        candidate_mode = _require_nonempty_str(raw_candidate_mode, "optimization.candidate_mode")

    raw_branch_config = raw_opt.get("branch_config")
    branch_config: dict[str, Any] | None = None
    if raw_branch_config is not None:
        if not isinstance(raw_branch_config, Mapping):
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "optimization.branch_config must be a mapping or null",
                {"field": "optimization.branch_config"},
            )
        branch_config = dict(raw_branch_config)
        _check_no_out_of_scope_keys(branch_config, path="optimization.branch_config")

    if selected_branch is None:
        if candidate_enabled or candidate_id is not None or candidate_mode is not None or branch_config is not None:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "candidate settings (candidate_enabled/candidate_id/candidate_mode/branch_config) are forbidden when selected_branch is null",
                {"field": "optimization.selected_branch"},
            )
        if executor_mode != "eager":
            raise IllmError(
                ErrorCode.UNSUPPORTED,
                f"executor_mode={executor_mode!r} is forbidden when selected_branch is null",
                {"field": "executor_mode", "value": executor_mode},
            )
        return OptimizationConfigV1(
            selected_branch=None,
            candidate_enabled=False,
            candidate_id=None,
            candidate_mode=None,
            branch_config=None,
            experimental_repro=experimental_repro,
        )

    if branch_config is not None:
        for other_branch, other_keys in _CROSS_BRANCH_KEYS.items():
            if other_branch == selected_branch:
                continue
            colliding = sorted(set(branch_config.keys()) & other_keys)
            if colliding:
                raise IllmError(
                    ErrorCode.UNSUPPORTED,
                    f"cross-branch keys {colliding} for {other_branch!r} are forbidden under selected_branch={selected_branch!r}",
                    {"field": "optimization.branch_config", "colliding_keys": colliding},
                )
        for branch_key in VALID_M7_BRANCHES:
            if branch_key != selected_branch and branch_key in branch_config:
                raise IllmError(
                    ErrorCode.UNSUPPORTED,
                    f"multi-branch configuration {branch_key!r} is forbidden under selected_branch={selected_branch!r}",
                    {"field": "optimization.branch_config", "branch": branch_key},
                )

    if selected_branch not in IMPLEMENTED_M7_BRANCHES:
        if candidate_enabled or candidate_mode is not None or executor_mode != "eager":
            raise IllmError(
                ErrorCode.UNSUPPORTED,
                f"only Profile Gate selected branch 'm7b' is implemented in v1.1.0; {selected_branch!r} is not implemented",
                {"field": "optimization.selected_branch", "value": selected_branch},
            )
        return OptimizationConfigV1(
            selected_branch=selected_branch,
            candidate_enabled=False,
            candidate_id=candidate_id,
            candidate_mode=None,
            branch_config=branch_config,
            experimental_repro=experimental_repro,
        )

    # selected_branch == "m7b"
    if candidate_mode is not None and candidate_mode not in M7B_CANDIDATE_MODES:
        raise IllmError(
            ErrorCode.UNSUPPORTED,
            f"unsupported m7b candidate_mode {candidate_mode!r}; expected one of {M7B_CANDIDATE_MODES}",
            {"field": "optimization.candidate_mode", "value": candidate_mode},
        )

    if release_outcome == "NoCandidate" and candidate_enabled:
        raise IllmError(
            ErrorCode.UNSUPPORTED,
            "NoCandidate release forbids candidate_enabled=true",
            {"field": "optimization.candidate_enabled"},
        )
    if release_outcome == "No-go" and candidate_enabled and not experimental_repro:
        raise IllmError(
            ErrorCode.UNSUPPORTED,
            "No-go release forbids candidate_enabled=true unless optimization.experimental_repro=true",
            {"field": "optimization.experimental_repro"},
        )

    if candidate_enabled:
        if candidate_id is None:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "optimization.candidate_id is required when candidate_enabled=true",
                {"field": "optimization.candidate_id"},
            )
        if candidate_mode is None:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "optimization.candidate_mode is required when candidate_enabled=true for m7b",
                {"field": "optimization.candidate_mode"},
            )
        if executor_mode != candidate_mode:
            raise IllmError(
                ErrorCode.UNSUPPORTED,
                f"executor_mode ({executor_mode!r}) must match optimization.candidate_mode ({candidate_mode!r}) when candidate_enabled=true",
                {"executor_mode": executor_mode, "candidate_mode": candidate_mode},
            )
    else:
        if executor_mode != "eager":
            raise IllmError(
                ErrorCode.UNSUPPORTED,
                f"executor_mode={executor_mode!r} requires optimization.candidate_enabled=true",
                {"field": "executor_mode", "value": executor_mode},
            )

    if branch_config is not None:
        if "token_buckets" in branch_config:
            buckets = branch_config["token_buckets"]
            if (
                not isinstance(buckets, list)
                or not (1 <= len(buckets) <= 8)
                or any(type(b) is not int or b < 1 for b in buckets)
                or buckets != sorted(set(buckets))
            ):
                raise IllmError(
                    ErrorCode.INVALID_ARGUMENT,
                    "m7b branch_config.token_buckets must be 1..8 strictly increasing positive integers",
                    {"field": "optimization.branch_config.token_buckets"},
                )
        if "compile_backend" in branch_config:
            backend = branch_config["compile_backend"]
            if backend not in {"inductor", "aot_eager"}:
                raise IllmError(
                    ErrorCode.UNSUPPORTED,
                    f"unsupported m7b compile_backend {backend!r}",
                    {"field": "optimization.branch_config.compile_backend", "value": backend},
                )
        if "candidate_workspace_bytes" in branch_config:
            _require_int(branch_config["candidate_workspace_bytes"], "optimization.branch_config.candidate_workspace_bytes", minimum=0)

    return OptimizationConfigV1(
        selected_branch=selected_branch,
        candidate_enabled=candidate_enabled,
        candidate_id=candidate_id,
        candidate_mode=candidate_mode,
        branch_config=branch_config,
        experimental_repro=experimental_repro,
    )


def validate_engine_config(
    raw: Mapping[str, Any],
    *,
    release_outcome: str | None = None,
) -> EngineConfigV1:
    """Validate raw mapping against EngineConfigV1 schema v1 (fail-closed)."""
    if not isinstance(raw, Mapping):
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "engine config must be a mapping")
    if release_outcome is not None and release_outcome not in {"NoCandidate", "Adopt", "No-go"}:
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            f"unsupported release_outcome {release_outcome!r}",
            {"release_outcome": release_outcome},
        )

    unknown = sorted(set(raw.keys()) - ALLOWED_ENGINE_CONFIG_FIELDS)
    if unknown:
        raise IllmError(
            ErrorCode.UNSUPPORTED_SCHEMA,
            f"unknown engine config fields: {unknown}",
            {"unknown_fields": unknown},
        )

    if "schema_version" not in raw:
        raise IllmError(
            ErrorCode.UNSUPPORTED_SCHEMA,
            "engine config missing required schema_version",
            {"field": "schema_version"},
        )
    schema_version = raw["schema_version"]
    if type(schema_version) is not int or schema_version != ENGINE_CONFIG_SCHEMA_VERSION:
        raise IllmError(
            ErrorCode.UNSUPPORTED_SCHEMA,
            f"unsupported engine config schema_version: {schema_version!r}",
            {"field": "schema_version", "value": schema_version},
        )

    for topo_field in _TOPOLOGY_FIELDS:
        if topo_field in raw:
            topo_val = raw[topo_field]
            if type(topo_val) is not int or topo_val != 1:
                raise IllmError(
                    ErrorCode.UNSUPPORTED,
                    f"v1.1.0 supports single-GPU single-worker topology only ({topo_field}={topo_val!r} != 1)",
                    {"field": topo_field, "value": topo_val},
                )

    executor_mode = raw.get("executor_mode", "eager")
    if not isinstance(executor_mode, str):
        raise IllmError(
            ErrorCode.UNSUPPORTED,
            f"executor_mode must be a string, got {executor_mode!r}",
            {"field": "executor_mode", "value": executor_mode},
        )

    optimization = _validate_optimization_block(
        raw.get("optimization"),
        executor_mode=executor_mode,
        release_outcome=release_outcome,
    )
    if optimization is None and executor_mode != "eager":
        raise IllmError(
            ErrorCode.UNSUPPORTED,
            f"v1.1.0 supports executor_mode='eager' only without optimization block, got {executor_mode!r}",
            {"field": "executor_mode", "value": executor_mode},
        )

    if "model" not in raw:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "engine config missing required 'model' field", {"field": "model"})
    model = _require_nonempty_str(raw["model"], "model")
    if not model.startswith("fixture:"):
        assert_plain_c_path(model, label="model", must_exist=False)

    model_alias = _require_nonempty_str(raw.get("model_alias", "illm-v1"), "model_alias")

    device = raw.get("device", "cpu")
    if not isinstance(device, str) or _DEVICE_RE.fullmatch(device) is None:
        raise IllmError(
            ErrorCode.UNSUPPORTED,
            f"unsupported device {device!r}; expected cpu, cuda, or cuda:<index>",
            {"field": "device", "value": device},
        )

    kv_mode = raw.get("kv_mode", "paged")
    if not isinstance(kv_mode, str) or kv_mode not in {"paged", "contiguous", "none"}:
        raise IllmError(
            ErrorCode.UNSUPPORTED,
            f"unsupported kv_mode {kv_mode!r}",
            {"field": "kv_mode", "value": kv_mode},
        )

    batching_mode = raw.get("batching_mode", "continuous_sync")
    if not isinstance(batching_mode, str) or batching_mode not in {"continuous_sync", "single_request"}:
        raise IllmError(
            ErrorCode.UNSUPPORTED,
            f"unsupported batching_mode {batching_mode!r}",
            {"field": "batching_mode", "value": batching_mode},
        )

    max_context_tokens = _require_int(raw.get("max_context_tokens", 512), "max_context_tokens", minimum=1)
    memory_budget_bytes = _require_int(
        raw.get("memory_budget_bytes", DEFAULT_MEMORY_BUDGET_BYTES),
        "memory_budget_bytes",
        minimum=1,
    )

    default_max_active = 1 if batching_mode == "single_request" else 4
    max_active_sequences = _require_int(
        raw.get("max_active_sequences", default_max_active),
        "max_active_sequences",
        minimum=1,
    )
    if batching_mode == "single_request" and max_active_sequences > 1:
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            "batching_mode='single_request' requires max_active_sequences == 1",
            {"field": "max_active_sequences", "value": max_active_sequences},
        )

    max_queued_requests = _require_int(raw.get("max_queued_requests", 0), "max_queued_requests", minimum=0)
    max_queued_tokens = _require_int(raw.get("max_queued_tokens", 0), "max_queued_tokens", minimum=0)
    max_step_tokens = _require_optional_int(raw.get("max_step_tokens"), "max_step_tokens", minimum=1)
    max_prefill_tokens_per_step = _require_optional_int(
        raw.get("max_prefill_tokens_per_step"),
        "max_prefill_tokens_per_step",
        minimum=1,
    )
    if (
        max_step_tokens is not None
        and max_prefill_tokens_per_step is not None
        and max_prefill_tokens_per_step > max_step_tokens
    ):
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            "max_prefill_tokens_per_step cannot exceed max_step_tokens",
            {"max_prefill_tokens_per_step": max_prefill_tokens_per_step, "max_step_tokens": max_step_tokens},
        )

    low_watermark_requests = _require_int(raw.get("low_watermark_requests", 0), "low_watermark_requests", minimum=0)
    high_watermark_requests = _require_int(raw.get("high_watermark_requests", 0), "high_watermark_requests", minimum=0)
    low_watermark_tokens = _require_int(raw.get("low_watermark_tokens", 0), "low_watermark_tokens", minimum=0)
    high_watermark_tokens = _require_int(raw.get("high_watermark_tokens", 0), "high_watermark_tokens", minimum=0)
    if not (0 <= low_watermark_requests <= high_watermark_requests <= max_queued_requests):
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            "request watermarks must satisfy 0 <= low_watermark_requests <= high_watermark_requests <= max_queued_requests",
        )
    if not (0 <= low_watermark_tokens <= high_watermark_tokens <= max_queued_tokens):
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            "token watermarks must satisfy 0 <= low_watermark_tokens <= high_watermark_tokens <= max_queued_tokens",
        )

    default_page_size: int | None = 16 if kv_mode == "paged" else None
    page_size_tokens = _require_optional_int(
        raw.get("page_size_tokens", default_page_size),
        "page_size_tokens",
        minimum=1,
    )
    max_kv_pages = _require_optional_int(raw.get("max_kv_pages"), "max_kv_pages", minimum=1)
    if kv_mode != "paged" and (page_size_tokens is not None or max_kv_pages is not None):
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            "page_size_tokens and max_kv_pages require kv_mode='paged'",
        )

    prefill_mode = raw.get("prefill_mode", "full")
    if not isinstance(prefill_mode, str) or prefill_mode not in SUPPORTED_PREFILL_MODES:
        raise IllmError(
            ErrorCode.UNSUPPORTED,
            f"unsupported prefill_mode {prefill_mode!r}",
            {"field": "prefill_mode", "value": prefill_mode},
        )
    chunk_size_tokens = _require_optional_int(raw.get("chunk_size_tokens"), "chunk_size_tokens", minimum=1)
    if (
        chunk_size_tokens is not None
        and max_prefill_tokens_per_step is not None
        and chunk_size_tokens > max_prefill_tokens_per_step
    ):
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            "chunk_size_tokens cannot exceed max_prefill_tokens_per_step",
        )

    decode_reservation_policy = raw.get("decode_reservation_policy", "one_token_per_eligible_decode_v1")
    if (
        not isinstance(decode_reservation_policy, str)
        or decode_reservation_policy not in SUPPORTED_DECODE_RESERVATION_POLICIES
    ):
        raise IllmError(
            ErrorCode.UNSUPPORTED,
            f"unsupported decode_reservation_policy {decode_reservation_policy!r}",
            {"field": "decode_reservation_policy", "value": decode_reservation_policy},
        )

    preemption_mode = raw.get("preemption_mode", "disabled")
    if not isinstance(preemption_mode, str) or preemption_mode not in SUPPORTED_PREEMPTION_MODES:
        raise IllmError(
            ErrorCode.UNSUPPORTED,
            f"unsupported preemption_mode {preemption_mode!r}",
            {"field": "preemption_mode", "value": preemption_mode},
        )
    max_preemptions_per_request = _require_int(
        raw.get("max_preemptions_per_request", 2),
        "max_preemptions_per_request",
        minimum=0,
    )
    min_residency_steps = _require_int(raw.get("min_residency_steps", 2), "min_residency_steps", minimum=0)
    decode_protection = _require_bool(raw.get("decode_protection", True), "decode_protection")
    aging_threshold_steps = _require_int(raw.get("aging_threshold_steps", 4), "aging_threshold_steps", minimum=1)

    prefix_index_mode = raw.get("prefix_index_mode", "none")
    if not isinstance(prefix_index_mode, str) or prefix_index_mode not in SUPPORTED_PREFIX_INDEX_MODES:
        raise IllmError(
            ErrorCode.UNSUPPORTED,
            f"unsupported prefix_index_mode {prefix_index_mode!r}",
            {"field": "prefix_index_mode", "value": prefix_index_mode},
        )
    prefix_cache_eviction = raw.get("prefix_cache_eviction", "lru_leaf_v1")
    if not isinstance(prefix_cache_eviction, str) or prefix_cache_eviction not in SUPPORTED_PREFIX_EVICTION_POLICIES:
        raise IllmError(
            ErrorCode.UNSUPPORTED,
            f"unsupported prefix_cache_eviction {prefix_cache_eviction!r}",
            {"field": "prefix_cache_eviction", "value": prefix_cache_eviction},
        )
    prefix_cache_max_pages = _require_optional_int(
        raw.get("prefix_cache_max_pages"),
        "prefix_cache_max_pages",
        minimum=1,
    )
    default_tiebreak = "prefix_tiebreak_v1" if prefix_index_mode == "radix" else "off"
    prefix_tiebreak = raw.get("prefix_tiebreak", default_tiebreak)
    if not isinstance(prefix_tiebreak, str) or prefix_tiebreak not in SUPPORTED_PREFIX_TIEBREAK_POLICIES:
        raise IllmError(
            ErrorCode.UNSUPPORTED,
            f"unsupported prefix_tiebreak {prefix_tiebreak!r}",
            {"field": "prefix_tiebreak", "value": prefix_tiebreak},
        )
    prefix_namespace = _require_nonempty_str(raw.get("prefix_namespace", "engine-local-default"), "prefix_namespace")

    if batching_mode == "continuous_sync" and kv_mode == "none":
        raise IllmError(ErrorCode.UNSUPPORTED, "continuous_sync batching requires kv_mode='contiguous' or 'paged'")
    if preemption_mode == "recompute" and kv_mode != "paged":
        raise IllmError(ErrorCode.UNSUPPORTED, "preemption_mode='recompute' requires kv_mode='paged'")
    if prefill_mode == "chunked" and (kv_mode != "paged" or batching_mode != "continuous_sync"):
        raise IllmError(ErrorCode.UNSUPPORTED, "prefill_mode='chunked' requires kv_mode='paged' and continuous_sync")
    if prefix_index_mode == "radix" and (kv_mode != "paged" or batching_mode != "continuous_sync"):
        raise IllmError(ErrorCode.UNSUPPORTED, "prefix_index_mode='radix' requires kv_mode='paged' and continuous_sync")

    capture_profile = raw.get("capture_profile", "metrics")
    if not isinstance(capture_profile, str) or capture_profile not in {"off", "metrics", "engine-r1"}:
        raise IllmError(
            ErrorCode.UNSUPPORTED,
            f"unsupported capture_profile {capture_profile!r}; expected off, metrics, or engine-r1",
            {"field": "capture_profile", "value": capture_profile},
        )
    if capture_profile == "engine-r1" and (kv_mode != "paged" or batching_mode != "continuous_sync"):
        raise IllmError(ErrorCode.UNSUPPORTED, "capture_profile='engine-r1' requires kv_mode='paged' and continuous_sync")

    raw_capture_path = raw.get("capture_path")
    capture_path: str | None = None
    if raw_capture_path is not None:
        capture_path = _require_nonempty_str(raw_capture_path, "capture_path")
        assert_plain_c_path(capture_path, label="capture_path", must_exist=False)

    input_capture_mode = raw.get("input_capture_mode", "metadata_only")
    if not isinstance(input_capture_mode, str) or input_capture_mode not in {"metadata_only", "equality_only"}:
        raise IllmError(
            ErrorCode.UNSUPPORTED,
            f"unsupported input_capture_mode {input_capture_mode!r}",
            {"field": "input_capture_mode", "value": input_capture_mode},
        )

    max_body_bytes = _require_int(raw.get("max_body_bytes", DEFAULT_MAX_BODY_BYTES), "max_body_bytes", minimum=1024)
    default_prompt_max = max(1, max_context_tokens - 1)
    max_prompt_tokens = _require_int(raw.get("max_prompt_tokens", default_prompt_max), "max_prompt_tokens", minimum=1)
    max_output_tokens = _require_int(raw.get("max_output_tokens", max_context_tokens), "max_output_tokens", minimum=1)
    if max_prompt_tokens > max_context_tokens:
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            "max_prompt_tokens cannot exceed max_context_tokens",
            {"max_prompt_tokens": max_prompt_tokens, "max_context_tokens": max_context_tokens},
        )
    if max_output_tokens > max_context_tokens:
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            "max_output_tokens cannot exceed max_context_tokens",
            {"max_output_tokens": max_output_tokens, "max_context_tokens": max_context_tokens},
        )

    max_connections = _require_int(raw.get("max_connections", DEFAULT_MAX_CONNECTIONS), "max_connections", minimum=1)
    raw_deadline = raw.get("default_deadline_s")
    default_deadline_s: float | None = None
    if raw_deadline is not None:
        default_deadline_s = _require_finite_float(raw_deadline, "default_deadline_s", minimum=0.0, exclusive_min=True)
    admission_wait_s = _require_finite_float(raw.get("admission_wait_s", 0.0), "admission_wait_s", minimum=0.0)

    return EngineConfigV1(
        schema_version=ENGINE_CONFIG_SCHEMA_VERSION,
        model=model,
        model_alias=model_alias,
        device=device,
        executor_mode=executor_mode,
        kv_mode=kv_mode,
        batching_mode=batching_mode,
        max_context_tokens=max_context_tokens,
        memory_budget_bytes=memory_budget_bytes,
        world_size=1,
        tp_degree=1,
        dp_degree=1,
        num_gpus=1,
        num_workers=1,
        max_active_sequences=max_active_sequences,
        max_queued_requests=max_queued_requests,
        max_queued_tokens=max_queued_tokens,
        max_step_tokens=max_step_tokens,
        max_prefill_tokens_per_step=max_prefill_tokens_per_step,
        low_watermark_requests=low_watermark_requests,
        high_watermark_requests=high_watermark_requests,
        low_watermark_tokens=low_watermark_tokens,
        high_watermark_tokens=high_watermark_tokens,
        page_size_tokens=page_size_tokens,
        max_kv_pages=max_kv_pages,
        prefill_mode=prefill_mode,
        chunk_size_tokens=chunk_size_tokens,
        decode_reservation_policy=decode_reservation_policy,
        preemption_mode=preemption_mode,
        max_preemptions_per_request=max_preemptions_per_request,
        min_residency_steps=min_residency_steps,
        decode_protection=decode_protection,
        aging_threshold_steps=aging_threshold_steps,
        prefix_index_mode=prefix_index_mode,
        prefix_cache_eviction=prefix_cache_eviction,
        prefix_cache_max_pages=prefix_cache_max_pages,
        prefix_tiebreak=prefix_tiebreak,
        prefix_namespace=prefix_namespace,
        capture_profile=capture_profile,
        capture_path=capture_path,
        input_capture_mode=input_capture_mode,
        max_body_bytes=max_body_bytes,
        max_prompt_tokens=max_prompt_tokens,
        max_output_tokens=max_output_tokens,
        max_connections=max_connections,
        default_deadline_s=default_deadline_s,
        admission_wait_s=admission_wait_s,
        optimization=optimization,
    )


def resolve_v1_1_release_outcome(project_root: Path | None = None) -> str | None:
    """Return sealed v1.1.0 release outcome ('NoCandidate' | 'Adopt' | 'No-go') if present, else None."""
    candidate_roots: list[Path] = []
    if project_root is not None:
        candidate_roots.append(assert_plain_c_path(project_root, label="project_root", must_exist=False))
    else:
        cwd = Path.cwd().resolve()
        candidate_roots.append(cwd)
        repo_root = Path(__file__).resolve().parents[2]
        if repo_root != cwd:
            candidate_roots.append(repo_root)
    for root in candidate_roots:
        release_dir = root / "release" / "v1.1.0"
        outcome_path = release_dir / "optimization-outcome.json"
        if outcome_path.is_file():
            parsed = parse_json_in_yaml(outcome_path.read_text(encoding="utf-8"), source=str(outcome_path))
            val = parsed.get("outcome")
            if val in {"NoCandidate", "Adopt", "No-go"}:
                return str(val)
        manifest_path = release_dir / "manifest.json"
        if manifest_path.is_file():
            parsed = parse_json_in_yaml(manifest_path.read_text(encoding="utf-8"), source=str(manifest_path))
            val = parsed.get("performance_outcome")
            if val in {"NoCandidate", "Adopt", "No-go"}:
                return str(val)
    return None


def load_engine_config(path: Path, *, release_outcome: str | None = None) -> EngineConfigV1:
    """Load and validate an EngineConfigV1 canonical JSON-in-YAML file."""
    plain = assert_plain_c_path(path, label="config_path", must_exist=True)
    try:
        text = plain.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            f"unable to read engine config file: {plain}",
        ) from exc
    parsed = parse_json_in_yaml(text, source=str(plain))
    return validate_engine_config(parsed, release_outcome=release_outcome)


def migrate_v08_config(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Migrate a standalone v0.8 config or workload JSON dict to EngineConfigV1 dict.

    Rejects unknown or multi-GPU/non-eager semantic fields fail-closed with
    ``ErrorCode.UNSUPPORTED_SCHEMA``.
    """
    if not isinstance(raw, Mapping):
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "v0.8 config must be a mapping")

    working: dict[str, Any]
    if "engine" in raw:
        unknown_wrapper = sorted(set(raw.keys()) - _V08_WORKLOAD_WRAPPER_FIELDS)
        if unknown_wrapper:
            raise IllmError(
                ErrorCode.UNSUPPORTED_SCHEMA,
                f"unknown v0.8 workload wrapper fields: {unknown_wrapper}",
                {"unknown_fields": unknown_wrapper},
            )
        wrapper_schema = raw.get("schema_version")
        if wrapper_schema is not None and (type(wrapper_schema) is not int or wrapper_schema not in {0, 1}):
            raise IllmError(
                ErrorCode.UNSUPPORTED_SCHEMA,
                f"unsupported v0.8 workload schema_version: {wrapper_schema!r}",
                {"field": "schema_version", "value": wrapper_schema},
            )
        engine_raw = raw["engine"]
        if not isinstance(engine_raw, Mapping):
            raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "v0.8 workload 'engine' section must be a mapping")
        working = dict(engine_raw)
        if "model" not in working:
            default_model = raw.get("default_model")
            working["model"] = default_model if default_model is not None else "fixture:tiny-decoder"
    else:
        working = dict(raw)
        if "schema_version" in working:
            v08_schema = working["schema_version"]
            if type(v08_schema) is not int or v08_schema not in {0, 1}:
                raise IllmError(
                    ErrorCode.UNSUPPORTED_SCHEMA,
                    f"unsupported v0.8 config schema_version: {v08_schema!r}",
                    {"field": "schema_version", "value": v08_schema},
                )
        working.setdefault("model", "fixture:tiny-decoder")

    # Reject multi-GPU/non-eager/unknown semantic keys before validation with UNSUPPORTED_SCHEMA.
    for forbidden_key in sorted(_MULTI_GPU_OR_UNSUPPORTED_V08_FIELDS & set(working.keys())):
        raise IllmError(
            ErrorCode.UNSUPPORTED_SCHEMA,
            f"v0.8 config contains unsupported multi-GPU/compiler field {forbidden_key!r}",
            {"field": forbidden_key, "value": working[forbidden_key]},
        )

    for topo_field in _TOPOLOGY_FIELDS:
        if topo_field in working:
            topo_val = working[topo_field]
            if type(topo_val) is not int or topo_val != 1:
                raise IllmError(
                    ErrorCode.UNSUPPORTED_SCHEMA,
                    f"v0.8 config topology {topo_field}={topo_val!r} cannot be migrated to v1.0 single-GPU",
                    {"field": topo_field, "value": topo_val},
                )

    if "executor_mode" in working and working["executor_mode"] != "eager":
        raise IllmError(
            ErrorCode.UNSUPPORTED_SCHEMA,
            f"v0.8 config executor_mode={working['executor_mode']!r} cannot be migrated to v1.0 eager-only",
            {"field": "executor_mode", "value": working["executor_mode"]},
        )

    if "enable_prefix_cache" in working:
        enable_pc = working.pop("enable_prefix_cache")
        if type(enable_pc) is not bool:
            raise IllmError(
                ErrorCode.UNSUPPORTED_SCHEMA,
                "enable_prefix_cache must be a boolean",
                {"field": "enable_prefix_cache", "value": enable_pc},
            )
        mapped_mode = "radix" if enable_pc else "none"
        if "prefix_index_mode" in working and working["prefix_index_mode"] != mapped_mode:
            raise IllmError(
                ErrorCode.UNSUPPORTED_SCHEMA,
                "conflicting enable_prefix_cache and prefix_index_mode in v0.8 config",
            )
        working.setdefault("prefix_index_mode", mapped_mode)

    if working.get("prefix_tiebreak") == "on":
        working["prefix_tiebreak"] = "prefix_tiebreak_v1"

    if working.get("capture_profile") == "request-r0":
        raise IllmError(
            ErrorCode.UNSUPPORTED_SCHEMA,
            "v0.8 capture_profile='request-r0' is not supported in EngineConfigV1",
            {"field": "capture_profile", "value": "request-r0"},
        )

    allowed_after_v08_map = ALLOWED_ENGINE_CONFIG_FIELDS
    unknown = sorted(set(working.keys()) - allowed_after_v08_map)
    if unknown:
        raise IllmError(
            ErrorCode.UNSUPPORTED_SCHEMA,
            f"v0.8 config contains unknown or non-equivalent fields: {unknown}",
            {"unknown_fields": unknown},
        )

    working["schema_version"] = ENGINE_CONFIG_SCHEMA_VERSION
    working["executor_mode"] = "eager"
    working["world_size"] = 1
    working["tp_degree"] = 1
    working["dp_degree"] = 1
    working["num_gpus"] = 1
    working["num_workers"] = 1

    try:
        validated = validate_engine_config(working)
    except IllmError as exc:
        if exc.code == ErrorCode.UNSUPPORTED:
            raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, exc.message, exc.details) from exc
        raise
    return validated.to_dict()
