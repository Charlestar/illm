"""Tensor-free V0.2 DTOs; V0.1 contracts remain at their original import path."""

from __future__ import annotations

import re
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, TypeAlias

from illm.domain.errors import ErrorCode, IllmError
from illm.sampling import SamplingSpec
from illm.numerical_policy import NumericalExecutionPolicyV1
from illm.policy_binding import ExecutionBindingV1


@dataclass(frozen=True, slots=True)
class GenerationRequest:
    model_spec_id: str
    max_new_tokens: int
    sampling: SamplingSpec
    prompt: str | None = None
    input_token_ids: tuple[int, ...] | None = None
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    add_bos: bool | None = None
    capture: Path | None = None
    telemetry: str = "metrics"
    prefix_namespace: str | None = None
    prefix_namespace_salt: str | None = None
    input_template_digest: str | None = None

    def __post_init__(self) -> None:
        def invalid(message: str) -> None:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, message)

        if not isinstance(self.model_spec_id, str) or re.fullmatch(r"[0-9a-f]{64}", self.model_spec_id) is None:
            invalid("model_spec_id must identify the exact loaded model")
        if type(self.max_new_tokens) is not int or self.max_new_tokens < 1:
            invalid("max_new_tokens must be a positive integer")
        if not isinstance(self.sampling, SamplingSpec):
            invalid("sampling must be a canonical SamplingSpec")
        if (self.prompt is None) == (self.input_token_ids is None):
            invalid("provide exactly one of prompt and input_token_ids")
        if self.prompt is not None and not isinstance(self.prompt, str):
            invalid("prompt must be text")
        if self.input_token_ids is not None and (
            not isinstance(self.input_token_ids, tuple)
            or any(type(token) is not int or token < 0 for token in self.input_token_ids)
        ):
            invalid("input_token_ids must be an immutable tuple of nonnegative integers")
        if not isinstance(self.request_id, str) or re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", self.request_id) is None:
            invalid("request_id must be a nonempty opaque safe ASCII identifier")
        if self.add_bos is not None and type(self.add_bos) is not bool:
            invalid("add_bos must be bool or None")
        if self.capture is not None and not isinstance(self.capture, Path):
            invalid("capture must be a Path")
        if not isinstance(self.telemetry, str) or self.telemetry not in {"off", "metrics", "request", "ops"}:
            invalid("telemetry must be off, metrics, request or ops")
        if self.prefix_namespace is not None and (
            not isinstance(self.prefix_namespace, str)
            or re.fullmatch(r"[A-Za-z0-9_.:/-]{1,128}", self.prefix_namespace) is None
        ):
            invalid("prefix_namespace must be a nonempty opaque safe ASCII identifier or None")
        if self.prefix_namespace_salt is not None and (
            not isinstance(self.prefix_namespace_salt, str)
            or re.fullmatch(r"[A-Za-z0-9_.:/-]{1,128}", self.prefix_namespace_salt) is None
        ):
            invalid("prefix_namespace_salt must be a nonempty opaque safe ASCII identifier or None")
        if self.input_template_digest is not None and (
            not isinstance(self.input_template_digest, str)
            or re.fullmatch(r"[0-9a-f]{64}", self.input_template_digest) is None
        ):
            invalid("input_template_digest must be a 64-hex sha256 digest or None")


@dataclass(frozen=True, slots=True)
class GenerationResult:
    request_id: str
    input_token_ids: tuple[int, ...]
    output_token_ids: tuple[int, ...]
    text: str
    outcome: str
    finish_reason: str | None
    error_code: str | None
    actual_seed: int
    model_spec_id: str
    sampling_spec_digest: str
    kv_mode: str
    next_output_position: int
    rng_draws_consumed: int
    committed_draw_addresses: tuple[tuple[int, int, int], ...]
    query_tokens_per_step: tuple[int, ...]
    kv_valid_tokens_per_step: tuple[int, ...]
    resource_status: dict[str, int]
    timings: dict[str, Any]
    capture_manifest_digest: str | None
    capture_error: str | None
    event_count: int
    numerical_policy: NumericalExecutionPolicyV1 | None = None
    execution_binding: ExecutionBindingV1 | None = None
    memory_plan_digest: str | None = None
    execution_path: str | None = None
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """User-facing result may contain text/IDs; canonical capture never does."""
        value = asdict(self)
        value.pop("numerical_policy")
        value.pop("execution_binding")
        value.pop("memory_plan_digest")
        if value["execution_path"] is None:
            value.pop("execution_path")
        if value["fallback_reason"] is None:
            value.pop("fallback_reason")
        for name in ("input_token_ids", "output_token_ids", "query_tokens_per_step", "kv_valid_tokens_per_step"):
            value[name] = list(value[name])
        value["committed_draw_addresses"] = [list(address) for address in self.committed_draw_addresses]
        if self.numerical_policy is None:
            return {"schema_version": 2, **value}
        if self.execution_binding is None or self.memory_plan_digest is None:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "policy result requires source/environment/MemoryPlan binding")
        return {"schema_version": 3, **value, "numerical_policy": self.numerical_policy.to_dict(),
                "numerical_policy_digest": self.numerical_policy.digest,
                "execution_binding": self.execution_binding.to_dict(),
                "execution_binding_digest": self.execution_binding.digest,
                "memory_plan_digest": self.memory_plan_digest}


@dataclass(frozen=True, slots=True)
class MetadataChunk:
    request_id: str
    model_spec_id: str
    sampling_spec_digest: str
    memory_plan_digest: str
    input_tokens: int
    kv_mode: str
    accepted_ns: int
    numerical_policy: NumericalExecutionPolicyV1 | None = None
    execution_binding: ExecutionBindingV1 | None = None
    prefix_index_mode: str | None = None
    opaque_namespace: str | None = None
    matched_prefix_tokens: int | None = None
    reused_prefix_tokens: int | None = None
    forced_recompute_tokens: int | None = None
    locally_computed_prompt_tokens: int | None = None
    execution_path: str | None = None
    fallback_reason: str | None = None
    kind: str = field(default="metadata", init=False)

    def __post_init__(self) -> None:
        if self.execution_path is not None and self.execution_path not in {"reference", "candidate", "fallback"}:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "MetadataChunk execution_path must be reference, candidate, fallback, or None",
            )
        if self.fallback_reason is not None and not isinstance(self.fallback_reason, str):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "MetadataChunk fallback_reason must be str or None")
        if self.prefix_index_mode is not None and (
            not isinstance(self.prefix_index_mode, str) or self.prefix_index_mode not in {"none", "radix"}
        ):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "MetadataChunk prefix_index_mode must be none, radix, or None")
        if self.opaque_namespace is not None and (
            not isinstance(self.opaque_namespace, str) or not self.opaque_namespace
        ):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "MetadataChunk opaque_namespace must be nonempty or None")
        for name in (
            "matched_prefix_tokens",
            "reused_prefix_tokens",
            "forced_recompute_tokens",
            "locally_computed_prompt_tokens",
        ):
            val = getattr(self, name)
            if val is not None and (type(val) is not int or val < 0):
                raise IllmError(ErrorCode.INVALID_ARGUMENT, f"MetadataChunk {name} must be nonnegative or None")
        if self.reused_prefix_tokens is not None and self.reused_prefix_tokens > self.input_tokens:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "MetadataChunk reused_prefix_tokens cannot exceed input_tokens",
            )

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value.pop("numerical_policy")
        value.pop("execution_binding")
        for key in (
            "prefix_index_mode",
            "opaque_namespace",
            "matched_prefix_tokens",
            "reused_prefix_tokens",
            "forced_recompute_tokens",
            "locally_computed_prompt_tokens",
            "execution_path",
            "fallback_reason",
        ):
            if value[key] is None:
                value.pop(key)
        if self.numerical_policy is not None:
            if self.execution_binding is None:
                raise IllmError(ErrorCode.INVALID_ARGUMENT, "policy metadata requires execution binding")
            value.update(schema_version=3, numerical_policy=self.numerical_policy.to_dict(),
                         numerical_policy_digest=self.numerical_policy.digest,
                         execution_binding=self.execution_binding.to_dict(),
                         execution_binding_digest=self.execution_binding.digest)
        return value


@dataclass(frozen=True, slots=True)
class TokenChunk:
    request_id: str
    output_index: int
    token_id: int
    text_delta: str
    server_ready_ns: int
    kv_valid_token_count: int
    committed_output_count: int
    kind: str = field(default="token", init=False)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class TerminalChunk:
    request_id: str
    outcome: str
    finish_reason: str | None
    error_code: str | None
    final_text_delta: str
    server_ready_ns: int
    result: GenerationResult
    kind: str = field(default="terminal", init=False)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "request_id": self.request_id, "outcome": self.outcome,
                "finish_reason": self.finish_reason, "error_code": self.error_code,
                "final_text_delta": self.final_text_delta, "server_ready_ns": self.server_ready_ns,
                "result": self.result.to_dict()}


@dataclass(frozen=True, slots=True)
class CancelResult:
    request_id: str
    cancellation_id: str
    outcome: str | None
    terminal_ready: bool
    won: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


StreamChunk: TypeAlias = MetadataChunk | TokenChunk | TerminalChunk
