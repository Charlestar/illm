"""Pure, torch-free v1.1.0 OptimizationAdapter, CapabilityManifest, and CircuitBreaker."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from illm.config import VALID_M7_BRANCHES
from illm.domain.errors import ErrorCode, IllmError

__all__ = [
    "CapabilityManifest",
    "CircuitBreakerConfig",
    "GatedOptimizationAdapter",
    "OptimizationAdapter",
    "OptimizationDecision",
    "ReferenceOnlyAdapter",
]


@dataclass(frozen=True, slots=True)
class CapabilityManifest:
    """Frozen capability declaration for a selected optimization branch."""

    branches: tuple[str, ...]
    devices: tuple[str, ...]
    runtime_dtypes: tuple[str, ...]
    kv_modes: tuple[str, ...]
    batching_modes: tuple[str, ...]
    max_batch_size: int
    bucket_sizes: tuple[int, ...]
    supports_mixed: bool
    supports_prefix_cache: bool
    supported_group_kinds: tuple[str, ...] = ("mixed",)
    compile_backends: tuple[str, ...] = ("inductor",)

    def __post_init__(self) -> None:
        if not self.branches or any(b not in VALID_M7_BRANCHES for b in self.branches):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "CapabilityManifest branches must be non-empty valid M7 branches")
        if len(self.branches) > 1:
            raise IllmError(ErrorCode.UNSUPPORTED, "CapabilityManifest supports at most 1 branch in v1.1.0")
        if not self.devices or any(not isinstance(d, str) or not d for d in self.devices):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "CapabilityManifest devices must be non-empty")
        if not self.runtime_dtypes or any(dt not in {"fp32", "fp16", "bf16"} for dt in self.runtime_dtypes):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "CapabilityManifest runtime_dtypes invalid")
        if not self.kv_modes or any(kv not in {"none", "contiguous", "paged"} for kv in self.kv_modes):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "CapabilityManifest kv_modes invalid")
        if not self.batching_modes or any(bm not in {"single_request", "continuous_sync"} for bm in self.batching_modes):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "CapabilityManifest batching_modes invalid")
        if type(self.max_batch_size) is not int or self.max_batch_size < 1:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "CapabilityManifest max_batch_size must be >= 1")
        if (
            not self.bucket_sizes
            or len(self.bucket_sizes) > 8
            or any(type(b) is not int or b < 1 for b in self.bucket_sizes)
            or tuple(sorted(set(self.bucket_sizes))) != self.bucket_sizes
        ):
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "CapabilityManifest bucket_sizes must be 1..8 strictly increasing positive integers",
            )
        if type(self.supports_mixed) is not bool or type(self.supports_prefix_cache) is not bool:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "supports_mixed and supports_prefix_cache must be bool")
        if not self.supported_group_kinds:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "supported_group_kinds must be non-empty")
        if not self.compile_backends:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "compile_backends must be non-empty")

    def resolve_bucket(self, token_count: int) -> int | None:
        """Return smallest declared bucket >= token_count, or None on bucket miss."""
        if type(token_count) is not int or token_count < 1:
            return None
        for bucket in self.bucket_sizes:
            if token_count <= bucket:
                return bucket
        return None

    def _device_supported(self, device: str) -> bool:
        if device in self.devices:
            return True
        if device.startswith("cuda:") and "cuda" in self.devices:
            return True
        return False

    def check_support(
        self,
        *,
        branch: str,
        device: str,
        runtime_dtype: str,
        kv_mode: str,
        batching_mode: str,
        batch_size: int,
        group_kind: str,
        token_count: int,
        uses_prefix_cache: bool = False,
        compile_backend: str | None = None,
    ) -> tuple[bool, str | None]:
        """Check support strictly before any KV/RNG/graph/ticket side effects."""
        if branch not in self.branches:
            return False, f"UNSUPPORTED_CAPABILITY:branch:{branch}"
        if not self._device_supported(device):
            return False, f"UNSUPPORTED_CAPABILITY:device:{device}"
        if runtime_dtype not in self.runtime_dtypes:
            return False, f"UNSUPPORTED_CAPABILITY:runtime_dtype:{runtime_dtype}"
        if kv_mode not in self.kv_modes:
            return False, f"UNSUPPORTED_CAPABILITY:kv_mode:{kv_mode}"
        if batching_mode not in self.batching_modes:
            return False, f"UNSUPPORTED_CAPABILITY:batching_mode:{batching_mode}"
        if type(batch_size) is not int or not (1 <= batch_size <= self.max_batch_size):
            return False, f"UNSUPPORTED_CAPABILITY:batch_size:{batch_size}"
        if group_kind == "mixed" and not self.supports_mixed:
            return False, "UNSUPPORTED_CAPABILITY:mixed_group"
        if group_kind not in self.supported_group_kinds:
            return False, f"UNSUPPORTED_CAPABILITY:group_kind:{group_kind}"
        if uses_prefix_cache and not self.supports_prefix_cache:
            return False, "UNSUPPORTED_CAPABILITY:prefix_cache"
        if compile_backend is not None and compile_backend not in self.compile_backends:
            return False, f"UNSUPPORTED_CAPABILITY:compile_backend:{compile_backend}"
        if self.resolve_bucket(token_count) is None:
            return False, f"UNSUPPORTED_CAPABILITY:bucket_miss:{token_count}"
        return True, None


@dataclass(frozen=True, slots=True)
class OptimizationDecision:
    """Per-dispatch decision record emitted by an OptimizationAdapter."""

    branch: str | None
    candidate_id: str | None
    execution_path: Literal["reference", "candidate", "fallback"]
    capability_supported: bool
    fallback_reason: str | None
    conversion_cost_ns: int

    def __post_init__(self) -> None:
        if self.branch is not None and self.branch not in VALID_M7_BRANCHES:
            raise IllmError(ErrorCode.UNSUPPORTED, f"invalid OptimizationDecision branch {self.branch!r}")
        if self.execution_path not in {"reference", "candidate", "fallback"}:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, f"invalid execution_path {self.execution_path!r}")
        if type(self.capability_supported) is not bool:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "capability_supported must be bool")
        if type(self.conversion_cost_ns) is not int or self.conversion_cost_ns < 0:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "conversion_cost_ns must be nonnegative int")

    def to_dict(self) -> dict[str, Any]:
        return {
            "branch": self.branch,
            "candidate_id": self.candidate_id,
            "execution_path": self.execution_path,
            "capability_supported": self.capability_supported,
            "fallback_reason": self.fallback_reason,
            "conversion_cost_ns": self.conversion_cost_ns,
        }


@runtime_checkable
class OptimizationAdapter(Protocol):
    """Unified adapter contract decoupling Engine Core from candidate branches."""

    def evaluate_step(
        self,
        *,
        branch: str | None,
        device: str,
        runtime_dtype: str,
        kv_mode: str,
        batching_mode: str,
        batch_size: int,
        group_kind: str,
        token_count: int,
        uses_prefix_cache: bool = False,
        compile_backend: str | None = None,
    ) -> OptimizationDecision: ...

    def record_fallback(self, reason: str) -> None: ...

    def record_compile_event(self) -> None: ...

    def record_error(self, reason: str) -> None: ...

    @property
    def stats(self) -> dict[str, Any]: ...


class ReferenceOnlyAdapter:
    """Zero-dispatch adapter used when selected_branch is None or candidate is disabled."""

    def evaluate_step(
        self,
        *,
        branch: str | None,
        device: str,
        runtime_dtype: str,
        kv_mode: str,
        batching_mode: str,
        batch_size: int,
        group_kind: str,
        token_count: int,
        uses_prefix_cache: bool = False,
        compile_backend: str | None = None,
    ) -> OptimizationDecision:
        del branch, device, runtime_dtype, kv_mode, batching_mode, batch_size, group_kind
        del token_count, uses_prefix_cache, compile_backend
        return OptimizationDecision(
            branch=None,
            candidate_id=None,
            execution_path="reference",
            capability_supported=True,
            fallback_reason=None,
            conversion_cost_ns=0,
        )

    def record_fallback(self, reason: str) -> None:
        del reason

    def record_compile_event(self) -> None:
        return None

    def record_error(self, reason: str) -> None:
        del reason

    @property
    def stats(self) -> dict[str, Any]:
        return {
            "dispatch_count": 0,
            "candidate_count": 0,
            "fallback_count": 0,
            "compile_count": 0,
            "error_count": 0,
            "circuit_open": False,
        }


@dataclass(frozen=True, slots=True)
class CircuitBreakerConfig:
    """Bounded guardrail thresholds that trip the candidate circuit breaker."""

    max_fallbacks: int = 32
    max_compiles: int = 16
    max_bucket_misses: int = 32
    max_errors: int = 3
    max_error_rate: float = 0.25
    min_samples_for_rate: int = 8

    def __post_init__(self) -> None:
        for name in ("max_fallbacks", "max_compiles", "max_bucket_misses", "max_errors", "min_samples_for_rate"):
            val = getattr(self, name)
            if type(val) is not int or val < 1:
                raise IllmError(ErrorCode.INVALID_ARGUMENT, f"{name} must be an integer >= 1")
        if isinstance(self.max_error_rate, bool) or not (0.0 < float(self.max_error_rate) <= 1.0):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "max_error_rate must be in (0.0, 1.0]")


class GatedOptimizationAdapter:
    """Capability-gated adapter with bounded storm/error circuit breaker."""

    def __init__(
        self,
        *,
        branch: str,
        candidate_id: str,
        capability: CapabilityManifest,
        breaker_config: CircuitBreakerConfig | None = None,
    ) -> None:
        if branch not in VALID_M7_BRANCHES:
            raise IllmError(ErrorCode.UNSUPPORTED, f"invalid candidate branch {branch!r}")
        if not candidate_id.strip():
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "candidate_id must be non-empty")
        if branch not in capability.branches:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, f"branch {branch!r} not declared in CapabilityManifest")
        self._branch = branch
        self._candidate_id = candidate_id
        self._capability = capability
        self._breaker = breaker_config if breaker_config is not None else CircuitBreakerConfig()
        self._dispatch_count = 0
        self._candidate_count = 0
        self._fallback_count = 0
        self._compile_count = 0
        self._bucket_miss_count = 0
        self._error_count = 0
        self._circuit_open = False
        self._circuit_open_reason: str | None = None
        self._recent_reasons: deque[str] = deque(maxlen=64)

    def _trip(self, reason: str) -> None:
        if not self._circuit_open:
            self._circuit_open = True
            self._circuit_open_reason = reason

    def evaluate_step(
        self,
        *,
        branch: str | None,
        device: str,
        runtime_dtype: str,
        kv_mode: str,
        batching_mode: str,
        batch_size: int,
        group_kind: str,
        token_count: int,
        uses_prefix_cache: bool = False,
        compile_backend: str | None = None,
    ) -> OptimizationDecision:
        self._dispatch_count += 1
        if self._circuit_open:
            return OptimizationDecision(
                branch=self._branch,
                candidate_id=self._candidate_id,
                execution_path="reference",
                capability_supported=False,
                fallback_reason=f"CIRCUIT_OPEN:{self._circuit_open_reason}",
                conversion_cost_ns=0,
            )
        req_branch = self._branch if branch is None else branch
        if req_branch != self._branch:
            reason = f"UNSUPPORTED_CAPABILITY:branch_mismatch:{req_branch}"
            self.record_fallback(reason)
            return OptimizationDecision(
                branch=self._branch,
                candidate_id=self._candidate_id,
                execution_path="fallback",
                capability_supported=False,
                fallback_reason=reason,
                conversion_cost_ns=0,
            )
        supported, cap_reason = self._capability.check_support(
            branch=req_branch,
            device=device,
            runtime_dtype=runtime_dtype,
            kv_mode=kv_mode,
            batching_mode=batching_mode,
            batch_size=batch_size,
            group_kind=group_kind,
            token_count=token_count,
            uses_prefix_cache=uses_prefix_cache,
            compile_backend=compile_backend,
        )
        if not supported:
            assert cap_reason is not None
            if "bucket_miss" in cap_reason:
                self._bucket_miss_count += 1
            self.record_fallback(cap_reason)
            return OptimizationDecision(
                branch=self._branch,
                candidate_id=self._candidate_id,
                execution_path="fallback",
                capability_supported=False,
                fallback_reason=cap_reason,
                conversion_cost_ns=0,
            )
        self._candidate_count += 1
        return OptimizationDecision(
            branch=self._branch,
            candidate_id=self._candidate_id,
            execution_path="candidate",
            capability_supported=True,
            fallback_reason=None,
            conversion_cost_ns=0,
        )

    def record_fallback(self, reason: str) -> None:
        self._fallback_count += 1
        self._recent_reasons.append(reason)
        if self._bucket_miss_count > self._breaker.max_bucket_misses:
            self._trip("BUCKET_EXPLOSION")
        elif self._fallback_count > self._breaker.max_fallbacks:
            self._trip("FALLBACK_STORM")

    def record_compile_event(self) -> None:
        self._compile_count += 1
        if self._compile_count > self._breaker.max_compiles:
            self._trip("COMPILE_STORM")

    def record_error(self, reason: str) -> None:
        self._error_count += 1
        self._recent_reasons.append(f"ERROR:{reason}")
        if self._error_count >= self._breaker.max_errors:
            self._trip(f"ERROR_THRESHOLD:{reason}")
            return
        attempts = self._candidate_count + self._error_count
        if attempts >= self._breaker.min_samples_for_rate:
            if (self._error_count / attempts) > self._breaker.max_error_rate:
                self._trip(f"ERROR_RATE:{reason}")

    @property
    def stats(self) -> dict[str, Any]:
        return {
            "dispatch_count": self._dispatch_count,
            "candidate_count": self._candidate_count,
            "fallback_count": self._fallback_count,
            "compile_count": self._compile_count,
            "bucket_miss_count": self._bucket_miss_count,
            "error_count": self._error_count,
            "circuit_open": self._circuit_open,
            "circuit_open_reason": self._circuit_open_reason,
            "recent_reasons": list(self._recent_reasons),
        }
