"""Hard admission control with bounded queue and watermark hysteresis."""

from __future__ import annotations

from dataclasses import dataclass

from illm.domain.errors import ErrorCode, IllmError
from illm.scheduler.continuous import SUPPORTED_PREFILL_MODES


@dataclass(frozen=True, slots=True)
class AdmissionConfig:
    max_active_sequences: int = 1
    max_queued_requests: int = 0
    max_queued_tokens: int = 0
    max_step_tokens: int = 256
    max_prefill_tokens_per_step: int = 256
    capacity_tokens: int = 256
    low_watermark_requests: int = 0
    high_watermark_requests: int = 0
    low_watermark_tokens: int = 0
    high_watermark_tokens: int = 0
    retry_after_ms: int = 25
    prefill_mode: str = "full"

    def __post_init__(self) -> None:
        if self.prefill_mode not in SUPPORTED_PREFILL_MODES:
            raise IllmError(ErrorCode.UNSUPPORTED, f"unsupported prefill_mode: {self.prefill_mode}")
        for name in ("max_active_sequences", "max_step_tokens", "max_prefill_tokens_per_step", "capacity_tokens", "retry_after_ms"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise IllmError(ErrorCode.INVALID_ARGUMENT, f"{name} must be a positive integer")
        for name in (
            "max_queued_requests",
            "max_queued_tokens",
            "low_watermark_requests",
            "high_watermark_requests",
            "low_watermark_tokens",
            "high_watermark_tokens",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise IllmError(ErrorCode.INVALID_ARGUMENT, f"{name} must be a nonnegative integer")
        if self.max_prefill_tokens_per_step > self.max_step_tokens:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "max_prefill_tokens_per_step cannot exceed max_step_tokens")
        if not (0 <= self.low_watermark_requests <= self.high_watermark_requests <= self.max_queued_requests):
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "request watermarks must satisfy 0 <= low <= high <= max_queued_requests",
            )
        if not (0 <= self.low_watermark_tokens <= self.high_watermark_tokens <= self.max_queued_tokens):
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "token watermarks must satisfy 0 <= low <= high <= max_queued_tokens",
            )


@dataclass(frozen=True, slots=True)
class AdmissionOutcome:
    accepted: bool
    enqueue_seq_no: int | None
    latch_changed: bool
    overloaded_latched: bool


class HardAdmission:
    """Enforces hard limits and high/low watermark hysteresis before acceptance."""

    def __init__(self, config: AdmissionConfig) -> None:
        self.config = config
        self._overloaded_latched = False
        self._next_enqueue_seq = 0

    @property
    def overloaded_latched(self) -> bool:
        return self._overloaded_latched

    def refresh_watermarks(self, *, queued_requests: int, queued_tokens: int) -> bool:
        """Update overload latch from current queue depths; returns True if cleared."""
        if not self._overloaded_latched:
            return False
        cfg = self.config
        req_ok = cfg.high_watermark_requests == 0 or queued_requests <= cfg.low_watermark_requests
        tok_ok = cfg.high_watermark_tokens == 0 or queued_tokens <= cfg.low_watermark_tokens
        if req_ok and tok_ok:
            self._overloaded_latched = False
            return True
        return False

    def admit(
        self,
        *,
        prompt_tokens: int,
        max_new_tokens: int,
        queued_requests: int,
        queued_tokens: int,
        active_requests: int,
        draining: bool,
    ) -> AdmissionOutcome:
        if type(prompt_tokens) is not int or prompt_tokens < 1:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "prompt_tokens must be a positive integer")
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "max_new_tokens must be a positive integer")

        cfg = self.config
        if draining:
            raise IllmError(
                ErrorCode.OVERLOADED,
                "engine is draining and rejecting new arrivals",
                {"reason": "ENGINE_DRAINING", "retry_after_ms": cfg.retry_after_ms, "estimated": True},
            )
        if prompt_tokens + max_new_tokens > cfg.capacity_tokens:
            raise IllmError(
                ErrorCode.CONTEXT_LIMIT_EXCEEDED,
                "prompt plus requested output exceeds fixed context",
                {"capacity_tokens": cfg.capacity_tokens, "requested_tokens": prompt_tokens + max_new_tokens},
            )
        if cfg.prefill_mode == "full" and prompt_tokens > cfg.max_prefill_tokens_per_step:
            raise IllmError(
                ErrorCode.CONTEXT_LIMIT_EXCEEDED,
                "prompt exceeds max_prefill_tokens_per_step without chunking",
                {
                    "reason": "PREFILL_LIMIT_EXCEEDED",
                    "prompt_tokens": prompt_tokens,
                    "max_prefill_tokens_per_step": cfg.max_prefill_tokens_per_step,
                },
            )

        self.refresh_watermarks(queued_requests=queued_requests, queued_tokens=queued_tokens)
        if self._overloaded_latched:
            raise IllmError(
                ErrorCode.OVERLOADED,
                "admission queue is latched overloaded until low watermark",
                {"reason": "HIGH_WATERMARK_LATCHED", "retry_after_ms": cfg.retry_after_ms, "estimated": True},
            )

        latch_changed = False
        if cfg.high_watermark_requests > 0 and queued_requests >= cfg.high_watermark_requests:
            self._overloaded_latched = True
            raise IllmError(
                ErrorCode.OVERLOADED,
                "queued requests reached high watermark",
                {"reason": "HIGH_WATERMARK_REQUESTS", "retry_after_ms": cfg.retry_after_ms, "estimated": True},
            )
        if cfg.high_watermark_tokens > 0 and queued_tokens >= cfg.high_watermark_tokens:
            self._overloaded_latched = True
            raise IllmError(
                ErrorCode.OVERLOADED,
                "queued tokens reached high watermark",
                {"reason": "HIGH_WATERMARK_TOKENS", "retry_after_ms": cfg.retry_after_ms, "estimated": True},
            )
        if cfg.max_queued_requests > 0 and queued_requests + 1 > cfg.max_queued_requests:
            raise IllmError(
                ErrorCode.OVERLOADED,
                "max_queued_requests hard limit reached",
                {"reason": "MAX_QUEUED_REQUESTS", "retry_after_ms": cfg.retry_after_ms, "estimated": True},
            )
        if cfg.max_queued_tokens > 0 and queued_tokens + prompt_tokens > cfg.max_queued_tokens:
            raise IllmError(
                ErrorCode.OVERLOADED,
                "max_queued_tokens hard limit reached",
                {"reason": "MAX_QUEUED_TOKENS", "retry_after_ms": cfg.retry_after_ms, "estimated": True},
            )
        if cfg.max_queued_requests == 0 and cfg.max_queued_tokens == 0:
            if queued_requests + active_requests + 1 > cfg.max_active_sequences:
                raise IllmError(
                    ErrorCode.OVERLOADED,
                    "max_active_sequences reached with zero queue capacity",
                    {"reason": "MAX_ACTIVE_SEQUENCES", "retry_after_ms": cfg.retry_after_ms, "estimated": True},
                )

        new_queued_requests = queued_requests + 1
        new_queued_tokens = queued_tokens + prompt_tokens
        if (
            (cfg.high_watermark_requests > 0 and new_queued_requests >= cfg.high_watermark_requests)
            or (cfg.high_watermark_tokens > 0 and new_queued_tokens >= cfg.high_watermark_tokens)
        ):
            self._overloaded_latched = True
            latch_changed = True

        seq = self._next_enqueue_seq
        self._next_enqueue_seq += 1
        return AdmissionOutcome(
            accepted=True,
            enqueue_seq_no=seq,
            latch_changed=latch_changed,
            overloaded_latched=self._overloaded_latched,
        )
