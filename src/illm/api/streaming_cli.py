"""V0.2 CLI adapter; root ``illm.cli`` owns top-level integration/error mapping."""

from __future__ import annotations

import argparse
import json
import os
import secrets
import signal
import stat
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from types import FrameType
from typing import Any, Mapping, NoReturn, TextIO, TypeVar

from illm.canonical import canonical_json_bytes, canonical_json_text
from illm.domain.errors import EXIT_CODE, EmergencyAbandon, ErrorCode, IllmError
from illm.sampling import SamplingSpec
from illm.numerical_policy import candidate_policy, legacy_policy


DEFAULT_MEMORY_BUDGET_BYTES = 6 * 1024**3
ParserT = TypeVar("ParserT", bound=argparse.ArgumentParser)


def add_streaming_commands(
    subparsers: argparse._SubParsersAction[ParserT],
) -> None:
    """Register V0.2 commands without changing the legacy root parser."""

    run = subparsers.add_parser("run")
    model_source = run.add_mutually_exclusive_group(required=True)
    model_source.add_argument("--model")
    model_source.add_argument("--model-config", type=Path)
    run.add_argument("--device", default="cpu")
    input_source = run.add_mutually_exclusive_group(required=True)
    input_source.add_argument("--prompt")
    input_source.add_argument("--input-token-ids", help="JSON integer array, e.g. [1,104,105]")
    run.add_argument("--max-new-tokens", type=int, default=8)
    run.add_argument("--stream", action="store_true")
    run.add_argument("--sampling-mode", choices=("greedy", "sample"), default="greedy")
    run.add_argument("--temperature", type=float)
    run.add_argument("--top-k", type=int, default=0)
    run.add_argument("--top-p", type=float, default=1.0)
    run.add_argument("--seed", type=int)
    run.add_argument("--add-bos", action=argparse.BooleanOptionalAction, default=None)
    run.add_argument("--kv-mode", choices=("none", "contiguous", "paged"), default="contiguous")
    run.add_argument("--batching-mode", choices=("single_request", "continuous_sync"), default=None)
    run.add_argument("--prefill", dest="prefill_mode", choices=("full", "chunked"), default=None)
    run.add_argument("--chunk-size-tokens", type=int, default=None)
    run.add_argument("--max-step-tokens", type=int, default=None)
    run.add_argument("--max-prefill-tokens-per-step", type=int, default=None)
    run.add_argument("--page-size-tokens", type=int, default=None)
    run.add_argument("--max-kv-pages", type=int, default=None)
    run.add_argument("--preemption", dest="preemption_mode", choices=("disabled", "recompute"), default=None)
    run.add_argument("--prefix-index", dest="prefix_index_mode", choices=("none", "radix"), default=None)
    run.add_argument("--prefix-namespace", default=None)
    run.add_argument("--prefix-namespace-salt", default=None)
    run.add_argument("--prefix-cache-max-pages", type=int, default=None)
    run.add_argument("--prefix-eviction", dest="prefix_cache_eviction", choices=("none", "lru_leaf_v1"), default=None)
    run.add_argument("--prefix-tiebreak", choices=("on", "off"), default=None)
    run.add_argument("--numerical-policy", choices=(
        "candidate-fp32", "candidate-fp16", "candidate-bf16", "legacy-fp32", "legacy-fp16", "legacy-bf16",
    ), help="explicit versioned arithmetic; omission preserves historical C0 diagnostics")
    run.add_argument("--max-context-tokens", type=int)
    run.add_argument("--memory-budget-bytes", type=int, default=DEFAULT_MEMORY_BUDGET_BYTES)
    run.add_argument("--request-id", default="req-0001")
    run.add_argument("--capture", type=Path)
    run.add_argument(
        "--capture-profile",
        choices=("off", "metrics", "request-r0", "engine-r1"),
        default=None,
    )
    run.add_argument("--checkpoint-interval-steps", type=int, default=100)
    run.add_argument(
        "--input-capture-mode",
        choices=("metadata_only", "equality_only"),
        default="metadata_only",
    )
    run.add_argument("--telemetry", choices=("off", "metrics", "request", "ops"), default="metrics")
    run.add_argument("--cancel-after-tokens", type=int)

    verify = subparsers.add_parser("verify")
    verify.add_argument("--fixture", choices=("tiny-decoder",), required=True)
    verify.add_argument("--output-directory", type=Path)

    inspect = subparsers.add_parser("inspect")
    inspect_commands = inspect.add_subparsers(dest="inspect_command", required=True)
    request = inspect_commands.add_parser("request")
    request.add_argument("capture", type=Path)
    request.add_argument("--request", required=True)
    request.add_argument("--chrome-trace", type=Path)

    schedule = inspect_commands.add_parser("schedule")
    schedule.add_argument("capture", type=Path)
    schedule.add_argument("--show-token-budget", action="store_true")
    schedule.add_argument("--show-attention-plan", action="store_true")

    kv = inspect_commands.add_parser("kv")
    kv.add_argument("capture", type=Path)
    kv.add_argument("--show-prefix-index", action="store_true")
    kv.add_argument("--show-ownership", action="store_true")
    kv.add_argument("--show-evictions", action="store_true")

    workload = subparsers.add_parser("workload")
    workload_commands = workload.add_subparsers(dest="workload_command", required=True)
    workload_run = workload_commands.add_parser("run")
    workload_run.add_argument("workload_json", type=Path)
    workload_run.add_argument("--model")
    workload_run.add_argument("--device", default="cpu")
    workload_run.add_argument("--prefill", dest="prefill_mode", choices=("full", "chunked"), default=None)
    workload_run.add_argument("--chunk-size-tokens", type=int, default=None)
    workload_run.add_argument("--prefix-index", dest="prefix_index_mode", choices=("none", "radix"), default=None)
    workload_run.add_argument("--prefix-namespace", default=None)
    workload_run.add_argument("--prefix-eviction", dest="prefix_cache_eviction", choices=("none", "lru_leaf_v1"), default=None)
    workload_run.add_argument("--prefix-cache-max-pages", type=int, default=None)
    workload_run.add_argument("--capture", type=Path)
    workload_run.add_argument(
        "--capture-profile",
        choices=("off", "metrics", "request-r0", "engine-r1"),
        default=None,
    )
    workload_run.add_argument("--checkpoint-interval-steps", type=int, default=100)
    workload_run.add_argument(
        "--input-capture-mode",
        choices=("metadata_only", "equality_only"),
        default="metadata_only",
    )
    workload_run.add_argument("--max-bundle-bytes", type=int, default=None)
    workload_run.add_argument("--max-capture-duration-s", type=float, default=None)

    ui = subparsers.add_parser("ui")
    ui.add_argument("--capture", type=Path, default=None)
    ui.add_argument("--offline", action="store_true")

    doctor = subparsers.add_parser("doctor")
    doctor.add_argument("--require", choices=("single-gpu",), default=None)
    doctor.add_argument("--config", type=Path, default=None)
    doctor.add_argument("--model", default=None)

    config_cmd = subparsers.add_parser("config")
    config_sub = config_cmd.add_subparsers(dest="config_command", required=True)
    config_migrate = config_sub.add_parser("migrate")
    config_migrate.add_argument("input_path", type=Path, nargs="?", default=None)
    config_migrate.add_argument("--input", dest="input_flag", type=Path, default=None)
    config_migrate.add_argument("--from", dest="from_version", choices=("v0.8",), required=True)
    config_migrate.add_argument("--output", type=Path, default=None)

    serve = subparsers.add_parser("serve")
    serve.add_argument("--config", type=Path, required=True)
    serve.add_argument("--control-file", type=Path, required=True)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=0)
    serve.add_argument("--capture", type=Path, default=None)
    serve.add_argument(
        "--capture-profile",
        choices=("off", "metrics", "engine-r1"),
        default=None,
    )

    server = subparsers.add_parser("server")
    server_sub = server.add_subparsers(dest="server_command", required=True)
    server_wait = server_sub.add_parser("wait-ready")
    server_wait.add_argument("--control-file", type=Path, required=True)
    server_wait.add_argument("--timeout-s", type=float, default=180.0)
    server_shutdown = server_sub.add_parser("shutdown")
    server_shutdown.add_argument("--control-file", type=Path, required=True)
    server_shutdown.add_argument("--deadline-s", type=float, default=60.0)

    completions = subparsers.add_parser("completions")
    completions.add_argument("--model", default=None)
    completions.add_argument("--config", type=Path, default=None)
    completions.add_argument("--prompt", required=True)
    completions.add_argument("--max-tokens", type=int, default=16)
    completions.add_argument("--temperature", type=float, default=0.0)
    completions.add_argument("--top-p", type=float, default=1.0)
    completions.add_argument("--top-k", type=int, default=0)
    completions.add_argument("--seed", type=int, default=None)
    completions.add_argument("--stream", action="store_true")
    completions.add_argument("--capture", type=Path, default=None)
    completions.add_argument(
        "--capture-profile",
        choices=("off", "metrics", "request-r0", "engine-r1"),
        default=None,
    )
    completions.add_argument("--device", default=None)
    completions.add_argument("--kv-mode", choices=("none", "contiguous", "paged"), default=None)
    completions.add_argument(
        "--batching-mode",
        choices=("single_request", "continuous_sync"),
        default=None,
    )
    completions.add_argument("--base-url", default=None)
    completions.add_argument("--control-file", type=Path, default=None)
    completions.add_argument("--deadline-s", type=float, default=None)

    experiment = subparsers.add_parser("experiment")
    experiment_sub = experiment.add_subparsers(dest="experiment_command", required=True)
    exp_verify = experiment_sub.add_parser("verify")
    exp_verify.add_argument("card", type=Path)
    exp_verify_skip = experiment_sub.add_parser("verify-skip")
    exp_verify_skip.add_argument("proof", type=Path)

    benchmark = subparsers.add_parser("benchmark")
    benchmark_sub = benchmark.add_subparsers(dest="benchmark_command", required=True)
    bench_repro = benchmark_sub.add_parser("reproduce")
    bench_repro.add_argument("--study", type=Path, required=True)
    bench_repro.add_argument("--suite", choices=("tuning", "held-out"), default=None)
    bench_repro.add_argument("--engine", choices=("all", "illm"), default=None)
    bench_repro.add_argument("--output", type=Path, default=None)
    bench_repro.add_argument("--reference-config", type=Path, default=None)
    bench_repro.add_argument("--candidate-config", type=Path, default=None)
    bench_repro.add_argument("--suite-path", type=Path, default=None)
    bench_repro.add_argument("--confirmation-runs", type=int, default=5)

    compare = subparsers.add_parser("compare")
    compare.add_argument("--reference-capture", type=Path, required=True)
    compare.add_argument("--candidate-capture", type=Path, required=True)
    compare.add_argument("--study", type=Path, required=True)
    compare.add_argument("--offline", action="store_true")
    compare.add_argument("--output", type=Path, default=None)


def dispatch(args: argparse.Namespace) -> int | None:
    """Dispatch a V0.2+ command, or return ``None`` for an unrelated command."""

    if args.command == "run":
        return _run(args)
    if args.command == "verify":
        return _verify(args)
    if args.command == "inspect" and args.inspect_command == "request":
        return _inspect_request(args)
    if args.command == "inspect" and args.inspect_command == "schedule":
        return _inspect_schedule(args)
    if args.command == "inspect" and args.inspect_command == "kv":
        return _inspect_kv(args)
    if args.command == "workload" and args.workload_command == "run":
        return _workload_run(args)
    if args.command == "ui":
        return _ui(args)
    if args.command == "doctor":
        return _doctor(args)
    if args.command == "config" and args.config_command == "migrate":
        return _config_migrate(args)
    if args.command == "serve":
        return _serve(args)
    if args.command == "server" and args.server_command == "wait-ready":
        return _server_wait_ready(args)
    if args.command == "server" and args.server_command == "shutdown":
        return _server_shutdown(args)
    if args.command == "completions":
        return _completions(args)
    if args.command == "experiment" and args.experiment_command == "verify":
        return _experiment_verify(args)
    if args.command == "experiment" and args.experiment_command == "verify-skip":
        return _experiment_verify_skip(args)
    if args.command == "benchmark" and args.benchmark_command == "reproduce":
        return _benchmark_reproduce(args)
    if args.command == "compare":
        return _compare(args)
    return None


def _streaming_api() -> tuple[type[Any], type[Any], type[Any], type[Any], type[Any]]:
    from illm.engine.streaming import Engine
    from illm.engine.streaming_contracts import GenerationRequest, MetadataChunk, TerminalChunk, TokenChunk

    return Engine, GenerationRequest, MetadataChunk, TokenChunk, TerminalChunk


def _parse_token_ids(raw: str | None) -> tuple[int, ...] | None:
    if raw is None:
        return None
    try:
        value = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            "--input-token-ids must be a JSON array of nonnegative integers",
        ) from exc
    if not isinstance(value, list) or any(type(token) is not int or token < 0 for token in value):
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            "--input-token-ids must be a JSON array of nonnegative integers",
        )
    return tuple(value)


def _sampling(args: argparse.Namespace) -> SamplingSpec:
    temperature = args.temperature
    if temperature is None:
        temperature = 1.0 if args.sampling_mode == "sample" else 0.0
    seed = args.seed if args.seed is not None else secrets.randbits(64)
    return SamplingSpec(
        mode=args.sampling_mode,
        temperature=temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        actual_seed=seed,
    )


def _validate_run_args(args: argparse.Namespace) -> None:
    if type(args.max_new_tokens) is not int or args.max_new_tokens < 1:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "--max-new-tokens must be positive")
    if args.max_context_tokens is not None and (
        type(args.max_context_tokens) is not int or args.max_context_tokens < 1
    ):
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "--max-context-tokens must be positive")
    if type(args.memory_budget_bytes) is not int or args.memory_budget_bytes < 1:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "--memory-budget-bytes must be positive")
    if args.cancel_after_tokens is not None and (
        type(args.cancel_after_tokens) is not int or args.cancel_after_tokens < 0
    ):
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "--cancel-after-tokens must be nonnegative")
    for flag_name, attr_name in (
        ("--chunk-size-tokens", "chunk_size_tokens"),
        ("--max-step-tokens", "max_step_tokens"),
        ("--max-prefill-tokens-per-step", "max_prefill_tokens_per_step"),
        ("--page-size-tokens", "page_size_tokens"),
        ("--max-kv-pages", "max_kv_pages"),
        ("--prefix-cache-max-pages", "prefix_cache_max_pages"),
    ):
        value = getattr(args, attr_name, None)
        if value is not None and (type(value) is not int or value < 1):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, f"{flag_name} must be positive")
    ckpt_interval = getattr(args, "checkpoint_interval_steps", 100)
    if type(ckpt_interval) is not int or not (1 <= ckpt_interval <= 10000):
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "--checkpoint-interval-steps must be in [1, 10000]")
    if getattr(args, "capture_profile", None) == "engine-r1" and getattr(args, "capture", None) is None:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "--capture-profile engine-r1 requires --capture <dir>")


@dataclass(slots=True)
class _InterruptController:
    engine: Any
    request_id: str
    stderr: TextIO = sys.stderr
    warning_after_seconds: float = 30.0
    _accepted: threading.Event = field(default_factory=threading.Event, init=False)
    _cancel_complete: threading.Event = field(default_factory=threading.Event, init=False)
    _finished: threading.Event = field(default_factory=threading.Event, init=False)
    _control_thread: threading.Thread | None = field(default=None, init=False)
    _count: int = field(default=0, init=False)
    _cancel_error: Exception | None = field(default=None, init=False)

    def install(self) -> Any:
        previous = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, self.handle)
        self._control_thread = threading.Thread(
            target=self._control,
            name="illm-cli-interrupt",
            daemon=True,
        )
        try:
            self._control_thread.start()
        except BaseException:
            signal.signal(signal.SIGINT, previous)
            raise
        return previous

    def handle(self, _signum: int, _frame: FrameType | None) -> None:
        # Python delivers this callback on the main thread at arbitrary
        # bytecode boundaries.  It must not re-enter engine/capture locks.
        self._count += 1
        if self._count == 1:
            return
        raise EmergencyAbandon

    @property
    def forced(self) -> bool:
        return self._count >= 2

    @property
    def interrupted(self) -> bool:
        return self._count >= 1

    def notify_accepted(self) -> None:
        """Publish the safe boundary after the metadata chunk is obtained."""

        self._accepted.set()

    def wait_for_cancel_if_requested(self) -> None:
        """Do not launch more work while a pending first interrupt is dispatched."""

        if not self.interrupted or self.forced or not self._accepted.is_set():
            return
        while not self._cancel_complete.wait(0.01):
            if self.forced:
                raise KeyboardInterrupt

    def raise_cancel_error(self) -> None:
        if self._cancel_error is not None:
            raise self._cancel_error

    def finish(self, previous_handler: Any) -> None:
        self._finished.set()
        signal.signal(signal.SIGINT, previous_handler)
        if self._control_thread is not None:
            self._control_thread.join()

    def _control(self) -> None:
        first_seen: float | None = None
        cancel_sent = False
        warned = False
        while not self._finished.wait(0.01):
            if not self.interrupted:
                continue
            if first_seen is None:
                first_seen = time.monotonic()
            if not cancel_sent and not self.forced and self._accepted.is_set():
                try:
                    self.engine.cancel(self.request_id, "cli-sigint-1")
                except Exception as exc:
                    self._cancel_error = exc
                finally:
                    cancel_sent = True
                    self._cancel_complete.set()
            if (
                not warned
                and first_seen is not None
                and time.monotonic() - first_seen >= self.warning_after_seconds
            ):
                print(
                    "warning: cancellation cleanup is still pending after 30 seconds; resource release is not claimed",
                    file=self.stderr,
                    flush=True,
                )
                warned = True


def _run(args: argparse.Namespace) -> int:
    _validate_run_args(args)
    input_token_ids = _parse_token_ids(args.input_token_ids)
    sampling = _sampling(args)
    Engine, GenerationRequest, MetadataChunk, TokenChunk, TerminalChunk = _streaming_api()
    model = args.model_config if args.model_config is not None else args.model
    policy_options: dict[str, Any] = {}
    policy_selector = getattr(args, "numerical_policy", None)
    if policy_selector is not None:
        family, dtype = policy_selector.split("-", 1)
        policy_options["numerical_policy"] = candidate_policy(dtype) if family == "candidate" else legacy_policy(dtype)
    extra_options: dict[str, Any] = {}
    for attr_name in (
        "batching_mode",
        "prefill_mode",
        "chunk_size_tokens",
        "max_step_tokens",
        "max_prefill_tokens_per_step",
        "page_size_tokens",
        "max_kv_pages",
        "preemption_mode",
        "prefix_index_mode",
        "prefix_namespace",
        "prefix_namespace_salt",
        "prefix_cache_max_pages",
        "prefix_cache_eviction",
    ):
        val = getattr(args, attr_name, None)
        if val is not None:
            extra_options[attr_name] = val
    tiebreak_val = getattr(args, "prefix_tiebreak", None)
    if tiebreak_val is not None:
        extra_options["prefix_tiebreak"] = "prefix_tiebreak_v1" if tiebreak_val == "on" else "off"

    capture_profile = getattr(args, "capture_profile", None)
    request_capture = args.capture
    if capture_profile in {"engine-r1", "metrics"}:
        extra_options["capture_profile"] = capture_profile
        if args.capture is not None:
            extra_options["capture_path"] = args.capture
        ckpt_interval = getattr(args, "checkpoint_interval_steps", 100)
        if ckpt_interval != 100:
            extra_options["checkpoint_interval_steps"] = ckpt_interval
        input_capture_mode = getattr(args, "input_capture_mode", "metadata_only")
        if input_capture_mode != "metadata_only":
            extra_options["input_capture_mode"] = input_capture_mode
        request_capture = None
    elif capture_profile == "off":
        extra_options["capture_profile"] = "off"
        request_capture = None
    elif capture_profile == "request-r0":
        extra_options["capture_profile"] = "request-r0"

    engine = Engine(
        model=model,
        device=args.device,
        kv_mode=args.kv_mode,
        max_context_tokens=args.max_context_tokens,
        memory_budget_bytes=args.memory_budget_bytes,
        project_root=None,
        **policy_options,
        **extra_options,
    )
    controller: _InterruptController | None = None
    previous_handler: Any = None
    handler_installed = False
    terminal: Any | None = None
    stream: Any | None = None
    token_count = 0
    demonstration_cancelled = False
    forced_exit = False
    pending_error: BaseException | None = None
    cleanup_error: BaseException | None = None
    try:
        request = GenerationRequest(
            model_spec_id=engine.model_spec_id,
            prompt=args.prompt,
            input_token_ids=input_token_ids,
            max_new_tokens=args.max_new_tokens,
            sampling=sampling,
            request_id=args.request_id,
            add_bos=args.add_bos,
            capture=request_capture,
            telemetry=args.telemetry,
        )
        controller = _InterruptController(engine, request.request_id)
        previous_handler = signal.getsignal(signal.SIGINT)
        handler_installed = True  # Restore even if install is interrupted after changing the handler.
        previous_handler = controller.install()
        try:
            stream = iter(engine.stream(request))
            while True:
                controller.wait_for_cancel_if_requested()
                controller.raise_cancel_error()
                if controller.forced:
                    raise KeyboardInterrupt
                try:
                    chunk = next(stream)
                except StopIteration:
                    break
                if isinstance(chunk, MetadataChunk):
                    controller.notify_accepted()
                    controller.wait_for_cancel_if_requested()
                    controller.raise_cancel_error()
                if args.stream:
                    print(canonical_json_text(chunk.to_dict()), flush=True)
                if isinstance(chunk, MetadataChunk):
                    if args.cancel_after_tokens == 0 and not demonstration_cancelled:
                        engine.cancel(request.request_id, "cli-cancel-after-tokens")
                        demonstration_cancelled = True
                elif isinstance(chunk, TokenChunk):
                    token_count += 1
                    if (
                        args.cancel_after_tokens is not None
                        and token_count >= args.cancel_after_tokens
                        and not demonstration_cancelled
                    ):
                        engine.cancel(request.request_id, "cli-cancel-after-tokens")
                        demonstration_cancelled = True
                elif isinstance(chunk, TerminalChunk):
                    if terminal is not None:
                        raise IllmError(ErrorCode.INTERNAL, "stream produced more than one terminal chunk")
                    terminal = chunk
                else:
                    raise IllmError(ErrorCode.INTERNAL, "stream produced an unknown chunk type")
            controller.raise_cancel_error()
        except KeyboardInterrupt:
            forced_exit = True
            if controller.forced:
                try:
                    engine.abandon(request.request_id, reason="CLI_SECOND_INTERRUPT")
                except BaseException as exc:
                    cleanup_error = exc
        except BaseException as exc:
            pending_error = exc
    except KeyboardInterrupt:
        forced_exit = True
        if controller is not None and controller.forced:
            try:
                engine.abandon(args.request_id, reason="CLI_SECOND_INTERRUPT")
            except BaseException as exc:
                cleanup_error = cleanup_error or exc
    except BaseException as exc:
        pending_error = pending_error or exc
    finally:
        try:
            if stream is not None:
                try:
                    stream.close()
                except BaseException as exc:
                    cleanup_error = cleanup_error or exc
        finally:
            if handler_installed and controller is not None:
                try:
                    controller.finish(previous_handler)
                except BaseException as exc:
                    cleanup_error = cleanup_error or exc
            try:
                engine.close(timeout=1.0)
            except BaseException as exc:
                cleanup_error = cleanup_error or exc

    if forced_exit or (controller is not None and controller.forced):
        return 130
    if pending_error is not None:
        raise pending_error
    if cleanup_error is not None:
        raise cleanup_error
    if terminal is None:
        raise IllmError(ErrorCode.INTERNAL, "stream ended without a terminal chunk")
    if not args.stream:
        print(canonical_json_text(terminal.result.to_dict()))
    return _terminal_exit_code(terminal.outcome, terminal.error_code)


def _terminal_exit_code(outcome: object, error_code: object) -> int:
    if outcome in {"FINISHED", "CANCELLED"}:
        return 0
    if isinstance(error_code, str):
        try:
            return EXIT_CODE[ErrorCode(error_code)]
        except ValueError:
            pass
    return EXIT_CODE[ErrorCode.INTERNAL]


def _validate_fixture(output_directory: Path | None) -> Mapping[str, Any]:
    from illm.model.validation import validate_model

    return validate_model(
        "fixture:tiny-decoder",
        device="cpu",
        output_directory=output_directory,
    )


def _verify(args: argparse.Namespace) -> int:
    result = _validate_fixture(args.output_directory)
    print(canonical_json_text(result))
    return 0 if result.get("status") == "pass" else EXIT_CODE[ErrorCode.ORACLE_DIVERGED]


def _streaming_bundle(path: Path) -> Any:
    from illm.capture.dispatch import open_streaming_capture

    return open_streaming_capture(path)


def _plain_output_path(path: Path) -> Path:
    absolute = Path(os.path.abspath(os.fspath(path)))
    for candidate in (absolute, *absolute.parents):
        try:
            info = candidate.lstat()
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "--chrome-trace output path is unreadable",
                {"path": str(candidate)},
            ) from exc
        if stat.S_ISLNK(info.st_mode) or int(getattr(info, "st_file_attributes", 0)) & 0x400:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "--chrome-trace output cannot follow a link or reparse point",
                {"path": str(candidate)},
            )
    return absolute


def _write_new_json(path: Path, value: Mapping[str, Any]) -> None:
    destination = _plain_output_path(path)
    if destination.exists() or destination.is_symlink():
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "--chrome-trace output already exists")
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "--chrome-trace output parent could not be created") from exc
    destination = _plain_output_path(path)
    if destination.exists() or destination.is_symlink():
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "--chrome-trace output already exists")
    temporary = destination.with_name(
        f".{destination.name}.tmp-{os.getpid()}-{secrets.token_hex(16)}"
    )
    owns_temporary = False
    try:
        try:
            with temporary.open("xb") as stream:
                owns_temporary = True
                stream.write(canonical_json_bytes(dict(value)) + b"\n")
                stream.flush()
                os.fsync(stream.fileno())
        except FileExistsError as exc:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "--chrome-trace temporary output already exists",
            ) from exc
        _plain_output_path(path)
        try:
            os.link(temporary, destination)
        except FileExistsError as exc:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "--chrome-trace output already exists") from exc
        except OSError as exc:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "--chrome-trace output could not be published without overwrite",
            ) from exc
    finally:
        if owns_temporary:
            temporary.unlink(missing_ok=True)


def _inspect_request(args: argparse.Namespace) -> int:
    bundle = _streaming_bundle(args.capture)
    story = bundle.request_story(args.request)
    if args.chrome_trace is not None:
        capture_root = Path(bundle.root).resolve()
        trace_path = _plain_output_path(args.chrome_trace)
        if trace_path == capture_root or trace_path.is_relative_to(capture_root):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "--chrome-trace cannot modify the immutable capture")
        _write_new_json(args.chrome_trace, bundle.chrome_trace())
    print(canonical_json_text(story))
    return 0


def _inspect_schedule(args: argparse.Namespace) -> int:
    from illm.capture.schedule import ScheduleCaptureBundle

    bundle = ScheduleCaptureBundle.open(args.capture)
    report = bundle.inspection_report(
        show_token_budget=bool(args.show_token_budget),
        show_attention_plan=bool(args.show_attention_plan),
    )
    print(canonical_json_text(report))
    return 0


def _inspect_kv(args: argparse.Namespace) -> int:
    from illm.capture.schedule import ScheduleCaptureBundle

    bundle = ScheduleCaptureBundle.open(args.capture)
    report = bundle.kv_inspection_report(
        show_prefix_index=bool(args.show_prefix_index),
        show_ownership=bool(args.show_ownership),
        show_evictions=bool(args.show_evictions),
    )
    print(canonical_json_text(report))
    return 0


def _read_workload_json(path: Path) -> dict[str, Any]:
    resolved = _plain_output_path(path)
    if not resolved.is_file():
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "workload JSON file does not exist", {"path": str(path)})

    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in pairs:
            if key in out:
                raise IllmError(ErrorCode.INVALID_ARGUMENT, "duplicate JSON key in workload", {"key": key})
            out[key] = value
        return out

    def reject_constant(value: str) -> NoReturn:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "non-finite JSON constant in workload", {"value": value})

    try:
        parsed = json.loads(
            resolved.read_text(encoding="utf-8"),
            object_pairs_hook=unique,
            parse_constant=reject_constant,
        )
    except IllmError:
        raise
    except (OSError, UnicodeError, ValueError) as exc:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "workload JSON is invalid or unreadable") from exc
    if not isinstance(parsed, dict) or not isinstance(parsed.get("requests"), list) or not parsed["requests"]:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "workload JSON must be an object with a nonempty requests list")
    return parsed


def _ui(args: argparse.Namespace) -> NoReturn:
    raise IllmError(
        ErrorCode.UNSUPPORTED,
        "offline Web UI three views are deferred per V0.8 R2 lightweight scope; "
        "use 'illm replay <capture> --mode trace|state|query' or '--export-chrome-trace'",
        {
            "capture": None if getattr(args, "capture", None) is None else str(args.capture),
            "offline": bool(getattr(args, "offline", False)),
            "deferred_scope": "v0.8_r2_lightweight_observability",
            "recommended_commands": [
                "illm replay <capture> --mode trace",
                "illm replay <capture> --mode state --assert-state-digest",
                "illm replay <capture> --mode query",
                "illm replay <capture> --mode trace --export-chrome-trace <path>",
            ],
        },
    )


def _workload_run(args: argparse.Namespace) -> int:
    if args.chunk_size_tokens is not None and (type(args.chunk_size_tokens) is not int or args.chunk_size_tokens < 1):
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "--chunk-size-tokens must be positive")
    prefix_max_pages = getattr(args, "prefix_cache_max_pages", None)
    if prefix_max_pages is not None and (type(prefix_max_pages) is not int or prefix_max_pages < 1):
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "--prefix-cache-max-pages must be positive")
    ckpt_interval = getattr(args, "checkpoint_interval_steps", 100)
    if type(ckpt_interval) is not int or not (1 <= ckpt_interval <= 10000):
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "--checkpoint-interval-steps must be in [1, 10000]")
    capture_profile = getattr(args, "capture_profile", None)
    if capture_profile == "engine-r1" and args.capture is None:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "--capture-profile engine-r1 requires --capture <dir>")

    max_bundle_bytes = getattr(args, "max_bundle_bytes", None)
    max_capture_duration_s = getattr(args, "max_capture_duration_s", None)
    capture_quotas = None
    if max_bundle_bytes is not None or max_capture_duration_s is not None:
        from illm.capture.engine_r1 import CaptureQuotaConfig

        quota_kwargs: dict[str, Any] = {}
        if max_bundle_bytes is not None:
            quota_kwargs["max_bundle_bytes"] = max_bundle_bytes
        if max_capture_duration_s is not None:
            quota_kwargs["max_capture_duration_s"] = max_capture_duration_s
        capture_quotas = CaptureQuotaConfig(**quota_kwargs)

    workload = _read_workload_json(args.workload_json)
    engine_cfg = dict(workload.get("engine") or {})
    if args.prefill_mode is not None:
        engine_cfg["prefill_mode"] = args.prefill_mode
        if args.prefill_mode == "full" and args.chunk_size_tokens is None:
            engine_cfg.pop("chunk_size_tokens", None)
    if args.chunk_size_tokens is not None:
        engine_cfg["chunk_size_tokens"] = args.chunk_size_tokens
    if getattr(args, "prefix_index_mode", None) is not None:
        engine_cfg["prefix_index_mode"] = args.prefix_index_mode
    if getattr(args, "prefix_namespace", None) is not None:
        engine_cfg["prefix_namespace"] = args.prefix_namespace
    if getattr(args, "prefix_cache_eviction", None) is not None:
        engine_cfg["prefix_cache_eviction"] = args.prefix_cache_eviction
    if prefix_max_pages is not None:
        engine_cfg["prefix_cache_max_pages"] = prefix_max_pages
    engine_cfg.setdefault("kv_mode", "paged")
    engine_cfg.setdefault("batching_mode", "continuous_sync")

    r1_capture_kwargs: dict[str, Any] = {}
    if capture_profile in {"engine-r1", "metrics"} and args.capture is not None:
        r1_capture_kwargs["capture_profile"] = capture_profile
        r1_capture_kwargs["capture_path"] = args.capture
        r1_capture_kwargs["checkpoint_interval_steps"] = ckpt_interval
        r1_capture_kwargs["input_capture_mode"] = getattr(args, "input_capture_mode", "metadata_only")
        if capture_quotas is not None:
            r1_capture_kwargs["capture_quotas"] = capture_quotas

    model = args.model or str(workload.get("default_model") or "fixture:tiny-decoder")
    Engine, GenerationRequest, _MetadataChunk, _TokenChunk, _TerminalChunk = _streaming_api()
    engine = Engine(model=model, device=args.device, **engine_cfg, **r1_capture_kwargs)
    try:
        req_specs = workload["requests"]

        def _run_item(idx: int, item: Mapping[str, Any]) -> Any:
            delay_ms = item.get("arrival_delay_ms", 0)
            if isinstance(delay_ms, (int, float)) and delay_ms > 0:
                time.sleep(float(delay_ms) / 1000.0)
            samp_raw = dict(item.get("sampling") or {})
            samp = SamplingSpec(
                mode=str(samp_raw.get("mode", "greedy")),
                temperature=float(samp_raw.get("temperature", 0.0)),
                top_k=int(samp_raw.get("top_k", 0)),
                top_p=float(samp_raw.get("top_p", 1.0)),
                actual_seed=int(samp_raw.get("actual_seed", 7)),
            )
            token_ids_raw = item.get("input_token_ids")
            token_ids = tuple(int(t) for t in token_ids_raw) if token_ids_raw is not None else None
            prefix_kwargs: dict[str, Any] = {}
            for key in ("prefix_namespace", "prefix_namespace_salt", "input_template_digest"):
                if item.get(key) is not None:
                    prefix_kwargs[key] = item[key]
            req = GenerationRequest(
                model_spec_id=engine.model_spec_id,
                prompt=item.get("prompt"),
                input_token_ids=token_ids,
                max_new_tokens=int(item.get("max_new_tokens", 4)),
                sampling=samp,
                request_id=str(item.get("request_id", f"workload-req-{idx}")),
                add_bos=item.get("add_bos"),
                telemetry="off",
                **prefix_kwargs,
            )
            return engine.generate(req)

        with ThreadPoolExecutor(max_workers=max(1, min(len(req_specs), 16))) as pool:
            futures = [pool.submit(_run_item, idx, item) for idx, item in enumerate(req_specs)]
            results = [fut.result() for fut in futures]

        capture_manifest_digest: str | None = None
        r1_status: dict[str, Any] | None = None
        if capture_profile in {"engine-r1", "metrics"} and args.capture is not None:
            manifest = engine.finalize_r1_capture()
            if manifest is not None and "manifest_digest" in manifest:
                capture_manifest_digest = str(manifest["manifest_digest"])
            r1_status = engine.r1_capture_status
        elif args.capture is not None and capture_profile in {None, "request-r0"}:
            manifest = engine.export_schedule_capture(args.capture)
            capture_manifest_digest = str(manifest["manifest_digest"])

        metrics = engine.metrics()
        resource_status = engine.resource_status
        paged_status = engine.paged_status
        prefix_cache_status = getattr(engine, "prefix_cache_status", None)
        summary: dict[str, Any] = {
            "schema_version": 1,
            "workload_id": str(workload.get("workload_id", args.workload_json.stem)),
            "model": model,
            "device": engine.device,
            "prefill_mode": engine_cfg.get("prefill_mode", "full"),
            "chunk_size_tokens": engine_cfg.get("chunk_size_tokens"),
            "capture_manifest_digest": capture_manifest_digest,
            "request_count": len(results),
            "results": [
                {
                    "request_id": res.request_id,
                    "outcome": res.outcome,
                    "finish_reason": res.finish_reason,
                    "input_tokens": len(res.input_token_ids),
                    "output_tokens": len(res.output_token_ids),
                    "timings": res.timings,
                }
                for res in results
            ],
            "metrics": metrics,
            "resource_status": resource_status,
            "paged_status": paged_status,
        }
        if capture_profile is not None:
            summary["capture_profile"] = capture_profile
        if r1_status is not None:
            summary["r1_capture_status"] = r1_status
        if prefix_cache_status is not None or engine_cfg.get("prefix_index_mode", "none") != "none":
            summary["prefix_cache_status"] = prefix_cache_status
        print(canonical_json_text(summary))
        return 0
    finally:
        engine.close(timeout=5.0)


def _doctor(args: argparse.Namespace) -> int:
    from illm.config import resolve_v1_1_release_outcome
    from illm.doctor import run_doctor

    report = run_doctor(
        require=args.require,
        config_path=args.config,
        model=args.model,
        project_root=Path.cwd(),
        release_outcome=resolve_v1_1_release_outcome(),
    )
    print(canonical_json_text(report))
    return 0


def _config_migrate(args: argparse.Namespace) -> int:
    from illm.config import assert_plain_c_path, migrate_v08_config, parse_json_in_yaml

    if args.from_version != "v0.8":
        raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, f"unsupported migration source {args.from_version!r}")
    if (args.input_path is None) == (args.input_flag is None):
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            "provide exactly one input path (positional or --input)",
        )
    raw_input = args.input_path if args.input_path is not None else args.input_flag
    plain_in = assert_plain_c_path(raw_input, label="input_config", must_exist=True)
    try:
        raw_text = plain_in.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, f"unable to read config file: {plain_in}") from exc
    parsed = parse_json_in_yaml(raw_text, source=str(plain_in))
    migrated = migrate_v08_config(parsed)

    if args.output is not None:
        plain_out = assert_plain_c_path(args.output, label="output", must_exist=False)
        if plain_out.is_dir():
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "--output cannot be a directory")
        plain_out.parent.mkdir(parents=True, exist_ok=True)
        plain_out = assert_plain_c_path(plain_out, label="output", must_exist=False)
        encoded = (json.dumps(migrated, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
        temp_out = plain_out.with_name(f".{plain_out.name}.tmp-{os.getpid()}-{secrets.token_hex(8)}")
        try:
            temp_out.write_bytes(encoded)
            os.replace(temp_out, plain_out)
        finally:
            temp_out.unlink(missing_ok=True)

    print(canonical_json_text(migrated))
    return 0


def _serve(args: argparse.Namespace) -> int:
    from illm.api.http_server import serve_http
    from illm.config import resolve_v1_1_release_outcome

    return serve_http(
        config_path=args.config,
        control_file=args.control_file,
        host=args.host,
        port=args.port,
        capture_path=args.capture,
        capture_profile=args.capture_profile,
        release_outcome=resolve_v1_1_release_outcome(),
    )


def _server_wait_ready(args: argparse.Namespace) -> int:
    from illm.api.service_lifecycle import wait_for_server_ready

    report = wait_for_server_ready(args.control_file, timeout_s=args.timeout_s)
    print(canonical_json_text(report))
    return 0


def _server_shutdown(args: argparse.Namespace) -> int:
    from illm.api.service_lifecycle import shutdown_server

    report = shutdown_server(args.control_file, deadline_s=args.deadline_s)
    print(canonical_json_text(report))
    return 0


def _openai_finish(finish_reason: str | None) -> str | None:
    if finish_reason == "EOS":
        return "stop"
    if finish_reason == "MAX_NEW_TOKENS":
        return "length"
    return finish_reason


def _completions(args: argparse.Namespace) -> int:
    import math

    if not isinstance(args.prompt, str) or len(args.prompt) == 0:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "--prompt must be a non-empty string")
    if type(args.max_tokens) is not int or args.max_tokens < 1:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "--max-tokens must be an integer >= 1")
    if (
        isinstance(args.temperature, bool)
        or not isinstance(args.temperature, (int, float))
        or not math.isfinite(args.temperature)
        or args.temperature < 0.0
    ):
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "--temperature must be a finite number >= 0.0")
    if (
        isinstance(args.top_p, bool)
        or not isinstance(args.top_p, (int, float))
        or not math.isfinite(args.top_p)
        or not (0.0 < args.top_p <= 1.0)
    ):
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "--top-p must be a finite number in (0.0, 1.0]")
    if type(args.top_k) is not int or args.top_k < 0:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "--top-k must be an integer >= 0")
    if args.seed is not None and (type(args.seed) is not int or not (0 <= args.seed < (1 << 64))):
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "--seed must be an integer in [0, 2^64 - 1]")
    if args.deadline_s is not None and (
        isinstance(args.deadline_s, bool)
        or not isinstance(args.deadline_s, (int, float))
        or not math.isfinite(args.deadline_s)
        or args.deadline_s <= 0.0
    ):
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "--deadline-s must be a finite number > 0.0")

    temperature = float(args.temperature)
    top_p = float(args.top_p)

    # HTTP mode when --control-file or --base-url is supplied
    if args.control_file is not None or args.base_url is not None:
        if args.top_k != 0:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "--top-k is not supported in HTTP completions mode")
        if args.capture is not None or args.capture_profile is not None:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "--capture and --capture-profile are not supported in HTTP mode")
        if any(
            val is not None
            for val in (args.config, args.device, args.kv_mode, args.batching_mode)
        ):
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "--config, --device, --kv-mode, and --batching-mode are local-only options",
            )
        if temperature == 0.0 and top_p != 1.0:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "temperature=0.0 requires top_p=1.0")

        from illm.api.http_server import post_completions_http

        http_model = args.model if args.model is not None else "illm-v1"
        exit_code = 0
        for obj in post_completions_http(
            control_file=args.control_file,
            base_url=args.base_url,
            model=http_model,
            prompt=args.prompt,
            max_tokens=args.max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=args.seed,
            stream=bool(args.stream),
            deadline_s=args.deadline_s,
        ):
            print(canonical_json_text(obj), flush=True)
            if isinstance(obj, Mapping) and "error" in obj:
                err_obj = obj["error"]
                code_str = err_obj.get("code") if isinstance(err_obj, Mapping) else None
                if isinstance(code_str, str):
                    try:
                        exit_code = EXIT_CODE[ErrorCode(code_str)]
                    except ValueError:
                        exit_code = EXIT_CODE[ErrorCode.ENGINE_UNHEALTHY]
                else:
                    exit_code = EXIT_CODE[ErrorCode.ENGINE_UNHEALTHY]
        return exit_code

    # Local mode
    from illm.config import assert_plain_c_path, load_engine_config

    if args.capture_profile == "engine-r1" and args.capture is None:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "--capture-profile engine-r1 requires --capture <dir>")
    if args.capture is not None:
        assert_plain_c_path(args.capture, label="capture", must_exist=False)

    if temperature == 0.0:
        if top_p != 1.0 or args.top_k != 0:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "greedy decoding (temperature=0.0) requires top_p=1.0 and top_k=0",
            )
        sampling = SamplingSpec(
            mode="greedy",
            temperature=0.0,
            top_k=0,
            top_p=1.0,
            actual_seed=args.seed if args.seed is not None else secrets.randbits(64),
        )
    else:
        sampling = SamplingSpec(
            mode="sample",
            temperature=temperature,
            top_k=args.top_k,
            top_p=top_p,
            actual_seed=args.seed if args.seed is not None else secrets.randbits(64),
        )

    engine_kwargs: dict[str, Any] = {}
    if args.config is not None:
        cfg = load_engine_config(args.config)
        engine_kwargs = cfg.engine_kwargs()
        if args.model is not None:
            engine_kwargs["model"] = (
                "configs/models/v0_2.yaml" if args.model == "illm-v1" else args.model
            )
        if args.device is not None:
            engine_kwargs["device"] = args.device
        if args.kv_mode is not None:
            engine_kwargs["kv_mode"] = args.kv_mode
        if args.batching_mode is not None:
            engine_kwargs["batching_mode"] = args.batching_mode
    else:
        resolved_model = (
            "configs/models/v0_2.yaml"
            if args.model == "illm-v1"
            else (args.model if args.model is not None else "fixture:tiny-decoder")
        )
        eff_kv_mode = args.kv_mode or ("paged" if args.capture is not None else "paged")
        eff_batching = args.batching_mode or (
            "single_request" if eff_kv_mode == "none" else "continuous_sync"
        )
        engine_kwargs = {
            "model": resolved_model,
            "device": args.device or "cpu",
            "kv_mode": eff_kv_mode,
            "batching_mode": eff_batching,
        }

    eff_capture_profile = args.capture_profile
    request_capture: Path | None = None
    if args.capture is not None:
        if eff_capture_profile is None:
            eff_capture_profile = "engine-r1"
        if eff_capture_profile == "request-r0":
            engine_kwargs["capture_profile"] = "request-r0"
            engine_kwargs["capture_path"] = None
            request_capture = args.capture
        elif eff_capture_profile in {"engine-r1", "metrics"}:
            engine_kwargs["capture_profile"] = eff_capture_profile
            engine_kwargs["capture_path"] = args.capture
            request_capture = None
        else:
            engine_kwargs["capture_profile"] = "off"
            engine_kwargs["capture_path"] = None
            request_capture = None
    elif eff_capture_profile is not None:
        engine_kwargs["capture_profile"] = eff_capture_profile
        if eff_capture_profile in {"off", "request-r0"}:
            engine_kwargs["capture_path"] = None

    display_model = args.model or str(engine_kwargs["model"])
    Engine, GenerationRequest, _MetadataChunk, TokenChunk, TerminalChunk = _streaming_api()
    engine = Engine(**engine_kwargs)
    created_ts = int(time.time())
    request_id = f"cmpl-{secrets.token_hex(12)}"
    terminal: Any = None
    stream_iter: Any = None
    timer: threading.Timer | None = None
    deadline_fired = threading.Event()
    accepted_event = threading.Event()
    try:
        if args.deadline_s is not None:
            def _on_deadline() -> None:
                deadline_fired.set()
                if accepted_event.is_set():
                    try:
                        engine.cancel(request_id, "cli-deadline-exceeded")
                    except IllmError:
                        pass

            timer = threading.Timer(float(args.deadline_s), _on_deadline)
            timer.daemon = True
            timer.start()

        request = GenerationRequest(
            model_spec_id=engine.model_spec_id,
            prompt=args.prompt,
            max_new_tokens=args.max_tokens,
            sampling=sampling,
            request_id=request_id,
            capture=request_capture,
            telemetry="metrics",
        )
        stream_iter = iter(engine.stream(request))
        for chunk in stream_iter:
            if chunk.kind == "metadata":
                accepted_event.set()
                if deadline_fired.is_set():
                    try:
                        engine.cancel(request_id, "cli-deadline-exceeded")
                    except IllmError:
                        pass
            elif isinstance(chunk, TokenChunk):
                if args.stream:
                    print(
                        canonical_json_text({
                            "id": request_id,
                            "object": "text_completion",
                            "created": created_ts,
                            "model": display_model,
                            "choices": [{"index": 0, "text": chunk.text_delta, "finish_reason": None}],
                        }),
                        flush=True,
                    )
            elif isinstance(chunk, TerminalChunk):
                terminal = chunk
                if args.stream:
                    res = chunk.result
                    print(
                        canonical_json_text({
                            "id": request_id,
                            "object": "text_completion",
                            "created": created_ts,
                            "model": display_model,
                            "choices": [
                                {
                                    "index": 0,
                                    "text": chunk.final_text_delta,
                                    "finish_reason": _openai_finish(chunk.finish_reason),
                                }
                            ],
                            "usage": {
                                "prompt_tokens": len(res.input_token_ids),
                                "completion_tokens": len(res.output_token_ids),
                                "total_tokens": len(res.input_token_ids) + len(res.output_token_ids),
                            },
                            "illm": {
                                "request_id": res.request_id,
                                "outcome": chunk.outcome,
                                "finish_reason": chunk.finish_reason,
                                "actual_seed": res.actual_seed,
                                "actual_seed_str": str(res.actual_seed),
                                "sampling_spec_digest": res.sampling_spec_digest,
                            },
                        }),
                        flush=True,
                    )
    finally:
        if timer is not None:
            timer.cancel()
        if stream_iter is not None:
            close_fn = getattr(stream_iter, "close", None)
            if callable(close_fn):
                close_fn()
        close_ok = engine.close(timeout=5.0)
        if close_ok is False:
            raise IllmError(ErrorCode.ENGINE_UNHEALTHY, "engine close reported leaked resources")

    if terminal is None:
        raise IllmError(ErrorCode.INTERNAL, "stream ended without a terminal chunk")

    finalize_fn = getattr(engine, "finalize_r1_capture", None)
    r1_manifest = finalize_fn() if callable(finalize_fn) else None
    capture_manifest_digest = (
        terminal.result.capture_manifest_digest
        if terminal.result.capture_manifest_digest is not None
        else (
            str(r1_manifest["manifest_digest"])
            if isinstance(r1_manifest, Mapping) and r1_manifest.get("manifest_digest") is not None
            else None
        )
    )
    if not args.stream:
        res = terminal.result
        print(
            canonical_json_text({
                "id": request_id,
                "object": "text_completion",
                "created": created_ts,
                "model": display_model,
                "choices": [
                    {
                        "index": 0,
                        "text": res.text,
                        "finish_reason": _openai_finish(terminal.finish_reason),
                    }
                ],
                "usage": {
                    "prompt_tokens": len(res.input_token_ids),
                    "completion_tokens": len(res.output_token_ids),
                    "total_tokens": len(res.input_token_ids) + len(res.output_token_ids),
                },
                "illm": {
                    "request_id": res.request_id,
                    "outcome": terminal.outcome,
                    "finish_reason": terminal.finish_reason,
                    "actual_seed": res.actual_seed,
                    "actual_seed_str": str(res.actual_seed),
                    "sampling_spec_digest": res.sampling_spec_digest,
                    "capture_manifest_digest": capture_manifest_digest,
                },
            })
        )
    return _terminal_exit_code(terminal.outcome, terminal.error_code)


def _write_json_atomic(output_path: Path, payload: Mapping[str, Any]) -> None:
    from illm.config import assert_plain_c_path

    plain_out = assert_plain_c_path(output_path, label="output", must_exist=False)
    if plain_out.is_dir():
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "--output cannot be a directory")
    plain_out.parent.mkdir(parents=True, exist_ok=True)
    plain_out = assert_plain_c_path(plain_out, label="output", must_exist=False)
    encoded = canonical_json_bytes(dict(payload)) + b"\n"
    temp_out = plain_out.with_name(f".{plain_out.name}.tmp-{os.getpid()}-{secrets.token_hex(8)}")
    try:
        temp_out.write_bytes(encoded)
        os.replace(temp_out, plain_out)
    finally:
        temp_out.unlink(missing_ok=True)


def _experiment_verify(args: argparse.Namespace) -> int:
    from illm.optimization.selection import verify_experiment_card

    card = verify_experiment_card(args.card)
    print(canonical_json_text(card.to_dict()))
    return 0


def _experiment_verify_skip(args: argparse.Namespace) -> int:
    from illm.optimization.selection import verify_no_candidate_proof

    proof = verify_no_candidate_proof(args.proof)
    print(canonical_json_text(proof.to_dict()))
    return 0


def _benchmark_reproduce(args: argparse.Namespace) -> int:
    from illm.benchmark.study import reproduce_external_gap, run_candidate_study
    from illm.config import assert_plain_c_path, parse_json_in_yaml

    if args.suite is not None and args.engine is not None:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "--suite and --engine cannot be combined")

    plain_study = assert_plain_c_path(args.study, label="study", must_exist=True)
    raw = parse_json_in_yaml(plain_study.read_text(encoding="utf-8"), source=plain_study.name)
    is_external = (
        args.engine is not None
        or "execution_policy" in raw
        or "external_baseline_manifest_digest" in raw
    )
    if is_external:
        result = reproduce_external_gap(
            plain_study,
            engine=args.engine or "all",
            output_dir=args.output,
            reference_config_path=args.reference_config,
            suite_path=args.suite_path,
        )
    else:
        result = run_candidate_study(
            plain_study,
            suite=args.suite or "held-out",
            output_dir=args.output,
            reference_config_path=args.reference_config,
            candidate_config_path=args.candidate_config,
            held_out_suite_path=args.suite_path if args.suite != "tuning" else None,
            tuning_suite_path=args.suite_path if args.suite == "tuning" else None,
            confirmation_runs=args.confirmation_runs,
        )
    print(canonical_json_text(result))
    return 0


def _compare(args: argparse.Namespace) -> int:
    from illm.benchmark.study import compare_captures

    result = compare_captures(
        args.reference_capture,
        args.candidate_capture,
        args.study,
        offline=bool(args.offline),
    )
    if args.output is not None:
        _write_json_atomic(args.output, result)
    print(canonical_json_text(result))
    return 0
