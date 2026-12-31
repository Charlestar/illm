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
