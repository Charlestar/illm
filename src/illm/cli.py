from __future__ import annotations

import argparse
import io
import json
import secrets
import sys
from pathlib import Path
from typing import Any, Mapping, NoReturn, Sequence

from illm.canonical import canonical_json_text
from illm.capture import CaptureBundle
from illm.capture.dispatch import capture_schema, detect_capture_family, open_streaming_capture
from illm.domain.errors import EXIT_CODE, ErrorCode, IllmError
from illm.reference_qualification import reference_source_identity
from illm.release import verify_release_bundle, write_verified_release_state
from illm.replay import replay_events
from illm.toy import run_toy_scheduler


class IllmArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, message)


def _parser() -> IllmArgumentParser:
    parser = IllmArgumentParser(prog="illm")
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("demo")
    demo_subparsers = demo.add_subparsers(dest="demo_name", required=True)
    toy = demo_subparsers.add_parser("toy-scheduler")
    toy.add_argument("--seed", type=int, required=True)
    toy.add_argument("--steps", type=int, required=True)
    toy.add_argument("--capture", type=Path, required=True)

    model = subparsers.add_parser("model")
    model_commands = model.add_subparsers(dest="model_command", required=True)
    inspect = model_commands.add_parser("inspect")
    inspect.add_argument("--model", default="fixture:tiny-decoder")
    validate = model_commands.add_parser("validate")
    model_source = validate.add_mutually_exclusive_group(required=True)
    model_source.add_argument("--model")
    model_source.add_argument("--model-config", type=Path)
    validate.add_argument("--against", choices=("transformers",), required=True)
    validate.add_argument("--device", default="cpu")
    validate.add_argument("--output-directory", type=Path, default=Path("out/v0.1-validation"))

    generate = subparsers.add_parser("generate")
    generate.add_argument("--model", default="fixture:tiny-decoder")
    input_source = generate.add_mutually_exclusive_group(required=True)
    input_source.add_argument("--prompt")
    input_source.add_argument("--input-token-ids", help="JSON integer array, e.g. [1,104,105]")
    generate.add_argument("--max-new-tokens", type=int, default=8)
    generate.add_argument("--sampling-mode", choices=("greedy", "sample"), default="greedy")
    generate.add_argument("--temperature", type=float)
    generate.add_argument("--top-k", type=int, default=0)
    generate.add_argument("--top-p", type=float, default=1.0)
    generate.add_argument("--seed", type=int)
    generate.add_argument("--request-id")
    generate.add_argument("--add-bos", action=argparse.BooleanOptionalAction, default=None)
    generate.add_argument("--device", default="cpu")
    generate.add_argument("--capture", type=Path)
    generate.add_argument("--telemetry", choices=("off", "request", "ops"), default="request")

    replay = subparsers.add_parser("replay")
    replay.add_argument("capture", type=Path)
    replay.add_argument("--mode", choices=("trace", "state", "query", "execute", "what-if"), required=True)
    replay.add_argument("--assert-state-digest", action="store_true")
    replay.add_argument("--request-id")
    replay.add_argument("--step-id", type=int)
    replay.add_argument("--from-checkpoint", type=int)
    replay.add_argument("--at-state-seq", type=int)
    replay.add_argument("--at-timestamp-ns", type=int)
    replay.add_argument("--export-chrome-trace", type=Path)

    release = subparsers.add_parser("release")
    release_subparsers = release.add_subparsers(dest="release_command", required=True)
    verify = release_subparsers.add_parser("verify")
    verify.add_argument("manifest", type=Path)
    verify.add_argument("--output", type=Path)
    verify.add_argument("--require-current-source", action="store_true")
    from illm.api.streaming_cli import add_streaming_commands

    add_streaming_commands(subparsers)
    return parser


def _demo(args: argparse.Namespace) -> int:
    if args.steps < 1:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "--steps must be positive")
    project_root = Path.cwd().resolve()
    result = run_toy_scheduler(
        seed=args.seed,
        steps=args.steps,
        capture_root=args.capture,
        project_root=project_root,
    )
    print("step arrivals selected deferred reason")
    for step in result.steps:
        selected = ",".join(step.plan.selected) or "-"
        deferred = ",".join(item.request_id for item in step.plan.deferred) or "-"
        reasons = ",".join(sorted({item.reason_code for item in step.plan.deferred})) or "-"
        print(f"{step.step_id:>4} {','.join(step.arrivals) or '-':<18} {selected:<10} {deferred:<18} {reasons}")
    print(
        canonical_json_text(
            {
                "capture": str(args.capture.resolve()),
                "completed_requests": len(result.state.completed()),
                "event_count": result.event_count,
                "final_state_digest": result.state.digest,
            }
        )
    )
    return 0


def _export_chrome_trace_output(
    capture_root: Path,
    destination: Path,
    trace_doc: Mapping[str, Any],
) -> str:
    from illm.api.streaming_cli import _plain_output_path, _write_new_json

    resolved_root = capture_root.resolve()
    trace_path = _plain_output_path(destination)
    if trace_path == resolved_root or trace_path.is_relative_to(resolved_root):
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            "--export-chrome-trace cannot modify the immutable capture",
            {"capture": str(resolved_root), "output": str(trace_path)},
        )
    _write_new_json(destination, trace_doc)
    return str(trace_path)


def _print_r0_trace_table(events: Sequence[Mapping[str, Any]]) -> None:
    print("seq kind step request reason")
    for event in events:
        payload = event.get("payload")
        payload_map = payload if isinstance(payload, Mapping) else {}
        seq_no = event.get("producer_seq_no", event.get("seq_no", "-"))
        event_step = payload_map.get("step_id", payload_map.get("arrival_step"))
        req_id = payload_map.get("request_id")
        if req_id is None:
            for key in ("selected_request_ids", "request_ids", "deferred_request_ids"):
                vals = payload_map.get(key)
                if isinstance(vals, (list, tuple)) and vals:
                    req_id = ",".join(str(v) for v in vals)
                    break
        print(
            f"{str(seq_no):>4} {str(event.get('kind', '-')):<28} "
            f"{str(event_step if event_step is not None else '-'):<4} "
            f"{str(req_id if req_id is not None else '-'):<10} "
            f"{str(payload_map.get('reason_code', payload_map.get('reason', '-')))}"
        )


def _engine_r1_replay(args: argparse.Namespace) -> int:
    if args.mode in {"execute", "what-if"}:
        raise IllmError(
            ErrorCode.UNSUPPORTED_SCHEMA,
            f"engine_r1_v1 capture does not support --mode {args.mode}; numerical re-execution and what-if simulation require R2/R3",
            {
                "capture_family": "engine_r1_v1",
                "mode": args.mode,
                "capabilities": ["R0", "R1"],
                "missing": [
                    "numerical_inputs",
                    "RNG_reexecution_inputs",
                    "what_if_contract",
                    "R2",
                    "R3",
                ],
            },
        )
    from illm.capture.engine_r1 import EngineR1CaptureBundle

    bundle = EngineR1CaptureBundle.open(args.capture)
    if args.mode == "trace":
        if args.assert_state_digest:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "--assert-state-digest requires --mode state")
        if (
            args.from_checkpoint is not None
            or args.at_state_seq is not None
            or args.at_timestamp_ns is not None
        ):
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "checkpoint/cursor flags require --mode state or --mode query",
            )
        from illm.observability.trace_export import export_chrome_trace, replay_engine_r0_trace

        trace_result = replay_engine_r0_trace(
            bundle.events,
            manifest=bundle.manifest,
            request_id=args.request_id,
            step_id=args.step_id,
            allow_truncated=True,
        )
        chrome_trace_path: str | None = None
        if args.export_chrome_trace is not None:
            trace_events = (
                bundle.events
                if args.request_id is None and args.step_id is None
                else trace_result.events
            )
            workload_id = (
                bundle.workload.get("workload_id")
                if isinstance(bundle.workload, Mapping)
                else None
            )
            trace_doc = export_chrome_trace(
                trace_events,
                metadata={
                    "bundle_id": bundle.manifest.get("bundle_id") or bundle.manifest.get("manifest_digest"),
                    "workload_id": workload_id,
                    "replay_capability": trace_result.replay_capability,
                },
            )
            chrome_trace_path = _export_chrome_trace_output(
                Path(bundle.root),
                args.export_chrome_trace,
                trace_doc,
            )
        _print_r0_trace_table(trace_result.events)
        summary: dict[str, Any] = {
            "mode": "R0",
            "capture_family": "engine_r1_v1",
            "bundle_id": bundle.manifest.get("bundle_id") or bundle.manifest.get("manifest_digest"),
            "replay_capability": trace_result.replay_capability,
            "privacy_mode": bundle.manifest.get("privacy_mode"),
            "truncated": bool(bundle.manifest.get("truncated", False)),
            "warnings": list(trace_result.warnings),
            "capture_bundle_version": bundle.manifest.get("capture_bundle_version"),
            "finalized": bundle.manifest.get("finalized"),
            "displayed_events": trace_result.displayed_events,
            "total_events": len(bundle.events),
            "events_validated": trace_result.events_validated,
            "clock_domains": list(trace_result.clock_domains),
        }
        if chrome_trace_path is not None:
            summary["chrome_trace_path"] = chrome_trace_path
        print(canonical_json_text(summary))
        return 0

    if args.mode == "state":
        if args.request_id is not None or args.step_id is not None:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "trace filters require --mode trace")
        if args.export_chrome_trace is not None:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "--export-chrome-trace requires --mode trace")
        from illm.replay.engine_r1 import replay_engine_r1
        from illm.replay.query import build_replay_query_model

        target_seq = args.at_state_seq
        if args.at_timestamp_ns is not None:
            qm = build_replay_query_model(bundle)
            cursor = qm.cursor_lookup(
                at_timestamp_ns=args.at_timestamp_ns,
                at_state_seq_no=args.at_state_seq,
            )
            target_seq = int(cursor["state_seq_no"])
        result = replay_engine_r1(
            bundle,
            from_checkpoint_seq=args.from_checkpoint,
            at_state_seq_no=target_seq,
            assert_digests=bool(args.assert_state_digest),
        )
        summary = result.to_dict()
        summary["capture_family"] = "engine_r1_v1"
        summary["bundle_id"] = bundle.manifest.get("bundle_id") or bundle.manifest.get("manifest_digest")
        summary["privacy_mode"] = bundle.manifest.get("privacy_mode")
        summary["request_count"] = len(result.state.requests)
        summary["active_batch_size"] = len(result.state.queues.active)
        print(canonical_json_text(summary))
        return 0

    # args.mode == "query"
    if args.export_chrome_trace is not None:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "--export-chrome-trace requires --mode trace")
    if args.from_checkpoint is not None:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "--from-checkpoint requires --mode state")
    if args.assert_state_digest:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "--assert-state-digest requires --mode state")
    from illm.replay.query import build_replay_query_model

    qm = build_replay_query_model(bundle)
    payload = qm.to_dict()
    if args.at_timestamp_ns is not None or args.at_state_seq is not None:
        payload["cursor"] = qm.cursor_lookup(
            at_timestamp_ns=args.at_timestamp_ns,
            at_state_seq_no=args.at_state_seq,
        )
    if args.request_id is not None:
        req_id = str(args.request_id)
        requests_map = payload.get("requests", {})
        if isinstance(requests_map, Mapping):
            payload["requests"] = {
                key: value for key, value in requests_map.items() if key == req_id
            }
        kv_timeline = payload.get("kv_timeline", [])
        if isinstance(kv_timeline, list):
            payload["kv_timeline"] = [
                item for item in kv_timeline if isinstance(item, Mapping) and item.get("request_id") == req_id
            ]
        causal_links = payload.get("causal_links", [])
        if isinstance(causal_links, list):
            payload["causal_links"] = [
                item for item in causal_links if isinstance(item, Mapping) and item.get("request_id") == req_id
            ]
        steps_list = payload.get("steps", [])
        if isinstance(steps_list, list):
            filtered_steps: list[Any] = []
            for step_item in steps_list:
                if not isinstance(step_item, Mapping):
                    continue
                if any(
                    req_id in (step_item.get(k) or ())
                    for k in (
                        "selected_request_ids",
                        "deferred_request_ids",
                        "prefill_request_ids",
                        "decode_request_ids",
                    )
                ):
                    filtered_steps.append(step_item)
            payload["steps"] = filtered_steps
    if args.step_id is not None:
        steps_list = payload.get("steps", [])
        if isinstance(steps_list, list):
            payload["steps"] = [
                item for item in steps_list if isinstance(item, Mapping) and item.get("step_id") == args.step_id
            ]
        kv_timeline = payload.get("kv_timeline", [])
        if isinstance(kv_timeline, list):
            payload["kv_timeline"] = [
                item for item in kv_timeline if isinstance(item, Mapping) and item.get("step_id") == args.step_id
            ]
    if args.request_id is not None or args.step_id is not None:
        payload["filters"] = {"request_id": args.request_id, "step_id": args.step_id}
    print(canonical_json_text(payload))
    return 0


def _schedule_r0_replay(args: argparse.Namespace) -> int:
    if args.mode != "trace":
        raise IllmError(
            ErrorCode.UNSUPPORTED_SCHEMA,
            f"schedule_r0_v1 capture supports R0 trace only, not --mode {args.mode}",
            {
                "capture_family": "schedule_r0_v1",
                "mode": args.mode,
                "capabilities": ["R0"],
                "missing": [
                    "EngineCheckpointV1",
                    "state_deltas",
                    "numerical_inputs",
                    "RNG_reexecution_inputs",
                    "what_if_contract",
                ],
            },
        )
    if (
        args.assert_state_digest
        or args.from_checkpoint is not None
        or args.at_state_seq is not None
        or args.at_timestamp_ns is not None
    ):
        raise IllmError(
            ErrorCode.UNSUPPORTED_SCHEMA,
            "schedule_r0_v1 capture has no R1 checkpoint or state delta stream",
            {
                "capture_family": "schedule_r0_v1",
                "capabilities": ["R0"],
                "missing": ["EngineCheckpointV1", "state_deltas"],
            },
        )
    from illm.capture.schedule import ScheduleCaptureBundle
    from illm.observability.trace_export import export_chrome_trace, replay_engine_r0_trace

    bundle = ScheduleCaptureBundle.open(args.capture)
    trace_result = replay_engine_r0_trace(
        bundle.events,
        manifest=bundle.manifest,
        request_id=args.request_id,
        step_id=args.step_id,
        allow_truncated=True,
    )
    chrome_trace_path: str | None = None
    if args.export_chrome_trace is not None:
        trace_events = (
            bundle.events
            if args.request_id is None and args.step_id is None
            else trace_result.events
        )
        trace_doc = export_chrome_trace(
            trace_events,
            metadata={
                "workload_id": bundle.manifest.get("workload_id"),
                "capture_schema_version": bundle.manifest.get("capture_schema_version"),
                "replay_capability": trace_result.replay_capability,
            },
        )
        chrome_trace_path = _export_chrome_trace_output(
            Path(bundle.root),
            args.export_chrome_trace,
            trace_doc,
        )
    _print_r0_trace_table(trace_result.events)
    summary: dict[str, Any] = {
        "mode": "R0",
        "capture_family": "schedule_r0_v1",
        "capture_schema_version": bundle.manifest.get("capture_schema_version"),
        "workload_id": bundle.manifest.get("workload_id"),
        "replay_capability": trace_result.replay_capability,
        "warnings": list(trace_result.warnings),
        "displayed_events": trace_result.displayed_events,
        "total_events": len(bundle.events),
        "events_validated": trace_result.events_validated,
        "clock_domains": list(trace_result.clock_domains),
    }
    if chrome_trace_path is not None:
        summary["chrome_trace_path"] = chrome_trace_path
    print(canonical_json_text(summary))
    return 0


def _replay(args: argparse.Namespace) -> int:
    family = detect_capture_family(args.capture)
    if family == "engine_r1_v1":
        return _engine_r1_replay(args)
    if family == "schedule_r0_v1":
        return _schedule_r0_replay(args)

    schema = capture_schema(args.capture)
    if (
        args.from_checkpoint is not None
        or args.at_state_seq is not None
        or args.at_timestamp_ns is not None
    ):
        raise IllmError(
            ErrorCode.UNSUPPORTED_SCHEMA,
            "checkpoint/cursor flags require engine_r1_v1 capture",
            {"capture_family": family, "capture_schema_version": schema},
        )
    if schema in {2, 3}:
        if args.mode != "trace" or args.assert_state_digest or args.step_id is not None:
            raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "stateful V0.2 capture supports R0 trace only",
                            {"capabilities": ["R0"], "missing": ["control_checkpoint", "state_deltas", "numerical_inputs", "RNG_reexecution_inputs"]})
        streaming = open_streaming_capture(args.capture)
        if args.export_chrome_trace is not None:
            _export_chrome_trace_output(
                Path(streaming.root),
                args.export_chrome_trace,
                streaming.chrome_trace(),
            )
        request_id = args.request_id or str(streaming.manifest["request_id"])
        print(canonical_json_text(streaming.request_story(request_id)))
        return 0
    if args.export_chrome_trace is not None:
        raise IllmError(
            ErrorCode.UNSUPPORTED_SCHEMA,
            "--export-chrome-trace is not supported for legacy toy/reference captures",
            {"capture_family": family, "capture_schema_version": schema},
        )
    if schema == 1:
        if args.mode not in {"trace", "state"}:
            raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "reference capture has no numerical or what-if replay",
                            {"capabilities": ["R0", "R1_REFERENCE"], "missing": ["numerical_inputs", "RNG_reexecution_inputs", "scheduler_simulation"]})
        return _reference_replay(args)
    if args.mode not in {"trace", "state"}:
        raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "toy capture has no numerical or what-if replay",
                        {"capabilities": ["R0", "R1_TOY"], "missing": ["model_execution", "numerical_inputs", "what_if_contract"]})
    bundle = CaptureBundle.open(args.capture)
    if args.mode == "trace":
        print("seq kind step request reason")
        displayed_events = 0
        for event in bundle.events:
            payload = event.payload
            if args.request_id and payload.get("request_id") != args.request_id:
                continue
            event_step = payload.get("step_id", payload.get("arrival_step"))
            if args.step_id is not None and event_step != args.step_id:
                continue
            displayed_events += 1
            print(
                f"{event.seq_no:>4} {event.kind.wire_name:<28} "
                f"{str(event_step if event_step is not None else '-'):<4} "
                f"{str(payload.get('request_id', '-')):<10} "
                f"{str(payload.get('reason_code', '-'))}"
            )
        print(
            canonical_json_text(
                {"mode": "R0", "displayed_events": displayed_events, "total_events": len(bundle.events)}
            )
        )
        return 0

    if args.request_id or args.step_id is not None:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "trace filters require --mode trace")

    expected_by_step = {int(item["step_id"]): item for item in bundle.expected_step_digests}
    state = replay_events(bundle.initial_state, bundle.events, bundle.expected_step_digests)
    expected_final = str(bundle.manifest["final_state_digest"])
    if args.assert_state_digest and state.digest != expected_final:
        raise IllmError(
            ErrorCode.REPLAY_DIVERGED,
            "final state digest does not match capture",
            {"expected": expected_final, "actual": state.digest},
        )
    print(
        canonical_json_text(
            {
                "mode": "R1_TOY",
                "asserted": bool(args.assert_state_digest),
                "steps": len(expected_by_step),
                "final_state_digest": state.digest,
            }
        )
    )
    return 0


def _reference_replay(args: argparse.Namespace) -> int:
    from illm.capture.reference import ReferenceCaptureBundle

    bundle = ReferenceCaptureBundle.open(args.capture)
    if args.mode == "trace":
        print("seq kind output_position op")
        displayed = 0
        for event in bundle.events:
            if args.request_id and event.payload["request_id"] != args.request_id:
                continue
            if args.step_id is not None and event.payload.get("output_position") != args.step_id:
                continue
            displayed += 1
            print(f"{event.seq_no:>4} {event.kind.wire_name:<28} "
                  f"{str(event.payload.get('output_position', '-')):<4} {event.payload.get('op_name', '-')}")
        print(canonical_json_text({"mode": "R0", "displayed_events": displayed, "total_events": len(bundle.events),
                                   "capture_schema_version": 1, "privacy_mode": "metadata_only"}))
        return 0
    if args.request_id or args.step_id is not None:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "trace filters require --mode trace")
    # open() has already replayed every control transition and compared every
    # recorded state. This is never a numerical model rerun (R2 is unsupported).
    print(canonical_json_text({"mode": "R1_REFERENCE", "asserted": bool(args.assert_state_digest),
                               "numerical_reexecution": False, "final_state_digest": bundle.manifest["final_state_digest"],
                               "status": bundle.final_state["status"], "output_tokens": bundle.final_state["output_tokens"],
                               "rng_draws_consumed": bundle.final_state["rng_draws_consumed"]}))
    return 0


def _model(args: argparse.Namespace) -> int:
    if args.model_command == "inspect":
        from illm.model.loader import inspect_model

        print(canonical_json_text(inspect_model(args.model)))
        return 0
    from illm.model.validation import validate_model

    result = validate_model(args.model_config if args.model_config is not None else args.model,
                            device=args.device, output_directory=args.output_directory)
    print(canonical_json_text(result))
    return 0 if result["status"] == "pass" else EXIT_CODE[ErrorCode.ORACLE_DIVERGED]


def _generate(args: argparse.Namespace) -> int:
    from illm.engine import Engine, GenerationRequest
    from illm.sampling import SamplingSpec

    ids = None
    if args.input_token_ids is not None:
        value = json.loads(args.input_token_ids)
        if not isinstance(value, list) or any(type(token) is not int or token < 0 for token in value):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "--input-token-ids must be a JSON array of nonnegative integers")
        ids = tuple(value)
    sampling = SamplingSpec(mode=args.sampling_mode,
                            temperature=args.temperature if args.temperature is not None else (1.0 if args.sampling_mode == "sample" else 0.0),
                            top_k=args.top_k, top_p=args.top_p, actual_seed=args.seed if args.seed is not None else secrets.randbits(64))
    request_options = {"request_id": args.request_id} if args.request_id is not None else {}
    request = GenerationRequest(model=args.model, prompt=args.prompt, input_token_ids=ids,
                                max_new_tokens=args.max_new_tokens, sampling=sampling, add_bos=args.add_bos,
                                capture=args.capture, telemetry=args.telemetry, **request_options)
    engine = Engine(args.model, device=args.device)
    try:
        result = engine.generate(request)
        print(canonical_json_text(result.to_dict()))
        return 0
    finally:
        engine.close()


def _release_verify(args: argparse.Namespace) -> int:
    if args.require_current_source:
        from illm.release import _artifact_json
        from illm.stateful_qualification import stateful_source_identity

        header = _artifact_json(args.manifest)
        schema_ver = header.get("schema_version")
        if type(schema_ver) is not int or schema_ver not in {1, 2, 3, 4}:
            raise IllmError(
                ErrorCode.UNSUPPORTED_SCHEMA,
                "current-source CLI verification requires release schema1, schema2, schema3, or schema4",
            )
        expected_source = (
            stateful_source_identity(Path.cwd())
            if schema_ver in {3, 4}
            else reference_source_identity(Path.cwd())
        )
        result = verify_release_bundle(
            args.manifest,
            expected_source_identity=expected_source,
        )
    else:
        result = verify_release_bundle(args.manifest)
    if args.output:
        write_verified_release_state(result, args.output)
    print(canonical_json_text(result))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    # Canonical JSON is UTF-8, including redirected Windows consoles whose
    # inherited code page may otherwise reject generated Unicode characters.
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors="strict")
    try:
        args = _parser().parse_args(argv)
        from illm.api.streaming_cli import dispatch

        streaming_result = dispatch(args)
        if streaming_result is not None:
            return streaming_result
        if args.command == "demo":
            return _demo(args)
        if args.command == "replay":
            return _replay(args)
        if args.command == "model":
            return _model(args)
        if args.command == "generate":
            return _generate(args)
        if args.command == "release" and args.release_command == "verify":
            return _release_verify(args)
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "unsupported command")
    except IllmError as exc:
        print(json.dumps(exc.to_dict(), ensure_ascii=False, sort_keys=True), file=sys.stderr)
        return exc.exit_code
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        from illm.engine.facade import as_illm_error
        from illm.model.spec import ModelError
        from illm.sampling import SamplingError

        error = as_illm_error(exc) if isinstance(exc, (ModelError, SamplingError, ImportError, RuntimeError)) else IllmError(ErrorCode.INVALID_ARGUMENT, str(exc))
        print(json.dumps(error.to_dict(), ensure_ascii=False, sort_keys=True), file=sys.stderr)
        return error.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
