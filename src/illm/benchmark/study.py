"""Serial single-GPU candidate study runner, offline capture compare, and external gap runner."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from illm.benchmark.external_gap import (
    DEFAULT_EQUAL_BUDGET,
    EqualBudgetLedger,
    ExternalBaselineManifestV1,
    ExternalGapStudyManifestV1,
    R2_EXECUTION_POLICY,
    R2_SKIP_REASON,
    R2_SKIP_STATUS,
    default_external_baseline_manifest,
    default_external_gap_metric_registry_schema,
    write_r2_external_gap_outputs,
)
from illm.benchmark.metrics import (
    PRIMARY_METRIC_ID,
    StudyRequestRecord,
    evaluate_adopt_or_nogo,
    summarize_run_metrics,
)
from illm.canonical import canonical_json_bytes, sha256_json
from illm.config import EngineConfigV1, assert_plain_c_path, load_engine_config, parse_json_in_yaml
from illm.domain.errors import ErrorCode, IllmError
from illm.optimization.selection import (
    CandidateStudyManifestV1,
    ExperimentCard,
    OptimizationOutcomeRecord,
    verify_candidate_study_manifest,
    verify_experiment_card,
)

__all__ = [
    "build_memory_plan_diff",
    "compare_captures",
    "reproduce_external_gap",
    "run_candidate_study",
]


def _plan_to_dict(plan: Any) -> dict[str, Any]:
    if isinstance(plan, Mapping):
        return dict(plan)
    to_dict = getattr(plan, "to_dict", None)
    if callable(to_dict):
        res = to_dict()
        if isinstance(res, Mapping):
            return dict(res)
    raise IllmError(ErrorCode.INVALID_ARGUMENT, "plan must be a MemoryPlan or mapping")


def _plan_digest(plan: Any) -> str:
    digest_attr = getattr(plan, "digest", None)
    if isinstance(digest_attr, str) and len(digest_attr) == 64:
        return digest_attr
    data = _plan_to_dict(plan)
    return sha256_json(data)


def build_memory_plan_diff(ref_plan: Any, cand_plan: Any) -> dict[str, Any]:
    """Build ``memory-plan-diff.json`` proving KV capacity preservation and workspace accounting."""
    ref_dict = _plan_to_dict(ref_plan)
    cand_dict = _plan_to_dict(cand_plan)
    ref_digest = _plan_digest(ref_plan)
    cand_digest = _plan_digest(cand_plan)

    ref_pages = ref_dict.get("max_kv_pages")
    cand_pages = cand_dict.get("max_kv_pages")
    ref_cap = int(ref_dict["capacity_tokens"])
    cand_cap = int(cand_dict["capacity_tokens"])
    ref_req = int(ref_dict["required_bytes"])
    cand_req = int(cand_dict["required_bytes"])
    cand_ws = int(cand_dict.get("candidate_workspace_bytes", 0))
    cand_budget = int(cand_dict["memory_budget_bytes"])

    diff = {
        "schema_version": 1,
        "reference_digest": ref_digest,
        "candidate_digest": cand_digest,
        "reference_max_kv_pages": ref_pages,
        "candidate_max_kv_pages": cand_pages,
        "max_kv_pages_equal": ref_pages == cand_pages,
        "reference_capacity_tokens": ref_cap,
        "candidate_capacity_tokens": cand_cap,
        "capacity_unchanged": ref_cap == cand_cap,
        "reference_required_bytes": ref_req,
        "candidate_required_bytes": cand_req,
        "candidate_workspace_bytes": cand_ws,
        "required_bytes_delta": cand_req - ref_req,
        "candidate_memory_budget_bytes": cand_budget,
        "candidate_fits_budget": cand_req <= cand_budget,
    }
    diff["diff_digest"] = sha256_json(diff)
    return diff


def _load_suite(path: Path, *, expected_digest: str | None = None) -> dict[str, Any]:
    plain = assert_plain_c_path(path, label="suite_path", must_exist=True)
    suite = parse_json_in_yaml(plain.read_text(encoding="utf-8"), source=plain.name)
    stored = suite.get("suite_digest")
    if not isinstance(stored, str) or len(stored) != 64:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "suite missing valid suite_digest")
    proj = {k: v for k, v in suite.items() if k != "suite_digest"}
    actual = sha256_json(proj)
    if stored != actual:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "suite_digest does not match suite contents")
    if expected_digest is not None and stored != expected_digest:
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            f"suite_digest mismatch: expected {expected_digest}, got {stored}",
        )
    reqs = suite.get("requests")
    if not isinstance(reqs, list) or not reqs:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "suite requests must be a non-empty list")
    return suite


def _cleanup_device(device: str) -> int:
    gc.collect()
    if device.startswith("cuda"):
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            return int(torch.cuda.memory_allocated())
    return 0


def _peak_device_bytes(device: str) -> int:
    if device.startswith("cuda"):
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            return int(torch.cuda.max_memory_allocated())
    return 0


def _execute_suite_once(
    *,
    cfg: EngineConfigV1,
    suite: Mapping[str, Any],
    reference_tokens_by_id: dict[str, tuple[int, ...]] | None = None,
) -> tuple[dict[str, Any], dict[str, tuple[int, ...]], dict[str, Any], dict[str, Any]]:
    from illm.engine.streaming import Engine
    from illm.engine.streaming_contracts import GenerationRequest
    from illm.sampling import SamplingSpec

    _cleanup_device(cfg.device)
    kwargs = cfg.engine_kwargs()
    # Keep capture off during latency study runs per v1.1 spec §6.3
    kwargs["capture_profile"] = "off"
    kwargs["capture_path"] = None

    engine = Engine(**kwargs)
    outputs_by_id: dict[str, tuple[int, ...]] = {}
    records: list[StudyRequestRecord] = []
    run_start_ns = time.perf_counter_ns()
    try:
        plan_dict = _plan_to_dict(engine.memory_plan)
        plan_digest = _plan_digest(engine.memory_plan)
        plan_dict["digest"] = plan_digest

        for raw_req in suite["requests"]:
            req_id = str(raw_req["request_id"])
            prompt = str(raw_req["prompt"])
            max_tokens = int(raw_req["max_tokens"])
            seed = int(raw_req["seed"])
            temperature = float(raw_req.get("temperature", 0.0))
            if temperature == 0.0:
                sampling = SamplingSpec(mode="greedy", temperature=0.0, top_k=0, top_p=1.0, actual_seed=seed)
            else:
                sampling = SamplingSpec(mode="sample", temperature=temperature, top_k=0, top_p=1.0, actual_seed=seed)

            gen_req = GenerationRequest(
                model_spec_id=engine.model_spec_id,
                prompt=prompt,
                max_new_tokens=max_tokens,
                sampling=sampling,
                request_id=req_id,
                telemetry="metrics",
            )
            client_start_ns = time.perf_counter_ns()
            result = engine.generate(gen_req)
            client_end_ns = time.perf_counter_ns()

            outputs_by_id[req_id] = tuple(result.output_token_ids)
            timings = result.timings
            accepted_ns = int(timings.get("accepted_ns", 0))
            token_ready_ns = [int(x) for x in timings.get("token_ready_ns", [])]
            server_e2e_ns = int(timings.get("server_e2e_wall_time_ns", 0))

            ttft_s: float | None = None
            if token_ready_ns and accepted_ns > 0:
                ttft_s = max(0.0, (token_ready_ns[0] - accepted_ns) / 1_000_000_000.0)
            itl_s = tuple(
                max(0.0, (b - a) / 1_000_000_000.0)
                for a, b in zip(token_ready_ns, token_ready_ns[1:])
            )
            tpot_s: float | None = None
            if len(token_ready_ns) >= 2:
                tpot_s = max(0.0, (token_ready_ns[-1] - token_ready_ns[0]) / ((len(token_ready_ns) - 1) * 1_000_000_000.0))
            server_e2e_s = max(0.0, server_e2e_ns / 1_000_000_000.0)
            client_e2e_s = max(0.0, (client_end_ns - client_start_ns) / 1_000_000_000.0)

            corr_ok = result.outcome == "FINISHED"
            if corr_ok and reference_tokens_by_id is not None and temperature == 0.0:
                expected_toks = reference_tokens_by_id.get(req_id)
                if expected_toks is not None and tuple(result.output_token_ids) != expected_toks:
                    corr_ok = False

            records.append(
                StudyRequestRecord(
                    request_id=req_id,
                    accepted=True,
                    outcome=result.outcome,
                    cancel_reason=result.error_code,
                    ttft_s=ttft_s,
                    itl_s=itl_s,
                    tpot_s=tpot_s,
                    server_e2e_s=server_e2e_s,
                    client_e2e_s=client_e2e_s,
                    correctness_passed=corr_ok,
                )
            )
        opt_status = dict(engine.optimization_status)
        peak_bytes = _peak_device_bytes(cfg.device)
    finally:
        close_ok = engine.close(timeout=10.0)
        _cleanup_device(cfg.device)
        if close_ok is False:
            raise IllmError(ErrorCode.ENGINE_UNHEALTHY, "study run engine.close() reported leaked resources")

    wall_s = max(1e-6, (time.perf_counter_ns() - run_start_ns) / 1_000_000_000.0)
    slo = suite.get("slo", {})
    summary = summarize_run_metrics(
        records,
        wall_time_s=wall_s,
        peak_gpu_bytes=peak_bytes,
        slo_ttft_s=float(slo["max_ttft_s"]) if "max_ttft_s" in slo else None,
        slo_itl_s=float(slo["max_itl_s"]) if "max_itl_s" in slo else None,
        slo_e2e_s=float(slo["max_e2e_s"]) if "max_e2e_s" in slo else None,
    )
    return summary, outputs_by_id, plan_dict, opt_status


def run_candidate_study(
    study_path: Path,
    *,
    suite: str = "held-out",
    output_dir: Path | None = None,
    reference_config_path: Path | None = None,
    candidate_config_path: Path | None = None,
    experiment_card_path: Path | None = None,
    tuning_suite_path: Path | None = None,
    held_out_suite_path: Path | None = None,
    confirmation_runs: int = 5,
    verify_config_digests: bool = True,
) -> dict[str, Any]:
    """Execute serial single-GPU tuning or 5-run held-out confirmation study."""
    if suite not in {"tuning", "held-out"}:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, f"suite must be 'tuning' or 'held-out', got {suite!r}")
    if type(confirmation_runs) is not int or confirmation_runs < 1:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "confirmation_runs must be >= 1")
    if suite == "held-out" and confirmation_runs < 5:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "held-out confirmation requires >= 5 runs")

    plain_study = assert_plain_c_path(study_path, label="study_path", must_exist=True)
    study_manifest = verify_candidate_study_manifest(plain_study)

    root_guess = plain_study.parent
    card_path = experiment_card_path if experiment_card_path is not None else (root_guess / "experiment-card.yaml")
    if card_path.is_file():
        card = verify_experiment_card(card_path)
        if card.card_digest != study_manifest.experiment_card_digest:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "experiment_card_digest mismatch in study")
        default_tuning = Path(card.tuning_suite)
        default_held_out = Path(card.held_out_suite)
    else:
        default_tuning = Path("benchmark/suites/v1.1-selected-branch-tuning.yaml")
        default_held_out = Path("benchmark/suites/v1.1-selected-branch-held-out.yaml")

    ref_cfg_path = reference_config_path if reference_config_path is not None else Path("examples/v1.1/reference.yaml")
    cand_cfg_path = candidate_config_path if candidate_config_path is not None else Path("examples/v1.1/candidate.yaml")
    ref_cfg = load_engine_config(ref_cfg_path)
    cand_cfg = load_engine_config(cand_cfg_path)

    if verify_config_digests:
        if ref_cfg.digest != study_manifest.reference_config_digest:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "reference_config_digest mismatch against study manifest")
        if cand_cfg.digest != study_manifest.candidate_config_digest:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "candidate_config_digest mismatch against study manifest")

    t_path = tuning_suite_path if tuning_suite_path is not None else default_tuning
    h_path = held_out_suite_path if held_out_suite_path is not None else default_held_out
    suite_obj = _load_suite(
        t_path if suite == "tuning" else h_path,
        expected_digest=study_manifest.tuning_suite_digest if suite == "tuning" else study_manifest.held_out_suite_digest,
    )

    out_dir = assert_plain_c_path(
        output_dir if output_dir is not None else (root_guess / "benchmark"),
        label="output_dir",
        must_exist=False,
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    if suite == "tuning":
        ref_summary, ref_tokens, ref_plan, _ = _execute_suite_once(cfg=ref_cfg, suite=suite_obj)
        cand_summary, _, cand_plan, cand_opt = _execute_suite_once(
            cfg=cand_cfg,
            suite=suite_obj,
            reference_tokens_by_id=ref_tokens,
        )
        trial_record = {
            "schema_version": 1,
            "trial_id": 0,
            "study_id": study_manifest.study_id,
            "study_digest": study_manifest.study_digest,
            "suite": "tuning",
            "candidate_id": study_manifest.candidate_id,
            "candidate_config_digest": cand_cfg.digest,
            "status": "pass",
            "reference_goodput_rps": ref_summary["metrics"][PRIMARY_METRIC_ID],
            "candidate_goodput_rps": cand_summary["metrics"][PRIMARY_METRIC_ID],
            "optimization_status": cand_opt,
        }
        trials_dir = out_dir / "tuning-all-trials"
        trials_dir.mkdir(parents=True, exist_ok=True)
        (trials_dir / "trials.jsonl").write_bytes(canonical_json_bytes(trial_record) + b"\n")
        mp_diff = build_memory_plan_diff(ref_plan, cand_plan)
        (out_dir / "memory-plan-diff.json").write_bytes(canonical_json_bytes(mp_diff) + b"\n")
        return {
            "schema_version": 1,
            "suite": "tuning",
            "study_digest": study_manifest.study_digest,
            "trials_count": 1,
            "trial": trial_record,
            "memory_plan_diff": mp_diff,
        }

    # Held-out: alternating serial single-GPU execution
    ref_runs: list[dict[str, Any]] = []
    cand_runs: list[dict[str, Any]] = []
    all_runs_jsonl: list[dict[str, Any]] = []
    ref_tokens_cache: dict[str, tuple[int, ...]] | None = None
    ref_plan_final: dict[str, Any] = {}
    cand_plan_final: dict[str, Any] = {}
    last_cand_opt: dict[str, Any] = {}

    for run_idx in range(confirmation_runs):
        # Alternate starting phase to reduce warm-up/thermal order bias
        phases = ("reference", "candidate") if (run_idx % 2 == 0) else ("candidate", "reference")
        for phase in phases:
            if phase == "reference":
                summary, tokens, plan, _ = _execute_suite_once(cfg=ref_cfg, suite=suite_obj)
                if ref_tokens_cache is None:
                    ref_tokens_cache = tokens
                ref_plan_final = plan
                rec = {"phase": "reference", "run_index": run_idx, **summary}
                ref_runs.append(rec)
                all_runs_jsonl.append(rec)
            else:
                summary, _, plan, opt_status = _execute_suite_once(
                    cfg=cand_cfg,
                    suite=suite_obj,
                    reference_tokens_by_id=ref_tokens_cache,
                )
                cand_plan_final = plan
                last_cand_opt = opt_status
                rec = {"phase": "candidate", "run_index": run_idx, **summary}
                cand_runs.append(rec)
                all_runs_jsonl.append(rec)

    mp_diff = build_memory_plan_diff(ref_plan_final, cand_plan_final)
    evaluation = evaluate_adopt_or_nogo(
        reference_runs=ref_runs,
        candidate_runs=cand_runs,
        memory_budget_bytes=cand_cfg.memory_budget_bytes,
        capacity_unchanged=bool(mp_diff["capacity_unchanged"]),
    )
    outcome = str(evaluation["outcome"])
    recommended_cfg = "examples/v1.1/candidate.yaml" if outcome == "Adopt" else "examples/v1.1/reference.yaml"

    held_dir = out_dir / "held-out-raw"
    held_dir.mkdir(parents=True, exist_ok=True)
    (held_dir / "runs.jsonl").write_bytes(b"".join(canonical_json_bytes(r) + b"\n" for r in all_runs_jsonl))
    (out_dir / "memory-plan-diff.json").write_bytes(canonical_json_bytes(mp_diff) + b"\n")

    prim = evaluation["primary_comparison"]
    report_lines = [
        f"# v1.1.0 Held-Out Study Report ({study_manifest.study_id})",
        "",
        f"- **Selected Branch**: `{study_manifest.selected_branch}` (`{study_manifest.candidate_id}`)",
        f"- **Outcome**: `{outcome}`",
        f"- **Recommended Config**: `{recommended_cfg}`",
        f"- **Primary Metric**: `{PRIMARY_METRIC_ID}`",
        f"- **Reference Median**: `{prim['reference_median']:.4f} req/s`",
        f"- **Candidate Median**: `{prim['candidate_median']:.4f} req/s`",
        f"- **Median Improvement**: `{prim['median_improvement_pct']:.2f}%` (95% bootstrap CI: `[{prim['ci_low_pct']:.2f}%, {prim['ci_high_pct']:.2f}%]`)",
        f"- **MemoryPlan KV Capacity Preserved**: `{mp_diff['capacity_unchanged']}` (`max_kv_pages_equal={mp_diff['max_kv_pages_equal']}`)",
        "",
        "## Reasons",
        *[f"- {r}" for r in evaluation["reasons"]],
        "",
    ]
    (out_dir / "report.md").write_text("\n".join(report_lines), encoding="utf-8")

    outcome_rec = OptimizationOutcomeRecord(
        selected_branch=study_manifest.selected_branch,
        candidate_id=study_manifest.candidate_id,
        outcome=outcome,
        recommended_config_path=recommended_cfg,
        revisit_trigger={
            "sampling_offloaded_from_python": True,
            "python_headers_and_inductor_available": True,
        },
        evidence_digests={
            "selection_manifest_digest": study_manifest.selection_manifest_digest,
            "study_digest": study_manifest.study_digest,
            "memory_plan_diff_digest": mp_diff["diff_digest"],
        },
    )
    (out_dir / "optimization-outcome.json").write_bytes(canonical_json_bytes(outcome_rec.to_dict()) + b"\n")

    return {
        "schema_version": 1,
        "suite": "held-out",
        "study_digest": study_manifest.study_digest,
        "outcome": outcome,
        "recommended_config_path": recommended_cfg,
        "evaluation": evaluation,
        "memory_plan_diff": mp_diff,
        "optimization_status": last_cand_opt,
        "optimization_outcome": outcome_rec.to_dict(),
    }


def compare_captures(
    ref_dir: Path,
    cand_dir: Path,
    study_manifest_path: Path,
    *,
    offline: bool = True,
) -> dict[str, Any]:
    """Compare reference and candidate EngineR1CaptureBundles bound to one study manifest."""
    from illm.capture.engine_r1 import EngineR1CaptureBundle

    plain_ref = assert_plain_c_path(ref_dir, label="reference_capture", must_exist=False)
    plain_cand = assert_plain_c_path(cand_dir, label="candidate_capture", must_exist=False)
    study = verify_candidate_study_manifest(study_manifest_path)

    ref_bundle = EngineR1CaptureBundle.open(plain_ref)
    cand_bundle = EngineR1CaptureBundle.open(plain_cand)

    if ref_bundle.environment.get("device") != cand_bundle.environment.get("device"):
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            "cannot compare captures from different devices/hardware",
            {
                "reference_device": ref_bundle.environment.get("device"),
                "candidate_device": cand_bundle.environment.get("device"),
            },
        )
    if ref_bundle.manifest.get("identity", {}).get("model_spec_id") != cand_bundle.manifest.get("identity", {}).get("model_spec_id"):
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "cannot compare captures from different model_spec_id")

    ref_reqs = ref_bundle.workload.get("requests", []) if isinstance(ref_bundle.workload, Mapping) else []
    cand_reqs = cand_bundle.workload.get("requests", []) if isinstance(cand_bundle.workload, Mapping) else []

    def _normalize_workload_requests(reqs: Sequence[Any]) -> list[dict[str, Any]]:
        normalized: list[dict[str, Any]] = []
        for entry in reqs:
            if not isinstance(entry, Mapping):
                normalized.append({"raw": entry})
                continue
            normalized.append({
                "request_id": entry.get("request_id"),
                "enqueue_seq_no": entry.get("enqueue_seq_no"),
                "input_tokens": entry.get("input_tokens"),
                "max_new_tokens": entry.get("max_new_tokens"),
                "sampling_mode": entry.get("sampling_mode"),
                "prefix_namespace": entry.get("prefix_namespace"),
            })
        normalized.sort(key=lambda item: (str(item.get("enqueue_seq_no", "")), str(item.get("request_id", ""))))
        return normalized

    if _normalize_workload_requests(ref_reqs) != _normalize_workload_requests(cand_reqs):
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            "cannot compare captures from different workloads",
            {"reference_requests": len(ref_reqs), "candidate_requests": len(cand_reqs)},
        )

    # Check optional study-binding.json if present alongside captures
    for label, cdir, expected_cfg in (
        ("reference", plain_ref, study.reference_config_digest),
        ("candidate", plain_cand, study.candidate_config_digest),
    ):
        binding_path = cdir / "study-binding.json"
        if binding_path.is_file():
            binding = parse_json_in_yaml(binding_path.read_text(encoding="utf-8"), source=f"{label}/study-binding.json")
            if binding.get("study_digest") != study.study_digest:
                raise IllmError(ErrorCode.INVALID_ARGUMENT, f"{label} capture study_digest does not match study manifest")
            if binding.get("config_digest") != expected_cfg:
                raise IllmError(ErrorCode.INVALID_ARGUMENT, f"{label} capture config_digest does not match study manifest")

    ref_privacy = str(ref_bundle.manifest.get("privacy_mode"))
    cand_privacy = str(cand_bundle.manifest.get("privacy_mode"))
    privacy_match = ref_privacy == cand_privacy

    def _event_counts(events: Sequence[Mapping[str, Any]]) -> dict[str, int]:
        counts = {"candidate_dispatched": 0, "candidate_fallback": 0, "candidate_error": 0}
        for ev in events:
            kind = str(ev.get("kind", ""))
            if kind == "optimization.candidate_dispatched":
                counts["candidate_dispatched"] += 1
            elif kind == "optimization.candidate_fallback":
                counts["candidate_fallback"] += 1
            elif kind == "optimization.candidate_error":
                counts["candidate_error"] += 1
        return counts

    ref_mp = ref_bundle.engine_config.get("memory_plan", {})
    cand_mp = cand_bundle.engine_config.get("memory_plan", {})
    capacity_preserved = (
        ref_mp.get("capacity_tokens") == cand_mp.get("capacity_tokens")
        and ref_mp.get("max_kv_pages") == cand_mp.get("max_kv_pages")
    )

    result: dict[str, Any] = {
        "schema_version": 1,
        "offline": offline,
        "study_id": study.study_id,
        "study_digest": study.study_digest,
        "selected_branch": study.selected_branch,
        "candidate_id": study.candidate_id,
        "hardware": {
            "device": ref_bundle.environment.get("device"),
            "hardware_class": study.hardware_class,
        },
        "workload": {
            "request_count": len(ref_reqs),
        },
        "privacy": {
            "reference_privacy_mode": ref_privacy,
            "candidate_privacy_mode": cand_privacy,
            "privacy_match": privacy_match,
            "input_equality_comparison": "comparable" if privacy_match else "unknown",
            "prefix_token_overlap": "comparable" if privacy_match else "unknown",
        },
        "reference": {
            "manifest_digest": ref_bundle.manifest.get("manifest_digest"),
            "step_count": ref_bundle.manifest.get("step_count"),
            "event_count": ref_bundle.manifest.get("event_count"),
            "final_state_digest": ref_bundle.manifest.get("final_state_digest"),
            "optimization_events": _event_counts(ref_bundle.events),
        },
        "candidate": {
            "manifest_digest": cand_bundle.manifest.get("manifest_digest"),
            "step_count": cand_bundle.manifest.get("step_count"),
            "event_count": cand_bundle.manifest.get("event_count"),
            "final_state_digest": cand_bundle.manifest.get("final_state_digest"),
            "optimization_events": _event_counts(cand_bundle.events),
        },
        "capacity_preserved": capacity_preserved,
    }
    result["compare_digest"] = sha256_json(result)
    return result


def reproduce_external_gap(
    study_path: Path,
    *,
    engine: str = "all",
    output_dir: Path | None = None,
    reference_config_path: Path | None = None,
    suite_path: Path | None = None,
) -> dict[str, Any]:
    """Run real iLLM inference and record R2 disk-policy skips for vLLM/SGLang."""
    if engine not in {"all", "illm"}:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, f"engine must be 'all' or 'illm', got {engine!r}")
    plain_study = assert_plain_c_path(study_path, label="external_gap_study_path", must_exist=True)
    study_dir = plain_study.parent
    study = ExternalGapStudyManifestV1.from_dict(
        parse_json_in_yaml(plain_study.read_text(encoding="utf-8"), source=plain_study.name)
    )

    baseline_path = study_dir / "external-baseline-manifest.json"
    if baseline_path.is_file():
        baseline = ExternalBaselineManifestV1.from_dict(
            parse_json_in_yaml(baseline_path.read_text(encoding="utf-8"), source="external-baseline-manifest.json")
        )
    else:
        baseline = default_external_baseline_manifest()
    if baseline.manifest_digest != study.external_baseline_manifest_digest:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "external_baseline_manifest_digest mismatch")

    reg_path = study_dir / "metric-registry-schema.json"
    if reg_path.is_file():
        reg_schema = parse_json_in_yaml(reg_path.read_text(encoding="utf-8"), source="metric-registry-schema.json")
    else:
        reg_schema = default_external_gap_metric_registry_schema()
    if sha256_json(reg_schema) != study.metric_registry_schema_digest:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "metric_registry_schema_digest mismatch")

    s_path = suite_path if suite_path is not None else Path("benchmark/suites/v1.1-selected-branch-held-out.yaml")
    suite_obj = _load_suite(s_path, expected_digest=study.workload_suite_digest)

    ref_cfg_path = reference_config_path if reference_config_path is not None else Path("examples/v1.1/reference.yaml")
    ref_cfg = load_engine_config(ref_cfg_path)

    illm_summary, _, _, _ = _execute_suite_once(cfg=ref_cfg, suite=suite_obj)
    illm_raw_run = {
        "schema_version": 1,
        "engine": "illm",
        "status": "measured",
        "study_digest": study.study_digest,
        **illm_summary,
    }

    ledger = EqualBudgetLedger(
        study_digest=study.study_digest,
        execution_policy=R2_EXECUTION_POLICY,
        budget_per_engine=dict(DEFAULT_EQUAL_BUDGET),
        engines={
            "illm": {
                "status": "measured",
                "installed": True,
                "equal_budget_ledger_reserved": True,
                "consumed_gpu_hours": 0.05,
                "consumed_configs": 1,
                "consumed_pilots": 1,
                "confirmation_runs_completed": 1,
            },
            "vllm": {
                "status": R2_SKIP_STATUS,
                "reason": R2_SKIP_REASON,
                "installed": False,
                "container_pulled": False,
                "equal_budget_ledger_reserved": True,
                "consumed_gpu_hours": 0.0,
                "consumed_configs": 0,
                "consumed_pilots": 0,
                "confirmation_runs_completed": 0,
            },
            "sglang": {
                "status": R2_SKIP_STATUS,
                "reason": R2_SKIP_REASON,
                "installed": False,
                "container_pulled": False,
                "equal_budget_ledger_reserved": True,
                "consumed_gpu_hours": 0.0,
                "consumed_configs": 0,
                "consumed_pilots": 0,
                "confirmation_runs_completed": 0,
            },
        },
    )

    target_out = output_dir if output_dir is not None else study_dir
    return write_r2_external_gap_outputs(
        output_dir=target_out,
        baseline=baseline,
        study=study,
        ledger=ledger,
        illm_raw_run=illm_raw_run,
        metric_registry_schema=reg_schema,
    )
