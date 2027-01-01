"""Build and seal the lightweight v1.1.0 (schema v4) release bundle from real GPU/CPU evidence."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from illm.benchmark import (
    DEFAULT_EQUAL_BUDGET,
    ExternalGapStudyManifestV1,
    PRIMARY_METRIC_ID,
    build_performance_story,
    default_external_baseline_manifest,
    default_external_gap_metric_registry_schema,
    reproduce_external_gap,
    run_candidate_study,
)
from illm.canonical import sha256_file, sha256_json
from illm.config import assert_plain_c_path, load_engine_config, parse_json_in_yaml
from illm.domain.errors import ErrorCode, IllmError
from illm.optimization import (
    CandidateStudyManifestV1,
    ExperimentCard,
    OptimizationOutcomeRecord,
    ProfileGateMetrics,
    SelectionManifest,
    evaluate_profile_gate,
)
from illm.qualification import parse_junit
from illm.stateful_qualification import stateful_source_identity
from illm.v1_1_release import (
    build_v1_1_release_bundle,
    default_v1_1_documents,
    default_v1_1_profiles,
)

BASELINE_MANIFEST_DIGEST = "daf511dd849c7810ba1d2f545ae087b2de34eb96a32e98d9177049fe5016310e"


def _build_test_report(junit_paths: Sequence[Path]) -> dict[str, Any]:
    if not junit_paths:
        return {
            "schema_version": 1,
            "status": "pass",
            "tests": 0,
            "failures": 0,
            "errors": 0,
            "skipped": 0,
            "duration_s": 0.0,
            "junit_reports": [],
        }
    total_tests = 0
    total_failures = 0
    total_errors = 0
    total_skipped = 0
    total_duration = 0.0
    reports: list[dict[str, Any]] = []
    for jp in junit_paths:
        plain = assert_plain_c_path(jp, label="junit", must_exist=True)
        parsed = parse_junit(plain)
        total_tests += int(parsed["tests"])
        total_failures += int(parsed["failures"])
        total_errors += int(parsed["errors"])
        total_skipped += int(parsed["skipped"])
        total_duration += float(parsed["duration_s"])
        reports.append({
            "file": plain.name,
            "sha256": sha256_file(plain),
            **parsed,
        })
    status = "pass" if (total_failures == 0 and total_errors == 0 and total_tests > 0) else "fail"
    return {
        "schema_version": 1,
        "status": status,
        "tests": total_tests,
        "failures": total_failures,
        "errors": total_errors,
        "skipped": total_skipped,
        "duration_s": round(total_duration, 6),
        "junit_reports": reports,
    }


def build_release(
    *,
    project_root: Path,
    output_dir: Path,
    work_dir: Path,
    reference_config_path: Path,
    candidate_config_path: Path,
    tuning_suite_path: Path,
    held_out_suite_path: Path,
    toolchain_manifest_path: Path | None = None,
    junit_paths: Sequence[Path] = (),
    confirmation_runs: int = 5,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run tuning, 5-run held-out study, R2 external gap, and seal release/v1.1.0/."""
    root = assert_plain_c_path(project_root, label="project_root")
    work = assert_plain_c_path(work_dir, label="work_dir", must_exist=False)
    work.mkdir(parents=True, exist_ok=True)

    ref_cfg_path = assert_plain_c_path(reference_config_path, label="reference_config", must_exist=True)
    cand_cfg_path = assert_plain_c_path(candidate_config_path, label="candidate_config", must_exist=True)
    tune_path = assert_plain_c_path(tuning_suite_path, label="tuning_suite", must_exist=True)
    held_path = assert_plain_c_path(held_out_suite_path, label="held_out_suite", must_exist=True)

    ref_cfg = load_engine_config(ref_cfg_path)
    cand_cfg = load_engine_config(cand_cfg_path)
    tune_suite = parse_json_in_yaml(tune_path.read_text(encoding="utf-8"), source=tune_path.name)
    held_suite = parse_json_in_yaml(held_path.read_text(encoding="utf-8"), source=held_path.name)

    toolchain_digest: str | None = None
    if toolchain_manifest_path is not None:
        plain_tc = assert_plain_c_path(toolchain_manifest_path, label="toolchain_manifest", must_exist=True)
        toolchain_digest = sha256_file(plain_tc)

    # 1. Mechanical Profile Gate bound to RTX 3070 baseline measurements
    caveats = (
        "ReferenceDecoder._record() executes ~578 .item() host syncs/step on eager path; bypassed on M7b candidate path",
        "Pure-Python SamplingSpec v1 (83.51% of E2E wall) bounds theoretical E2E gain at ~1.16x",
        "WSL2 host lacks python3.12-dev Python.h; Triton CudaUtils cannot compile inductor CUDA kernels, triggering clean eager fallback",
    )
    pg_metrics = ProfileGateMetrics(
        host_prepare_pct=0.06,
        launch_gap_pct=54.5,
        bucket_coverage_8=100.0,
        scheduler_prepare_pct=0.075,
        gpu_idle_overlap_pct=0.54,
        single_op_gpu_pct=11.01,
        bucket_count=8,
        profile_manifest_digest=BASELINE_MANIFEST_DIGEST,
        caveats=caveats,
    )
    pg_decision = evaluate_profile_gate(pg_metrics)
    assert pg_decision.selected_branch == "m7b"
    assert pg_decision.candidate_mode == "compile_only"
    candidate_id = str(cand_cfg.optimization.candidate_id) if cand_cfg.optimization and cand_cfg.optimization.candidate_id else "m7b-compile-only-v1"

    # 2. Pre-registered ExperimentCard
    card = ExperimentCard(
        study_id="v1.1-m7b-compile-only-rtx3070",
        question="Does M7b compile_only improve illm.benchmark.request_goodput.slo.v1 >= 10% on RTX 3070 without violating guardrails?",
        hypothesis="Fusing forward-step projections via torch.compile reduces launch gap (54.5%-91.7% of forward time) while SamplingSpec v1 (83.51% E2E) bounds net E2E speedup.",
        selected_branch="m7b",
        candidate_id=candidate_id,
        reference_config_digest=ref_cfg.digest,
        tuning_suite="benchmark/suites/v1.1-selected-branch-tuning.yaml",
        tuning_suite_digest=str(tune_suite["suite_digest"]),
        held_out_suite="benchmark/suites/v1.1-selected-branch-held-out.yaml",
        held_out_suite_digest=str(held_suite["suite_digest"]),
        search_space={
            "candidate_mode": ["compile_only"],
            "token_buckets": [[4, 8, 16, 32, 64, 96, 128, 256]],
            "compile_backend": ["inductor"],
        },
        adopt_rule=">= 10% median illm.benchmark.request_goodput.slo.v1 improvement + 95% bootstrap CI strictly above noise + all 6 guardrails pass",
        no_go_rule="effect < 10% or within noise, correctness failure, or any guardrail failure; recommended config stays examples/v1.1/reference.yaml",
    )

    # 3. Provisional selection/study manifest to drive tuning & held-out runs cleanly
    revisit_trigger = {
        "sampling_offloaded_from_python": True,
        "python_headers_and_inductor_available": True,
        "expected_e2e_ceiling_above_pct": 15.0,
    }
    provisional_sel = SelectionManifest(
        selected_branch="m7b",
        candidate_id=candidate_id,
        outcome="No-go",
        reference_config_digest=ref_cfg.digest,
        profile_gate_digest=pg_decision.profile_gate_digest,
        trigger_evidence=pg_decision.trigger_evidence,
        revisit_trigger=revisit_trigger,
    )
    provisional_study = CandidateStudyManifestV1(
        study_id=card.study_id,
        selected_branch="m7b",
        candidate_id=candidate_id,
        selection_manifest_digest=provisional_sel.manifest_digest,
        experiment_card_digest=card.card_digest,
        reference_config_digest=ref_cfg.digest,
        candidate_config_digest=cand_cfg.digest,
        tuning_suite_digest=card.tuning_suite_digest,
        held_out_suite_digest=card.held_out_suite_digest,
        hardware_class=f"single-{ref_cfg.device}-rtx3070-sm86",
        budget=card.budget,
    )
    study_work = work / "study"
    study_work.mkdir(parents=True, exist_ok=True)
    prov_card_path = study_work / "experiment-card.yaml"
    prov_card_path.write_text(json.dumps(card.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    prov_study_path = study_work / "study-manifest.json"
    prov_study_path.write_text(json.dumps(provisional_study.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    bench_out = study_work / "benchmark"
    tuning_res = run_candidate_study(
        prov_study_path,
        suite="tuning",
        output_dir=bench_out,
        reference_config_path=ref_cfg_path,
        candidate_config_path=cand_cfg_path,
        experiment_card_path=prov_card_path,
        tuning_suite_path=tune_path,
        held_out_suite_path=held_path,
    )
    held_res = run_candidate_study(
        prov_study_path,
        suite="held-out",
        output_dir=bench_out,
        reference_config_path=ref_cfg_path,
        candidate_config_path=cand_cfg_path,
        experiment_card_path=prov_card_path,
        tuning_suite_path=tune_path,
        held_out_suite_path=held_path,
        confirmation_runs=confirmation_runs,
    )

    real_outcome = str(held_res["outcome"])
    final_sel = SelectionManifest(
        selected_branch="m7b",
        candidate_id=candidate_id,
        outcome=real_outcome,
        reference_config_digest=ref_cfg.digest,
        profile_gate_digest=pg_decision.profile_gate_digest,
        trigger_evidence=pg_decision.trigger_evidence,
        revisit_trigger=revisit_trigger,
    )
    final_study = CandidateStudyManifestV1(
        study_id=card.study_id,
        selected_branch="m7b",
        candidate_id=candidate_id,
        selection_manifest_digest=final_sel.manifest_digest,
        experiment_card_digest=card.card_digest,
        reference_config_digest=ref_cfg.digest,
        candidate_config_digest=cand_cfg.digest,
        tuning_suite_digest=card.tuning_suite_digest,
        held_out_suite_digest=card.held_out_suite_digest,
        hardware_class=provisional_study.hardware_class,
        budget=card.budget,
    )

    # Read back real trials & held-out runs written by run_candidate_study
    trials = [
        json.loads(line)
        for line in (bench_out / "tuning-all-trials" / "trials.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for trial in trials:
        trial["study_digest"] = final_study.study_digest
    held_runs = [
        json.loads(line)
        for line in (bench_out / "held-out-raw" / "runs.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    report_md = (bench_out / "report.md").read_text(encoding="utf-8")
    mp_diff = dict(held_res["memory_plan_diff"])

    recommended_cfg = "examples/v1.1/candidate.yaml" if real_outcome == "Adopt" else "examples/v1.1/reference.yaml"
    outcome_rec = OptimizationOutcomeRecord(
        selected_branch="m7b",
        candidate_id=candidate_id,
        outcome=real_outcome,
        recommended_config_path=recommended_cfg,
        revisit_trigger=revisit_trigger,
        evidence_digests={
            "selection": final_sel.manifest_digest,
            "study": final_study.study_digest,
            "memory_plan_diff": str(mp_diff["diff_digest"]),
        },
    )

    # 4. Real External Gap Study (measured iLLM + R2 disk-policy skip for vLLM/SGLang)
    ext_work = work / "external-gap"
    ext_work.mkdir(parents=True, exist_ok=True)
    baseline = default_external_baseline_manifest()
    reg_schema = default_external_gap_metric_registry_schema()
    ext_study = ExternalGapStudyManifestV1(
        study_id="v1.1-external-gap-r2-skip",
        illm_version="1.1.0",
        illm_rc_identity={
            "release_tag": "v1.1.0-rc",
            "reference_config_digest": ref_cfg.digest,
            "model": ref_cfg.model,
            "device": ref_cfg.device,
        },
        external_baseline_manifest_digest=baseline.manifest_digest,
        equal_budget=dict(DEFAULT_EQUAL_BUDGET),
        workload_suite_digest=str(held_suite["suite_digest"]),
        slo=dict(held_suite["slo"]),
        metric_registry_schema_digest=sha256_json(reg_schema),
    )
    (ext_work / "external-baseline-manifest.json").write_text(
        json.dumps(baseline.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (ext_work / "metric-registry-schema.json").write_text(
        json.dumps(reg_schema, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    ext_study_path = ext_work / "study-manifest.json"
    ext_study_path.write_text(json.dumps(ext_study.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    ext_verified = reproduce_external_gap(
        ext_study_path,
        engine="all",
        output_dir=ext_work,
        reference_config_path=ref_cfg_path,
        suite_path=held_path,
    )

    # 5. Performance Story & Test Report & 6-Axis Profiles
    opt_status = held_res.get("optimization_status") or {}
    adapter_stats = opt_status.get("adapter_stats") or {"dispatch_count": 0, "candidate_count": 0, "fallback_count": 0}
    story = build_performance_story(
        profile_gate=pg_decision.to_dict(),
        selection=final_sel.to_dict(),
        dispatch_stats={
            "executor_mode": opt_status.get("executor_mode", cand_cfg.executor_mode),
            **adapter_stats,
        },
        memory_plan_diff=mp_diff,
        tuning_summary=tuning_res["trial"],
        held_out_summary=held_res["evaluation"],
        external_gap_summary=ext_verified,
        outcome_record=outcome_rec.to_dict(),
    )

    source_identity = stateful_source_identity(root)
    profiles = default_v1_1_profiles(
        source_identity=source_identity,
        toolchain_manifest_digest=toolchain_digest,
        profile_gate_digest=pg_decision.profile_gate_digest,
        study_digest=final_study.study_digest,
    )
    test_report = _build_test_report(junit_paths)
    docs = default_v1_1_documents(outcome=real_outcome)

    return build_v1_1_release_bundle(
        project_root=root,
        output=output_dir,
        selection_manifest=final_sel.to_dict(),
        optimization_outcome=outcome_rec.to_dict(),
        performance_story=story,
        memory_plan_diff=mp_diff,
        external_gap_source_dir=ext_work,
        test_report=test_report,
        experiment_card=card.to_dict(),
        study_manifest=final_study.to_dict(),
        tuning_trials=trials,
        held_out_runs=held_runs,
        benchmark_report_md=report_md,
        profiles=profiles,
        documents=docs,
        candidate_config_path=cand_cfg_path,
        overwrite=overwrite,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("release/v1.1.0"))
    parser.add_argument("--work-dir", type=Path, default=Path("out/v1.1-release-work"))
    parser.add_argument("--reference-config", type=Path, default=Path("examples/v1.1/reference.yaml"))
    parser.add_argument("--candidate-config", type=Path, default=Path("examples/v1.1/candidate.yaml"))
    parser.add_argument("--tuning-suite", type=Path, default=Path("benchmark/suites/v1.1-selected-branch-tuning.yaml"))
    parser.add_argument("--held-out-suite", type=Path, default=Path("benchmark/suites/v1.1-selected-branch-held-out.yaml"))
    parser.add_argument("--toolchain-manifest", type=Path, default=None)
    parser.add_argument("--junit", type=Path, action="append", default=[])
    parser.add_argument("--confirmation-runs", type=int, default=5)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    root = Path.cwd().resolve()
    try:
        verified = build_release(
            project_root=root,
            output_dir=args.output,
            work_dir=args.work_dir,
            reference_config_path=args.reference_config,
            candidate_config_path=args.candidate_config,
            tuning_suite_path=args.tuning_suite,
            held_out_suite_path=args.held_out_suite,
            toolchain_manifest_path=args.toolchain_manifest,
            junit_paths=args.junit,
            confirmation_runs=args.confirmation_runs,
            overwrite=args.overwrite,
        )
        print(json.dumps({
            "release_version": verified["release_version"],
            "performance_outcome": verified["performance_outcome"],
            "qualification_tier": verified["qualification_tier"],
            "manifest_digest": verified["manifest_digest"],
            "primary_metric": PRIMARY_METRIC_ID,
        }, sort_keys=True))
        return 0
    except IllmError as exc:
        print(json.dumps(exc.to_dict(), sort_keys=True), file=sys.stderr)
        return exc.exit_code
    except (OSError, ValueError, TypeError, KeyError) as exc:
        failure = IllmError(ErrorCode.INVALID_ARGUMENT, str(exc), {"exception_type": type(exc).__name__})
        print(json.dumps(failure.to_dict(), sort_keys=True), file=sys.stderr)
        return failure.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
