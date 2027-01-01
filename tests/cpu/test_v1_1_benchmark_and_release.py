"""CPU tests for v1.1.0 benchmark metrics, external gap R2 policy, story, suites, and schema v4 release verification."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from illm.benchmark import (
    ALL_STUDY_METRIC_IDS,
    DEFAULT_EQUAL_BUDGET,
    EqualBudgetLedger,
    ExternalGapStudyManifestV1,
    PRIMARY_METRIC_ID,
    R2_EXECUTION_POLICY,
    R2_SKIP_REASON,
    R2_SKIP_STATUS,
    STUDY_METRIC_REGISTRY_ID,
    StudyRequestRecord,
    bootstrap_median_ci,
    bootstrap_relative_improvement_ci,
    build_performance_story,
    compute_accepted_failure_rate,
    compute_median,
    compute_request_goodput,
    default_external_baseline_manifest,
    default_external_gap_metric_registry_schema,
    evaluate_adopt_or_nogo,
    study_metric_registry,
    study_registry_digest,
    summarize_run_metrics,
    validate_study_metric_registry,
    verify_external_gap_evidence,
    verify_performance_story,
    write_r2_external_gap_outputs,
)
from illm.canonical import canonical_json_bytes, sha256_file, sha256_json
from illm.cli import main as cli_main
from illm.config import load_engine_config, parse_json_in_yaml
from illm.domain.errors import ErrorCode, IllmError
from illm.metrics.registry import METRIC_IDS, registry_digest
from illm.optimization import (
    CandidateStudyManifestV1,
    ExperimentCard,
    NoCandidateProof,
    OptimizationOutcomeRecord,
    ProfileGateMetrics,
    SelectionManifest,
    evaluate_profile_gate,
)
from illm.release import verify_release_bundle
from illm.stateful_qualification import stateful_source_identity
from illm.v1_1_release import (
    MAX_V1_1_FILE_BYTES,
    PROVISIONAL_EXCLUDED_SURFACES,
    V1_1_ALL_PROFILES,
    V1_1_SCHEMA_VERSION,
    build_v1_1_release_bundle,
    recompute_v1_1_qualification_tier,
    verify_v1_1_release_bundle,
)

ROOT = Path(__file__).resolve().parents[2]
BASELINE_MANIFEST_DIGEST = "daf511dd849c7810ba1d2f545ae087b2de34eb96a32e98d9177049fe5016310e"


def _resign_v1_1_bundle(bundle_root: Path) -> None:
    manifest_path = bundle_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    stability = json.loads((bundle_root / "public-stability-manifest.yaml").read_text(encoding="utf-8"))
    matrix = json.loads((bundle_root / "qualification-matrix.yaml").read_text(encoding="utf-8"))
    manifest["stability_manifest_digest"] = sha256_json(stability)
    manifest["qualification_matrix_digest"] = sha256_json(matrix)
    manifest["documentation_digests"] = {
        name: sha256_file(bundle_root / name)
        for name in ("commands.txt", "known-limitations.md", "release-notes.md", "teach-back.md")
    }
    manifest.pop("manifest_digest", None)
    manifest["manifest_digest"] = sha256_json(manifest)
    manifest_path.write_bytes(canonical_json_bytes(manifest) + b"\n")

    for profile in manifest["qualification_profiles"]:
        pid = str(profile["profile_id"])
        p_path = bundle_root / "qualification" / "profiles" / pid / "profile-result.json"
        p_path.parent.mkdir(parents=True, exist_ok=True)
        p_path.write_bytes(canonical_json_bytes(profile) + b"\n")

    recomputed = recompute_v1_1_qualification_tier(manifest["qualification_profiles"])
    state = dict(manifest)
    state["recomputed_qualification_tier"] = recomputed
    state["verification_digest"] = sha256_json(state)
    (bundle_root / "qualification" / "release-state.json").write_bytes(
        canonical_json_bytes(state) + b"\n"
    )

    sums = {
        entry.relative_to(bundle_root).as_posix(): sha256_file(entry)
        for entry in sorted(bundle_root.rglob("*"))
        if entry.is_file() and entry.name != "SHA256SUMS.json"
    }
    (bundle_root / "SHA256SUMS.json").write_bytes(canonical_json_bytes(sums) + b"\n")


def _make_run_summary(
    *,
    goodput_target: float,
    ttft_s: float = 0.05,
    itl_s: float = 0.01,
    e2e_s: float = 0.25,
    peak_gpu_bytes: int = 1_200_000_000,
    correctness_passed: bool = True,
    non_client_cancel: bool = False,
) -> dict[str, Any]:
    # 10 finished requests over wall_time_s = 10 / goodput_target gives exact goodput_target req/s.
    records: list[StudyRequestRecord] = []
    for idx in range(10):
        if non_client_cancel and idx == 0:
            records.append(
                StudyRequestRecord(
                    request_id=f"req-{idx}",
                    accepted=True,
                    outcome="CANCELLED",
                    cancel_reason="http-deadline-exceeded",
                    correctness_passed=False,
                )
            )
        else:
            records.append(
                StudyRequestRecord(
                    request_id=f"req-{idx}",
                    accepted=True,
                    outcome="FINISHED",
                    ttft_s=ttft_s,
                    itl_s=(itl_s, itl_s),
                    tpot_s=itl_s,
                    server_e2e_s=e2e_s,
                    client_e2e_s=e2e_s + 0.01,
                    correctness_passed=correctness_passed,
                )
            )
    valid_count = sum(1 for r in records if r.outcome == "FINISHED" and r.correctness_passed)
    wall_s = (max(1, valid_count)) / goodput_target
    return summarize_run_metrics(
        records,
        wall_time_s=wall_s,
        peak_gpu_bytes=peak_gpu_bytes,
        slo_ttft_s=1.0,
        slo_itl_s=0.1,
        slo_e2e_s=2.0,
        slo_client_e2e_s=2.5,
    )


def test_benchmark_and_v1_1_release_modules_are_torch_free() -> None:
    program = (
        "import sys; "
        "import illm.benchmark.metrics; "
        "import illm.benchmark.external_gap; "
        "import illm.benchmark.story; "
        "import illm.v1_1_release; "
        "assert not any(name.split('.')[0] in {'torch', 'transformers', 'safetensors', 'tokenizers'} for name in sys.modules); "
        "print('ok')"
    )
    proc = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"


def test_frozen_v02_metric_registry_and_v1_0_release_remain_untouched() -> None:
    assert len(METRIC_IDS) == 5
    assert registry_digest().startswith("18618f35bd4a9141")
    v1_0_manifest = ROOT / "release" / "v1.0.0" / "manifest.json"
    verified = verify_release_bundle(v1_0_manifest)
    assert verified["schema_version"] == 3
    assert verified["release_version"] == "1.0.0"


def test_study_metric_registry_and_accepted_failure_rate() -> None:
    reg = study_metric_registry()
    assert reg["registry_id"] == STUDY_METRIC_REGISTRY_ID
    assert STUDY_METRIC_REGISTRY_ID == "illm.study-metric-registry.v1"
    ids = tuple(item["id"] for item in reg["metrics"])
    assert ids == ALL_STUDY_METRIC_IDS
    for frozen_id in METRIC_IDS:
        assert frozen_id in ids
    for study_id in (
        "illm.benchmark.request_goodput.slo.v1",
        "illm.correctness.request_result.v1",
        "illm.gpu.memory.peak_bytes.v1",
        "illm.request.terminal.failure_rate.accepted_request_weighted.v1",
    ):
        assert study_id in ids
    validate_study_metric_registry(reg)
    assert len(study_registry_digest()) == 64

    records = [
        # 4 normal finished (3 pass SLO, 1 slow TTFT)
        StudyRequestRecord("r1", True, "FINISHED", ttft_s=0.1, itl_s=(0.01,), server_e2e_s=0.2, client_e2e_s=0.25),
        StudyRequestRecord("r2", True, "FINISHED", ttft_s=0.1, itl_s=(0.01,), server_e2e_s=0.2, client_e2e_s=0.25),
        StudyRequestRecord("r3", True, "FINISHED", ttft_s=0.1, itl_s=(0.01,), server_e2e_s=0.2, client_e2e_s=0.25),
        StudyRequestRecord("r4", True, "FINISHED", ttft_s=1.5, itl_s=(0.01,), server_e2e_s=1.8, client_e2e_s=1.9),
        # 1 FAILED
        StudyRequestRecord("r5", True, "FAILED", correctness_passed=False),
        # 1 DEADLINE_EXCEEDED
        StudyRequestRecord("r6", True, "DEADLINE_EXCEEDED", correctness_passed=False),
        # 3 non-client cancellations (http-deadline-exceeded, cli-deadline-exceeded, slow-consumer-backpressure)
        StudyRequestRecord("r7", True, "CANCELLED", cancel_reason="http-deadline-exceeded", correctness_passed=False),
        StudyRequestRecord("r8", True, "CANCELLED", cancel_reason="cli-deadline-exceeded", correctness_passed=False),
        StudyRequestRecord("r9", True, "CANCELLED", cancel_reason="slow-consumer-backpressure", correctness_passed=False),
        # 1 client-initiated disconnect (retained in accepted_requests denominator, NOT in failure numerator)
        StudyRequestRecord("r10", True, "CANCELLED", cancel_reason="client-disconnect", correctness_passed=True),
        # 2 pre-accept rejections (outside accepted_requests)
        StudyRequestRecord("r11", False, None),
        StudyRequestRecord("r12", False, None),
    ]

    failure = compute_accepted_failure_rate(records)
    assert failure["offered_requests"] == 12
    assert failure["preaccept_rejected"] == 2
    assert failure["accepted_requests"] == 10
    assert failure["failed_count"] == 1
    assert failure["deadline_exceeded_count"] == 1
    assert failure["non_client_cancelled_count"] == 3
    assert failure["client_cancelled_count"] == 1
    assert failure["failure_numerator"] == 5
    assert failure["failure_rate"] == pytest.approx(0.5)

    goodput = compute_request_goodput(records, wall_time_s=2.0, slo_ttft_s=0.5, slo_itl_s=0.05, slo_e2e_s=1.0)
    assert goodput["slo_passing_finished"] == 3
    assert goodput["goodput_rps"] == pytest.approx(1.5)


def test_median_seeded_bootstrap_and_mechanical_adopt_nogo_gate() -> None:
    assert compute_median([5.0, 1.0, 3.0]) == 3.0
    assert compute_median([1.0, 2.0, 3.0, 4.0]) == 2.5

    ci_a = bootstrap_median_ci([10.0, 10.2, 10.1, 9.9, 10.3], seed=42, num_resamples=500)
    ci_b = bootstrap_median_ci([10.0, 10.2, 10.1, 9.9, 10.3], seed=42, num_resamples=500)
    assert ci_a == ci_b
    assert ci_a["ci_low"] <= ci_a["median"] <= ci_a["ci_high"]

    rel = bootstrap_relative_improvement_ci([10.0, 10.1, 9.9, 10.0, 10.2], [11.5, 11.6, 11.4, 11.5, 11.7], seed=7)
    assert rel["median_improvement_pct"] >= 14.0
    assert rel["ci_low_pct"] > 10.0

    # 1. Clear Adopt case (>= 10% goodput gain, CI > noise, all 6 guardrails passing)
    ref_runs = [_make_run_summary(goodput_target=g) for g in (10.0, 10.1, 9.9, 10.0, 10.2)]
    cand_adopt = [_make_run_summary(goodput_target=g) for g in (11.5, 11.6, 11.4, 11.5, 11.7)]
    adopt_res = evaluate_adopt_or_nogo(reference_runs=ref_runs, candidate_runs=cand_adopt)
    assert adopt_res["outcome"] == "Adopt"
    assert adopt_res["improvement_met"] is True
    assert adopt_res["ci_strictly_above_noise"] is True
    assert adopt_res["all_guardrails_pass"] is True

    # 2. Small gain (< 10%) -> No-go
    cand_small = [_make_run_summary(goodput_target=g) for g in (10.5, 10.6, 10.4, 10.5, 10.6)]
    small_res = evaluate_adopt_or_nogo(reference_runs=ref_runs, candidate_runs=cand_small)
    assert small_res["outcome"] == "No-go"
    assert small_res["improvement_met"] is False

    # 3. Noisy overlap -> No-go even if median gain looks >= 10%
    ref_noisy = [_make_run_summary(goodput_target=g) for g in (8.0, 10.0, 10.0, 14.0, 15.0)]
    cand_noisy = [_make_run_summary(goodput_target=g) for g in (8.5, 11.2, 11.2, 11.3, 14.5)]
    noisy_res = evaluate_adopt_or_nogo(reference_runs=ref_noisy, candidate_runs=cand_noisy)
    assert noisy_res["outcome"] == "No-go"
    assert noisy_res["ci_strictly_above_noise"] is False

    # 4. Correctness or latency or capacity or failure guardrail fail -> No-go
    cand_bad_corr = [*cand_adopt[:4], _make_run_summary(goodput_target=12.0, correctness_passed=False)]
    assert evaluate_adopt_or_nogo(reference_runs=ref_runs, candidate_runs=cand_bad_corr)["outcome"] == "No-go"

    cand_bad_ttft = [_make_run_summary(goodput_target=12.0, ttft_s=0.12) for _ in range(5)]
    assert evaluate_adopt_or_nogo(reference_runs=ref_runs, candidate_runs=cand_bad_ttft)["outcome"] == "No-go"

    cand_bad_fail = [*cand_adopt[:4], _make_run_summary(goodput_target=12.0, non_client_cancel=True)]
    assert evaluate_adopt_or_nogo(reference_runs=ref_runs, candidate_runs=cand_bad_fail)["outcome"] == "No-go"

    assert evaluate_adopt_or_nogo(
        reference_runs=ref_runs,
        candidate_runs=cand_adopt,
        capacity_unchanged=False,
    )["outcome"] == "No-go"

    # 5. Zero baseline goodput under frozen SLO -> clean No-go without crashing
    zero_ref_runs = [
        summarize_run_metrics(
            [
                StudyRequestRecord(
                    request_id="req-0",
                    accepted=True,
                    outcome="FINISHED",
                    ttft_s=4.0,
                    itl_s=(4.0,),
                    tpot_s=4.0,
                    server_e2e_s=10.0,
                    client_e2e_s=10.1,
                    correctness_passed=True,
                )
            ],
            wall_time_s=10.0,
            slo_ttft_s=2.0,
            slo_itl_s=0.25,
            slo_e2e_s=10.0,
        )
        for _ in range(5)
    ]
    zero_res = evaluate_adopt_or_nogo(reference_runs=zero_ref_runs, candidate_runs=zero_ref_runs)
    assert zero_res["outcome"] == "No-go"
    assert zero_res["improvement_met"] is False
    assert zero_res["ci_strictly_above_noise"] is False
    assert zero_res["primary_comparison"]["zero_baseline_goodput"] is True
    assert zero_res["all_guardrails_pass"] is True


def _build_r2_external_gap(target_dir: Path, suite_digest: str) -> dict[str, Any]:
    baseline = default_external_baseline_manifest()
    reg_schema = default_external_gap_metric_registry_schema()
    study = ExternalGapStudyManifestV1(
        study_id="v1.1-external-gap-study",
        illm_version="1.1.0",
        illm_rc_identity={"release_tag": "v1.1.0-rc", "model": "Qwen/Qwen2.5-0.5B"},
        external_baseline_manifest_digest=baseline.manifest_digest,
        equal_budget=dict(DEFAULT_EQUAL_BUDGET),
        workload_suite_digest=suite_digest,
        slo={"max_ttft_s": 2.0, "max_itl_s": 0.25, "max_e2e_s": 10.0},
        metric_registry_schema_digest=sha256_json(reg_schema),
        execution_policy=R2_EXECUTION_POLICY,
    )
    ledger = EqualBudgetLedger(
        study_digest=study.study_digest,
        budget_per_engine=dict(DEFAULT_EQUAL_BUDGET),
        engines={
            "illm": {
                "status": "measured",
                "installed": True,
                "equal_budget_ledger_reserved": True,
                "consumed_gpu_hours": 0.25,
                "consumed_configs": 2,
                "consumed_pilots": 1,
                "confirmation_runs_completed": 5,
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
    illm_summary = _make_run_summary(goodput_target=8.5)
    illm_raw_run = {
        "schema_version": 1,
        "engine": "illm",
        "status": "measured",
        "study_digest": study.study_digest,
        **illm_summary,
    }
    return write_r2_external_gap_outputs(
        output_dir=target_dir,
        baseline=baseline,
        study=study,
        ledger=ledger,
        illm_raw_run=illm_raw_run,
        metric_registry_schema=reg_schema,
    )


def test_external_gap_r2_skip_outputs_and_fabricated_number_rejection(tmp_path: Path) -> None:
    ext_dir = tmp_path / "external-gap"
    verified = _build_r2_external_gap(ext_dir, "a" * 64)
    assert verified["execution_policy"] == R2_EXECUTION_POLICY
    assert verified["external_engines"]["vllm"]["release_tag"] == "v0.7.3"
    assert verified["external_engines"]["sglang"]["release_tag"] == "v0.4.3.post2"

    vllm_skip = json.loads((ext_dir / "raw" / "vllm-skip.json").read_text(encoding="utf-8"))
    assert vllm_skip["status"] == R2_SKIP_STATUS
    assert vllm_skip["reason"] == R2_SKIP_REASON
    assert vllm_skip["installed"] is False
    assert vllm_skip["container_pulled"] is False
    assert vllm_skip["equal_budget_ledger_reserved"] is True

    # Reject fabricated external numeric results
    bad_dir = tmp_path / "external-gap-fabricated"
    shutil.copytree(ext_dir, bad_dir)
    forged = dict(vllm_skip)
    forged["goodput_rps"] = 99.9
    (bad_dir / "raw" / "vllm-skip.json").write_bytes(canonical_json_bytes(forged))
    with pytest.raises(IllmError, match="fabricated external"):
        verify_external_gap_evidence(bad_dir)

    # Reject changing sglang skip status
    bad_status_dir = tmp_path / "external-gap-bad-status"
    shutil.copytree(ext_dir, bad_status_dir)
    sglang_skip = json.loads((bad_status_dir / "raw" / "sglang-skip.json").read_text(encoding="utf-8"))
    sglang_skip["status"] = "measured"
    (bad_status_dir / "raw" / "sglang-skip.json").write_bytes(canonical_json_bytes(sglang_skip))
    with pytest.raises(IllmError, match="violates R2"):
        verify_external_gap_evidence(bad_status_dir)


def test_benchmark_suites_are_canonical_valid_and_disjoint() -> None:
    tuning_path = ROOT / "benchmark" / "suites" / "v1.1-selected-branch-tuning.yaml"
    held_out_path = ROOT / "benchmark" / "suites" / "v1.1-selected-branch-held-out.yaml"
    assert tuning_path.is_file() and held_out_path.is_file()

    tuning = parse_json_in_yaml(tuning_path.read_text(encoding="utf-8"), source=tuning_path.name)
    held_out = parse_json_in_yaml(held_out_path.read_text(encoding="utf-8"), source=held_out_path.name)

    for suite, expected_kind in ((tuning, "tuning"), (held_out, "held-out")):
        assert suite["schema_version"] == 1
        assert suite["suite_kind"] == expected_kind
        assert suite["frozen"] is True
        assert suite["selected_branch"] == "m7b"
        assert suite["slo"]["primary_metric"] == PRIMARY_METRIC_ID
        stored = suite["suite_digest"]
        proj = {k: v for k, v in suite.items() if k != "suite_digest"}
        assert stored == sha256_json(proj)
        assert isinstance(suite["requests"], list) and len(suite["requests"]) >= 4
        for req in suite["requests"]:
            assert isinstance(req["prompt"], str) and req["prompt"]
            assert type(req["seed"]) is int
            assert type(req["max_tokens"]) is int and req["max_tokens"] > 0

    tune_ids = {r["request_id"] for r in tuning["requests"]}
    held_ids = {r["request_id"] for r in held_out["requests"]}
    assert tune_ids.isdisjoint(held_ids)
    tune_prompts = {r["prompt"] for r in tuning["requests"]}
    held_prompts = {r["prompt"] for r in held_out["requests"]}
    assert tune_prompts.isdisjoint(held_prompts)


def _build_full_v1_1_bundle(
    tmp_path: Path,
    *,
    outcome: str,
    name: str,
    candidate_config_path: Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    ref_cfg = load_engine_config(ROOT / "examples" / "v1.1" / "reference.yaml")
    held_out = parse_json_in_yaml(
        (ROOT / "benchmark" / "suites" / "v1.1-selected-branch-held-out.yaml").read_text(encoding="utf-8"),
        source="held-out",
    )
    tuning = parse_json_in_yaml(
        (ROOT / "benchmark" / "suites" / "v1.1-selected-branch-tuning.yaml").read_text(encoding="utf-8"),
        source="tuning",
    )

    ext_src = tmp_path / f"{name}-ext-src"
    ext_verified = _build_r2_external_gap(ext_src, held_out["suite_digest"])

    if outcome == "NoCandidate":
        pg = evaluate_profile_gate(
            ProfileGateMetrics(
                host_prepare_pct=1.0,
                launch_gap_pct=5.0,
                bucket_coverage_8=100.0,
                scheduler_prepare_pct=1.0,
                gpu_idle_overlap_pct=1.0,
                single_op_gpu_pct=5.0,
                profile_manifest_digest=BASELINE_MANIFEST_DIGEST,
            )
        )
        sel = SelectionManifest(
            selected_branch=None,
            candidate_id=None,
            outcome="NoCandidate",
            reference_config_digest=ref_cfg.digest,
            profile_gate_digest=pg.profile_gate_digest,
            trigger_evidence=pg.trigger_evidence,
            revisit_trigger={"launch_gap_pct_gte": 10.0},
        )
        proof = NoCandidateProof()
        out_rec = OptimizationOutcomeRecord(
            selected_branch=None,
            candidate_id=None,
            outcome="NoCandidate",
            recommended_config_path="examples/v1.1/reference.yaml",
            revisit_trigger={"launch_gap_pct_gte": 10.0},
            evidence_digests={"selection": sel.manifest_digest, "no_candidate": proof.proof_digest},
        )
        mp_diff = {"capacity_unchanged": True, "max_kv_pages_equal": True, "candidate_workspace_bytes": 0}
        story = build_performance_story(
            profile_gate=pg.to_dict(),
            selection=sel.to_dict(),
            dispatch_stats={"dispatch_count": 0, "candidate_count": 0, "fallback_count": 0},
            memory_plan_diff=mp_diff,
            tuning_summary=None,
            held_out_summary=None,
            external_gap_summary=ext_verified,
            outcome_record=out_rec.to_dict(),
        )
        out_dir = tmp_path / name
        res = build_v1_1_release_bundle(
            project_root=ROOT,
            output=out_dir,
            selection_manifest=sel.to_dict(),
            optimization_outcome=out_rec.to_dict(),
            performance_story=story,
            memory_plan_diff=mp_diff,
            external_gap_source_dir=ext_src,
            no_candidate_proof=proof.to_dict(),
            candidate_config_path=candidate_config_path,
        )
        return out_dir, res

    pg = evaluate_profile_gate(
        ProfileGateMetrics(
            host_prepare_pct=0.06,
            launch_gap_pct=54.5,
            bucket_coverage_8=100.0,
            scheduler_prepare_pct=0.075,
            gpu_idle_overlap_pct=0.54,
            single_op_gpu_pct=11.01,
            profile_manifest_digest=BASELINE_MANIFEST_DIGEST,
        )
    )
    sel = SelectionManifest(
        selected_branch="m7b",
        candidate_id="m7b-compile-only-v1",
        outcome=outcome,
        reference_config_digest=ref_cfg.digest,
        profile_gate_digest=pg.profile_gate_digest,
        trigger_evidence=pg.trigger_evidence,
        revisit_trigger={"sampling_offloaded": True},
    )
    card = ExperimentCard(
        study_id="v1.1-m7b-compile-only-study",
        question="Does M7b compile_only improve request_goodput >= 10% on RTX 3070?",
        hypothesis="torch.compile reduces forward-step launch gap.",
        selected_branch="m7b",
        candidate_id="m7b-compile-only-v1",
        reference_config_digest=ref_cfg.digest,
        tuning_suite="benchmark/suites/v1.1-selected-branch-tuning.yaml",
        tuning_suite_digest=tuning["suite_digest"],
        held_out_suite="benchmark/suites/v1.1-selected-branch-held-out.yaml",
        held_out_suite_digest=held_out["suite_digest"],
        search_space={"candidate_mode": ["compile_only"]},
        adopt_rule=">=10% median goodput gain + 95% CI > noise + all guardrails pass",
        no_go_rule="<10% gain or guardrail failure",
    )
    study = CandidateStudyManifestV1(
        study_id=card.study_id,
        selected_branch="m7b",
        candidate_id=card.candidate_id,
        selection_manifest_digest=sel.manifest_digest,
        experiment_card_digest=card.card_digest,
        reference_config_digest=ref_cfg.digest,
        candidate_config_digest="b" * 64,
        tuning_suite_digest=tuning["suite_digest"],
        held_out_suite_digest=held_out["suite_digest"],
        hardware_class="nvidia-rtx-3070-sm86",
        budget=card.budget,
    )
    rec_cfg = "examples/v1.1/candidate.yaml" if outcome == "Adopt" else "examples/v1.1/reference.yaml"
    out_rec = OptimizationOutcomeRecord(
        selected_branch="m7b",
        candidate_id="m7b-compile-only-v1",
        outcome=outcome,
        recommended_config_path=rec_cfg,
        revisit_trigger={"sampling_offloaded": True},
        evidence_digests={"selection": sel.manifest_digest, "study": study.study_digest},
    )
    mp_diff = {"capacity_unchanged": True, "max_kv_pages_equal": True, "candidate_workspace_bytes": 4096}
    ref_runs = [{"phase": "reference", "run_index": i, **_make_run_summary(goodput_target=10.0)} for i in range(5)]
    cand_gp = 11.6 if outcome == "Adopt" else 10.2
    cand_runs = [{"phase": "candidate", "run_index": i, **_make_run_summary(goodput_target=cand_gp)} for i in range(5)]
    eval_res = evaluate_adopt_or_nogo(reference_runs=ref_runs, candidate_runs=cand_runs)
    assert eval_res["outcome"] == outcome

    story = build_performance_story(
        profile_gate=pg.to_dict(),
        selection=sel.to_dict(),
        dispatch_stats={"dispatch_count": 25, "candidate_count": 23, "fallback_count": 2, "error_count": 0},
        memory_plan_diff=mp_diff,
        tuning_summary={"trials": 1, "selected_candidate_mode": "compile_only"},
        held_out_summary=eval_res,
        external_gap_summary=ext_verified,
        outcome_record=out_rec.to_dict(),
    )
    out_dir = tmp_path / name
    res = build_v1_1_release_bundle(
        project_root=ROOT,
        output=out_dir,
        selection_manifest=sel.to_dict(),
        optimization_outcome=out_rec.to_dict(),
        performance_story=story,
        memory_plan_diff=mp_diff,
        external_gap_source_dir=ext_src,
        experiment_card=card.to_dict(),
        study_manifest=study.to_dict(),
        tuning_trials=[{"trial_id": 0, "candidate_mode": "compile_only", "status": "pass"}],
        held_out_runs=[*ref_runs, *cand_runs],
        benchmark_report_md=f"# Held-out Report ({outcome})\nOutcome: `{outcome}`\n",
        candidate_config_path=candidate_config_path,
    )
    return out_dir, res


def test_v1_1_tiering_and_schema_v4_bundles_for_nogo_adopt_and_nocandidate(tmp_path: Path) -> None:
    assert V1_1_SCHEMA_VERSION == 4
    assert V1_1_ALL_PROFILES == {
        "cpu-regression-v1",
        "single-nvidia-gpu-v1",
        "offline-profile-analysis-v1",
        "single-gpu-performance-season-v1",
        "clean-room-release-v1",
        "external-gap-equal-budget-v1",
    }

    def prof(pid: str, result: str, req: bool = True) -> dict[str, Any]:
        return {
            "profile_id": pid,
            "result": result,
            "required_for_functional": req,
            "environment_manifest_digest": "a" * 64 if result == "pass" else None,
            "evidence_digest": "b" * 64 if result == "pass" else None,
            "reason": None if result == "pass" else "skip",
        }

    assert recompute_v1_1_qualification_tier([
        prof("cpu-regression-v1", "fail"),
        prof("single-nvidia-gpu-v1", "pass"),
        prof("offline-profile-analysis-v1", "pass"),
        prof("single-gpu-performance-season-v1", "pass"),
        prof("clean-room-release-v1", "pass"),
        prof("external-gap-equal-budget-v1", "not_run_resource_unavailable", req=False),
    ]) == "unqualified"

    assert recompute_v1_1_qualification_tier([
        prof("cpu-regression-v1", "pass"),
        prof("single-nvidia-gpu-v1", "pass"),
        prof("offline-profile-analysis-v1", "pass"),
        prof("single-gpu-performance-season-v1", "pass"),
        prof("clean-room-release-v1", "not_run"),
        prof("external-gap-equal-budget-v1", "not_run_resource_unavailable", req=False),
    ]) == "learning_complete"

    assert recompute_v1_1_qualification_tier([
        prof("cpu-regression-v1", "pass"),
        prof("single-nvidia-gpu-v1", "pass"),
        prof("offline-profile-analysis-v1", "pass"),
        prof("single-gpu-performance-season-v1", "pass"),
        prof("clean-room-release-v1", "pass"),
        prof("external-gap-equal-budget-v1", "not_run_resource_unavailable", req=False),
    ]) == "functionally_qualified"

    # Candidate config with experimental_repro=True for No-go
    cand_repro_path = tmp_path / "candidate_repro.yaml"
    ref_raw = json.loads((ROOT / "examples" / "v1.1" / "reference.yaml").read_text(encoding="utf-8"))
    cand_raw = dict(ref_raw)
    cand_raw["executor_mode"] = "compile_only"
    cand_raw["optimization"] = {
        "selected_branch": "m7b",
        "candidate_enabled": True,
        "candidate_id": "m7b-compile-only-v1",
        "candidate_mode": "compile_only",
        "branch_config": {"token_buckets": [4, 8, 16, 32, 64, 96, 128, 256], "compile_backend": "inductor"},
        "experimental_repro": True,
    }
    cand_repro_path.write_text(json.dumps(cand_raw, indent=2), encoding="utf-8")

    for outcome, name, cpath in (
        ("No-go", "bundle-nogo", cand_repro_path),
        ("Adopt", "bundle-adopt", None),
        ("NoCandidate", "bundle-nocand", None),
    ):
        bdir, verified = _build_full_v1_1_bundle(tmp_path, outcome=outcome, name=name, candidate_config_path=cpath)
        assert verified["schema_version"] == 4
        assert verified["performance_outcome"] == outcome
        assert verified["qualification_tier"] == "learning_complete"
        assert verify_release_bundle(bdir / "manifest.json") == verified
        assert verify_release_bundle(
            bdir / "manifest.json",
            expected_source_identity=stateful_source_identity(ROOT),
        ) == verified
        assert cli_main(["release", "verify", str(bdir / "manifest.json")]) == 0
        assert cli_main(["release", "verify", str(bdir / "manifest.json"), "--require-current-source"]) == 0
        for entry in bdir.rglob("*"):
            if entry.is_file():
                assert entry.suffix.lower() != ".whl"
                assert entry.stat().st_size <= MAX_V1_1_FILE_BYTES

    # Reject No-go bundle if candidate config lacks experimental_repro=True
    cand_bad_path = tmp_path / "candidate_no_repro.yaml"
    cand_bad_raw = dict(cand_raw)
    cand_bad_raw["optimization"] = {**cand_raw["optimization"], "experimental_repro": False}
    cand_bad_path.write_text(json.dumps(cand_bad_raw, indent=2), encoding="utf-8")
    nogo_dir = tmp_path / "bundle-nogo"
    with pytest.raises(IllmError) as exc:
        verify_v1_1_release_bundle(nogo_dir / "manifest.json", candidate_config_path=cand_bad_path)
    assert exc.value.code is ErrorCode.UNSUPPORTED


@pytest.mark.parametrize(
    ("field", "forged_value"),
    [
        ("qualification_tier", "functionally_qualified"),
        ("qualification_tier", "stable_released"),
        ("release_stage", "released"),
        ("spec_status", "released"),
        ("lts_state", "promoted"),
    ],
)
def test_v1_1_honest_tiering_rejects_forged_claims(tmp_path: Path, field: str, forged_value: str) -> None:
    bdir, _ = _build_full_v1_1_bundle(tmp_path, outcome="No-go", name="base-for-tamper")
    tamper_dir = tmp_path / f"tamper-{field}-{forged_value}"
    shutil.copytree(bdir, tamper_dir)
    manifest_path = tamper_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest[field] = forged_value
    if field == "release_stage" and forged_value == "released":
        manifest["spec_status"] = "released"
    manifest_path.write_bytes(canonical_json_bytes(manifest) + b"\n")
    _resign_v1_1_bundle(tamper_dir)

    with pytest.raises(IllmError) as exc:
        verify_v1_1_release_bundle(manifest_path)
    assert exc.value.code is ErrorCode.INVALID_ARGUMENT


def test_v1_1_bundle_rejects_oversize_wheel_and_provisional_surfaces(tmp_path: Path) -> None:
    bdir, _ = _build_full_v1_1_bundle(tmp_path, outcome="NoCandidate", name="nocand-base")

    # 1. Oversize (> 1 MiB)
    big_dir = tmp_path / "oversize"
    shutil.copytree(bdir, big_dir)
    (big_dir / "commands.txt").write_bytes(b"x" * (MAX_V1_1_FILE_BYTES + 1))
    _resign_v1_1_bundle(big_dir)
    with pytest.raises(IllmError, match="1 MiB"):
        verify_v1_1_release_bundle(big_dir / "manifest.json")

    # 2. Wheel artifact
    whl_dir = tmp_path / "wheel"
    shutil.copytree(bdir, whl_dir)
    (whl_dir / "illm-1.1.0-py3-none-any.whl").write_bytes(b"forbidden")
    with pytest.raises(IllmError, match="wheel"):
        verify_v1_1_release_bundle(whl_dir / "manifest.json")

    # 3. Provisional object in stable_surfaces
    prov_dir = tmp_path / "provisional"
    shutil.copytree(bdir, prov_dir)
    stab_path = prov_dir / "public-stability-manifest.yaml"
    stab = json.loads(stab_path.read_text(encoding="utf-8"))
    stab["stable_surfaces"].append({
        "surface_id": f"bad.{PROVISIONAL_EXCLUDED_SURFACES[0]}",
        "kind": "api",
        "module_or_endpoint": "illm.PolicyDecoder",
        "owner": "bad",
        "schema_version": 1,
        "compatibility_policy": "none",
        "deprecation_policy": "none",
        "rollback_hook": "none",
        "conformance_tests": ["tests/cpu/test_v1_1_benchmark_and_release.py"],
    })
    stab_path.write_text(json.dumps(stab, indent=2), encoding="utf-8")
    _resign_v1_1_bundle(prov_dir)
    with pytest.raises(IllmError, match="provisional"):
        verify_v1_1_release_bundle(prov_dir / "manifest.json")

    # 4. Verify story tamper fails
    story_dir = tmp_path / "bad-story"
    shutil.copytree(bdir, story_dir)
    story_path = story_dir / "performance-story.json"
    story = json.loads(story_path.read_text(encoding="utf-8"))
    story["stages"]["dispatch_and_fallback"]["dispatch_count"] = 1
    story_path.write_bytes(canonical_json_bytes(story))
    with pytest.raises(IllmError):
        verify_v1_1_release_bundle(story_dir / "manifest.json")


def test_cli_experiment_benchmark_reproduce_and_offline_compare(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from illm.config import EngineConfigV1, validate_engine_config
    from illm.engine.streaming import Engine
    from illm.engine.streaming_contracts import GenerationRequest
    from illm.sampling import SamplingSpec

    # Build tiny CPU reference and candidate configs
    ref_raw = {
        "schema_version": 1,
        "model": "fixture:tiny-decoder",
        "device": "cpu",
        "executor_mode": "eager",
        "kv_mode": "paged",
        "batching_mode": "continuous_sync",
        "prefill_mode": "chunked",
        "chunk_size_tokens": 8,
        "page_size_tokens": 8,
        "max_kv_pages": 32,
        "max_context_tokens": 128,
        "max_active_sequences": 2,
        "preemption_mode": "recompute",
        "prefix_index_mode": "radix",
        "prefix_cache_max_pages": 16,
        "optimization": {
            "selected_branch": "m7b",
            "candidate_enabled": False,
            "candidate_id": None,
            "candidate_mode": None,
            "branch_config": None,
            "experimental_repro": False,
        },
    }
    cand_raw = {
        **ref_raw,
        "executor_mode": "compile_only",
        "optimization": {
            "selected_branch": "m7b",
            "candidate_enabled": True,
            "candidate_id": "m7b-cpu-aot-v1",
            "candidate_mode": "compile_only",
            "branch_config": {
                "token_buckets": [4, 8, 16, 32, 64, 96, 128, 256],
                "compile_backend": "aot_eager",
                "candidate_workspace_bytes": 4096,
            },
            "experimental_repro": True,
        },
    }
    ref_cfg: EngineConfigV1 = validate_engine_config(ref_raw)
    cand_cfg: EngineConfigV1 = validate_engine_config(cand_raw)
    ref_cfg_path = tmp_path / "ref.yaml"
    cand_cfg_path = tmp_path / "cand.yaml"
    ref_cfg_path.write_text(json.dumps(ref_raw, indent=2), encoding="utf-8")
    cand_cfg_path.write_text(json.dumps(cand_raw, indent=2), encoding="utf-8")

    # Small finite CPU suite
    suite_body: dict[str, Any] = {
        "schema_version": 1,
        "suite_id": "cpu-tiny-suite",
        "suite_kind": "held-out",
        "selected_branch": "m7b",
        "frozen": True,
        "model": "fixture:tiny-decoder",
        "slo": {"max_ttft_s": 5.0, "max_itl_s": 2.0, "max_e2e_s": 10.0, "max_failure_rate": 0.0, "primary_metric": PRIMARY_METRIC_ID},
        "requests": [
            {"request_id": "cpu-01", "prompt": "hello", "seed": 11, "max_tokens": 4, "temperature": 0.0},
            {"request_id": "cpu-02", "prompt": "hello world", "seed": 12, "max_tokens": 4, "temperature": 0.0},
        ],
    }
    suite_body["suite_digest"] = sha256_json(suite_body)
    suite_path = tmp_path / "cpu-suite.yaml"
    suite_path.write_text(json.dumps(suite_body, indent=2), encoding="utf-8")

    pg = evaluate_profile_gate(
        ProfileGateMetrics(
            host_prepare_pct=0.1,
            launch_gap_pct=50.0,
            bucket_coverage_8=100.0,
            scheduler_prepare_pct=0.1,
            gpu_idle_overlap_pct=0.5,
            single_op_gpu_pct=10.0,
            profile_manifest_digest=BASELINE_MANIFEST_DIGEST,
        )
    )
    sel = SelectionManifest(
        selected_branch="m7b",
        candidate_id="m7b-cpu-aot-v1",
        outcome="No-go",
        reference_config_digest=ref_cfg.digest,
        profile_gate_digest=pg.profile_gate_digest,
        trigger_evidence=pg.trigger_evidence,
        revisit_trigger={"cpu_test": True},
    )
    card = ExperimentCard(
        study_id="cpu-study-1",
        question="Does M7b pass differential and study runner on CPU?",
        hypothesis="aot_eager runs cleanly with zero correctness divergence.",
        selected_branch="m7b",
        candidate_id="m7b-cpu-aot-v1",
        reference_config_digest=ref_cfg.digest,
        tuning_suite=str(suite_path),
        tuning_suite_digest=suite_body["suite_digest"],
        held_out_suite=str(suite_path),
        held_out_suite_digest=suite_body["suite_digest"],
        search_space={"candidate_mode": ["compile_only"]},
        adopt_rule=">=10% goodput gain",
        no_go_rule="<10% gain",
    )
    study = CandidateStudyManifestV1(
        study_id=card.study_id,
        selected_branch="m7b",
        candidate_id=card.candidate_id,
        selection_manifest_digest=sel.manifest_digest,
        experiment_card_digest=card.card_digest,
        reference_config_digest=ref_cfg.digest,
        candidate_config_digest=cand_cfg.digest,
        tuning_suite_digest=suite_body["suite_digest"],
        held_out_suite_digest=suite_body["suite_digest"],
        hardware_class="cpu",
        budget=card.budget,
    )
    card_path = tmp_path / "experiment-card.yaml"
    card_path.write_text(json.dumps(card.to_dict(), indent=2), encoding="utf-8")
    study_path = tmp_path / "study-manifest.json"
    study_path.write_bytes(canonical_json_bytes(study.to_dict()))
    proof_path = tmp_path / "no-candidate.json"
    proof_path.write_bytes(canonical_json_bytes(NoCandidateProof().to_dict()))

    # 1. illm experiment verify & verify-skip
    assert cli_main(["experiment", "verify", str(card_path)]) == 0
    assert cli_main(["experiment", "verify-skip", str(proof_path)]) == 0

    bad_proof = tmp_path / "bad-no-candidate.json"
    bad_proof.write_bytes(canonical_json_bytes({**NoCandidateProof().to_dict(), "candidate_dispatch_count": 2}))
    assert cli_main(["experiment", "verify-skip", str(bad_proof)]) != 0

    # 2. illm benchmark reproduce (candidate held-out 5-run study on CPU)
    bench_out = tmp_path / "bench-out"
    assert cli_main([
        "benchmark", "reproduce",
        "--study", str(study_path),
        "--suite", "held-out",
        "--output", str(bench_out),
        "--reference-config", str(ref_cfg_path),
        "--candidate-config", str(cand_cfg_path),
        "--suite-path", str(suite_path),
    ]) == 0
    assert (bench_out / "held-out-raw" / "runs.jsonl").is_file()
    assert (bench_out / "memory-plan-diff.json").is_file()
    assert (bench_out / "optimization-outcome.json").is_file()
    assert (bench_out / "report.md").is_file()

    # 3. illm benchmark reproduce --engine all (R2 external gap skip)
    ext_dir = tmp_path / "ext-gap"
    ext_dir.mkdir()
    baseline = default_external_baseline_manifest()
    reg_schema = default_external_gap_metric_registry_schema()
    ext_study = ExternalGapStudyManifestV1(
        study_id="cpu-ext-gap",
        illm_version="1.1.0",
        illm_rc_identity={"model": "fixture:tiny-decoder"},
        external_baseline_manifest_digest=baseline.manifest_digest,
        equal_budget=dict(DEFAULT_EQUAL_BUDGET),
        workload_suite_digest=suite_body["suite_digest"],
        slo=suite_body["slo"],
        metric_registry_schema_digest=sha256_json(reg_schema),
    )
    (ext_dir / "external-baseline-manifest.json").write_bytes(canonical_json_bytes(baseline.to_dict()))
    (ext_dir / "metric-registry-schema.json").write_bytes(canonical_json_bytes(reg_schema))
    ext_study_path = ext_dir / "study-manifest.json"
    ext_study_path.write_bytes(canonical_json_bytes(ext_study.to_dict()))

    assert cli_main([
        "benchmark", "reproduce",
        "--study", str(ext_study_path),
        "--engine", "all",
        "--reference-config", str(ref_cfg_path),
        "--suite-path", str(suite_path),
    ]) == 0
    assert (ext_dir / "raw" / "illm-baseline.json").is_file()
    assert (ext_dir / "raw" / "vllm-skip.json").is_file()
    assert (ext_dir / "raw" / "sglang-skip.json").is_file()
    assert (ext_dir / "gap-report.md").is_file()

    # 4. illm compare --offline (matching privacy vs differing privacy)
    ref_cap = tmp_path / "cap-ref"
    cand_cap = tmp_path / "cap-cand"
    cand_eq_cap = tmp_path / "cap-cand-eq"

    def _record_capture(cfg: EngineConfigV1, cap_dir: Path, privacy: str) -> None:
        kw = cfg.engine_kwargs()
        kw["capture_profile"] = "engine-r1"
        kw["capture_path"] = cap_dir
        kw["input_capture_mode"] = privacy
        eng = Engine(**kw)
        try:
            eng.generate(
                GenerationRequest(
                    model_spec_id=eng.model_spec_id,
                    prompt="hello",
                    max_new_tokens=4,
                    sampling=SamplingSpec(mode="greedy", temperature=0.0, top_k=0, top_p=1.0, actual_seed=11),
                    request_id="cmp-01",
                )
            )
            eng.finalize_r1_capture()
        finally:
            eng.close()

    _record_capture(ref_cfg, ref_cap, "metadata_only")
    _record_capture(cand_cfg, cand_cap, "metadata_only")
    _record_capture(cand_cfg, cand_eq_cap, "equality_only")

    cmp_out = tmp_path / "compare.json"
    _ = capsys.readouterr()
    assert cli_main([
        "compare",
        "--reference-capture", str(ref_cap),
        "--candidate-capture", str(cand_cap),
        "--study", str(study_path),
        "--offline",
        "--output", str(cmp_out),
    ]) == 0
    cmp_data = json.loads(cmp_out.read_text(encoding="utf-8"))
    assert cmp_data["privacy"]["privacy_match"] is True
    assert cmp_data["capacity_preserved"] is True

    # Differing privacy modes must mark input comparison fields "unknown"
    cmp_diff_out = tmp_path / "compare-diff-privacy.json"
    assert cli_main([
        "compare",
        "--reference-capture", str(ref_cap),
        "--candidate-capture", str(cand_eq_cap),
        "--study", str(study_path),
        "--offline",
        "--output", str(cmp_diff_out),
    ]) == 0
    cmp_diff = json.loads(cmp_diff_out.read_text(encoding="utf-8"))
    assert cmp_diff["privacy"]["privacy_match"] is False
    assert cmp_diff["privacy"]["input_equality_comparison"] == "unknown"
    assert cmp_diff["privacy"]["prefix_token_overlap"] == "unknown"


def test_compare_captures_rejects_same_length_mismatched_workload(tmp_path: Path) -> None:
    from illm.benchmark.study import compare_captures
    from illm.config import EngineConfigV1, validate_engine_config
    from illm.engine.streaming import Engine
    from illm.engine.streaming_contracts import GenerationRequest
    from illm.sampling import SamplingSpec

    ref_raw: dict[str, Any] = {
        "schema_version": 1,
        "model": "fixture:tiny-decoder",
        "device": "cpu",
        "executor_mode": "eager",
        "kv_mode": "paged",
        "batching_mode": "continuous_sync",
        "prefill_mode": "chunked",
        "chunk_size_tokens": 8,
        "page_size_tokens": 8,
        "max_kv_pages": 32,
        "max_context_tokens": 128,
        "max_active_sequences": 2,
        "optimization": {
            "selected_branch": "m7b",
            "candidate_enabled": False,
            "candidate_id": None,
            "candidate_mode": None,
            "branch_config": None,
            "experimental_repro": False,
        },
    }
    cand_raw: dict[str, Any] = {
        **ref_raw,
        "executor_mode": "compile_only",
        "optimization": {
            "selected_branch": "m7b",
            "candidate_enabled": True,
            "candidate_id": "m7b-cpu-aot-v1",
            "candidate_mode": "compile_only",
            "branch_config": {"token_buckets": [4, 8, 16, 32], "compile_backend": "aot_eager"},
            "experimental_repro": True,
        },
    }
    ref_cfg: EngineConfigV1 = validate_engine_config(ref_raw)
    cand_cfg: EngineConfigV1 = validate_engine_config(cand_raw)

    pg = evaluate_profile_gate(
        ProfileGateMetrics(0.1, 50.0, 100.0, 0.1, 0.5, 10.0, profile_manifest_digest=BASELINE_MANIFEST_DIGEST)
    )
    sel = SelectionManifest(
        selected_branch="m7b",
        candidate_id="m7b-cpu-aot-v1",
        outcome="No-go",
        reference_config_digest=ref_cfg.digest,
        profile_gate_digest=pg.profile_gate_digest,
        trigger_evidence=pg.trigger_evidence,
        revisit_trigger={"cpu_test": True},
    )
    card = ExperimentCard(
        study_id="cpu-cmp-wl-mismatch",
        question="q",
        hypothesis="h",
        selected_branch="m7b",
        candidate_id="m7b-cpu-aot-v1",
        reference_config_digest=ref_cfg.digest,
        tuning_suite="t",
        tuning_suite_digest="a" * 64,
        held_out_suite="h",
        held_out_suite_digest="b" * 64,
        search_space={"candidate_mode": ["compile_only"]},
        adopt_rule="a",
        no_go_rule="n",
    )
    study = CandidateStudyManifestV1(
        study_id=card.study_id,
        selected_branch="m7b",
        candidate_id=card.candidate_id,
        selection_manifest_digest=sel.manifest_digest,
        experiment_card_digest=card.card_digest,
        reference_config_digest=ref_cfg.digest,
        candidate_config_digest=cand_cfg.digest,
        tuning_suite_digest="a" * 64,
        held_out_suite_digest="b" * 64,
        hardware_class="cpu",
        budget=card.budget,
    )
    study_path = tmp_path / "study.json"
    study_path.write_bytes(canonical_json_bytes(study.to_dict()))

    def _capture(cfg: EngineConfigV1, cap_dir: Path, *, prompt: str, max_tokens: int, req_id: str) -> None:
        kw = cfg.engine_kwargs()
        kw["capture_profile"] = "engine-r1"
        kw["capture_path"] = cap_dir
        eng = Engine(**kw)
        try:
            eng.generate(
                GenerationRequest(
                    model_spec_id=eng.model_spec_id,
                    prompt=prompt,
                    max_new_tokens=max_tokens,
                    sampling=SamplingSpec(mode="greedy", actual_seed=11),
                    request_id=req_id,
                )
            )
            eng.finalize_r1_capture()
        finally:
            eng.close()

    ref_cap = tmp_path / "cap-ref"
    cand_cap = tmp_path / "cap-cand-different"
    _capture(ref_cfg, ref_cap, prompt="hello", max_tokens=2, req_id="req-a")
    _capture(cand_cfg, cand_cap, prompt="completely different longer workload prompt", max_tokens=7, req_id="req-b")

    with pytest.raises(IllmError) as exc_info:
        compare_captures(ref_cap, cand_cap, study_path, offline=True)
    assert exc_info.value.code is ErrorCode.INVALID_ARGUMENT
