"""CPU unit and contract tests for v1.1.0 selection, config, MemoryPlan, and events."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import illm
from illm.canonical import canonical_json_bytes, sha256_json
from illm.config import (
    EngineConfigV1,
    OptimizationConfigV1,
    load_engine_config,
    validate_engine_config,
)
from illm.domain.batched_events import BatchedEvent, BatchedEventKind
from illm.domain.errors import ErrorCode, IllmError
from illm.memory import MemoryPlan, build_candidate_memory_plan, build_memory_plan
from illm.model.loader import build_weight_manifest, resolve_model
from illm.model.spec import ModelError
from illm.optimization import (
    CandidateStudyManifestV1,
    CapabilityManifest,
    CircuitBreakerConfig,
    ExperimentCard,
    FROZEN_GUARDRAILS,
    GatedOptimizationAdapter,
    NoCandidateProof,
    OptimizationDecision,
    OptimizationOutcomeRecord,
    PRIMARY_METRIC_ID,
    ProfileGateMetrics,
    ReferenceOnlyAdapter,
    SelectionManifest,
    evaluate_profile_gate,
    verify_candidate_study_manifest,
    verify_experiment_card,
    verify_no_candidate_proof,
    verify_optimization_outcome,
    verify_selection_manifest,
)

ROOT = Path(__file__).resolve().parents[2]
BASELINE_MANIFEST_DIGEST = "daf511dd849c7810ba1d2f545ae087b2de34eb96a32e98d9177049fe5016310e"


def test_optimization_modules_are_pure_and_torch_free() -> None:
    program = (
        "import sys; "
        "from illm.optimization import evaluate_profile_gate, CapabilityManifest, ReferenceOnlyAdapter; "
        "assert not any(name.split('.')[0] in {'torch', 'transformers', 'safetensors', 'tokenizers'} for name in sys.modules); "
        "print('ok')"
    )
    proc = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"


def test_package_version_bumped_to_v1_1_0() -> None:
    assert illm.__version__ == "1.1.0"


def test_profile_gate_binds_empirical_rtx3070_baseline_to_m7b_compile_only() -> None:
    caveats = (
        "ReferenceDecoder._record() executes ~578 .item() host syncs/step on eager path",
        "Pure-Python SamplingSpec v1 (83.51% of E2E wall) caps E2E gain at ~1.16x",
    )
    metrics = ProfileGateMetrics(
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
    decision = evaluate_profile_gate(metrics)
    assert decision.selected_branch == "m7b"
    assert decision.candidate_mode == "compile_only"
    assert decision.triggered_branches == ("m7b",)
    assert decision.trigger_evidence["selection_cardinality"] == 1
    assert decision.trigger_evidence["triggers"]["m7a"]["met"] is False
    assert decision.trigger_evidence["triggers"]["m7b"]["met"] is True
    assert decision.trigger_evidence["triggers"]["m7c"]["met"] is False
    assert decision.trigger_evidence["triggers"]["m7d"]["met"] is False
    assert decision.caveats == caveats
    assert len(decision.profile_gate_digest) == 64


def test_profile_gate_zero_one_cardinality_across_branches() -> None:
    no_cand = evaluate_profile_gate(
        ProfileGateMetrics(
            host_prepare_pct=1.0,
            launch_gap_pct=5.0,
            bucket_coverage_8=100.0,
            scheduler_prepare_pct=2.0,
            gpu_idle_overlap_pct=1.0,
            single_op_gpu_pct=10.0,
            profile_manifest_digest=BASELINE_MANIFEST_DIGEST,
        )
    )
    assert no_cand.selected_branch is None
    assert no_cand.candidate_mode is None
    assert no_cand.triggered_branches == ()
    assert no_cand.trigger_evidence["selection_cardinality"] == 0

    m7a_only = evaluate_profile_gate(
        ProfileGateMetrics(
            host_prepare_pct=18.0,
            launch_gap_pct=5.0,
            bucket_coverage_8=50.0,
            scheduler_prepare_pct=1.0,
            gpu_idle_overlap_pct=1.0,
            single_op_gpu_pct=5.0,
            profile_manifest_digest=BASELINE_MANIFEST_DIGEST,
        )
    )
    assert m7a_only.selected_branch == "m7a"
    assert m7a_only.candidate_mode is None

    m7c_only = evaluate_profile_gate(
        ProfileGateMetrics(
            host_prepare_pct=2.0,
            launch_gap_pct=5.0,
            bucket_coverage_8=50.0,
            scheduler_prepare_pct=15.0,
            gpu_idle_overlap_pct=8.0,
            single_op_gpu_pct=5.0,
            profile_manifest_digest=BASELINE_MANIFEST_DIGEST,
        )
    )
    assert m7c_only.selected_branch == "m7c"

    m7d_only = evaluate_profile_gate(
        ProfileGateMetrics(
            host_prepare_pct=2.0,
            launch_gap_pct=5.0,
            bucket_coverage_8=50.0,
            scheduler_prepare_pct=2.0,
            gpu_idle_overlap_pct=1.0,
            single_op_gpu_pct=32.0,
            profile_manifest_digest=BASELINE_MANIFEST_DIGEST,
        )
    )
    assert m7d_only.selected_branch == "m7d"

    multi_trigger = evaluate_profile_gate(
        ProfileGateMetrics(
            host_prepare_pct=15.0,
            launch_gap_pct=45.0,
            bucket_coverage_8=95.0,
            scheduler_prepare_pct=12.0,
            gpu_idle_overlap_pct=7.0,
            single_op_gpu_pct=25.0,
            profile_manifest_digest=BASELINE_MANIFEST_DIGEST,
        )
    )
    assert len(multi_trigger.triggered_branches) == 4
    assert multi_trigger.selected_branch == "m7b"
    assert multi_trigger.trigger_evidence["selection_cardinality"] == 1


def test_selection_manifest_no_candidate_card_study_and_outcome_roundtrips(tmp_path: Path) -> None:
    ref_cfg = load_engine_config(ROOT / "examples" / "v1.1" / "reference.yaml")
    decision = evaluate_profile_gate(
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
        outcome="No-go",
        reference_config_digest=ref_cfg.digest,
        profile_gate_digest=decision.profile_gate_digest,
        trigger_evidence=decision.trigger_evidence,
        revisit_trigger={"e2e_sampling_offloaded": True},
    )
    sel_path = tmp_path / "selection-manifest.json"
    sel_path.write_bytes(canonical_json_bytes(sel.to_dict()))
    assert verify_selection_manifest(sel_path) == sel

    # Cardinality / invariant rejections
    with pytest.raises(IllmError):
        SelectionManifest(
            selected_branch=None,
            candidate_id=None,
            outcome="Adopt",
            reference_config_digest=ref_cfg.digest,
            profile_gate_digest=decision.profile_gate_digest,
            trigger_evidence={"selection_cardinality": 0},
            revisit_trigger={"new_profile": True},
        )
    with pytest.raises(IllmError):
        SelectionManifest(
            selected_branch="m7b",
            candidate_id=None,
            outcome="No-go",
            reference_config_digest=ref_cfg.digest,
            profile_gate_digest=decision.profile_gate_digest,
            trigger_evidence={"selection_cardinality": 1},
            revisit_trigger={"new_profile": True},
        )

    proof = NoCandidateProof()
    proof_path = tmp_path / "no-candidate.json"
    proof_path.write_bytes(canonical_json_bytes(proof.to_dict()))
    assert verify_no_candidate_proof(proof_path) == proof

    with pytest.raises(IllmError):
        NoCandidateProof(candidate_dispatch_count=1)

    card = ExperimentCard(
        study_id="v1.1-m7b-study-1",
        question="Does M7b compile_only improve goodput on RTX 3070?",
        hypothesis="torch.compile reduces forward launch gap without breaking semantics.",
        selected_branch="m7b",
        candidate_id="m7b-compile-only-v1",
        reference_config_digest=ref_cfg.digest,
        tuning_suite="benchmark/suites/v1.1-m7b-tuning.yaml",
        tuning_suite_digest="a" * 64,
        held_out_suite="benchmark/suites/v1.1-m7b-held-out.yaml",
        held_out_suite_digest="b" * 64,
        search_space={"candidate_mode": ["compile_only"], "token_buckets": [[4, 8, 16, 32, 64, 96, 128, 256]]},
        adopt_rule=">=10% median goodput gain with 95% CI > 0 and all guardrails pass",
        no_go_rule="effect < 10% or guardrail failure",
        primary_metric=PRIMARY_METRIC_ID,
        guardrails=FROZEN_GUARDRAILS,
    )
    card_path = tmp_path / "experiment-card.yaml"
    card_path.write_bytes(canonical_json_bytes(card.to_dict()))
    assert verify_experiment_card(card_path) == card

    with pytest.raises(IllmError):
        ExperimentCard(
            study_id="bad",
            question="q",
            hypothesis="h",
            selected_branch="m7b",
            candidate_id="cid",
            reference_config_digest=ref_cfg.digest,
            tuning_suite="t",
            tuning_suite_digest="a" * 64,
            held_out_suite="h",
            held_out_suite_digest="b" * 64,
            search_space={"a": 1},
            adopt_rule="r1",
            no_go_rule="r2",
            guardrails=("illm.correctness.request_result.v1",),
        )

    study = CandidateStudyManifestV1(
        study_id=card.study_id,
        selected_branch="m7b",
        candidate_id=card.candidate_id,
        selection_manifest_digest=sel.manifest_digest,
        experiment_card_digest=card.card_digest,
        reference_config_digest=ref_cfg.digest,
        candidate_config_digest="c" * 64,
        tuning_suite_digest=card.tuning_suite_digest,
        held_out_suite_digest=card.held_out_suite_digest,
        hardware_class="nvidia-rtx-3070-sm86",
        budget=card.budget,
    )
    study_path = tmp_path / "study-manifest.json"
    study_path.write_bytes(canonical_json_bytes(study.to_dict()))
    assert verify_candidate_study_manifest(study_path) == study

    with pytest.raises(IllmError):
        CandidateStudyManifestV1(
            study_id="bad",
            selected_branch=None,  # type: ignore[arg-type]
            candidate_id="cid",
            selection_manifest_digest=sel.manifest_digest,
            experiment_card_digest=card.card_digest,
            reference_config_digest=ref_cfg.digest,
            candidate_config_digest="c" * 64,
            tuning_suite_digest="a" * 64,
            held_out_suite_digest="b" * 64,
            hardware_class="hw",
            budget=card.budget,
        )

    outcome = OptimizationOutcomeRecord(
        selected_branch="m7b",
        candidate_id="m7b-compile-only-v1",
        outcome="No-go",
        recommended_config_path="examples/v1.1/reference.yaml",
        revisit_trigger={"e2e_sampling_offloaded": True},
        evidence_digests={"selection": sel.manifest_digest, "study": study.study_digest},
    )
    outcome_path = tmp_path / "optimization-outcome.json"
    outcome_path.write_bytes(canonical_json_bytes(outcome.to_dict()))
    assert verify_optimization_outcome(outcome_path) == outcome

    with pytest.raises(IllmError):
        OptimizationOutcomeRecord(
            selected_branch="m7b",
            candidate_id="m7b-compile-only-v1",
            outcome="No-go",
            recommended_config_path="examples/v1.1/candidate.yaml",
            revisit_trigger={"e2e_sampling_offloaded": True},
            evidence_digests={"selection": sel.manifest_digest},
        )


def test_capability_manifest_reference_adapter_and_circuit_breaker() -> None:
    ref_adapter = ReferenceOnlyAdapter()
    dec = ref_adapter.evaluate_step(
        branch=None,
        device="cpu",
        runtime_dtype="fp32",
        kv_mode="paged",
        batching_mode="continuous_sync",
        batch_size=1,
        group_kind="mixed",
        token_count=4,
    )
    assert isinstance(dec, OptimizationDecision)
    assert dec.execution_path == "reference"
    assert ref_adapter.stats["dispatch_count"] == 0

    cap = CapabilityManifest(
        branches=("m7b",),
        devices=("cuda:0",),
        runtime_dtypes=("bf16",),
        kv_modes=("paged",),
        batching_modes=("continuous_sync",),
        max_batch_size=4,
        bucket_sizes=(4, 8, 16, 32, 64, 96, 128, 256),
        supports_mixed=True,
        supports_prefix_cache=True,
        supported_group_kinds=("mixed",),
        compile_backends=("inductor",),
    )
    assert cap.resolve_bucket(22) == 32
    assert cap.resolve_bucket(257) is None

    ok, reason = cap.check_support(
        branch="m7b",
        device="cuda:0",
        runtime_dtype="bf16",
        kv_mode="paged",
        batching_mode="continuous_sync",
        batch_size=2,
        group_kind="mixed",
        token_count=66,
        uses_prefix_cache=True,
        compile_backend="inductor",
    )
    assert ok is True and reason is None

    bad_ok, bad_reason = cap.check_support(
        branch="m7b",
        device="cuda:0",
        runtime_dtype="bf16",
        kv_mode="paged",
        batching_mode="continuous_sync",
        batch_size=2,
        group_kind="decode",
        token_count=16,
    )
    assert bad_ok is False
    assert bad_reason == "UNSUPPORTED_CAPABILITY:group_kind:decode"

    adapter = GatedOptimizationAdapter(
        branch="m7b",
        candidate_id="m7b-compile-only-v1",
        capability=cap,
        breaker_config=CircuitBreakerConfig(max_fallbacks=2, max_compiles=2, max_bucket_misses=2, max_errors=2),
    )
    d1 = adapter.evaluate_step(
        branch="m7b",
        device="cuda:0",
        runtime_dtype="bf16",
        kv_mode="paged",
        batching_mode="continuous_sync",
        batch_size=2,
        group_kind="mixed",
        token_count=10,
    )
    assert d1.execution_path == "candidate"
    # Bucket miss falls back cleanly; 3rd miss/fallback trips breaker
    for _ in range(3):
        fb = adapter.evaluate_step(
            branch="m7b",
            device="cuda:0",
            runtime_dtype="bf16",
            kv_mode="paged",
            batching_mode="continuous_sync",
            batch_size=2,
            group_kind="mixed",
            token_count=512,
        )
        assert fb.execution_path in {"fallback", "reference"}
    assert adapter.stats["circuit_open"] is True
    after_trip = adapter.evaluate_step(
        branch="m7b",
        device="cuda:0",
        runtime_dtype="bf16",
        kv_mode="paged",
        batching_mode="continuous_sync",
        batch_size=2,
        group_kind="mixed",
        token_count=10,
    )
    assert after_trip.execution_path == "reference"
    assert after_trip.fallback_reason is not None and after_trip.fallback_reason.startswith("CIRCUIT_OPEN:")


def test_optimization_config_v1_backward_compat_and_fail_closed_guards() -> None:
    v10_cfg = load_engine_config(ROOT / "examples" / "v1.0" / "single-gpu.yaml")
    assert v10_cfg.optimization is None
    assert "optimization" not in v10_cfg.to_dict()
    assert "optimization" not in v10_cfg.engine_kwargs()
    assert "executor_mode" not in v10_cfg.engine_kwargs()

    v11_ref = load_engine_config(ROOT / "examples" / "v1.1" / "reference.yaml")
    assert isinstance(v11_ref.optimization, OptimizationConfigV1)
    assert v11_ref.optimization.selected_branch == "m7b"
    assert v11_ref.optimization.candidate_enabled is False
    assert v11_ref.executor_mode == "eager"
    assert "optimization" in v11_ref.to_dict()
    assert v11_ref.engine_kwargs()["executor_mode"] == "eager"
    assert v11_ref.engine_kwargs()["optimization"] == v11_ref.optimization

    # Valid M7b compile_only candidate config
    base_raw: dict[str, Any] = {
        "schema_version": 1,
        "model": "fixture:tiny-decoder",
        "device": "cpu",
        "executor_mode": "compile_only",
        "optimization": {
            "selected_branch": "m7b",
            "candidate_enabled": True,
            "candidate_id": "m7b-compile-only-v1",
            "candidate_mode": "compile_only",
            "branch_config": {
                "token_buckets": [4, 8, 16, 32],
                "compile_backend": "aot_eager",
            },
            "experimental_repro": False,
        },
    }
    cand_cfg = validate_engine_config(base_raw)
    assert cand_cfg.executor_mode == "compile_only"
    assert cand_cfg.engine_kwargs()["executor_mode"] == "compile_only"

    # No-go experimental_repro enforcement
    with pytest.raises(IllmError) as nogo_exc:
        validate_engine_config(base_raw, release_outcome="No-go")
    assert nogo_exc.value.code is ErrorCode.UNSUPPORTED

    repro_raw = dict(base_raw)
    repro_raw["optimization"] = {**base_raw["optimization"], "experimental_repro": True}
    assert validate_engine_config(repro_raw, release_outcome="No-go").optimization is not None

    # Unimplemented branch rejection (m7a, m7c, m7d)
    for unimpl in ("m7a", "m7c", "m7d"):
        with pytest.raises(IllmError) as unimpl_exc:
            validate_engine_config({
                "schema_version": 1,
                "model": "fixture:tiny-decoder",
                "optimization": {
                    "selected_branch": unimpl,
                    "candidate_enabled": True,
                    "candidate_id": f"{unimpl}-cand",
                },
            })
        assert unimpl_exc.value.code is ErrorCode.UNSUPPORTED

    # Multi-branch, cross-branch, and out-of-scope v1.2/v1.3/multi-GPU rejections
    bad_configs: list[tuple[dict[str, Any], ErrorCode]] = [
        ({"optimization": {"selected_branch": ["m7a", "m7b"]}}, ErrorCode.UNSUPPORTED),
        ({"optimization": {"selected_branch": "m7a,m7b"}}, ErrorCode.UNSUPPORTED),
        ({"optimization": {"selected_branch": None, "candidate_enabled": True}}, ErrorCode.INVALID_ARGUMENT),
        ({"optimization": {"selected_branch": None, "candidate_id": "x"}}, ErrorCode.INVALID_ARGUMENT),
        ({"optimization": {"selected_branch": "m7b", "unknown_opt_key": 1}}, ErrorCode.UNSUPPORTED_SCHEMA),
        (
            {
                "executor_mode": "eager",
                "optimization": {
                    "selected_branch": "m7b",
                    "candidate_enabled": True,
                    "candidate_id": "cid",
                    "candidate_mode": "eager",
                },
            },
            ErrorCode.UNSUPPORTED,
        ),
        (
            {
                "executor_mode": "compile_only",
                "optimization": {
                    "selected_branch": "m7b",
                    "candidate_enabled": True,
                    "candidate_id": "cid",
                    "candidate_mode": "compile_only",
                    "branch_config": {"input_rows": 4},
                },
            },
            ErrorCode.UNSUPPORTED,
        ),
        (
            {
                "optimization": {
                    "selected_branch": "m7b",
                    "branch_config": {"grammar": "json"},
                }
            },
            ErrorCode.UNSUPPORTED,
        ),
        (
            {
                "optimization": {
                    "selected_branch": "m7b",
                    "branch_config": {"draft_model": "qwen-0.5b"},
                }
            },
            ErrorCode.UNSUPPORTED,
        ),
        (
            {
                "optimization": {
                    "selected_branch": "m7b",
                    "branch_config": {"tp_degree": 2},
                }
            },
            ErrorCode.UNSUPPORTED,
        ),
    ]
    for patch_fields, expected_code in bad_configs:
        bad = {"schema_version": 1, "model": "fixture:tiny-decoder", **patch_fields}
        with pytest.raises(IllmError) as exc:
            validate_engine_config(bad)
        assert exc.value.code is expected_code, f"for {patch_fields}: got {exc.value.code}"


def test_memory_plan_candidate_workspace_accounting_preserves_reference_kv() -> None:
    source = resolve_model(project_root=ROOT)
    manifest = build_weight_manifest(source.weight_paths, source.spec)
    loaded: Any = SimpleNamespace(
        spec=source.spec,
        weight_manifest=manifest,
        max_context_tokens=source.max_context_tokens,
        reference=SimpleNamespace(canonical_weight=lambda _name: SimpleNamespace(device="cpu")),
    )
    ref_plan = build_memory_plan(
        loaded,
        "paged",
        64,
        1 << 32,
        device="cpu",
        max_active_sequences=2,
        page_size_tokens=16,
    )
    assert ref_plan.candidate_workspace_bytes == 0
    assert "candidate_workspace_bytes" not in ref_plan.to_dict()
    assert ref_plan.digest == build_memory_plan(
        loaded,
        "paged",
        64,
        1 << 32,
        device="cpu",
        max_active_sequences=2,
        page_size_tokens=16,
    ).digest

    cand_plan = build_candidate_memory_plan(
        loaded,
        "paged",
        64,
        1 << 32,
        candidate_workspace_bytes=1024 * 1024,
        device="cpu",
        max_active_sequences=2,
        page_size_tokens=16,
    )
    assert isinstance(cand_plan, MemoryPlan)
    assert cand_plan.candidate_workspace_bytes == 1024 * 1024
    assert cand_plan.to_dict()["candidate_workspace_bytes"] == 1024 * 1024
    assert cand_plan.max_kv_pages == ref_plan.max_kv_pages
    assert cand_plan.capacity_tokens == ref_plan.capacity_tokens
    assert cand_plan.required_bytes > ref_plan.required_bytes
    assert cand_plan.digest != ref_plan.digest

    # Huge candidate workspace cannot silently shrink max_kv_pages; exceeds budget instead.
    over_plan = build_candidate_memory_plan(
        loaded,
        "paged",
        64,
        ref_plan.required_bytes + 4096,
        candidate_workspace_bytes=8 * 1024 * 1024,
        device="cpu",
        max_active_sequences=2,
        page_size_tokens=16,
        reference_plan=ref_plan,
    )
    assert over_plan.max_kv_pages == ref_plan.max_kv_pages
    assert over_plan.fits_budget is False
    with pytest.raises(ModelError):
        over_plan.require_admission(1)


def test_batched_events_3500_to_3508_contract_and_privacy() -> None:
    expected_codes: dict[int, tuple[BatchedEventKind, str, dict[str, Any]]] = {
        3500: (BatchedEventKind.OPTIMIZATION_SELECTED, "optimization.selected", {
            "selection_manifest_digest": "a" * 64,
            "selected_branch": "m7b",
            "outcome": "No-go",
            "reference_config_digest": "b" * 64,
        }),
        3501: (BatchedEventKind.CANDIDATE_DISPATCHED, "optimization.candidate_dispatched", {
            "step_id": 1,
            "branch": "m7b",
            "candidate_id": "m7b-compile-only-v1",
            "execution_path": "candidate",
            "capability_supported": True,
            "conversion_cost_ns": 1200,
        }),
        3502: (BatchedEventKind.CANDIDATE_FALLBACK, "optimization.candidate_fallback", {
            "step_id": 2,
            "branch": "m7b",
            "fallback_reason": "UNSUPPORTED_CAPABILITY:bucket_miss:300",
            "execution_path": "fallback",
        }),
        3503: (BatchedEventKind.CANDIDATE_ERROR, "optimization.candidate_error", {
            "step_id": 3,
            "branch": "m7b",
            "error_code": "NUMERICAL_ERROR",
            "reason": "non_finite_logits",
            "circuit_open": True,
        }),
        3504: (BatchedEventKind.STUDY_RUN_STARTED, "study.run_started", {
            "study_id": "v1.1-m7b",
            "study_digest": "c" * 64,
            "suite": "held-out",
            "phase": "candidate",
            "run_index": 0,
        }),
        3505: (BatchedEventKind.STUDY_RUN_FINISHED, "study.run_finished", {
            "study_id": "v1.1-m7b",
            "study_digest": "c" * 64,
            "suite": "held-out",
            "phase": "candidate",
            "run_index": 0,
            "status": "pass",
        }),
        3506: (BatchedEventKind.OPTIMIZATION_OUTCOME, "optimization.outcome", {
            "selected_branch": "m7b",
            "outcome": "No-go",
            "recommended_config_path": "examples/v1.1/reference.yaml",
            "outcome_digest": "d" * 64,
        }),
        3507: (BatchedEventKind.EXTERNAL_GAP_RUN_STARTED, "external_gap.run_started", {
            "study_id": "v1.1-gap",
            "study_digest": "e" * 64,
            "engine": "vllm",
            "execution_policy": "r2_skip_external_containers",
        }),
        3508: (BatchedEventKind.EXTERNAL_GAP_RUN_FINISHED, "external_gap.run_finished", {
            "study_id": "v1.1-gap",
            "study_digest": "e" * 64,
            "engine": "vllm",
            "status": "skipped_disk_policy",
        }),
    }
    for code, (kind, wire_name, payload) in expected_codes.items():
        assert int(kind) == code
        assert kind.wire_name == wire_name
        assert kind.replay_critical is False
        ev = BatchedEvent(
            producer="engine.test",
            producer_seq_no=code - 3500,
            monotonic_ns=1000 + code,
            kind=kind,
            payload=payload,
        )
        roundtrip = BatchedEvent.from_dict(json.loads(ev.to_json_line()))
        assert roundtrip == ev

    # Privacy & missing field rejection
    with pytest.raises(IllmError) as priv_exc:
        BatchedEvent(
            producer="engine.test",
            producer_seq_no=0,
            monotonic_ns=1,
            kind=BatchedEventKind.CANDIDATE_DISPATCHED,
            payload={
                "step_id": 1,
                "branch": "m7b",
                "candidate_id": "cid",
                "execution_path": "candidate",
                "capability_supported": True,
                "conversion_cost_ns": 0,
                "prompt": "secret",
            },
        )
    assert priv_exc.value.code is ErrorCode.CAPTURE_CORRUPT

    with pytest.raises(IllmError) as miss_exc:
        BatchedEvent(
            producer="engine.test",
            producer_seq_no=0,
            monotonic_ns=1,
            kind=BatchedEventKind.OPTIMIZATION_SELECTED,
            payload={"selected_branch": "m7b"},
        )
    assert miss_exc.value.code is ErrorCode.CAPTURE_CORRUPT
