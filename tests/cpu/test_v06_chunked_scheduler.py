"""CPU unit and property tests for V0.6 pure chunked scheduler, progress, admission, and liveness."""

from __future__ import annotations

import ast
import json
import math
import random
from pathlib import Path
from typing import Any

import pytest

from illm.domain.errors import ErrorCode, IllmError
from illm.engine.admission import AdmissionConfig, HardAdmission
from illm.scheduler import (
    ChunkPolicyV1,
    ChunkRangeSpec,
    DecisionReasonV1 as R,
    DecodeReservationV1,
    EngineSnapshot,
    ExecutionGroupSpec,
    PrefillProgressV1,
    PreemptionPolicy,
    RequestSnapshot,
    SUPPORTED_DECODE_RESERVATION_POLICIES,
    SUPPORTED_PREFILL_MODES,
    SchedulePlanV1,
    Scheduler,
    StepBudgetV1,
)
from illm.scheduler.preemption import (
    ELIGIBLE,
    INELIGIBLE_HISTORY_EXCEEDS_PREFILL_LIMIT,
    VictimCandidate,
)


ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN_PREFIX_TERMS = (
    "prefix_index",
    "prefix_hit",
    "prefix_reuse",
    "radix_tree",
    "cache_owner",
    "cache_eviction",
)


def _req(
    request_id: str,
    seq: int,
    *,
    phase: str = "WAITING",
    prompt: int = 8,
    max_new: int = 4,
    gen: int = 0,
    kv_valid: int | None = None,
    committed_context: int = 0,
    wait_steps: int = 0,
    has_slot: bool = False,
    cancel: bool = False,
    required_kv_pages: int = 1,
    allocated_kv_pages: int = 0,
    is_recomputing: bool = False,
    needs_decode_page: bool = False,
    stepped_this_cycle: bool = False,
    preemption_count: int = 0,
    steps_since_last_resume: int = 2,
    reclaimable_pages: int = 0,
    request_generation: int = 0,
    expected_table_version: int = 0,
    prefill_chunks_committed: int = 0,
) -> RequestSnapshot:
    eff_kv = (prompt + max(0, gen - 1)) if kv_valid is None and phase == "DECODING" else (kv_valid or 0)
    return RequestSnapshot(
        request_id=request_id,
        enqueue_seq_no=seq,
        phase=phase,
        prompt_tokens=prompt,
        max_new_tokens=max_new,
        generated_tokens=gen,
        kv_valid_tokens=eff_kv,
        waiting_steps=wait_steps,
        has_contiguous_slot=has_slot,
        cancel_requested=cancel,
        required_kv_pages=required_kv_pages,
        preemption_count=preemption_count,
        steps_since_last_resume=steps_since_last_resume,
        request_generation=request_generation,
        expected_table_version=expected_table_version,
        reclaimable_pages=reclaimable_pages,
        needs_decode_page=needs_decode_page,
        stepped_this_cycle=stepped_this_cycle,
        committed_context_tokens=committed_context,
        is_recomputing=is_recomputing,
        allocated_kv_pages=allocated_kv_pages,
        prefill_chunks_committed=prefill_chunks_committed,
    )


def _assert_no_prefix_fields(obj: Any) -> None:
    serialized = json.dumps(obj, sort_keys=True).lower()
    for term in FORBIDDEN_PREFIX_TERMS:
        assert term not in serialized, f"forbidden prefix term {term!r} leaked into {serialized}"


def test_scheduler_modules_remain_torch_time_and_outer_layer_free() -> None:
    forbidden = {"torch", "time", "illm.cli", "illm.capture", "illm.observability", "illm.release", "illm.replay"}
    for filename in ("continuous.py", "preemption.py"):
        source = (ROOT / "src" / "illm" / "scheduler" / filename).read_text(encoding="utf-8")
        tree = ast.parse(source)
        imports: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module)
        assert not any(any(name == item or name.startswith(item + ".") for item in forbidden) for name in imports)


def test_v06_pure_contracts_and_validation() -> None:
    assert SUPPORTED_PREFILL_MODES == ("full", "chunked")
    assert SUPPORTED_DECODE_RESERVATION_POLICIES == ("one_token_per_eligible_decode_v1",)

    prog = PrefillProgressV1(
        request_id="req-1",
        request_generation=0,
        total_prefill_tokens=10,
        committed_context_tokens=4,
        chunk_size_tokens=4,
        chunks_committed=1,
        is_recompute=False,
    )
    assert prog.remaining_tokens == 6
    assert prog.is_complete is False
    assert prog.to_dict()["committed_context_tokens"] == 4
    prog_done = PrefillProgressV1("req-1", 0, 10, 10, 4, chunks_committed=3)
    assert prog_done.remaining_tokens == 0
    assert prog_done.is_complete is True

    with pytest.raises(IllmError) as exc:
        PrefillProgressV1("req-1", 0, 10, 11, 4)
    assert exc.value.code is ErrorCode.INVALID_ARGUMENT

    policy = ChunkPolicyV1(prefill_mode="chunked", chunk_size_tokens=8)
    assert len(policy.digest) == 64
    assert ChunkPolicyV1(prefill_mode="full").chunk_size_tokens is None
    with pytest.raises(IllmError) as bad_pol:
        ChunkPolicyV1(prefill_mode="chunked", chunk_size_tokens=None)
    assert bad_pol.value.code is ErrorCode.INVALID_ARGUMENT
    with pytest.raises(IllmError) as bad_mode:
        ChunkPolicyV1(prefill_mode="adaptive")
    assert bad_mode.value.code is ErrorCode.UNSUPPORTED

    res = DecodeReservationV1(
        policy="one_token_per_eligible_decode_v1",
        reserved_request_ids=("d0", "d1"),
        reserved_tokens=2,
        deferred_request_ids=("d2",),
        defer_reasons=(("d2", R.DEFERRED_FAIRNESS_RESERVATION.value),),
    )
    assert res.to_dict()["reserved_tokens"] == 2
    with pytest.raises(IllmError):
        DecodeReservationV1("one_token_per_eligible_decode_v1", ("d0",), 2)

    spec = ChunkRangeSpec("r1", "prefill", 4, 4, 8, 10, is_final_chunk=False)
    assert spec.to_dict()["end_token"] == 8
    with pytest.raises(IllmError):
        ChunkRangeSpec("d0", "decode", 0, 1, 1, 1, is_final_chunk=True)
    with pytest.raises(IllmError):
        ChunkRangeSpec("d0", "decode", 3, 2, 5, 5, is_final_chunk=True)

    with pytest.raises(IllmError) as bad_step_mode:
        StepBudgetV1(16, 8, 2, prefill_mode="unknown")
    assert bad_step_mode.value.code is ErrorCode.UNSUPPORTED
    with pytest.raises(IllmError) as bad_res_pol:
        StepBudgetV1(16, 8, 2, decode_reservation_policy="unknown")
    assert bad_res_pol.value.code is ErrorCode.UNSUPPORTED
    with pytest.raises(IllmError) as missing_chunk:
        StepBudgetV1(16, 8, 2, prefill_mode="chunked", chunk_size_tokens=None)
    assert missing_chunk.value.code is ErrorCode.INVALID_ARGUMENT
    with pytest.raises(IllmError) as oversized_chunk:
        StepBudgetV1(16, 8, 2, prefill_mode="chunked", chunk_size_tokens=9)
    assert oversized_chunk.value.code is ErrorCode.INVALID_ARGUMENT

    mixed_group = ExecutionGroupSpec("g0", "mixed", ("d0", "p0"), (1, 4), 5)
    assert mixed_group.total_compute_tokens == 5
    with pytest.raises(IllmError):
        ExecutionGroupSpec("g0", "mixed", ("d0", "p0"), (1, 4), 6)


def test_hard_admission_chunked_vs_full_and_preemption_long_history() -> None:
    cfg_full = AdmissionConfig(
        max_active_sequences=2,
        max_queued_requests=4,
        max_queued_tokens=200,
        max_step_tokens=16,
        max_prefill_tokens_per_step=8,
        capacity_tokens=64,
        prefill_mode="full",
    )
    adm_full = HardAdmission(cfg_full)
    with pytest.raises(IllmError) as full_exc:
        adm_full.admit(
            prompt_tokens=17, max_new_tokens=4, queued_requests=0, queued_tokens=0, active_requests=0, draining=False
        )
    assert full_exc.value.code is ErrorCode.CONTEXT_LIMIT_EXCEEDED
    assert full_exc.value.details is not None
    assert full_exc.value.details["reason"] == "PREFILL_LIMIT_EXCEEDED"

    cfg_chunked = AdmissionConfig(
        max_active_sequences=2,
        max_queued_requests=4,
        max_queued_tokens=200,
        max_step_tokens=16,
        max_prefill_tokens_per_step=8,
        capacity_tokens=64,
        prefill_mode="chunked",
    )
    adm_chunked = HardAdmission(cfg_chunked)
    out = adm_chunked.admit(
        prompt_tokens=25, max_new_tokens=4, queued_requests=0, queued_tokens=0, active_requests=0, draining=False
    )
    assert out.accepted and out.enqueue_seq_no == 0

    # capacity_tokens, draining, and queue/watermarks still enforced in chunked mode
    with pytest.raises(IllmError) as cap_exc:
        adm_chunked.admit(
            prompt_tokens=60, max_new_tokens=5, queued_requests=0, queued_tokens=0, active_requests=0, draining=False
        )
    assert cap_exc.value.code is ErrorCode.CONTEXT_LIMIT_EXCEEDED
    with pytest.raises(IllmError) as drain_exc:
        adm_chunked.admit(
            prompt_tokens=4, max_new_tokens=2, queued_requests=0, queued_tokens=0, active_requests=0, draining=True
        )
    assert drain_exc.value.code is ErrorCode.OVERLOADED

    with pytest.raises(IllmError) as bad_adm_mode:
        AdmissionConfig(prefill_mode="bad")
    assert bad_adm_mode.value.code is ErrorCode.UNSUPPORTED

    # PreemptionPolicy: allow_long_history_recompute=False vs True
    cand = VictimCandidate("long-req", "ACTIVE", 0, committed_history_tokens=20, reclaimable_pages=5, preemption_count=0, steps_since_last_resume=3)
    pol_full = PreemptionPolicy(max_prefill_tokens_per_step=8, allow_long_history_recompute=False)
    pol_chunked = PreemptionPolicy(max_prefill_tokens_per_step=8, allow_long_history_recompute=True)
    assert pol_full.evaluate_candidate(cand).reason == INELIGIBLE_HISTORY_EXCEEDS_PREFILL_LIMIT
    assert pol_chunked.evaluate_candidate(cand).reason == ELIGIBLE


def test_full_mode_preserves_v05_plan_digest_and_groups() -> None:
    scheduler = Scheduler()
    snap = EngineSnapshot(
        snapshot_version=4,
        step_id=2,
        waiting=(_req("w0", 1, prompt=4),),
        active_decode=(_req("d0", 0, phase="DECODING", prompt=4, gen=1, has_slot=True),),
        free_contiguous_slots=2,
    )
    budget_default = StepBudgetV1(max_step_tokens=16, max_prefill_tokens_per_step=8, max_active_sequences=3)
    budget_explicit_full = StepBudgetV1(
        max_step_tokens=16, max_prefill_tokens_per_step=8, max_active_sequences=3, prefill_mode="full"
    )
    plan_a = scheduler.plan(snap, budget_default)
    plan_b = scheduler.plan(snap, budget_explicit_full)
    assert plan_a == plan_b
    assert plan_a.plan_digest == plan_b.plan_digest
    assert plan_a.prefill_mode == "full"
    assert plan_a.mixed_group is None
    assert plan_a.mixed_rows == ()
    assert plan_a.decode_group is not None and plan_a.prefill_group is not None


def test_decode_reservation_and_remaining_budget_chunk_ranges() -> None:
    scheduler = Scheduler()
    budget = StepBudgetV1(
        max_step_tokens=10,
        max_prefill_tokens_per_step=8,
        max_active_sequences=4,
        prefill_mode="chunked",
        chunk_size_tokens=4,
    )
    # 2 active decodes consume 2 tokens -> remaining step budget = 8, chunk_size = 4
    # Active PREFILLING p0 (committed=4, prompt=10 -> remaining=6 -> chunk [4, 8))
    # Waiting w0 (prompt=5 -> remaining=5, remaining_prefill_budget=4 -> chunk [0, 4))
    snap = EngineSnapshot(
        snapshot_version=1,
        step_id=0,
        waiting=(_req("w0", 3, prompt=5),),
        active_decode=(
            _req("d0", 0, phase="DECODING", prompt=4, gen=2, has_slot=True),
            _req("d1", 1, phase="DECODING", prompt=3, gen=1, has_slot=True),
            _req("p0", 2, phase="PREFILLING", prompt=10, committed_context=4, kv_valid=4, has_slot=True),
        ),
        free_contiguous_slots=1,
    )
    plan = scheduler.plan(snap, budget)
    assert plan.prefill_mode == "chunked"
    assert plan.decode_group is None and plan.prefill_group is None
    assert plan.mixed_group is not None
    assert plan.budget_tokens_used == 10
    assert plan.prefill_tokens_used == 8
    assert plan.decode_reservation is not None
    assert plan.decode_reservation.reserved_request_ids == ("d0", "d1")
    assert plan.decode_reservation.reserved_tokens == 2
    assert [(r.request_id, r.row_type, r.start_token, r.query_len, r.end_token, r.is_final_chunk) for r in plan.mixed_rows] == [
        ("d0", "decode", 5, 1, 6, True),
        ("d1", "decode", 3, 1, 4, True),
        ("p0", "prefill", 4, 4, 8, False),
        ("w0", "prefill", 0, 4, 4, False),
    ]
    assert len({r.request_id for r in plan.mixed_rows}) == len(plan.mixed_rows)
    _assert_no_prefix_fields(plan.to_dict())

    # Priority order check: RECOMPUTING -> PREFILLING -> PREEMPTED -> WAITING
    snap_prio = EngineSnapshot(
        snapshot_version=2,
        step_id=1,
        waiting=(_req("w0", 4, prompt=4),),
        active_decode=(
            _req("p0", 2, phase="PREFILLING", prompt=6, committed_context=2, kv_valid=2, has_slot=True),
            _req("rec0", 1, phase="RECOMPUTING", prompt=8, committed_context=4, kv_valid=4, is_recomputing=True, has_slot=True),
        ),
        preempted=(_req("pre0", 3, phase="PREEMPTED", prompt=6, committed_context=0, preemption_count=1),),
        free_contiguous_slots=2,
    )
    budget_tight = StepBudgetV1(
        max_step_tokens=6,
        max_prefill_tokens_per_step=6,
        max_active_sequences=4,
        prefill_mode="chunked",
        chunk_size_tokens=4,
    )
    plan_prio = scheduler.plan(snap_prio, budget_tight)
    assert [(r.request_id, r.row_type, r.query_len) for r in plan_prio.mixed_rows] == [
        ("rec0", "recompute", 4),
        ("p0", "prefill", 2),
    ]
    reasons = {d.request_id: d.reason for d in plan_prio.decisions}
    assert reasons["rec0"] == R.SELECTED_RECOMPUTE_CHUNK.value
    assert reasons["p0"] == R.SELECTED_PREFILL_CHUNK.value
    assert reasons["pre0"] == R.DEFERRED_TOKEN_BUDGET.value
    assert reasons["w0"] == R.DEFERRED_TOKEN_BUDGET.value


def test_decode_saturation_anti_starvation_fairness_floor_and_guards() -> None:
    scheduler = Scheduler()
    budget = StepBudgetV1(
        max_step_tokens=4,
        max_prefill_tokens_per_step=4,
        max_active_sequences=6,
        decode_protection=True,
        aging_threshold_steps=3,
        scheduler_policy="fcfs_aging_v1",
        prefill_mode="chunked",
        chunk_size_tokens=4,
    )
    decodes = tuple(
        _req(f"d{i}", i, phase="DECODING", prompt=4, gen=1, has_slot=True)
        for i in range(4)
    )

    # 1. Decode saturation + aged runnable waiting request -> bounded fairness floor reserves >=1 token for prefill
    snap_sat = EngineSnapshot(
        snapshot_version=10,
        step_id=5,
        waiting=(_req("w-aged", 10, prompt=6, wait_steps=3),),
        active_decode=decodes,
        free_contiguous_slots=2,
    )
    plan_sat = scheduler.plan(snap_sat, budget)
    assert plan_sat.decode_reservation is not None
    assert plan_sat.decode_reservation.reserved_tokens == 2  # fairness_floor = min(4, 6, 4, max(1, 4//2)) = 2
    assert set(plan_sat.decode_reservation.deferred_request_ids) == {"d2", "d3"}
    assert dict(plan_sat.decode_reservation.defer_reasons) == {
        "d2": R.DEFERRED_FAIRNESS_RESERVATION.value,
        "d3": R.DEFERRED_FAIRNESS_RESERVATION.value,
    }
    prefill_rows = [r for r in plan_sat.mixed_rows if r.row_type != "decode"]
    assert len(prefill_rows) == 1
    assert prefill_rows[0].request_id == "w-aged"
    assert prefill_rows[0].query_len == 2
    reasons = {d.request_id: d.reason for d in plan_sat.decisions}
    assert reasons["w-aged"] == R.SELECTED_PREFILL_CHUNK_AGING.value
    assert reasons["d2"] == R.DEFERRED_FAIRNESS_RESERVATION.value

    # 2. If aged WAITING request is blocked by max_active_sequences, decodes are NOT throttled!
    budget_seq_full = StepBudgetV1(
        max_step_tokens=4,
        max_prefill_tokens_per_step=4,
        max_active_sequences=4,  # already 4 active decodes -> waiting request blocked by DEFERRED_MAX_SEQUENCES
        decode_protection=True,
        aging_threshold_steps=3,
        scheduler_policy="fcfs_aging_v1",
        prefill_mode="chunked",
        chunk_size_tokens=4,
    )
    plan_no_throttle = scheduler.plan(snap_sat, budget_seq_full)
    assert plan_no_throttle.decode_reservation is not None
    assert plan_no_throttle.decode_reservation.reserved_tokens == 4
    assert [r.request_id for r in plan_no_throttle.mixed_rows] == ["d0", "d1", "d2", "d3"]
    assert {d.request_id: d.reason for d in plan_no_throttle.decisions}["w-aged"] == R.DEFERRED_MAX_SEQUENCES.value

    # 3. Without aging (young waiting), decode saturation defers waiting with DEFERRED_TOKEN_BUDGET and 5th decode with DEFERRED_TOKEN_BUDGET
    snap_young = EngineSnapshot(
        snapshot_version=11,
        step_id=6,
        waiting=(_req("w-young", 10, prompt=6, wait_steps=1),),
        active_decode=(
            *decodes,
            _req("d4", 4, phase="DECODING", prompt=4, gen=1, has_slot=True),
        ),
        free_contiguous_slots=1,
    )
    plan_young = scheduler.plan(snap_young, budget)
    assert plan_young.decode_reservation is not None
    assert plan_young.decode_reservation.reserved_tokens == 4
    assert plan_young.decode_reservation.defer_reasons == (("d4", R.DEFERRED_TOKEN_BUDGET.value),)


def test_in_progress_reserved_pages_prevents_multi_prefilling_kv_deadlock() -> None:
    scheduler = Scheduler()
    budget = StepBudgetV1(
        max_step_tokens=16,
        max_prefill_tokens_per_step=16,
        max_active_sequences=4,
        prefill_mode="chunked",
        chunk_size_tokens=4,
        preemption_mode="disabled",
    )
    # page_size=4, free_kv_pages=2.
    # p0 is active PREFILLING: prompt=10 (needs 3 total pages), committed=4, allocated=1 -> needs 2 more pages!
    # Therefore in_progress_reserved_pages == 2 -> available_for_new == 0!
    # New waiting w0 must NOT be admitted to steal a page from p0.
    snap = EngineSnapshot(
        snapshot_version=1,
        step_id=1,
        waiting=(_req("w0", 1, prompt=4, required_kv_pages=1),),
        active_decode=(
            _req(
                "p0",
                0,
                phase="PREFILLING",
                prompt=10,
                committed_context=4,
                kv_valid=4,
                has_slot=True,
                allocated_kv_pages=1,
            ),
        ),
        free_contiguous_slots=2,
        free_kv_pages=2,
        page_size_tokens=4,
    )
    plan = scheduler.plan(snap, budget)
    assert [(r.request_id, r.start_token, r.end_token) for r in plan.mixed_rows] == [("p0", 4, 8)]
    reasons = {d.request_id: d.reason for d in plan.decisions}
    assert reasons["p0"] == R.SELECTED_PREFILL_CHUNK.value
    assert reasons["w0"] == R.DEFERRED_KV_CAPACITY.value


@pytest.mark.property
def test_chunked_scheduler_property_1000_steps_budget_cursor_and_liveness() -> None:
    scheduler = Scheduler()
    rng = random.Random(20261231)
    total_steps = 0

    for trace_idx in range(90):
        page_size = rng.choice((2, 4, 8))
        max_active = rng.randint(2, 5)
        max_prefill = rng.randint(4, 16)
        max_step = max_prefill + rng.randint(0, 8)
        chunk_size = rng.choice((1, page_size, min(max_prefill, 2 * page_size + 1)))
        chunk_size = max(1, min(chunk_size, max_prefill))
        use_paged = rng.choice((True, False))
        preemption_mode = "recompute" if (use_paged and rng.choice((True, False))) else "disabled"
        max_prompt_cap = max_prefill + page_size + 3
        max_new_cap = 5
        max_single_req_pages = math.ceil((max_prompt_cap + max_new_cap) / page_size)
        if not use_paged:
            max_pages = None
        else:
            max_pages = max_active * max_single_req_pages

        budget = StepBudgetV1(
            max_step_tokens=max_step,
            max_prefill_tokens_per_step=max_prefill,
            max_active_sequences=max_active,
            decode_protection=True,
            aging_threshold_steps=3,
            scheduler_policy="fcfs_aging_v1",
            preemption_mode=preemption_mode,
            max_preemptions_per_request=4,
            min_residency_steps=1,
            prefill_mode="chunked",
            chunk_size_tokens=chunk_size,
        )

        num_reqs = rng.randint(5, 10)
        arrivals: list[tuple[int, RequestSnapshot]] = []
        for r in range(num_reqs):
            prompt_len = rng.randint(1, max_prompt_cap)
            max_new = rng.randint(1, max_new_cap)
            arrivals.append(
                (
                    rng.randint(0, 6),
                    _req(
                        f"t{trace_idx}-r{r}",
                        r,
                        prompt=prompt_len,
                        max_new=max_new,
                        required_kv_pages=math.ceil(prompt_len / page_size),
                    ),
                )
            )

        waiting: dict[str, RequestSnapshot] = {}
        preempted: dict[str, RequestSnapshot] = {}
        active: dict[str, RequestSnapshot] = {}
        finished: set[str] = set()
        free_pages = max_pages
        step_id = 0
        version = 0

        while len(finished) < num_reqs and step_id < 250:
            for arr_step, req in arrivals:
                if (
                    arr_step == step_id
                    and req.request_id not in finished
                    and req.request_id not in waiting
                    and req.request_id not in active
                    and req.request_id not in preempted
                ):
                    waiting[req.request_id] = req

            snap = EngineSnapshot(
                snapshot_version=version,
                step_id=step_id,
                waiting=tuple(waiting.values()),
                active_decode=tuple(active.values()),
                preempted=tuple(preempted.values()),
                free_contiguous_slots=max_active - len(active),
                free_kv_pages=free_pages,
                page_size_tokens=page_size if use_paged else None,
            )
            plan = scheduler.plan(snap, budget)
            assert plan.plan_digest == scheduler.plan(snap, budget).plan_digest
            assert plan.prefill_mode == "chunked"
            assert plan.decode_group is None and plan.prefill_group is None
            assert plan.budget_tokens_used <= budget.max_step_tokens
            assert plan.prefill_tokens_used <= budget.max_prefill_tokens_per_step
            assert plan.active_sequences_planned <= budget.max_active_sequences
            assert sum(row.query_len for row in plan.mixed_rows) == plan.budget_tokens_used
            assert (
                sum(row.query_len for row in plan.mixed_rows if row.row_type != "decode")
                == plan.prefill_tokens_used
            )
            assert len({row.request_id for row in plan.mixed_rows}) == len(plan.mixed_rows)
            _assert_no_prefix_fields(plan.to_dict())

            # Process preemption intents first
            for intent in plan.preemption_intents:
                vic = active.pop(intent.request_id)
                if free_pages is not None:
                    free_pages += vic.allocated_kv_pages
                preempted[vic.request_id] = _req(
                    vic.request_id,
                    vic.enqueue_seq_no,
                    phase="PREEMPTED",
                    prompt=vic.prompt_tokens + vic.generated_tokens,
                    max_new=vic.max_new_tokens,
                    gen=vic.generated_tokens,
                    kv_valid=0,
                    committed_context=0,
                    has_slot=False,
                    allocated_kv_pages=0,
                    preemption_count=vic.preemption_count + 1,
                    request_generation=vic.request_generation + 1,
                    is_recomputing=True,
                )

            planned_ids = {row.request_id for row in plan.mixed_rows}
            for row in plan.mixed_rows:
                rid = row.request_id
                if row.row_type == "decode":
                    cur = active[rid]
                    assert row.query_len == 1
                    new_gen = cur.generated_tokens + 1
                    if free_pages is not None and cur.needs_decode_page:
                        free_pages -= 1
                        alloc_pages = cur.allocated_kv_pages + 1
                    else:
                        alloc_pages = cur.allocated_kv_pages
                    if new_gen >= cur.max_new_tokens:
                        del active[rid]
                        finished.add(rid)
                        if free_pages is not None:
                            free_pages += alloc_pages
                    else:
                        new_kv = cur.kv_valid_tokens + 1
                        active[rid] = _req(
                            rid,
                            cur.enqueue_seq_no,
                            phase="DECODING",
                            prompt=cur.prompt_tokens,
                            max_new=cur.max_new_tokens,
                            gen=new_gen,
                            kv_valid=new_kv,
                            committed_context=cur.prompt_tokens,
                            has_slot=True,
                            allocated_kv_pages=alloc_pages,
                            reclaimable_pages=alloc_pages,
                            needs_decode_page=(new_kv % page_size == 0),
                            preemption_count=cur.preemption_count,
                            steps_since_last_resume=cur.steps_since_last_resume + 1,
                            request_generation=cur.request_generation,
                        )
                else:
                    if rid in waiting:
                        cur = waiting.pop(rid)
                        is_recomp = False
                    elif rid in preempted:
                        cur = preempted.pop(rid)
                        is_recomp = True
                    else:
                        cur = active[rid]
                        is_recomp = cur.is_recomputing

                    assert row.start_token == cur.committed_context_tokens
                    assert row.end_token <= cur.prompt_tokens
                    new_alloc = math.ceil(row.end_token / page_size) if use_paged else cur.allocated_kv_pages
                    if free_pages is not None:
                        free_pages -= max(0, new_alloc - cur.allocated_kv_pages)
                        assert free_pages >= 0

                    if not row.is_final_chunk:
                        active[rid] = _req(
                            rid,
                            cur.enqueue_seq_no,
                            phase="RECOMPUTING" if is_recomp else "PREFILLING",
                            prompt=cur.prompt_tokens,
                            max_new=cur.max_new_tokens,
                            gen=cur.generated_tokens,
                            kv_valid=row.end_token,
                            committed_context=row.end_token,
                            has_slot=True,
                            allocated_kv_pages=new_alloc,
                            is_recomputing=is_recomp,
                            preemption_count=cur.preemption_count,
                            steps_since_last_resume=cur.steps_since_last_resume,
                            request_generation=cur.request_generation,
                            prefill_chunks_committed=cur.prefill_chunks_committed + 1,
                        )
                    else:
                        new_gen = cur.generated_tokens if is_recomp else cur.generated_tokens + 1
                        if new_gen >= cur.max_new_tokens:
                            active.pop(rid, None)
                            finished.add(rid)
                            if free_pages is not None:
                                free_pages += new_alloc
                        else:
                            new_kv = row.end_token
                            orig_prompt = cur.prompt_tokens - cur.generated_tokens if is_recomp else cur.prompt_tokens
                            active[rid] = _req(
                                rid,
                                cur.enqueue_seq_no,
                                phase="DECODING",
                                prompt=orig_prompt,
                                max_new=cur.max_new_tokens,
                                gen=new_gen,
                                kv_valid=new_kv,
                                committed_context=orig_prompt,
                                has_slot=True,
                                allocated_kv_pages=new_alloc,
                                reclaimable_pages=new_alloc,
                                needs_decode_page=(new_kv % page_size == 0),
                                preemption_count=cur.preemption_count,
                                steps_since_last_resume=0 if is_recomp else cur.steps_since_last_resume + 1,
                                request_generation=cur.request_generation,
                            )

            for rid, cur in list(waiting.items()):
                if rid not in planned_ids:
                    waiting[rid] = _req(
                        rid,
                        cur.enqueue_seq_no,
                        phase="WAITING",
                        prompt=cur.prompt_tokens,
                        max_new=cur.max_new_tokens,
                        wait_steps=cur.waiting_steps + 1,
                        required_kv_pages=cur.required_kv_pages,
                    )
            for rid, cur in list(preempted.items()):
                if rid not in planned_ids:
                    preempted[rid] = _req(
                        rid,
                        cur.enqueue_seq_no,
                        phase="PREEMPTED",
                        prompt=cur.prompt_tokens,
                        max_new=cur.max_new_tokens,
                        gen=cur.generated_tokens,
                        wait_steps=cur.waiting_steps + 1,
                        preemption_count=cur.preemption_count,
                        request_generation=cur.request_generation,
                        is_recomputing=True,
                    )

            step_id += 1
            version += 1
            total_steps += 1

        assert len(finished) == num_reqs, f"trace {trace_idx} did not drain within 250 steps"
        assert not waiting and not preempted and not active
        if max_pages is not None:
            assert free_pages == max_pages

    assert total_steps >= 1000
