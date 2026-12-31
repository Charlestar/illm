"""CPU unit and property tests for V0.7 pure scheduler tiebreak, reused-prefix planning, eviction-before-preemption, and streaming contracts."""

from __future__ import annotations

import ast
import json
import random
from pathlib import Path

import pytest

from illm.domain.batched_events import validate_no_forbidden_v06_keys
from illm.domain.errors import ErrorCode, IllmError
from illm.engine.streaming_contracts import GenerationRequest, MetadataChunk
from illm.sampling import SamplingSpec
from illm.scheduler import (
    DecisionReasonV1 as R,
    EngineSnapshot,
    PrefixEvictionPlanItem,
    RequestSnapshot,
    SUPPORTED_PREFIX_EVICTION_POLICIES,
    SUPPORTED_PREFIX_INDEX_MODES,
    SUPPORTED_PREFIX_TIEBREAK_POLICIES,
    SchedulePlanV1,
    Scheduler,
    StepBudgetV1,
)


ROOT = Path(__file__).resolve().parents[2]
MODEL_SPEC_ID = "a" * 64
TEMPLATE_DIGEST = "b" * 64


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
    estimated_saved_tokens: int = 0,
    reusable_prefix_tokens: int = 0,
    matched_prefix_tokens: int = 0,
    forced_recompute_tokens: int = 0,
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
        reclaimable_pages=reclaimable_pages,
        needs_decode_page=needs_decode_page,
        stepped_this_cycle=stepped_this_cycle,
        committed_context_tokens=committed_context,
        is_recomputing=is_recomputing,
        allocated_kv_pages=allocated_kv_pages,
        estimated_saved_tokens=estimated_saved_tokens,
        reusable_prefix_tokens=reusable_prefix_tokens,
        matched_prefix_tokens=matched_prefix_tokens,
        forced_recompute_tokens=forced_recompute_tokens,
    )


def test_v07_scheduler_purity_and_constants() -> None:
    assert SUPPORTED_PREFIX_INDEX_MODES == ("none", "radix")
    assert SUPPORTED_PREFIX_TIEBREAK_POLICIES == ("off", "prefix_tiebreak_v1")
    assert SUPPORTED_PREFIX_EVICTION_POLICIES == ("none", "lru_leaf_v1")

    forbidden = {"torch", "time", "illm.cli", "illm.capture", "illm.observability", "illm.release", "illm.replay"}
    source = (ROOT / "src" / "illm" / "scheduler" / "continuous.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
    assert not any(any(name == item or name.startswith(item + ".") for item in forbidden) for name in imports)


def test_v06_digest_and_dict_invariance_when_prefix_features_off() -> None:
    scheduler = Scheduler()
    snap = EngineSnapshot(
        snapshot_version=4,
        step_id=2,
        waiting=(_req("w0", 1, prompt=8),),
        active_decode=(_req("d0", 0, phase="DECODING", prompt=4, gen=1, has_slot=True),),
        free_contiguous_slots=2,
        free_kv_pages=4,
        page_size_tokens=4,
    )

    budget_full = StepBudgetV1(
        max_step_tokens=16,
        max_prefill_tokens_per_step=8,
        max_active_sequences=3,
        prefill_mode="full",
    )
    plan_full = scheduler.plan(snap, budget_full)
    plan_full_dict = plan_full.to_dict()
    assert "prefix_index_mode" not in plan_full_dict
    assert "prefix_tiebreak" not in plan_full_dict
    assert "prefix_eviction_intents" not in plan_full_dict
    validate_no_forbidden_v06_keys(plan_full_dict)
    validate_no_forbidden_v06_keys(snap.to_dict())
    validate_no_forbidden_v06_keys(budget_full.to_dict())

    budget_chunked = StepBudgetV1(
        max_step_tokens=16,
        max_prefill_tokens_per_step=8,
        max_active_sequences=3,
        prefill_mode="chunked",
        chunk_size_tokens=4,
    )
    plan_chunked = scheduler.plan(snap, budget_chunked)
    plan_chunked_dict = plan_chunked.to_dict()
    assert "prefix_index_mode" not in plan_chunked_dict
    assert "prefix_tiebreak" not in plan_chunked_dict
    assert "prefix_eviction_intents" not in plan_chunked_dict
    validate_no_forbidden_v06_keys(plan_chunked_dict)

    # Plan digest when V0.7 fields are omitted matches explicit manual SchedulePlanV1 without V0.7 args.
    manual_plan = SchedulePlanV1(
        schema_version=plan_chunked.schema_version,
        policy=plan_chunked.policy,
        snapshot_version=plan_chunked.snapshot_version,
        step_id=plan_chunked.step_id,
        decode_group=plan_chunked.decode_group,
        prefill_group=plan_chunked.prefill_group,
        decisions=plan_chunked.decisions,
        budget_tokens_used=plan_chunked.budget_tokens_used,
        prefill_tokens_used=plan_chunked.prefill_tokens_used,
        active_sequences_planned=plan_chunked.active_sequences_planned,
        prefill_mode=plan_chunked.prefill_mode,
        mixed_group=plan_chunked.mixed_group,
        mixed_rows=plan_chunked.mixed_rows,
        decode_reservation=plan_chunked.decode_reservation,
        chunk_policy=plan_chunked.chunk_policy,
    )
    assert manual_plan.plan_digest == plan_chunked.plan_digest


def test_v07_contract_validation() -> None:
    with pytest.raises(IllmError) as bad_mode:
        StepBudgetV1(16, 8, 2, prefix_index_mode="hash")
    assert bad_mode.value.code is ErrorCode.UNSUPPORTED

    with pytest.raises(IllmError) as bad_tie:
        StepBudgetV1(16, 8, 2, prefix_tiebreak="invalid")
    assert bad_tie.value.code is ErrorCode.UNSUPPORTED

    with pytest.raises(IllmError) as bad_evict:
        StepBudgetV1(16, 8, 2, prefix_eviction_policy="fifo")
    assert bad_evict.value.code is ErrorCode.UNSUPPORTED

    with pytest.raises(IllmError) as bad_cap:
        StepBudgetV1(16, 8, 2, prefix_cache_max_pages=0)
    assert bad_cap.value.code is ErrorCode.INVALID_ARGUMENT

    with pytest.raises(IllmError) as bad_reuse:
        _req("r0", 0, prompt=4, reusable_prefix_tokens=5)
    assert bad_reuse.value.code is ErrorCode.INVALID_ARGUMENT

    with pytest.raises(IllmError) as bad_cand:
        EngineSnapshot(0, 0, (), (), 1, evictable_prefix_candidates=(("", 1, 0),))
    assert bad_cand.value.code is ErrorCode.INVALID_ARGUMENT

    item = PrefixEvictionPlanItem("ext-1", 2, 3)
    assert item.to_dict() == {"extent_id": "ext-1", "num_pages": 2, "expected_index_version": 3}
    with pytest.raises(IllmError):
        PrefixEvictionPlanItem("", 2, 3)
    with pytest.raises(IllmError):
        PrefixEvictionPlanItem("ext-1", 0, 3)


def test_prefix_tiebreak_v1_orders_non_aged_by_saved_tokens_without_bypassing_aging() -> None:
    scheduler = Scheduler()
    budget = StepBudgetV1(
        max_step_tokens=4,
        max_prefill_tokens_per_step=4,
        max_active_sequences=4,
        aging_threshold_steps=3,
        scheduler_policy="fcfs_aging_v1",
        prefill_mode="chunked",
        chunk_size_tokens=4,
        prefix_index_mode="radix",
        prefix_tiebreak="prefix_tiebreak_v1",
    )

    # Non-aged requests: w_high_save (seq=2, saved=8) beats w_low_save (seq=0, saved=0) and w_mid_save (seq=1, saved=4).
    snap_non_aged = EngineSnapshot(
        snapshot_version=1,
        step_id=0,
        waiting=(
            _req("w-low", 0, prompt=4, wait_steps=0, estimated_saved_tokens=0),
            _req("w-mid", 1, prompt=4, wait_steps=1, estimated_saved_tokens=4),
            _req("w-high", 2, prompt=4, wait_steps=2, estimated_saved_tokens=8),
        ),
        active_decode=(),
        free_contiguous_slots=4,
        prefix_index_mode="radix",
    )
    plan_non_aged = scheduler.plan(snap_non_aged, budget)
    assert [row.request_id for row in plan_non_aged.mixed_rows] == ["w-high"]

    # Equal estimated_saved_tokens breaks ties by (enqueue_seq_no, request_id).
    snap_tie = EngineSnapshot(
        snapshot_version=2,
        step_id=1,
        waiting=(
            _req("w-b", 1, prompt=4, wait_steps=0, estimated_saved_tokens=4),
            _req("w-a", 0, prompt=4, wait_steps=0, estimated_saved_tokens=4),
        ),
        active_decode=(),
        free_contiguous_slots=4,
        prefix_index_mode="radix",
    )
    assert [row.request_id for row in scheduler.plan(snap_tie, budget).mixed_rows] == ["w-a"]

    # Aged request (wait_steps >= 3, saved=0) MUST precede non-aged request with saved=100!
    # And among two aged requests, ordering is strictly (enqueue_seq_no, request_id), ignoring saved_tokens.
    snap_aged = EngineSnapshot(
        snapshot_version=3,
        step_id=2,
        waiting=(
            _req("young-huge-save", 0, prompt=4, wait_steps=2, estimated_saved_tokens=100),
            _req("aged-newer-huge", 2, prompt=4, wait_steps=3, estimated_saved_tokens=64),
            _req("aged-older-zero", 1, prompt=4, wait_steps=3, estimated_saved_tokens=0),
        ),
        active_decode=(),
        free_contiguous_slots=4,
        prefix_index_mode="radix",
    )
    plan_aged = scheduler.plan(snap_aged, budget)
    assert [row.request_id for row in plan_aged.mixed_rows] == ["aged-older-zero"]
    reasons = {d.request_id: d.reason for d in plan_aged.decisions}
    assert reasons["aged-older-zero"] == R.SELECTED_PREFILL_CHUNK_AGING.value
    assert reasons["young-huge-save"] == R.DEFERRED_TOKEN_BUDGET.value

    # Full mode respects the exact same tiebreak + aging boundary.
    budget_full = StepBudgetV1(
        max_step_tokens=4,
        max_prefill_tokens_per_step=4,
        max_active_sequences=4,
        aging_threshold_steps=3,
        scheduler_policy="fcfs_aging_v1",
        prefill_mode="full",
        prefix_index_mode="radix",
        prefix_tiebreak="prefix_tiebreak_v1",
    )
    plan_full_non_aged = scheduler.plan(snap_non_aged, budget_full)
    assert plan_full_non_aged.prefill_group is not None
    assert plan_full_non_aged.prefill_group.request_ids == ("w-high",)

    plan_full_aged = scheduler.plan(snap_aged, budget_full)
    assert plan_full_aged.prefill_group is not None
    assert plan_full_aged.prefill_group.request_ids == ("aged-older-zero",)


@pytest.mark.property
def test_prefix_tiebreak_v1_bounded_wait_property() -> None:
    scheduler = Scheduler()
    rng = random.Random(20270707)
    budget = StepBudgetV1(
        max_step_tokens=4,
        max_prefill_tokens_per_step=4,
        max_active_sequences=2,
        aging_threshold_steps=3,
        scheduler_policy="fcfs_aging_v1",
        prefill_mode="chunked",
        chunk_size_tokens=4,
        prefix_index_mode="radix",
        prefix_tiebreak="prefix_tiebreak_v1",
    )

    # Low-saved request (seq=0) sits behind a continuous stream of high-saved young requests.
    # It must be admitted within bounded steps once it reaches aging_threshold_steps.
    waiting: dict[str, RequestSnapshot] = {
        "r-zero-save": _req("r-zero-save", 0, prompt=4, max_new=1, estimated_saved_tokens=0),
    }
    seq_counter = 1
    admitted_step: int | None = None
    for step_id in range(20):
        # Inject fresh high-saved request every step.
        rid = f"r-high-{seq_counter}"
        waiting[rid] = _req(
            rid,
            seq_counter,
            prompt=4,
            max_new=1,
            estimated_saved_tokens=rng.randint(8, 32),
        )
        seq_counter += 1

        snap = EngineSnapshot(
            snapshot_version=step_id,
            step_id=step_id,
            waiting=tuple(waiting.values()),
            active_decode=(),
            free_contiguous_slots=2,
            prefix_index_mode="radix",
        )
        plan = scheduler.plan(snap, budget)
        assert plan.mixed_rows
        chosen = plan.mixed_rows[0].request_id
        waiting.pop(chosen)
        if chosen == "r-zero-save":
            admitted_step = step_id
            break
        for k, cur in list(waiting.items()):
            waiting[k] = _req(
                k,
                cur.enqueue_seq_no,
                prompt=cur.prompt_tokens,
                max_new=cur.max_new_tokens,
                wait_steps=cur.waiting_steps + 1,
                estimated_saved_tokens=cur.estimated_saved_tokens,
            )

    assert admitted_step is not None
    assert admitted_step == 3


def test_eviction_before_preemption_and_lru_ordering() -> None:
    scheduler = Scheduler()

    # 1. Active decode pressure: free_pages=0, decode d1 needs 1 page.
    # Evictable candidates exist: (ext-b, 1, lru=1) and (ext-a, 1, lru=1) and (ext-c, 2, lru=0).
    # Sorted ascending by (lru_seq, extent_id): ext-c (lru=0) first, covering deficit without preempting d0!
    snap_decode_evict = EngineSnapshot(
        snapshot_version=5,
        step_id=4,
        waiting=(),
        active_decode=(
            _req("d0", 0, phase="DECODING", prompt=4, gen=2, has_slot=True, reclaimable_pages=2, steps_since_last_resume=3),
            _req("d1", 1, phase="DECODING", prompt=4, gen=2, has_slot=True, reclaimable_pages=2, needs_decode_page=True, steps_since_last_resume=3),
        ),
        free_contiguous_slots=0,
        free_kv_pages=0,
        page_size_tokens=4,
        prefix_index_mode="radix",
        prefix_index_version=12,
        cached_kv_pages=4,
        evictable_prefix_pages=4,
        evictable_prefix_candidates=(("ext-b", 1, 1), ("ext-a", 1, 1), ("ext-c", 2, 0)),
    )
    budget = StepBudgetV1(
        max_step_tokens=8,
        max_prefill_tokens_per_step=4,
        max_active_sequences=4,
        preemption_mode="recompute",
        min_residency_steps=2,
        prefill_mode="chunked",
        chunk_size_tokens=4,
        prefix_index_mode="radix",
        prefix_eviction_policy="lru_leaf_v1",
    )
    plan_evict_only = scheduler.plan(snap_decode_evict, budget)
    assert plan_evict_only.preemption_intents == ()
    assert plan_evict_only.preemption_selection is None
    assert plan_evict_only.prefix_eviction_intents == (PrefixEvictionPlanItem("ext-c", 2, 12),)
    assert [row.request_id for row in plan_evict_only.mixed_rows] == ["d0", "d1"]

    # 2. Equal lru_seq breaks ties by extent_id ascending ("ext-a" before "ext-b"), and partial eviction
    # reduces deficit before falling back to PreemptionPolicy.
    snap_partial = EngineSnapshot(
        snapshot_version=6,
        step_id=5,
        waiting=(_req("w-aged", 2, prompt=8, wait_steps=4, required_kv_pages=2),),
        active_decode=(
            _req("d0", 0, phase="DECODING", prompt=4, gen=1, has_slot=True, reclaimable_pages=2, steps_since_last_resume=3),
        ),
        free_contiguous_slots=2,
        free_kv_pages=0,
        page_size_tokens=4,
        prefix_index_mode="radix",
        prefix_index_version=9,
        cached_kv_pages=1,
        evictable_prefix_pages=1,
        evictable_prefix_candidates=(("ext-b", 1, 2), ("ext-a", 1, 2)),
    )
    # w-aged needs min_for_req=1 page; evicting ext-a (1 page) satisfies w-aged's 1-page chunk without preempting d0!
    plan_partial = scheduler.plan(snap_partial, budget)
    assert plan_partial.preemption_intents == ()
    assert plan_partial.prefix_eviction_intents == (PrefixEvictionPlanItem("ext-a", 1, 9),)

    # 3. Full mode where w-aged needs 3 pages, only 1 evictable page exists -> evicts ext-a (1 page) FIRST,
    # then PreemptionPolicy is invoked for remaining deficit (3 - 1 = 2 pages)!
    snap_evict_plus_preempt = EngineSnapshot(
        snapshot_version=7,
        step_id=6,
        waiting=(_req("w-aged", 2, prompt=4, wait_steps=4, required_kv_pages=3),),
        active_decode=(
            _req("d0", 0, phase="DECODING", prompt=3, gen=1, has_slot=True, reclaimable_pages=2, steps_since_last_resume=3),
        ),
        free_contiguous_slots=2,
        free_kv_pages=0,
        page_size_tokens=4,
        prefix_index_mode="radix",
        prefix_index_version=15,
        cached_kv_pages=1,
        evictable_prefix_pages=1,
        evictable_prefix_candidates=(("ext-a", 1, 1),),
    )
    budget_full_preempt = StepBudgetV1(
        max_step_tokens=8,
        max_prefill_tokens_per_step=4,
        max_active_sequences=4,
        preemption_mode="recompute",
        min_residency_steps=2,
        prefill_mode="full",
        prefix_index_mode="radix",
        prefix_eviction_policy="lru_leaf_v1",
    )
    plan_both = scheduler.plan(snap_evict_plus_preempt, budget_full_preempt)
    assert plan_both.prefix_eviction_intents == (PrefixEvictionPlanItem("ext-a", 1, 15),)
    assert len(plan_both.preemption_intents) == 1
    assert plan_both.preemption_intents[0].request_id == "d0"
    assert plan_both.preemption_intents[0].required_pages == 2

    # 4. With preemption_mode="disabled", young waiting request still triggers idle cache eviction when free_pages short,
    # unless blocked by max_active_sequences (must not wastefully evict).
    budget_no_preempt = StepBudgetV1(
        max_step_tokens=8,
        max_prefill_tokens_per_step=8,
        max_active_sequences=1,
        preemption_mode="disabled",
        prefill_mode="chunked",
        chunk_size_tokens=4,
        prefix_index_mode="radix",
        prefix_eviction_policy="lru_leaf_v1",
    )
    snap_blocked_seq = EngineSnapshot(
        snapshot_version=8,
        step_id=7,
        waiting=(_req("w0", 1, prompt=4, required_kv_pages=1),),
        active_decode=(_req("d0", 0, phase="DECODING", prompt=4, gen=1, has_slot=True),),
        free_contiguous_slots=0,
        free_kv_pages=0,
        page_size_tokens=4,
        prefix_index_mode="radix",
        prefix_index_version=3,
        evictable_prefix_candidates=(("ext-keep", 1, 0),),
    )
    plan_blocked = scheduler.plan(snap_blocked_seq, budget_no_preempt)
    assert plan_blocked.prefix_eviction_intents == ()

    # When max_active_sequences allows w0, idle cache leaf IS evicted even with preemption_mode="disabled".
    budget_allow_seq = StepBudgetV1(
        max_step_tokens=8,
        max_prefill_tokens_per_step=8,
        max_active_sequences=2,
        preemption_mode="disabled",
        prefill_mode="chunked",
        chunk_size_tokens=4,
        prefix_index_mode="radix",
        prefix_eviction_policy="lru_leaf_v1",
    )
    snap_allow = EngineSnapshot(
        snapshot_version=9,
        step_id=8,
        waiting=(_req("w0", 1, prompt=4, required_kv_pages=1),),
        active_decode=(),
        free_contiguous_slots=2,
        free_kv_pages=0,
        page_size_tokens=4,
        prefix_index_mode="radix",
        prefix_index_version=3,
        evictable_prefix_candidates=(("ext-evict", 1, 0),),
    )
    plan_allow = scheduler.plan(snap_allow, budget_allow_seq)
    assert plan_allow.prefix_eviction_intents == (PrefixEvictionPlanItem("ext-evict", 1, 3),)
    assert [(r.request_id, r.start_token, r.end_token) for r in plan_allow.mixed_rows] == [("w0", 0, 4)]

    # With prefix_eviction_policy="none", no eviction happens.
    budget_no_evict = StepBudgetV1(
        max_step_tokens=8,
        max_prefill_tokens_per_step=8,
        max_active_sequences=2,
        preemption_mode="disabled",
        prefill_mode="chunked",
        chunk_size_tokens=4,
        prefix_index_mode="radix",
        prefix_eviction_policy="none",
    )
    plan_none = scheduler.plan(snap_allow, budget_no_evict)
    assert plan_none.prefix_eviction_intents == ()
    assert plan_none.mixed_rows == ()
    assert plan_none.decisions[0].reason == R.DEFERRED_KV_CAPACITY.value


def test_chunked_and_full_reused_prefix_planning() -> None:
    scheduler = Scheduler()

    # 1. Chunked mode: prompt=10, page_size=4, reusable=4 (1 page reused), free_pages=2 (only suffix [4,10) needs 2 pages).
    budget_chunked = StepBudgetV1(
        max_step_tokens=8,
        max_prefill_tokens_per_step=4,
        max_active_sequences=3,
        prefill_mode="chunked",
        chunk_size_tokens=4,
        prefix_index_mode="radix",
    )
    snap_chunked = EngineSnapshot(
        snapshot_version=1,
        step_id=0,
        waiting=(
            _req(
                "w-reuse",
                0,
                prompt=10,
                required_kv_pages=3,
                reusable_prefix_tokens=4,
                matched_prefix_tokens=4,
                estimated_saved_tokens=4,
            ),
        ),
        active_decode=(),
        free_contiguous_slots=2,
        free_kv_pages=2,
        page_size_tokens=4,
        prefix_index_mode="radix",
    )
    plan_c = scheduler.plan(snap_chunked, budget_chunked)
    assert len(plan_c.mixed_rows) == 1
    row_c = plan_c.mixed_rows[0]
    assert (row_c.request_id, row_c.row_type, row_c.start_token, row_c.query_len, row_c.end_token, row_c.is_final_chunk) == (
        "w-reuse",
        "prefill",
        4,
        4,
        8,
        False,
    )
    assert plan_c.prefill_tokens_used == 4

    # 2. Full mode with reusable_prefix_tokens > 0 in "radix" mode: emits mixed_group + mixed_rows for tail [4, 8).
    budget_full = StepBudgetV1(
        max_step_tokens=16,
        max_prefill_tokens_per_step=8,
        max_active_sequences=4,
        prefill_mode="full",
        prefix_index_mode="radix",
    )
    snap_full_reuse = EngineSnapshot(
        snapshot_version=2,
        step_id=1,
        waiting=(
            _req(
                "w-full-hit-boundary",
                1,
                prompt=8,
                required_kv_pages=2,
                reusable_prefix_tokens=4,
                matched_prefix_tokens=8,
                forced_recompute_tokens=4,
                estimated_saved_tokens=4,
            ),
        ),
        active_decode=(_req("d0", 0, phase="DECODING", prompt=4, gen=1, has_slot=True),),
        free_contiguous_slots=2,
        free_kv_pages=1,  # 1 suffix page suffices because 1 prefix page is reused!
        page_size_tokens=4,
        prefix_index_mode="radix",
    )
    plan_fr = scheduler.plan(snap_full_reuse, budget_full)
    assert plan_fr.prefill_mode == "full"
    assert plan_fr.decode_group is None and plan_fr.prefill_group is None
    assert plan_fr.mixed_group is not None
    assert plan_fr.mixed_group.request_ids == ("d0", "w-full-hit-boundary")
    assert plan_fr.mixed_group.query_tokens_per_request == (1, 4)
    assert [(r.request_id, r.row_type, r.start_token, r.query_len, r.end_token, r.is_final_chunk) for r in plan_fr.mixed_rows] == [
        ("d0", "decode", 4, 1, 5, True),
        ("w-full-hit-boundary", "prefill", 4, 4, 8, True),
    ]
    assert {d.request_id: d.group_kind for d in plan_fr.decisions} == {
        "d0": "mixed",
        "w-full-hit-boundary": "mixed",
    }

    # 3. Full mode in "radix" when reusable_prefix_tokens == 0 preserves V0.5/V0.6 decode_group + prefill_group path.
    snap_full_miss = EngineSnapshot(
        snapshot_version=3,
        step_id=2,
        waiting=(_req("w-miss", 1, prompt=4, required_kv_pages=1, reusable_prefix_tokens=0),),
        active_decode=(_req("d0", 0, phase="DECODING", prompt=4, gen=1, has_slot=True),),
        free_contiguous_slots=2,
        free_kv_pages=1,
        page_size_tokens=4,
        prefix_index_mode="radix",
    )
    plan_fm = scheduler.plan(snap_full_miss, budget_full)
    assert plan_fm.mixed_group is None and plan_fm.mixed_rows == ()
    assert plan_fm.decode_group is not None and plan_fm.prefill_group is not None
    assert plan_fm.prefill_group.request_ids == ("w-miss",)

    # 4. PREEMPTED request resuming with reusable_prefix_tokens > 0 in full and chunked modes emits recompute row from reusable_prefix_tokens.
    snap_preempted_reuse = EngineSnapshot(
        snapshot_version=4,
        step_id=3,
        waiting=(),
        preempted=(
            _req(
                "p-reuse",
                0,
                phase="PREEMPTED",
                prompt=10,
                gen=2,
                required_kv_pages=3,
                preemption_count=1,
                reusable_prefix_tokens=8,
                matched_prefix_tokens=8,
                estimated_saved_tokens=8,
            ),
        ),
        active_decode=(),
        free_contiguous_slots=2,
        free_kv_pages=1,  # 2 pages reused (8 // 4), only 1 suffix page needed for [8, 10)
        page_size_tokens=4,
        prefix_index_mode="radix",
    )
    plan_pr_full = scheduler.plan(snap_preempted_reuse, budget_full)
    assert plan_pr_full.mixed_group is not None
    assert [(r.request_id, r.row_type, r.start_token, r.query_len, r.end_token, r.is_recompute, r.is_final_chunk) for r in plan_pr_full.mixed_rows] == [
        ("p-reuse", "recompute", 8, 2, 10, True, True),
    ]
    plan_pr_chunked = scheduler.plan(snap_preempted_reuse, budget_chunked)
    assert [(r.request_id, r.row_type, r.start_token, r.query_len, r.end_token, r.is_recompute, r.is_final_chunk) for r in plan_pr_chunked.mixed_rows] == [
        ("p-reuse", "recompute", 8, 2, 10, True, True),
    ]


def test_streaming_contracts_v07_fields_and_backward_compatibility() -> None:
    sampling = SamplingSpec()

    # GenerationRequest defaults and validation
    req_default = GenerationRequest(model_spec_id=MODEL_SPEC_ID, max_new_tokens=4, sampling=sampling, prompt="hi")
    assert req_default.prefix_namespace is None
    assert req_default.prefix_namespace_salt is None
    assert req_default.input_template_digest is None

    req_pfx = GenerationRequest(
        model_spec_id=MODEL_SPEC_ID,
        max_new_tokens=4,
        sampling=sampling,
        prompt="hi",
        prefix_namespace="tenant:acme/app-1",
        prefix_namespace_salt="salt_v1",
        input_template_digest=TEMPLATE_DIGEST,
    )
    assert req_pfx.prefix_namespace == "tenant:acme/app-1"
    assert req_pfx.prefix_namespace_salt == "salt_v1"
    assert req_pfx.input_template_digest == TEMPLATE_DIGEST

    for bad_kwargs in (
        {"prefix_namespace": ""},
        {"prefix_namespace": "bad space"},
        {"prefix_namespace_salt": ""},
        {"prefix_namespace_salt": "bad\nsalt"},
        {"input_template_digest": "not-sha256"},
        {"input_template_digest": "A" * 64},
    ):
        with pytest.raises(IllmError) as exc:
            GenerationRequest(
                model_spec_id=MODEL_SPEC_ID,
                max_new_tokens=4,
                sampling=sampling,
                prompt="hi",
                **bad_kwargs,  # type: ignore[arg-type]
            )
        assert exc.value.code is ErrorCode.INVALID_ARGUMENT

    # MetadataChunk omits V0.7 fields when None (V0.2-V0.6 compatibility)
    meta_v06 = MetadataChunk(
        request_id="req-1",
        model_spec_id=MODEL_SPEC_ID,
        sampling_spec_digest="c" * 64,
        memory_plan_digest="d" * 64,
        input_tokens=8,
        kv_mode="paged",
        accepted_ns=100,
    )
    d_v06 = meta_v06.to_dict()
    assert set(d_v06) == {
        "kind",
        "request_id",
        "model_spec_id",
        "sampling_spec_digest",
        "memory_plan_digest",
        "input_tokens",
        "kv_mode",
        "accepted_ns",
    }
    serialized = json.dumps(d_v06)
    assert "prefix_" not in serialized and "reused_prefix" not in serialized

    # MetadataChunk includes V0.7 fields when provided
    meta_v07 = MetadataChunk(
        request_id="req-2",
        model_spec_id=MODEL_SPEC_ID,
        sampling_spec_digest="c" * 64,
        memory_plan_digest="d" * 64,
        input_tokens=8,
        kv_mode="paged",
        accepted_ns=200,
        prefix_index_mode="radix",
        opaque_namespace="ns:0123456789abcdef",
        matched_prefix_tokens=8,
        reused_prefix_tokens=4,
        forced_recompute_tokens=4,
        locally_computed_prompt_tokens=4,
    )
    d_v07 = meta_v07.to_dict()
    assert d_v07["prefix_index_mode"] == "radix"
    assert d_v07["opaque_namespace"] == "ns:0123456789abcdef"
    assert d_v07["matched_prefix_tokens"] == 8
    assert d_v07["reused_prefix_tokens"] == 4
    assert d_v07["forced_recompute_tokens"] == 4
    assert d_v07["locally_computed_prompt_tokens"] == 4

    with pytest.raises(IllmError):
        MetadataChunk("r", MODEL_SPEC_ID, "c" * 64, "d" * 64, 8, "paged", 1, prefix_index_mode="invalid")
    with pytest.raises(IllmError):
        MetadataChunk("r", MODEL_SPEC_ID, "c" * 64, "d" * 64, 8, "paged", 1, reused_prefix_tokens=9)
