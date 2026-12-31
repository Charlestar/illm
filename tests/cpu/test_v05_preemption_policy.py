"""CPU unit and policy tests for V0.5 deterministic recompute preemption."""

from __future__ import annotations

import ast
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from illm.domain.errors import ErrorCode, IllmError
from illm.engine.streaming import Engine
from illm.executor.fence import ImmediateFence
from illm.kv_cache import PagedKVLayoutSpec, PagedKVStore, PageHandleV1
from illm.model.loader import build_weight_manifest, resolve_model
from illm.model.spec import ModelError
from illm.scheduler.continuous import (
    DecisionReasonV1 as R,
    EngineSnapshot,
    RequestSnapshot,
    Scheduler,
    StepBudgetV1,
)
from illm.scheduler.preemption import (
    ELIGIBLE,
    INELIGIBLE_HISTORY_EXCEEDS_PREFILL_LIMIT,
    INELIGIBLE_MAX_PREEMPTIONS,
    INELIGIBLE_MIN_RESIDENCY,
    INELIGIBLE_NOT_ACTIVE,
    PreemptionPolicy,
    ResumeCursorV1,
    VictimCandidate,
)


ROOT = Path(__file__).resolve().parents[2]


class _ControllableFence:
    def __init__(self, *, complete: bool | None = False, succeeded: bool | None = None) -> None:
        self._complete = complete
        self._succeeded = succeeded

    def set_complete(self, *, succeeded: bool = True) -> None:
        self._complete = True
        self._succeeded = succeeded

    def wait(self) -> None:
        if self._complete is not True:
            raise RuntimeError("fence is not complete")
        if self._succeeded is not True:
            raise RuntimeError("fence failed")

    def is_complete(self) -> bool | None:
        return self._complete

    @property
    def succeeded(self) -> bool | None:
        return self._succeeded


@pytest.fixture(scope="module")
def model_contract() -> Any:
    source = resolve_model(project_root=ROOT)
    manifest = build_weight_manifest(source.weight_paths, source.spec)
    return SimpleNamespace(
        spec=source.spec,
        weight_manifest=manifest,
        max_context_tokens=source.max_context_tokens,
        reference=SimpleNamespace(canonical_weight=lambda name: SimpleNamespace(device="cpu")),
    )


def test_preemption_module_is_torch_and_outer_layer_free() -> None:
    forbidden = {"torch", "time", "illm.cli", "illm.capture", "illm.observability", "illm.release", "illm.replay"}
    for filename in ("preemption.py", "continuous.py"):
        source = (ROOT / "src" / "illm" / "scheduler" / filename).read_text(encoding="utf-8")
        tree = ast.parse(source)
        imports: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module)
        assert not any(any(name == item or name.startswith(item + ".") for item in forbidden) for name in imports)


def test_engine_init_preemption_flag_validation() -> None:
    with pytest.raises(IllmError) as bad_mode:
        Engine(kv_mode="paged", preemption_mode="swap", project_root=ROOT)
    assert bad_mode.value.code is ErrorCode.UNSUPPORTED

    with pytest.raises(IllmError) as bad_kv:
        Engine(kv_mode="contiguous", preemption_mode="recompute", project_root=ROOT)
    assert bad_kv.value.code is ErrorCode.UNSUPPORTED

    with pytest.raises(IllmError) as bad_policy:
        Engine(kv_mode="paged", preemption_mode="recompute", victim_policy="unknown_v99", project_root=ROOT)
    assert bad_policy.value.code is ErrorCode.UNSUPPORTED

    with pytest.raises(IllmError) as bad_cap:
        Engine(kv_mode="paged", preemption_mode="recompute", max_preemptions_per_request=-1, project_root=ROOT)
    assert bad_cap.value.code is ErrorCode.INVALID_ARGUMENT

    with pytest.raises(IllmError) as bad_res:
        Engine(kv_mode="paged", preemption_mode="recompute", min_residency_steps=-1, project_root=ROOT)
    assert bad_res.value.code is ErrorCode.INVALID_ARGUMENT


def test_preemption_policy_eligibility_and_tie_breakers() -> None:
    policy = PreemptionPolicy(
        max_preemptions_per_request=2,
        min_residency_steps=2,
        max_prefill_tokens_per_step=16,
    )

    # All 4 ineligibility reasons
    not_active = VictimCandidate("r-pending", "PREEMPT_PENDING", 0, 6, 2, 0, 5)
    at_cap = VictimCandidate("r-cap", "ACTIVE", 1, 6, 2, 2, 5)
    low_res = VictimCandidate("r-res", "ACTIVE", 2, 6, 2, 0, 1)
    too_long = VictimCandidate("r-long", "ACTIVE", 3, 17, 5, 0, 5)
    elig = VictimCandidate("r-ok", "ACTIVE", 4, 8, 2, 0, 2)

    assert policy.evaluate_candidate(not_active).reason == INELIGIBLE_NOT_ACTIVE
    assert policy.evaluate_candidate(at_cap).reason == INELIGIBLE_MAX_PREEMPTIONS
    assert policy.evaluate_candidate(low_res).reason == INELIGIBLE_MIN_RESIDENCY
    assert policy.evaluate_candidate(too_long).reason == INELIGIBLE_HISTORY_EXCEEDS_PREFILL_LIMIT
    ev_ok = policy.evaluate_candidate(elig)
    assert ev_ok.eligible and ev_ok.reason == ELIGIBLE
    assert ev_ok.victim_key == (8, -2, 0, -4, "r-ok")

    # Deterministic tie-breaking across all 5 components of recompute_cost_v1:
    # (committed_history_tokens, -reclaimable_pages, preemption_count, -admission_seq_no, request_id)
    c_smaller_hist = VictimCandidate("c-hist", "ACTIVE", 0, 5, 1, 1, 3)
    c_more_pages = VictimCandidate("c-pages", "ACTIVE", 1, 6, 3, 1, 3)
    c_fewer_preempt = VictimCandidate("c-pcount", "ACTIVE", 2, 6, 2, 0, 3)
    c_newer_seq = VictimCandidate("c-newer", "ACTIVE", 10, 6, 2, 1, 3)
    c_older_seq = VictimCandidate("c-older", "ACTIVE", 5, 6, 2, 1, 3)
    c_tie_a = VictimCandidate("a-id", "ACTIVE", 5, 6, 2, 1, 3)
    c_tie_b = VictimCandidate("b-id", "ACTIVE", 5, 6, 2, 1, 3)

    expected_order = [
        "c-hist",     # committed=5 < 6
        "c-pages",    # committed=6, -pages=-3 < -2
        "c-pcount",   # committed=6, -pages=-2, preemption_count=0 < 1
        "c-newer",    # committed=6, -pages=-2, pcount=1, -seq=-10 < -5
        "a-id",       # committed=6, -pages=-2, pcount=1, -seq=-5, "a-id" < "b-id" < "c-older"
        "b-id",
        "c-older",
    ]
    base_list = [c_older_seq, c_tie_b, c_newer_seq, c_fewer_preempt, c_more_pages, c_smaller_hist, c_tie_a]
    rng = random.Random(42)
    ref_result = policy.select_victims(base_list, required_pages=20)
    assert not ref_result.satisfied  # total pages = 1+3+2+2+2+2+2 = 14 < 20

    ref_full = policy.select_victims(base_list, required_pages=14)
    assert ref_full.satisfied
    assert [intent.request_id for intent in ref_full.selected_intents] == expected_order

    # Permutation invariance: 25 random shuffles yield identical result
    for _ in range(25):
        shuffled = list(base_list)
        rng.shuffle(shuffled)
        perm_res = policy.select_victims(shuffled, required_pages=14)
        assert perm_res == ref_full
        assert [c.request_id for c in perm_res.candidates] == [c.request_id for c in ref_full.candidates]


def test_no_eligible_victim_never_forces_ineligible_victim() -> None:
    policy = PreemptionPolicy(
        max_preemptions_per_request=0,
        min_residency_steps=2,
        max_prefill_tokens_per_step=16,
    )
    candidates = [
        VictimCandidate("r0", "ACTIVE", 0, 4, 2, 0, 5),
        VictimCandidate("r1", "ACTIVE", 1, 5, 2, 0, 5),
    ]
    res = policy.select_victims(candidates, required_pages=1)
    assert not res.satisfied
    assert res.selected_intents == ()
    assert res.reason == "NO_ELIGIBLE_VICTIM"
    assert all(not c.eligible and c.reason == INELIGIBLE_MAX_PREEMPTIONS for c in res.candidates)


def test_scheduler_priority_preempted_ahead_of_waiting_and_no_eligible_record() -> None:
    scheduler = Scheduler()
    budget = StepBudgetV1(
        max_step_tokens=16,
        max_prefill_tokens_per_step=16,
        max_active_sequences=4,
        decode_protection=True,
        aging_threshold_steps=2,
        preemption_mode="recompute",
        max_preemptions_per_request=2,
        min_residency_steps=2,
    )

    # 1. PREEMPTED request needing 2 pages must NOT be starved by smaller WAITING request needing 1 page
    snap_prio = EngineSnapshot(
        snapshot_version=1,
        step_id=5,
        waiting=(
            RequestSnapshot(
                request_id="w-young-small",
                enqueue_seq_no=5,
                phase="WAITING",
                prompt_tokens=2,
                max_new_tokens=4,
                generated_tokens=0,
                kv_valid_tokens=0,
                waiting_steps=1,
                has_contiguous_slot=False,
                required_kv_pages=1,
            ),
        ),
        active_decode=(),
        preempted=(
            RequestSnapshot(
                request_id="p-resume",
                enqueue_seq_no=1,
                phase="PREEMPTED",
                prompt_tokens=6,
                max_new_tokens=4,
                generated_tokens=2,
                kv_valid_tokens=0,
                waiting_steps=0,
                has_contiguous_slot=False,
                required_kv_pages=2,
                preemption_count=1,
                request_generation=1,
            ),
        ),
        free_contiguous_slots=3,
        free_kv_pages=1,
    )
    plan_prio = scheduler.plan(snap_prio, budget)
    assert plan_prio.prefill_group is None
    reasons = {d.request_id: d.reason for d in plan_prio.decisions}
    assert reasons["p-resume"] == R.NO_ELIGIBLE_VICTIM.value
    assert reasons["w-young-small"] == R.NO_ELIGIBLE_VICTIM.value

    disabled_budget = StepBudgetV1(
        max_step_tokens=16,
        max_prefill_tokens_per_step=16,
        max_active_sequences=4,
        decode_protection=True,
        aging_threshold_steps=2,
        preemption_mode="disabled",
    )
    plan_disabled = scheduler.plan(snap_prio, disabled_budget)
    assert plan_disabled.prefill_group is None
    reasons_dis = {d.request_id: d.reason for d in plan_disabled.decisions}
    assert reasons_dis["p-resume"] == R.DEFERRED_KV_CAPACITY.value
    assert reasons_dis["w-young-small"] == R.DEFERRED_KV_CAPACITY.value

    # When 2 pages are free, PREEMPTED schedules ahead of WAITING with SELECTED_RECOMPUTE
    snap_resume = EngineSnapshot(
        snapshot_version=2,
        step_id=6,
        waiting=snap_prio.waiting,
        active_decode=(),
        preempted=snap_prio.preempted,
        free_contiguous_slots=3,
        free_kv_pages=2,
    )
    plan_resume = scheduler.plan(snap_resume, budget)
    assert plan_resume.prefill_group is not None
    assert plan_resume.prefill_group.request_ids == ("p-resume",)
    reasons_resume = {d.request_id: d.reason for d in plan_resume.decisions}
    assert reasons_resume["p-resume"] == R.SELECTED_RECOMPUTE.value
    assert reasons_resume["w-young-small"] == R.DEFERRED_KV_CAPACITY.value

    # 2. Active decode pressure selects deterministic victim and excludes it from decode_group
    snap_victim = EngineSnapshot(
        snapshot_version=3,
        step_id=7,
        waiting=(),
        active_decode=(
            RequestSnapshot(
                request_id="a0",
                enqueue_seq_no=0,
                phase="DECODING",
                prompt_tokens=6,
                max_new_tokens=6,
                generated_tokens=2,
                kv_valid_tokens=7,
                waiting_steps=0,
                has_contiguous_slot=True,
                preemption_count=0,
                steps_since_last_resume=3,
                request_generation=0,
                expected_table_version=1,
                reclaimable_pages=2,
                needs_decode_page=False,
            ),
            RequestSnapshot(
                request_id="a1",
                enqueue_seq_no=1,
                phase="DECODING",
                prompt_tokens=4,
                max_new_tokens=6,
                generated_tokens=1,
                kv_valid_tokens=4,
                waiting_steps=0,
                has_contiguous_slot=True,
                preemption_count=0,
                steps_since_last_resume=2,
                request_generation=0,
                expected_table_version=1,
                reclaimable_pages=1,
                needs_decode_page=True,
            ),
        ),
        free_contiguous_slots=2,
        free_kv_pages=0,
    )
    plan_victim = scheduler.plan(snap_victim, budget)
    assert len(plan_victim.preemption_intents) == 1
    # a1 is the sole requester needing a decode page; a1 must NOT self-preempt, so a0 is selected
    assert plan_victim.preemption_intents[0].request_id == "a0"
    # decode_group stays None until a0's pages are actually reclaimed (fence-safe!)
    assert plan_victim.decode_group is None
    reasons_v = {d.request_id: d.reason for d in plan_victim.decisions}
    assert reasons_v["a0"] == R.PREEMPTED_AS_VICTIM.value
    assert reasons_v["a1"] == R.DEFERRED_KV_CAPACITY.value

    # When BOTH a0 and a1 need a decode page, lower-cost a1 is selected
    snap_both_need = EngineSnapshot(
        snapshot_version=3,
        step_id=7,
        waiting=(),
        active_decode=(
            RequestSnapshot(
                request_id="a0",
                enqueue_seq_no=0,
                phase="DECODING",
                prompt_tokens=6,
                max_new_tokens=6,
                generated_tokens=2,
                kv_valid_tokens=8,
                waiting_steps=0,
                has_contiguous_slot=True,
                preemption_count=0,
                steps_since_last_resume=3,
                request_generation=0,
                expected_table_version=1,
                reclaimable_pages=2,
                needs_decode_page=True,
            ),
            snap_victim.active_decode[1],
        ),
        free_contiguous_slots=2,
        free_kv_pages=0,
    )
    plan_both = scheduler.plan(snap_both_need, budget)
    assert len(plan_both.preemption_intents) == 1
    assert plan_both.preemption_intents[0].request_id == "a1"
    assert plan_both.decode_group is None
    reasons_both = {d.request_id: d.reason for d in plan_both.decisions}
    assert reasons_both["a1"] == R.PREEMPTED_AS_VICTIM.value
    assert reasons_both["a0"] == R.DEFERRED_KV_CAPACITY.value

    # Single active request needing a page must NEVER self-preempt
    snap_solo = EngineSnapshot(
        snapshot_version=4,
        step_id=8,
        waiting=(),
        active_decode=(snap_victim.active_decode[1],),
        free_contiguous_slots=1,
        free_kv_pages=0,
    )
    plan_solo = scheduler.plan(snap_solo, budget)
    assert plan_solo.preemption_intents == ()
    assert plan_solo.preemption_selection is not None
    assert not plan_solo.preemption_selection.satisfied
    assert plan_solo.decisions[0].reason == R.NO_ELIGIBLE_VICTIM.value

    # 3. When no victim is eligible, records NO_ELIGIBLE_VICTIM and does not emit intents
    inelig_budget = StepBudgetV1(
        max_step_tokens=16,
        max_prefill_tokens_per_step=16,
        max_active_sequences=4,
        preemption_mode="recompute",
        max_preemptions_per_request=0,
        min_residency_steps=2,
    )
    plan_no_vic = scheduler.plan(snap_both_need, inelig_budget)
    assert plan_no_vic.preemption_intents == ()
    assert plan_no_vic.preemption_selection is not None
    assert not plan_no_vic.preemption_selection.satisfied
    reasons_nv = {d.request_id: d.reason for d in plan_no_vic.decisions}
    assert reasons_nv["a1"] == R.NO_ELIGIBLE_VICTIM.value


def test_paged_store_preempt_detach_respects_unresolved_fences_and_aba(model_contract: Any) -> None:
    layout = PagedKVLayoutSpec.for_model(model_contract.spec, device="cpu", page_size_tokens=4, num_pages=2)
    store = PagedKVStore(layout, poison_free_slots=True)
    alloc = store.allocator
    tbl = store.register_request("req-fence")
    lease = store.begin_write(tbl, (1, 2, 3))
    for layer in range(layout.num_layers):
        k = torch.ones((1, layout.num_kv_heads, 3, layout.head_dim))
        v = torch.ones((1, layout.num_kv_heads, 3, layout.head_dim))
        lease.stage_layer(layer, k, v)
    store.commit_write(lease, ImmediateFence())
    old_handles = tbl.pages
    old_ver = tbl.table_version

    # Register unresolved reader fence -> must NOT detach or free!
    reader_fence = _ControllableFence(complete=False)
    alloc.register_reader_fence(old_handles, reader_fence)
    assert store.has_unresolved_fences(tbl)
    ok, detached = store.preempt_detach_and_reclaim(tbl, expected_table_version=old_ver)
    assert not ok and detached == ()
    assert tbl.pages == old_handles
    assert alloc.free_pages == 1
    assert alloc.allocated_pages == 1

    # Stale expected_table_version fails closed
    with pytest.raises(ModelError, match="stale PageTable version"):
        store.preempt_detach_and_reclaim(tbl, expected_table_version=old_ver + 99)

    # Resolve reader fence -> preempt_detach_and_reclaim atomically detaches, poisons, bumps epoch, and frees!
    reader_fence.set_complete(succeeded=True)
    assert not store.has_unresolved_fences(tbl)
    ok2, detached2 = store.preempt_detach_and_reclaim(tbl, expected_table_version=old_ver)
    assert ok2 and detached2 == old_handles
    assert tbl.pages == ()
    assert tbl.valid_tokens == 0
    assert alloc.free_pages == 2
    assert alloc.page_epoch(old_handles[0].page_id) == 1

    # Old handle from pre-preemption epoch is rejected (ABA protection)
    with pytest.raises(ModelError, match="ABA rejected"):
        alloc.validate_handle(old_handles[0], expected_state=None)

    store.release_request("req-fence", ImmediateFence())
    store.close()


def test_resume_cursor_v1_validation() -> None:
    digest = "a" * 64
    cursor = ResumeCursorV1(
        request_id="r0",
        request_generation=1,
        logical_history_token_count=6,
        kv_valid_token_count=6,
        next_output_position=2,
        pending_input_token=None,
        base_next_logits_digest=digest,
    )
    assert cursor.to_dict()["pending_input_token"] is None
    with pytest.raises(IllmError):
        ResumeCursorV1("r0", 1, 5, 6, 2, None, digest)  # kv_valid > logical_history
    with pytest.raises(IllmError):
        ResumeCursorV1("r0", 1, 6, 6, 2, None, "not-a-digest")
