"""CPU unit and property tests for the pure V0.3 continuous scheduler."""

from __future__ import annotations

import ast
import random
from pathlib import Path

import pytest

from illm.scheduler.continuous import (
    DecisionReasonV1 as R,
    EngineSnapshot,
    RequestSnapshot,
    SchedulePlanV1,
    Scheduler,
    StepBudgetV1,
)


ROOT = Path(__file__).resolve().parents[2]


def _req(
    request_id: str,
    seq: int,
    *,
    phase: str = "WAITING",
    prompt: int = 4,
    max_new: int = 4,
    gen: int = 0,
    wait_steps: int = 0,
    has_slot: bool = False,
    cancel: bool = False,
) -> RequestSnapshot:
    return RequestSnapshot(
        request_id=request_id,
        enqueue_seq_no=seq,
        phase=phase,
        prompt_tokens=prompt,
        max_new_tokens=max_new,
        generated_tokens=gen,
        kv_valid_tokens=prompt + max(0, gen - 1) if has_slot else 0,
        waiting_steps=wait_steps,
        has_contiguous_slot=has_slot,
        cancel_requested=cancel,
    )


def test_scheduler_module_is_torch_free_and_side_effect_free() -> None:
    source = (ROOT / "src" / "illm" / "scheduler" / "continuous.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
    assert "torch" not in imports
    assert not any(name.startswith("torch.") for name in imports)
    assert "time" not in imports


def test_scheduler_plan_is_deterministic_and_homogeneous() -> None:
    scheduler = Scheduler()
    snapshot = EngineSnapshot(
        snapshot_version=7,
        step_id=3,
        waiting=(
            _req("w1", 2, prompt=6),
            _req("w2", 3, prompt=4),
        ),
        active_decode=(
            _req("d0", 0, phase="DECODING", prompt=5, gen=2, has_slot=True),
            _req("d1", 1, phase="DECODING", prompt=3, gen=1, has_slot=True),
        ),
        free_contiguous_slots=2,
        now_ns=12345,
    )
    budget = StepBudgetV1(
        max_step_tokens=10,
        max_prefill_tokens_per_step=8,
        max_active_sequences=4,
        decode_protection=True,
        aging_threshold_steps=3,
        scheduler_policy="fcfs_aging_v1",
    )
    plan_a = scheduler.plan(snapshot, budget)
    plan_b = scheduler.plan(snapshot, budget)
    assert isinstance(plan_a, SchedulePlanV1)
    assert plan_a == plan_b
    assert plan_a.plan_digest == plan_b.plan_digest
    assert plan_a.decode_group is not None
    assert plan_a.decode_group.request_ids == ("d0", "d1")
    assert plan_a.decode_group.query_tokens_per_request == (1, 1)
    assert plan_a.prefill_group is not None
    assert plan_a.prefill_group.request_ids == ("w1",)
    assert plan_a.prefill_group.query_tokens_per_request == (6,)
    reasons = {rec.request_id: rec for rec in plan_a.decisions}
    assert reasons["d0"].reason == R.SELECTED_DECODE_PROTECTION.value
    assert reasons["d1"].reason == R.SELECTED_DECODE_PROTECTION.value
    assert reasons["w1"].reason == R.SELECTED_FCFS.value
    assert reasons["w2"].reason == R.DEFERRED_PREFILL_LIMIT.value


def test_scheduler_aging_prevents_starvation_and_records_reasons() -> None:
    scheduler = Scheduler()
    snapshot = EngineSnapshot(
        snapshot_version=1,
        step_id=10,
        waiting=(
            _req("young-small", 5, prompt=2, wait_steps=0),
            _req("aged-large", 1, prompt=8, wait_steps=4),
        ),
        active_decode=(_req("d0", 0, phase="DECODING", prompt=4, gen=1, has_slot=True),),
        free_contiguous_slots=2,
    )
    # Remaining tokens after decode = 10 - 1 = 9 -> aged-large fits!
    budget = StepBudgetV1(
        max_step_tokens=10,
        max_prefill_tokens_per_step=10,
        max_active_sequences=3,
        aging_threshold_steps=4,
    )
    plan = scheduler.plan(snapshot, budget)
    assert plan.prefill_group is not None
    assert plan.prefill_group.request_ids == ("aged-large",)
    reasons = {rec.request_id: rec for rec in plan.decisions}
    assert reasons["aged-large"].reason == R.SELECTED_AGING.value
    assert reasons["young-small"].reason == R.DEFERRED_TOKEN_BUDGET.value

    # When aged-large cannot fit in remaining tokens (10 - 3 = 7 < 8), young-small
    # is prevented from stealing the remaining slot and starving aged-large.
    tight_snapshot = EngineSnapshot(
        snapshot_version=2,
        step_id=11,
        waiting=(
            _req("young-small", 5, prompt=2, wait_steps=0),
            _req("aged-large", 1, prompt=8, wait_steps=4),
        ),
        active_decode=(
            _req("d0", 0, phase="DECODING", prompt=4, gen=1, has_slot=True),
            _req("d1", 2, phase="DECODING", prompt=4, gen=1, has_slot=True),
            _req("d2", 3, phase="DECODING", prompt=4, gen=1, has_slot=True),
        ),
        free_contiguous_slots=1,
    )
    tight_plan = scheduler.plan(tight_snapshot, budget._replace(max_active_sequences=4) if hasattr(budget, "_replace") else StepBudgetV1(
        max_step_tokens=10,
        max_prefill_tokens_per_step=10,
        max_active_sequences=4,
        aging_threshold_steps=4,
    ))
    assert tight_plan.prefill_group is None
    tight_reasons = {rec.request_id: rec for rec in tight_plan.decisions}
    assert tight_reasons["aged-large"].reason == R.DEFERRED_TOKEN_BUDGET.value
    assert tight_reasons["young-small"].reason == R.DEFERRED_TOKEN_BUDGET.value


def test_scheduler_capacity_and_cancel_pending_deferral_reasons() -> None:
    scheduler = Scheduler()
    snapshot = EngineSnapshot(
        snapshot_version=5,
        step_id=2,
        waiting=(
            _req("w-cancel", 1, prompt=2, cancel=True),
            _req("w-no-slot", 2, prompt=2),
        ),
        active_decode=(
            _req("d0", 0, phase="DECODING", prompt=3, gen=1, has_slot=True),
        ),
        free_contiguous_slots=0,
    )
    budget = StepBudgetV1(max_step_tokens=16, max_prefill_tokens_per_step=16, max_active_sequences=2)
    plan = scheduler.plan(snapshot, budget)
    reasons = {rec.request_id: rec for rec in plan.decisions}
    assert reasons["w-cancel"].reason == R.DEFERRED_CANCEL_PENDING.value
    assert reasons["w-no-slot"].reason == R.DEFERRED_CONTIGUOUS_CAPACITY.value

    kv_page_snapshot = EngineSnapshot(
        snapshot_version=6,
        step_id=3,
        waiting=(_req("w-kv", 1, prompt=2),),
        active_decode=(),
        free_contiguous_slots=2,
        free_kv_pages=0,
    )
    kv_plan = scheduler.plan(kv_page_snapshot, budget)
    assert kv_plan.decisions[0].reason == R.DEFERRED_KV_CAPACITY.value


@pytest.mark.property
def test_scheduler_property_1000_steps_budget_bounds_and_liveness() -> None:
    scheduler = Scheduler()
    rng = random.Random(20260820)
    total_steps = 0

    for trace_idx in range(120):
        max_active = rng.randint(1, 5)
        max_prefill = rng.randint(4, 16)
        max_step = max_prefill + rng.randint(0, 8)
        budget = StepBudgetV1(
            max_step_tokens=max_step,
            max_prefill_tokens_per_step=max_prefill,
            max_active_sequences=max_active,
            decode_protection=True,
            aging_threshold_steps=3,
            scheduler_policy="fcfs_aging_v1",
        )
        num_reqs = rng.randint(6, 14)
        arrivals: list[tuple[int, RequestSnapshot]] = []
        for r in range(num_reqs):
            arrivals.append(
                (
                    rng.randint(0, 8),
                    _req(
                        f"t{trace_idx}-r{r}",
                        r,
                        prompt=rng.randint(1, max_prefill),
                        max_new=rng.randint(1, 5),
                    ),
                )
            )
        waiting: dict[str, RequestSnapshot] = {}
        active: dict[str, RequestSnapshot] = {}
        finished: set[str] = set()
        step_id = 0
        version = 0

        while (len(finished) < num_reqs) and step_id < 200:
            for arr_step, req in arrivals:
                if arr_step == step_id and req.request_id not in finished and req.request_id not in waiting and req.request_id not in active:
                    waiting[req.request_id] = req

            snap = EngineSnapshot(
                snapshot_version=version,
                step_id=step_id,
                waiting=tuple(waiting.values()),
                active_decode=tuple(active.values()),
                free_contiguous_slots=max_active - len(active),
            )
            plan = scheduler.plan(snap, budget)
            assert plan.plan_digest == scheduler.plan(snap, budget).plan_digest
            assert plan.budget_tokens_used <= budget.max_step_tokens
            assert plan.prefill_tokens_used <= budget.max_prefill_tokens_per_step
            assert plan.active_sequences_planned <= budget.max_active_sequences
            assert len(plan.decisions) == len(waiting) + len(active)
            if plan.decode_group and plan.prefill_group:
                assert not (set(plan.decode_group.request_ids) & set(plan.prefill_group.request_ids))

            decode_ids = set(plan.decode_group.request_ids) if plan.decode_group else set()
            prefill_ids = set(plan.prefill_group.request_ids) if plan.prefill_group else set()

            for rid in decode_ids:
                cur = active[rid]
                new_gen = cur.generated_tokens + 1
                if new_gen >= cur.max_new_tokens:
                    del active[rid]
                    finished.add(rid)
                else:
                    active[rid] = _req(
                        rid, cur.enqueue_seq_no, phase="DECODING", prompt=cur.prompt_tokens,
                        max_new=cur.max_new_tokens, gen=new_gen, has_slot=True,
                    )

            for rid in prefill_ids:
                cur = waiting.pop(rid)
                if 1 >= cur.max_new_tokens:
                    finished.add(rid)
                else:
                    active[rid] = _req(
                        rid, cur.enqueue_seq_no, phase="DECODING", prompt=cur.prompt_tokens,
                        max_new=cur.max_new_tokens, gen=1, has_slot=True,
                    )

            for rid, cur in list(waiting.items()):
                waiting[rid] = _req(
                    rid, cur.enqueue_seq_no, phase="WAITING", prompt=cur.prompt_tokens,
                    max_new=cur.max_new_tokens, wait_steps=cur.waiting_steps + 1,
                )

            step_id += 1
            version += 1
            total_steps += 1

        assert len(finished) == num_reqs, f"trace {trace_idx} failed to drain"
        assert not waiting and not active

    assert total_steps >= 1000
