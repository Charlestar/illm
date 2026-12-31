"""CPU unit and property tests for V0.4 paged KV layout, MemoryPlan, allocator, and page table."""

from __future__ import annotations

import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from illm.executor.fence import ImmediateFence
from illm.kv_cache import (
    PAGED_LAYOUT_ID,
    PageAllocator,
    PagedKVLayoutSpec,
    PagedKVStore,
    PageHandleV1,
    PageTable,
    UINT64_MAX,
)
from illm.memory import MemoryPlan, build_memory_plan
from illm.model.loader import build_weight_manifest, resolve_model
from illm.model.spec import ModelError


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def model_contract() -> Any:
    source = resolve_model(project_root=ROOT)
    manifest = build_weight_manifest(source.weight_paths, source.spec)
    return SimpleNamespace(
        spec=source.spec,
        weight_manifest=manifest,
        max_context_tokens=source.max_context_tokens,
        reference=SimpleNamespace(
            canonical_weight=lambda name: SimpleNamespace(device="cpu")
        ),
    )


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


def test_paged_layout_spec_shape_and_memory_plan_sizing(model_contract: Any) -> None:
    layout = PagedKVLayoutSpec.for_model(
        model_contract.spec,
        device="cpu",
        page_size_tokens=4,
        num_pages=16,
    )
    assert layout.layout_id == PAGED_LAYOUT_ID
    assert layout.tensor_shape == (
        16,
        model_contract.spec.num_layers,
        model_contract.spec.num_kv_heads,
        4,
        model_contract.spec.head_dim,
    )
    assert layout.bytes_per_page == layout.bytes_per_token * 4
    assert layout.reserved_bytes == 16 * layout.bytes_per_page

    # Derived max_kv_pages when omitted
    base_none = build_memory_plan(model_contract, "none", 32, 1 << 30, device="cpu")
    budget_for_5_pages = base_none.required_bytes + 6 * layout.bytes_per_page
    derived_plan = build_memory_plan(
        model_contract,
        "paged",
        32,
        budget_for_5_pages,
        device="cpu",
        page_size_tokens=4,
        max_kv_pages=None,
    )
    assert isinstance(derived_plan, MemoryPlan)
    assert derived_plan.kv_mode == "paged"
    assert derived_plan.kv_layout_id == PAGED_LAYOUT_ID
    assert derived_plan.page_size_tokens == 4
    assert derived_plan.max_kv_pages is not None and derived_plan.max_kv_pages >= 4
    assert derived_plan.fits_budget

    # Fail closed with RESOURCE_EXHAUSTED when remaining budget leaves < 1 page
    with pytest.raises(ModelError) as exc:
        build_memory_plan(
            model_contract,
            "paged",
            32,
            base_none.required_bytes,
            device="cpu",
            page_size_tokens=4,
            max_kv_pages=None,
        )
    assert exc.value.code == "RESOURCE_EXHAUSTED"

    # Explicit max_kv_pages exceeding budget sets fits_budget=False and fails require_admission
    over_budget = build_memory_plan(
        model_contract,
        "paged",
        32,
        base_none.required_bytes + layout.bytes_per_page,
        device="cpu",
        page_size_tokens=4,
        max_kv_pages=10,
    )
    assert not over_budget.fits_budget
    with pytest.raises(ModelError) as adm_exc:
        over_budget.require_admission(1)
    assert adm_exc.value.code == "RESOURCE_EXHAUSTED"

    # Preserve V0.2 contiguous digest untouched
    v02_a = build_memory_plan(model_contract, "contiguous", 32, 1 << 30, device="cpu")
    v02_b = build_memory_plan(model_contract, "contiguous", 32, 1 << 30, device="cpu")
    assert v02_a.digest == v02_b.digest
    assert "page_size_tokens" not in v02_a.to_dict()
    assert "max_kv_pages" not in v02_a.to_dict()


def test_allocator_1200_random_sequences_conservation_and_atomic_rollback(model_contract: Any) -> None:
    layout = PagedKVLayoutSpec.for_model(
        model_contract.spec,
        device="cpu",
        page_size_tokens=4,
        num_pages=12,
    )
    store = PagedKVStore(layout, poison_free_slots=True)
    alloc = store.allocator
    rng = random.Random(20260404)

    tables: dict[str, PageTable] = {}
    pending_fences: list[_ControllableFence] = []
    req_counter = 0

    for step in range(1200):
        assert alloc.conservation_ok()
        assert alloc.free_pages + alloc.reserved_pages + alloc.allocated_pages + alloc.pending_free_pages == 12

        action = rng.choice(["new_req", "write_commit", "write_abort", "reserve_rollback", "detach", "reclaim"])
        if action == "new_req" and len(tables) < 6:
            rid = f"req-{req_counter}"
            req_counter += 1
            tables[rid] = store.register_request(rid)
        elif action == "reserve_rollback":
            count = rng.randint(1, 14)
            if count > alloc.free_pages:
                free_before = alloc.free_pages
                with pytest.raises(ModelError) as exc:
                    alloc.reserve("req-oom", count)
                assert exc.value.code == "RESOURCE_EXHAUSTED"
                assert alloc.free_pages == free_before
            else:
                res = alloc.reserve("req-tmp", count)
                assert alloc.reserved_pages == count
                alloc.rollback(res)
                assert alloc.reserved_pages == 0
        elif action in {"write_commit", "write_abort"} and tables:
            rid = rng.choice(sorted(tables))
            tbl = tables[rid]
            old_valid = tbl.valid_tokens
            old_ver = tbl.table_version
            toks = tuple(rng.randint(1, 50) for _ in range(rng.randint(1, 6)))
            try:
                lease = store.begin_write(tbl, toks, expected_table_version=old_ver)
            except ModelError as exc:
                assert exc.code == "RESOURCE_EXHAUSTED"
                assert tbl.valid_tokens == old_valid
                assert tbl.table_version == old_ver
                continue
            for layer in range(layout.num_layers):
                k = torch.ones((1, layout.num_kv_heads, len(toks), layout.head_dim), dtype=torch.float32)
                v = torch.ones((1, layout.num_kv_heads, len(toks), layout.head_dim), dtype=torch.float32)
                lease.stage_layer(layer, k, v)
            if action == "write_commit":
                new_valid = store.commit_write(lease, ImmediateFence())
                assert new_valid == old_valid + len(toks)
                assert tbl.table_version > old_ver
            else:
                store.abort_write(lease, ImmediateFence())
                assert tbl.valid_tokens == old_valid
        elif action == "detach" and tables:
            rid = rng.choice(sorted(tables))
            tbl = tables.pop(rid)
            fence = _ControllableFence(complete=False)
            pending_fences.append(fence)
            store.release_request(rid, fence)
            # Not reclaimed yet while fence is incomplete
            assert alloc.conservation_ok()
        elif action == "reclaim":
            for f in pending_fences:
                if rng.random() < 0.7:
                    f.set_complete(succeeded=True)
            store.reclaim_completed()

    # Complete all remaining fences and release all tables -> 100% page conservation
    for f in pending_fences:
        f.set_complete(succeeded=True)
    store.reclaim_completed()
    for rid in list(tables):
        store.release_request(rid, ImmediateFence())
    assert alloc.free_pages == 12
    assert alloc.reserved_pages == 0
    assert alloc.allocated_pages == 0
    assert alloc.pending_free_pages == 0
    assert alloc.conservation_ok()
    store.close()


def test_aba_stale_handle_table_version_and_instance_rejection(model_contract: Any) -> None:
    layout = PagedKVLayoutSpec.for_model(
        model_contract.spec,
        device="cpu",
        page_size_tokens=4,
        num_pages=1,
    )
    store = PagedKVStore(layout)
    alloc = store.allocator
    tbl_a = store.register_request("req-a")
    lease_a = store.begin_write(tbl_a, (10, 20, 30, 40))
    for layer in range(layout.num_layers):
        k = torch.full((1, layout.num_kv_heads, 4, layout.head_dim), 1.0)
        v = torch.full((1, layout.num_kv_heads, 4, layout.head_dim), 2.0)
        lease_a.stage_layer(layer, k, v)
    store.commit_write(lease_a, ImmediateFence())
    old_handle = tbl_a.pages[0]
    assert old_handle.allocation_epoch == 0
    old_version = tbl_a.table_version

    # Wrong expected_table_version fails closed before touching pages
    with pytest.raises(ModelError, match="stale PageTable version"):
        store.begin_write(tbl_a, (50,), expected_table_version=old_version - 1)

    # Release req-a -> page_id 0 is reallocated to req-b at epoch 1
    store.release_request("req-a", ImmediateFence())
    tbl_b = store.register_request("req-b")
    lease_b = store.begin_write(tbl_b, (99,))
    for layer in range(layout.num_layers):
        k = torch.full((1, layout.num_kv_heads, 1, layout.head_dim), 3.0)
        v = torch.full((1, layout.num_kv_heads, 1, layout.head_dim), 4.0)
        lease_b.stage_layer(layer, k, v)
    store.commit_write(lease_b, ImmediateFence())
    new_handle = tbl_b.pages[0]
    assert new_handle.page_id == old_handle.page_id
    assert new_handle.allocation_epoch == 1

    # Old handle from req-a (same page_id, old epoch) MUST fail closed!
    with pytest.raises(ModelError, match="ABA rejected"):
        alloc.validate_handle(old_handle, expected_state="ALLOCATED")

    # Handle from a different allocator instance MUST fail closed even if page_id & epoch match!
    foreign_handle = PageHandleV1("foreign-allocator-id", new_handle.page_id, new_handle.allocation_epoch)
    with pytest.raises(ModelError, match="allocator_instance_id mismatch"):
        alloc.validate_handle(foreign_handle, expected_state="ALLOCATED")

    store.release_request("req-b", ImmediateFence())
    store.close()


def test_delayed_fence_pending_free_non_reuse_and_nan_poison(model_contract: Any) -> None:
    layout = PagedKVLayoutSpec.for_model(
        model_contract.spec,
        device="cpu",
        page_size_tokens=4,
        num_pages=1,
    )
    store = PagedKVStore(layout, poison_free_slots=True)
    alloc = store.allocator
    tbl = store.register_request("r0")
    lease = store.begin_write(tbl, (1, 2))
    for layer in range(layout.num_layers):
        k = torch.ones((1, layout.num_kv_heads, 2, layout.head_dim))
        v = torch.ones((1, layout.num_kv_heads, 2, layout.head_dim))
        lease.stage_layer(layer, k, v)
    store.commit_write(lease, ImmediateFence())

    reader_fence = _ControllableFence(complete=False)
    store.release_request("r0", reader_fence)
    assert alloc.pending_free_pages == 1
    assert alloc.free_pages == 0

    # Must not reclaim or reuse while fence is incomplete or unknown
    assert store.reclaim_completed() == ()
    with pytest.raises(ModelError) as oom_exc:
        alloc.reserve("r1", 1)
    assert oom_exc.value.code == "RESOURCE_EXHAUSTED"

    # Once fence completes, reclaim poisons page with NaN, increments epoch, and returns to FREE
    reader_fence.set_complete(succeeded=True)
    reclaimed = store.reclaim_completed()
    assert len(reclaimed) == 1
    assert reclaimed[0].allocation_epoch == 1
    assert alloc.free_pages == 1
    assert alloc.pending_free_pages == 0
    assert alloc._keys is not None and alloc._values is not None
    assert torch.isnan(alloc._keys[0]).all()
    assert torch.isnan(alloc._values[0]).all()
    store.close()


def test_epoch_uint64_overflow_fails_closed_without_wrap(model_contract: Any) -> None:
    layout = PagedKVLayoutSpec.for_model(
        model_contract.spec,
        device="cpu",
        page_size_tokens=4,
        num_pages=1,
    )
    alloc = PageAllocator(layout, initial_epoch=UINT64_MAX)
    tbl = PageTable("r-max", alloc.allocator_instance_id, 4)
    res = alloc.reserve("r-max", 1)
    assert res.handles[0].allocation_epoch == UINT64_MAX
    alloc.commit_allocation(res, tbl)
    alloc.detach_and_pending_free(tbl, ImmediateFence())
    with pytest.raises(ModelError, match="uint64 overflow"):
        alloc.reclaim_completed()
    assert alloc.unhealthy
    assert alloc.epoch_overflow_draining
    assert alloc.page_epoch(0) == UINT64_MAX
    alloc.close()
