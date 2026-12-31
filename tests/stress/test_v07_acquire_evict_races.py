"""Stress and race-matrix tests for V0.7 RadixPrefixIndex acquire/evict linearization and fault safety."""

from __future__ import annotations

import random
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from illm.executor.fence import CompletionFence, ImmediateFence
from illm.kv_cache import PagedKVLayoutSpec, PagedKVStore, PageHandleV1
from illm.model.loader import build_weight_manifest, resolve_model
from illm.model.spec import ModelError
from illm.prefix_cache import (
    CachePoolIdentityV1,
    EvictionIntentV1,
    PrefixKeyV1,
    RadixPrefixIndex,
)


ROOT = Path(__file__).resolve().parents[2]


class _ControllableFence:
    """Thread-safe controllable CompletionFence for testing in-flight barriers."""

    def __init__(self, *, complete: bool | None = False, succeeded: bool | None = None) -> None:
        self._complete = complete
        self._succeeded = succeeded
        self._event = threading.Event()
        if complete is True:
            self._event.set()

    def set_complete(self, *, succeeded: bool = True) -> None:
        self._complete = True
        self._succeeded = succeeded
        self._event.set()

    def set_unknown(self) -> None:
        self._complete = None
        self._succeeded = None

    def wait(self) -> None:
        if not self._event.wait(timeout=5.0):
            raise RuntimeError("controllable fence timed out")
        if self._complete is not True:
            raise RuntimeError("fence completion state is unknown")
        if self._succeeded is not True:
            raise RuntimeError("fence execution failed")

    def is_complete(self) -> bool | None:
        return self._complete

    @property
    def succeeded(self) -> bool | None:
        return self._succeeded


@pytest.fixture(scope="module")
def model_contract() -> Any:
    source = resolve_model(project_root=ROOT)
    manifest = build_weight_manifest(source.weight_paths, source.spec)
    return SimpleNamespace(spec=source.spec, weight_manifest=manifest)


def _pool_digest(tag: str = "a") -> str:
    return CachePoolIdentityV1(
        software_numerical_contract_digest=tag * 64,
        model_spec_id="b" * 64,
        weights_digest="c" * 64,
        load_manifest_digest="d" * 64,
        runtime_dtype="fp32",
        kv_layout_id="qwen2-paged-layer-major-v1",
        kv_layout_digest="e" * 64,
        rope_position_config_digest="f" * 64,
        attention_backend_contract="mixed_reference_v1",
        adapter_identity="none",
    ).digest


def _make_key(tokens: tuple[int, ...], *, namespace: str = "ns-race", pool_digest: str | None = None) -> PrefixKeyV1:
    return PrefixKeyV1(
        pool_identity_digest=pool_digest or _pool_digest(),
        tokenizer_revision="sha256:" + "1" * 64,
        input_template_digest="9" * 64,
        namespace=namespace,
        token_ids=tokens,
    )


def _stage_and_commit(
    store: PagedKVStore,
    request_id: str,
    tokens: tuple[int, ...],
    *,
    fill: float = 1.0,
) -> tuple[Any, tuple[PageHandleV1, ...]]:
    tbl = store.register_request(request_id)
    lease = store.begin_write(tbl, tokens)
    for layer in range(store.layout.num_layers):
        k = torch.full((1, store.layout.num_kv_heads, len(tokens), store.layout.head_dim), fill)
        v = torch.full((1, store.layout.num_kv_heads, len(tokens), store.layout.head_dim), fill * 2.0)
        lease.stage_layer(layer, k, v)
    store.commit_write(lease, ImmediateFence())
    return tbl, tbl.pages


def _assert_store_and_index_invariants(store: PagedKVStore, index: RadixPrefixIndex, pool_pages: int) -> None:
    alloc = store.allocator
    assert alloc.conservation_ok()
    assert alloc.free_pages + alloc.reserved_pages + alloc.allocated_pages + alloc.pending_free_pages == pool_pages
    snap = index.snapshot()
    assert snap.cached_pages == index.cached_pages
    seen_pages: set[int] = set()
    for ext in snap.extents:
        assert ext.ownership.cache_indexed is True
        assert ext.ownership.cache_owner == f"extent:{ext.extent_id}"
        for handle in ext.handles:
            assert handle.page_id not in seen_pages
            seen_pages.add(handle.page_id)
            rec = alloc._records[handle.page_id]
            assert rec.state == "ALLOCATED"
            assert rec.allocation_epoch == handle.allocation_epoch
            assert rec.cache_indexed is True
            assert rec.cache_owner == f"extent:{ext.extent_id}"
            assert rec.owner_request_id is None
            own = alloc.ownership_snapshot(handle.page_id)
            own_dict = own.to_dict()
            assert "refcount" not in own_dict
            assert "cache_refcount" not in own_dict
            assert own.request_lease_count == len(rec.request_leases)
            assert own.inflight_reader_writer_count == len(rec.inflight_tickets)


@pytest.mark.stress
def test_v07_stale_match_and_acquire_vs_evict_linearization(model_contract: Any) -> None:
    page_size = 4
    pool_pages = 8
    layout = PagedKVLayoutSpec.for_model(model_contract.spec, device="cpu", page_size_tokens=page_size, num_pages=pool_pages)

    # 1. Stale match: match at version v, another request inserts/evicts advancing index_version -> acquire fails cleanly
    store = PagedKVStore(layout, poison_free_slots=True)
    index = RadixPrefixIndex(page_size_tokens=page_size, max_pages=8, store=store)
    toks_a = (1, 2, 3, 4, 5, 6, 7, 8)
    key_a = _make_key(toks_a)
    _, h_a = _stage_and_commit(store, "seed-a", toks_a)
    assert index.insert_prefix(key_a, h_a, store).status == "INSERTED"
    store.release_request("seed-a", ImmediateFence())

    snap_stale = index.snapshot()
    match_a = index.match(key_a, snap_stale)
    assert match_a.matched_tokens == 8

    # Mutate index via unrelated insert -> bumps index_version
    toks_b = (101, 102, 103, 104)
    _, h_b = _stage_and_commit(store, "seed-b", toks_b)
    assert index.insert_prefix(_make_key(toks_b), h_b, store).status == "INSERTED"
    store.release_request("seed-b", ImmediateFence())

    ok, acq_handles, acq_exts, cur_ver, reason = index.acquire(
        key_a,
        "reader-stale",
        "lease-stale",
        snap_stale.index_version,
        match_a.matched_extent_ids,
        store,
        reusable_pages=2,
    )
    assert not ok
    assert acq_handles == () and acq_exts == ()
    assert cur_ver == index.index_version > snap_stale.index_version
    assert reason == "STALE_INDEX_VERSION"
    for h in h_a:
        assert store.allocator.ownership_snapshot(h.page_id).request_lease_count == 0

    # 2. Acquire wins vs Evict: snapshot sees evictable leaf, then acquire takes lease -> evict fails Stage 1
    snap_race = index.snapshot()
    evict_intents = index.select_evictions(snap_race, required_pages=2, reason="race-acq-wins")
    intent_a = next(it for it in evict_intents if it.handles == h_a)
    match_a2 = index.match(key_a, snap_race)

    ok_acq, acq_h, _, ver_after_acq, reason_acq = index.acquire(
        key_a,
        "acq-winner",
        "lease-win",
        snap_race.index_version,
        match_a2.matched_extent_ids,
        store,
        reusable_pages=1,  # mid-node split bumps index_version AND leases first page
    )
    assert ok_acq and reason_acq == "ACQUIRED"
    assert len(acq_h) == 1
    assert ver_after_acq > snap_race.index_version

    res_evict_lose = index.evict_leaf(intent_a, store)
    assert not res_evict_lose.evicted
    assert res_evict_lose.stage_reached == 1
    assert res_evict_lose.reason == "STALE_INDEX_VERSION"
    # Even with refreshed index_version on the leased prefix extent, Stage 1 blocks due to request_lease_count > 0
    snap_leased = index.snapshot()
    leased_ext = next(e for e in snap_leased.extents if e.handles == acq_h)
    assert leased_ext.ownership.request_lease_count == 1
    assert leased_ext.ownership.cache_owner is not None
    # Note: leased_ext is parent of unleased suffix leaf; test leaf with active lease directly on toks_b
    key_b = _make_key(toks_b)
    snap_b = index.snapshot()
    m_b = index.match(key_b, snap_b)
    intent_b = next(it for it in index.select_evictions(snap_b, required_pages=8, reason="b") if it.handles == h_b)
    ok_b, _, _, _, _ = index.acquire(
        key_b, "acq-b", "lease-b", snap_b.index_version, m_b.matched_extent_ids, store, reusable_pages=1
    )
    assert ok_b
    res_b_lose = index.evict_leaf(intent_b, store)
    assert not res_b_lose.evicted and res_b_lose.stage_reached == 1
    assert res_b_lose.reason == "INELIGIBLE_REQUEST_LEASE"
    store.allocator._records[h_b[0].page_id].request_leases.pop("acq-b")
    store.allocator._records[acq_h[0].page_id].request_leases.pop("acq-winner")

    # 3. Eviction wins vs Acquire: evict deletes entry and increments epoch -> acquire fails STALE_INDEX_VERSION
    snap_win = index.snapshot()
    m_b2 = index.match(key_b, snap_win)
    intent_b2 = next(it for it in index.select_evictions(snap_win, required_pages=8, reason="evict-wins") if it.handles == h_b)
    ev_win = index.evict_leaf(intent_b2, store)
    assert ev_win.evicted and ev_win.stage_reached == 4
    assert ev_win.old_epochs == (0,) and ev_win.new_epochs == (1,)
    assert store.allocator.page_state(h_b[0].page_id) == "FREE"

    ok_lose, _, _, _, reason_lose = index.acquire(
        key_b, "acq-loser", "lease-lose", snap_win.index_version, m_b2.matched_extent_ids, store, reusable_pages=1
    )
    assert not ok_lose and reason_lose == "STALE_INDEX_VERSION"

    # Drain remaining extents
    while index.cached_pages > 0:
        intents = index.select_evictions(index.snapshot(), required_pages=1, reason="drain")
        assert intents
        assert index.evict_leaf(intents[0], store).evicted
    _assert_store_and_index_invariants(store, index, pool_pages)
    assert store.allocator.free_pages == pool_pages
    store.close()


@pytest.mark.stress
@pytest.mark.parametrize("iterations", [24])
def test_v07_concurrent_barrier_acquire_vs_evict_single_winner(
    model_contract: Any,
    iterations: int,
) -> None:
    """Concurrent threads race acquire() vs evict_leaf() on identical snapshot version: strictly 1 winner."""
    page_size = 4
    pool_pages = 4
    layout = PagedKVLayoutSpec.for_model(model_contract.spec, device="cpu", page_size_tokens=page_size, num_pages=pool_pages)
    store = PagedKVStore(layout, poison_free_slots=True)
    index = RadixPrefixIndex(page_size_tokens=page_size, max_pages=4, store=store)
    toks = (10, 20, 30, 40)
    key = _make_key(toks)

    for it in range(iterations):
        _, handles = _stage_and_commit(store, f"seed-{it}", toks)
        ins = index.insert_prefix(key, handles, store)
        assert ins.status == "INSERTED"
        store.release_request(f"seed-{it}", ImmediateFence())

        snap = index.snapshot()
        match_res = index.match(key, snap)
        intents = index.select_evictions(snap, required_pages=1, reason="barrier-race")
        assert len(intents) == 1
        intent = intents[0]

        barrier = threading.Barrier(2)
        acq_outcome: list[tuple[bool, tuple[PageHandleV1, ...], str]] = []
        ev_outcome: list[tuple[bool, int, str]] = []

        def run_acquire() -> None:
            barrier.wait(timeout=5.0)
            ok, h_acq, _, _, rsn = index.acquire(
                key,
                f"racer-{it}",
                f"lease-{it}",
                snap.index_version,
                match_res.matched_extent_ids,
                store,
                reusable_pages=1,
            )
            acq_outcome.append((ok, h_acq, rsn))

        def run_evict() -> None:
            barrier.wait(timeout=5.0)
            res = index.evict_leaf(intent, store)
            ev_outcome.append((res.evicted, res.stage_reached, res.reason))

        t1 = threading.Thread(target=run_acquire)
        t2 = threading.Thread(target=run_evict)
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)

        acq_won = acq_outcome[0][0]
        ev_won = ev_outcome[0][0]
        # Strictly one linearization winner!
        assert acq_won != ev_won, f"iteration {it}: acq={acq_outcome[0]}, ev={ev_outcome[0]}"

        if acq_won:
            assert ev_outcome[0][1] == 1
            assert ev_outcome[0][2] == "INELIGIBLE_REQUEST_LEASE"
            assert index.cached_pages == 1
            assert store.allocator.ownership_snapshot(handles[0].page_id).request_lease_count == 1
            # Clean up lease then evict before next iteration
            tbl = store.register_request(f"racer-{it}")
            store.attach_cached_prefix_pages(tbl, acq_outcome[0][1], toks, f"lease-{it}")
            store.release_request(f"racer-{it}", ImmediateFence())
            cleanup_intents = index.select_evictions(index.snapshot(), required_pages=1, reason="cleanup")
            assert len(cleanup_intents) == 1
            assert index.evict_leaf(cleanup_intents[0], store).evicted
        else:
            assert acq_outcome[0][2] == "STALE_INDEX_VERSION"
            assert ev_outcome[0][1] == 4
            assert index.cached_pages == 0
            assert store.allocator.free_pages == pool_pages

        _assert_store_and_index_invariants(store, index, pool_pages)

    store.close()


@pytest.mark.stress
@pytest.mark.parametrize("fault_stage", ["before_clear_cache_owner", "after_clear_cache_indexed"])
def test_v07_stage3_owner_clear_fault_no_resurrection_and_quarantine(
    model_contract: Any,
    fault_stage: str,
) -> None:
    page_size = 4
    pool_pages = 4
    layout = PagedKVLayoutSpec.for_model(model_contract.spec, device="cpu", page_size_tokens=page_size, num_pages=pool_pages)
    store = PagedKVStore(layout, poison_free_slots=True)
    index = RadixPrefixIndex(page_size_tokens=page_size, max_pages=4, store=store)
    toks = (1, 2, 3, 4, 5, 6, 7, 8)
    key = _make_key(toks)
    _, handles = _stage_and_commit(store, "owner-fault-seed", toks)
    assert index.insert_prefix(key, handles, store).status == "INSERTED"
    store.release_request("owner-fault-seed", ImmediateFence())

    intent = index.select_evictions(index.snapshot(), required_pages=2, reason="stage3-fault")[0]
    ver_before = index.index_version

    def _boom(stage: str) -> None:
        if stage == fault_stage:
            raise RuntimeError(f"injected fault at {stage}")

    with pytest.raises(RuntimeError, match=f"injected fault at {fault_stage}"):
        index.evict_leaf(intent, store, fault_hook=_boom, recovery_mode="quarantine_fail_stop")

    # Stage 2 deletion is irreversible: entry is gone, index_version advanced, quarantined pages unusable
    assert index.index_version == ver_before + 1
    assert index.cached_pages == 0
    assert index.extent_count == 0
    assert index.match(key, index.snapshot()).matched_tokens == 0
    assert store.allocator.unhealthy is True
    assert store.allocator.quarantined_pages == 2
    assert store.allocator.conservation_ok()
    for h in handles:
        assert store.allocator._records[h.page_id].quarantined is True
        assert store.allocator._records[h.page_id].cache_indexed is False
        with pytest.raises(ModelError):
            store.allocator.validate_handle(h, expected_state="ALLOCATED")
    with pytest.raises(ModelError, match="fail-stopped"):
        store.allocator.reserve("after-fault", 1)
    store.close()


@pytest.mark.stress
def test_v07_writer_failure_before_insert_and_delayed_inflight_fence_blocks_eviction(
    model_contract: Any,
) -> None:
    page_size = 4
    pool_pages = 6
    layout = PagedKVLayoutSpec.for_model(model_contract.spec, device="cpu", page_size_tokens=page_size, num_pages=pool_pages)
    store = PagedKVStore(layout, poison_free_slots=True)
    index = RadixPrefixIndex(page_size_tokens=page_size, max_pages=6, store=store)

    # 1. Uncommitted write lease (writer failure before insert) must be rejected without publishing/installing owner
    toks_fail = (1, 2, 3, 4)
    key_fail = _make_key(toks_fail)
    tbl_fail = store.register_request("writer-fail")
    lease_fail = store.begin_write(tbl_fail, toks_fail)
    for layer in range(layout.num_layers):
        lease_fail.stage_layer(
            layer,
            torch.ones((1, layout.num_kv_heads, len(toks_fail), layout.head_dim)),
            torch.ones((1, layout.num_kv_heads, len(toks_fail), layout.head_dim)),
        )
    # Attempt insert while write lease is still unresolved
    with pytest.raises(ModelError, match="unresolved active write lease"):
        index.insert_prefix(key_fail, tbl_fail.pages, store)
    assert index.cached_pages == 0
    own_unpub = store.allocator.ownership_snapshot(tbl_fail.pages[0].page_id)
    assert own_unpub.cache_owner is None and not own_unpub.cache_indexed

    # Abort write with failed fence -> pages reclaimed cleanly
    bad_fence = ImmediateFence(RuntimeError("gpu write kernel error"))
    store.abort_write(lease_fail, bad_fence)
    store.release_request("writer-fail", ImmediateFence())
    assert store.allocator.free_pages == pool_pages
    assert index.match(key_fail, index.snapshot()).matched_tokens == 0

    # 2. Unresolved reader fence / inflight write ticket blocks insert_prefix
    _, h_busy = _stage_and_commit(store, "busy-writer", (5, 6, 7, 8))
    busy_fence = _ControllableFence(complete=False)
    store.allocator.register_reader_fence(h_busy, busy_fence)
    with pytest.raises(ModelError, match="unresolved reader fence"):
        index.insert_prefix(_make_key((5, 6, 7, 8)), h_busy, store)
    assert store.allocator.ownership_snapshot(h_busy[0].page_id).cache_owner is None
    busy_fence.set_complete(succeeded=True)
    # Also test unresolved inflight write ticket
    store.begin_inflight_access(h_busy, "t-write", "write")
    with pytest.raises(ModelError, match="unresolved inflight write ticket"):
        index.insert_prefix(_make_key((5, 6, 7, 8)), h_busy, store)
    store.finish_inflight_access(h_busy, "t-write", ImmediateFence())

    # 3. Fault during Phase 1 of insert_prefix (after_install_owner) rolls back cleanly
    def _boom_install(stage: str) -> None:
        if stage == "after_install_owner":
            raise RuntimeError("injected Phase 1 install fault")

    with pytest.raises(RuntimeError, match="injected Phase 1 install fault"):
        index.insert_prefix(_make_key((5, 6, 7, 8)), h_busy, store, fault_hook=_boom_install)
    assert index.cached_pages == 0
    assert store.allocator.ownership_snapshot(h_busy[0].page_id).cache_owner is None
    assert store.allocator._records[h_busy[0].page_id].owner_request_id == "busy-writer"

    # Now insert cleanly and release producer lease
    assert index.insert_prefix(_make_key((5, 6, 7, 8)), h_busy, store).status == "INSERTED"
    store.release_request("busy-writer", ImmediateFence())

    # 4. Delayed in-flight reader fence blocks eviction until fence completes; epoch stays unchanged until Stage 4!
    snap_before = index.snapshot()
    intent = index.select_evictions(snap_before, required_pages=1, reason="delayed-fence")[0]
    epoch_before = store.allocator.page_epoch(h_busy[0].page_id)

    delayed_fence = _ControllableFence(complete=False)
    store.begin_inflight_access(h_busy, "t-delayed-read", "read")
    # Also attach a non-complete CompletionFence passed to evict_leaf
    aborted_ticket = index.evict_leaf(intent, store, fences=(delayed_fence,))
    assert not aborted_ticket.evicted
    assert aborted_ticket.stage_reached == 1
    assert aborted_ticket.reason == "UNRESOLVED_FENCE"
    assert store.allocator.page_epoch(h_busy[0].page_id) == epoch_before

    # Without fences= argument, inflight_reader_writer_count > 0 still blocks eviction in Stage 1
    aborted_count = index.evict_leaf(intent, store)
    assert not aborted_count.evicted
    assert aborted_count.stage_reached == 1
    assert aborted_count.reason == "INELIGIBLE_INFLIGHT_ACCESS"
    assert store.allocator.page_epoch(h_busy[0].page_id) == epoch_before

    # Completing delayed fence allows finish_inflight_access -> eviction succeeds and increments epoch!
    delayed_fence.set_complete(succeeded=True)
    store.finish_inflight_access(h_busy, "t-delayed-read", delayed_fence)
    evicted = index.evict_leaf(intent, store, fences=(delayed_fence,))
    assert evicted.evicted and evicted.stage_reached == 4
    assert evicted.old_epochs == (epoch_before,)
    assert evicted.new_epochs == (epoch_before + 1,)
    assert store.allocator.page_state(h_busy[0].page_id) == "FREE"
    assert store.allocator.free_pages == pool_pages
    store.close()


@pytest.mark.stress
def test_v07_1000_op_concurrent_churn_and_race_invariants(model_contract: Any) -> None:
    """1,000+ operations across multi-threaded match/acquire/insert/inflight/preempt/release/evict churn."""
    page_size = 4
    pool_pages = 20
    layout = PagedKVLayoutSpec.for_model(model_contract.spec, device="cpu", page_size_tokens=page_size, num_pages=pool_pages)
    store = PagedKVStore(layout, poison_free_slots=True)
    index = RadixPrefixIndex(page_size_tokens=page_size, max_pages=10, store=store)

    pool_d = _pool_digest("d")
    vocab_pages = [(1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)]
    namespaces = ("ns-one", "ns-two")

    # Serialize store/index structural verification via an outer coordination lock ONLY around
    # multi-step test bookkeeping, while exercising real concurrent worker threads on RadixPrefixIndex.
    state_lock = threading.Lock()
    active_reqs: dict[str, tuple[PrefixKeyV1, tuple[PageHandleV1, ...]]] = {}
    inflight: list[tuple[str, tuple[PageHandleV1, ...]]] = []
    stats = {"ops": 0, "acquire_ok": 0, "acquire_stale": 0, "evict_ok": 0, "evict_abort": 0, "preempts": 0}
    seq_counter = 0

    def worker(worker_id: int, ops_per_worker: int) -> None:
        nonlocal seq_counter
        rng = random.Random(7000 + worker_id)
        for _ in range(ops_per_worker):
            # Pure snapshot & match can run outside state_lock concurrently with index mutations!
            num_p = rng.randint(1, 3)
            toks = tuple(t for p in rng.choices(vocab_pages, k=num_p) for t in p)
            key = _make_key(toks, namespace=rng.choice(namespaces), pool_digest=pool_d)
            snap = index.snapshot()
            match_res = index.match(key, snap)

            with state_lock:
                stats["ops"] += 1
                _assert_store_and_index_invariants(store, index, pool_pages)
                op = rng.choices(
                    ["acquire_or_cold", "inflight_start", "inflight_end", "preempt_or_release", "evict"],
                    weights=[30, 15, 18, 20, 17],
                    k=1,
                )[0]

                if op == "acquire_or_cold" and len(active_reqs) < 6:
                    seq_counter += 1
                    rid = f"w{worker_id}-r{seq_counter}"
                    reusable_pages = min(match_res.matched_tokens // page_size, max(0, num_p - 1))
                    if reusable_pages >= 1 and rng.random() < 0.75:
                        ok, acq_h, _, _, reason = index.acquire(
                            key,
                            rid,
                            f"lease-{rid}",
                            snap.index_version,
                            match_res.matched_extent_ids,
                            store,
                            reusable_pages=reusable_pages,
                        )
                        if ok:
                            stats["acquire_ok"] += 1
                            tbl = store.register_request(rid)
                            store.attach_cached_prefix_pages(tbl, acq_h, toks[: reusable_pages * page_size], f"lease-{rid}")
                            suffix = toks[reusable_pages * page_size :]
                            try:
                                lease = store.begin_write(tbl, suffix)
                            except ModelError as exc:
                                assert exc.code == "RESOURCE_EXHAUSTED"
                                store.release_request(rid, ImmediateFence())
                                continue
                            for layer in range(layout.num_layers):
                                lease.stage_layer(
                                    layer,
                                    torch.ones((1, layout.num_kv_heads, len(suffix), layout.head_dim)),
                                    torch.ones((1, layout.num_kv_heads, len(suffix), layout.head_dim)),
                                )
                            store.commit_write(lease, ImmediateFence())
                            index.insert_prefix(key, tbl.pages, store)
                            active_reqs[rid] = (key, tbl.pages)
                        else:
                            assert reason == "STALE_INDEX_VERSION"
                            stats["acquire_stale"] += 1
                    else:
                        tbl = store.register_request(rid)
                        try:
                            lease = store.begin_write(tbl, toks)
                        except ModelError as exc:
                            assert exc.code == "RESOURCE_EXHAUSTED"
                            store.release_request(rid, ImmediateFence())
                            continue
                        for layer in range(layout.num_layers):
                            lease.stage_layer(
                                layer,
                                torch.ones((1, layout.num_kv_heads, len(toks), layout.head_dim)),
                                torch.ones((1, layout.num_kv_heads, len(toks), layout.head_dim)),
                            )
                        store.commit_write(lease, ImmediateFence())
                        ins = index.insert_prefix(key, tbl.pages, store)
                        assert ins.status in ("INSERTED", "ALREADY_INDEXED", "SKIPPED_CAPACITY")
                        active_reqs[rid] = (key, tbl.pages)

                elif op == "inflight_start" and active_reqs:
                    rid = rng.choice(sorted(active_reqs))
                    tbl = store.table_for(rid)
                    if tbl.pages:
                        seq_counter += 1
                        tid = f"t-{seq_counter}"
                        sub = tbl.pages[: rng.randint(1, len(tbl.pages))]
                        store.begin_inflight_access(sub, tid, "read")
                        inflight.append((tid, sub))

                elif op == "inflight_end" and inflight:
                    tid, sub = inflight.pop(rng.randrange(len(inflight)))
                    store.finish_inflight_access(sub, tid, ImmediateFence())

                elif op == "preempt_or_release" and active_reqs:
                    rid = rng.choice(sorted(active_reqs))
                    tbl = store.table_for(rid)
                    if store.has_unresolved_fences(tbl):
                        ok_p, _ = store.preempt_detach_and_reclaim(tbl)
                        assert not ok_p
                    else:
                        active_reqs.pop(rid)
                        if rng.random() < 0.45:
                            ok_p, _ = store.preempt_detach_and_reclaim(tbl)
                            assert ok_p
                            stats["preempts"] += 1
                        store.release_request(rid, ImmediateFence())

                elif op == "evict":
                    cur_snap = index.snapshot()
                    intents = index.select_evictions(cur_snap, required_pages=rng.randint(1, 3), reason="churn")
                    for it in intents:
                        res = index.evict_leaf(it, store)
                        if res.evicted:
                            stats["evict_ok"] += 1
                            assert res.stage_reached == 4
                            assert all(new == old + 1 for old, new in zip(res.old_epochs, res.new_epochs))
                        else:
                            stats["evict_abort"] += 1
                            assert res.stage_reached == 1

    threads = [threading.Thread(target=worker, args=(wid, 260)) for wid in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30.0)
        assert not t.is_alive()

    assert stats["ops"] == 1040
    assert stats["acquire_ok"] > 0
    assert stats["evict_ok"] > 0
    assert stats["preempts"] > 0

    # Clean drain audit
    while inflight:
        tid, sub = inflight.pop()
        store.finish_inflight_access(sub, tid, ImmediateFence())
    for rid in list(active_reqs):
        active_reqs.pop(rid)
        store.release_request(rid, ImmediateFence())
    while index.cached_pages > 0:
        intents = index.select_evictions(index.snapshot(), required_pages=1, reason="final-drain")
        assert intents
        assert index.evict_leaf(intents[0], store).evicted

    _assert_store_and_index_invariants(store, index, pool_pages)
    assert index.cached_pages == 0
    assert index.extent_count == 0
    assert store.allocator.free_pages == pool_pages
    assert store.allocator.allocated_pages == 0
    store.close()
