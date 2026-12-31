"""Property-based randomized protocol tests (>= 1000 sequences) for V0.7 RadixPrefixIndex."""

from __future__ import annotations

import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from illm.executor.fence import ImmediateFence
from illm.kv_cache import PagedKVLayoutSpec, PagedKVStore, PageHandleV1
from illm.model.loader import build_weight_manifest, resolve_model
from illm.model.spec import ModelError
from illm.prefix_cache import (
    CachePoolIdentityV1,
    EvictionIntentV1,
    PrefixKeyV1,
    RadixPrefixIndex,
    compute_prefix_reuse_counts,
)


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def model_contract() -> Any:
    source = resolve_model(project_root=ROOT)
    manifest = build_weight_manifest(source.weight_paths, source.spec)
    return SimpleNamespace(spec=source.spec, weight_manifest=manifest)


def _pool_digest(tag: str) -> str:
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


def _verify_invariants(store: PagedKVStore, index: RadixPrefixIndex, pool_pages: int) -> None:
    alloc = store.allocator
    assert alloc.conservation_ok()
    assert alloc.free_pages + alloc.reserved_pages + alloc.allocated_pages + alloc.pending_free_pages == pool_pages
    snap = index.snapshot()
    assert snap.cached_pages == index.cached_pages
    seen_pages: set[int] = set()
    for ext in snap.extents:
        assert ext.ownership.cache_indexed is True
        assert ext.ownership.cache_owner == f"extent:{ext.extent_id}"
        for h in ext.handles:
            assert h.page_id not in seen_pages
            seen_pages.add(h.page_id)
            rec = alloc._records[h.page_id]
            assert rec.state == "ALLOCATED"
            assert rec.allocation_epoch == h.allocation_epoch
            assert rec.cache_indexed is True
            assert rec.cache_owner == f"extent:{ext.extent_id}"
            assert rec.owner_request_id is None
            own = alloc.ownership_snapshot(h.page_id)
            assert own.request_lease_count == len(rec.request_leases)
            assert own.inflight_reader_writer_count == len(rec.inflight_tickets)


@pytest.mark.property
def test_1200_randomized_radix_protocol_sequences(model_contract: Any) -> None:
    page_size = 4
    pool_pages = 16
    layout = PagedKVLayoutSpec.for_model(
        model_contract.spec,
        device="cpu",
        page_size_tokens=page_size,
        num_pages=pool_pages,
    )
    store = PagedKVStore(layout, poison_free_slots=True)
    index = RadixPrefixIndex(page_size_tokens=page_size, max_pages=10, store=store)
    rng = random.Random(20260707)

    pool_a = _pool_digest("a")
    pool_b = _pool_digest("1")
    vocab_pages = [
        (1, 2, 3, 4),
        (5, 6, 7, 8),
        (9, 10, 11, 12),
        (13, 14, 15, 16),
        (17, 18, 19, 20),
        (21, 22, 23, 24),
    ]
    namespaces = ["ns-alpha", "ns-beta"]

    active_reqs: dict[str, tuple[PrefixKeyV1, tuple[PageHandleV1, ...]]] = {}
    inflight: list[tuple[str, tuple[PageHandleV1, ...]]] = []
    stale_intents: list[EvictionIntentV1] = []
    req_seq = 0
    ticket_seq = 0

    for _step in range(1200):
        _verify_invariants(store, index, pool_pages)
        op = rng.choices(
            [
                "cold_or_warm_run",
                "mid_split_acquire",
                "concurrent_overlap_cold_insert",
                "begin_inflight",
                "finish_inflight",
                "release_or_preempt",
                "select_and_evict",
                "stale_evict_probe",
            ],
            weights=[24, 12, 12, 10, 12, 16, 10, 4],
            k=1,
        )[0]

        if op == "cold_or_warm_run" and len(active_reqs) < 5:
            num_pages = rng.randint(1, 4)
            toks = tuple(tok for p in rng.choices(vocab_pages, k=num_pages) for tok in p)
            if rng.random() < 0.5:
                toks = toks + (99,)  # unaligned tail
            ns = rng.choice(namespaces)
            pool_d = pool_a if rng.random() < 0.85 else pool_b
            key = PrefixKeyV1(
                pool_identity_digest=pool_d,
                tokenizer_revision="sha256:" + "1" * 64,
                input_template_digest="9" * 64,
                namespace=ns,
                token_ids=toks,
            )
            snap = index.snapshot()
            match_res = index.match(key, snap)
            # Cross-namespace/pool verification: matched handles must belong to same scope
            for ext_id in match_res.matched_extent_ids:
                ext_snap = next(e for e in snap.extents if e.extent_id == ext_id)
                assert ext_snap.pool_identity_digest == pool_d
                assert ext_snap.opaque_namespace == key.opaque_namespace

            counts = compute_prefix_reuse_counts(len(toks), match_res.matched_tokens, page_size, is_generation=True)
            req_id = f"req-{req_seq}"
            req_seq += 1
            reusable_pages = counts.reused_tokens // page_size
            tbl = store.register_request(req_id)

            if reusable_pages > 0:
                ok, acq_handles, _, _, reason = index.acquire(
                    key,
                    req_id,
                    f"lease-{req_id}",
                    snap.index_version,
                    match_res.matched_extent_ids,
                    store,
                    reusable_pages=reusable_pages,
                )
                if not ok:
                    assert reason == "STALE_INDEX_VERSION"
                    store.release_request(req_id, ImmediateFence())
                    continue
                store.attach_cached_prefix_pages(tbl, acq_handles, toks[: counts.reused_tokens], f"lease-{req_id}")

            suffix_tokens = toks[counts.reused_tokens :]
            assert len(suffix_tokens) >= 1
            try:
                lease = store.begin_write(tbl, suffix_tokens)
            except ModelError as exc:
                assert exc.code == "RESOURCE_EXHAUSTED"
                store.release_request(req_id, ImmediateFence())
                continue
            for layer in range(layout.num_layers):
                k = torch.ones((1, layout.num_kv_heads, len(suffix_tokens), layout.head_dim))
                v = torch.ones((1, layout.num_kv_heads, len(suffix_tokens), layout.head_dim))
                lease.stage_layer(layer, k, v)
            store.commit_write(lease, ImmediateFence())
            active_reqs[req_id] = (key, tbl.pages)

            aligned_pages = len(toks) // page_size
            if aligned_pages >= 1:
                aligned_key = key.slice_prefix(aligned_pages * page_size)
                outcome = index.insert_prefix(aligned_key, tbl.pages[:aligned_pages], store)
                assert outcome.status in ("INSERTED", "ALREADY_INDEXED", "SKIPPED_CAPACITY")

        elif op == "mid_split_acquire" and len(active_reqs) < 5:
            # Look for any multi-page extent to force a mid-node split acquire
            snap = index.snapshot()
            multi = [e for e in snap.extents if len(e.handles) >= 2]
            if not multi:
                continue
            # Build a key matching a multi-page extent from root
            for req_key, _ in active_reqs.values():
                if len(req_key.token_ids) >= 2 * page_size:
                    m = index.match(req_key, snap)
                    if m.matched_tokens >= 2 * page_size:
                        req_id = f"split-{req_seq}"
                        req_seq += 1
                        split_pages = rng.randint(1, (m.matched_tokens // page_size) - 1)
                        ok, acq_handles, _, _, _ = index.acquire(
                            req_key,
                            req_id,
                            f"lease-{req_id}",
                            snap.index_version,
                            m.matched_extent_ids,
                            store,
                            reusable_pages=split_pages,
                        )
                        if ok:
                            assert len(acq_handles) == split_pages
                            tbl = store.register_request(req_id)
                            store.attach_cached_prefix_pages(
                                tbl, acq_handles, req_key.token_ids[: split_pages * page_size], f"lease-{req_id}"
                            )
                            active_reqs[req_id] = (req_key, tbl.pages)
                        break

        elif op == "concurrent_overlap_cold_insert" and len(active_reqs) < 5:
            toks = tuple(tok for p in vocab_pages[:3] for tok in p)
            key = PrefixKeyV1(
                pool_identity_digest=pool_a,
                tokenizer_revision="sha256:" + "1" * 64,
                input_template_digest="9" * 64,
                namespace="ns-alpha",
                token_ids=toks,
            )
            req_id = f"cold-{req_seq}"
            req_seq += 1
            tbl = store.register_request(req_id)
            try:
                lease = store.begin_write(tbl, toks)
            except ModelError as exc:
                assert exc.code == "RESOURCE_EXHAUSTED"
                store.release_request(req_id, ImmediateFence())
                continue
            for layer in range(layout.num_layers):
                lease.stage_layer(
                    layer,
                    torch.ones((1, layout.num_kv_heads, len(toks), layout.head_dim)),
                    torch.ones((1, layout.num_kv_heads, len(toks), layout.head_dim)),
                )
            store.commit_write(lease, ImmediateFence())
            outcome = index.insert_prefix(key, tbl.pages, store)
            assert outcome.status in ("INSERTED", "ALREADY_INDEXED", "SKIPPED_CAPACITY")
            active_reqs[req_id] = (key, tbl.pages)

        elif op == "begin_inflight" and active_reqs:
            rid = rng.choice(sorted(active_reqs))
            tbl = store.table_for(rid)
            if tbl.pages:
                tid = f"t-{ticket_seq}"
                ticket_seq += 1
                handles_sub = tbl.pages[: rng.randint(1, len(tbl.pages))]
                store.begin_inflight_access(handles_sub, tid, "read")
                inflight.append((tid, handles_sub))

        elif op == "finish_inflight" and inflight:
            idx = rng.randrange(len(inflight))
            tid, handles_sub = inflight.pop(idx)
            store.finish_inflight_access(handles_sub, tid, ImmediateFence())

        elif op == "release_or_preempt" and active_reqs:
            rid = rng.choice(sorted(active_reqs))
            tbl = store.table_for(rid)
            if store.has_unresolved_fences(tbl):
                # Cannot preempt while inflight access is active
                ok, _ = store.preempt_detach_and_reclaim(tbl)
                assert not ok
            else:
                active_reqs.pop(rid)
                if rng.random() < 0.5:
                    store.release_request(rid, ImmediateFence())
                else:
                    ok, _ = store.preempt_detach_and_reclaim(tbl)
                    assert ok
                    store.release_request(rid, ImmediateFence())

        elif op == "select_and_evict":
            snap = index.snapshot()
            intents = index.select_evictions(snap, required_pages=rng.randint(1, 3), reason="churn")
            if intents:
                stale_intents.append(intents[0])
            for intent in intents:
                # Verify selected intent had zero leases/inflight at snapshot time
                ext = next(e for e in snap.extents if e.extent_id == intent.extent_id)
                assert ext.ownership.request_lease_count == 0
                assert ext.ownership.inflight_reader_writer_count == 0
                res = index.evict_leaf(intent, store)
                if res.evicted:
                    assert res.stage_reached == 4
                    assert all(new == old + 1 for old, new in zip(res.old_epochs, res.new_epochs))
                    for h in intent.handles:
                        assert store.allocator.page_state(h.page_id) == "FREE"
                        with pytest.raises(ModelError, match="ABA rejected"):
                            store.allocator.validate_handle(h, expected_state="ALLOCATED")

        elif op == "stale_evict_probe" and stale_intents:
            stale = stale_intents.pop(0)
            res = index.evict_leaf(stale, store)
            if res.evicted:
                assert res.stage_reached == 4
            else:
                assert res.stage_reached == 1

    # Complete all inflight tickets, release all requests, evict all leaves -> 100% clean drain
    while inflight:
        tid, handles_sub = inflight.pop()
        store.finish_inflight_access(handles_sub, tid, ImmediateFence())
    for rid in list(active_reqs):
        active_reqs.pop(rid)
        store.release_request(rid, ImmediateFence())
    while index.cached_pages > 0:
        intents = index.select_evictions(index.snapshot(), required_pages=1, reason="drain")
        assert intents
        assert index.evict_leaf(intents[0], store).evicted
    _verify_invariants(store, index, pool_pages)
    assert store.allocator.free_pages == pool_pages
    assert index.cached_pages == 0
    store.close()


@pytest.mark.property
@pytest.mark.parametrize("recovery_mode", ["finish_forward", "quarantine_fail_stop"])
def test_radix_protocol_four_stage_eviction_fault_matrix(
    model_contract: Any,
    recovery_mode: str,
) -> None:
    page_size = 4
    layout = PagedKVLayoutSpec.for_model(
        model_contract.spec,
        device="cpu",
        page_size_tokens=page_size,
        num_pages=4,
    )
    store = PagedKVStore(layout, poison_free_slots=True)
    index = RadixPrefixIndex(page_size_tokens=page_size, max_pages=4, store=store)
    pool_d = _pool_digest("a")
    toks = (1, 2, 3, 4, 5, 6, 7, 8)
    key = PrefixKeyV1(
        pool_identity_digest=pool_d,
        tokenizer_revision="sha256:" + "1" * 64,
        input_template_digest="9" * 64,
        namespace="ns-fault",
        token_ids=toks,
    )
    tbl = store.register_request("r-fault")
    lease = store.begin_write(tbl, toks)
    for layer in range(layout.num_layers):
        lease.stage_layer(
            layer,
            torch.ones((1, layout.num_kv_heads, len(toks), layout.head_dim)),
            torch.ones((1, layout.num_kv_heads, len(toks), layout.head_dim)),
        )
    store.commit_write(lease, ImmediateFence())
    assert index.insert_prefix(key, tbl.pages, store).status == "INSERTED"
    store.release_request("r-fault", ImmediateFence())

    intent = index.select_evictions(index.snapshot(), required_pages=2, reason="fault-inject")[0]
    ver_before = index.index_version

    def _inject(stage: str) -> None:
        if stage == "before_clear_cache_owner":
            raise RuntimeError("injected Stage 3 fault")

    if recovery_mode == "finish_forward":
        res = index.evict_leaf(
            intent,
            store,
            fault_hook=_inject,
            recovery_mode="finish_forward",
        )
        assert res.evicted and res.stage_reached == 4
        assert res.recovered_via == "finish_forward"
        assert index.index_version == ver_before + 1
        assert index.cached_pages == 0
        assert store.allocator.free_pages == 4
        assert store.allocator.conservation_ok()
    else:
        with pytest.raises(RuntimeError, match="injected Stage 3 fault"):
            index.evict_leaf(
                intent,
                store,
                fault_hook=_inject,
                recovery_mode="quarantine_fail_stop",
            )
        # Stage 2 linearization point is irreversible: entry never resurrected
        assert index.index_version == ver_before + 1
        assert index.cached_pages == 0
        assert index.match(key, index.snapshot()).matched_tokens == 0
        assert store.allocator.unhealthy
        assert store.allocator.quarantined_pages == 2
        assert store.allocator.conservation_ok()
    store.close()
