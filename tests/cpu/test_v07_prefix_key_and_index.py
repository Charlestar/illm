"""CPU unit tests for V0.7 PrefixKeyV1, CachePoolIdentityV1, four-field ownership, and RadixPrefixIndex."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from illm.domain.errors import ErrorCode, IllmError
from illm.executor.fence import ImmediateFence
from illm.kv_cache import PagedKVLayoutSpec, PagedKVStore
from illm.model.loader import build_weight_manifest, resolve_model
from illm.model.spec import ModelError
from illm.prefix_cache import (
    CacheOwnershipV1,
    CachePoolIdentityV1,
    NoPrefixIndex,
    PrefixCacheConfigV1,
    PrefixKeyV1,
    RadixPrefixIndex,
    compute_prefix_reuse_counts,
    resolve_prefix_namespace,
    validate_four_field_ownership,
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
    )


def _hex(ch: str) -> str:
    return ch * 64


def _make_pool_identity(**overrides: Any) -> CachePoolIdentityV1:
    defaults: dict[str, Any] = {
        "software_numerical_contract_digest": _hex("a"),
        "model_spec_id": _hex("b"),
        "weights_digest": _hex("c"),
        "load_manifest_digest": _hex("d"),
        "runtime_dtype": "fp32",
        "kv_layout_id": "qwen2-paged-layer-major-v1",
        "kv_layout_digest": _hex("e"),
        "rope_position_config_digest": _hex("f"),
        "attention_backend_contract": "mixed_reference_v1",
        "adapter_identity": "none",
    }
    defaults.update(overrides)
    return CachePoolIdentityV1(**defaults)


def _make_key(
    tokens: tuple[int, ...],
    *,
    pool_digest: str | None = None,
    tokenizer_revision: str = "sha256:" + "1" * 64,
    input_template_digest: str | None = None,
    namespace: str = "tenant-a",
    namespace_salt: str = "salt-a",
) -> PrefixKeyV1:
    return PrefixKeyV1(
        pool_identity_digest=pool_digest or _make_pool_identity().digest,
        tokenizer_revision=tokenizer_revision,
        input_template_digest=input_template_digest or _hex("9"),
        namespace=namespace,
        token_ids=tokens,
        namespace_salt=namespace_salt,
    )


def _allocate_committed_pages(
    store: PagedKVStore,
    request_id: str,
    tokens: tuple[int, ...],
    *,
    fill_val: float = 1.0,
) -> tuple[Any, tuple[Any, ...]]:
    tbl = store.register_request(request_id)
    lease = store.begin_write(tbl, tokens)
    for layer in range(store.layout.num_layers):
        k = torch.full((1, store.layout.num_kv_heads, len(tokens), store.layout.head_dim), fill_val)
        v = torch.full((1, store.layout.num_kv_heads, len(tokens), store.layout.head_dim), fill_val * 2.0)
        lease.stage_layer(layer, k, v)
    store.commit_write(lease, ImmediateFence())
    return tbl, tbl.pages


def test_prefix_cache_is_torch_time_and_outer_layer_free() -> None:
    forbidden = {
        "torch",
        "time",
        "illm.cli",
        "illm.capture",
        "illm.observability",
        "illm.release",
        "illm.replay",
    }
    pkg_dir = ROOT / "src" / "illm" / "prefix_cache"
    for source in pkg_dir.glob("*.py"):
        tree = ast.parse(source.read_text(encoding="utf-8"))
        imports: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module)
        assert not any(
            any(name == item or name.startswith(item + ".") for item in forbidden)
            for name in imports
        ), f"forbidden import in {source}: {sorted(imports)}"

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, illm.prefix_cache; assert 'torch' not in sys.modules",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_cache_pool_identity_and_prefix_key_validation_and_isolation(model_contract: Any) -> None:
    base = _make_pool_identity()
    assert len(base.digest) == 64

    # Every identity field change changes pool digest
    mutations = [
        {"software_numerical_contract_digest": _hex("1")},
        {"model_spec_id": _hex("2")},
        {"weights_digest": _hex("3")},
        {"load_manifest_digest": _hex("4")},
        {"runtime_dtype": "bf16"},
        {"kv_layout_id": "other-layout-v1"},
        {"kv_layout_digest": _hex("5")},
        {"rope_position_config_digest": _hex("6")},
        {"attention_backend_contract": "other_backend"},
        {"adapter_identity": "lora:adapter-1"},
    ]
    for mut in mutations:
        other = _make_pool_identity(**mut)
        assert other.digest != base.digest

    # Invalid fields fail closed with IllmError
    with pytest.raises(IllmError) as exc_bad_hex:
        _make_pool_identity(weights_digest="short")
    assert exc_bad_hex.value.code in {ErrorCode.INVALID_ARGUMENT, ErrorCode.INVALID_MODEL_CONFIG}

    with pytest.raises(IllmError) as exc_bad_adapter:
        _make_pool_identity(adapter_identity="")
    assert exc_bad_adapter.value.code == ErrorCode.INVALID_ARGUMENT

    with pytest.raises(IllmError) as exc_bad_ns:
        resolve_prefix_namespace(None, require_explicit_namespace=True)
    assert exc_bad_ns.value.code == ErrorCode.INVALID_ARGUMENT
    assert resolve_prefix_namespace(None, require_explicit_namespace=False) == "engine-local-default"

    # Metadata redacts token_ids and raw namespace/salt
    k1 = _make_key((10, 11, 12, 13))
    meta = k1.to_metadata_dict()
    assert "token_ids" not in meta
    assert "namespace" not in meta
    assert "namespace_salt" not in meta
    assert meta["opaque_namespace"] == k1.opaque_namespace
    assert meta["opaque_namespace"].startswith("ns:")
    assert meta["token_count"] == 4

    # Cross-identity and cross-namespace isolation returns 0 hits
    layout = PagedKVLayoutSpec.for_model(model_contract.spec, device="cpu", page_size_tokens=4, num_pages=8)
    store = PagedKVStore(layout)
    index = RadixPrefixIndex(page_size_tokens=4, max_pages=8, store=store)
    _, handles = _allocate_committed_pages(store, "r1", (10, 11, 12, 13))
    outcome = index.insert_prefix(k1, handles, store)
    assert outcome.status == "INSERTED"

    snap = index.snapshot()
    assert index.match(k1, snap).matched_tokens == 4
    for bad_key in (
        _make_key((10, 11, 12, 13), pool_digest=_make_pool_identity(adapter_identity="lora:x").digest),
        _make_key((10, 11, 12, 13), tokenizer_revision="sha256:" + "2" * 64),
        _make_key((10, 11, 12, 13), input_template_digest=_hex("8")),
        _make_key((10, 11, 12, 13), namespace="tenant-b"),
        _make_key((10, 11, 12, 13), namespace="tenant-a", namespace_salt="salt-b"),
    ):
        assert index.match(bad_key, snap).matched_tokens == 0

    store.release_request("r1", ImmediateFence())
    for intent in index.select_evictions(index.snapshot(), required_pages=8, reason="cleanup"):
        res = index.evict_leaf(intent, store)
        assert res.evicted
    store.close()


def test_compute_prefix_reuse_counts_and_full_hit_forced_recompute_boundary() -> None:
    page_size = 4
    # Length 1 -> matched=0, reused=0, local=1
    c1 = compute_prefix_reuse_counts(1, 0, page_size, is_generation=True)
    assert (c1.reused_tokens, c1.forced_recompute_tokens, c1.locally_computed_tokens) == (0, 0, 1)

    # Length page_size - 1 -> partial page cannot match/reuse
    c3 = compute_prefix_reuse_counts(3, 3, page_size, is_generation=True)
    assert (c3.matched_aligned_tokens, c3.reused_tokens, c3.locally_computed_tokens) == (0, 0, 3)

    # Exact full-hit at 1 page -> forced recompute of last page so locally_computed == 4 >= 1
    c4 = compute_prefix_reuse_counts(4, 4, page_size, is_generation=True)
    assert (c4.matched_aligned_tokens, c4.reused_tokens, c4.forced_recompute_tokens, c4.locally_computed_tokens) == (
        4, 0, 4, 4
    )

    # Length page_size + 1 -> 1 full page reused, 1 tail token locally computed
    c5 = compute_prefix_reuse_counts(5, 4, page_size, is_generation=True)
    assert (c5.matched_aligned_tokens, c5.reused_tokens, c5.forced_recompute_tokens, c5.locally_computed_tokens) == (
        4, 4, 0, 1
    )

    # Exact full-hit at 2 pages -> 1 page reused, 1 page forced recompute
    c8 = compute_prefix_reuse_counts(8, 8, page_size, is_generation=True)
    assert (c8.matched_aligned_tokens, c8.reused_tokens, c8.forced_recompute_tokens, c8.locally_computed_tokens) == (
        8, 4, 4, 4
    )

    # Non-generation exact full-hit -> all 8 reused
    c8_nogen = compute_prefix_reuse_counts(8, 8, page_size, is_generation=False)
    assert (c8_nogen.reused_tokens, c8_nogen.forced_recompute_tokens, c8_nogen.locally_computed_tokens) == (8, 0, 0)


def test_four_field_ownership_and_no_prefix_index() -> None:
    own = CacheOwnershipV1(
        request_lease_count=0,
        inflight_reader_writer_count=0,
        cache_indexed=True,
        cache_owner="extent:ext-0001",
    )
    assert own.to_dict() == {
        "request_lease_count": 0,
        "inflight_reader_writer_count": 0,
        "cache_indexed": True,
        "cache_owner": "extent:ext-0001",
    }
    # cache_owner NEVER blocks its own eviction
    assert own.is_evictable_given_leaf("extent:ext-0001") == (True, "ELIGIBLE")
    assert CacheOwnershipV1(1, 0, True, "extent:ext-0001").is_evictable_given_leaf("extent:ext-0001") == (
        False, "INELIGIBLE_REQUEST_LEASE"
    )
    assert CacheOwnershipV1(0, 1, True, "extent:ext-0001").is_evictable_given_leaf("extent:ext-0001") == (
        False, "INELIGIBLE_INFLIGHT_ACCESS"
    )
    assert CacheOwnershipV1(0, 0, False, "extent:ext-0001").is_evictable_given_leaf("extent:ext-0001") == (
        False, "INELIGIBLE_NOT_INDEXED"
    )
    assert CacheOwnershipV1(0, 0, True, "extent:other").is_evictable_given_leaf("extent:ext-0001") == (
        False, "INELIGIBLE_OWNER_MISMATCH"
    )

    for bad_key in ("refcount", "cache_refcount"):
        with pytest.raises(IllmError) as exc:
            validate_four_field_ownership({
                "request_lease_count": 0,
                "inflight_reader_writer_count": 0,
                "cache_indexed": True,
                "cache_owner": "extent:ext-0001",
                bad_key: 1,
            })
        assert exc.value.code == ErrorCode.CAPTURE_CORRUPT

    nop = NoPrefixIndex(page_size_tokens=4)
    snap = nop.snapshot()
    key = _make_key((1, 2, 3, 4))
    assert nop.match(key, snap).matched_tokens == 0
    assert nop.select_evictions(snap, required_pages=2, reason="test") == ()
    PrefixCacheConfigV1(mode="none", eviction_policy="lru_leaf_v1", max_pages=None)


def test_radix_mid_node_split_acquire_concurrent_cold_insert_and_readonly_enforcement(
    model_contract: Any,
) -> None:
    layout = PagedKVLayoutSpec.for_model(model_contract.spec, device="cpu", page_size_tokens=4, num_pages=8)
    store = PagedKVStore(layout)
    index = RadixPrefixIndex(page_size_tokens=4, max_pages=4, store=store)

    # Producer inserts 2-page compressed node
    tokens_2p = (1, 2, 3, 4, 5, 6, 7, 8)
    k_2p = _make_key(tokens_2p)
    _, h_2p = _allocate_committed_pages(store, "prod", tokens_2p)
    ins1 = index.insert_prefix(k_2p, h_2p, store)
    assert ins1.status == "INSERTED"
    assert ins1.inserted_pages == 2
    assert index.cached_pages == 2

    # Published pages are strictly read-only even for original producer
    with pytest.raises(ModelError, match="not writable"):
        store.allocator.validate_handle(
            h_2p[0], expected_state="ALLOCATED", expected_request_id="prod", require_writable=True
        )
    with pytest.raises(ModelError, match="not writable"):
        store.allocator.stage_slot(
            h_2p[0],
            0,
            0,
            torch.zeros((layout.num_kv_heads, layout.head_dim)),
            torch.zeros((layout.num_kv_heads, layout.head_dim)),
            expected_request_id="prod",
        )

    # Pure match does not mutate index_version or lru_seq
    snap1 = index.snapshot()
    match_full = index.match(k_2p, snap1)
    assert match_full.matched_tokens == 8
    assert len(match_full.matched_extent_ids) == 1
    assert index.index_version == snap1.index_version

    # Release producer lease so both pages start unleased; then req-fullhit acquires reusable_pages=1
    # which MUST split the 2-page node into 1-page leased prefix + 1-page unleased evictable leaf!
    store.release_request("prod", ImmediateFence())
    snap2 = index.snapshot()
    ok, acquired_handles, acquired_extents, ver_after, reason = index.acquire(
        k_2p,
        "req-fullhit",
        "lease-fh",
        snap2.index_version,
        match_full.matched_extent_ids,
        store,
        reusable_pages=1,
    )
    assert ok and reason == "ACQUIRED"
    assert len(acquired_handles) == 1
    assert acquired_handles[0] == h_2p[0]
    assert len(acquired_extents) == 1
    assert ver_after == snap2.index_version + 1

    tbl_fh = store.register_request("req-fullhit")
    store.attach_cached_prefix_pages(tbl_fh, acquired_handles, tokens_2p[:4], "lease-fh")
    assert tbl_fh.shared_prefix_pages == 1
    assert tbl_fh.valid_tokens == 4

    # Suffix page h_2p[1] is unleased leaf and eligible for eviction while h_2p[0] is protected!
    snap3 = index.snapshot()
    evictions = index.select_evictions(snap3, required_pages=2, reason="pressure")
    assert len(evictions) == 1
    assert evictions[0].handles == (h_2p[1],)

    # Concurrent overlapping cold insert of 3 pages (first 2 pages already indexed):
    # only 1 suffix page is inserted and charged against max_pages=4 (2 + 1 = 3 <= 4).
    tokens_3p = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
    k_3p = _make_key(tokens_3p)
    _, h_3p_cold = _allocate_committed_pages(store, "cold-3p", tokens_3p)
    ins_overlap = index.insert_prefix(k_3p, h_3p_cold, store)
    assert ins_overlap.status == "INSERTED"
    assert ins_overlap.already_indexed_pages == 2
    assert ins_overlap.inserted_pages == 1
    assert ins_overlap.handles == (h_3p_cold[2],)
    assert index.cached_pages == 3
    # Cold private pages [:2] were NOT touched by insert_prefix
    assert store.allocator.ownership_snapshot(h_3p_cold[0].page_id).cache_owner is None
    assert store.allocator.ownership_snapshot(h_3p_cold[1].page_id).cache_owner is None

    # Idempotent re-insert returns ALREADY_INDEXED
    ins_idem = index.insert_prefix(k_2p, h_2p, store)
    assert ins_idem.status == "ALREADY_INDEXED"
    assert ins_idem.already_indexed_pages == 2

    # Capacity skip does not mutate index or pages
    _, h_2p_new = _allocate_committed_pages(store, "cap-skip", (21, 22, 23, 24, 25, 26, 27, 28))
    ins_cap = index.insert_prefix(_make_key((21, 22, 23, 24, 25, 26, 27, 28)), h_2p_new, store)
    assert ins_cap.status == "SKIPPED_CAPACITY"
    assert index.cached_pages == 3

    store.release_request("cold-3p", ImmediateFence())
    store.release_request("req-fullhit", ImmediateFence())
    store.release_request("cap-skip", ImmediateFence())
    # Only private pages freed; 3 cached pages still retained by cache_owner
    assert store.allocator.allocated_pages == 3
    while index.cached_pages > 0:
        intents = index.select_evictions(index.snapshot(), required_pages=1, reason="drain")
        assert intents
        assert index.evict_leaf(intents[0], store).evicted
    assert store.allocator.free_pages == 8
    assert store.allocator.conservation_ok()
    store.close()


def test_eviction_four_stages_inflight_block_and_fault_recovery(model_contract: Any) -> None:
    layout = PagedKVLayoutSpec.for_model(model_contract.spec, device="cpu", page_size_tokens=4, num_pages=4)

    # 1. In-flight access fence enforcement & Stage 1 eviction blocking
    store = PagedKVStore(layout, poison_free_slots=True)
    index = RadixPrefixIndex(page_size_tokens=4, max_pages=4, store=store)
    key = _make_key((1, 2, 3, 4))
    _, handles = _allocate_committed_pages(store, "r0", (1, 2, 3, 4))
    assert index.insert_prefix(key, handles, store).status == "INSERTED"
    store.release_request("r0", ImmediateFence())

    fence = _ControllableFence(complete=False)
    store.begin_inflight_access(handles, "t-read", "read")
    with pytest.raises(ModelError, match="fence is not complete"):
        store.finish_inflight_access(handles, "t-read", fence)

    # Even if an old EvictionIntentV1 was selected before begin_inflight_access, Stage 1 aborts!
    intent_evict = index.select_evictions(index.snapshot(), required_pages=1, reason="race")
    assert intent_evict == ()
    # Fabricate stale/pre-selected intent at current index_version
    from illm.prefix_cache import EvictionIntentV1

    preselected = EvictionIntentV1(
        extent_id="ext-0001",
        opaque_path_id="path-0001",
        expected_index_version=index.index_version,
        expected_cache_owner="extent:ext-0001",
        handles=handles,
        lru_seq=1,
        reason="race",
    )
    aborted = index.evict_leaf(preselected, store)
    assert not aborted.evicted and aborted.stage_reached == 1 and aborted.reason == "INELIGIBLE_INFLIGHT_ACCESS"

    fence.set_complete(succeeded=True)
    store.finish_inflight_access(handles, "t-read", fence)

    # 2. Fault after Stage 2 (before clear cache_owner) with finish_forward
    def _boom_stage3(stage: str) -> None:
        if stage == "before_clear_cache_owner":
            raise RuntimeError("injected owner-clear error")

    ver_before = index.index_version
    res_ff = index.evict_leaf(
        index.select_evictions(index.snapshot(), required_pages=1, reason="ff")[0],
        store,
        fault_hook=_boom_stage3,
        recovery_mode="finish_forward",
    )
    assert res_ff.evicted and res_ff.stage_reached == 4 and res_ff.recovered_via == "finish_forward"
    assert res_ff.old_epochs == (0,) and res_ff.new_epochs == (1,)
    assert index.index_version == ver_before + 1
    assert index.cached_pages == 0
    assert store.allocator.free_pages == 4
    store.close()

    # 3. Fault in insert_prefix after_install_owner rolls back cache_owner cleanly
    store2 = PagedKVStore(layout)
    index2 = RadixPrefixIndex(page_size_tokens=4, max_pages=4, store=store2)
    _, h2 = _allocate_committed_pages(store2, "r-ins-fault", (5, 6, 7, 8))

    def _boom_insert(stage: str) -> None:
        if stage == "after_install_owner":
            raise RuntimeError("injected install-owner fault")

    with pytest.raises(RuntimeError, match="injected install-owner fault"):
        index2.insert_prefix(_make_key((5, 6, 7, 8)), h2, store2, fault_hook=_boom_insert)
    own_after_rb = store2.allocator.ownership_snapshot(h2[0].page_id)
    assert own_after_rb.cache_owner is None and not own_after_rb.cache_indexed
    # Original producer still owns writable page and can release cleanly
    store2.release_request("r-ins-fault", ImmediateFence())
    assert store2.allocator.free_pages == 4

    # 4. Fault in Stage 3 with quarantine_fail_stop: index entry NOT resurrected, pages quarantined
    _, h3 = _allocate_committed_pages(store2, "r-q", (9, 10, 11, 12))
    assert index2.insert_prefix(_make_key((9, 10, 11, 12)), h3, store2).status == "INSERTED"
    store2.release_request("r-q", ImmediateFence())
    intent_q = index2.select_evictions(index2.snapshot(), required_pages=1, reason="q")[0]
    ver_q = index2.index_version
    with pytest.raises(RuntimeError, match="injected owner-clear error"):
        index2.evict_leaf(intent_q, store2, fault_hook=_boom_stage3, recovery_mode="quarantine_fail_stop")
    assert index2.index_version == ver_q + 1
    assert index2.cached_pages == 0
    assert store2.allocator.unhealthy
    assert store2.allocator.quarantined_pages == 1
    assert store2.allocator.conservation_ok()
    with pytest.raises(ModelError):
        store2.allocator.validate_handle(h3[0], expected_state="ALLOCATED")
    store2.close()
