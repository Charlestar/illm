"""Model-backed V0.6 AttentionPlanV2 ABI, padding poison, GQA differential, and ragged property tests."""

from __future__ import annotations

import json
import math
import random
from collections.abc import Generator
from pathlib import Path
from typing import Literal

import pytest
import torch

from illm.executor.batch import BatchedEagerExecutor
from illm.executor.fence import ImmediateFence
from illm.kv_cache import KVLayoutSpec, PagedKVLayoutSpec, PagedKVStore, PagedWriteSlot
from illm.kv_cache.contiguous import ContiguousSlotPool
from illm.model import LoadedModel, load_model
from illm.model.incremental import IncrementalDecoder
from illm.model.paged_attention import (
    AttentionCapabilitiesV1,
    AttentionPlanV1,
    AttentionPlanV2,
    SUPPORTED_ATTENTION_BACKENDS,
    build_attention_plan_v1,
    build_attention_plan_v2,
)
from illm.model.spec import ModelError
from illm.scheduler.continuous import ChunkRangeSpec


ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN_PREFIX_TERMS = ("prefix_hit", "prefix_index", "cache_owner", "eviction")


@pytest.fixture(scope="module", autouse=True)
def _single_torch_thread() -> Generator[None, None, None]:
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


@pytest.fixture(scope="module")
def loaded_tiny() -> LoadedModel:
    return load_model(project_root=ROOT)


def _commit_prefix(
    store: PagedKVStore,
    decoder: IncrementalDecoder,
    request_id: str,
    tokens: tuple[int, ...],
    *,
    page_size: int,
) -> None:
    tbl = store.register_request(request_id)
    lease = store.begin_write(tbl, tokens)
    plan = build_attention_plan_v1((lease,), is_prefill=True, page_size_tokens=page_size, attention_mask=None)
    decoder.forward_paged(torch.tensor([tokens], dtype=torch.int64), lease, plan)
    lease.commit(ImmediateFence())


def test_attention_capabilities_and_plan_v2_abi_invariants(loaded_tiny: LoadedModel) -> None:
    assert SUPPORTED_ATTENTION_BACKENDS == ("mixed_reference_v1",)
    caps = AttentionCapabilitiesV1()
    assert caps.supports_mixed is True
    assert caps.to_dict()["backend"] == "mixed_reference_v1"
    with pytest.raises(ModelError):
        AttentionCapabilitiesV1(backend="flash_v99")

    page_size = 4
    layout = PagedKVLayoutSpec.for_model(loaded_tiny.spec, device="cpu", page_size_tokens=page_size, num_pages=6)
    store = PagedKVStore(layout, poison_free_slots=True)
    decoder = IncrementalDecoder(loaded_tiny.reference, layout)
    try:
        _commit_prefix(store, decoder, "dec-1", (1, 10, 20, 30), page_size=page_size)
        _commit_prefix(store, decoder, "pre-mid", (1, 11, 12), page_size=page_size)

        t_dec = store.table_for("dec-1")
        t_pre = store.table_for("pre-mid")
        t_new = store.register_request("pre-new")

        l_dec = store.begin_write(t_dec, (40,))
        l_pre = store.begin_write(t_pre, (13, 14, 15))
        l_new = store.begin_write(t_new, (1, 21))

        specs = (
            ChunkRangeSpec("dec-1", "decode", 4, 1, 5, 5, is_final_chunk=True),
            ChunkRangeSpec("pre-mid", "prefill", 3, 3, 6, 8, is_final_chunk=False),
            ChunkRangeSpec("pre-new", "prefill", 0, 2, 2, 6, is_final_chunk=False),
        )
        plan = build_attention_plan_v2((l_dec, l_pre, l_new), specs, padded_query_tokens=9)
        plan.validate_against(store, (l_dec, l_pre, l_new))

        assert plan.schema_version == 2
        assert plan.num_rows == 3
        assert plan.row_types == ("decode", "prefill", "prefill")
        assert plan.query_lengths == (1, 3, 2)
        assert plan.context_lengths == (4, 3, 0)
        assert plan.sequence_lengths == (5, 6, 2)
        assert plan.query_indptr == (0, 1, 4, 6)
        assert plan.total_valid_query_tokens == 6
        assert plan.padded_query_tokens == 9
        assert plan.positions == (4, 3, 4, 5, 0, 1)
        assert plan.valid_token_mask == (True,) * 6 + (False,) * 3

        meta = plan.to_metadata_dict()
        serialized = json.dumps(meta, sort_keys=True).lower()
        for term in (*FORBIDDEN_PREFIX_TERMS, "k_cache", "v_cache"):
            assert term not in serialized
        assert len(plan.digest) == 64

        # Reject invalid ABI mutations
        with pytest.raises(ModelError):
            AttentionPlanV2(
                schema_version=2,
                backend="mixed_reference_v1",
                num_rows=1,
                row_types=("decode",),
                request_ids=("dec-1",),
                query_lengths=(2,),  # decode requires query_length == 1
                context_lengths=(4,),
                sequence_lengths=(6,),
                query_indptr=(0, 2),
                total_valid_query_tokens=2,
                padded_query_tokens=2,
                positions=(4, 5),
                valid_token_mask=(True, True),
                page_size_tokens=page_size,
                block_tables=(t_dec.pages,),
                expected_table_versions=(l_dec.expected_table_version,),
                expected_request_generations=(0,),
                write_positions=(l_dec.write_positions + (5,),),
                write_slots=(l_dec.write_slots + (PagedWriteSlot(5, t_dec.pages[1], 1),),),
            )

        # Duplicate physical write slot across rows must fail
        dup_slot = PagedWriteSlot(0, l_dec.write_slots[0].handle, l_dec.write_slots[0].slot_in_page)
        with pytest.raises(ModelError, match="duplicate physical write slot"):
            AttentionPlanV2(
                schema_version=2,
                backend="mixed_reference_v1",
                num_rows=2,
                row_types=("decode", "prefill"),
                request_ids=("dec-1", "r2"),
                query_lengths=(1, 1),
                context_lengths=(4, 0),
                sequence_lengths=(5, 1),
                query_indptr=(0, 1, 2),
                total_valid_query_tokens=2,
                padded_query_tokens=2,
                positions=(4, 0),
                valid_token_mask=(True, True),
                page_size_tokens=page_size,
                block_tables=(t_dec.pages, (l_dec.write_slots[0].handle,)),
                expected_table_versions=(l_dec.expected_table_version, 0),
                expected_request_generations=(0, 0),
                write_positions=((4,), (0,)),
                write_slots=(l_dec.write_slots, (dup_slot,)),
            )

        fence = ImmediateFence()
        for lease in (l_dec, l_pre, l_new):
            lease.abort(fence)
        for rid in ("dec-1", "pre-mid", "pre-new"):
            store.release_request(rid, fence)
    finally:
        store.close()


def test_attention_plan_v2_stale_version_and_executor_rollback(loaded_tiny: LoadedModel) -> None:
    page_size = 4
    layout = PagedKVLayoutSpec.for_model(loaded_tiny.spec, device="cpu", page_size_tokens=page_size, num_pages=6)
    store = PagedKVStore(layout, poison_free_slots=True)
    decoder = IncrementalDecoder(loaded_tiny.reference, layout)
    executor = BatchedEagerExecutor(loaded_tiny, store, decoder)
    try:
        _commit_prefix(store, decoder, "r-stale", (1, 10, 20), page_size=page_size)
        tbl = store.table_for("r-stale")
        stale_ver = tbl.table_version

        # Mutate table version so stale_ver becomes outdated
        l_bump = store.begin_write(tbl, (30, 40))  # crosses page boundary -> increments table_version
        l_bump.abort(ImmediateFence())
        # Commit two tokens on a new page boundary to permanently bump table_version
        l_grow = store.begin_write(tbl, (30, 40))
        for layer in range(layout.num_layers):
            k = torch.zeros((1, layout.num_kv_heads, 2, layout.head_dim))
            v = torch.zeros((1, layout.num_kv_heads, 2, layout.head_dim))
            l_grow.stage_layer(layer, k, v)
        l_grow.commit(ImmediateFence())
        assert tbl.table_version > stale_ver

        # 1. BatchedEagerExecutor.prepare_mixed_group fails closed BEFORE begin_write when expected_table_version is stale
        bad_spec = ChunkRangeSpec(
            "r-stale",
            "decode",
            5,
            1,
            6,
            6,
            is_final_chunk=True,
            expected_table_version=stale_ver,
        )
        with pytest.raises(ModelError, match="stale PageTable version"):
            executor.prepare_mixed_group(
                group_id="g-stale",
                chunk_specs=(bad_spec,),
                token_slices=((50,),),
                snapshot_version=1,
            )
        assert store.active_leases == 0

        # 2. Stale AttentionPlanV2 version/epoch fails in forward_paged_mixed BEFORE writing KV
        valid_spec = ChunkRangeSpec(
            "r-stale",
            "decode",
            5,
            1,
            6,
            6,
            is_final_chunk=True,
            expected_table_version=tbl.table_version,
        )
        lease = store.begin_write(tbl, (50,), expected_table_version=tbl.table_version)
        bad_plan = AttentionPlanV2(
            schema_version=2,
            backend="mixed_reference_v1",
            num_rows=1,
            row_types=("decode",),
            request_ids=("r-stale",),
            query_lengths=(1,),
            context_lengths=(5,),
            sequence_lengths=(6,),
            query_indptr=(0, 1),
            total_valid_query_tokens=1,
            padded_query_tokens=1,
            positions=(5,),
            valid_token_mask=(True,),
            page_size_tokens=page_size,
            block_tables=(tbl.pages,),
            expected_table_versions=(max(0, lease.expected_table_version - 1),),
            expected_request_generations=(0,),
            write_positions=(lease.write_positions,),
            write_slots=(lease.write_slots,),
        )
        with pytest.raises(ModelError, match="expected_table_version mismatch"):
            decoder.forward_paged_mixed(torch.tensor([[50]], dtype=torch.int64), bad_plan, (lease,))
        lease.abort(ImmediateFence())

        # 3. rollback_prepared aborts staged lease and preserves previous valid_tokens
        prep = executor.prepare_mixed_group(
            group_id="g-rb",
            chunk_specs=(valid_spec,),
            token_slices=((50,),),
            snapshot_version=2,
        )
        assert store.active_leases == 1
        executor.rollback_prepared(prep)
        assert store.active_leases == 0
        assert tbl.valid_tokens == 5
        assert executor.active_group_for("r-stale") is None

        store.release_request("r-stale", ImmediateFence())
    finally:
        executor.close()


def test_padding_poison_immunity_and_no_padding_kv_writes(loaded_tiny: LoadedModel) -> None:
    page_size = 4
    layout = PagedKVLayoutSpec.for_model(loaded_tiny.spec, device="cpu", page_size_tokens=page_size, num_pages=6)
    store_clean = PagedKVStore(layout, poison_free_slots=True)
    store_pad = PagedKVStore(layout, poison_free_slots=True)
    dec_clean = IncrementalDecoder(loaded_tiny.reference, layout)
    dec_pad = IncrementalDecoder(loaded_tiny.reference, layout)
    ex_clean = BatchedEagerExecutor(loaded_tiny, store_clean, dec_clean)
    ex_pad = BatchedEagerExecutor(loaded_tiny, store_pad, dec_pad)
    try:
        for store, dec in ((store_clean, dec_clean), (store_pad, dec_pad)):
            _commit_prefix(store, dec, "dec-a", (1, 10, 20, 30, 40), page_size=page_size)
            _commit_prefix(store, dec, "pre-b", (1, 50, 60), page_size=page_size)
            store.register_request("pre-c")

        def make_specs(store: PagedKVStore) -> tuple[ChunkRangeSpec, ...]:
            return (
                ChunkRangeSpec("dec-a", "decode", 5, 1, 6, 6, is_final_chunk=True, expected_table_version=store.table_for("dec-a").table_version),
                ChunkRangeSpec("pre-b", "prefill", 3, 3, 6, 8, is_final_chunk=False, expected_table_version=store.table_for("pre-b").table_version),
                ChunkRangeSpec("pre-c", "prefill", 0, 2, 2, 5, is_final_chunk=False, expected_table_version=store.table_for("pre-c").table_version),
            )

        slices = ((70,), (61, 62, 63), (1, 80))
        g_clean = ex_clean.prepare_mixed_group(
            group_id="g-clean", chunk_specs=make_specs(store_clean), token_slices=slices, snapshot_version=1, padding_tokens=0
        )
        g_pad = ex_pad.prepare_mixed_group(
            group_id="g-pad", chunk_specs=make_specs(store_pad), token_slices=slices, snapshot_version=1, padding_tokens=5
        )
        # Poison padding token positions with out-of-vocab negative/huge indices!
        assert g_pad.attention_plan_v2 is not None
        valid_n = g_pad.attention_plan_v2.total_valid_query_tokens
        g_pad.input_ids[:, valid_n:] = torch.tensor([[-999, 999999, -1, 123456, 77777]], dtype=torch.int64)

        ex_clean.launch_group(g_clean)
        ex_pad.launch_group(g_pad)
        logits_clean = ex_clean.resolve_group(g_clean)
        logits_pad = ex_pad.resolve_group(g_pad)

        for r in range(3):
            torch.testing.assert_close(
                torch.tensor(logits_pad[r]),
                torch.tensor(logits_clean[r]),
                rtol=0.0,
                atol=0.0,
            )

        for r in range(3):
            assert ex_clean.commit_row(g_clean, r) == ex_pad.commit_row(g_pad, r)
        ex_clean.finish_group(g_clean)
        ex_pad.finish_group(g_pad)

        # Verify KV tensors and valid_tokens are identical and zero padding touched KV
        fence = ImmediateFence()
        for rid in ("dec-a", "pre-b", "pre-c"):
            tc = store_clean.table_for(rid)
            tp = store_pad.table_for(rid)
            assert tc.valid_tokens == tp.valid_tokens
            assert tc.committed_token_ids == tp.committed_token_ids
            k_c, v_c = store_clean.allocator._require_open()
            k_p, v_p = store_pad.allocator._require_open()
            for hc, hp in zip(tc.pages, tp.pages):
                torch.testing.assert_close(k_p[hp.page_id], k_c[hc.page_id], rtol=0.0, atol=0.0, equal_nan=True)
                torch.testing.assert_close(v_p[hp.page_id], v_c[hc.page_id], rtol=0.0, atol=0.0, equal_nan=True)
            store_clean.release_request(rid, fence)
            store_pad.release_request(rid, fence)
    finally:
        ex_clean.close()
        ex_pad.close()


def test_mixed_gqa_page_boundary_differential_vs_separate_forward_paged(loaded_tiny: LoadedModel) -> None:
    """Compare mixed ragged AttentionPlanV2 (decode + chunked prefill + chunked recompute) vs contiguous oracle."""
    assert loaded_tiny.spec.num_attention_heads == 4 and loaded_tiny.spec.num_kv_heads == 2  # GQA 2x
    page_size = 4
    paged_layout = PagedKVLayoutSpec.for_model(loaded_tiny.spec, device="cpu", page_size_tokens=page_size, num_pages=12)
    contig_layout = KVLayoutSpec.for_model(loaded_tiny.spec, device="cpu", capacity=32)

    store = PagedKVStore(paged_layout, poison_free_slots=True)
    paged_dec = IncrementalDecoder(loaded_tiny.reference, paged_layout)
    executor = BatchedEagerExecutor(loaded_tiny, store, paged_dec)

    oracle_pools: dict[str, tuple[ContiguousSlotPool, IncrementalDecoder, int]] = {}
    try:
        # Force non-contiguous page allocation & epoch bump before building mixed batch
        t_tmp = store.register_request("tmp-bump")
        l_tmp = store.begin_write(t_tmp, (1, 2, 3, 4))
        paged_dec.forward_paged(
            torch.tensor([[1, 2, 3, 4]], dtype=torch.int64),
            l_tmp,
            build_attention_plan_v1((l_tmp,), is_prefill=True, page_size_tokens=page_size, attention_mask=None),
        )
        l_tmp.commit(ImmediateFence())

        prompts: dict[str, tuple[int, ...]] = {
            "d-cross": (1, 10, 20, 30, 40, 50),  # decode at pos 5 -> crosses page boundary from 4 -> 6
            "p-mid": (1, 11, 12, 13, 14, 15, 16, 17, 18, 19),  # prefill chunk [3, 9) crosses page 1 & page 2
            "r-chunk": (1, 21, 22, 23, 24, 25, 26, 27),  # recompute chunk [4, 8) starting on exact page boundary
            "p-start": (1, 31, 32, 33, 34),  # fresh prefill [0, 5)
        }

        # Populate reference contiguous oracles for every request
        oracle_logits: dict[str, tuple[float, ...]] = {}
        for rid, full_toks in prompts.items():
            cp = ContiguousSlotPool(contig_layout, max_slots=1)
            cd = IncrementalDecoder(loaded_tiny.reference, contig_layout)
            slot = cp.acquire(rid)
            lease = slot.store.begin_append(full_toks)
            out = cd.forward(torch.tensor([full_toks], dtype=torch.int64), lease)
            lease.commit(ImmediateFence())
            oracle_logits[rid] = tuple(float(v) for v in out[0, -1].detach().float().cpu().tolist())
            oracle_pools[rid] = (cp, cd, slot.slot_id)

        # Stage initial prefixes in PagedKVStore for d-cross (5 tokens), p-mid (3 tokens), r-chunk (4 tokens)
        _commit_prefix(store, paged_dec, "d-cross", prompts["d-cross"][:5], page_size=page_size)
        # Release tmp-bump now so its epoch-1 page sits behind d-cross and gets reused!
        store.release_request("tmp-bump", ImmediateFence())
        _commit_prefix(store, paged_dec, "p-mid", prompts["p-mid"][:3], page_size=page_size)
        _commit_prefix(store, paged_dec, "r-chunk", prompts["r-chunk"][:4], page_size=page_size)
        store.register_request("p-start")

        # Step 1: mixed batch containing decode, prefill middle chunk, recompute chunk, and fresh prefill
        specs_1 = (
            ChunkRangeSpec("d-cross", "decode", 5, 1, 6, 6, is_final_chunk=True, expected_table_version=store.table_for("d-cross").table_version),
            ChunkRangeSpec("p-mid", "prefill", 3, 6, 9, 10, is_final_chunk=False, expected_table_version=store.table_for("p-mid").table_version),
            ChunkRangeSpec("r-chunk", "recompute", 4, 4, 8, 8, is_final_chunk=True, is_recompute=True, expected_table_version=store.table_for("r-chunk").table_version),
            ChunkRangeSpec("p-start", "prefill", 0, 5, 5, 5, is_final_chunk=True, expected_table_version=store.table_for("p-start").table_version),
        )
        slices_1 = (
            prompts["d-cross"][5:6],
            prompts["p-mid"][3:9],
            prompts["r-chunk"][4:8],
            prompts["p-start"][0:5],
        )
        g1 = executor.prepare_mixed_group(
            group_id="mixed-step-1",
            chunk_specs=specs_1,
            token_slices=slices_1,
            snapshot_version=1,
            padding_tokens=2,
        )
        executor.launch_group(g1)
        got_1 = executor.resolve_group(g1)
        for idx, rid in enumerate(("d-cross", "r-chunk", "p-start")):
            row_idx = 0 if idx == 0 else (2 if idx == 1 else 3)
            torch.testing.assert_close(
                torch.tensor(got_1[row_idx]),
                torch.tensor(oracle_logits[rid]),
                rtol=1e-4,
                atol=1e-5,
            )
        for r in range(4):
            executor.commit_row(g1, r)
        executor.finish_group(g1)

        # Step 2: finalize p-mid [9, 10) alongside decode of p-start [5, 6)
        # Advance p-start oracle by 1 token first
        cp_start, cd_start, _ = oracle_pools["p-start"]
        s_start = cp_start.slot_for("p-start")
        l_start = s_start.store.begin_append((44,))
        out_start_next = cd_start.forward(torch.tensor([[44]], dtype=torch.int64), l_start)
        l_start.commit(ImmediateFence())
        oracle_start_next = tuple(float(v) for v in out_start_next[0, -1].detach().float().cpu().tolist())

        specs_2 = (
            ChunkRangeSpec("p-start", "decode", 5, 1, 6, 6, is_final_chunk=True, expected_table_version=store.table_for("p-start").table_version),
            ChunkRangeSpec("p-mid", "prefill", 9, 1, 10, 10, is_final_chunk=True, expected_table_version=store.table_for("p-mid").table_version),
        )
        g2 = executor.prepare_mixed_group(
            group_id="mixed-step-2",
            chunk_specs=specs_2,
            token_slices=((44,), prompts["p-mid"][9:10]),
            snapshot_version=2,
        )
        executor.launch_group(g2)
        got_2 = executor.resolve_group(g2)
        torch.testing.assert_close(torch.tensor(got_2[0]), torch.tensor(oracle_start_next), rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(torch.tensor(got_2[1]), torch.tensor(oracle_logits["p-mid"]), rtol=1e-4, atol=1e-5)
        executor.commit_row(g2, 0)
        executor.commit_row(g2, 1)
        executor.finish_group(g2)

        for rid in prompts:
            store.release_request(rid, ImmediateFence())
        assert store.allocator.free_pages == 12
    finally:
        for cp, _, slot_id in oracle_pools.values():
            cp.release(slot_id)
            cp.close()
        executor.close()


@pytest.mark.property
def test_ragged_attention_plan_v2_property_1000_plans(loaded_tiny: LoadedModel) -> None:
    rng = random.Random(20260601)
    fence = ImmediateFence()
    total_plans = 0

    for page_size in (2, 4, 8):
        layout = PagedKVLayoutSpec.for_model(loaded_tiny.spec, device="cpu", page_size_tokens=page_size, num_pages=64)
        store = PagedKVStore(layout, poison_free_slots=True)
        try:
            for _ in range(340):
                num_rows = rng.randint(1, 5)
                leases = []
                specs = []
                row_toks: list[tuple[int, ...]] = []
                for r in range(num_rows):
                    rid = f"prop-{total_plans}-r{r}"
                    tbl = store.register_request(rid)
                    row_types: tuple[Literal["decode", "prefill", "recompute"], ...] = ("decode", "prefill", "recompute")
                    row_type = rng.choice(row_types)
                    if row_type == "decode":
                        ctx_len = rng.randint(1, 12)
                        init_lease = store.begin_write(tbl, tuple(1 + ((i * 7) % 200) for i in range(ctx_len)))
                        for layer in range(layout.num_layers):
                            init_lease.stage_layer(
                                layer,
                                torch.zeros((1, layout.num_kv_heads, ctx_len, layout.head_dim)),
                                torch.zeros((1, layout.num_kv_heads, ctx_len, layout.head_dim)),
                            )
                        init_lease.commit(fence)
                        q_len = 1
                        spec = ChunkRangeSpec(
                            rid,
                            "decode",
                            ctx_len,
                            1,
                            ctx_len + 1,
                            ctx_len + 1,
                            is_final_chunk=True,
                            expected_table_version=tbl.table_version,
                        )
                    else:
                        ctx_len = rng.choice((0, rng.randint(1, 10)))
                        if ctx_len > 0:
                            init_lease = store.begin_write(tbl, tuple(1 + ((i * 5) % 200) for i in range(ctx_len)))
                            for layer in range(layout.num_layers):
                                init_lease.stage_layer(
                                    layer,
                                    torch.zeros((1, layout.num_kv_heads, ctx_len, layout.head_dim)),
                                    torch.zeros((1, layout.num_kv_heads, ctx_len, layout.head_dim)),
                                )
                            init_lease.commit(fence)
                        q_len = rng.randint(1, 6)
                        total_toks = ctx_len + q_len + rng.choice((0, 3))
                        spec = ChunkRangeSpec(
                            rid,
                            row_type,
                            ctx_len,
                            q_len,
                            ctx_len + q_len,
                            total_toks,
                            is_final_chunk=(ctx_len + q_len == total_toks),
                            is_recompute=(row_type == "recompute"),
                            expected_table_version=tbl.table_version,
                        )
                    q_slice = tuple(1 + ((i * 11) % 200) for i in range(q_len))
                    lease = store.begin_write(tbl, q_slice, expected_table_version=tbl.table_version)
                    leases.append(lease)
                    specs.append(spec)
                    row_toks.append(q_slice)

                padding = rng.choice((0, 1, 3))
                total_valid = sum(s.query_len for s in specs)
                plan = build_attention_plan_v2(
                    leases,
                    specs,
                    page_size_tokens=page_size,
                    padded_query_tokens=total_valid + padding,
                )
                plan.validate_against(store, leases)
                assert plan.total_valid_query_tokens == total_valid
                assert plan.padded_query_tokens == total_valid + padding
                assert plan.query_indptr[-1] == total_valid
                assert len(plan.positions) == total_valid
                assert sum(1 for flag in plan.valid_token_mask if flag) == total_valid
                assert plan.digest == build_attention_plan_v2(
                    leases, specs, page_size_tokens=page_size, padded_query_tokens=total_valid + padding
                ).digest
                for idx, spec in enumerate(specs):
                    assert len(plan.block_tables[idx]) >= math.ceil(spec.end_token / page_size)

                for lease, spec in zip(leases, specs):
                    lease.abort(fence)
                    store.release_request(spec.request_id, fence)
                assert store.allocator.free_pages == 64
                total_plans += 1
        finally:
            store.close()

    assert total_plans >= 1000
