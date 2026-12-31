"""Homogeneous AttentionPlanV1 and reference gather paged attention for V0.4."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor
from torch.nn import functional as F

from illm.kv_cache.paged import PagedKVStore, PagedWriteLease, PageHandleV1
from illm.model.spec import ModelError


@dataclass(frozen=True, slots=True)
class AttentionPlanV1:
    """Explicit homogeneous paged attention plan validated before execution."""

    is_prefill: bool
    batch_size: int
    query_lengths: tuple[int, ...]
    context_lengths: tuple[int, ...]
    page_size_tokens: int
    block_tables: tuple[tuple[PageHandleV1, ...], ...]
    expected_table_versions: tuple[int, ...]
    write_positions: tuple[tuple[int, ...], ...]
    attention_mask: Tensor | None = None

    def __post_init__(self) -> None:
        if type(self.is_prefill) is not bool:
            raise ModelError("INVALID_ARGUMENT", "AttentionPlanV1 is_prefill must be bool")
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ModelError("INVALID_ARGUMENT", "AttentionPlanV1 batch_size must be a positive integer")
        if type(self.page_size_tokens) is not int or self.page_size_tokens < 1:
            raise ModelError("INVALID_ARGUMENT", "AttentionPlanV1 page_size_tokens must be a positive integer")
        for seq_name in (
            "query_lengths",
            "context_lengths",
            "block_tables",
            "expected_table_versions",
            "write_positions",
        ):
            if len(getattr(self, seq_name)) != self.batch_size:
                raise ModelError("INVALID_ARGUMENT", f"AttentionPlanV1 {seq_name} length must equal batch_size")

        for b in range(self.batch_size):
            q_len = self.query_lengths[b]
            ctx_len = self.context_lengths[b]
            table_ver = self.expected_table_versions[b]
            if type(q_len) is not int or q_len < 1:
                raise ModelError("INVALID_ARGUMENT", "AttentionPlanV1 query_length must be positive")
            if type(ctx_len) is not int or ctx_len < q_len:
                raise ModelError("INVALID_ARGUMENT", "AttentionPlanV1 context_length must be >= query_length")
            if self.is_prefill and ctx_len != q_len:
                raise ModelError("INVALID_ARGUMENT", "prefill AttentionPlanV1 requires context_length == query_length")
            if not self.is_prefill and (q_len != 1 or ctx_len < 2):
                raise ModelError("INVALID_ARGUMENT", "decode AttentionPlanV1 requires query_length == 1 and context_length >= 2")
            if type(table_ver) is not int or table_ver < 0:
                raise ModelError("INVALID_ARGUMENT", "AttentionPlanV1 expected_table_version must be nonnegative")
            if len(self.write_positions[b]) != q_len:
                raise ModelError("INVALID_ARGUMENT", "AttentionPlanV1 write_positions length must match query_length")
            needed_pages = math.ceil(ctx_len / self.page_size_tokens)
            if len(self.block_tables[b]) < needed_pages:
                raise ModelError("INVALID_ARGUMENT", "AttentionPlanV1 block_table has fewer pages than context_length requires")

    def validate_against(self, store: PagedKVStore, leases: Sequence[PagedWriteLease]) -> None:
        if len(leases) != self.batch_size:
            raise ModelError("INVALID_ARGUMENT", "AttentionPlanV1 batch_size differs from leases count")
        if store.layout.page_size_tokens != self.page_size_tokens:
            raise ModelError("INVALID_ARGUMENT", "AttentionPlanV1 page_size_tokens differs from PagedKVStore")
        for b, lease in enumerate(leases):
            if lease.state != "staged":
                raise ModelError("INVALID_ARGUMENT", "AttentionPlanV1 requires staged PagedWriteLease")
            table = lease.page_table
            if table.table_version != self.expected_table_versions[b]:
                raise ModelError(
                    "EXECUTION_STATE_UNKNOWN",
                    "AttentionPlanV1 expected_table_version mismatch",
                    field="expected_table_version",
                )
            if table.pages != self.block_tables[b]:
                raise ModelError(
                    "EXECUTION_STATE_UNKNOWN",
                    "AttentionPlanV1 block_table differs from PageTable",
                    field="block_tables",
                )
            if lease.count != self.query_lengths[b] or lease.end != self.context_lengths[b]:
                raise ModelError("INVALID_ARGUMENT", "AttentionPlanV1 lengths differ from PagedWriteLease")
            if lease.write_positions != self.write_positions[b]:
                raise ModelError("INVALID_ARGUMENT", "AttentionPlanV1 write_positions differ from PagedWriteLease")
            for handle in self.block_tables[b]:
                store.allocator.validate_handle(
                    handle,
                    expected_state="ALLOCATED",
                    expected_request_id=table.request_id,
                )


def build_attention_plan_v1(
    leases: Sequence[PagedWriteLease],
    *,
    is_prefill: bool,
    page_size_tokens: int,
    attention_mask: Tensor | None,
) -> AttentionPlanV1:
    """Construct an AttentionPlanV1 from staged PagedWriteLeases."""
    if not leases:
        raise ModelError("INVALID_ARGUMENT", "build_attention_plan_v1 requires at least one lease")
    return AttentionPlanV1(
        is_prefill=is_prefill,
        batch_size=len(leases),
        query_lengths=tuple(lease.count for lease in leases),
        context_lengths=tuple(lease.end for lease in leases),
        page_size_tokens=page_size_tokens,
        block_tables=tuple(lease.page_table.pages for lease in leases),
        expected_table_versions=tuple(lease.expected_table_version for lease in leases),
        write_positions=tuple(lease.write_positions for lease in leases),
        attention_mask=attention_mask,
    )


def gather_paged_kv(
    store: PagedKVStore,
    block_table: tuple[PageHandleV1, ...],
    layer: int,
    num_tokens: int,
    page_size_tokens: int,
    *,
    expected_request_id: str | None = None,
) -> tuple[Tensor, Tensor]:
    """Gather historical K/V slices [1, H_kv, num_tokens, D] validating every handle."""
    keys, values = store.allocator._require_open()
    if type(layer) is not int or not 0 <= layer < store.layout.num_layers:
        raise ModelError("INVALID_ARGUMENT", "KV layer index is outside layout")
    if type(num_tokens) is not int or num_tokens < 0:
        raise ModelError("INVALID_ARGUMENT", "num_tokens must be nonnegative")
    if num_tokens == 0:
        empty = torch.empty(
            (1, store.layout.num_kv_heads, 0, store.layout.head_dim),
            dtype=keys.dtype,
            device=keys.device,
        )
        return empty, empty.clone()
    needed_pages = math.ceil(num_tokens / page_size_tokens)
    if len(block_table) < needed_pages:
        raise ModelError("INVALID_ARGUMENT", "block_table has fewer pages than num_tokens requires")
    for handle in block_table[:needed_pages]:
        store.allocator.validate_handle(
            handle,
            expected_state="ALLOCATED",
            expected_request_id=expected_request_id,
        )
    if needed_pages == 1:
        pid = block_table[0].page_id
        return (
            keys[pid, layer, :, :num_tokens, :].unsqueeze(0),
            values[pid, layer, :, :num_tokens, :].unsqueeze(0),
        )
    page_ids = [handle.page_id for handle in block_table[:needed_pages]]
    k_pages = keys[page_ids, layer]  # [P_used, H_kv, page_size, head_dim]
    v_pages = values[page_ids, layer]
    k_flat = k_pages.permute(1, 0, 2, 3).reshape(
        1, store.layout.num_kv_heads, needed_pages * page_size_tokens, store.layout.head_dim
    )
    v_flat = v_pages.permute(1, 0, 2, 3).reshape(
        1, store.layout.num_kv_heads, needed_pages * page_size_tokens, store.layout.head_dim
    )
    return k_flat[:, :, :num_tokens, :], v_flat[:, :, :num_tokens, :]


def compute_paged_gqa_scores(
    query: Tensor,
    all_key: Tensor,
    attention_mask: Tensor | None,
    head_dim: int,
    num_attention_heads: int,
    num_kv_heads: int,
) -> Tensor:
    groups = num_attention_heads // num_kv_heads
    repeated_key = all_key.repeat_interleave(groups, dim=1)
    scores: Tensor = (query @ repeated_key.transpose(-2, -1)) * (head_dim ** -0.5)
    if attention_mask is not None:
        scores = scores + attention_mask
    return scores


def compute_paged_gqa_context(
    scores: Tensor,
    all_value: Tensor,
    query_dtype: torch.dtype,
    num_attention_heads: int,
    num_kv_heads: int,
) -> tuple[Tensor, Tensor]:
    groups = num_attention_heads // num_kv_heads
    repeated_value = all_value.repeat_interleave(groups, dim=1)
    probabilities = F.softmax(scores, dim=-1, dtype=torch.float32).to(query_dtype)
    context = probabilities @ repeated_value
    return probabilities, context
