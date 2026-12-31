"""Homogeneous AttentionPlanV1 and reference gather paged attention for V0.4."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, Protocol, Sequence

import torch
from torch import Tensor
from torch.nn import functional as F

from illm.canonical import sha256_json
from illm.kv_cache.paged import PagedKVStore, PagedWriteLease, PagedWriteSlot, PageHandleV1
from illm.model.spec import ModelError


SUPPORTED_ATTENTION_BACKENDS = ("mixed_reference_v1",)
RowType = Literal["decode", "prefill", "recompute"]


class ChunkRangeProtocol(Protocol):
    """Structural contract matching scheduler.continuous.ChunkRangeSpec."""

    @property
    def request_id(self) -> str: ...

    @property
    def row_type(self) -> RowType: ...

    @property
    def start_token(self) -> int: ...

    @property
    def query_len(self) -> int: ...

    @property
    def end_token(self) -> int: ...

    @property
    def total_prefill_tokens(self) -> int: ...

    @property
    def is_final_chunk(self) -> bool: ...

    @property
    def is_recompute(self) -> bool: ...

    @property
    def expected_request_generation(self) -> int: ...

    @property
    def expected_table_version(self) -> int: ...


@dataclass(frozen=True, slots=True)
class AttentionCapabilitiesV1:
    """Explicit attention backend capability contract."""

    backend: str = "mixed_reference_v1"
    supports_mixed: bool = True
    max_query_tokens_per_step: int = 4096
    max_rows_per_step: int = 256

    def __post_init__(self) -> None:
        if self.backend not in SUPPORTED_ATTENTION_BACKENDS:
            raise ModelError("UNSUPPORTED", f"unsupported attention backend: {self.backend}")
        if type(self.supports_mixed) is not bool:
            raise ModelError("INVALID_ARGUMENT", "AttentionCapabilitiesV1 supports_mixed must be bool")
        if type(self.max_query_tokens_per_step) is not int or self.max_query_tokens_per_step < 1:
            raise ModelError("INVALID_ARGUMENT", "AttentionCapabilitiesV1 max_query_tokens_per_step must be positive")
        if type(self.max_rows_per_step) is not int or self.max_rows_per_step < 1:
            raise ModelError("INVALID_ARGUMENT", "AttentionCapabilitiesV1 max_rows_per_step must be positive")

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "supports_mixed": self.supports_mixed,
            "max_query_tokens_per_step": self.max_query_tokens_per_step,
            "max_rows_per_step": self.max_rows_per_step,
        }


@dataclass(frozen=True, slots=True)
class AttentionPlanV2:
    """Explicit mixed/ragged paged attention plan (format_frozen_for_v0)."""

    schema_version: int
    backend: str
    num_rows: int
    row_types: tuple[RowType, ...]
    request_ids: tuple[str, ...]
    query_lengths: tuple[int, ...]
    context_lengths: tuple[int, ...]
    sequence_lengths: tuple[int, ...]
    query_indptr: tuple[int, ...]
    total_valid_query_tokens: int
    padded_query_tokens: int
    positions: tuple[int, ...]
    valid_token_mask: tuple[bool, ...]
    page_size_tokens: int
    block_tables: tuple[tuple[PageHandleV1, ...], ...]
    expected_table_versions: tuple[int, ...]
    expected_request_generations: tuple[int, ...]
    write_positions: tuple[tuple[int, ...], ...]
    write_slots: tuple[tuple[PagedWriteSlot, ...], ...]

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 2:
            raise ModelError("INVALID_ARGUMENT", "AttentionPlanV2 schema_version must be 2")
        if self.backend not in SUPPORTED_ATTENTION_BACKENDS:
            raise ModelError("UNSUPPORTED", f"unsupported AttentionPlanV2 backend: {self.backend}")
        if type(self.num_rows) is not int or self.num_rows < 1:
            raise ModelError("INVALID_ARGUMENT", "AttentionPlanV2 num_rows must be a positive integer")
        if type(self.page_size_tokens) is not int or self.page_size_tokens < 1:
            raise ModelError("INVALID_ARGUMENT", "AttentionPlanV2 page_size_tokens must be a positive integer")
        for seq_name in (
            "row_types",
            "request_ids",
            "query_lengths",
            "context_lengths",
            "sequence_lengths",
            "block_tables",
            "expected_table_versions",
            "expected_request_generations",
            "write_positions",
            "write_slots",
        ):
            seq_val = getattr(self, seq_name)
            if not isinstance(seq_val, tuple) or len(seq_val) != self.num_rows:
                raise ModelError("INVALID_ARGUMENT", f"AttentionPlanV2 {seq_name} must be a tuple of length num_rows")
        if len(set(self.request_ids)) != self.num_rows:
            raise ModelError("INVALID_ARGUMENT", "AttentionPlanV2 request_ids must be unique per step")
        if not isinstance(self.query_indptr, tuple) or len(self.query_indptr) != self.num_rows + 1:
            raise ModelError("INVALID_ARGUMENT", "AttentionPlanV2 query_indptr must have length num_rows + 1")
        if type(self.query_indptr[0]) is not int or self.query_indptr[0] != 0:
            raise ModelError("INVALID_ARGUMENT", "AttentionPlanV2 query_indptr[0] must be 0")
        if type(self.total_valid_query_tokens) is not int or self.total_valid_query_tokens < 1:
            raise ModelError("INVALID_ARGUMENT", "AttentionPlanV2 total_valid_query_tokens must be positive")
        if type(self.padded_query_tokens) is not int or self.padded_query_tokens < self.total_valid_query_tokens:
            raise ModelError(
                "INVALID_ARGUMENT",
                "AttentionPlanV2 padded_query_tokens must be >= total_valid_query_tokens",
            )
        if not isinstance(self.positions, tuple) or len(self.positions) != self.total_valid_query_tokens:
            raise ModelError("INVALID_ARGUMENT", "AttentionPlanV2 positions length must equal total_valid_query_tokens")
        if not isinstance(self.valid_token_mask, tuple) or len(self.valid_token_mask) != self.padded_query_tokens:
            raise ModelError("INVALID_ARGUMENT", "AttentionPlanV2 valid_token_mask length must equal padded_query_tokens")
        for idx, flag in enumerate(self.valid_token_mask):
            if type(flag) is not bool:
                raise ModelError("INVALID_ARGUMENT", "AttentionPlanV2 valid_token_mask entries must be bool")
            expected_flag = idx < self.total_valid_query_tokens
            if flag is not expected_flag:
                raise ModelError("INVALID_ARGUMENT", "AttentionPlanV2 valid_token_mask must be True only for valid tokens")

        seen_physical_slots: set[tuple[int, int]] = set()
        for r in range(self.num_rows):
            row_type = self.row_types[r]
            req_id = self.request_ids[r]
            q_len = self.query_lengths[r]
            ctx_len = self.context_lengths[r]
            seq_len = self.sequence_lengths[r]
            table_ver = self.expected_table_versions[r]
            req_gen = self.expected_request_generations[r]
            if row_type not in ("decode", "prefill", "recompute"):
                raise ModelError("INVALID_ARGUMENT", f"unsupported AttentionPlanV2 row_type: {row_type}")
            if not isinstance(req_id, str) or not req_id:
                raise ModelError("INVALID_ARGUMENT", "AttentionPlanV2 request_id must be nonempty string")
            if type(q_len) is not int or q_len < 1:
                raise ModelError("INVALID_ARGUMENT", "AttentionPlanV2 query_length must be positive")
            if type(ctx_len) is not int or ctx_len < 0:
                raise ModelError("INVALID_ARGUMENT", "AttentionPlanV2 context_length must be nonnegative")
            if type(seq_len) is not int or seq_len != ctx_len + q_len:
                raise ModelError("INVALID_ARGUMENT", "AttentionPlanV2 sequence_length must equal context_length + query_length")
            if row_type == "decode" and (q_len != 1 or ctx_len < 1):
                raise ModelError("INVALID_ARGUMENT", "decode row in AttentionPlanV2 requires query_length == 1 and context_length >= 1")
            next_indptr = self.query_indptr[r + 1]
            if type(next_indptr) is not int or next_indptr != self.query_indptr[r] + q_len:
                raise ModelError("INVALID_ARGUMENT", "AttentionPlanV2 query_indptr must be cumulative sum of query_lengths")
            if type(table_ver) is not int or table_ver < 0:
                raise ModelError("INVALID_ARGUMENT", "AttentionPlanV2 expected_table_version must be nonnegative")
            if type(req_gen) is not int or req_gen < 0:
                raise ModelError("INVALID_ARGUMENT", "AttentionPlanV2 expected_request_generation must be nonnegative")

            needed_pages = math.ceil(seq_len / self.page_size_tokens)
            block_table = self.block_tables[r]
            if not isinstance(block_table, tuple) or len(block_table) < needed_pages:
                raise ModelError("INVALID_ARGUMENT", "AttentionPlanV2 block_table has fewer pages than sequence_length requires")
            if any(not isinstance(h, PageHandleV1) for h in block_table):
                raise ModelError("INVALID_ARGUMENT", "AttentionPlanV2 block_table entries must be PageHandleV1")

            expected_pos = tuple(range(ctx_len, seq_len))
            q_start = self.query_indptr[r]
            q_end = self.query_indptr[r + 1]
            if self.positions[q_start:q_end] != expected_pos or self.write_positions[r] != expected_pos:
                raise ModelError("INVALID_ARGUMENT", "AttentionPlanV2 positions and write_positions must match range(ctx_len, seq_len)")

            row_slots = self.write_slots[r]
            if not isinstance(row_slots, tuple) or len(row_slots) != q_len:
                raise ModelError("INVALID_ARGUMENT", "AttentionPlanV2 write_slots length must match query_length")
            for offset, slot in enumerate(row_slots):
                if not isinstance(slot, PagedWriteSlot):
                    raise ModelError("INVALID_ARGUMENT", "AttentionPlanV2 write_slots entries must be PagedWriteSlot")
                pos = expected_pos[offset]
                expected_handle = block_table[pos // self.page_size_tokens]
                expected_slot_idx = pos % self.page_size_tokens
                if (
                    slot.token_position != pos
                    or slot.handle != expected_handle
                    or slot.slot_in_page != expected_slot_idx
                ):
                    raise ModelError("INVALID_ARGUMENT", "AttentionPlanV2 write_slot does not match block_table mapping")
                phys_key = (slot.handle.page_id, slot.slot_in_page)
                if phys_key in seen_physical_slots:
                    raise ModelError("INVALID_ARGUMENT", "AttentionPlanV2 contains duplicate physical write slot")
                seen_physical_slots.add(phys_key)

        if self.query_indptr[-1] != self.total_valid_query_tokens:
            raise ModelError("INVALID_ARGUMENT", "AttentionPlanV2 query_indptr[-1] must equal total_valid_query_tokens")

    def validate_against(self, store: PagedKVStore, leases: Sequence[PagedWriteLease]) -> None:
        if len(leases) != self.num_rows:
            raise ModelError("INVALID_ARGUMENT", "AttentionPlanV2 num_rows differs from leases count")
        if store.layout.page_size_tokens != self.page_size_tokens:
            raise ModelError("INVALID_ARGUMENT", "AttentionPlanV2 page_size_tokens differs from PagedKVStore")
        for r, lease in enumerate(leases):
            if lease.state != "staged":
                raise ModelError("INVALID_ARGUMENT", "AttentionPlanV2 requires staged PagedWriteLease")
            if lease._store is not store:
                raise ModelError("EXECUTION_STATE_UNKNOWN", "PagedWriteLease belongs to a different PagedKVStore")
            table = lease.page_table
            if table.request_id != self.request_ids[r]:
                raise ModelError(
                    "EXECUTION_STATE_UNKNOWN",
                    "AttentionPlanV2 request_id differs from PageTable",
                    field="request_ids",
                )
            if table.table_version != self.expected_table_versions[r]:
                raise ModelError(
                    "EXECUTION_STATE_UNKNOWN",
                    "AttentionPlanV2 expected_table_version mismatch",
                    field="expected_table_versions",
                )
            if table.pages != self.block_tables[r]:
                raise ModelError(
                    "EXECUTION_STATE_UNKNOWN",
                    "AttentionPlanV2 block_table differs from PageTable",
                    field="block_tables",
                )
            if (
                lease.start != self.context_lengths[r]
                or lease.count != self.query_lengths[r]
                or lease.end != self.sequence_lengths[r]
            ):
                raise ModelError("INVALID_ARGUMENT", "AttentionPlanV2 lengths differ from PagedWriteLease")
            if lease.write_positions != self.write_positions[r]:
                raise ModelError("INVALID_ARGUMENT", "AttentionPlanV2 write_positions differ from PagedWriteLease")
            if lease.write_slots != self.write_slots[r]:
                raise ModelError("INVALID_ARGUMENT", "AttentionPlanV2 write_slots differ from PagedWriteLease")
            for handle in self.block_tables[r]:
                store.allocator.validate_handle(
                    handle,
                    expected_state="ALLOCATED",
                    expected_request_id=table.request_id,
                )

    def to_metadata_dict(self) -> dict[str, Any]:
        positions_list = list(self.positions)
        block_tables_data = [[h.to_dict() for h in table] for table in self.block_tables]
        write_slots_data = [
            [
                {
                    "token_position": slot.token_position,
                    "handle": slot.handle.to_dict(),
                    "slot_in_page": slot.slot_in_page,
                }
                for slot in row_slots
            ]
            for row_slots in self.write_slots
        ]
        valid_mask_list = list(self.valid_token_mask)
        return {
            "schema_version": self.schema_version,
            "backend": self.backend,
            "num_rows": self.num_rows,
            "row_types": list(self.row_types),
            "request_ids": list(self.request_ids),
            "query_lengths": list(self.query_lengths),
            "context_lengths": list(self.context_lengths),
            "sequence_lengths": list(self.sequence_lengths),
            "query_indptr": list(self.query_indptr),
            "total_valid_query_tokens": self.total_valid_query_tokens,
            "padded_query_tokens": self.padded_query_tokens,
            "positions": positions_list,
            "positions_digest": sha256_json(positions_list),
            "valid_token_mask": valid_mask_list,
            "valid_mask_digest": sha256_json(valid_mask_list),
            "page_size_tokens": self.page_size_tokens,
            "block_tables": block_tables_data,
            "block_tables_digest": sha256_json(block_tables_data),
            "expected_table_versions": list(self.expected_table_versions),
            "expected_request_generations": list(self.expected_request_generations),
            "write_positions": [list(wp) for wp in self.write_positions],
            "write_slots": write_slots_data,
            "write_slots_digest": sha256_json(write_slots_data),
        }

    @property
    def digest(self) -> str:
        return sha256_json(self.to_metadata_dict())


def build_attention_plan_v2(
    leases: Sequence[PagedWriteLease],
    chunk_specs: Sequence[ChunkRangeProtocol],
    *,
    page_size_tokens: int | None = None,
    padded_query_tokens: int | None = None,
    backend: str = "mixed_reference_v1",
) -> AttentionPlanV2:
    """Construct an AttentionPlanV2 from staged PagedWriteLeases and ChunkRangeSpecs."""
    if not leases:
        raise ModelError("INVALID_ARGUMENT", "build_attention_plan_v2 requires at least one lease")
    if len(leases) != len(chunk_specs):
        raise ModelError("INVALID_ARGUMENT", "build_attention_plan_v2 leases and chunk_specs length mismatch")
    eff_page_size = leases[0]._store.layout.page_size_tokens if page_size_tokens is None else page_size_tokens
    if type(eff_page_size) is not int or eff_page_size < 1:
        raise ModelError("INVALID_ARGUMENT", "build_attention_plan_v2 page_size_tokens must be positive")

    indptr: list[int] = [0]
    positions_list: list[int] = []
    for lease, spec in zip(leases, chunk_specs):
        if lease.state != "staged":
            raise ModelError("INVALID_ARGUMENT", "build_attention_plan_v2 requires staged PagedWriteLease")
        if lease._store.layout.page_size_tokens != eff_page_size:
            raise ModelError("INVALID_ARGUMENT", "build_attention_plan_v2 lease page_size_tokens mismatch")
        if lease.page_table.request_id != spec.request_id:
            raise ModelError("INVALID_ARGUMENT", "build_attention_plan_v2 lease request_id differs from ChunkRangeSpec")
        if lease.start != spec.start_token or lease.count != spec.query_len or lease.end != spec.end_token:
            raise ModelError("INVALID_ARGUMENT", "build_attention_plan_v2 lease range differs from ChunkRangeSpec")
        indptr.append(indptr[-1] + lease.count)
        positions_list.extend(lease.write_positions)

    total_valid = indptr[-1]
    eff_padded = total_valid if padded_query_tokens is None else padded_query_tokens
    if type(eff_padded) is not int or eff_padded < total_valid:
        raise ModelError("INVALID_ARGUMENT", "build_attention_plan_v2 padded_query_tokens must be >= total_valid_query_tokens")

    valid_mask = (True,) * total_valid + (False,) * (eff_padded - total_valid)
    return AttentionPlanV2(
        schema_version=2,
        backend=backend,
        num_rows=len(leases),
        row_types=tuple(spec.row_type for spec in chunk_specs),
        request_ids=tuple(spec.request_id for spec in chunk_specs),
        query_lengths=tuple(lease.count for lease in leases),
        context_lengths=tuple(lease.start for lease in leases),
        sequence_lengths=tuple(lease.end for lease in leases),
        query_indptr=tuple(indptr),
        total_valid_query_tokens=total_valid,
        padded_query_tokens=eff_padded,
        positions=tuple(positions_list),
        valid_token_mask=valid_mask,
        page_size_tokens=eff_page_size,
        block_tables=tuple(lease.page_table.pages for lease in leases),
        expected_table_versions=tuple(lease.expected_table_version for lease in leases),
        expected_request_generations=tuple(spec.expected_request_generation for spec in chunk_specs),
        write_positions=tuple(lease.write_positions for lease in leases),
        write_slots=tuple(lease.write_slots for lease in leases),
    )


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
