"""Transactional fixed-page KV allocator, versioned page table, and paged KV store."""

from __future__ import annotations

import math
import uuid
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Sequence

import torch
from torch import Tensor

from illm.kv_cache.layout import PagedKVLayoutSpec
from illm.model.reference import TORCH_DTYPES
from illm.model.spec import ModelError

if TYPE_CHECKING:
    from illm.executor.fence import CompletionFence


UINT64_MAX = (1 << 64) - 1
PageState = Literal["FREE", "RESERVED", "ALLOCATED", "PENDING_FREE"]
LeaseState = Literal["staged", "committed", "aborted"]
ReservationState = Literal["reserved", "committed", "rolled_back"]


@dataclass(frozen=True, slots=True)
class PageHandleV1:
    """ABA-safe physical KV page handle binding instance, index, and epoch."""

    allocator_instance_id: str
    page_id: int
    allocation_epoch: int

    def __post_init__(self) -> None:
        if not isinstance(self.allocator_instance_id, str) or not self.allocator_instance_id:
            raise ModelError("INVALID_ARGUMENT", "PageHandleV1 allocator_instance_id must be a nonempty string")
        if type(self.page_id) is not int or self.page_id < 0:
            raise ModelError("INVALID_ARGUMENT", "PageHandleV1 page_id must be a nonnegative integer")
        if type(self.allocation_epoch) is not int or not 0 <= self.allocation_epoch <= UINT64_MAX:
            raise ModelError("INVALID_ARGUMENT", "PageHandleV1 allocation_epoch must be an unsigned 64-bit integer")

    def to_dict(self) -> dict[str, object]:
        return {
            "allocator_instance_id": self.allocator_instance_id,
            "page_id": self.page_id,
            "allocation_epoch": self.allocation_epoch,
        }


@dataclass(frozen=True, slots=True)
class PagedWriteSlot:
    """Target physical location for one logical token position."""

    token_position: int
    handle: PageHandleV1
    slot_in_page: int


@dataclass(slots=True)
class PageReservation:
    """All-or-nothing reservation batch before commit or rollback."""

    allocator_instance_id: str
    request_id: str
    handles: tuple[PageHandleV1, ...]
    state: ReservationState = "reserved"


@dataclass(slots=True)
class _PageRecord:
    page_id: int
    state: PageState = "FREE"
    allocation_epoch: int = 0
    owner_request_id: str | None = None
    pending_fences: tuple[CompletionFence, ...] = ()


class PageTable:
    """Per-request versioned logical-to-physical KV page mapping."""

    def __init__(self, request_id: str, allocator_instance_id: str, page_size_tokens: int) -> None:
        if not isinstance(request_id, str) or not request_id:
            raise ModelError("INVALID_ARGUMENT", "PageTable request_id must be a nonempty string")
        if not isinstance(allocator_instance_id, str) or not allocator_instance_id:
            raise ModelError("INVALID_ARGUMENT", "PageTable allocator_instance_id must be a nonempty string")
        if type(page_size_tokens) is not int or page_size_tokens < 1:
            raise ModelError("INVALID_ARGUMENT", "PageTable page_size_tokens must be a positive integer")
        self.request_id = request_id
        self.allocator_instance_id = allocator_instance_id
        self.page_size_tokens = page_size_tokens
        self._table_version = 0
        self._pages: tuple[PageHandleV1, ...] = ()
        self._valid_tokens = 0
        self._committed_token_ids: tuple[int, ...] = ()
        self._active_lease: PagedWriteLease | None = None

    @property
    def table_version(self) -> int:
        return self._table_version

    @property
    def pages(self) -> tuple[PageHandleV1, ...]:
        return self._pages

    @property
    def valid_tokens(self) -> int:
        return self._valid_tokens

    @property
    def committed_token_ids(self) -> tuple[int, ...]:
        return self._committed_token_ids

    @property
    def active_lease(self) -> PagedWriteLease | None:
        return self._active_lease

    @property
    def capacity_tokens(self) -> int:
        return len(self._pages) * self.page_size_tokens

    def logical_to_physical(self, token_index: int) -> tuple[PageHandleV1, int]:
        if type(token_index) is not int or not 0 <= token_index < self._valid_tokens:
            raise ModelError("INVALID_ARGUMENT", "logical token index is outside valid range")
        page_idx = token_index // self.page_size_tokens
        slot = token_index % self.page_size_tokens
        return self._pages[page_idx], slot

    def _attach_pages(self, handles: tuple[PageHandleV1, ...]) -> None:
        self._pages = (*self._pages, *handles)
        self._table_version += 1

    def _detach_all(self) -> tuple[PageHandleV1, ...]:
        detached = self._pages
        self._pages = ()
        self._valid_tokens = 0
        self._committed_token_ids = ()
        self._table_version += 1
        return detached

    def _detach_suffix(self, suffix_count: int) -> tuple[PageHandleV1, ...]:
        if suffix_count <= 0:
            return ()
        keep_count = len(self._pages) - suffix_count
        detached = self._pages[keep_count:]
        self._pages = self._pages[:keep_count]
        self._table_version += 1
        return detached


class PageAllocator:
    """Fixed preallocated KV page pool with transactional state machine and epoch checks."""

    def __init__(
        self,
        layout: PagedKVLayoutSpec,
        *,
        poison_free_slots: bool = False,
        initial_epoch: int = 0,
        allocator_instance_id: str | None = None,
    ) -> None:
        if not isinstance(layout, PagedKVLayoutSpec):
            raise ModelError("INVALID_ARGUMENT", "layout must be a PagedKVLayoutSpec")
        if type(poison_free_slots) is not bool:
            raise ModelError("INVALID_ARGUMENT", "poison_free_slots must be bool")
        if type(initial_epoch) is not int or not 0 <= initial_epoch <= UINT64_MAX:
            raise ModelError("INVALID_ARGUMENT", "initial_epoch must be an unsigned 64-bit integer")
        if allocator_instance_id is None:
            allocator_instance_id = uuid.uuid4().hex
        elif not isinstance(allocator_instance_id, str) or not allocator_instance_id:
            raise ModelError("INVALID_ARGUMENT", "allocator_instance_id must be a nonempty string")

        self.layout = layout
        self.poison_free_slots = poison_free_slots
        self.allocator_instance_id = allocator_instance_id
        dtype = TORCH_DTYPES[layout.dtype]
        self._keys: Tensor | None = torch.empty(layout.tensor_shape, dtype=dtype, device=layout.device)
        self._values: Tensor | None = torch.empty(layout.tensor_shape, dtype=dtype, device=layout.device)
        if poison_free_slots and self._keys.is_floating_point():
            self._keys.fill_(float("nan"))
            self._values.fill_(float("nan"))
        self._records: list[_PageRecord] = [
            _PageRecord(page_id=idx, state="FREE", allocation_epoch=initial_epoch)
            for idx in range(layout.num_pages)
        ]
        self._free_ids: deque[int] = deque(range(layout.num_pages))
        self._active_reader_fences: dict[int, list[CompletionFence]] = {}
        self._epoch_overflow_draining = False
        self._unhealthy = False
        self._closed = False

    def _require_open(self) -> tuple[Tensor, Tensor]:
        if self._closed or self._keys is None or self._values is None:
            raise ModelError("INVALID_ARGUMENT", "paged KV allocator is closed")
        if self._unhealthy:
            raise ModelError("EXECUTION_STATE_UNKNOWN", "paged KV allocator is fail-stopped")
        return self._keys, self._values

    @property
    def num_pages(self) -> int:
        return self.layout.num_pages

    @property
    def free_pages(self) -> int:
        if self._closed:
            return 0
        return sum(1 for rec in self._records if rec.state == "FREE")

    @property
    def reserved_pages(self) -> int:
        if self._closed:
            return 0
        return sum(1 for rec in self._records if rec.state == "RESERVED")

    @property
    def allocated_pages(self) -> int:
        if self._closed:
            return 0
        return sum(1 for rec in self._records if rec.state == "ALLOCATED")

    @property
    def pending_free_pages(self) -> int:
        if self._closed:
            return 0
        return sum(1 for rec in self._records if rec.state == "PENDING_FREE")

    @property
    def unhealthy(self) -> bool:
        return self._unhealthy

    @property
    def epoch_overflow_draining(self) -> bool:
        return self._epoch_overflow_draining

    @property
    def total_pool_bytes(self) -> int:
        return 0 if self._closed else self.layout.reserved_bytes

    @property
    def in_use_bytes(self) -> int:
        if self._closed:
            return 0
        used = sum(1 for rec in self._records if rec.state != "FREE")
        return used * self.layout.bytes_per_page

    def conservation_ok(self) -> bool:
        if self._closed:
            return True
        counts = {"FREE": 0, "RESERVED": 0, "ALLOCATED": 0, "PENDING_FREE": 0}
        for rec in self._records:
            counts[rec.state] += 1
        return (
            sum(counts.values()) == self.layout.num_pages
            and counts["FREE"] == len(self._free_ids)
            and len(set(self._free_ids)) == len(self._free_ids)
        )

    def page_state(self, page_id: int) -> PageState:
        if type(page_id) is not int or not 0 <= page_id < self.layout.num_pages:
            raise ModelError("INVALID_ARGUMENT", "page_id is out of range")
        return self._records[page_id].state

    def page_epoch(self, page_id: int) -> int:
        if type(page_id) is not int or not 0 <= page_id < self.layout.num_pages:
            raise ModelError("INVALID_ARGUMENT", "page_id is out of range")
        return self._records[page_id].allocation_epoch

    def page_handle(self, page_id: int) -> PageHandleV1:
        if type(page_id) is not int or not 0 <= page_id < self.layout.num_pages:
            raise ModelError("INVALID_ARGUMENT", "page_id is out of range")
        rec = self._records[page_id]
        return PageHandleV1(self.allocator_instance_id, rec.page_id, rec.allocation_epoch)

    def set_epoch_for_test(self, page_id: int, epoch: int) -> None:
        """Testing helper to exercise uint64 epoch overflow without 2^64 steps."""
        self._require_open()
        if type(page_id) is not int or not 0 <= page_id < self.layout.num_pages:
            raise ModelError("INVALID_ARGUMENT", "page_id is out of range")
        if type(epoch) is not int or not 0 <= epoch <= UINT64_MAX:
            raise ModelError("INVALID_ARGUMENT", "epoch must be an unsigned 64-bit integer")
        self._records[page_id].allocation_epoch = epoch

    def validate_handle(
        self,
        handle: PageHandleV1,
        *,
        expected_state: PageState | None = "ALLOCATED",
        expected_request_id: str | None = None,
    ) -> _PageRecord:
        self._require_open()
        if not isinstance(handle, PageHandleV1):
            raise ModelError("EXECUTION_STATE_UNKNOWN", "handle must be a PageHandleV1")
        if handle.allocator_instance_id != self.allocator_instance_id:
            raise ModelError(
                "EXECUTION_STATE_UNKNOWN",
                "stale PageHandleV1 allocator_instance_id mismatch",
                field="allocator_instance_id",
            )
        if not 0 <= handle.page_id < self.layout.num_pages:
            raise ModelError("EXECUTION_STATE_UNKNOWN", "PageHandleV1 page_id is out of range", field="page_id")
        rec = self._records[handle.page_id]
        if rec.allocation_epoch != handle.allocation_epoch:
            raise ModelError(
                "EXECUTION_STATE_UNKNOWN",
                "stale PageHandleV1 allocation_epoch mismatch (ABA rejected)",
                field="allocation_epoch",
            )
        if expected_state is not None and rec.state != expected_state:
            raise ModelError(
                "EXECUTION_STATE_UNKNOWN",
                f"PageHandleV1 page state is {rec.state}, expected {expected_state}",
                field="page_state",
            )
        if expected_request_id is not None and rec.owner_request_id != expected_request_id:
            raise ModelError(
                "EXECUTION_STATE_UNKNOWN",
                "PageHandleV1 owner request mismatch",
                field="owner_request_id",
            )
        return rec

    def register_reader_fence(self, handles: Sequence[PageHandleV1], fence: CompletionFence) -> None:
        self._require_open()
        for handle in handles:
            self.validate_handle(handle, expected_state="ALLOCATED")
            fences = self._active_reader_fences.setdefault(handle.page_id, [])
            fences.append(fence)

    def has_unresolved_fences(
        self,
        page_table: PageTable,
        extra_fences: Sequence[CompletionFence] = (),
    ) -> bool:
        self._require_open()
        if not isinstance(page_table, PageTable) or page_table.allocator_instance_id != self.allocator_instance_id:
            raise ModelError("EXECUTION_STATE_UNKNOWN", "page_table belongs to a different allocator instance")
        if page_table.active_lease is not None:
            return True
        if any(fence.is_complete() is not True for fence in extra_fences):
            return True
        for handle in page_table.pages:
            fences = self._active_reader_fences.get(handle.page_id)
            if not fences:
                continue
            remaining = [f for f in fences if f.is_complete() is not True]
            if remaining:
                self._active_reader_fences[handle.page_id] = remaining
                return True
            self._active_reader_fences.pop(handle.page_id, None)
        return False

    def reserve(self, request_id: str, count: int) -> PageReservation:
        self._require_open()
        if self._epoch_overflow_draining:
            raise ModelError("RESOURCE_EXHAUSTED", "allocator is draining due to allocation_epoch limit")
        if not isinstance(request_id, str) or not request_id:
            raise ModelError("INVALID_ARGUMENT", "reserve request_id must be a nonempty string")
        if type(count) is not int or count < 0:
            raise ModelError("INVALID_ARGUMENT", "reserve count must be a nonnegative integer")
        if count > len(self._free_ids):
            raise ModelError("RESOURCE_EXHAUSTED", "insufficient free KV pages", field="num_pages")
        handles: list[PageHandleV1] = []
        for _ in range(count):
            pid = self._free_ids.popleft()
            rec = self._records[pid]
            if rec.state != "FREE" or rec.owner_request_id is not None:
                raise ModelError("EXECUTION_STATE_UNKNOWN", "free list page record is corrupt")
            rec.state = "RESERVED"
            rec.owner_request_id = request_id
            handles.append(PageHandleV1(self.allocator_instance_id, pid, rec.allocation_epoch))
        return PageReservation(self.allocator_instance_id, request_id, tuple(handles), "reserved")

    def rollback(self, reservation: PageReservation) -> None:
        self._require_open()
        if not isinstance(reservation, PageReservation) or reservation.state != "reserved":
            raise ModelError("INVALID_ARGUMENT", "reservation is not in reserved state")
        if reservation.allocator_instance_id != self.allocator_instance_id:
            raise ModelError("EXECUTION_STATE_UNKNOWN", "reservation belongs to a different allocator instance")
        for handle in reservation.handles:
            self.validate_handle(
                handle,
                expected_state="RESERVED",
                expected_request_id=reservation.request_id,
            )
        for handle in reservation.handles:
            rec = self._records[handle.page_id]
            rec.state = "FREE"
            rec.owner_request_id = None
            self._free_ids.append(handle.page_id)
        reservation.state = "rolled_back"

    def commit_allocation(
        self,
        reservation: PageReservation,
        page_table: PageTable,
        *,
        expected_table_version: int | None = None,
    ) -> PageTable:
        self._require_open()
        if not isinstance(reservation, PageReservation) or reservation.state != "reserved":
            raise ModelError("INVALID_ARGUMENT", "reservation is not in reserved state")
        if reservation.allocator_instance_id != self.allocator_instance_id:
            raise ModelError("EXECUTION_STATE_UNKNOWN", "reservation belongs to a different allocator instance")
        if not isinstance(page_table, PageTable) or page_table.allocator_instance_id != self.allocator_instance_id:
            raise ModelError("EXECUTION_STATE_UNKNOWN", "page_table belongs to a different allocator instance")
        if page_table.request_id != reservation.request_id:
            raise ModelError("INVALID_ARGUMENT", "reservation request_id differs from page_table")
        if expected_table_version is not None and page_table.table_version != expected_table_version:
            raise ModelError("EXECUTION_STATE_UNKNOWN", "stale PageTable version on commit_allocation")
        for handle in reservation.handles:
            self.validate_handle(
                handle,
                expected_state="RESERVED",
                expected_request_id=reservation.request_id,
            )
        for handle in reservation.handles:
            rec = self._records[handle.page_id]
            rec.state = "ALLOCATED"
        reservation.state = "committed"
        page_table._attach_pages(reservation.handles)
        return page_table

    def detach_and_pending_free(
        self,
        page_table: PageTable,
        fences: CompletionFence | Sequence[CompletionFence] | None = None,
        *,
        expected_table_version: int | None = None,
    ) -> tuple[PageHandleV1, ...]:
        self._require_open()
        if not isinstance(page_table, PageTable) or page_table.allocator_instance_id != self.allocator_instance_id:
            raise ModelError("EXECUTION_STATE_UNKNOWN", "page_table belongs to a different allocator instance")
        if expected_table_version is not None and page_table.table_version != expected_table_version:
            raise ModelError("EXECUTION_STATE_UNKNOWN", "stale PageTable version on detach_and_pending_free")
        if page_table.active_lease is not None:
            raise ModelError("EXECUTION_STATE_UNKNOWN", "cannot detach page_table with an active write lease")
        handles = page_table.pages
        for handle in handles:
            self.validate_handle(
                handle,
                expected_state="ALLOCATED",
                expected_request_id=page_table.request_id,
            )
        base_fences = _normalize_fences(fences)
        detached = page_table._detach_all()
        self._move_to_pending_free(detached, base_fences)
        return detached

    def _detach_suffix_and_pending_free(
        self,
        page_table: PageTable,
        suffix_count: int,
        fences: CompletionFence | Sequence[CompletionFence] | None = None,
    ) -> tuple[PageHandleV1, ...]:
        self._require_open()
        if suffix_count <= 0:
            return ()
        suffix = page_table.pages[len(page_table.pages) - suffix_count:]
        for handle in suffix:
            self.validate_handle(
                handle,
                expected_state="ALLOCATED",
                expected_request_id=page_table.request_id,
            )
        base_fences = _normalize_fences(fences)
        detached = page_table._detach_suffix(suffix_count)
        self._move_to_pending_free(detached, base_fences)
        return detached

    def _move_to_pending_free(
        self,
        handles: tuple[PageHandleV1, ...],
        base_fences: tuple[CompletionFence, ...],
    ) -> None:
        for handle in handles:
            rec = self._records[handle.page_id]
            extra = tuple(self._active_reader_fences.pop(handle.page_id, ()))
            rec.state = "PENDING_FREE"
            rec.owner_request_id = None
            rec.pending_fences = (*base_fences, *extra)

    def reclaim_completed(self) -> tuple[PageHandleV1, ...]:
        keys, values = self._require_open()
        reclaimed: list[PageHandleV1] = []
        for rec in self._records:
            if rec.state != "PENDING_FREE":
                continue
            if any(fence.is_complete() is not True for fence in rec.pending_fences):
                continue
            if rec.allocation_epoch >= UINT64_MAX:
                self._epoch_overflow_draining = True
                self._unhealthy = True
                raise ModelError(
                    "EXECUTION_STATE_UNKNOWN",
                    "page allocation_epoch uint64 overflow; fail-stop without wrap-around",
                    field="allocation_epoch",
                )
            if self.poison_free_slots and keys.is_floating_point():
                keys[rec.page_id].fill_(float("nan"))
                values[rec.page_id].fill_(float("nan"))
            rec.allocation_epoch += 1
            rec.pending_fences = ()
            rec.state = "FREE"
            self._free_ids.append(rec.page_id)
            reclaimed.append(PageHandleV1(self.allocator_instance_id, rec.page_id, rec.allocation_epoch))
        return tuple(reclaimed)

    def stage_slot(
        self,
        handle: PageHandleV1,
        layer: int,
        slot_in_page: int,
        key_vec: Tensor,
        value_vec: Tensor,
        *,
        expected_request_id: str,
    ) -> None:
        keys, values = self._require_open()
        self.validate_handle(handle, expected_state="ALLOCATED", expected_request_id=expected_request_id)
        if not 0 <= slot_in_page < self.layout.page_size_tokens:
            raise ModelError("INVALID_ARGUMENT", "slot_in_page is outside page_size_tokens")
        keys[handle.page_id, layer, :, slot_in_page, :].copy_(key_vec)
        values[handle.page_id, layer, :, slot_in_page, :].copy_(value_vec)

    def close(self) -> None:
        if self._closed:
            return
        if not self._unhealthy:
            if self.reserved_pages != 0 or self.allocated_pages != 0 or self.pending_free_pages != 0:
                raise ModelError(
                    "EXECUTION_STATE_UNKNOWN",
                    "cannot close paged KV allocator with reserved, allocated, or pending_free pages",
                )
        self._keys = None
        self._values = None
        self._records.clear()
        self._free_ids.clear()
        self._active_reader_fences.clear()
        self._closed = True


def _normalize_fences(fences: CompletionFence | Sequence[CompletionFence] | None) -> tuple[CompletionFence, ...]:
    if fences is None:
        return ()
    if isinstance(fences, Sequence):
        return tuple(fences)
    return (fences,)


class PagedWriteLease:
    """Staged append range mapped onto allocated physical KV pages."""

    def __init__(
        self,
        store: PagedKVStore,
        page_table: PageTable,
        expected_table_version: int,
        start: int,
        end: int,
        token_ids: tuple[int, ...],
        write_slots: tuple[PagedWriteSlot, ...],
        newly_allocated_pages: int,
    ) -> None:
        self._store = store
        self.page_table = page_table
        self.expected_table_version = expected_table_version
        self.start = start
        self.end = end
        self.token_ids = token_ids
        self.write_slots = write_slots
        self.newly_allocated_pages = newly_allocated_pages
        self._state: LeaseState = "staged"
        self._staged_layers: set[int] = set()

    @property
    def count(self) -> int:
        return self.end - self.start

    @property
    def state(self) -> LeaseState:
        return self._state

    @property
    def write_positions(self) -> tuple[int, ...]:
        return tuple(range(self.start, self.end))

    def stage_layer(self, layer: int, key: Tensor, value: Tensor) -> None:
        self._store._stage_layer(self, layer, key, value)

    def prefix(self, layer: int) -> tuple[Tensor, Tensor]:
        return self._store._prefix(self, layer)

    def commit(self, fence: CompletionFence) -> int:
        return self._store.commit_write(self, fence)

    def abort(self, fence: CompletionFence) -> None:
        self._store.abort_write(self, fence)


class PagedKVStore:
    """Manages per-request PageTables, paged write leases, and reclamation over PageAllocator."""

    def __init__(
        self,
        layout: PagedKVLayoutSpec,
        *,
        poison_free_slots: bool = False,
        initial_epoch: int = 0,
        allocator_instance_id: str | None = None,
    ) -> None:
        self.layout = layout
        self.allocator = PageAllocator(
            layout,
            poison_free_slots=poison_free_slots,
            initial_epoch=initial_epoch,
            allocator_instance_id=allocator_instance_id,
        )
        self._tables: dict[str, PageTable] = {}
        self._closed = False

    def _require_open(self) -> None:
        if self._closed:
            raise ModelError("INVALID_ARGUMENT", "paged KV store is closed")
        self.allocator._require_open()

    @property
    def active_leases(self) -> int:
        if self._closed:
            return 0
        return sum(1 for tbl in self._tables.values() if tbl.active_lease is not None)

    @property
    def valid_tokens(self) -> int:
        if self._closed:
            return 0
        return sum(tbl.valid_tokens for tbl in self._tables.values())

    @property
    def staged_tokens(self) -> int:
        if self._closed:
            return 0
        return sum(tbl.active_lease.count for tbl in self._tables.values() if tbl.active_lease is not None)

    @property
    def total_pool_bytes(self) -> int:
        return self.allocator.total_pool_bytes

    @property
    def in_use_bytes(self) -> int:
        return self.allocator.in_use_bytes

    @property
    def active_requests(self) -> int:
        return len(self._tables)

    def register_request(self, request_id: str) -> PageTable:
        self._require_open()
        if not isinstance(request_id, str) or not request_id:
            raise ModelError("INVALID_ARGUMENT", "request_id must be a nonempty string")
        if request_id in self._tables:
            raise ModelError("INVALID_ARGUMENT", f"request already has a PageTable: {request_id}")
        table = PageTable(request_id, self.allocator.allocator_instance_id, self.layout.page_size_tokens)
        self._tables[request_id] = table
        return table

    def table_for(self, request_id: str) -> PageTable:
        self._require_open()
        table = self._tables.get(request_id)
        if table is None:
            raise ModelError("INVALID_ARGUMENT", f"request does not hold a PageTable: {request_id}")
        return table

    def begin_write(
        self,
        page_table_or_request_id: PageTable | str,
        token_ids: tuple[int, ...],
        *,
        expected_table_version: int | None = None,
    ) -> PagedWriteLease:
        self._require_open()
        page_table = (
            self.table_for(page_table_or_request_id)
            if isinstance(page_table_or_request_id, str)
            else page_table_or_request_id
        )
        if not isinstance(page_table, PageTable) or self._tables.get(page_table.request_id) is not page_table:
            raise ModelError("EXECUTION_STATE_UNKNOWN", "PageTable is not owned by this PagedKVStore")
        if expected_table_version is not None and page_table.table_version != expected_table_version:
            raise ModelError("EXECUTION_STATE_UNKNOWN", "stale PageTable version on begin_write")
        if page_table.active_lease is not None:
            raise ModelError("INVALID_ARGUMENT", "PageTable already has an active write lease")
        if not isinstance(token_ids, tuple) or not token_ids or any(type(v) is not int or v < 0 for v in token_ids):
            raise ModelError("INVALID_ARGUMENT", "KV append token IDs must be a nonempty integer tuple")

        start = page_table.valid_tokens
        end = start + len(token_ids)
        page_size = self.layout.page_size_tokens
        needed_total_pages = math.ceil(end / page_size)
        additional_pages = max(0, needed_total_pages - len(page_table.pages))

        for handle in page_table.pages:
            self.allocator.validate_handle(
                handle,
                expected_state="ALLOCATED",
                expected_request_id=page_table.request_id,
            )

        reservation: PageReservation | None = None
        if additional_pages > 0:
            reservation = self.allocator.reserve(page_table.request_id, additional_pages)
            try:
                self.allocator.commit_allocation(reservation, page_table)
            except BaseException:
                if reservation.state == "reserved":
                    self.allocator.rollback(reservation)
                raise

        slots: list[PagedWriteSlot] = []
        for pos in range(start, end):
            handle = page_table.pages[pos // page_size]
            slots.append(PagedWriteSlot(pos, handle, pos % page_size))

        lease = PagedWriteLease(
            store=self,
            page_table=page_table,
            expected_table_version=page_table.table_version,
            start=start,
            end=end,
            token_ids=token_ids,
            write_slots=tuple(slots),
            newly_allocated_pages=additional_pages,
        )
        page_table._active_lease = lease
        return lease

    def _validate_lease(self, lease: PagedWriteLease) -> PageTable:
        self._require_open()
        page_table = lease.page_table
        if self._tables.get(page_table.request_id) is not page_table:
            raise ModelError("EXECUTION_STATE_UNKNOWN", "PageTable is no longer registered")
        if page_table.active_lease is not lease or lease.state != "staged":
            raise ModelError("INVALID_ARGUMENT", "paged KV write lease is not active")
        if page_table.table_version != lease.expected_table_version:
            raise ModelError("EXECUTION_STATE_UNKNOWN", "stale PageTable version during paged KV write")
        for handle in page_table.pages:
            self.allocator.validate_handle(
                handle,
                expected_state="ALLOCATED",
                expected_request_id=page_table.request_id,
            )
        return page_table

    def _stage_layer(self, lease: PagedWriteLease, layer: int, key: Tensor, value: Tensor) -> None:
        keys, values = self.allocator._require_open()
        page_table = self._validate_lease(lease)
        if type(layer) is not int or not 0 <= layer < self.layout.num_layers:
            raise ModelError("INVALID_ARGUMENT", "KV layer index is outside layout")
        if layer in lease._staged_layers:
            raise ModelError("INVALID_ARGUMENT", "KV layer was staged more than once")
        expected = (1, self.layout.num_kv_heads, lease.count, self.layout.head_dim)
        if tuple(key.shape) != expected or tuple(value.shape) != expected:
            raise ModelError("INVALID_ARGUMENT", "staged K/V shape differs from append range")
        if key.dtype != keys.dtype or value.dtype != values.dtype or key.device != keys.device or value.device != values.device:
            raise ModelError("INVALID_ARGUMENT", "staged K/V dtype or device differs from layout")

        page_size = self.layout.page_size_tokens
        start = lease.start
        end = lease.end
        # Contiguous slice copy per page boundary for efficiency on CPU and CUDA.
        offset = 0
        pos = start
        while pos < end:
            page_idx = pos // page_size
            slot_start = pos % page_size
            chunk = min(page_size - slot_start, end - pos)
            handle = page_table.pages[page_idx]
            self.allocator.validate_handle(
                handle,
                expected_state="ALLOCATED",
                expected_request_id=page_table.request_id,
            )
            keys[handle.page_id, layer, :, slot_start:slot_start + chunk, :].copy_(
                key[0, :, offset:offset + chunk, :]
            )
            values[handle.page_id, layer, :, slot_start:slot_start + chunk, :].copy_(
                value[0, :, offset:offset + chunk, :]
            )
            pos += chunk
            offset += chunk
        lease._staged_layers.add(layer)

    def gather_layer_prefix(
        self,
        page_table: PageTable,
        layer: int,
        num_tokens: int,
        *,
        expected_table_version: int | None = None,
    ) -> tuple[Tensor, Tensor]:
        keys, values = self.allocator._require_open()
        if self._tables.get(page_table.request_id) is not page_table:
            raise ModelError("EXECUTION_STATE_UNKNOWN", "PageTable is not registered")
        if expected_table_version is not None and page_table.table_version != expected_table_version:
            raise ModelError("EXECUTION_STATE_UNKNOWN", "stale PageTable version on paged gather")
        if type(layer) is not int or not 0 <= layer < self.layout.num_layers:
            raise ModelError("INVALID_ARGUMENT", "KV layer index is outside layout")
        if type(num_tokens) is not int or not 0 <= num_tokens <= page_table.valid_tokens:
            raise ModelError("INVALID_ARGUMENT", "gather num_tokens exceeds committed valid_tokens")
        if num_tokens == 0:
            empty = torch.empty(
                (1, self.layout.num_kv_heads, 0, self.layout.head_dim),
                dtype=keys.dtype,
                device=keys.device,
            )
            return empty, empty.clone()

        page_size = self.layout.page_size_tokens
        num_needed_pages = math.ceil(num_tokens / page_size)
        for handle in page_table.pages[:num_needed_pages]:
            self.allocator.validate_handle(
                handle,
                expected_state="ALLOCATED",
                expected_request_id=page_table.request_id,
            )
        if num_needed_pages == 1:
            pid = page_table.pages[0].page_id
            return (
                keys[pid, layer, :, :num_tokens, :].unsqueeze(0),
                values[pid, layer, :, :num_tokens, :].unsqueeze(0),
            )
        page_ids = [h.page_id for h in page_table.pages[:num_needed_pages]]
        # Gather pages [P_used, H_kv, page_size, head_dim] -> transpose & reshape [1, H_kv, P_used * page_size, head_dim]
        k_pages = keys[page_ids, layer]  # [P_used, H_kv, page_size, head_dim]
        v_pages = values[page_ids, layer]
        k_flat = k_pages.permute(1, 0, 2, 3).reshape(1, self.layout.num_kv_heads, num_needed_pages * page_size, self.layout.head_dim)
        v_flat = v_pages.permute(1, 0, 2, 3).reshape(1, self.layout.num_kv_heads, num_needed_pages * page_size, self.layout.head_dim)
        return k_flat[:, :, :num_tokens, :], v_flat[:, :, :num_tokens, :]

    def _prefix(self, lease: PagedWriteLease, layer: int) -> tuple[Tensor, Tensor]:
        page_table = self._validate_lease(lease)
        return self.gather_layer_prefix(
            page_table,
            layer,
            lease.start,
            expected_table_version=lease.expected_table_version,
        )

    def commit_write(self, lease: PagedWriteLease, fence: CompletionFence) -> int:
        page_table = self._validate_lease(lease)
        if fence.is_complete() is not True:
            raise ModelError("EXECUTION_STATE_UNKNOWN", "KV write fence is pending or unknown")
        if fence.succeeded is not True:
            raise ModelError("EXECUTION_FAILED", "failed KV write cannot be committed")
        if lease._staged_layers != set(range(self.layout.num_layers)):
            raise ModelError("INVALID_ARGUMENT", "KV append did not stage every layer")
        page_table._valid_tokens = lease.end
        page_table._committed_token_ids += lease.token_ids
        page_table._table_version += 1
        lease._state = "committed"
        page_table._active_lease = None
        return page_table.valid_tokens

    def abort_write(self, lease: PagedWriteLease, fence: CompletionFence) -> None:
        self._require_open()
        if lease.state == "aborted":
            return
        page_table = self._validate_lease(lease)
        if fence.is_complete() is not True:
            raise ModelError("EXECUTION_STATE_UNKNOWN", "KV write completion is not known; pages cannot be released")
        if lease.newly_allocated_pages > 0:
            self.allocator._detach_suffix_and_pending_free(page_table, lease.newly_allocated_pages, fence)
            self.allocator.reclaim_completed()
        lease._state = "aborted"
        page_table._active_lease = None

    def detach_and_pending_free(
        self,
        page_table: PageTable,
        fences: CompletionFence | Sequence[CompletionFence] | None = None,
        *,
        expected_table_version: int | None = None,
    ) -> tuple[PageHandleV1, ...]:
        self._require_open()
        return self.allocator.detach_and_pending_free(
            page_table,
            fences,
            expected_table_version=expected_table_version,
        )

    def reclaim_completed(self) -> tuple[PageHandleV1, ...]:
        self._require_open()
        return self.allocator.reclaim_completed()

    def has_unresolved_fences(
        self,
        page_table: PageTable,
        extra_fences: CompletionFence | Sequence[CompletionFence] | None = None,
    ) -> bool:
        self._require_open()
        return self.allocator.has_unresolved_fences(page_table, _normalize_fences(extra_fences))

    def preempt_detach_and_reclaim(
        self,
        page_table: PageTable,
        fences: CompletionFence | Sequence[CompletionFence] | None = None,
        *,
        expected_table_version: int | None = None,
    ) -> tuple[bool, tuple[PageHandleV1, ...]]:
        """Atomically detach and reclaim pages for preemption iff all fences are resolved."""
        self._require_open()
        if not isinstance(page_table, PageTable) or self._tables.get(page_table.request_id) is not page_table:
            raise ModelError("EXECUTION_STATE_UNKNOWN", "PageTable is not owned by this PagedKVStore")
        if expected_table_version is not None and page_table.table_version != expected_table_version:
            raise ModelError("EXECUTION_STATE_UNKNOWN", "stale PageTable version on preempt_detach_and_reclaim")
        norm_fences = _normalize_fences(fences)
        if self.allocator.has_unresolved_fences(page_table, norm_fences):
            return False, ()
        detached = self.allocator.detach_and_pending_free(
            page_table,
            norm_fences,
            expected_table_version=expected_table_version,
        )
        self.allocator.reclaim_completed()
        return True, detached

    def release_request(
        self,
        request_id: str,
        fence: CompletionFence | Sequence[CompletionFence] | None = None,
    ) -> tuple[PageHandleV1, ...]:
        self._require_open()
        table = self._tables.get(request_id)
        if table is None:
            raise ModelError("INVALID_ARGUMENT", f"request does not hold a PageTable: {request_id}")
        fences = _normalize_fences(fence)
        if table.active_lease is not None:
            if not fences:
                raise ModelError("EXECUTION_STATE_UNKNOWN", "cannot release paged request with active write lease")
            if any(f.is_complete() is not True for f in fences):
                raise ModelError("EXECUTION_STATE_UNKNOWN", "cannot release paged request before fence completes")
            self.abort_write(table.active_lease, fences[0])
        detached = self.allocator.detach_and_pending_free(table, fences)
        self.allocator.reclaim_completed()
        self._tables.pop(request_id, None)
        return detached

    def close(self) -> None:
        if self._closed:
            return
        if self._tables or self.active_leases:
            if not self.allocator.unhealthy:
                raise ModelError("EXECUTION_STATE_UNKNOWN", "cannot close paged KV store with active request tables or leases")
        self.allocator.close()
        self._tables.clear()
        self._closed = True
