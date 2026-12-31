"""KV cache contracts: V0.2 contiguous, V0.3 slot pool, and V0.4 paged KV."""

from illm.kv_cache.contiguous import ContiguousKVStore, ContiguousSlotPool, KVWriteLease
from illm.kv_cache.layout import (
    CONTIGUOUS_LAYOUT_ID,
    KVLayoutSpec,
    PAGED_LAYOUT_ID,
    PagedKVLayoutSpec,
)
from illm.kv_cache.paged import (
    PageAllocator,
    PagedKVStore,
    PagedWriteLease,
    PagedWriteSlot,
    PageHandleV1,
    PageReservation,
    PageState,
    PageTable,
    UINT64_MAX,
)
from illm.prefix_cache.ownership import CacheOwnershipV1

__all__ = [
    "CONTIGUOUS_LAYOUT_ID",
    "CacheOwnershipV1",
    "ContiguousKVStore",
    "ContiguousSlotPool",
    "KVLayoutSpec",
    "KVWriteLease",
    "PAGED_LAYOUT_ID",
    "PageAllocator",
    "PageHandleV1",
    "PageReservation",
    "PageState",
    "PageTable",
    "PagedKVLayoutSpec",
    "PagedKVStore",
    "PagedWriteLease",
    "PagedWriteSlot",
    "UINT64_MAX",
]
