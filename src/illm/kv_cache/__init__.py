"""V0.2 single-sequence contiguous KV cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

from illm.kv_cache.layout import CONTIGUOUS_LAYOUT_ID, KVLayoutSpec

if TYPE_CHECKING:
    from illm.kv_cache.contiguous import ContiguousKVStore, KVWriteLease

__all__ = ["CONTIGUOUS_LAYOUT_ID", "ContiguousKVStore", "KVLayoutSpec", "KVWriteLease"]


def __getattr__(name: str) -> type[ContiguousKVStore] | type[KVWriteLease]:
    if name not in {"ContiguousKVStore", "KVWriteLease"}:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from illm.kv_cache.contiguous import ContiguousKVStore, KVWriteLease

    globals().update(ContiguousKVStore=ContiguousKVStore, KVWriteLease=KVWriteLease)
    return ContiguousKVStore if name == "ContiguousKVStore" else KVWriteLease
