"""Page-aligned prefix caching identity, ownership, and radix index contracts (torch-free)."""

from illm.prefix_cache.identity import (
    CachePoolIdentityV1,
    PrefixKeyV1,
    resolve_prefix_namespace,
)
from illm.prefix_cache.none import NoPrefixIndex
from illm.prefix_cache.ownership import (
    AccessKind,
    CacheOwnershipV1,
    InflightAccessTicketV1,
    RequestLeaseV1,
    validate_four_field_ownership,
)
from illm.prefix_cache.protocol import (
    EvictionIntentV1,
    EvictionPolicyMode,
    EvictResult,
    InsertOutcome,
    InsertStatus,
    PrefixCacheConfigV1,
    PrefixExtentSnapshot,
    PrefixIndex,
    PrefixIndexMode,
    PrefixIndexSnapshot,
    PrefixMatchResult,
    PrefixReuseCounts,
    compute_prefix_reuse_counts,
)
from illm.prefix_cache.radix import RadixPrefixIndex, RecoveryMode

__all__ = [
    "AccessKind",
    "CacheOwnershipV1",
    "CachePoolIdentityV1",
    "EvictResult",
    "EvictionIntentV1",
    "EvictionPolicyMode",
    "InflightAccessTicketV1",
    "InsertOutcome",
    "InsertStatus",
    "NoPrefixIndex",
    "PrefixCacheConfigV1",
    "PrefixExtentSnapshot",
    "PrefixIndex",
    "PrefixIndexMode",
    "PrefixIndexSnapshot",
    "PrefixKeyV1",
    "PrefixMatchResult",
    "PrefixReuseCounts",
    "RadixPrefixIndex",
    "RecoveryMode",
    "RequestLeaseV1",
    "compute_prefix_reuse_counts",
    "resolve_prefix_namespace",
    "validate_four_field_ownership",
]
