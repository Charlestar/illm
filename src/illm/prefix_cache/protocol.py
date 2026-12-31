"""Pure PrefixIndex protocol, snapshots, and reuse boundary helpers (torch-free, time-free)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Mapping, Protocol

from illm.domain.errors import ErrorCode, IllmError
from illm.prefix_cache.identity import PrefixKeyV1
from illm.prefix_cache.ownership import CacheOwnershipV1

if TYPE_CHECKING:
    from illm.kv_cache.paged import PageHandleV1


PrefixIndexMode = Literal["none", "radix"]
EvictionPolicyMode = Literal["none", "lru_leaf_v1"]
InsertStatus = Literal["INSERTED", "ALREADY_INDEXED", "SKIPPED_CAPACITY", "STALE_INDEX_VERSION"]


@dataclass(frozen=True, slots=True)
class PrefixCacheConfigV1:
    """Configuration for prefix caching and eviction policies."""

    mode: PrefixIndexMode = "none"
    eviction_policy: EvictionPolicyMode = "lru_leaf_v1"
    max_pages: int | None = None
    require_explicit_namespace: bool = False

    def __post_init__(self) -> None:
        if self.mode not in ("none", "radix"):
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                f"unsupported prefix_index mode: {self.mode}",
                details={"field": "mode"},
            )
        if self.eviction_policy not in ("none", "lru_leaf_v1"):
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                f"unsupported eviction_policy: {self.eviction_policy}",
                details={"field": "eviction_policy"},
            )
        if self.max_pages is not None and (type(self.max_pages) is not int or self.max_pages < 1):
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "max_pages must be None or a positive integer",
                details={"field": "max_pages"},
            )
        if type(self.require_explicit_namespace) is not bool:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "require_explicit_namespace must be bool",
                details={"field": "require_explicit_namespace"},
            )


@dataclass(frozen=True, slots=True)
class PrefixReuseCounts:
    """Exact page-aligned prefix reuse and forced-recompute breakdown."""

    prompt_len: int
    matched_tokens: int
    matched_aligned_tokens: int
    reused_tokens: int
    forced_recompute_tokens: int
    locally_computed_tokens: int
    is_generation: bool


def compute_prefix_reuse_counts(
    prompt_len: int,
    matched_tokens: int,
    page_size_tokens: int,
    *,
    is_generation: bool = True,
) -> PrefixReuseCounts:
    """Compute page-aligned reused tokens and full-hit forced recompute boundary."""
    if type(prompt_len) is not int or prompt_len < 0:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "prompt_len must be a nonnegative integer")
    if type(matched_tokens) is not int or matched_tokens < 0:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "matched_tokens must be a nonnegative integer")
    if type(page_size_tokens) is not int or page_size_tokens < 1:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "page_size_tokens must be a positive integer")
    if type(is_generation) is not bool:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "is_generation must be bool")

    matched_aligned = (min(matched_tokens, prompt_len) // page_size_tokens) * page_size_tokens
    reusable_cap = ((max(0, prompt_len - 1) // page_size_tokens) * page_size_tokens) if is_generation else matched_aligned
    reused = min(matched_aligned, reusable_cap)
    forced_recompute = max(0, matched_aligned - reused)
    locally_computed = prompt_len - reused
    return PrefixReuseCounts(
        prompt_len=prompt_len,
        matched_tokens=matched_tokens,
        matched_aligned_tokens=matched_aligned,
        reused_tokens=reused,
        forced_recompute_tokens=forced_recompute,
        locally_computed_tokens=locally_computed,
        is_generation=is_generation,
    )


@dataclass(frozen=True, slots=True)
class SnapshotTrieNode:
    """Immutable radix node captured inside PrefixIndexSnapshot for pure matching."""

    extent_id: str
    opaque_path_id: str
    tokens: tuple[int, ...]
    handles: tuple[PageHandleV1, ...]
    children: Mapping[tuple[int, ...], SnapshotTrieNode]


@dataclass(frozen=True, slots=True)
class PrefixExtentSnapshot:
    """Pure read-only extent snapshot excluding raw token IDs and raw namespace/salt."""

    extent_id: str
    opaque_path_id: str
    handles: tuple[PageHandleV1, ...]
    token_count: int
    pool_identity_digest: str
    tokenizer_revision: str
    input_template_digest: str
    opaque_namespace: str
    is_leaf: bool
    lru_seq: int
    ownership: CacheOwnershipV1

    def to_dict(self) -> dict[str, Any]:
        return {
            "extent_id": self.extent_id,
            "opaque_path_id": self.opaque_path_id,
            "handles": [h.to_dict() for h in self.handles],
            "token_count": self.token_count,
            "pool_identity_digest": self.pool_identity_digest,
            "tokenizer_revision": self.tokenizer_revision,
            "input_template_digest": self.input_template_digest,
            "opaque_namespace": self.opaque_namespace,
            "is_leaf": self.is_leaf,
            "lru_seq": self.lru_seq,
            "ownership": self.ownership.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class PrefixIndexSnapshot:
    """Immutable point-in-time view of the prefix index."""

    index_version: int
    page_size_tokens: int
    max_pages: int
    cached_pages: int
    extents: tuple[PrefixExtentSnapshot, ...]
    _scope_tries: Mapping[tuple[str, str, str, str, str], Mapping[tuple[int, ...], SnapshotTrieNode]] = field(
        default_factory=dict,
        repr=False,
        compare=False,
    )


@dataclass(frozen=True, slots=True)
class PrefixMatchResult:
    """Pure result of matching a PrefixKeyV1 against a PrefixIndexSnapshot."""

    matched_tokens: int
    matched_extent_ids: tuple[str, ...]
    matched_handles: tuple[PageHandleV1, ...]
    opaque_path_ids: tuple[str, ...]
    expected_index_version: int
    pool_identity_digest: str
    opaque_namespace: str


@dataclass(frozen=True, slots=True)
class EvictionIntentV1:
    """Pure eviction candidate selected from a PrefixIndexSnapshot."""

    extent_id: str
    opaque_path_id: str
    expected_index_version: int
    expected_cache_owner: str
    handles: tuple[PageHandleV1, ...]
    lru_seq: int
    reason: str


@dataclass(frozen=True, slots=True)
class InsertOutcome:
    """Result of a transactional prefix insertion."""

    status: InsertStatus
    extent_id: str | None = None
    opaque_path_id: str | None = None
    handles: tuple[PageHandleV1, ...] = ()
    already_indexed_pages: int = 0
    inserted_pages: int = 0
    index_version_before: int = 0
    index_version_after: int = 0
    ownership_before: dict[str, Any] | None = None
    ownership_after: dict[str, Any] | None = None
    reason: str = ""


@dataclass(frozen=True, slots=True)
class EvictResult:
    """Result of a 4-stage linearized leaf eviction."""

    evicted: bool
    stage_reached: int
    reason: str
    extent_id: str
    opaque_path_id: str
    handles: tuple[PageHandleV1, ...] = ()
    old_epochs: tuple[int, ...] = ()
    new_epochs: tuple[int, ...] = ()
    index_version_before: int = 0
    index_version_after: int = 0
    ownership_before: dict[str, Any] | None = None
    ownership_after: dict[str, Any] | None = None
    recovered_via: str | None = None


class PrefixIndex(Protocol):
    """Protocol for pure lookup/eviction-selection over prefix cache indices."""

    @property
    def index_version(self) -> int: ...

    @property
    def page_size_tokens(self) -> int: ...

    def snapshot(self) -> PrefixIndexSnapshot: ...

    def match(self, key: PrefixKeyV1, snapshot: PrefixIndexSnapshot) -> PrefixMatchResult: ...

    def select_evictions(
        self,
        snapshot: PrefixIndexSnapshot,
        *,
        required_pages: int,
        reason: str,
        excluded_extent_ids: frozenset[str] = frozenset(),
    ) -> tuple[EvictionIntentV1, ...]: ...
