"""Reference no-op prefix index that always misses and holds zero cache state."""

from __future__ import annotations

from illm.domain.errors import ErrorCode, IllmError
from illm.prefix_cache.identity import PrefixKeyV1
from illm.prefix_cache.protocol import (
    EvictionIntentV1,
    PrefixIndexSnapshot,
    PrefixMatchResult,
)


class NoPrefixIndex:
    """Stateless reference PrefixIndex implementation when prefix caching is disabled."""

    def __init__(self, *, page_size_tokens: int = 1) -> None:
        if type(page_size_tokens) is not int or page_size_tokens < 1:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "page_size_tokens must be a positive integer",
                details={"field": "page_size_tokens"},
            )
        self._page_size_tokens = page_size_tokens

    @property
    def index_version(self) -> int:
        return 0

    @property
    def page_size_tokens(self) -> int:
        return self._page_size_tokens

    def snapshot(self) -> PrefixIndexSnapshot:
        return PrefixIndexSnapshot(
            index_version=0,
            page_size_tokens=self._page_size_tokens,
            max_pages=0,
            cached_pages=0,
            extents=(),
        )

    def match(self, key: PrefixKeyV1, snapshot: PrefixIndexSnapshot) -> PrefixMatchResult:
        return PrefixMatchResult(
            matched_tokens=0,
            matched_extent_ids=(),
            matched_handles=(),
            opaque_path_ids=(),
            expected_index_version=snapshot.index_version,
            pool_identity_digest=key.pool_identity_digest,
            opaque_namespace=key.opaque_namespace,
        )

    def select_evictions(
        self,
        snapshot: PrefixIndexSnapshot,
        *,
        required_pages: int,
        reason: str,
        excluded_extent_ids: frozenset[str] = frozenset(),
    ) -> tuple[EvictionIntentV1, ...]:
        return ()
