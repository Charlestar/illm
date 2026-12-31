"""Compressed exact page-aligned RadixPrefixIndex (torch-free, time-free)."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Literal, Sequence

from illm.domain.errors import ErrorCode, IllmError
from illm.model.spec import ModelError
from illm.prefix_cache.identity import PrefixKeyV1
from illm.prefix_cache.ownership import CacheOwnershipV1
from illm.prefix_cache.protocol import (
    EvictionIntentV1,
    EvictResult,
    InsertOutcome,
    PrefixExtentSnapshot,
    PrefixIndexSnapshot,
    PrefixMatchResult,
    SnapshotTrieNode,
)

if TYPE_CHECKING:
    from illm.executor.fence import CompletionFence
    from illm.kv_cache.paged import PageHandleV1, PagedKVStore


_ScopeKey = tuple[str, str, str, str, str]
RecoveryMode = Literal["finish_forward", "quarantine_fail_stop"]


def _scope_key(key: PrefixKeyV1) -> _ScopeKey:
    return (
        key.pool_identity_digest,
        key.tokenizer_revision,
        key.input_template_digest,
        key.namespace,
        key.namespace_salt,
    )


@dataclass(slots=True)
class _RadixNode:
    extent_id: str
    opaque_path_id: str
    tokens: tuple[int, ...]
    handles: tuple[PageHandleV1, ...]
    cache_owner: str
    lru_seq: int
    pool_identity_digest: str
    tokenizer_revision: str
    input_template_digest: str
    opaque_namespace: str
    parent: _RadixNode | None = None
    children: dict[tuple[int, ...], _RadixNode] = field(default_factory=dict)


class RadixPrefixIndex:
    """Thread-safe compressed radix prefix index with version-checked transactions."""

    def __init__(
        self,
        *,
        page_size_tokens: int,
        max_pages: int,
        store: PagedKVStore | None = None,
    ) -> None:
        if type(page_size_tokens) is not int or page_size_tokens < 1:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "page_size_tokens must be a positive integer",
                details={"field": "page_size_tokens"},
            )
        if type(max_pages) is not int or max_pages < 1:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "max_pages must be a positive integer",
                details={"field": "max_pages"},
            )
        self._page_size_tokens = page_size_tokens
        self._max_pages = max_pages
        self._store: PagedKVStore | None = store
        self._lock = threading.RLock()
        self._index_version = 0
        self._next_extent_seq = 0
        self._next_path_seq = 0
        self._next_lru_seq = 0
        self._roots: dict[_ScopeKey, dict[tuple[int, ...], _RadixNode]] = {}
        self._extents_by_id: dict[str, tuple[_ScopeKey, _RadixNode]] = {}

    @property
    def index_version(self) -> int:
        with self._lock:
            return self._index_version

    @property
    def page_size_tokens(self) -> int:
        return self._page_size_tokens

    @property
    def max_pages(self) -> int:
        return self._max_pages

    @property
    def cached_pages(self) -> int:
        with self._lock:
            return sum(len(node.handles) for _, node in self._extents_by_id.values())

    @property
    def extent_count(self) -> int:
        with self._lock:
            return len(self._extents_by_id)

    def _bind_store(self, store: PagedKVStore) -> None:
        if store.layout.page_size_tokens != self._page_size_tokens:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "PagedKVStore page_size_tokens disagrees with RadixPrefixIndex",
            )
        if self._store is None:
            self._store = store
        elif self._store is not store:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "RadixPrefixIndex is bound to a different PagedKVStore",
            )

    def _alloc_extent_id(self) -> str:
        self._next_extent_seq += 1
        return f"ext-{self._next_extent_seq:04d}"

    def _alloc_path_id(self) -> str:
        self._next_path_seq += 1
        return f"path-{self._next_path_seq:04d}"

    def _aggregate_ownership(self, node: _RadixNode) -> CacheOwnershipV1:
        store = self._store
        if store is None or store._closed:
            return CacheOwnershipV1(
                request_lease_count=0,
                inflight_reader_writer_count=0,
                cache_indexed=True,
                cache_owner=node.cache_owner,
            )
        lease_reqs: set[str] = set()
        ticket_ids: set[str] = set()
        all_indexed = True
        owner_matches = True
        for handle in node.handles:
            rec = store.allocator._records[handle.page_id]
            lease_reqs.update(rec.request_leases.keys())
            ticket_ids.update(rec.inflight_tickets.keys())
            if not rec.cache_indexed:
                all_indexed = False
            if rec.cache_owner != node.cache_owner:
                owner_matches = False
        return CacheOwnershipV1(
            request_lease_count=len(lease_reqs),
            inflight_reader_writer_count=len(ticket_ids),
            cache_indexed=all_indexed,
            cache_owner=node.cache_owner if owner_matches else None,
        )

    def _freeze_children(
        self,
        children: dict[tuple[int, ...], _RadixNode],
        extents_out: list[PrefixExtentSnapshot],
    ) -> dict[tuple[int, ...], SnapshotTrieNode]:
        frozen: dict[tuple[int, ...], SnapshotTrieNode] = {}
        for key_page, node in children.items():
            frozen_children = self._freeze_children(node.children, extents_out)
            extents_out.append(
                PrefixExtentSnapshot(
                    extent_id=node.extent_id,
                    opaque_path_id=node.opaque_path_id,
                    handles=node.handles,
                    token_count=len(node.tokens),
                    pool_identity_digest=node.pool_identity_digest,
                    tokenizer_revision=node.tokenizer_revision,
                    input_template_digest=node.input_template_digest,
                    opaque_namespace=node.opaque_namespace,
                    is_leaf=len(node.children) == 0,
                    lru_seq=node.lru_seq,
                    ownership=self._aggregate_ownership(node),
                )
            )
            frozen[key_page] = SnapshotTrieNode(
                extent_id=node.extent_id,
                opaque_path_id=node.opaque_path_id,
                tokens=node.tokens,
                handles=node.handles,
                children=frozen_children,
            )
        return frozen

    def snapshot(self) -> PrefixIndexSnapshot:
        """Return an immutable point-in-time snapshot without mutating index or LRU state."""
        with self._lock:
            extents_out: list[PrefixExtentSnapshot] = []
            scope_tries: dict[_ScopeKey, dict[tuple[int, ...], SnapshotTrieNode]] = {}
            for scope_key, root_children in self._roots.items():
                if root_children:
                    scope_tries[scope_key] = self._freeze_children(root_children, extents_out)
            extents_out.sort(key=lambda item: (item.lru_seq, item.extent_id))
            cached_pages = sum(len(ext.handles) for ext in extents_out)
            return PrefixIndexSnapshot(
                index_version=self._index_version,
                page_size_tokens=self._page_size_tokens,
                max_pages=self._max_pages,
                cached_pages=cached_pages,
                extents=tuple(extents_out),
                _scope_tries=scope_tries,
            )

    def match(self, key: PrefixKeyV1, snapshot: PrefixIndexSnapshot) -> PrefixMatchResult:
        """Pure page-aligned exact prefix match against an immutable PrefixIndexSnapshot."""
        page_size = snapshot.page_size_tokens
        aligned_tokens = (len(key.token_ids) // page_size) * page_size
        scope_key = _scope_key(key)
        cur_children = snapshot._scope_tries.get(scope_key)
        if not cur_children or aligned_tokens < page_size:
            return PrefixMatchResult(
                matched_tokens=0,
                matched_extent_ids=(),
                matched_handles=(),
                opaque_path_ids=(),
                expected_index_version=snapshot.index_version,
                pool_identity_digest=key.pool_identity_digest,
                opaque_namespace=key.opaque_namespace,
            )

        matched_extent_ids: list[str] = []
        opaque_path_ids: list[str] = []
        matched_handles: list[PageHandleV1] = []
        pos = 0
        while pos < aligned_tokens:
            first_page = key.token_ids[pos : pos + page_size]
            snode = cur_children.get(first_page)
            if snode is None:
                break
            node_pages = len(snode.handles)
            common_pages = 0
            for p_idx in range(node_pages):
                tok_start = pos + p_idx * page_size
                if tok_start + page_size > aligned_tokens:
                    break
                if snode.tokens[p_idx * page_size : (p_idx + 1) * page_size] == key.token_ids[tok_start : tok_start + page_size]:
                    common_pages += 1
                else:
                    break
            if common_pages == 0:
                break
            matched_extent_ids.append(snode.extent_id)
            opaque_path_ids.append(snode.opaque_path_id)
            matched_handles.extend(snode.handles[:common_pages])
            pos += common_pages * page_size
            if common_pages < node_pages:
                break
            cur_children = snode.children

        return PrefixMatchResult(
            matched_tokens=pos,
            matched_extent_ids=tuple(matched_extent_ids),
            matched_handles=tuple(matched_handles),
            opaque_path_ids=tuple(opaque_path_ids),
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
        """Pure LRU leaf selection over PrefixIndexSnapshot."""
        if required_pages <= 0:
            return ()
        candidates = [
            ext
            for ext in snapshot.extents
            if ext.extent_id not in excluded_extent_ids
            and ext.is_leaf
            and ext.ownership.request_lease_count == 0
            and ext.ownership.inflight_reader_writer_count == 0
            and ext.ownership.cache_indexed
            and ext.ownership.cache_owner is not None
        ]
        candidates.sort(key=lambda ext: (ext.lru_seq, ext.extent_id))
        intents: list[EvictionIntentV1] = []
        covered_pages = 0
        for ext in candidates:
            assert ext.ownership.cache_owner is not None
            intents.append(
                EvictionIntentV1(
                    extent_id=ext.extent_id,
                    opaque_path_id=ext.opaque_path_id,
                    expected_index_version=snapshot.index_version,
                    expected_cache_owner=ext.ownership.cache_owner,
                    handles=ext.handles,
                    lru_seq=ext.lru_seq,
                    reason=reason,
                )
            )
            covered_pages += len(ext.handles)
            if covered_pages >= required_pages:
                break
        return tuple(intents)

    def _split_node_at_page(
        self,
        scope_key: _ScopeKey,
        node: _RadixNode,
        split_pages: int,
        store: PagedKVStore,
    ) -> _RadixNode:
        page_size = self._page_size_tokens
        if not 1 <= split_pages < len(node.handles):
            raise IllmError(ErrorCode.INTERNAL, "invalid split_pages for radix node split")
        split_tok = split_pages * page_size
        new_ext_id = self._alloc_extent_id()
        new_path_id = self._alloc_path_id()
        suffix_handles = node.handles[split_pages:]
        suffix_tokens = node.tokens[split_tok:]
        suffix_owner = f"extent:{new_ext_id}"

        suffix_node = _RadixNode(
            extent_id=new_ext_id,
            opaque_path_id=new_path_id,
            tokens=suffix_tokens,
            handles=suffix_handles,
            cache_owner=suffix_owner,
            lru_seq=node.lru_seq,
            pool_identity_digest=node.pool_identity_digest,
            tokenizer_revision=node.tokenizer_revision,
            input_template_digest=node.input_template_digest,
            opaque_namespace=node.opaque_namespace,
            parent=node,
            children=node.children,
        )
        for child in suffix_node.children.values():
            child.parent = suffix_node

        node.tokens = node.tokens[:split_tok]
        node.handles = node.handles[:split_pages]
        node.children = {suffix_tokens[:page_size]: suffix_node}

        for handle in suffix_handles:
            rec = store.allocator._records[handle.page_id]
            rec.cache_owner = suffix_owner
            rec.cache_indexed = True

        self._extents_by_id[new_ext_id] = (scope_key, suffix_node)
        self._index_version += 1
        return suffix_node

    def acquire(
        self,
        key: PrefixKeyV1,
        request_id: str,
        request_lease_id: str,
        expected_index_version: int,
        matched_extent_ids: tuple[str, ...],
        store: PagedKVStore,
        *,
        reusable_pages: int,
    ) -> tuple[bool, tuple[PageHandleV1, ...], tuple[str, ...], int, str]:
        """Version-checked atomic request lease acquisition with mid-node split support."""
        if not isinstance(request_id, str) or not request_id:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "request_id must be a nonempty string")
        if not isinstance(request_lease_id, str) or not request_lease_id:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "request_lease_id must be a nonempty string")
        if type(reusable_pages) is not int or reusable_pages < 1:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "reusable_pages must be a positive integer")
        page_size = self._page_size_tokens
        if len(key.token_ids) < reusable_pages * page_size:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "key.token_ids shorter than reusable_pages * page_size_tokens",
            )

        with self._lock:
            self._bind_store(store)
            if self._index_version != expected_index_version:
                return False, (), (), self._index_version, "STALE_INDEX_VERSION"

            scope_key = _scope_key(key)
            cur_children = self._roots.get(scope_key)
            if not cur_children:
                return False, (), (), self._index_version, "STALE_INDEX_VERSION"

            pos = 0
            remaining_pages = reusable_pages
            path_nodes: list[_RadixNode] = []
            last_node_needed_pages = 0
            while remaining_pages > 0:
                first_page = key.token_ids[pos : pos + page_size]
                node = cur_children.get(first_page)
                if node is None:
                    return False, (), (), self._index_version, "STALE_INDEX_VERSION"
                node_pages = len(node.handles)
                take_pages = min(remaining_pages, node_pages)
                if node.tokens[: take_pages * page_size] != key.token_ids[pos : pos + take_pages * page_size]:
                    return False, (), (), self._index_version, "STALE_INDEX_VERSION"
                path_nodes.append(node)
                pos += take_pages * page_size
                remaining_pages -= take_pages
                last_node_needed_pages = take_pages
                cur_children = node.children

            if len(matched_extent_ids) < len(path_nodes) or tuple(n.extent_id for n in path_nodes) != matched_extent_ids[: len(path_nodes)]:
                return False, (), (), self._index_version, "STALE_INDEX_VERSION"

            for n_idx, node in enumerate(path_nodes):
                for h_idx, handle in enumerate(node.handles):
                    try:
                        rec = store.allocator.validate_handle(handle, expected_state="ALLOCATED")
                    except ModelError:
                        return False, (), (), self._index_version, "STALE_INDEX_VERSION"
                    if not rec.cache_indexed or rec.cache_owner != node.cache_owner:
                        return False, (), (), self._index_version, "STALE_INDEX_VERSION"
                    if n_idx < len(path_nodes) - 1 or h_idx < last_node_needed_pages:
                        existing = rec.request_leases.get(request_id)
                        if existing is not None:
                            return False, (), (), self._index_version, "DUPLICATE_REQUEST_LEASE"

            last_node = path_nodes[-1]
            if last_node_needed_pages < len(last_node.handles):
                self._split_node_at_page(scope_key, last_node, last_node_needed_pages, store)

            prefix_handles = tuple(h for node in path_nodes for h in node.handles)
            acquired_extent_ids = tuple(node.extent_id for node in path_nodes)
            for handle in prefix_handles:
                store.allocator._records[handle.page_id].request_leases[request_id] = request_lease_id
            for node in path_nodes:
                self._next_lru_seq += 1
                node.lru_seq = self._next_lru_seq
            return True, prefix_handles, acquired_extent_ids, self._index_version, "ACQUIRED"

    def insert_prefix(
        self,
        key: PrefixKeyV1,
        handles: tuple[PageHandleV1, ...],
        store: PagedKVStore,
        *,
        expected_index_version: int | None = None,
        fault_hook: Callable[[str], None] | None = None,
    ) -> InsertOutcome:
        """Two-phase install-and-publish of complete uncommitted page extents."""
        page_size = self._page_size_tokens
        if not isinstance(handles, tuple) or not handles:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "insert_prefix requires a nonempty tuple of PageHandleV1")
        if len(key.token_ids) != len(handles) * page_size:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "insert_prefix key.token_ids length must equal len(handles) * page_size_tokens",
            )

        with self._lock:
            self._bind_store(store)
            ver_before = self._index_version
            if expected_index_version is not None and self._index_version != expected_index_version:
                return InsertOutcome(
                    status="STALE_INDEX_VERSION",
                    index_version_before=ver_before,
                    index_version_after=self._index_version,
                    reason="STALE_INDEX_VERSION",
                )

            scope_key = _scope_key(key)
            root_children = self._roots.get(scope_key)
            cur_children = root_children
            parent_node: _RadixNode | None = None
            split_target: tuple[_RadixNode, int] | None = None
            k_pages = 0
            total_pages = len(handles)

            while cur_children and k_pages < total_pages:
                pos = k_pages * page_size
                first_page = key.token_ids[pos : pos + page_size]
                node = cur_children.get(first_page)
                if node is None:
                    break
                node_pages = len(node.handles)
                common_pages = 0
                for p_idx in range(node_pages):
                    if k_pages + p_idx >= total_pages:
                        break
                    k_slice = key.token_ids[(k_pages + p_idx) * page_size : (k_pages + p_idx + 1) * page_size]
                    n_slice = node.tokens[p_idx * page_size : (p_idx + 1) * page_size]
                    if k_slice == n_slice:
                        common_pages += 1
                    else:
                        break
                if common_pages == 0:
                    break
                if common_pages < node_pages:
                    split_target = (node, common_pages)
                    k_pages += common_pages
                    parent_node = node
                    break
                k_pages += node_pages
                parent_node = node
                cur_children = node.children

            if k_pages == total_pages:
                return InsertOutcome(
                    status="ALREADY_INDEXED",
                    already_indexed_pages=k_pages,
                    inserted_pages=0,
                    index_version_before=ver_before,
                    index_version_after=self._index_version,
                    reason="ALREADY_INDEXED",
                )

            suffix_handles = handles[k_pages:]
            suffix_tokens = key.token_ids[k_pages * page_size :]
            for handle in suffix_handles:
                rec = store.allocator.validate_handle(handle, expected_state="ALLOCATED")
                if rec.cache_indexed or rec.cache_owner is not None:
                    raise ModelError(
                        "EXECUTION_STATE_UNKNOWN",
                        "cannot insert page that already has cache_owner or cache_indexed=True",
                    )
                if rec.owner_request_id is not None and rec.owner_request_id in store._tables:
                    tbl = store._tables[rec.owner_request_id]
                    if tbl.active_lease is not None and any(
                        slot.handle.page_id == handle.page_id for slot in tbl.active_lease.write_slots
                    ):
                        raise ModelError(
                            "EXECUTION_STATE_UNKNOWN",
                            "cannot insert page with unresolved active write lease",
                        )
                reader_fences = store.allocator._active_reader_fences.get(handle.page_id, ())
                if any(f.is_complete() is not True for f in reader_fences):
                    raise ModelError(
                        "EXECUTION_STATE_UNKNOWN",
                        "cannot insert page with unresolved reader fence",
                    )
                if any(kind in ("write", "read_write") for kind in rec.inflight_tickets.values()):
                    raise ModelError(
                        "EXECUTION_STATE_UNKNOWN",
                        "cannot insert page with unresolved inflight write ticket",
                    )

            current_cached = sum(len(n.handles) for _, n in self._extents_by_id.values())
            if current_cached + len(suffix_handles) > self._max_pages:
                return InsertOutcome(
                    status="SKIPPED_CAPACITY",
                    already_indexed_pages=k_pages,
                    inserted_pages=0,
                    index_version_before=ver_before,
                    index_version_after=self._index_version,
                    reason="CAPACITY_EXCEEDED",
                )

            new_ext_id = self._alloc_extent_id()
            new_path_id = self._alloc_path_id()
            cache_owner = f"extent:{new_ext_id}"
            ownership_before = store.allocator.ownership_snapshot(suffix_handles[0].page_id).to_dict()
            prev_owners = [store.allocator._records[h.page_id].owner_request_id for h in suffix_handles]

            # Phase 1: install cache_owner and clear owner_request_id so published pages are strictly read-only.
            for handle in suffix_handles:
                rec = store.allocator._records[handle.page_id]
                rec.cache_owner = cache_owner
                rec.owner_request_id = None

            try:
                if fault_hook is not None:
                    fault_hook("after_install_owner")
            except BaseException:
                for handle, prev_owner in zip(suffix_handles, prev_owners):
                    rec = store.allocator._records[handle.page_id]
                    rec.cache_owner = None
                    rec.owner_request_id = prev_owner
                raise

            # Phase 2: split if diverging mid-node, publish in radix tree, and mark cache_indexed=True.
            if split_target is not None:
                self._split_node_at_page(scope_key, split_target[0], split_target[1], store)
            if root_children is None:
                root_children = self._roots.setdefault(scope_key, {})
            self._next_lru_seq += 1
            new_node = _RadixNode(
                extent_id=new_ext_id,
                opaque_path_id=new_path_id,
                tokens=suffix_tokens,
                handles=suffix_handles,
                cache_owner=cache_owner,
                lru_seq=self._next_lru_seq,
                pool_identity_digest=key.pool_identity_digest,
                tokenizer_revision=key.tokenizer_revision,
                input_template_digest=key.input_template_digest,
                opaque_namespace=key.opaque_namespace,
                parent=parent_node,
            )
            target_children = root_children if parent_node is None else parent_node.children
            target_children[suffix_tokens[:page_size]] = new_node
            self._extents_by_id[new_ext_id] = (scope_key, new_node)
            for handle in suffix_handles:
                store.allocator._records[handle.page_id].cache_indexed = True
            self._index_version += 1
            ownership_after = store.allocator.ownership_snapshot(suffix_handles[0].page_id).to_dict()

            return InsertOutcome(
                status="INSERTED",
                extent_id=new_ext_id,
                opaque_path_id=new_path_id,
                handles=suffix_handles,
                already_indexed_pages=k_pages,
                inserted_pages=len(suffix_handles),
                index_version_before=ver_before,
                index_version_after=self._index_version,
                ownership_before=ownership_before,
                ownership_after=ownership_after,
                reason="INSERTED",
            )

    def evict_leaf(
        self,
        intent: EvictionIntentV1,
        store: PagedKVStore,
        *,
        fences: Sequence[CompletionFence] = (),
        fault_hook: Callable[[str], None] | None = None,
        recovery_mode: RecoveryMode = "quarantine_fail_stop",
    ) -> EvictResult:
        """4-stage linearized leaf eviction with irreversible Stage 2 index removal."""
        if recovery_mode not in ("finish_forward", "quarantine_fail_stop"):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, f"unsupported recovery_mode: {recovery_mode}")

        with self._lock:
            self._bind_store(store)
            ver_before = self._index_version

            # Stage 1: Validate (no mutations allowed on failure)
            if self._index_version != intent.expected_index_version:
                return EvictResult(
                    evicted=False,
                    stage_reached=1,
                    reason="STALE_INDEX_VERSION",
                    extent_id=intent.extent_id,
                    opaque_path_id=intent.opaque_path_id,
                    handles=intent.handles,
                    index_version_before=ver_before,
                    index_version_after=ver_before,
                )
            located = self._extents_by_id.get(intent.extent_id)
            if located is None:
                return EvictResult(
                    evicted=False,
                    stage_reached=1,
                    reason="MISSING_EXTENT",
                    extent_id=intent.extent_id,
                    opaque_path_id=intent.opaque_path_id,
                    handles=intent.handles,
                    index_version_before=ver_before,
                    index_version_after=ver_before,
                )
            scope_key, node = located
            if node.children:
                return EvictResult(
                    evicted=False,
                    stage_reached=1,
                    reason="NOT_A_LEAF",
                    extent_id=intent.extent_id,
                    opaque_path_id=intent.opaque_path_id,
                    handles=intent.handles,
                    index_version_before=ver_before,
                    index_version_after=ver_before,
                )
            if node.handles != intent.handles or node.cache_owner != intent.expected_cache_owner:
                return EvictResult(
                    evicted=False,
                    stage_reached=1,
                    reason="EXTENT_MISMATCH",
                    extent_id=intent.extent_id,
                    opaque_path_id=intent.opaque_path_id,
                    handles=intent.handles,
                    index_version_before=ver_before,
                    index_version_after=ver_before,
                )
            if any(fence.is_complete() is not True for fence in fences):
                return EvictResult(
                    evicted=False,
                    stage_reached=1,
                    reason="UNRESOLVED_FENCE",
                    extent_id=intent.extent_id,
                    opaque_path_id=intent.opaque_path_id,
                    handles=intent.handles,
                    index_version_before=ver_before,
                    index_version_after=ver_before,
                )
            for handle in intent.handles:
                try:
                    store.allocator.validate_handle(handle, expected_state="ALLOCATED")
                except ModelError:
                    return EvictResult(
                        evicted=False,
                        stage_reached=1,
                        reason="INVALID_HANDLE",
                        extent_id=intent.extent_id,
                        opaque_path_id=intent.opaque_path_id,
                        handles=intent.handles,
                        index_version_before=ver_before,
                        index_version_after=ver_before,
                    )
                reader_fences = store.allocator._active_reader_fences.get(handle.page_id, ())
                if any(f.is_complete() is not True for f in reader_fences):
                    return EvictResult(
                        evicted=False,
                        stage_reached=1,
                        reason="UNRESOLVED_FENCE",
                        extent_id=intent.extent_id,
                        opaque_path_id=intent.opaque_path_id,
                        handles=intent.handles,
                        index_version_before=ver_before,
                        index_version_after=ver_before,
                    )
                ownership = store.allocator.ownership_snapshot(handle.page_id)
                eligible, elig_reason = ownership.is_evictable_given_leaf(intent.expected_cache_owner)
                if not eligible:
                    return EvictResult(
                        evicted=False,
                        stage_reached=1,
                        reason=elig_reason,
                        extent_id=intent.extent_id,
                        opaque_path_id=intent.opaque_path_id,
                        handles=intent.handles,
                        index_version_before=ver_before,
                        index_version_after=ver_before,
                    )

            ownership_before = store.allocator.ownership_snapshot(intent.handles[0].page_id).to_dict()
            old_epochs = tuple(handle.allocation_epoch for handle in intent.handles)

            # Stage 2: Index Removal (Eviction Linearization Point - NO ROLLBACK ALLOWED)
            first_page = node.tokens[: self._page_size_tokens]
            if node.parent is not None:
                node.parent.children.pop(first_page, None)
            else:
                root_children = self._roots.get(scope_key)
                if root_children is not None:
                    root_children.pop(first_page, None)
                    if not root_children:
                        self._roots.pop(scope_key, None)
            self._extents_by_id.pop(intent.extent_id, None)
            self._index_version += 1
            ver_after = self._index_version

            # Stage 3: Clear cache_indexed then cache_owner
            recovered_via: str | None = None
            try:
                if fault_hook is not None:
                    fault_hook("before_clear_cache_owner")
                for handle in intent.handles:
                    store.allocator._records[handle.page_id].cache_indexed = False
                if fault_hook is not None:
                    fault_hook("after_clear_cache_indexed")
                for handle in intent.handles:
                    store.allocator._records[handle.page_id].cache_owner = None
            except BaseException:
                if recovery_mode == "finish_forward":
                    for handle in intent.handles:
                        rec = store.allocator._records[handle.page_id]
                        rec.cache_indexed = False
                        rec.cache_owner = None
                    recovered_via = "finish_forward"
                else:
                    store.allocator.quarantine_pages(intent.handles)
                    raise

            # Stage 4: Allocator release -> PENDING_FREE -> fence -> allocation_epoch++ -> FREE
            for handle in intent.handles:
                rec = store.allocator._records[handle.page_id]
                if rec.request_leases or rec.inflight_tickets:
                    store.allocator.quarantine_pages(intent.handles)
                    raise ModelError(
                        "EXECUTION_STATE_UNKNOWN",
                        "lease or inflight ticket appeared during Stage 4 eviction",
                    )

            store.allocator._move_to_pending_free(intent.handles, tuple(fences))
            store.allocator.reclaim_completed()
            new_epochs = tuple(store.allocator.page_epoch(handle.page_id) for handle in intent.handles)
            ownership_after = store.allocator.ownership_snapshot(intent.handles[0].page_id).to_dict()

            return EvictResult(
                evicted=True,
                stage_reached=4,
                reason="RECOVERED_FINISH_FORWARD" if recovered_via else "EVICTED",
                extent_id=intent.extent_id,
                opaque_path_id=intent.opaque_path_id,
                handles=intent.handles,
                old_epochs=old_epochs,
                new_epochs=new_epochs,
                index_version_before=ver_before,
                index_version_after=ver_after,
                ownership_before=ownership_before,
                ownership_after=ownership_after,
                recovered_via=recovered_via,
            )
