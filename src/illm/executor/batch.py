"""Synchronous batched eager executor for V0.3 homogeneous decode/prefill groups."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Sequence, cast

import torch
from torch import Tensor

from illm.domain.errors import EmergencyAbandon
from illm.executor.eager import ExecutorResourceStatus
from illm.executor.fence import CompletionFence, ImmediateFence, record_completion_fence
from illm.executor.graph import GraphExecutor, GraphInstance
from illm.kv_cache.contiguous import ContiguousSlotPool, KVWriteLease
from illm.kv_cache.paged import PagedKVStore, PagedWriteLease
from illm.model.incremental import IncrementalDecoder
from illm.model.loader import LoadedModel
from illm.model.paged_attention import (
    AttentionPlanV1,
    AttentionPlanV2,
    ChunkRangeProtocol,
    build_attention_plan_v1,
    build_attention_plan_v2,
)
from illm.model.spec import ModelError
from illm.optimization.adapter import OptimizationDecision


GroupKind = Literal["decode", "full_prefill", "mixed"]
GroupState = Literal["prepared", "launched", "resolved", "committed", "aborted"]


@dataclass(slots=True)
class PreparedGroup:
    """Prepared homogeneous or mixed batch buffers and KV leases before launch."""

    group_id: str
    kind: GroupKind
    request_ids: tuple[str, ...]
    query_lengths: tuple[int, ...]
    leases: tuple[KVWriteLease | PagedWriteLease, ...]
    input_ids: Tensor
    position_ids: Tensor
    attention_mask: Tensor
    expected_snapshot_version: int
    attention_plan: AttentionPlanV1 | None = None
    attention_plan_v2: AttentionPlanV2 | None = None
    chunk_specs: tuple[Any, ...] = ()
    logits: Tensor | None = None
    fence: CompletionFence | None = None
    state: GroupState = "prepared"
    host_logits: tuple[tuple[float, ...], ...] | None = None
    resolved_rows: dict[int, tuple[float, ...]] = field(default_factory=dict)
    execution_decision: OptimizationDecision | None = None
    graph_instance: GraphInstance | None = None
    aborted_suffix_handles: dict[str, tuple[Any, ...]] = field(default_factory=dict)


@dataclass(slots=True)
class PreparedBatch:
    """Container for one step's ordered decode, full-prefill, and/or mixed groups."""

    step_id: int
    snapshot_version: int
    decode_group: PreparedGroup | None
    prefill_group: PreparedGroup | None
    mixed_group: PreparedGroup | None = None

    @property
    def groups(self) -> tuple[PreparedGroup, ...]:
        items: list[PreparedGroup] = []
        if self.decode_group is not None:
            items.append(self.decode_group)
        if self.prefill_group is not None:
            items.append(self.prefill_group)
        if self.mixed_group is not None:
            items.append(self.mixed_group)
        return tuple(items)


@dataclass(slots=True)
class _QuarantinedBatch:
    resource_refs: tuple[object, ...]
    has_input: bool
    has_output: bool
    kv_write_leases: int
    kv_staged_tokens: int


class BatchedEagerExecutor:
    """Executes homogeneous full-prefill and decode batches over ContiguousSlotPool or PagedKVStore."""

    def __init__(
        self,
        loaded: LoadedModel,
        pool: ContiguousSlotPool | PagedKVStore,
        incremental: IncrementalDecoder,
        *,
        graph_executor: GraphExecutor | None = None,
    ) -> None:
        self.loaded = loaded
        self.pool = pool
        self.incremental = incremental
        self.graph_executor = graph_executor
        self._device = loaded.reference.canonical_weight("model.embed_tokens.weight").device
        self._dtype = loaded.reference.canonical_weight("model.embed_tokens.weight").dtype
        self._active_groups: dict[str, PreparedGroup] = {}
        self._quarantined: list[_QuarantinedBatch] = []
        self._unhealthy = False
        self._closed = False

    def _wrap_fence(self, fence: CompletionFence) -> CompletionFence:
        """Testing seam for delayed or unknown completion fences."""
        return fence

    def active_group_for(self, request_id: str) -> PreparedGroup | None:
        for group in self._active_groups.values():
            if request_id in group.request_ids:
                return group
        return None

    def has_unresolved_fence_for(self, request_id: str) -> bool:
        group = self.active_group_for(request_id)
        if group is None:
            return False
        if group.state == "launched":
            return group.fence is None or group.fence.is_complete() is not True
        return group.state == "prepared"

    def _require_healthy(self) -> None:
        if self._closed:
            raise ModelError("INVALID_ARGUMENT", "batched executor is closed")
        if self._unhealthy:
            raise ModelError("EXECUTION_STATE_UNKNOWN", "batched executor is fail-stopped")

    def prepare_group(
        self,
        *,
        group_id: str,
        kind: GroupKind,
        request_ids: tuple[str, ...],
        contexts: Sequence[tuple[int, ...]],
        snapshot_version: int,
    ) -> PreparedGroup:
        self._require_healthy()
        if kind == "mixed":
            raise ModelError("INVALID_ARGUMENT", "mixed groups must be prepared via prepare_mixed_group")
        if not request_ids or len(request_ids) != len(contexts):
            raise ModelError("INVALID_ARGUMENT", "batch group request_ids and contexts mismatch")
        if group_id in self._active_groups:
            raise ModelError("INVALID_ARGUMENT", f"duplicate active group_id: {group_id}")

        leases: list[KVWriteLease | PagedWriteLease] = []
        query_tokens_list: list[tuple[int, ...]] = []
        is_paged = isinstance(self.pool, PagedKVStore)
        try:
            for req_id, context in zip(request_ids, contexts):
                if isinstance(self.pool, PagedKVStore):
                    table = self.pool.table_for(req_id)
                    before = table.valid_tokens
                    committed = table.committed_token_ids
                    if kind == "decode":
                        if before < 1 or len(context) != before + 1 or context[:before] != committed:
                            raise ModelError(
                                "INVALID_ARGUMENT",
                                "batched decode context must equal committed KV prefix plus one token",
                            )
                        q_tokens = context[before:]
                    else:
                        if before != 0 or not context:
                            raise ModelError(
                                "INVALID_ARGUMENT",
                                "batched full_prefill requires empty page table and nonempty prompt",
                            )
                        q_tokens = context
                    lease: KVWriteLease | PagedWriteLease = self.pool.begin_write(table, q_tokens)
                else:
                    slot = self.pool.slot_for(req_id)
                    before = slot.store.valid_tokens
                    if kind == "decode":
                        if before < 1 or len(context) != before + 1 or context[:before] != slot.store.committed_token_ids:
                            raise ModelError(
                                "INVALID_ARGUMENT",
                                "batched decode context must equal committed KV prefix plus one token",
                            )
                        q_tokens = context[before:]
                    else:
                        if before != 0 or not context:
                            raise ModelError(
                                "INVALID_ARGUMENT",
                                "batched full_prefill requires empty contiguous slot and nonempty prompt",
                            )
                        q_tokens = context
                    lease = slot.store.begin_append(q_tokens)
                leases.append(lease)
                query_tokens_list.append(q_tokens)

            batch_size = len(request_ids)
            if kind == "decode":
                max_q = 1
                max_kv = max(lease.end for lease in leases)
                input_ids = torch.tensor(
                    [[q[0]] for q in query_tokens_list], dtype=torch.int64, device=self._device
                )
                position_ids = torch.tensor(
                    [[lease.start] for lease in leases], dtype=torch.int64, device=self._device
                )
                mask_fill = torch.finfo(self._dtype).min
                attention_mask = torch.full(
                    (batch_size, 1, 1, max_kv), mask_fill, dtype=self._dtype, device=self._device
                )
                for row, lease in enumerate(leases):
                    attention_mask[row, 0, 0, :lease.end] = 0.0
            else:
                query_lengths = [len(q) for q in query_tokens_list]
                max_q = max(query_lengths)
                input_rows = [list(q) + [0] * (max_q - len(q)) for q in query_tokens_list]
                pos_rows = [list(range(len(q))) + [0] * (max_q - len(q)) for q in query_tokens_list]
                input_ids = torch.tensor(input_rows, dtype=torch.int64, device=self._device)
                position_ids = torch.tensor(pos_rows, dtype=torch.int64, device=self._device)
                mask_fill = torch.finfo(self._dtype).min
                attention_mask = torch.full(
                    (batch_size, 1, max_q, max_q), mask_fill, dtype=self._dtype, device=self._device
                )
                for row, q_len in enumerate(query_lengths):
                    causal = torch.triu(
                        torch.full((q_len, q_len), mask_fill, dtype=self._dtype, device=self._device),
                        diagonal=1,
                    )
                    attention_mask[row, 0, :q_len, :q_len] = causal
                    if q_len < max_q:
                        # Keep key 0 unmasked for padded query rows so softmax never sees all -inf.
                        attention_mask[row, 0, q_len:, 0] = 0.0

            attention_plan: AttentionPlanV1 | None = None
            if is_paged:
                assert isinstance(self.pool, PagedKVStore)
                paged_leases = cast(tuple[PagedWriteLease, ...], tuple(leases))
                attention_plan = build_attention_plan_v1(
                    paged_leases,
                    is_prefill=(kind == "full_prefill"),
                    page_size_tokens=self.pool.layout.page_size_tokens,
                    attention_mask=attention_mask,
                )

            group = PreparedGroup(
                group_id=group_id,
                kind=kind,
                request_ids=request_ids,
                query_lengths=tuple(len(q) for q in query_tokens_list),
                leases=tuple(leases),
                input_ids=input_ids,
                position_ids=position_ids,
                attention_mask=attention_mask,
                expected_snapshot_version=snapshot_version,
                attention_plan=attention_plan,
            )
            self._active_groups[group_id] = group
            return group
        except BaseException:
            fence = ImmediateFence()
            for lease in leases:
                if lease.state == "staged":
                    lease.abort(fence)
            raise

    def plan_mixed_dispatch(
        self,
        *,
        batch_size: int,
        total_valid_tokens: int,
    ) -> tuple[OptimizationDecision | None, int]:
        """Evaluate M7b capability and bucket padding BEFORE any KV/RNG side effects."""
        if self.graph_executor is None:
            return None, 0
        decision, _bucket, padding_tokens = self.graph_executor.evaluate_step(
            group_kind="mixed",
            batch_size=batch_size,
            token_count=total_valid_tokens,
        )
        return decision, padding_tokens

    def prepare_mixed_group(
        self,
        *,
        group_id: str,
        chunk_specs: Sequence[ChunkRangeProtocol],
        token_slices: Sequence[tuple[int, ...]],
        snapshot_version: int,
        padding_tokens: int = 0,
        execution_decision: OptimizationDecision | None = None,
    ) -> PreparedGroup:
        self._require_healthy()
        if not isinstance(self.pool, PagedKVStore):
            raise ModelError("UNSUPPORTED", "prepare_mixed_group requires PagedKVStore")
        specs = tuple(chunk_specs)
        if not specs or len(specs) != len(token_slices):
            raise ModelError("INVALID_ARGUMENT", "mixed group chunk_specs and token_slices mismatch")
        if not isinstance(group_id, str) or not group_id:
            raise ModelError("INVALID_ARGUMENT", "group_id must be a nonempty string")
        if group_id in self._active_groups:
            raise ModelError("INVALID_ARGUMENT", f"duplicate active group_id: {group_id}")
        if type(snapshot_version) is not int or snapshot_version < 0:
            raise ModelError("INVALID_ARGUMENT", "snapshot_version must be nonnegative")
        if type(padding_tokens) is not int or padding_tokens < 0:
            raise ModelError("INVALID_ARGUMENT", "padding_tokens must be nonnegative")

        leases: list[PagedWriteLease] = []
        query_tokens_list: list[tuple[int, ...]] = []
        try:
            for spec, q_tokens in zip(specs, token_slices):
                if not isinstance(q_tokens, tuple) or len(q_tokens) != spec.query_len or len(q_tokens) < 1:
                    raise ModelError(
                        "INVALID_ARGUMENT",
                        "mixed token_slice must be a tuple matching ChunkRangeSpec.query_len",
                    )
                if spec.end_token != spec.start_token + spec.query_len:
                    raise ModelError(
                        "INVALID_ARGUMENT",
                        "ChunkRangeSpec end_token must equal start_token + query_len",
                    )
                table = self.pool.table_for(spec.request_id)
                if table.valid_tokens != spec.start_token:
                    raise ModelError(
                        "EXECUTION_STATE_UNKNOWN",
                        "PageTable valid_tokens differs from ChunkRangeSpec.start_token",
                        field="start_token",
                    )
                if table.table_version != spec.expected_table_version:
                    raise ModelError(
                        "EXECUTION_STATE_UNKNOWN",
                        "stale PageTable version vs ChunkRangeSpec.expected_table_version",
                        field="expected_table_version",
                    )
                lease = self.pool.begin_write(
                    table,
                    q_tokens,
                    expected_table_version=spec.expected_table_version,
                )
                leases.append(lease)
                query_tokens_list.append(q_tokens)

            total_valid = sum(len(q) for q in query_tokens_list)
            padded_query_tokens = total_valid + padding_tokens
            attention_plan_v2 = build_attention_plan_v2(
                leases,
                specs,
                page_size_tokens=self.pool.layout.page_size_tokens,
                padded_query_tokens=padded_query_tokens,
            )

            flat_tokens = [tok for q in query_tokens_list for tok in q] + [0] * padding_tokens
            input_ids = torch.tensor([flat_tokens], dtype=torch.int64, device=self._device)
            flat_positions = list(attention_plan_v2.positions) + [0] * padding_tokens
            position_ids = torch.tensor([flat_positions], dtype=torch.int64, device=self._device)
            attention_mask = torch.tensor(
                [list(attention_plan_v2.valid_token_mask)],
                dtype=torch.bool,
                device=self._device,
            )

            group = PreparedGroup(
                group_id=group_id,
                kind="mixed",
                request_ids=tuple(spec.request_id for spec in specs),
                query_lengths=tuple(spec.query_len for spec in specs),
                leases=tuple(leases),
                input_ids=input_ids,
                position_ids=position_ids,
                attention_mask=attention_mask,
                expected_snapshot_version=snapshot_version,
                attention_plan=None,
                attention_plan_v2=attention_plan_v2,
                chunk_specs=specs,
                execution_decision=execution_decision,
            )
            self._active_groups[group_id] = group
            return group
        except BaseException:
            fence = ImmediateFence()
            for lease in leases:
                if lease.state == "staged":
                    lease.abort(fence)
            raise

    def rollback_prepared(self, group: PreparedGroup) -> None:
        """Roll back a prepared group that was never launched (e.g. stale snapshot)."""
        if group.state != "prepared":
            raise ModelError("INVALID_ARGUMENT", "cannot rollback non-prepared group without fence")
        fence = ImmediateFence()
        for lease in group.leases:
            if lease.state == "staged":
                lease.abort(fence)
        group.state = "aborted"
        self._active_groups.pop(group.group_id, None)

    def launch_group(self, group: PreparedGroup) -> None:
        self._require_healthy()
        if self._active_groups.get(group.group_id) is not group or group.state != "prepared":
            raise ModelError("INVALID_ARGUMENT", "group is not active in prepared state")
        logits: Tensor | None = None
        fence: CompletionFence | None = None
        execution_started = False
        try:
            execution_started = True
            if group.kind == "mixed":
                if not isinstance(self.pool, PagedKVStore) or group.attention_plan_v2 is None:
                    raise ModelError("INVALID_ARGUMENT", "mixed group requires PagedKVStore and AttentionPlanV2")
                if (
                    self.graph_executor is not None
                    and group.execution_decision is not None
                    and group.execution_decision.execution_path == "candidate"
                ):
                    logits, graph_inst = self.graph_executor.execute_mixed(
                        self.incremental,
                        group.input_ids,
                        group.attention_plan_v2,
                        cast(tuple[PagedWriteLease, ...], group.leases),
                    )
                    group.graph_instance = graph_inst
                else:
                    logits = self.incremental.forward_paged_mixed(
                        group.input_ids,
                        group.attention_plan_v2,
                        cast(tuple[PagedWriteLease, ...], group.leases),
                    )
            elif isinstance(self.pool, PagedKVStore):
                assert group.attention_plan is not None
                logits = self.incremental.forward_paged_batch(
                    group.input_ids,
                    group.position_ids,
                    group.attention_plan,
                    cast(tuple[PagedWriteLease, ...], group.leases),
                )
            else:
                logits = self.incremental.forward_batch(
                    group.input_ids,
                    group.position_ids,
                    group.attention_mask,
                    cast(tuple[KVWriteLease, ...], group.leases),
                )
            base_fence = record_completion_fence(self._device)
            fence = self._wrap_fence(base_fence)
            if group.graph_instance is not None:
                group.graph_instance.attach_fence(fence)
            group.logits = logits
            group.fence = fence
            group.state = "launched"
        except BaseException as exc:
            if isinstance(exc, EmergencyAbandon):
                self._quarantine_group(group, logits, fence, exc)
                raise
            if execution_started:
                self._prove_failed_launch_complete(group, logits, exc)
            else:
                self.rollback_prepared(group)
            raise

    def _quarantine_group(
        self,
        group: PreparedGroup,
        logits: Tensor | None,
        fence: CompletionFence | None,
        error: BaseException | None,
    ) -> None:
        staged = sum(lease.count for lease in group.leases if lease.state == "staged")
        active_leases = sum(1 for lease in group.leases if lease.state == "staged")
        refs = tuple(
            item
            for item in (group.input_ids, group.position_ids, group.attention_mask, logits, fence, error, *group.leases)
            if item is not None
        )
        self._quarantined.append(
            _QuarantinedBatch(
                resource_refs=refs,
                has_input=True,
                has_output=logits is not None,
                kv_write_leases=active_leases,
                kv_staged_tokens=staged,
            )
        )
        self._unhealthy = True
        if group.graph_instance is not None:
            group.graph_instance.invalidate("GROUP_QUARANTINED")
        self._active_groups.pop(group.group_id, None)

    def _prove_failed_launch_complete(
        self,
        group: PreparedGroup,
        logits: Tensor | None,
        original: BaseException,
    ) -> None:
        cleanup_fence: CompletionFence | None = None
        try:
            cleanup_fence = record_completion_fence(self._device)
            try:
                cleanup_fence.wait()
            except EmergencyAbandon:
                raise
            except BaseException:
                pass
            if cleanup_fence.is_complete() is not True:
                raise ModelError("EXECUTION_STATE_UNKNOWN", "failed batch cleanup fence is pending or unknown")
            for lease in group.leases:
                if lease.state == "staged":
                    lease.abort(cleanup_fence)
            if group.graph_instance is not None:
                try:
                    group.graph_instance.end_inflight(cleanup_fence)
                    if self.graph_executor is not None:
                        self.graph_executor.record_runtime_error(group.graph_instance, "LAUNCH_FAILED")
                except Exception:
                    pass
            group.state = "aborted"
            self._active_groups.pop(group.group_id, None)
        except EmergencyAbandon:
            self._quarantine_group(group, logits, cleanup_fence, original)
            raise
        except BaseException:
            self._quarantine_group(group, logits, cleanup_fence, original)
            raise ModelError(
                "EXECUTION_STATE_UNKNOWN",
                "failed batch completion could not be established; resources are quarantined",
            ) from original

    def resolve_group(self, group: PreparedGroup) -> tuple[tuple[float, ...], ...]:
        if self._active_groups.get(group.group_id) is not group:
            raise ModelError("INVALID_ARGUMENT", "batch group is not active")
        if group.state == "resolved" and group.host_logits is not None:
            return group.host_logits
        if group.state != "launched" or group.fence is None or group.logits is None:
            raise ModelError("INVALID_ARGUMENT", "batch group is not in launched state")
        try:
            group.fence.wait()
        except EmergencyAbandon:
            self._quarantine_group(group, group.logits, group.fence, None)
            raise
        except BaseException as exc:
            if group.fence.is_complete() is not True:
                self._quarantine_group(group, group.logits, group.fence, exc)
                raise ModelError("EXECUTION_STATE_UNKNOWN", "batch fence completion remains unknown") from exc
            raise ModelError("EXECUTION_FAILED", "batch fence completed with failure") from exc

        if group.fence.is_complete() is not True:
            self._quarantine_group(group, group.logits, group.fence, None)
            raise ModelError("EXECUTION_STATE_UNKNOWN", "batch fence completion remains unknown")
        if group.fence.succeeded is not True:
            if group.graph_instance is not None:
                group.graph_instance.invalidate("FENCE_FAILED")
                group.graph_instance.end_inflight(group.fence)
            raise ModelError("EXECUTION_FAILED", "batch fence completed with failure")

        if group.graph_instance is not None:
            group.graph_instance.end_inflight(group.fence)

        if group.execution_decision is not None and group.execution_decision.execution_path == "candidate":
            if group.kind == "mixed" and group.attention_plan_v2 is not None:
                valid_logits = group.logits[:, : group.attention_plan_v2.total_valid_query_tokens, :]
            else:
                valid_logits = group.logits
            if not bool(torch.isfinite(valid_logits).all().item()):
                for lease in group.leases:
                    if (
                        isinstance(lease, PagedWriteLease)
                        and lease.state == "staged"
                        and lease.newly_allocated_pages > 0
                    ):
                        pages = lease.page_table.pages
                        group.aborted_suffix_handles[lease.page_table.request_id] = pages[
                            len(pages) - lease.newly_allocated_pages :
                        ]
                for lease in group.leases:
                    if lease.state == "staged":
                        lease.abort(group.fence)
                if self.graph_executor is not None:
                    self.graph_executor.record_runtime_error(group.graph_instance, "NUMERICAL_ERROR")
                group.state = "aborted"
                raise ModelError(
                    "NUMERICAL_ERROR",
                    "candidate execution produced non-finite logits before KV commit",
                    field="logits",
                )

        # Extract each request's last valid logit row
        rows: list[tuple[float, ...]] = []
        logits_cpu = group.logits.detach().float().cpu()
        if group.kind == "mixed":
            plan = group.attention_plan_v2
            if plan is None:
                raise ModelError("INVALID_ARGUMENT", "mixed group is missing AttentionPlanV2")
            for row_idx in range(plan.num_rows):
                idx = plan.query_indptr[row_idx + 1] - 1
                if not (0 <= idx < plan.total_valid_query_tokens and plan.valid_token_mask[idx] is True):
                    raise ModelError("EXECUTION_STATE_UNKNOWN", "mixed group valid_token_mask check failed")
                values = logits_cpu[0, idx].tolist()
                row_tuple = tuple(float(v) for v in values)
                rows.append(row_tuple)
                group.resolved_rows[row_idx] = row_tuple
        else:
            for row_idx, q_len in enumerate(group.query_lengths):
                values = logits_cpu[row_idx, q_len - 1].tolist()
                row_tuple = tuple(float(v) for v in values)
                rows.append(row_tuple)
                group.resolved_rows[row_idx] = row_tuple
        group.host_logits = tuple(rows)
        group.state = "resolved"
        return group.host_logits

    def commit_row(self, group: PreparedGroup, row_idx: int) -> int:
        if self._active_groups.get(group.group_id) is not group:
            raise ModelError("INVALID_ARGUMENT", "batch group is not active")
        if group.state != "resolved" or group.fence is None:
            raise ModelError("INVALID_ARGUMENT", "batch group must resolve before commit")
        lease = group.leases[row_idx]
        return lease.commit(group.fence)

    def abort_row(self, group: PreparedGroup, row_idx: int) -> None:
        if group.fence is not None:
            try:
                group.fence.wait()
            except EmergencyAbandon:
                self._unhealthy = True
                raise
            except BaseException:
                pass
            if group.fence.is_complete() is not True:
                self._quarantine_group(group, group.logits, group.fence, None)
                raise ModelError("EXECUTION_STATE_UNKNOWN", "cannot abort row while fence is incomplete")
            fence: CompletionFence = group.fence
        else:
            fence = ImmediateFence()
        lease = group.leases[row_idx]
        if lease.state == "staged":
            lease.abort(fence)

    def finish_group(self, group: PreparedGroup) -> None:
        """Finalize group bookkeeping after all rows have been committed or aborted."""
        if group.group_id not in self._active_groups:
            return
        for row_idx, lease in enumerate(group.leases):
            if lease.state == "staged":
                self.abort_row(group, row_idx)
        group.logits = None
        group.host_logits = None
        group.resolved_rows.clear()
        group.state = "committed" if any(l.state == "committed" for l in group.leases) else "aborted"
        self._active_groups.pop(group.group_id, None)

    @property
    def resource_status(self) -> ExecutorResourceStatus:
        active = len(self._active_groups)
        quarantined = len(self._quarantined)
        return ExecutorResourceStatus(
            active_tickets=active + quarantined,
            input_leases=active + sum(int(q.has_input) for q in self._quarantined),
            output_leases=active + sum(int(q.has_output) for q in self._quarantined),
            workspace_leases=active + quarantined,
            kv_write_leases=self.pool.active_leases + sum(q.kv_write_leases for q in self._quarantined),
            kv_reserved_bytes=self.pool.in_use_bytes,
            kv_valid_tokens=self.pool.valid_tokens,
            kv_staged_tokens=self.pool.staged_tokens + sum(q.kv_staged_tokens for q in self._quarantined),
        )

    def close(self) -> None:
        if self._closed:
            return
        for group in list(self._active_groups.values()):
            self.finish_group(group)
        if self._quarantined:
            self._unhealthy = True
            raise ModelError("EXECUTION_STATE_UNKNOWN", "cannot close batched executor with quarantined resources")
        if self.graph_executor is not None:
            self.graph_executor.close()
        self.pool.close()
        self._closed = True
