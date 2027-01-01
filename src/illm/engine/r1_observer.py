"""Online safe-boundary R1 control-state observer and live-state extractor."""

from __future__ import annotations

import hashlib
import hmac
import platform
import secrets
from collections import deque
from dataclasses import replace
from pathlib import Path
from time import perf_counter_ns
from typing import Any, Mapping, Sequence, cast

import torch

from illm.canonical import canonical_json_bytes, sha256_json
from illm.capture.engine_r1 import (
    CaptureQuotaConfig,
    ENGINE_R0_CAPTURE_KIND,
    ENGINE_R1_CAPTURE_KIND,
    EngineR1CaptureSession,
)
from illm.domain.batched_events import BatchedEvent
from illm.domain.errors import ErrorCode, IllmError
from illm.metrics.registry import metric_registry, registry_conformance, registry_digest
from illm.prefix_cache.radix import RadixPrefixIndex
from illm.replay.state_v1 import (
    AllocatorControlStateV1,
    EngineCheckpointV1,
    EngineControlStateV1,
    PageControlStateV1,
    PrefixExtentControlStateV1,
    PrefixIndexControlStateV1,
    RequestControlStateV1,
    RequestQueuesV1,
    StateDeltaV1,
    StateMutationKind,
    StepBatchStateV1,
    apply_state_delta,
    compute_state_digest,
    derive_extent_ownership,
    first_state_divergence_path,
    validate_control_state_invariants,
)

__all__ = [
    "EngineR1Observer",
    "VALID_CAPTURE_PROFILES",
    "VALID_INPUT_CAPTURE_MODES",
]

VALID_CAPTURE_PROFILES = frozenset({"off", "metrics", "request-r0", "engine-r1"})
VALID_INPUT_CAPTURE_MODES = frozenset({"metadata_only", "equality_only"})


class EngineR1Observer:
    """Safe-boundary live-state extractor and R1/R0 Capture Bundle v1 driver."""

    def __init__(
        self,
        engine: Any,
        *,
        capture_profile: str,
        capture_path: Path | None,
        checkpoint_interval_steps: int,
        input_capture_mode: str,
        capture_quotas: CaptureQuotaConfig | None,
    ) -> None:
        self._engine = engine
        self._capture_profile = capture_profile
        self._capture_path = capture_path
        self._checkpoint_interval_steps = checkpoint_interval_steps
        self._input_capture_mode = input_capture_mode
        self._quotas = capture_quotas if capture_quotas is not None else CaptureQuotaConfig()

        self._ephemeral_edge_key: bytes = secrets.token_bytes(32)
        self._state_seq_no = 0
        self._command_seq = 0
        self._last_ts_ns = 0
        self._prev_state: EngineControlStateV1 | None = None
        self._prev_digest: str | None = None
        self._current_step_batch: StepBatchStateV1 | None = None
        self._completed_states: dict[str, RequestControlStateV1] = {}
        self._pending_terminal_rts: dict[str, tuple[Any, str]] = {}
        self._non_structural_tv: dict[str, int] = {}
        self._tv_base_offset: dict[str, int] = {}
        self._final_table_versions: dict[str, int] = {}
        self._workload_entries: dict[str, dict[str, Any]] = {}
        self._output_entries: dict[str, dict[str, Any]] = {}
        self._preemption_counts: dict[str, int] = {}
        self._reused_prefix_counts: dict[str, int] = {}
        self._finalized = False
        self._final_result: dict[str, Any] | None = None
        self._r1_broken = False
        self._broken_reason: str | None = None
        self._buffered_truncated = False

        self._buffered_checkpoints: list[EngineCheckpointV1] = []
        self._buffered_deltas: deque[tuple[StateDeltaV1, EngineControlStateV1]] = deque()
        self._buffered_events: deque[dict[str, Any]] = deque()
        self._buffered_bytes = 0

        self._policy_dict = self._build_policy_dict()
        self._identity_dict = self._build_session_identity()
        self._engine_config_dict = self._build_engine_config()
        self._environment_dict = self._build_environment()
        self._model_graph_dict = self._build_model_graph()

        self._session: EngineR1CaptureSession | None = None
        if self._capture_path is not None:
            capture_kind = ENGINE_R1_CAPTURE_KIND if self._capture_profile == "engine-r1" else ENGINE_R0_CAPTURE_KIND
            self._session = EngineR1CaptureSession(
                root=self._capture_path,
                identity=self._identity_dict,
                engine_config=self._engine_config_dict,
                environment=self._environment_dict,
                workload={"requests": []},
                model_graph=self._model_graph_dict,
                output_summary={"requests": {}, "rejected_count": 0},
                capture_kind=capture_kind,
                privacy_mode=self._input_capture_mode,
                checkpoint_interval_steps=self._checkpoint_interval_steps,
                quotas=self._quotas,
                auto_flush=True,
            )

        if self._capture_profile == "engine-r1":
            self._emit_initial_checkpoint()

    def _next_monotonic_ns(self) -> int:
        now = perf_counter_ns()
        if now <= self._last_ts_ns:
            now = self._last_ts_ns + 1
        self._last_ts_ns = now
        return now

    def _edge_digest(self, opaque_namespace: str, tokens: Sequence[int]) -> str:
        return hmac.new(
            self._ephemeral_edge_key,
            canonical_json_bytes([opaque_namespace, [int(t) for t in tokens]]),
            hashlib.sha256,
        ).hexdigest()

    def _build_policy_dict(self) -> dict[str, Any]:
        eng = self._engine
        return {
            "scheduler_policy": eng._scheduler_policy,
            "prefill_mode": eng._prefill_mode,
            "chunk_policy": dict(eng._chunk_policy_dict),
            "preemption_mode": eng._preemption_mode,
            "prefix_index_mode": eng._prefix_index_mode,
            "prefix_cache_eviction": eng._prefix_cache_eviction,
            "prefix_cache_max_pages": eng._prefix_cache_max_pages,
            "prefix_tiebreak": eng._prefix_tiebreak,
        }

    def _build_session_identity(self) -> dict[str, Any]:
        eng = self._engine
        return {
            **dict(eng._identity),
            "memory_plan_digest": eng.memory_plan.digest,
        }

    def _build_engine_config(self) -> dict[str, Any]:
        eng = self._engine
        budget = eng._step_budget
        return {
            "kv_mode": eng.kv_mode,
            "batching_mode": eng._batching_mode,
            "scheduler_policy": eng._scheduler_policy,
            "prefill_mode": eng._prefill_mode,
            "chunk_policy": dict(eng._chunk_policy_dict),
            "preemption_mode": eng._preemption_mode,
            "prefix_index_mode": eng._prefix_index_mode,
            "prefix_cache_policy": {
                "prefix_index_mode": eng._prefix_index_mode,
                "prefix_cache_eviction": eng._prefix_cache_eviction,
                "prefix_cache_max_pages": eng._prefix_cache_max_pages,
                "prefix_tiebreak": eng._prefix_tiebreak,
            },
            "memory_plan": eng.memory_plan.to_dict(),
            "max_active_sequences": eng._max_active_sequences,
            "max_step_tokens": budget.max_step_tokens if budget is not None else eng.capacity,
            "max_prefill_tokens_per_step": budget.max_prefill_tokens_per_step if budget is not None else eng.capacity,
            "page_size_tokens": eng._page_size_tokens,
            "max_kv_pages": eng._max_kv_pages,
            "capacity_tokens": eng.capacity,
            "checkpoint_interval_steps": self._checkpoint_interval_steps,
            "capture_profile": self._capture_profile,
        }

    def _build_environment(self) -> dict[str, Any]:
        eng = self._engine
        return {
            "os": platform.system(),
            "arch": platform.machine(),
            "python_version": platform.python_version(),
            "torch_version": str(torch.__version__),
            "device": eng.device,
            "git_commit": eng._identity["git_commit"],
            "git_dirty": eng._identity["git_dirty"],
            "toolchain_digest": eng._identity["toolchain_digest"],
            "toolchain_bound": eng._identity["toolchain_bound"],
        }

    def _build_model_graph(self) -> dict[str, Any]:
        spec = self._engine._loaded.spec
        return {
            "model_spec_id": spec.spec_id,
            "architecture": spec.architecture,
            "num_layers": spec.num_layers,
            "num_heads": spec.num_attention_heads,
            "num_kv_heads": spec.num_kv_heads,
            "head_dim": spec.head_dim,
            "hidden_size": spec.hidden_size,
            "intermediate_size": spec.intermediate_size,
            "vocab_size": spec.vocab_size,
            "max_position_embeddings": spec.max_position_embeddings,
            "runtime_dtype": spec.runtime_dtype,
            "weight_dtype": spec.weight_dtype,
            "kv_layout_id": spec.kv_layout_id,
            "weight_layout_id": spec.weight_layout_id,
            "evidence_kind": "static_model_graph",
        }

    def _r1_active(self) -> bool:
        if self._capture_profile != "engine-r1" or self._finalized or self._r1_broken:
            return False
        if self._session is not None:
            return not self._session.truncated and not self._session.is_closed
        return not self._buffered_truncated

    def _emit_initial_checkpoint(self) -> None:
        if not self._r1_active():
            return
        live_state = self.extract_live_state()
        validate_control_state_invariants(live_state)
        digest = compute_state_digest(live_state)
        ckpt = EngineCheckpointV1(
            at_state_seq_no=0,
            step_id=live_state.step_id,
            commit_timestamp_ns=self._next_monotonic_ns(),
            state=live_state,
            state_digest=digest,
        )
        self._prev_state = live_state
        self._prev_digest = digest
        if self._session is not None:
            try:
                self._session.record_checkpoint(ckpt)
            except Exception as exc:
                self._r1_broken = True
                self._broken_reason = f"initial_checkpoint_failed:{exc}"
        else:
            self._buffered_checkpoints.append(ckpt)

    def _build_request_control_state(
        self,
        rt: Any,
        *,
        completed: bool = False,
    ) -> RequestControlStateV1:
        eng = self._engine
        paged_store = eng._paged_store
        assert paged_store is not None
        rid = str(rt.request.request_id)
        if rid in paged_store._tables:
            tbl = paged_store._tables[rid]
            page_table = tuple(h.page_id for h in tbl.pages)
            table_version = self.effective_table_version(rid, tbl.table_version)
            shared_prefix_pages = tbl.shared_prefix_pages
        else:
            page_table = ()
            table_version = self._final_table_versions.get(rid, 0)
            shared_prefix_pages = 0

        draw_digest = sha256_json(
            [
                [addr.absolute_output_pos, addr.draw_kind, addr.draw_index]
                for addr in rt.sampling.committed_draw_addresses
            ]
        )
        logits_digest = None if completed or rt.base_next_logits is None else sha256_json(list(rt.base_next_logits))
        req_state_name = str(rt.outcome) if completed and rt.outcome is not None else str(rt.phase)
        return RequestControlStateV1(
            request_id=rid,
            enqueue_seq_no=rt.enqueue_seq_no,
            state=req_state_name,
            prompt_tokens=len(rt.input_ids),
            max_new_tokens=rt.request.max_new_tokens,
            waiting_steps=rt.waiting_steps,
            steps_since_last_resume=rt.steps_since_last_resume,
            is_recomputing=(False if completed else rt.is_recomputing),
            committed_context_tokens=rt.committed_context_tokens,
            kv_valid_tokens=rt.kv_valid_tokens,
            output_tokens=len(rt.output),
            next_output_position=rt.sampling.next_output_position,
            rng_draws_consumed=rt.sampling.rng_draws_consumed,
            committed_draw_addresses_digest=draw_digest,
            base_next_logits_digest=logits_digest,
            request_generation=rt.request_generation,
            preemption_count=rt.preemption_count,
            prefill_chunks_committed=rt.prefill_chunks_committed,
            recompute_chunks_committed=rt.recompute_chunks_committed,
            matched_prefix_tokens=rt.matched_prefix_tokens,
            reused_prefix_tokens=rt.reused_prefix_tokens,
            forced_recompute_tokens=rt.forced_recompute_tokens,
            terminal_outcome=rt.outcome,
            finish_reason=rt.finish_reason,
            error_code=rt.error_code,
            cancellation_id=rt.cancellation_id,
            page_table=page_table,
            table_version=table_version,
            shared_prefix_pages=shared_prefix_pages,
            request_lease_id=rt.request_lease_id,
            acquired_extent_ids=rt.acquired_extent_ids,
        )

    def extract_live_state(self) -> EngineControlStateV1:
        """Extract EngineControlStateV1 directly from live Engine runtime structures."""
        eng = self._engine
        paged_store = eng._paged_store
        if paged_store is None:
            raise IllmError(ErrorCode.UNSUPPORTED, "engine-r1 live extraction requires paged KV store")
        alloc = paged_store.allocator

        pages: dict[int, PageControlStateV1] = {}
        for rec in alloc._records:
            pages[rec.page_id] = PageControlStateV1(
                page_id=rec.page_id,
                state=rec.state,
                allocation_epoch=rec.allocation_epoch,
                owner_request_id=rec.owner_request_id,
                request_leases=dict(rec.request_leases),
                inflight_tickets=dict(rec.inflight_tickets),
                cache_indexed=rec.cache_indexed,
                cache_owner=rec.cache_owner,
            )
        allocator_state = AllocatorControlStateV1(
            allocator_instance_id=alloc.allocator_instance_id,
            pages=pages,
        )

        if eng._prefix_index_mode == "radix":
            pi = cast(RadixPrefixIndex, eng._prefix_index)
            extents: dict[str, PrefixExtentControlStateV1] = {}
            for eid, (_scope, node) in pi._extents_by_id.items():
                pids = tuple(h.page_id for h in node.handles)
                extents[eid] = PrefixExtentControlStateV1(
                    extent_id=node.extent_id,
                    opaque_path_id=node.opaque_path_id,
                    parent_extent_id=node.parent.extent_id if node.parent is not None else None,
                    edge_key_digest=self._edge_digest(node.opaque_namespace, node.tokens),
                    token_count=len(node.tokens),
                    page_ids=pids,
                    opaque_namespace=node.opaque_namespace,
                    lru_seq=node.lru_seq,
                    is_leaf=(len(node.children) == 0),
                    ownership=derive_extent_ownership(node.extent_id, pids, pages),
                )
            prefix_state = PrefixIndexControlStateV1(
                mode="radix",
                index_version=pi.index_version,
                extents=extents,
            )
        else:
            prefix_state = PrefixIndexControlStateV1(mode="none", index_version=0, extents={})

        pending_waiting: list[str] = []
        pending_preempted: list[str] = []
        pending_active: list[str] = []
        pending_by_id: dict[str, Any] = {}
        for rid, (prt, qname) in self._pending_terminal_rts.items():
            if rid in self._completed_states:
                continue
            pending_by_id[rid] = prt
            if qname == "waiting":
                pending_waiting.append(rid)
            elif qname == "preempted":
                pending_preempted.append(rid)
            else:
                pending_active.append(rid)

        all_waiting = {**eng._waiting, **{rid: pending_by_id[rid] for rid in pending_waiting}}
        all_preempted = {**eng._preempted, **{rid: pending_by_id[rid] for rid in pending_preempted}}
        all_active = {**eng._active_batch, **{rid: pending_by_id[rid] for rid in pending_active}}

        waiting_ids = tuple(
            sorted(all_waiting.keys(), key=lambda rid: (all_waiting[rid].enqueue_seq_no, rid))
        )
        preempted_ids = tuple(
            sorted(all_preempted.keys(), key=lambda rid: (all_preempted[rid].enqueue_seq_no, rid))
        )
        active_ids = tuple(
            sorted(all_active.keys(), key=lambda rid: (all_active[rid].enqueue_seq_no, rid))
        )
        completed_ids = tuple(sorted(self._completed_states.keys()))
        queues = RequestQueuesV1(
            waiting=waiting_ids,
            preempted=preempted_ids,
            active=active_ids,
            completed=completed_ids,
        )

        requests: dict[str, RequestControlStateV1] = dict(self._completed_states)
        for rt in (*all_waiting.values(), *all_preempted.values(), *all_active.values()):
            req_state = self._build_request_control_state(rt)
            requests[req_state.request_id] = req_state

        return EngineControlStateV1(
            policy=self._policy_dict,
            memory_plan_digest=eng.memory_plan.digest,
            layout_digest=paged_store.layout.digest,
            kv_mode=eng.kv_mode,
            page_size_tokens=eng._page_size_tokens,
            max_kv_pages=eng._max_kv_pages,
            queues=queues,
            requests=requests,
            current_step_batch=self._current_step_batch,
            allocator=allocator_state,
            prefix_index=prefix_state,
            step_id=eng._step_id,
            snapshot_version=eng._snapshot_version,
        )

    def _emit_delta(
        self,
        kind: StateMutationKind,
        payload: dict[str, Any],
        *,
        step_id: int | None = None,
        check_live: bool = True,
    ) -> None:
        if not self._r1_active():
            return
        if self._prev_state is None or self._prev_digest is None:
            return

        self._state_seq_no += 1
        self._command_seq += 1
        eff_step = self._engine._step_id if step_id is None else step_id
        ts_ns = self._next_monotonic_ns()
        cmd_id = f"cmd-{self._command_seq:06d}"

        provisional = StateDeltaV1(
            state_seq_no=self._state_seq_no,
            step_id=eff_step,
            command_id=cmd_id,
            commit_timestamp_ns=ts_ns,
            mutation_kind=kind,
            expected_pre_digest=self._prev_digest,
            payload=payload,
            post_digest=self._prev_digest,
        )
        reduced_state = apply_state_delta(self._prev_state, provisional)
        reduced_digest = compute_state_digest(reduced_state)

        if check_live:
            live_state = self.extract_live_state()
            validate_control_state_invariants(live_state)
            live_digest = compute_state_digest(live_state)
            if reduced_digest != live_digest:
                diff_path = first_state_divergence_path(live_state, reduced_state)
                self._r1_broken = True
                self._broken_reason = f"online_r1_divergence:{kind.value}:{diff_path}"
                if self._session is not None and not self._session.is_closed:
                    try:
                        self._session.mark_incomplete(self._broken_reason)
                    except Exception:
                        pass
                raise IllmError(
                    ErrorCode.REPLAY_DIVERGED,
                    "online R1 delta reducer diverged from live Engine state",
                    {
                        "state_seq_no": self._state_seq_no,
                        "mutation_kind": kind.value,
                        "first_path": diff_path,
                        "expected_digest": live_digest,
                        "actual_digest": reduced_digest,
                    },
                )
            next_state = live_state
            post_digest = live_digest
        else:
            next_state = reduced_state
            post_digest = reduced_digest

        final_delta = replace(provisional, post_digest=post_digest)
        if self._session is not None:
            try:
                recorded = self._session.record_delta(final_delta, state=next_state)
            except Exception as exc:
                self._r1_broken = True
                self._broken_reason = f"record_delta_failed:{exc}"
                return
            if not recorded:
                if not self._session.truncated:
                    self._r1_broken = True
                    self._broken_reason = self._broken_reason or "record_delta_rejected"
                return
        else:
            delta_size = len(canonical_json_bytes(final_delta.to_dict()))
            if self._buffered_bytes + delta_size <= self._quotas.max_bundle_bytes:
                self._buffered_deltas.append((final_delta, next_state))
                self._buffered_bytes += delta_size
            else:
                self._buffered_truncated = True
                return
        self._prev_state = next_state
        self._prev_digest = post_digest

    def record_event(self, event: BatchedEvent | Mapping[str, Any]) -> None:
        """Forward an observational R0 event without blocking online inference."""
        if self._finalized:
            return
        if self._session is not None:
            try:
                self._session.record_event(event)
            except Exception:
                pass
        elif self._capture_profile == "engine-r1":
            ev_dict = event.to_dict() if isinstance(event, BatchedEvent) else dict(event)
            ev_size = len(canonical_json_bytes(ev_dict))
            if self._buffered_bytes + ev_size <= self._quotas.max_bundle_bytes:
                self._buffered_events.append(ev_dict)
                self._buffered_bytes += ev_size

    def record_single_request_workload(self, rt: Any) -> None:
        rid = str(rt.request.request_id)
        entry: dict[str, Any] = {
            "request_id": rid,
            "input_tokens": len(rt.input_ids),
            "max_new_tokens": rt.request.max_new_tokens,
            "sampling_mode": rt.request.sampling.mode,
            "prefix_namespace": "ns:default",
        }
        if self._input_capture_mode == "equality_only" and self._session is not None:
            entry["input_token_hmacs"] = self._session.hmac_token_sequence(rt.input_ids)
        self._workload_entries[rid] = entry

    def record_single_request_output(self, rt: Any) -> None:
        rid = str(rt.request.request_id)
        draw_digest = sha256_json(
            [
                [addr.absolute_output_pos, addr.draw_kind, addr.draw_index]
                for addr in rt.sampling.committed_draw_addresses
            ]
        )
        self._output_entries[rid] = {
            "request_id": rid,
            "outcome": rt.outcome,
            "finish_reason": rt.finish_reason,
            "error_code": rt.error_code,
            "cancellation_id": rt.cancellation_id,
            "output_tokens": len(rt.output),
            "next_output_position": rt.sampling.next_output_position,
            "rng_draws_consumed": rt.sampling.rng_draws_consumed,
            "committed_draw_addresses_digest": draw_digest,
            "reused_prefix_tokens": 0,
            "preemption_count": 0,
        }

    def on_request_rejected(self, request_id: str, error_code: str, reason: str) -> None:
        self._emit_delta(
            StateMutationKind.REQUEST_REJECTED,
            {"request_id": request_id, "error_code": error_code, "reason": reason},
            check_live=True,
        )

    def on_request_enqueued_and_accepted(self, rt: Any) -> None:
        rid = str(rt.request.request_id)
        ns = rt.prefix_key.opaque_namespace if rt.prefix_key is not None else "ns:default"
        entry: dict[str, Any] = {
            "request_id": rid,
            "enqueue_seq_no": rt.enqueue_seq_no,
            "input_tokens": len(rt.input_ids),
            "max_new_tokens": rt.request.max_new_tokens,
            "sampling_mode": rt.request.sampling.mode,
            "prefix_namespace": ns,
        }
        if self._input_capture_mode == "equality_only" and self._session is not None:
            entry["input_token_hmacs"] = self._session.hmac_token_sequence(rt.input_ids)
        self._workload_entries[rid] = entry
        if self._session is not None and not self._session.is_closed:
            try:
                self._session.set_workload(
                    {"requests": [self._workload_entries[k] for k in sorted(self._workload_entries)]}
                )
            except Exception:
                pass
        if not self._r1_active():
            return

        self._emit_delta(
            StateMutationKind.REQUEST_ENQUEUED,
            {
                "request_id": rid,
                "enqueue_seq_no": rt.enqueue_seq_no,
                "prompt_tokens": len(rt.input_ids),
                "max_new_tokens": rt.request.max_new_tokens,
                "snapshot_version": self._engine._snapshot_version,
            },
            check_live=True,
        )
        self._emit_delta(
            StateMutationKind.REQUEST_ACCEPTED,
            {
                "request_id": rid,
                "input_tokens": len(rt.input_ids),
                "max_new_tokens": rt.request.max_new_tokens,
                "snapshot_version": self._engine._snapshot_version,
            },
            check_live=True,
        )

    def on_request_cancel_requested(self, request_id: str, cancellation_id: str) -> None:
        self._emit_delta(
            StateMutationKind.REQUEST_CANCEL_REQUESTED,
            {
                "request_id": request_id,
                "cancellation_id": cancellation_id,
                "snapshot_version": self._engine._snapshot_version,
            },
            check_live=True,
        )

    def on_prefix_lookup(self, rt: Any, *, is_preempted: bool) -> None:
        rid = str(rt.request.request_id)
        if not is_preempted:
            self._reused_prefix_counts[rid] = int(rt.reused_prefix_tokens)
        self._emit_delta(
            StateMutationKind.PREFIX_LOOKUP_RECORDED,
            {
                "request_id": rid,
                "matched_prefix_tokens": rt.matched_prefix_tokens,
                "reused_prefix_tokens": rt.reused_prefix_tokens,
                "forced_recompute_tokens": rt.forced_recompute_tokens,
                "index_version": rt.matched_index_version,
                "is_recompute": is_preempted,
            },
            check_live=True,
        )

    def on_prefix_evict_leaf(self, res: Any, *, snapshot_version: int | None = None) -> None:
        if not self._r1_active() or not getattr(res, "evicted", False):
            return
        pids = [h.page_id for h in res.handles]
        self._emit_delta(
            StateMutationKind.PREFIX_INDEX_ENTRY_REMOVED,
            {
                "extent_id": res.extent_id,
                "index_version_after": res.index_version_after,
                "clear_cache_indexed": True,
            },
            check_live=False,
        )
        self._emit_delta(
            StateMutationKind.PREFIX_CACHE_OWNER_CLEARED,
            {"page_ids": pids},
            check_live=False,
        )
        evict_payload: dict[str, Any] = {"page_ids": pids, "new_epochs": list(res.new_epochs)}
        if snapshot_version is not None:
            evict_payload["snapshot_version"] = snapshot_version
        self._emit_delta(
            StateMutationKind.PREFIX_PAGE_EVICTED,
            evict_payload,
            check_live=True,
        )

    def on_prefix_inserted(self, outcome: Any) -> None:
        if not self._r1_active() or getattr(outcome, "status", None) != "INSERTED" or self._prev_state is None:
            return
        pi = cast(RadixPrefixIndex, self._engine._prefix_index)
        inserted_eid = str(outcome.extent_id)
        prev_extent_ids = set(self._prev_state.prefix_index.extents.keys())
        live_extent_ids = set(pi._extents_by_id.keys())
        split_new_ids = live_extent_ids - prev_extent_ids - {inserted_eid}

        if split_new_ids:
            split_eid = next(iter(split_new_ids))
            _, split_node = pi._extents_by_id[split_eid]
            if split_node.parent is None:
                raise IllmError(
                    ErrorCode.REPLAY_DIVERGED,
                    "prefix split extent missing parent_node",
                    {"split_extent_id": split_eid, "inserted_extent_id": inserted_eid},
                )
            parent_node = split_node.parent
            self._emit_delta(
                StateMutationKind.PREFIX_NODE_SPLIT,
                {
                    "parent_extent_id": parent_node.extent_id,
                    "new_extent_id": split_node.extent_id,
                    "new_opaque_path_id": split_node.opaque_path_id,
                    "split_page_offset": len(parent_node.handles),
                    "prefix_edge_key_digest": self._edge_digest(parent_node.opaque_namespace, parent_node.tokens),
                    "suffix_edge_key_digest": self._edge_digest(split_node.opaque_namespace, split_node.tokens),
                    "child_extent_ids": [c.extent_id for c in split_node.children.values()],
                    "index_version_after": int(outcome.index_version_after) - 1,
                    "page_size_tokens": self._engine._page_size_tokens,
                },
                check_live=False,
            )

        _, ins_node = pi._extents_by_id[inserted_eid]
        self._emit_delta(
            StateMutationKind.PREFIX_EXTENT_INSERTED,
            {
                "extent_id": ins_node.extent_id,
                "opaque_path_id": ins_node.opaque_path_id,
                "parent_extent_id": ins_node.parent.extent_id if ins_node.parent is not None else None,
                "edge_key_digest": self._edge_digest(ins_node.opaque_namespace, ins_node.tokens),
                "token_count": len(ins_node.tokens),
                "page_ids": [h.page_id for h in ins_node.handles],
                "opaque_namespace": ins_node.opaque_namespace,
                "lru_seq": ins_node.lru_seq,
                "expected_index_version": int(outcome.index_version_after) - 1,
                "index_version_after": int(outcome.index_version_after),
                "is_leaf": len(ins_node.children) == 0,
            },
            check_live=True,
        )

    def on_prefix_lease_acquired(
        self,
        rt: Any,
        *,
        lease_id: str,
        acquired_extents: tuple[str, ...],
        prefix_handles: tuple[Any, ...],
        ver_after: int,
    ) -> None:
        if not self._r1_active() or self._prev_state is None:
            return
        pi = cast(RadixPrefixIndex, self._engine._prefix_index)
        prev_extent_ids = set(self._prev_state.prefix_index.extents.keys())
        live_extent_ids = set(pi._extents_by_id.keys())
        split_new_ids = live_extent_ids - prev_extent_ids

        if split_new_ids:
            split_eid = next(iter(split_new_ids))
            _, split_node = pi._extents_by_id[split_eid]
            if split_node.parent is None:
                raise IllmError(
                    ErrorCode.REPLAY_DIVERGED,
                    "prefix split extent missing parent_node on lease acquire",
                    {"split_extent_id": split_eid},
                )
            parent_node = split_node.parent
            self._emit_delta(
                StateMutationKind.PREFIX_NODE_SPLIT,
                {
                    "parent_extent_id": parent_node.extent_id,
                    "new_extent_id": split_node.extent_id,
                    "new_opaque_path_id": split_node.opaque_path_id,
                    "split_page_offset": len(parent_node.handles),
                    "prefix_edge_key_digest": self._edge_digest(parent_node.opaque_namespace, parent_node.tokens),
                    "suffix_edge_key_digest": self._edge_digest(split_node.opaque_namespace, split_node.tokens),
                    "child_extent_ids": [c.extent_id for c in split_node.children.values()],
                    "index_version_after": ver_after,
                    "page_size_tokens": self._engine._page_size_tokens,
                },
                check_live=False,
            )

        lru_seqs = {
            eid: pi._extents_by_id[eid][1].lru_seq
            for eid in acquired_extents
            if eid in pi._extents_by_id
        }
        self._emit_delta(
            StateMutationKind.PREFIX_LEASE_ACQUIRED,
            {
                "request_id": str(rt.request.request_id),
                "request_lease_id": lease_id,
                "extent_ids": list(acquired_extents),
                "page_ids": [h.page_id for h in prefix_handles],
                "lru_seqs": lru_seqs,
                "index_version_after": ver_after,
                "attach_to_page_table": True,
                "kv_valid_tokens": rt.kv_valid_tokens,
                "committed_context_tokens": rt.committed_context_tokens,
            },
            check_live=False,
        )

    def on_prefix_cache_drained(
        self,
        *,
        evicted_extent_ids: list[str],
        evicted_page_ids: list[int],
        new_epochs: list[int],
        index_version_after: int,
    ) -> None:
        if not evicted_extent_ids and not evicted_page_ids:
            return
        self._emit_delta(
            StateMutationKind.PREFIX_CACHE_DRAINED,
            {
                "evicted_extent_ids": evicted_extent_ids,
                "evicted_page_ids": evicted_page_ids,
                "index_version_after": index_version_after,
                "new_epochs": new_epochs,
                "snapshot_version": self._engine._snapshot_version,
            },
            check_live=True,
        )

    def on_batch_planned(
        self,
        plan: Any,
        *,
        activated_requests: Mapping[str, str],
        check_live: bool = True,
    ) -> None:
        if plan.mixed_group is not None:
            group_id = plan.mixed_group.group_id
            group_kind = "mixed"
        elif plan.decode_group is not None and plan.prefill_group is not None:
            group_id = f"{plan.decode_group.group_id}+{plan.prefill_group.group_id}"
            group_kind = "mixed"
        elif plan.prefill_group is not None:
            group_id = plan.prefill_group.group_id
            group_kind = "full_prefill"
        elif plan.decode_group is not None:
            group_id = plan.decode_group.group_id
            group_kind = "decode"
        else:
            return

        selected = tuple(d.request_id for d in plan.decisions if d.selected)
        deferred = tuple(d.request_id for d in plan.decisions if not d.selected)
        batch = StepBatchStateV1(
            step_id=plan.step_id,
            group_id=group_id,
            group_kind=group_kind,
            selected_request_ids=selected,
            deferred_request_ids=deferred,
            plan_digest=plan.plan_digest,
            budget_tokens_used=plan.budget_tokens_used,
            rolled_back=False,
        )
        self._current_step_batch = batch
        self._emit_delta(
            StateMutationKind.SCHEDULER_BATCH_PLANNED,
            {
                "step_id": plan.step_id,
                "group_id": group_id,
                "group_kind": group_kind,
                "selected_request_ids": list(selected),
                "deferred_request_ids": list(deferred),
                "plan_digest": plan.plan_digest,
                "budget_tokens_used": plan.budget_tokens_used,
                "activated_requests": dict(activated_requests),
                "snapshot_version": self._engine._snapshot_version,
            },
            step_id=plan.step_id,
            check_live=check_live,
        )

    def on_pages_allocated_for_group(
        self,
        group: Any,
        prev_page_counts: Mapping[str, int],
        *,
        check_live: bool = True,
    ) -> None:
        paged_store = self._engine._paged_store
        if paged_store is None:
            return
        allocations: list[tuple[str, list[int], list[int]]] = []
        for row_idx, rid in enumerate(group.request_ids):
            lease = group.leases[row_idx]
            added = int(getattr(lease, "newly_allocated_pages", 0))
            if added <= 0:
                continue
            tbl = paged_store._tables[rid]
            prev_len = prev_page_counts[rid]
            new_handles = tbl.pages[prev_len:]
            new_pids = [h.page_id for h in new_handles]
            old_epochs = [h.allocation_epoch for h in new_handles]
            allocations.append((rid, new_pids, old_epochs))
        last_idx = len(allocations) - 1
        for idx, (rid, new_pids, old_epochs) in enumerate(allocations):
            self._emit_delta(
                StateMutationKind.KV_PAGES_RESERVED,
                {
                    "request_id": rid,
                    "page_ids": new_pids,
                    "expected_epochs": old_epochs,
                },
                check_live=False,
            )
            self._emit_delta(
                StateMutationKind.KV_PAGES_COMMITTED,
                {
                    "request_id": rid,
                    "page_ids": new_pids,
                },
                check_live=(check_live and idx == last_idx),
            )

    def on_waiting_steps_advanced(self, increments: Mapping[str, int]) -> None:
        clean = {rid: inc for rid, inc in increments.items() if inc > 0}
        if not clean:
            return
        self._emit_delta(
            StateMutationKind.WAITING_STEPS_ADVANCED,
            {"increments": clean},
            check_live=True,
        )

    def on_plan_rolled_back(self, step_id: int, *, check_live: bool = True) -> None:
        if self._current_step_batch is not None:
            self._current_step_batch = replace(self._current_step_batch, rolled_back=True)
        self._emit_delta(
            StateMutationKind.SCHEDULER_PLAN_ROLLED_BACK,
            {
                "step_id": step_id,
                "snapshot_version": self._engine._snapshot_version,
            },
            step_id=step_id,
            check_live=check_live,
        )

    def on_stale_plan_rollback_requeued(
        self,
        *,
        waiting_ids: Sequence[str],
        recomputing_ids: Sequence[str],
    ) -> None:
        if self._current_step_batch is not None:
            self._current_step_batch = replace(self._current_step_batch, rolled_back=True)
        self._emit_delta(
            StateMutationKind.STALE_PLAN_ROLLBACK_REQUEUED,
            {
                "waiting_ids": list(waiting_ids),
                "recomputing_ids": list(recomputing_ids),
                "snapshot_version": self._engine._snapshot_version,
            },
            check_live=True,
        )

    def on_write_aborted_suffix(
        self,
        request_id: str,
        detached_handles: Sequence[Any],
        reclaimed_handles: Sequence[Any],
        *,
        check_live: bool = True,
    ) -> None:
        if not detached_handles:
            return
        detached_pids = [h.page_id for h in detached_handles]
        self._emit_delta(
            StateMutationKind.KV_WRITE_ABORTED_SUFFIX_DETACH,
            {"request_id": request_id, "page_ids": detached_pids},
            check_live=(check_live and not reclaimed_handles),
        )
        if reclaimed_handles:
            reclaimed_pids = [h.page_id for h in reclaimed_handles]
            new_epochs = [h.allocation_epoch for h in reclaimed_handles]
            self._emit_delta(
                StateMutationKind.KV_PAGES_RECLAIMED,
                {"page_ids": reclaimed_pids, "new_epochs": new_epochs},
                check_live=check_live,
            )

    def on_inflight_started(self, ticket_id: str, access_kind: str, handles: Sequence[Any]) -> None:
        if not handles:
            return
        self._emit_delta(
            StateMutationKind.PREFIX_INFLIGHT_STARTED,
            {
                "ticket_id": ticket_id,
                "access_kind": access_kind,
                "page_ids": [h.page_id for h in handles],
            },
            check_live=True,
        )

    def on_inflight_finished(self, ticket_id: str, handles: Sequence[Any]) -> None:
        if not handles:
            return
        self._emit_delta(
            StateMutationKind.PREFIX_INFLIGHT_FINISHED,
            {
                "ticket_id": ticket_id,
                "page_ids": [h.page_id for h in handles],
            },
            check_live=True,
        )

    def on_commit_write_nonstructural(self, request_id: str) -> None:
        """Record that PagedKVStore.commit_write incremented table_version without changing pages."""
        self._non_structural_tv[request_id] = self._non_structural_tv.get(request_id, 0) + 1

    def on_chunk_committed(
        self,
        rt: Any,
        *,
        row_type: str,
        start_token: int,
        end_token: int,
        committed_tokens: int,
        is_final_chunk: bool,
    ) -> None:
        self._emit_delta(
            StateMutationKind.CHUNK_COMMITTED,
            {
                "request_id": str(rt.request.request_id),
                "row_type": row_type,
                "start_token": start_token,
                "end_token": end_token,
                "committed_tokens": committed_tokens,
                "is_final_chunk": is_final_chunk,
                "kv_valid_tokens": rt.kv_valid_tokens,
                "state_after": rt.phase,
            },
            check_live=True,
        )

    def on_chunk_aborted(
        self,
        *,
        request_id: str,
        row_type: str,
        start_token: int,
        end_token: int,
        aborted_tokens: int,
        reason: str,
    ) -> None:
        self._emit_delta(
            StateMutationKind.CHUNK_ABORTED,
            {
                "request_id": request_id,
                "row_type": row_type,
                "start_token": start_token,
                "end_token": end_token,
                "aborted_tokens": aborted_tokens,
                "reason": reason,
            },
            check_live=True,
        )

    def on_preempt_pending(self, request_id: str) -> None:
        self._emit_delta(
            StateMutationKind.REQUEST_PREEMPT_PENDING,
            {
                "request_id": request_id,
                "snapshot_version": self._engine._snapshot_version,
            },
            check_live=True,
        )

    def on_preempted(
        self,
        rt: Any,
        detached_private_handles: Sequence[Any],
        *,
        had_empty_table: bool,
    ) -> None:
        rid = str(rt.request.request_id)
        self._preemption_counts[rid] = int(rt.preemption_count)
        if had_empty_table:
            self._non_structural_tv[rid] = self._non_structural_tv.get(rid, 0) + 1
        paged_store = self._engine._paged_store
        assert paged_store is not None
        detached_pids = [h.page_id for h in detached_private_handles]
        new_epochs = [paged_store.allocator.page_epoch(pid) for pid in detached_pids]
        self._emit_delta(
            StateMutationKind.REQUEST_PREEMPTED,
            {
                "request_id": rid,
                "detached_page_ids": detached_pids,
                "new_epochs": new_epochs,
                "preemption_count": rt.preemption_count,
                "request_generation": rt.request_generation,
                "snapshot_version": self._engine._snapshot_version,
            },
            check_live=True,
        )

    def on_resume_started(self, request_id: str) -> None:
        self._emit_delta(
            StateMutationKind.REQUEST_RESUME_STARTED,
            {
                "request_id": request_id,
                "snapshot_version": self._engine._snapshot_version,
            },
            check_live=True,
        )

    def on_resumed(self, rt: Any, logits_digest: str) -> None:
        self._emit_delta(
            StateMutationKind.REQUEST_RESUMED,
            {
                "request_id": str(rt.request.request_id),
                "base_next_logits_digest": logits_digest,
                "kv_valid_tokens": rt.kv_valid_tokens,
                "committed_context_tokens": rt.committed_context_tokens,
                "recompute_chunks_committed": rt.recompute_chunks_committed,
            },
            check_live=True,
        )

    def on_token_committed(self, rt: Any, *, query_tokens_count: int) -> None:
        draw_digest = sha256_json(
            [
                [addr.absolute_output_pos, addr.draw_kind, addr.draw_index]
                for addr in rt.sampling.committed_draw_addresses
            ]
        )
        self._emit_delta(
            StateMutationKind.REQUEST_TOKEN_COMMITTED,
            {
                "request_id": str(rt.request.request_id),
                "query_tokens_count": query_tokens_count,
                "output_tokens": len(rt.output),
                "next_output_position": rt.sampling.next_output_position,
                "rng_draws_consumed": rt.sampling.rng_draws_consumed,
                "committed_draw_addresses_digest": draw_digest,
                "kv_valid_tokens": rt.kv_valid_tokens,
                "committed_context_tokens": rt.committed_context_tokens,
                "prefill_chunks_committed": rt.prefill_chunks_committed,
            },
            check_live=True,
        )

    def on_resource_exhausted(self, request_id: str, error_code: str) -> None:
        self._emit_delta(
            StateMutationKind.REQUEST_RESOURCE_EXHAUSTED,
            {
                "request_id": request_id,
                "error_code": error_code,
                "snapshot_version": self._engine._snapshot_version,
            },
            check_live=True,
        )

    def on_terminal_decided(self, rt: Any) -> None:
        self._emit_delta(
            StateMutationKind.REQUEST_TERMINAL_DECIDED,
            {
                "request_id": str(rt.request.request_id),
                "terminal_outcome": rt.outcome,
                "finish_reason": rt.finish_reason,
                "error_code": rt.error_code,
                "cancellation_id": rt.cancellation_id,
            },
            check_live=True,
        )

    def effective_table_version(self, request_id: str, raw_table_version: int) -> int:
        return self._tv_base_offset.get(request_id, 0) + max(
            0, raw_table_version - self._non_structural_tv.get(request_id, 0)
        )

    def on_pages_released_for_requeue(
        self,
        request_id: str,
        *,
        had_pages: bool,
        prev_table_version: int,
    ) -> None:
        new_tv = prev_table_version + (1 if had_pages else 0)
        self._final_table_versions[request_id] = new_tv
        self._tv_base_offset[request_id] = new_tv
        self._non_structural_tv.pop(request_id, None)

    def begin_terminal_release(self, rt: Any, queue_name: str) -> None:
        """Track a popped runtime until REQUEST_TERMINAL_READY commits."""
        rid = str(rt.request.request_id)
        self._pending_terminal_rts[rid] = (rt, queue_name)

    def on_pages_released_for_terminal(
        self,
        rt: Any,
        detached_private_handles: Sequence[Any],
        *,
        had_pages: bool,
        prev_table_version: int,
    ) -> None:
        rid = str(rt.request.request_id)
        if had_pages:
            self._final_table_versions[rid] = prev_table_version + 1
        else:
            self._final_table_versions[rid] = prev_table_version
        self._tv_base_offset.pop(rid, None)
        self._non_structural_tv.pop(rid, None)

        paged_store = self._engine._paged_store
        assert paged_store is not None
        pids = [h.page_id for h in detached_private_handles]
        new_epochs = [paged_store.allocator.page_epoch(pid) for pid in pids]
        self._emit_delta(
            StateMutationKind.KV_PAGES_DETACHED_PENDING_FREE,
            {
                "request_id": rid,
                "page_ids": pids,
                "clear_page_table": True,
                "kv_valid_tokens": rt.kv_valid_tokens,
            },
            check_live=(len(pids) == 0),
        )
        if pids:
            self._emit_delta(
                StateMutationKind.KV_PAGES_RECLAIMED,
                {"page_ids": pids, "new_epochs": new_epochs},
                check_live=True,
            )

    def on_terminal_ready(self, rt: Any) -> None:
        rid = str(rt.request.request_id)
        draw_digest = sha256_json(
            [
                [addr.absolute_output_pos, addr.draw_kind, addr.draw_index]
                for addr in rt.sampling.committed_draw_addresses
            ]
        )
        self._output_entries[rid] = {
            "request_id": rid,
            "outcome": rt.outcome,
            "finish_reason": rt.finish_reason,
            "error_code": rt.error_code,
            "cancellation_id": rt.cancellation_id,
            "output_tokens": len(rt.output),
            "next_output_position": rt.sampling.next_output_position,
            "rng_draws_consumed": rt.sampling.rng_draws_consumed,
            "committed_draw_addresses_digest": draw_digest,
            "reused_prefix_tokens": self._reused_prefix_counts.get(rid, rt.reused_prefix_tokens),
            "preemption_count": self._preemption_counts.get(rid, rt.preemption_count),
        }
        if not self._r1_active():
            self._pending_terminal_rts.pop(rid, None)
            return
        self._completed_states[rid] = self._build_request_control_state(rt, completed=True)
        self._emit_delta(
            StateMutationKind.REQUEST_TERMINAL_READY,
            {
                "request_id": rid,
                "terminal_outcome": rt.outcome,
                "finish_reason": rt.finish_reason,
                "error_code": rt.error_code,
                "cancellation_id": rt.cancellation_id,
                "snapshot_version": self._engine._snapshot_version,
            },
            check_live=True,
        )
        self._pending_terminal_rts.pop(rid, None)

    def on_step_committed(self, old_step_id: int) -> None:
        self._current_step_batch = None
        if not self._r1_active():
            return
        self._emit_delta(
            StateMutationKind.SCHEDULER_STEP_COMMITTED,
            {
                "step_id": old_step_id,
                "next_step_id": self._engine._step_id,
                "snapshot_version": self._engine._snapshot_version,
            },
            step_id=old_step_id,
            check_live=True,
        )
        if (
            self._r1_active()
            and self._engine._step_id > 0
            and self._engine._step_id % self._checkpoint_interval_steps == 0
            and self._prev_state is not None
            and self._prev_digest is not None
        ):
            ckpt = EngineCheckpointV1(
                at_state_seq_no=self._state_seq_no,
                step_id=self._engine._step_id,
                commit_timestamp_ns=self._next_monotonic_ns(),
                state=self._prev_state,
                state_digest=self._prev_digest,
            )
            if self._session is not None:
                try:
                    self._session.record_checkpoint(ckpt)
                except Exception as exc:
                    self._r1_broken = True
                    self._broken_reason = f"periodic_checkpoint_failed:{exc}"
            else:
                ckpt_size = len(canonical_json_bytes(ckpt.to_dict()))
                if self._buffered_bytes + ckpt_size <= self._quotas.max_bundle_bytes:
                    self._buffered_checkpoints.append(ckpt)
                    self._buffered_bytes += ckpt_size
                else:
                    self._buffered_truncated = True

    def mark_incomplete(self, reason: str) -> None:
        self._r1_broken = True
        self._broken_reason = reason
        if self._session is not None and not self._session.is_closed:
            self._session.mark_incomplete(reason)

    @property
    def status_summary(self) -> dict[str, Any]:
        if self._session is not None:
            summary = self._session.status_summary()
        else:
            summary = {
                "capture_bundle_version": 1,
                "capture_kind": ENGINE_R1_CAPTURE_KIND if self._capture_profile == "engine-r1" else ENGINE_R0_CAPTURE_KIND,
                "finalized": self._finalized,
                "closed": self._finalized,
                "replayable": not self._r1_broken,
                "replay_capability": "R1" if (self._capture_profile == "engine-r1" and not self._r1_broken) else "R0",
                "truncated": False,
                "truncation_reason": None,
                "non_replayable_reasons": [self._broken_reason] if self._broken_reason else [],
                "critical_event_drop_count": 0,
                "noncritical_event_drop_count": 0,
                "privacy_mode": self._input_capture_mode,
                "event_count": len(self._buffered_events),
                "delta_count": len(self._buffered_deltas),
                "checkpoint_count": len(self._buffered_checkpoints),
            }
        summary["capture_profile"] = self._capture_profile
        summary["checkpoint_interval_steps"] = self._checkpoint_interval_steps
        return summary

    def _populate_session_summaries(self, session: EngineR1CaptureSession) -> None:
        eng = self._engine
        session.set_workload(
            {"requests": [self._workload_entries[k] for k in sorted(self._workload_entries)]}
        )
        session.set_output_summary(
            {
                "requests": {k: self._output_entries[k] for k in sorted(self._output_entries)},
                "rejected_count": int(getattr(eng, "_rejected_count", 0)),
            }
        )
        metric_record: dict[str, Any] = {
            "schema_version": 1,
            "registry_id": "illm.metric-registry.v1",
            "registry_digest": registry_digest(),
            "conformance": registry_conformance(metric_registry()),
        }
        try:
            metric_record["streaming_metrics"] = eng.metrics()
        except IllmError as exc:
            metric_record["metrics_incomplete_reason"] = exc.message
        session.record_metric(metric_record)

    def finalize(self) -> dict[str, Any] | None:
        if self._finalized:
            return self._final_result
        if self._session is None:
            self._finalized = True
            self._final_result = self.status_summary
            return self._final_result

        if self._session.is_closed:
            self._finalized = True
            self._final_result = self.status_summary
            return self._final_result

        if self._r1_broken or self._engine._unhealthy:
            result = self._session.mark_incomplete(self._broken_reason or "ENGINE_UNHEALTHY")
            self._finalized = True
            self._final_result = result
            return result

        self._populate_session_summaries(self._session)
        manifest = self._session.finalize()
        self._finalized = True
        self._final_result = manifest
        return manifest

    def export_to(self, path: Path | str) -> dict[str, Any]:
        if self._session is not None:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "capture_path was already configured at Engine initialization; use finalize_r1_capture()",
            )
        target = Path(path)
        capture_kind = ENGINE_R1_CAPTURE_KIND if self._capture_profile == "engine-r1" else ENGINE_R0_CAPTURE_KIND
        session = EngineR1CaptureSession(
            root=target,
            identity=self._identity_dict,
            engine_config=self._engine_config_dict,
            environment=self._environment_dict,
            workload={"requests": []},
            model_graph=self._model_graph_dict,
            output_summary={"requests": {}, "rejected_count": 0},
            capture_kind=capture_kind,
            privacy_mode=self._input_capture_mode,
            checkpoint_interval_steps=self._checkpoint_interval_steps,
            quotas=self._quotas,
            auto_flush=True,
        )
        for ev in self._buffered_events:
            session.record_event(ev)
        for ckpt in self._buffered_checkpoints:
            session.record_checkpoint(ckpt)
        for delta, st in self._buffered_deltas:
            session.record_delta(delta, state=st)
        self._session = session
        self._buffered_events.clear()
        self._buffered_checkpoints.clear()
        self._buffered_deltas.clear()
        return self.finalize() or session.status_summary()
