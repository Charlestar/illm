"""Read-only, torch-free V0.8 Replay Query Model (consumed by `--mode query`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Mapping

from illm.canonical import sha256_json
from illm.domain.errors import ErrorCode, IllmError
from illm.observability.trace_export import replay_engine_r0_trace
from illm.replay.engine_r1 import R1BundleReaderProtocol, replay_r1_stream
from illm.replay.state_v1 import (
    DIGEST_SCHEMA_VERSION_V1,
    EngineCheckpointV1,
    EngineControlStateV1,
    STATE_SCHEMA_VERSION_V1,
    StateDeltaV1,
    apply_state_delta,
    compute_state_diff_path,
    compute_state_digest,
    validate_control_state_invariants,
)

if TYPE_CHECKING:
    from illm.capture.engine_r1 import EngineR1CaptureBundle

__all__ = [
    "QUERY_MODEL_SCHEMA_VERSION_V1",
    "ReplayQueryModelV1",
    "build_replay_query_model",
]

QUERY_MODEL_SCHEMA_VERSION_V1 = 1


@dataclass(frozen=True, slots=True)
class _TimelineSnapshot:
    state_seq_no: int
    step_id: int
    delta_step_id: int
    commit_timestamp_ns: int
    mutation_kind: str
    state_digest: str
    state: EngineControlStateV1


@dataclass(frozen=True, slots=True)
class ReplayQueryModelV1:
    """Immutable, read-only canonical query/view model over a Capture Bundle v1."""

    schema_version: int
    bundle_summary: dict[str, Any]
    evidence_boundaries: dict[str, Any]
    requests: dict[str, dict[str, Any]]
    steps: list[dict[str, Any]]
    kv_timeline: list[dict[str, Any]]
    causal_links: list[dict[str, Any]]
    _timeline: tuple[_TimelineSnapshot, ...] = field(default=(), repr=False)
    _timeline_by_seq: dict[int, _TimelineSnapshot] = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "bundle_summary": self.bundle_summary,
            "evidence_boundaries": self.evidence_boundaries,
            "requests": self.requests,
            "steps": self.steps,
            "kv_timeline": self.kv_timeline,
            "causal_links": self.causal_links,
        }

    def canonical_dict(self) -> dict[str, Any]:
        return self.to_dict()

    def cursor_lookup(
        self,
        *,
        at_timestamp_ns: int | None = None,
        at_state_seq_no: int | None = None,
    ) -> dict[str, Any]:
        """Resolve a consistent read-only control-plane + causal snapshot at a cursor."""
        if at_timestamp_ns is not None and at_state_seq_no is not None:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "cursor_lookup accepts either at_timestamp_ns or at_state_seq_no, not both",
            )
        if at_timestamp_ns is None and at_state_seq_no is None:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "cursor_lookup requires either at_timestamp_ns or at_state_seq_no",
            )
        if not self._timeline:
            if self.bundle_summary.get("truncated") or not self.bundle_summary.get("finalized"):
                raise IllmError(
                    ErrorCode.CAPTURE_INCOMPLETE,
                    "cursor_lookup unavailable on truncated or unfinalized bundle",
                    {"replay_capability": self.bundle_summary.get("replay_capability")},
                )
            raise IllmError(
                ErrorCode.UNSUPPORTED_SCHEMA,
                "cursor_lookup requires an R1 state timeline",
                {"replay_capability": self.bundle_summary.get("replay_capability")},
            )

        target_snap: _TimelineSnapshot | None = None
        if at_state_seq_no is not None:
            if type(at_state_seq_no) is not int or at_state_seq_no < 0:
                raise IllmError(ErrorCode.INVALID_ARGUMENT, "at_state_seq_no must be a nonnegative integer")
            target_snap = self._timeline_by_seq.get(at_state_seq_no)
            if target_snap is None:
                min_seq = min(self._timeline_by_seq)
                max_seq = max(self._timeline_by_seq)
                raise IllmError(
                    ErrorCode.INVALID_ARGUMENT,
                    "at_state_seq_no is outside recorded checkpoint/delta range",
                    {"at_state_seq_no": at_state_seq_no, "min_state_seq_no": min_seq, "max_state_seq_no": max_seq},
                )
        else:
            assert at_timestamp_ns is not None
            if type(at_timestamp_ns) is not int or at_timestamp_ns < 0:
                raise IllmError(ErrorCode.INVALID_ARGUMENT, "at_timestamp_ns must be a nonnegative integer")
            initial_snap = min(self._timeline, key=lambda item: item.state_seq_no)
            if at_timestamp_ns < initial_snap.commit_timestamp_ns:
                raise IllmError(
                    ErrorCode.INVALID_ARGUMENT,
                    "at_timestamp_ns precedes initial checkpoint commit_timestamp_ns",
                    {
                        "at_timestamp_ns": at_timestamp_ns,
                        "initial_checkpoint_commit_timestamp_ns": initial_snap.commit_timestamp_ns,
                    },
                )
            eligible = [snap for snap in self._timeline if snap.commit_timestamp_ns <= at_timestamp_ns]
            # Deterministic tie-breaking strictly by state_seq_no (never file order)
            target_snap = max(eligible, key=lambda item: item.state_seq_no)

        state = target_snap.state
        active_links = [
            link
            for link in self.causal_links
            if link["state_seq_no"] is None or int(link["state_seq_no"]) <= target_snap.state_seq_no
        ]
        return {
            "state_seq_no": target_snap.state_seq_no,
            "step_id": target_snap.step_id,
            "commit_timestamp_ns": target_snap.commit_timestamp_ns,
            "mutation_kind": target_snap.mutation_kind,
            "state_digest": target_snap.state_digest,
            "queues": state.queues.canonical_dict(),
            "requests": {rid: req.canonical_dict() for rid, req in sorted(state.requests.items())},
            "current_step_batch": (
                None if state.current_step_batch is None else state.current_step_batch.canonical_dict()
            ),
            "allocator": state.allocator.canonical_dict(),
            "prefix_index": state.prefix_index.canonical_dict(),
            "causal_links": active_links,
            "evidence_boundaries": self.evidence_boundaries,
        }


def _collect_r1_timeline(
    bundle: R1BundleReaderProtocol,
) -> tuple[list[_TimelineSnapshot], list[StateDeltaV1]]:
    checkpoint: EngineCheckpointV1 = bundle.load_checkpoint(None)
    deltas = list(bundle.iter_deltas(start_seq_no=checkpoint.at_state_seq_no + 1))
    digests = list(bundle.iter_digests())

    # Validate full stream integrity via M1 pure R1 reducer first
    replay_r1_stream(
        checkpoint,
        deltas,
        digests,
        assert_digests=True,
    )

    digest_by_seq: dict[int, Mapping[str, Any]] = {
        int(entry["state_seq_no"]): entry for entry in digests
    }

    snapshots: list[_TimelineSnapshot] = [
        _TimelineSnapshot(
            state_seq_no=checkpoint.at_state_seq_no,
            step_id=checkpoint.state.step_id,
            delta_step_id=checkpoint.step_id,
            commit_timestamp_ns=checkpoint.commit_timestamp_ns,
            mutation_kind="CHECKPOINT",
            state_digest=checkpoint.state_digest,
            state=checkpoint.state,
        )
    ]
    current_state = checkpoint.state
    for delta in deltas:
        next_state = apply_state_delta(current_state, delta)
        validate_control_state_invariants(next_state)
        next_digest = compute_state_digest(next_state)
        rec = digest_by_seq.get(delta.state_seq_no)
        if rec is not None and rec.get("state_digest") != next_digest:
            rec_state = rec.get("state")
            first_path = (
                compute_state_diff_path(rec_state, next_state.canonical_dict())
                if isinstance(rec_state, Mapping)
                else None
            )
            raise IllmError(
                ErrorCode.REPLAY_DIVERGED,
                "state digest mismatch during query model construction",
                {"state_seq_no": delta.state_seq_no, "first_path": first_path},
            )
        snapshots.append(
            _TimelineSnapshot(
                state_seq_no=delta.state_seq_no,
                step_id=next_state.step_id,
                delta_step_id=delta.step_id,
                commit_timestamp_ns=delta.commit_timestamp_ns,
                mutation_kind=delta.mutation_kind.value,
                state_digest=next_digest,
                state=next_state,
            )
        )
        current_state = next_state

    return snapshots, deltas


def _add_link(
    edge_set: set[tuple[str, str, str, str, str, int | None, int | None]],
    *,
    source_type: str,
    source_id: str,
    target_type: str,
    target_id: str,
    relation: str,
    step_id: int | None,
    state_seq_no: int | None,
) -> None:
    edge_set.add((source_type, source_id, target_type, target_id, relation, step_id, state_seq_no))


def _ensure_req(requests: dict[str, dict[str, Any]], rid: str) -> dict[str, Any]:
    if rid not in requests:
        requests[rid] = {
            "request_id": rid,
            "enqueue_seq_no": None,
            "prompt_tokens": None,
            "max_new_tokens": None,
            "output_tokens": 0,
            "next_output_position": 0,
            "rng_draws_consumed": 0,
            "committed_draw_addresses_digest": None,
            "terminal_outcome": None,
            "finish_reason": None,
            "error_code": None,
            "cancellation_id": None,
            "matched_prefix_tokens": 0,
            "reused_prefix_tokens": 0,
            "forced_recompute_tokens": 0,
            "preemption_count": 0,
            "prefill_chunks_committed": 0,
            "recompute_chunks_committed": 0,
            "phase_transitions": [],
            "chunk_progress": [],
            "linked_step_ids": [],
            "linked_group_ids": [],
            "linked_page_ids": [],
            "linked_extent_ids": [],
            "final_state": None,
        }
    return requests[rid]


def _ensure_step(steps_map: dict[int, dict[str, Any]], step_id: int) -> dict[str, Any]:
    if step_id not in steps_map:
        steps_map[step_id] = {
            "step_id": step_id,
            "state_seq_no_start": None,
            "state_seq_no_end": None,
            "commit_timestamp_ns": None,
            "group_id": None,
            "group_kind": None,
            "selected_request_ids": [],
            "deferred_request_ids": [],
            "preempted_request_ids": [],
            "budget_tokens_used": 0,
            "plan_digest": None,
            "rolled_back": False,
            "decisions": [],
            "linked_request_ids": [],
        }
    return steps_map[step_id]


def build_replay_query_model(bundle: EngineR1CaptureBundle) -> ReplayQueryModelV1:
    """Build a read-only ReplayQueryModelV1 purely from verified R0/R1 bundle outputs."""
    manifest = bundle.manifest
    r0_result = replay_engine_r0_trace(bundle.events, manifest=manifest, allow_truncated=True)

    quarantined = bool(getattr(bundle, "quarantined", False))
    quarantine_report = dict(getattr(bundle, "quarantine_report", {}))
    truncated = bool(manifest.get("truncated", False))
    finalized = bool(manifest.get("finalized", False))
    replayable = bool(manifest.get("replayable", False))
    crit_drops = int(manifest.get("critical_event_drop_count", 0))
    noncrit_drops = int(manifest.get("noncritical_event_drop_count", 0))
    declared_cap = str(manifest.get("replay_capability", "NON_REPLAYABLE"))

    r1_enabled = (
        not quarantined
        and declared_cap == "R1"
        and finalized
        and replayable
        and not truncated
        and crit_drops == 0
    )

    schema_compatible = (
        manifest.get("capture_bundle_version") == 1
        and manifest.get("state_schema_version") == STATE_SCHEMA_VERSION_V1
        and manifest.get("digest_schema_version") == DIGEST_SCHEMA_VERSION_V1
    )

    timeline_snaps: list[_TimelineSnapshot] = []
    deltas: list[StateDeltaV1] = []
    if r1_enabled:
        timeline_snaps, deltas = _collect_r1_timeline(bundle)

    effective_cap = "R1" if (r1_enabled and timeline_snaps) else r0_result.replay_capability
    if quarantined and not r0_result.events:
        effective_cap = declared_cap

    measured_sources = ["events.jsonl", "monotonic_ns", "created_at_utc"]
    if quarantined:
        measured_sources = list(quarantine_report.get("verified_artifacts", []))
    derived_sources = ["trace.json", "causal_links", "r0_event_timeline"]
    if timeline_snaps:
        derived_sources.extend(["reduced_r1_control_state", "kv_timeline", "state_digests"])

    evidence_boundaries: dict[str, Any] = {
        "measured": sorted(set(measured_sources)),
        "derived": sorted(set(derived_sources)),
        "estimated": ["memory_plan_estimates", "model_graph_static_shapes"],
        "unknown": [
            "kv_tensor_values",
            "logits",
            "rng_outputs",
            "prompt_text",
            "output_text",
            "token_ids",
        ],
        "dropped": {
            "critical_event_drop_count": crit_drops,
            "noncritical_event_drop_count": noncrit_drops,
            "truncated": truncated,
            "truncation_reason": manifest.get("truncation_reason"),
        },
        "incomplete": {
            "finalized": finalized,
            "quarantined": quarantined,
            "non_replayable_reasons": list(manifest.get("non_replayable_reasons", [])),
            "corrupt_artifacts": list(quarantine_report.get("corrupt_artifacts", [])),
            "missing_artifacts": list(quarantine_report.get("missing_artifacts", [])),
        },
    }

    bundle_summary: dict[str, Any] = {
        "bundle_id": str(manifest.get("manifest_digest", sha256_json(dict(manifest)))),
        "capture_bundle_version": manifest.get("capture_bundle_version", 1),
        "capture_kind": manifest.get("capture_kind", "engine_r1_v1"),
        "replay_capability": effective_cap,
        "privacy_mode": manifest.get("privacy_mode", "metadata_only"),
        "finalized": finalized,
        "replayable": replayable,
        "truncated": truncated,
        "truncation_reason": manifest.get("truncation_reason"),
        "critical_event_drop_count": crit_drops,
        "noncritical_event_drop_count": noncrit_drops,
        "schema_compatible": schema_compatible,
        "identity": dict(manifest.get("identity", {})),
        "warnings": list(r0_result.warnings),
    }

    requests: dict[str, dict[str, Any]] = {}
    steps_map: dict[int, dict[str, Any]] = {}
    kv_timeline: list[dict[str, Any]] = []
    edge_set: set[tuple[str, str, str, str, str, int | None, int | None]] = set()
    req_steps: dict[str, set[int]] = {}
    req_groups: dict[str, set[str]] = {}
    req_pages: dict[str, set[int]] = {}
    req_extents: dict[str, set[str]] = {}

    def _track_req(rid: str) -> dict[str, Any]:
        req_steps.setdefault(rid, set())
        req_groups.setdefault(rid, set())
        req_pages.setdefault(rid, set())
        req_extents.setdefault(rid, set())
        return _ensure_req(requests, rid)

    # Seed from R0 events (DecisionRecords, chunk plans, phase changes, KV events)
    for ev in r0_result.events:
        kind = str(ev.get("kind", ""))
        payload = ev.get("payload", {})
        if not isinstance(payload, Mapping):
            continue
        ev_step = payload.get("step_id")
        ev_group = payload.get("group_id")
        ev_req = payload.get("request_id")

        if isinstance(ev_req, str) and ev_req:
            req_entry = _track_req(ev_req)
            if kind == "request.enqueued":
                req_entry["enqueue_seq_no"] = payload.get("enqueue_seq_no")
                req_entry["prompt_tokens"] = payload.get("input_tokens")
                req_entry["max_new_tokens"] = payload.get("max_new_tokens")
            elif kind == "request.phase_changed" and not timeline_snaps:
                req_entry["phase_transitions"].append(
                    {
                        "state_seq_no": None,
                        "step_id": ev_step if type(ev_step) is int else None,
                        "commit_timestamp_ns": ev.get("monotonic_ns"),
                        "from_state": payload.get("from_phase"),
                        "to_state": payload.get("to_phase"),
                        "mutation_kind": kind,
                    }
                )
            elif kind in {"scheduler.chunk_committed", "scheduler.chunk_aborted"}:
                req_entry["chunk_progress"].append(
                    {
                        "step_id": ev_step,
                        "kind": kind,
                        "row_type": payload.get("row_type"),
                        "start_token": payload.get("start_token"),
                        "end_token": payload.get("end_token"),
                        "committed_tokens": payload.get("committed_tokens"),
                        "aborted_tokens": payload.get("aborted_tokens"),
                        "is_final_chunk": payload.get("is_final_chunk"),
                        "reason": payload.get("reason"),
                    }
                )
            elif kind == "kv.prefix_lookup":
                req_entry["matched_prefix_tokens"] = payload.get("matched_prefix_tokens", 0)
                req_entry["reused_prefix_tokens"] = payload.get("reused_prefix_tokens", 0)
                req_entry["forced_recompute_tokens"] = payload.get("forced_recompute_tokens", 0)
                for eid in payload.get("extent_ids", []):
                    if isinstance(eid, str) and eid:
                        req_extents[ev_req].add(eid)
                        _add_link(
                            edge_set,
                            source_type="request",
                            source_id=ev_req,
                            target_type="extent",
                            target_id=eid,
                            relation="prefix_lookup_matched",
                            step_id=ev_step if type(ev_step) is int else None,
                            state_seq_no=None,
                        )
            elif kind == "kv.request_lease_acquired":
                eid = payload.get("extent_id")
                if isinstance(eid, str) and eid:
                    req_extents[ev_req].add(eid)
                    _add_link(
                        edge_set,
                        source_type="request",
                        source_id=ev_req,
                        target_type="extent",
                        target_id=eid,
                        relation="leased_extent",
                        step_id=ev_step if type(ev_step) is int else None,
                        state_seq_no=None,
                    )

        if type(ev_step) is int and ev_step >= 0:
            step_rec = _ensure_step(steps_map, ev_step)
            if kind == "scheduler.step":
                step_rec["plan_digest"] = payload.get("plan_digest")
                step_rec["budget_tokens_used"] = payload.get("budget_tokens_used", step_rec["budget_tokens_used"])
                if step_rec["commit_timestamp_ns"] is None:
                    step_rec["commit_timestamp_ns"] = ev.get("monotonic_ns")
            elif kind == "scheduler.batch_formed":
                step_rec["group_id"] = ev_group
                step_rec["group_kind"] = payload.get("group_kind")
                rids = [str(r) for r in payload.get("request_ids", []) if isinstance(r, str) and r]
                step_rec["selected_request_ids"] = sorted(set(step_rec["selected_request_ids"]) | set(rids))
                for rid in rids:
                    _track_req(rid)
                    req_steps[rid].add(ev_step)
                    _add_link(
                        edge_set,
                        source_type="request",
                        source_id=rid,
                        target_type="step",
                        target_id=str(ev_step),
                        relation="selected_in_step",
                        step_id=ev_step,
                        state_seq_no=None,
                    )
                    if isinstance(ev_group, str) and ev_group:
                        req_groups[rid].add(ev_group)
                        _add_link(
                            edge_set,
                            source_type="request",
                            source_id=rid,
                            target_type="group",
                            target_id=ev_group,
                            relation="member_of_batch",
                            step_id=ev_step,
                            state_seq_no=None,
                        )
                if isinstance(ev_group, str) and ev_group:
                    _add_link(
                        edge_set,
                        source_type="step",
                        source_id=str(ev_step),
                        target_type="group",
                        target_id=ev_group,
                        relation="formed_batch",
                        step_id=ev_step,
                        state_seq_no=None,
                    )
            elif kind == "scheduler.request_selected":
                step_rec["decisions"].append(
                    {
                        "kind": kind,
                        "request_id": ev_req,
                        "selected": True,
                        "group_kind": payload.get("group_kind"),
                        "reason": payload.get("reason"),
                        "compute_tokens": payload.get("compute_tokens"),
                    }
                )
                if isinstance(ev_req, str) and ev_req:
                    _track_req(ev_req)
                    req_steps[ev_req].add(ev_step)
                    if ev_req not in step_rec["selected_request_ids"]:
                        step_rec["selected_request_ids"].append(ev_req)
                    _add_link(
                        edge_set,
                        source_type="request",
                        source_id=ev_req,
                        target_type="step",
                        target_id=str(ev_step),
                        relation="selected_in_step",
                        step_id=ev_step,
                        state_seq_no=None,
                    )
            elif kind == "scheduler.request_deferred":
                step_rec["decisions"].append(
                    {
                        "kind": kind,
                        "request_id": ev_req,
                        "selected": False,
                        "reason": payload.get("reason"),
                    }
                )
                if isinstance(ev_req, str) and ev_req:
                    _track_req(ev_req)
                    req_steps[ev_req].add(ev_step)
                    if ev_req not in step_rec["deferred_request_ids"]:
                        step_rec["deferred_request_ids"].append(ev_req)
                    _add_link(
                        edge_set,
                        source_type="request",
                        source_id=ev_req,
                        target_type="step",
                        target_id=str(ev_step),
                        relation="deferred_in_step",
                        step_id=ev_step,
                        state_seq_no=None,
                    )
            elif kind == "scheduler.prefill_chunk_planned":
                step_rec["decisions"].append(
                    {
                        "kind": kind,
                        "request_id": ev_req,
                        "selected": True,
                        "row_type": payload.get("row_type"),
                        "start_token": payload.get("start_token"),
                        "end_token": payload.get("end_token"),
                        "planned_tokens": payload.get("planned_tokens"),
                        "reason": payload.get("reason"),
                    }
                )
            elif kind == "scheduler.decode_budget_reserved":
                step_rec["decisions"].append(
                    {
                        "kind": kind,
                        "policy": payload.get("policy"),
                        "reserved_request_ids": list(payload.get("reserved_request_ids", [])),
                        "deferred_request_ids": list(payload.get("deferred_request_ids", [])),
                        "reserved_tokens": payload.get("reserved_tokens"),
                    }
                )
            elif kind == "scheduler.plan_rolled_back":
                step_rec["rolled_back"] = True

    # Enrich from verified R1 state timeline (if available)
    prev_states: dict[str, str] = {}
    for snap in timeline_snaps:
        st = snap.state
        seq = snap.state_seq_no
        sid = snap.delta_step_id

        step_rec = _ensure_step(steps_map, sid)
        if step_rec["state_seq_no_start"] is None or seq < step_rec["state_seq_no_start"]:
            step_rec["state_seq_no_start"] = seq
        if step_rec["state_seq_no_end"] is None or seq > step_rec["state_seq_no_end"]:
            step_rec["state_seq_no_end"] = seq
        step_rec["commit_timestamp_ns"] = snap.commit_timestamp_ns

        if st.current_step_batch is not None:
            batch = st.current_step_batch
            b_step = _ensure_step(steps_map, batch.step_id)
            b_step["group_id"] = batch.group_id
            b_step["group_kind"] = batch.group_kind
            b_step["selected_request_ids"] = list(batch.selected_request_ids)
            b_step["deferred_request_ids"] = list(batch.deferred_request_ids)
            b_step["plan_digest"] = batch.plan_digest
            b_step["budget_tokens_used"] = batch.budget_tokens_used
            b_step["rolled_back"] = bool(b_step["rolled_back"] or batch.rolled_back)

            _add_link(
                edge_set,
                source_type="step",
                source_id=str(batch.step_id),
                target_type="group",
                target_id=batch.group_id,
                relation="formed_batch",
                step_id=batch.step_id,
                state_seq_no=seq,
            )
            for rid in batch.selected_request_ids:
                _track_req(rid)
                req_steps[rid].add(batch.step_id)
                req_groups[rid].add(batch.group_id)
                _add_link(
                    edge_set,
                    source_type="request",
                    source_id=rid,
                    target_type="step",
                    target_id=str(batch.step_id),
                    relation="selected_in_step",
                    step_id=batch.step_id,
                    state_seq_no=seq,
                )
                _add_link(
                    edge_set,
                    source_type="request",
                    source_id=rid,
                    target_type="group",
                    target_id=batch.group_id,
                    relation="member_of_batch",
                    step_id=batch.step_id,
                    state_seq_no=seq,
                )
            for rid in batch.deferred_request_ids:
                _track_req(rid)
                req_steps[rid].add(batch.step_id)
                _add_link(
                    edge_set,
                    source_type="request",
                    source_id=rid,
                    target_type="step",
                    target_id=str(batch.step_id),
                    relation="deferred_in_step",
                    step_id=batch.step_id,
                    state_seq_no=seq,
                )

        for rid, req in sorted(st.requests.items()):
            req_entry = _track_req(rid)
            prev_st = prev_states.get(rid)
            if prev_st != req.state:
                req_entry["phase_transitions"].append(
                    {
                        "state_seq_no": seq,
                        "step_id": sid,
                        "commit_timestamp_ns": snap.commit_timestamp_ns,
                        "from_state": prev_st,
                        "to_state": req.state,
                        "mutation_kind": snap.mutation_kind,
                    }
                )
                prev_states[rid] = req.state
            if req.state == "PREEMPTED" and rid not in step_rec["preempted_request_ids"]:
                step_rec["preempted_request_ids"].append(rid)

            for pid in req.page_table:
                req_pages[rid].add(pid)
                _add_link(
                    edge_set,
                    source_type="request",
                    source_id=rid,
                    target_type="page",
                    target_id=str(pid),
                    relation="leased_page",
                    step_id=sid,
                    state_seq_no=seq,
                )
            for eid in req.acquired_extent_ids:
                req_extents[rid].add(eid)
                _add_link(
                    edge_set,
                    source_type="request",
                    source_id=rid,
                    target_type="extent",
                    target_id=eid,
                    relation="leased_extent",
                    step_id=sid,
                    state_seq_no=seq,
                )

        for eid, ext in sorted(st.prefix_index.extents.items()):
            for pid in ext.page_ids:
                _add_link(
                    edge_set,
                    source_type="extent",
                    source_id=eid,
                    target_type="page",
                    target_id=str(pid),
                    relation="backed_by_page",
                    step_id=sid,
                    state_seq_no=seq,
                )

        kv_timeline.append(
            {
                "state_seq_no": seq,
                "step_id": sid,
                "commit_timestamp_ns": snap.commit_timestamp_ns,
                "mutation_kind": snap.mutation_kind,
                "state_digest": snap.state_digest,
                "pages": {
                    str(pid): {
                        "page_id": page.page_id,
                        "state": page.state,
                        "allocation_epoch": page.allocation_epoch,
                        "owner_request_id": page.owner_request_id,
                        "request_leases": dict(page.request_leases),
                        "inflight_tickets": dict(page.inflight_tickets),
                        "ownership": page.ownership.to_dict(),
                    }
                    for pid, page in sorted(st.allocator.pages.items())
                },
                "page_tables": {
                    rid: list(req.page_table)
                    for rid, req in sorted(st.requests.items())
                    if req.page_table
                },
                "prefix_index_version": st.prefix_index.index_version,
                "extents": {
                    eid: {
                        "extent_id": ext.extent_id,
                        "opaque_path_id": ext.opaque_path_id,
                        "parent_extent_id": ext.parent_extent_id,
                        "token_count": ext.token_count,
                        "page_ids": list(ext.page_ids),
                        "lru_seq": ext.lru_seq,
                        "is_leaf": ext.is_leaf,
                        "ownership": ext.ownership.to_dict(),
                    }
                    for eid, ext in sorted(st.prefix_index.extents.items())
                },
            }
        )

    if timeline_snaps:
        final_state = timeline_snaps[-1].state
        for rid, req in sorted(final_state.requests.items()):
            req_entry = _track_req(rid)
            req_entry.update(
                {
                    "enqueue_seq_no": req.enqueue_seq_no,
                    "prompt_tokens": req.prompt_tokens,
                    "max_new_tokens": req.max_new_tokens,
                    "output_tokens": req.output_tokens,
                    "next_output_position": req.next_output_position,
                    "rng_draws_consumed": req.rng_draws_consumed,
                    "committed_draw_addresses_digest": req.committed_draw_addresses_digest,
                    "terminal_outcome": req.terminal_outcome,
                    "finish_reason": req.finish_reason,
                    "error_code": req.error_code,
                    "cancellation_id": req.cancellation_id,
                    "matched_prefix_tokens": req.matched_prefix_tokens,
                    "reused_prefix_tokens": req.reused_prefix_tokens,
                    "forced_recompute_tokens": req.forced_recompute_tokens,
                    "preemption_count": req.preemption_count,
                    "prefill_chunks_committed": req.prefill_chunks_committed,
                    "recompute_chunks_committed": req.recompute_chunks_committed,
                    "final_state": req.canonical_dict(),
                }
            )

    for rid, req_entry in requests.items():
        req_entry["linked_step_ids"] = sorted(req_steps.get(rid, set()))
        req_entry["linked_group_ids"] = sorted(req_groups.get(rid, set()))
        req_entry["linked_page_ids"] = sorted(req_pages.get(rid, set()))
        req_entry["linked_extent_ids"] = sorted(req_extents.get(rid, set()))

    for sid, step_rec in steps_map.items():
        linked_rids = set(step_rec["selected_request_ids"]) | set(step_rec["deferred_request_ids"]) | set(
            step_rec["preempted_request_ids"]
        )
        for rid, sids in req_steps.items():
            if sid in sids:
                linked_rids.add(rid)
        step_rec["linked_request_ids"] = sorted(linked_rids)
        step_rec["selected_request_ids"] = sorted(set(step_rec["selected_request_ids"]))
        step_rec["deferred_request_ids"] = sorted(set(step_rec["deferred_request_ids"]))
        step_rec["preempted_request_ids"] = sorted(set(step_rec["preempted_request_ids"]))

    ordered_steps = [steps_map[sid] for sid in sorted(steps_map)]
    ordered_requests = {rid: requests[rid] for rid in sorted(requests)}
    ordered_links = [
        {
            "source_type": src_t,
            "source_id": src_id,
            "target_type": dst_t,
            "target_id": dst_id,
            "relation": rel,
            "step_id": sid,
            "state_seq_no": seq_no,
        }
        for src_t, src_id, dst_t, dst_id, rel, sid, seq_no in sorted(
            edge_set,
            key=lambda item: (
                item[0],
                item[1],
                item[2],
                item[3],
                item[4],
                -1 if item[5] is None else item[5],
                -1 if item[6] is None else item[6],
            ),
        )
    ]

    timeline_tuple = tuple(sorted(timeline_snaps, key=lambda item: item.state_seq_no))
    timeline_by_seq = {snap.state_seq_no: snap for snap in timeline_tuple}

    return ReplayQueryModelV1(
        schema_version=QUERY_MODEL_SCHEMA_VERSION_V1,
        bundle_summary=bundle_summary,
        evidence_boundaries=evidence_boundaries,
        requests=ordered_requests,
        steps=ordered_steps,
        kv_timeline=kv_timeline,
        causal_links=ordered_links,
        _timeline=timeline_tuple,
        _timeline_by_seq=timeline_by_seq,
    )
