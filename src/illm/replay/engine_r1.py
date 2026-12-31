"""Pure, torch-free V0.8 R1 control-plane replay reducer & divergence reporter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Protocol, runtime_checkable

from illm.domain.errors import ErrorCode, IllmError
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

__all__ = [
    "R1BundleReaderProtocol",
    "R1ReplayResult",
    "replay_engine_r1",
    "replay_r1_stream",
]


@runtime_checkable
class R1BundleReaderProtocol(Protocol):
    """Structural protocol decoupling R1 replay from M2 capture bundle implementation."""

    @property
    def manifest(self) -> Mapping[str, Any]: ...

    def load_checkpoint(self, at_state_seq_no: int | None = None) -> EngineCheckpointV1: ...

    def iter_deltas(self, start_seq_no: int = 1) -> Iterable[StateDeltaV1]: ...

    def iter_digests(self) -> Iterable[Mapping[str, Any]]: ...


@dataclass(frozen=True, slots=True)
class R1ReplayResult:
    mode: str
    start_state_seq_no: int
    final_state_seq_no: int
    step_id: int
    deltas_applied: int
    asserted_digests: bool
    initial_state_digest: str
    final_state_digest: str
    state: EngineControlStateV1

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "start_state_seq_no": self.start_state_seq_no,
            "final_state_seq_no": self.final_state_seq_no,
            "step_id": self.step_id,
            "deltas_applied": self.deltas_applied,
            "asserted_digests": self.asserted_digests,
            "initial_state_digest": self.initial_state_digest,
            "final_state_digest": self.final_state_digest,
            "numerical_reexecution": False,
        }


def _index_expected_digests(
    expected_digests: Iterable[Mapping[str, Any]] | None,
) -> dict[int, Mapping[str, Any]] | None:
    if expected_digests is None:
        return None
    by_seq: dict[int, Mapping[str, Any]] = {}
    for entry in expected_digests:
        if not isinstance(entry, Mapping):
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "state-digests entry must be an object")
        seq = entry.get("state_seq_no")
        if type(seq) is not int or seq < 0:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "state-digests entry has invalid state_seq_no")
        if seq in by_seq:
            raise IllmError(
                ErrorCode.CAPTURE_CORRUPT,
                "duplicate state_seq_no in state-digests",
                {"state_seq_no": seq},
            )
        digest = entry.get("state_digest")
        if not isinstance(digest, str) or len(digest) != 64:
            raise IllmError(
                ErrorCode.CAPTURE_CORRUPT,
                "state-digests entry has invalid state_digest",
                {"state_seq_no": seq},
            )
        by_seq[seq] = entry
    return by_seq


def replay_r1_stream(
    checkpoint: EngineCheckpointV1,
    deltas: Iterable[StateDeltaV1],
    expected_digests: Iterable[Mapping[str, Any]] | None = None,
    *,
    at_state_seq_no: int | None = None,
    assert_digests: bool = True,
) -> R1ReplayResult:
    """Pure R1 replay from a verified checkpoint over ordered StateDeltaV1 stream."""
    if not isinstance(checkpoint, EngineCheckpointV1):
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "checkpoint must be EngineCheckpointV1")
    if type(assert_digests) is not bool:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "assert_digests must be bool")
    if at_state_seq_no is not None:
        if type(at_state_seq_no) is not int or at_state_seq_no < checkpoint.at_state_seq_no:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "at_state_seq_no must be >= checkpoint.at_state_seq_no",
                {
                    "at_state_seq_no": at_state_seq_no,
                    "checkpoint_seq_no": checkpoint.at_state_seq_no,
                },
            )

    validate_control_state_invariants(checkpoint.state)
    initial_digest = compute_state_digest(checkpoint.state)
    if initial_digest != checkpoint.state_digest:
        raise IllmError(
            ErrorCode.REPLAY_DIVERGED,
            "checkpoint state_digest does not match canonical checkpoint state",
            {
                "state_seq_no": checkpoint.at_state_seq_no,
                "step_id": checkpoint.step_id,
                "expected_digest": checkpoint.state_digest,
                "actual_digest": initial_digest,
            },
        )

    expected_by_seq = _index_expected_digests(expected_digests)
    if assert_digests and expected_by_seq is not None and checkpoint.at_state_seq_no in expected_by_seq:
        rec = expected_by_seq[checkpoint.at_state_seq_no]
        if rec.get("state_digest") != initial_digest:
            rec_state = rec.get("state")
            first_path = (
                compute_state_diff_path(rec_state, checkpoint.state.canonical_dict())
                if isinstance(rec_state, Mapping)
                else None
            )
            raise IllmError(
                ErrorCode.REPLAY_DIVERGED,
                "checkpoint state digest disagrees with state-digests record",
                {
                    "state_seq_no": checkpoint.at_state_seq_no,
                    "step_id": checkpoint.step_id,
                    "first_path": first_path,
                    "expected_digest": rec.get("state_digest"),
                    "actual_digest": initial_digest,
                },
            )

    state = checkpoint.state
    current_digest = initial_digest
    current_seq = checkpoint.at_state_seq_no
    expected_seq = checkpoint.at_state_seq_no + 1
    deltas_applied = 0

    if at_state_seq_no is None or current_seq < at_state_seq_no:
        for delta in deltas:
            if not isinstance(delta, StateDeltaV1):
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, "delta stream yielded non-StateDeltaV1 entry")
            if delta.state_seq_no < expected_seq:
                raise IllmError(
                    ErrorCode.CAPTURE_CORRUPT,
                    "duplicate or out-of-order state_seq_no in delta stream",
                    {
                        "anomaly": "duplicate_or_out_of_order",
                        "expected_state_seq_no": expected_seq,
                        "actual_state_seq_no": delta.state_seq_no,
                        "command_id": delta.command_id,
                    },
                )
            if delta.state_seq_no > expected_seq:
                raise IllmError(
                    ErrorCode.CAPTURE_CORRUPT,
                    "gap in state_seq_no in delta stream",
                    {
                        "anomaly": "gap",
                        "expected_state_seq_no": expected_seq,
                        "actual_state_seq_no": delta.state_seq_no,
                        "command_id": delta.command_id,
                    },
                )

            if current_digest != delta.expected_pre_digest:
                raise IllmError(
                    ErrorCode.REPLAY_DIVERGED,
                    "delta expected_pre_digest mismatch",
                    {
                        "state_seq_no": delta.state_seq_no,
                        "step_id": delta.step_id,
                        "phase": "pre_digest",
                        "expected_digest": delta.expected_pre_digest,
                        "actual_digest": current_digest,
                    },
                )

            next_state = apply_state_delta(state, delta)
            actual_post_digest = compute_state_digest(next_state)
            step_rec = expected_by_seq.get(delta.state_seq_no) if expected_by_seq is not None else None
            rec_state = step_rec.get("state") if isinstance(step_rec, Mapping) else None

            if actual_post_digest != delta.post_digest:
                first_path = (
                    compute_state_diff_path(rec_state, next_state.canonical_dict())
                    if isinstance(rec_state, Mapping)
                    else None
                )
                raise IllmError(
                    ErrorCode.REPLAY_DIVERGED,
                    "replayed post_digest diverged from delta post_digest",
                    {
                        "state_seq_no": delta.state_seq_no,
                        "step_id": delta.step_id,
                        "first_path": first_path,
                        "expected_digest": delta.post_digest,
                        "actual_digest": actual_post_digest,
                    },
                )

            if assert_digests and expected_by_seq is not None:
                if step_rec is None:
                    raise IllmError(
                        ErrorCode.CAPTURE_INCOMPLETE,
                        "missing state-digests record for delta state_seq_no",
                        {"state_seq_no": delta.state_seq_no, "step_id": delta.step_id},
                    )
                if step_rec.get("state_digest") != actual_post_digest:
                    first_path = (
                        compute_state_diff_path(rec_state, next_state.canonical_dict())
                        if isinstance(rec_state, Mapping)
                        else None
                    )
                    raise IllmError(
                        ErrorCode.REPLAY_DIVERGED,
                        "replayed state digest diverged from state-digests record",
                        {
                            "state_seq_no": delta.state_seq_no,
                            "step_id": delta.step_id,
                            "first_path": first_path,
                            "expected_digest": step_rec.get("state_digest"),
                            "actual_digest": actual_post_digest,
                        },
                    )

            state = next_state
            current_digest = actual_post_digest
            current_seq = delta.state_seq_no
            expected_seq += 1
            deltas_applied += 1

            if at_state_seq_no is not None and current_seq == at_state_seq_no:
                break

    if at_state_seq_no is not None and current_seq < at_state_seq_no:
        raise IllmError(
            ErrorCode.CAPTURE_INCOMPLETE,
            "delta stream ended before requested at_state_seq_no",
            {
                "requested_state_seq_no": at_state_seq_no,
                "last_state_seq_no": current_seq,
            },
        )

    return R1ReplayResult(
        mode="R1",
        start_state_seq_no=checkpoint.at_state_seq_no,
        final_state_seq_no=current_seq,
        step_id=state.step_id,
        deltas_applied=deltas_applied,
        asserted_digests=assert_digests,
        initial_state_digest=initial_digest,
        final_state_digest=current_digest,
        state=state,
    )


def _validate_r1_manifest(manifest: Mapping[str, Any]) -> None:
    if not isinstance(manifest, Mapping):
        raise IllmError(ErrorCode.CAPTURE_CORRUPT, "bundle manifest must be a mapping")
    if manifest.get("capture_bundle_version") != 1:
        raise IllmError(
            ErrorCode.UNSUPPORTED_SCHEMA,
            "unsupported capture_bundle_version for R1 replay",
            {"capture_bundle_version": manifest.get("capture_bundle_version")},
        )
    if manifest.get("state_schema_version") != STATE_SCHEMA_VERSION_V1:
        raise IllmError(
            ErrorCode.UNSUPPORTED_SCHEMA,
            "unsupported state_schema_version for R1 replay",
            {"state_schema_version": manifest.get("state_schema_version")},
        )
    if manifest.get("digest_schema_version") != DIGEST_SCHEMA_VERSION_V1:
        raise IllmError(
            ErrorCode.UNSUPPORTED_SCHEMA,
            "unsupported digest_schema_version for R1 replay",
            {"digest_schema_version": manifest.get("digest_schema_version")},
        )

    cap = manifest.get("replay_capability")
    finalized = manifest.get("finalized")
    replayable = manifest.get("replayable")
    truncated = manifest.get("truncated")
    reasons = manifest.get("non_replayable_reasons")
    crit_drops = manifest.get("critical_event_drop_count")

    if (
        cap != "R1"
        or finalized is not True
        or replayable is not True
        or truncated is True
        or reasons != []
        or type(crit_drops) is not int
        or crit_drops != 0
    ):
        raise IllmError(
            ErrorCode.CAPTURE_INCOMPLETE,
            "bundle does not support complete R1 state replay",
            {
                "replay_capability": cap,
                "finalized": finalized,
                "replayable": replayable,
                "truncated": truncated,
                "non_replayable_reasons": list(reasons) if isinstance(reasons, list) else reasons,
                "critical_event_drop_count": crit_drops,
            },
        )


def replay_engine_r1(
    bundle: R1BundleReaderProtocol,
    *,
    from_checkpoint_seq: int | None = None,
    at_state_seq_no: int | None = None,
    assert_digests: bool = True,
) -> R1ReplayResult:
    """Verify bundle R1 capability and replay control-plane state from checkpoint."""
    _validate_r1_manifest(bundle.manifest)
    if from_checkpoint_seq is not None and (type(from_checkpoint_seq) is not int or from_checkpoint_seq < 0):
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "from_checkpoint_seq must be a nonnegative integer")
    if at_state_seq_no is not None and (type(at_state_seq_no) is not int or at_state_seq_no < 0):
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "at_state_seq_no must be a nonnegative integer")
    if from_checkpoint_seq is not None and at_state_seq_no is not None and from_checkpoint_seq > at_state_seq_no:
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            "from_checkpoint_seq cannot exceed at_state_seq_no",
            {"from_checkpoint_seq": from_checkpoint_seq, "at_state_seq_no": at_state_seq_no},
        )

    checkpoint = bundle.load_checkpoint(from_checkpoint_seq)
    if at_state_seq_no is not None and checkpoint.at_state_seq_no > at_state_seq_no:
        raise IllmError(
            ErrorCode.INVALID_ARGUMENT,
            "loaded checkpoint exceeds target at_state_seq_no",
            {"checkpoint_seq_no": checkpoint.at_state_seq_no, "at_state_seq_no": at_state_seq_no},
        )

    result = replay_r1_stream(
        checkpoint,
        bundle.iter_deltas(start_seq_no=checkpoint.at_state_seq_no + 1),
        bundle.iter_digests() if assert_digests else None,
        at_state_seq_no=at_state_seq_no,
        assert_digests=assert_digests,
    )

    if at_state_seq_no is None:
        expected_final = bundle.manifest.get("final_state_digest")
        if isinstance(expected_final, str) and result.final_state_digest != expected_final:
            raise IllmError(
                ErrorCode.REPLAY_DIVERGED,
                "final replayed state digest disagrees with manifest final_state_digest",
                {
                    "state_seq_no": result.final_state_seq_no,
                    "step_id": result.step_id,
                    "expected_digest": expected_final,
                    "actual_digest": result.final_state_digest,
                },
            )
        delta_count = bundle.manifest.get("delta_count")
        if (
            checkpoint.at_state_seq_no == 0
            and type(delta_count) is int
            and result.deltas_applied != delta_count
        ):
            raise IllmError(
                ErrorCode.CAPTURE_INCOMPLETE,
                "replayed delta count disagrees with manifest delta_count",
                {"expected_delta_count": delta_count, "actual_delta_count": result.deltas_applied},
            )

    return result
