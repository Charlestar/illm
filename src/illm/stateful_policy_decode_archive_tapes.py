"""Bind normalized decode tapes to semantic records in checked tensor packs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import partial
import re
from typing import cast

from illm.model.spec import SupportedModelSpec
from illm.policy_cpu_numerical_contract import tensor_id
from illm.policy_tensor_evidence import EvidenceError, EvidenceTensor, TensorPack
from illm.stateful_policy_decode_evidence import DecodePathEvidence, DecodeStepEvidence, NativeOracleLogitsStep
from illm.stateful_policy_kv_evidence import KVLayerEvidence, KVStepEvidence
from illm.stateful_policy_op_evidence import TeacherForcedStep


_MAX_STEPS = 8
_MAX_CONTEXT = 512
_CASE_ID = re.compile(r"[a-z0-9][a-z0-9._-]{0,127}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_PATH_FIELDS = frozenset({"steps", "output_token_ids", "finish_reason"})
_ORACLE_STEP_FIELDS = frozenset({"step_index", "context_token_ids", "query_positions"})
_DECODE_STEP_FIELDS = _ORACLE_STEP_FIELDS | {
    "query_tokens", "kv_before", "kv_after", "fence_complete", "policy_digest", "output_token_id",
    "state_before", "state_after", "kv_captured",
}
_FORCED_STEP_FIELDS = _DECODE_STEP_FIELDS - {"output_token_id", "state_before", "state_after"}
_STATE_FIELDS = frozenset({
    "request_id", "sampling_spec_digest", "next_output_position", "rng_draws_consumed", "committed_draw_addresses",
})
_ADDRESS_FIELDS = frozenset({"absolute_output_pos", "draw_kind", "draw_index"})


def _object(value: object, fields: frozenset[str], label: str) -> dict[str, object]:
    if type(value) is not dict or value.keys() != fields:
        raise EvidenceError(f"{label} fields differ from the closed archive schema")
    return cast(dict[str, object], value)


def _list(value: object, maximum: int, label: str, *, minimum: int = 1) -> list[object]:
    if type(value) is not list or not minimum <= len(value) <= maximum:
        raise EvidenceError(f"{label} is outside the archive length limit")
    return cast(list[object], value)


def _integer(value: object, maximum: int, label: str, *, minimum: int = 0) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise EvidenceError(f"{label} is outside the archive integer range")
    return value


def _digest(value: object, label: str) -> str:
    if type(value) is not str or _SHA256.fullmatch(value) is None:
        raise EvidenceError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _check_case_id(value: object) -> None:
    if type(value) is not str or _CASE_ID.fullmatch(value) is None:
        raise EvidenceError("invalid decode archive case ID")


def _state(value: object) -> dict[str, object]:
    envelope = _object(value, frozenset({"digest", "value"}), "sampling state envelope")
    state = _object(envelope["value"], _STATE_FIELDS, "sampling state")
    request_id = state["request_id"]
    _check_case_id(request_id)
    addresses = _list(state["committed_draw_addresses"], _MAX_STEPS, "committed draw addresses", minimum=0)
    checked_addresses = []
    for address in addresses:
        entry = _object(address, _ADDRESS_FIELDS, "committed draw address")
        checked_addresses.append({
            "absolute_output_pos": _integer(entry["absolute_output_pos"], _MAX_STEPS - 1, "draw output position"),
            "draw_kind": _integer(entry["draw_kind"], 2**32 - 1, "draw kind"),
            "draw_index": _integer(entry["draw_index"], 2**32 - 1, "draw index"),
        })
    return {
        "digest": _digest(envelope["digest"], "sampling state digest"),
        "value": {
            "request_id": request_id,
            "sampling_spec_digest": _digest(state["sampling_spec_digest"], "sampling spec digest"),
            "next_output_position": _integer(state["next_output_position"], _MAX_STEPS, "next output position"),
            "rng_draws_consumed": _integer(state["rng_draws_consumed"], _MAX_STEPS, "committed draw count"),
            "committed_draw_addresses": checked_addresses,
        },
    }


class DecodeArchiveTapes:
    """Normalize trusted archive metadata and close the two tensor inventories."""

    def __init__(self, spec: SupportedModelSpec, candidate: TensorPack, native: TensorPack) -> None:
        if candidate is native:
            raise EvidenceError("candidate and native tensor packs must be separate")
        self._spec = spec
        self._candidate = candidate
        self._native = native
        self._candidate_ids: set[str] = set()
        self._native_ids: set[str] = set()
        self._max_context = min(_MAX_CONTEXT, spec.max_position_embeddings)

    def _token_ids(self, value: object, maximum: int, label: str) -> tuple[int, ...]:
        return tuple(_integer(token, self._spec.vocab_size - 1, label) for token in _list(value, maximum, label))

    def _step_inputs(self, step: dict[str, object], index: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
        if _integer(step["step_index"], _MAX_STEPS - 1, "step index") != index:
            raise EvidenceError("decode archive steps must be in order")
        context = self._token_ids(step["context_token_ids"], self._max_context, "context token IDs")
        positions = tuple(
            _integer(position, len(context) - 1, "query position")
            for position in _list(step["query_positions"], len(context), "query positions")
        )
        return context, positions

    def _loader(
        self, pack: TensorPack, claimed: set[str], identifier: str, shape: tuple[int, ...],
    ) -> Callable[[], EvidenceTensor]:
        record = pack.records.get(identifier)
        if record is None:
            raise EvidenceError(f"decode archive tensor is missing: {identifier}")
        if identifier in claimed:
            raise EvidenceError(f"decode archive tensor ID is reused: {identifier}")
        if record["shape"] != shape or record["dtype"] != self._spec.runtime_dtype:
            raise EvidenceError(f"decode archive tensor shape or storage dtype differs: {identifier}")
        claimed.add(identifier)
        return partial(pack.tensor, identifier)

    def _layers(self, case_id: str, role: str, step: KVStepEvidence, claimed: set[str]) -> tuple[KVLayerEvidence, ...]:
        spec = self._spec

        def operand(op: str, position: int | None, width: int) -> EvidenceTensor:
            identifier = tensor_id(role, case_id, step.step_index, op, position)
            shape = (1, spec.num_kv_heads, width, spec.head_dim)
            return self._loader(self._candidate, claimed, identifier, shape)()

        layers = []
        for layer in range(spec.num_layers):
            keys = tuple(operand(f"layer.{layer}.rope_k", position, 1) for position in step.query_positions)
            values = tuple(operand(f"layer.{layer}.v_projection", position, 1) for position in step.query_positions)
            key_prefix = value_prefix = None
            if role == "C" and step.step_index > 0:
                key_prefix = operand(f"prefix.layer.{layer}.key", None, step.kv_before)
                value_prefix = operand(f"prefix.layer.{layer}.value", None, step.kv_before)
            layers.append(KVLayerEvidence(layer, keys, values, key_prefix, value_prefix))
        return tuple(layers)

    @staticmethod
    def _commit_ids(existing: set[str], claimed: set[str]) -> None:
        if not existing.isdisjoint(claimed):
            raise EvidenceError("decode archive tensor IDs are referenced by multiple tapes")
        existing.update(claimed)

    def _geometry(self, raw: dict[str, object], index: int, role: str, output: int) -> tuple[KVStepEvidence, bool]:
        context, positions = self._step_inputs(raw, index)
        query = _integer(raw["query_tokens"], len(context), "query token count", minimum=1)
        fence, captured = raw["fence_complete"], raw["kv_captured"]
        if (fence is not None and type(fence) is not bool) or type(captured) is not bool:
            raise EvidenceError("decode archive fence or KV capture flag has an invalid type")
        if captured and role == "A":
            raise EvidenceError("A cannot supply candidate KV capture layers")
        step = KVStepEvidence(
            step_index=index, context_token_ids=context, output_token_id=output,
            query_tokens=query, kv_before=_integer(raw["kv_before"], len(context), "KV prefix length"),
            kv_after=_integer(raw["kv_after"], len(context), "KV committed length"),
            fence_complete=fence, policy_digest=_digest(raw["policy_digest"], "policy digest"),
            query_positions=positions,
        )
        return step, captured

    def decode_path(self, case_id: str, role: str, value: object) -> DecodePathEvidence:
        """Read one A, B or C tape, without decoding its full logits yet."""
        _check_case_id(case_id)
        if type(role) is not str or role not in ("A", "B", "C"):
            raise EvidenceError("decode archive path role must be A, B or C")
        path = _object(value, _PATH_FIELDS, "decode path")
        outputs = self._token_ids(path["output_token_ids"], _MAX_STEPS, "output token IDs")
        finish = path["finish_reason"]
        if type(finish) is not str or finish not in ("EOS", "MAX_NEW_TOKENS"):
            raise EvidenceError("decode archive finish reason is invalid")
        pack, existing, op = ((self._native, self._native_ids, "logits") if role == "A"
                              else (self._candidate, self._candidate_ids, "full_logits"))
        claimed: set[str] = set()
        steps = []
        for index, value in enumerate(_list(path["steps"], _MAX_STEPS, "decode steps")):
            raw = _object(value, _DECODE_STEP_FIELDS, "decode step")
            output = _integer(raw["output_token_id"], self._spec.vocab_size - 1, "output token ID")
            step, captured = self._geometry(raw, index, role, output)
            before, after = _state(raw["state_before"]), _state(raw["state_after"])
            logits = self._loader(pack, claimed, tensor_id(role, case_id, index, op, None),
                                  (1, step.query_tokens, self._spec.vocab_size))
            if captured:
                step = replace(step, layers=self._layers(case_id, role, step, claimed))
            steps.append(DecodeStepEvidence(step, logits, before, after))
        self._commit_ids(existing, claimed)
        return DecodePathEvidence(tuple(steps), outputs, finish)

    def forced_steps(self, case_id: str, role: str, value: object, a_outputs: tuple[int, ...]) -> tuple[TeacherForcedStep, ...]:
        """Bind B/C to a separate forced tape, using only A's verified outputs as controls."""
        _check_case_id(case_id)
        if role not in ("B", "C"):
            raise EvidenceError("teacher-forced decode archive role must be B or C")
        rows = _list(value, _MAX_STEPS, "teacher-forced steps")
        if len(rows) != len(a_outputs):
            raise EvidenceError("teacher-forced steps must cover the complete A history")
        claimed: set[str] = set()
        steps = []
        for index, (item, output) in enumerate(zip(rows, a_outputs, strict=True)):
            raw = _object(item, _FORCED_STEP_FIELDS, "teacher-forced step")
            step, captured = self._geometry(raw, index, role, output)
            if captured is not (index < 2):
                raise EvidenceError("teacher-forced KV capture is required exactly at prefill and first decode")
            logits = self._loader(self._candidate, claimed, tensor_id(role, case_id, index, "full_logits", None),
                                  (1, step.query_tokens, self._spec.vocab_size))
            if captured:
                step = replace(step, layers=self._layers(case_id, role, step, claimed))
            steps.append(TeacherForcedStep(step, logits))
        self._commit_ids(self._candidate_ids, claimed)
        return tuple(steps)

    def forced_operation(
        self, role: str, case_id: str, step: int, op: str, position: int | None, shape: tuple[int, ...],
    ) -> EvidenceTensor:
        """Claim one additional operator record from the same forced archive."""
        if role not in ("A", "B", "C"):
            raise EvidenceError("invalid teacher-forced operation role")
        pack, claimed = (self._native, self._native_ids) if role == "A" else (self._candidate, self._candidate_ids)
        return self._loader(pack, claimed, tensor_id(role, case_id, step, op, position), shape)()

    def native_steps(self, case_id: str, value: object) -> tuple[NativeOracleLogitsStep, ...]:
        """Bind distinct ordinary and adapter tensor IDs to the D-native tape."""
        _check_case_id(case_id)
        claimed: set[str] = set()
        steps = []
        for index, item in enumerate(_list(value, _MAX_STEPS, "D-native steps")):
            step = _object(item, _ORACLE_STEP_FIELDS, "D-native step")
            context, positions = self._step_inputs(step, index)
            if positions != tuple(range(len(context))):
                raise EvidenceError("D-native query positions must cover the complete absolute input")
            shape = (1, len(context), self._spec.vocab_size)
            ordinary = self._loader(self._native, claimed, tensor_id("D-native", case_id, index, "ordinary_logits", None), shape)
            adapter = self._loader(self._native, claimed, tensor_id("D-native", case_id, index, "logits", None), shape)
            steps.append(NativeOracleLogitsStep(index, context, positions, ordinary, adapter))
        self._commit_ids(self._native_ids, claimed)
        return tuple(steps)

    def require_complete_inventory(self) -> None:
        """Refuse packs containing records outside the bound tape inventory."""
        if self._candidate_ids != set(self._candidate.records) or self._native_ids != set(self._native.records):
            raise EvidenceError("decode archive tensor inventory contains unreferenced or foreign IDs")
