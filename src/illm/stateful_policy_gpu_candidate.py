"""Capture real B/C candidate evidence with a supplied policy decoder."""

from __future__ import annotations

import torch
from torch import Tensor

from illm.executor.fence import record_completion_fence
from illm.kv_cache import ContiguousKVStore, KVLayoutSpec
from illm.model.policy import PolicyDecoder, PolicyOpRecord
from illm.model.reference import canonical_op_names
from illm.policy_cpu_numerical_contract import tensor_id
from illm.policy_tensor_evidence import EvidenceError, TensorPackWriter
from illm.sampling import SamplingSpec, SamplingState, commit_sample, prepare_sample
from illm.stateful_policy_gpu_tensor import write_native_tensor
from illm.stateful_policy_kv_evidence import validate_policy_request_geometry


_ROLES = ("B", "C")
_KV_OPS = ("rope_k", "v_projection")
_ROUTE_OPS = ("routed_key", "routed_value")


def _state_record(state: SamplingState) -> dict[str, object]:
    return {"digest": state.digest, "value": state.to_dict()}


def _capture_step(
    decoder: PolicyDecoder,
    *,
    role: str,
    case_id: str,
    index: int,
    context: tuple[int, ...],
    device: torch.device,
    store: ContiguousKVStore | None,
    base_pack: TensorPackWriter,
    op_pack: TensorPackWriter,
    capture_ops: bool,
) -> tuple[dict[str, object], Tensor]:
    spec = decoder.spec
    before = store.valid_tokens if store is not None else 0
    query = context[before:]
    if store is not None and (
        store.committed_token_ids != context[:before] or (index > 0 and len(query) != 1)
    ):
        raise EvidenceError("candidate C KV prefix differs from its committed context")
    positions = tuple(range(before, len(context)))
    capture_kv = index < 2
    kv_names = {f"layer.{layer}.{op}" for layer in range(spec.num_layers) for op in _KV_OPS} if capture_kv else set()
    names = kv_names
    if capture_ops:
        names = set(canonical_op_names(spec))
        names.update(f"layer.{layer}.{op}" for layer in range(spec.num_layers) for op in _ROUTE_OPS)
    pending = {(name, position) for name in names for position in positions}

    def write(pack: TensorPackWriter, name: str, position: int | None, value: Tensor) -> None:
        if value.device != device:
            raise EvidenceError(f"candidate tensor device differs: {name}")
        write_native_tensor(pack, tensor_id(role, case_id, index, name, position), value, spec.runtime_dtype)

    def observe(record: PolicyOpRecord, value: Tensor) -> None:
        if record.name not in names:
            return
        identity = (record.name, record.position)
        if (
            identity not in pending
            or record.shape != tuple(value.shape)
            or record.dtype != str(value.dtype)
            or record.device != str(value.device)
        ):
            raise EvidenceError(f"invalid or repeated candidate observation: {identity}")
        pending.remove(identity)
        if record.name in kv_names:
            write(base_pack, record.name, record.position, value)
        elif record.name != "logits":
            write(op_pack, record.name, record.position, value)

    inputs = torch.tensor([query], dtype=torch.int64, device=device)
    op_hook = observe if capture_kv else None
    route_hook = observe if capture_ops else None
    lease = store.begin_append(query) if store is not None else None
    after = 0
    fence_complete: bool | None = None
    try:
        if lease is None:
            logits = decoder.forward(inputs, op_hook=op_hook, route_hook=route_hook)
        else:
            if capture_kv and before:
                for layer in range(spec.num_layers):
                    key, value = lease.prefix(layer)
                    write(base_pack, f"prefix.layer.{layer}.key", None, key)
                    write(base_pack, f"prefix.layer.{layer}.value", None, value)
            logits = decoder.forward_incremental(inputs, lease, op_hook=op_hook, route_hook=route_hook)
        if pending:
            raise EvidenceError(f"missing candidate observation: {min(pending)}")
        if tuple(logits.shape) != (1, len(query), spec.vocab_size):
            raise EvidenceError("candidate full logits shape differs from query geometry")
        write(base_pack, "full_logits", None, logits)
        if lease is not None:
            fence = record_completion_fence(device)
            fence.wait()
            after = lease.commit(fence)
            fence_complete = True
    except BaseException:
        if lease is not None and lease.state == "staged":
            cleanup_fence = record_completion_fence(device)
            try:
                cleanup_fence.wait()
            finally:
                if cleanup_fence.is_complete() is True:
                    lease.abort(cleanup_fence)
        raise
    return {
        "step_index": index,
        "context_token_ids": list(context),
        "query_positions": list(positions),
        "query_tokens": len(query),
        "kv_before": before,
        "kv_after": after,
        "fence_complete": fence_complete,
        "policy_digest": decoder.policy.digest,
        "kv_captured": capture_kv,
    }, logits


def capture_candidate_case(
    decoder: PolicyDecoder,
    *,
    case_id: str,
    input_token_ids: tuple[int, ...],
    max_new_tokens: int,
    base_pack: TensorPackWriter,
    op_pack: TensorPackWriter,
    forced_output_token_ids: tuple[int, ...] | None = None,
) -> dict[str, object]:
    """Record independent B/C histories or fresh B/C tapes on a supplied history.

    The caller owns the writers. For a forced archive, both writer arguments
    may be the same writer because base and operation records have distinct IDs.
    """
    spec = decoder.spec
    capacity = min(512, spec.max_position_embeddings)
    validate_policy_request_geometry(
        spec, case_id=case_id, input_token_ids=input_token_ids, max_new_tokens=max_new_tokens,
        capacity_tokens=capacity,
    )
    if spec.runtime_dtype not in ("bf16", "fp16") or max_new_tokens > 8:
        raise EvidenceError("candidate capture requires a native profile and at most eight output tokens")
    eos = spec.eos_token_id
    forced = forced_output_token_ids
    if forced is not None and (
        type(forced) is not tuple
        or not 1 <= len(forced) <= max_new_tokens
        or any(type(token) is not int or not 0 <= token < spec.vocab_size for token in forced)
        or eos in forced[:-1]
        or (len(forced) < max_new_tokens and forced[-1] != eos)
    ):
        raise EvidenceError("forced output IDs must describe a complete bounded generation")

    sampling = SamplingSpec(actual_seed=7)
    states = {role: SamplingState.for_request(case_id, sampling) for role in _ROLES} if forced is None else {}
    outputs: dict[str, list[int]] = {role: [] for role in _ROLES}
    steps: dict[str, list[dict[str, object]]] = {role: [] for role in _ROLES}
    device = decoder.reference.canonical_weight("model.embed_tokens.weight").device
    store = ContiguousKVStore(KVLayoutSpec.for_model(spec, device=str(device), capacity=capacity))
    try:
        for index in range(len(forced) if forced is not None else max_new_tokens):
            active = tuple(role for role in _ROLES if not outputs[role] or outputs[role][-1] != eos)
            if not active:
                break
            # The per-op verifier joins B/C only while their captured histories align.
            capture_ops = index == 0 or (index == 1 and len(active) == 2 and outputs["B"] == outputs["C"])
            for role in active:
                context = input_token_ids + tuple(outputs[role])
                step, logits = _capture_step(
                    decoder, role=role, case_id=case_id, index=index, context=context, device=device,
                    store=store if role == "C" else None, base_pack=base_pack, op_pack=op_pack,
                    capture_ops=capture_ops,
                )
                if forced is None:
                    state = states[role]
                    values = tuple(logits[0, -1].detach().cpu().tolist())
                    decision = prepare_sample(values, sampling, state)
                    token = decision.token_id
                    states[role] = commit_sample(state, decision, spec=sampling, logits=values)
                    step.update(output_token_id=token, state_before=_state_record(state),
                                state_after=_state_record(states[role]))
                else:
                    token = forced[index]
                outputs[role].append(token)
                steps[role].append(step)
    finally:
        if store.active_leases == 0:
            store.close()
    if forced is not None:
        return {role: steps[role] for role in _ROLES}
    return {
        role: {
            "steps": steps[role],
            "output_token_ids": outputs[role],
            "finish_reason": "EOS" if outputs[role][-1] == eos else "MAX_NEW_TOKENS",
        }
        for role in _ROLES
    }
