"""Inspectable Qwen2 prefill/decode path backed by contiguous K/V."""

from __future__ import annotations

from typing import Protocol, Sequence

import torch
from torch import Tensor
from torch.nn import functional as F

from illm.kv_cache import KVLayoutSpec, KVWriteLease, PagedKVLayoutSpec, PagedWriteLease
from illm.model.paged_attention import (
    AttentionPlanV1,
    AttentionPlanV2,
    compute_paged_gqa_context,
    compute_paged_gqa_scores,
    gather_paged_kv,
)
from illm.model.reference import OpHook, OpRecord, ReferenceDecoder, _validate_execution_mode
from illm.model.spec import ModelError


class PagedMixedSubgraphProtocol(Protocol):
    """Pure-tensor compiled subgraph contract executed by M7b compile_only."""

    def embed_fn(self, input_ids: Tensor, valid_mask_3d: Tensor, embed_weight: Tensor) -> Tensor: ...

    def qkv_rope_fn(
        self,
        hidden: Tensor,
        positions: Tensor,
        norm_w: Tensor,
        q_w: Tensor,
        q_b: Tensor,
        k_w: Tensor,
        k_b: Tensor,
        v_w: Tensor,
        v_b: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]: ...

    def post_attn_mlp_fn(
        self,
        hidden: Tensor,
        context: Tensor,
        valid_mask_3d: Tensor,
        o_w: Tensor,
        post_norm_w: Tensor,
        gate_w: Tensor,
        up_w: Tensor,
        down_w: Tensor,
    ) -> Tensor: ...

    def lm_head_fn(self, hidden: Tensor, final_norm_w: Tensor, lm_head_w: Tensor) -> Tensor: ...


class IncrementalDecoder:
    """Reuse one V0.1 reference decoder's immutable weights with explicit K/V.

    The first call is an unchunked prefill.  Every later call is exactly one
    decode query token; the executor enforces that sequencing contract.
    """

    def __init__(self, reference: ReferenceDecoder, layout: KVLayoutSpec | PagedKVLayoutSpec) -> None:
        if layout.model_spec_id != reference.spec.spec_id:
            raise ModelError("INVALID_MODEL_CONFIG", "KV layout is bound to a different model spec")
        if (
            layout.dtype != reference.spec.runtime_dtype
            or layout.num_layers != reference.spec.num_layers
            or layout.num_kv_heads != reference.spec.num_kv_heads
            or layout.head_dim != reference.spec.head_dim
        ):
            raise ModelError("INVALID_MODEL_CONFIG", "KV layout dimensions or dtype differ from model spec")
        embedding = reference.canonical_weight("model.embed_tokens.weight")
        if str(embedding.device) != layout.device:
            raise ModelError("INVALID_ARGUMENT", "KV layout and reference model device differ")
        self.reference = reference
        self.layout = layout

    def _max_capacity(self) -> int:
        if isinstance(self.layout, KVLayoutSpec):
            return min(self.layout.capacity_tokens, self.reference.spec.max_position_embeddings)
        return min(self.layout.num_pages * self.layout.page_size_tokens, self.reference.spec.max_position_embeddings)

    @torch.inference_mode()
    def forward(self, input_ids: Tensor, lease: KVWriteLease, *, op_hook: OpHook | None = None) -> Tensor:
        if not isinstance(self.layout, KVLayoutSpec):
            raise ModelError("INVALID_ARGUMENT", "contiguous forward requires KVLayoutSpec")
        reference = self.reference
        spec = reference.spec
        embedding = reference.canonical_weight("model.embed_tokens.weight")
        _validate_execution_mode(embedding.device.type)
        if input_ids.dtype != torch.int64 or input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ModelError("INVALID_ARGUMENT", "incremental input_ids must be int64 [1,Q]")
        query_tokens = input_ids.shape[1]
        if query_tokens != lease.count or query_tokens < 1:
            raise ModelError("INVALID_ARGUMENT", "incremental query length differs from KV append lease")
        if input_ids.device != embedding.device:
            raise ModelError("INVALID_ARGUMENT", "input IDs and model must be on the same device")
        if bool(((input_ids < 0) | (input_ids >= spec.vocab_size)).any().item()):
            raise ModelError("INVALID_ARGUMENT", "input token is outside vocabulary")
        if lease.end > self.layout.capacity_tokens or lease.end > spec.max_position_embeddings:
            raise ModelError("RESOURCE_EXHAUSTED", "incremental positions exceed configured capacity")
        positions = torch.arange(lease.start, lease.end, device=embedding.device, dtype=torch.int64).unsqueeze(0)
        hidden = reference._record("embedding", F.embedding(input_ids, embedding), None, op_hook)
        groups = spec.num_attention_heads // spec.num_kv_heads
        head_dim = spec.head_dim
        query_positions = torch.arange(lease.start, lease.end, device=hidden.device, dtype=torch.int64)
        key_positions = torch.arange(lease.end, device=hidden.device, dtype=torch.int64)
        blocked = key_positions.unsqueeze(0) > query_positions.unsqueeze(1)
        causal_mask = torch.zeros((query_tokens, lease.end), device=hidden.device, dtype=hidden.dtype)
        causal_mask.masked_fill_(blocked, torch.finfo(hidden.dtype).min)

        for layer in range(spec.num_layers):
            prefix = f"model.layers.{layer}"
            op = f"layer.{layer}"
            residual = hidden
            norm = reference._record(
                f"{op}.input_norm",
                reference._norm(hidden, prefix + ".input_layernorm.weight"),
                layer,
                op_hook,
            )
            query = reference._linear(norm, prefix + ".self_attn.q_proj", bias=True).view(
                1, query_tokens, spec.num_attention_heads, head_dim
            ).transpose(1, 2)
            key = reference._linear(norm, prefix + ".self_attn.k_proj", bias=True).view(
                1, query_tokens, spec.num_kv_heads, head_dim
            ).transpose(1, 2)
            value = reference._linear(norm, prefix + ".self_attn.v_proj", bias=True).view(
                1, query_tokens, spec.num_kv_heads, head_dim
            ).transpose(1, 2)
            reference._record(f"{op}.q_projection", query, layer, op_hook)
            reference._record(f"{op}.k_projection", key, layer, op_hook)
            reference._record(f"{op}.v_projection", value, layer, op_hook)
            query, key = reference._rope(query, key, positions)
            reference._record(f"{op}.rope_q", query, layer, op_hook)
            reference._record(f"{op}.rope_k", key, layer, op_hook)
            previous_key, previous_value = lease.prefix(layer)
            lease.stage_layer(layer, key, value)
            all_key = torch.cat((previous_key, key), dim=2) if lease.start else key
            all_value = torch.cat((previous_value, value), dim=2) if lease.start else value
            repeated_key = all_key.repeat_interleave(groups, dim=1)
            repeated_value = all_value.repeat_interleave(groups, dim=1)
            scores = reference._matmul(query, repeated_key.transpose(-2, -1)) * (head_dim ** -0.5)
            scores = reference._record(
                f"{op}.attention_scores",
                scores + causal_mask[None, None, :, :],
                layer,
                op_hook,
            )
            probabilities = reference._record(
                f"{op}.attention_probabilities",
                F.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype),
                layer,
                op_hook,
            )
            context = reference._record(
                f"{op}.attention_context", reference._matmul(probabilities, repeated_value), layer, op_hook
            )
            attention = reference._record(
                f"{op}.attention_output",
                reference._linear(
                    context.transpose(1, 2).contiguous().view(1, query_tokens, -1),
                    prefix + ".self_attn.o_proj",
                ),
                layer,
                op_hook,
            )
            hidden = reference._record(f"{op}.attention_residual", residual + attention, layer, op_hook)
            residual = hidden
            norm = reference._record(
                f"{op}.post_attention_norm",
                reference._norm(hidden, prefix + ".post_attention_layernorm.weight"),
                layer,
                op_hook,
            )
            gate = reference._record(
                f"{op}.mlp_gate", reference._linear(norm, prefix + ".mlp.gate_proj"), layer, op_hook
            )
            up = reference._record(
                f"{op}.mlp_up", reference._linear(norm, prefix + ".mlp.up_proj"), layer, op_hook
            )
            activated = reference._record(f"{op}.mlp_silu", reference._silu(gate), layer, op_hook)
            product = reference._record(f"{op}.mlp_product", activated * up, layer, op_hook)
            mlp = reference._record(
                f"{op}.mlp_output", reference._linear(product, prefix + ".mlp.down_proj"), layer, op_hook
            )
            hidden = reference._record(f"{op}.mlp_residual", residual + mlp, layer, op_hook)
        hidden = reference._record("final_norm", reference._norm(hidden, "model.norm.weight"), None, op_hook)
        logits = reference._linear(hidden, "lm_head")
        return reference._record("logits", logits, None, op_hook)

    @staticmethod
    def _record_batch_scores(
        name: str,
        scores: Tensor,
        attention_mask: Tensor,
        layer: int,
        op_hook: OpHook | None,
    ) -> Tensor:
        unmasked = attention_mask == 0
        finite = torch.isfinite(scores)
        non_pos_inf = ~torch.isnan(scores) & ~(torch.isposinf(scores))
        valid = torch.where(unmasked, finite, non_pos_inf)
        if not bool(valid.all().item()):
            raise ModelError("NUMERICAL_ERROR", "batched attention scores produced invalid non-finite values", field=name)
        if op_hook is not None:
            op_hook(OpRecord(name, tuple(scores.shape), str(scores.dtype), layer, str(scores.device)), scores.detach())
        return scores

    @torch.inference_mode()
    def forward_batch(
        self,
        input_ids: Tensor,
        position_ids: Tensor,
        attention_mask: Tensor,
        leases: Sequence[KVWriteLease],
        *,
        op_hook: OpHook | None = None,
    ) -> Tensor:
        """Execute one homogeneous decode ([B, 1]) or full-prefill ([B, max_Q]) batch."""

        if not isinstance(self.layout, KVLayoutSpec):
            raise ModelError("INVALID_ARGUMENT", "contiguous forward_batch requires KVLayoutSpec")
        reference = self.reference
        spec = reference.spec
        embedding = reference.canonical_weight("model.embed_tokens.weight")
        _validate_execution_mode(embedding.device.type)
        if not leases:
            raise ModelError("INVALID_ARGUMENT", "forward_batch requires at least one KVWriteLease")
        if input_ids.dtype != torch.int64 or input_ids.ndim != 2 or input_ids.shape[0] != len(leases):
            raise ModelError("INVALID_ARGUMENT", "batched input_ids must be int64 [B,Q] matching leases")
        batch_size, query_width = int(input_ids.shape[0]), int(input_ids.shape[1])
        if batch_size < 1 or query_width < 1:
            raise ModelError("INVALID_ARGUMENT", "batched input_ids dimensions must be positive")
        if input_ids.device != embedding.device:
            raise ModelError("INVALID_ARGUMENT", "batched input_ids and model must be on the same device")
        if bool(((input_ids < 0) | (input_ids >= spec.vocab_size)).any().item()):
            raise ModelError("INVALID_ARGUMENT", "batched input token is outside vocabulary")
        if (
            position_ids.dtype != torch.int64
            or tuple(position_ids.shape) != (batch_size, query_width)
            or position_ids.device != embedding.device
        ):
            raise ModelError("INVALID_ARGUMENT", "batched position_ids must be int64 [B,Q] on model device")
        max_capacity = min(self.layout.capacity_tokens, spec.max_position_embeddings)
        if bool(((position_ids < 0) | (position_ids >= max_capacity)).any().item()):
            raise ModelError("RESOURCE_EXHAUSTED", "batched positions exceed configured capacity")

        is_prefill = all(lease.start == 0 for lease in leases)
        is_decode = query_width == 1 and all(lease.start >= 1 and lease.count == 1 for lease in leases)
        if not is_prefill and not is_decode:
            raise ModelError("INVALID_ARGUMENT", "forward_batch requires homogeneous decode or full-prefill leases")
        if is_prefill:
            if max(lease.count for lease in leases) != query_width:
                raise ModelError("INVALID_ARGUMENT", "batched prefill width must equal max prompt length")
            expected_mask_shape = (batch_size, 1, query_width, query_width)
        else:
            max_kv_len = max(lease.end for lease in leases)
            expected_mask_shape = (batch_size, 1, 1, max_kv_len)
        if any(lease.end > max_capacity for lease in leases):
            raise ModelError("RESOURCE_EXHAUSTED", "batched KV range exceeds configured capacity")
        if (
            attention_mask.device != embedding.device
            or attention_mask.dtype != embedding.dtype
            or tuple(attention_mask.shape) != expected_mask_shape
        ):
            raise ModelError("INVALID_ARGUMENT", "batched attention_mask shape, dtype, or device is invalid")

        hidden = reference._record("embedding", F.embedding(input_ids, embedding), None, op_hook)
        groups = spec.num_attention_heads // spec.num_kv_heads
        head_dim = spec.head_dim

        for layer in range(spec.num_layers):
            prefix = f"model.layers.{layer}"
            op = f"layer.{layer}"
            residual = hidden
            norm = reference._record(
                f"{op}.input_norm",
                reference._norm(hidden, prefix + ".input_layernorm.weight"),
                layer,
                op_hook,
            )
            query = reference._linear(norm, prefix + ".self_attn.q_proj", bias=True).view(
                batch_size, query_width, spec.num_attention_heads, head_dim
            ).transpose(1, 2)
            key = reference._linear(norm, prefix + ".self_attn.k_proj", bias=True).view(
                batch_size, query_width, spec.num_kv_heads, head_dim
            ).transpose(1, 2)
            value = reference._linear(norm, prefix + ".self_attn.v_proj", bias=True).view(
                batch_size, query_width, spec.num_kv_heads, head_dim
            ).transpose(1, 2)
            reference._record(f"{op}.q_projection", query, layer, op_hook)
            reference._record(f"{op}.k_projection", key, layer, op_hook)
            reference._record(f"{op}.v_projection", value, layer, op_hook)
            query, key = reference._rope(query, key, position_ids)
            reference._record(f"{op}.rope_q", query, layer, op_hook)
            reference._record(f"{op}.rope_k", key, layer, op_hook)

            if is_prefill:
                for row, lease in enumerate(leases):
                    q_len = lease.count
                    lease.stage_layer(
                        layer,
                        key[row:row + 1, :, :q_len, :],
                        value[row:row + 1, :, :q_len, :],
                    )
                all_key = key
                all_value = value
            else:
                max_kv_len = expected_mask_shape[-1]
                all_key = torch.zeros(
                    (batch_size, spec.num_kv_heads, max_kv_len, head_dim),
                    dtype=key.dtype,
                    device=key.device,
                )
                all_value = torch.zeros_like(all_key)
                for row, lease in enumerate(leases):
                    prev_k, prev_v = lease.prefix(layer)
                    row_k = key[row:row + 1]
                    row_v = value[row:row + 1]
                    lease.stage_layer(layer, row_k, row_v)
                    all_key[row, :, :lease.start, :].copy_(prev_k[0])
                    all_value[row, :, :lease.start, :].copy_(prev_v[0])
                    all_key[row, :, lease.start:lease.end, :].copy_(row_k[0])
                    all_value[row, :, lease.start:lease.end, :].copy_(row_v[0])

            repeated_key = all_key.repeat_interleave(groups, dim=1)
            repeated_value = all_value.repeat_interleave(groups, dim=1)
            scores = (query @ repeated_key.transpose(-2, -1)) * (head_dim ** -0.5)
            scores = self._record_batch_scores(
                f"{op}.attention_scores",
                scores + attention_mask,
                attention_mask,
                layer,
                op_hook,
            )
            probabilities = reference._record(
                f"{op}.attention_probabilities",
                F.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype),
                layer,
                op_hook,
            )
            context = reference._record(
                f"{op}.attention_context",
                probabilities @ repeated_value,
                layer,
                op_hook,
            )
            attention = reference._record(
                f"{op}.attention_output",
                reference._linear(
                    context.transpose(1, 2).contiguous().view(batch_size, query_width, -1),
                    prefix + ".self_attn.o_proj",
                ),
                layer,
                op_hook,
            )
            hidden = reference._record(f"{op}.attention_residual", residual + attention, layer, op_hook)
            residual = hidden
            norm = reference._record(
                f"{op}.post_attention_norm",
                reference._norm(hidden, prefix + ".post_attention_layernorm.weight"),
                layer,
                op_hook,
            )
            gate = reference._record(
                f"{op}.mlp_gate",
                reference._linear(norm, prefix + ".mlp.gate_proj"),
                layer,
                op_hook,
            )
            up = reference._record(
                f"{op}.mlp_up",
                reference._linear(norm, prefix + ".mlp.up_proj"),
                layer,
                op_hook,
            )
            activated = reference._record(f"{op}.mlp_silu", reference._silu(gate), layer, op_hook)
            product = reference._record(f"{op}.mlp_product", activated * up, layer, op_hook)
            mlp = reference._record(
                f"{op}.mlp_output",
                reference._linear(product, prefix + ".mlp.down_proj"),
                layer,
                op_hook,
            )
            hidden = reference._record(f"{op}.mlp_residual", residual + mlp, layer, op_hook)

        hidden = reference._record("final_norm", reference._norm(hidden, "model.norm.weight"), None, op_hook)
        logits = reference._linear(hidden, "lm_head")
        return reference._record("logits", logits, None, op_hook)

    @torch.inference_mode()
    def forward_paged(
        self,
        input_ids: Tensor,
        lease: PagedWriteLease,
        plan: AttentionPlanV1,
        *,
        op_hook: OpHook | None = None,
    ) -> Tensor:
        """Execute one single-request prefill or decode step over PagedKVStore."""

        if not isinstance(self.layout, PagedKVLayoutSpec):
            raise ModelError("INVALID_ARGUMENT", "forward_paged requires PagedKVLayoutSpec")
        reference = self.reference
        spec = reference.spec
        embedding = reference.canonical_weight("model.embed_tokens.weight")
        _validate_execution_mode(embedding.device.type)
        if plan.batch_size != 1:
            raise ModelError("INVALID_ARGUMENT", "forward_paged requires AttentionPlanV1 batch_size == 1")
        plan.validate_against(lease._store, (lease,))
        if input_ids.dtype != torch.int64 or input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ModelError("INVALID_ARGUMENT", "paged input_ids must be int64 [1,Q]")
        query_tokens = int(input_ids.shape[1])
        if query_tokens != lease.count or query_tokens < 1:
            raise ModelError("INVALID_ARGUMENT", "paged query length differs from PagedWriteLease")
        if input_ids.device != embedding.device:
            raise ModelError("INVALID_ARGUMENT", "input IDs and model must be on the same device")
        if bool(((input_ids < 0) | (input_ids >= spec.vocab_size)).any().item()):
            raise ModelError("INVALID_ARGUMENT", "input token is outside vocabulary")
        if lease.end > spec.max_position_embeddings:
            raise ModelError("RESOURCE_EXHAUSTED", "paged positions exceed model max_position_embeddings")

        positions = torch.arange(lease.start, lease.end, device=embedding.device, dtype=torch.int64).unsqueeze(0)
        hidden = reference._record("embedding", F.embedding(input_ids, embedding), None, op_hook)
        head_dim = spec.head_dim
        if plan.attention_mask is not None:
            mask = plan.attention_mask
        else:
            query_positions = torch.arange(lease.start, lease.end, device=hidden.device, dtype=torch.int64)
            key_positions = torch.arange(lease.end, device=hidden.device, dtype=torch.int64)
            blocked = key_positions.unsqueeze(0) > query_positions.unsqueeze(1)
            causal_mask = torch.zeros((query_tokens, lease.end), device=hidden.device, dtype=hidden.dtype)
            causal_mask.masked_fill_(blocked, torch.finfo(hidden.dtype).min)
            mask = causal_mask[None, None, :, :]

        store = lease._store
        block_table = plan.block_tables[0]
        req_id = lease.page_table.request_id
        for layer in range(spec.num_layers):
            prefix = f"model.layers.{layer}"
            op = f"layer.{layer}"
            residual = hidden
            norm = reference._record(
                f"{op}.input_norm",
                reference._norm(hidden, prefix + ".input_layernorm.weight"),
                layer,
                op_hook,
            )
            query = reference._linear(norm, prefix + ".self_attn.q_proj", bias=True).view(
                1, query_tokens, spec.num_attention_heads, head_dim
            ).transpose(1, 2)
            key = reference._linear(norm, prefix + ".self_attn.k_proj", bias=True).view(
                1, query_tokens, spec.num_kv_heads, head_dim
            ).transpose(1, 2)
            value = reference._linear(norm, prefix + ".self_attn.v_proj", bias=True).view(
                1, query_tokens, spec.num_kv_heads, head_dim
            ).transpose(1, 2)
            reference._record(f"{op}.q_projection", query, layer, op_hook)
            reference._record(f"{op}.k_projection", key, layer, op_hook)
            reference._record(f"{op}.v_projection", value, layer, op_hook)
            query, key = reference._rope(query, key, positions)
            reference._record(f"{op}.rope_q", query, layer, op_hook)
            reference._record(f"{op}.rope_k", key, layer, op_hook)

            if lease.start > 0:
                previous_key, previous_value = gather_paged_kv(
                    store,
                    block_table,
                    layer,
                    lease.start,
                    plan.page_size_tokens,
                    expected_request_id=req_id,
                )
            else:
                previous_key = key[:, :, :0, :]
                previous_value = value[:, :, :0, :]
            lease.stage_layer(layer, key, value)
            all_key = torch.cat((previous_key, key), dim=2) if lease.start else key
            all_value = torch.cat((previous_value, value), dim=2) if lease.start else value
            raw_scores = compute_paged_gqa_scores(
                query,
                all_key,
                mask,
                head_dim,
                spec.num_attention_heads,
                spec.num_kv_heads,
            )
            scores = reference._record(f"{op}.attention_scores", raw_scores, layer, op_hook)
            probs, ctx = compute_paged_gqa_context(
                scores,
                all_value,
                query.dtype,
                spec.num_attention_heads,
                spec.num_kv_heads,
            )
            probabilities = reference._record(f"{op}.attention_probabilities", probs, layer, op_hook)
            del probabilities
            context = reference._record(f"{op}.attention_context", ctx, layer, op_hook)
            attention = reference._record(
                f"{op}.attention_output",
                reference._linear(
                    context.transpose(1, 2).contiguous().view(1, query_tokens, -1),
                    prefix + ".self_attn.o_proj",
                ),
                layer,
                op_hook,
            )
            hidden = reference._record(f"{op}.attention_residual", residual + attention, layer, op_hook)
            residual = hidden
            norm = reference._record(
                f"{op}.post_attention_norm",
                reference._norm(hidden, prefix + ".post_attention_layernorm.weight"),
                layer,
                op_hook,
            )
            gate = reference._record(
                f"{op}.mlp_gate", reference._linear(norm, prefix + ".mlp.gate_proj"), layer, op_hook
            )
            up = reference._record(
                f"{op}.mlp_up", reference._linear(norm, prefix + ".mlp.up_proj"), layer, op_hook
            )
            activated = reference._record(f"{op}.mlp_silu", reference._silu(gate), layer, op_hook)
            product = reference._record(f"{op}.mlp_product", activated * up, layer, op_hook)
            mlp = reference._record(
                f"{op}.mlp_output", reference._linear(product, prefix + ".mlp.down_proj"), layer, op_hook
            )
            hidden = reference._record(f"{op}.mlp_residual", residual + mlp, layer, op_hook)
        hidden = reference._record("final_norm", reference._norm(hidden, "model.norm.weight"), None, op_hook)
        logits = reference._linear(hidden, "lm_head")
        return reference._record("logits", logits, None, op_hook)

    @torch.inference_mode()
    def forward_paged_batch(
        self,
        input_ids: Tensor,
        position_ids: Tensor,
        plan: AttentionPlanV1,
        leases: Sequence[PagedWriteLease],
        *,
        op_hook: OpHook | None = None,
    ) -> Tensor:
        """Execute one homogeneous decode ([B, 1]) or full-prefill ([B, max_Q]) paged batch."""

        if not isinstance(self.layout, PagedKVLayoutSpec):
            raise ModelError("INVALID_ARGUMENT", "forward_paged_batch requires PagedKVLayoutSpec")
        reference = self.reference
        spec = reference.spec
        embedding = reference.canonical_weight("model.embed_tokens.weight")
        _validate_execution_mode(embedding.device.type)
        if not leases:
            raise ModelError("INVALID_ARGUMENT", "forward_paged_batch requires at least one PagedWriteLease")
        store = leases[0]._store
        if any(lease._store is not store for lease in leases):
            raise ModelError("INVALID_ARGUMENT", "all leases in forward_paged_batch must share one PagedKVStore")
        plan.validate_against(store, leases)

        if input_ids.dtype != torch.int64 or input_ids.ndim != 2 or input_ids.shape[0] != len(leases):
            raise ModelError("INVALID_ARGUMENT", "batched paged input_ids must be int64 [B,Q] matching leases")
        batch_size, query_width = int(input_ids.shape[0]), int(input_ids.shape[1])
        if batch_size < 1 or query_width < 1:
            raise ModelError("INVALID_ARGUMENT", "batched paged input_ids dimensions must be positive")
        if input_ids.device != embedding.device:
            raise ModelError("INVALID_ARGUMENT", "batched paged input_ids and model must be on the same device")
        if bool(((input_ids < 0) | (input_ids >= spec.vocab_size)).any().item()):
            raise ModelError("INVALID_ARGUMENT", "batched paged input token is outside vocabulary")
        if (
            position_ids.dtype != torch.int64
            or tuple(position_ids.shape) != (batch_size, query_width)
            or position_ids.device != embedding.device
        ):
            raise ModelError("INVALID_ARGUMENT", "batched paged position_ids must be int64 [B,Q] on model device")
        if bool(((position_ids < 0) | (position_ids >= spec.max_position_embeddings)).any().item()):
            raise ModelError("RESOURCE_EXHAUSTED", "batched paged positions exceed model max_position_embeddings")

        if plan.is_prefill:
            if not all(lease.start == 0 for lease in leases):
                raise ModelError("INVALID_ARGUMENT", "prefill plan requires leases starting at 0")
            if max(lease.count for lease in leases) != query_width:
                raise ModelError("INVALID_ARGUMENT", "batched prefill width must equal max prompt length")
            expected_mask_shape = (batch_size, 1, query_width, query_width)
        else:
            if query_width != 1 or not all(lease.start >= 1 and lease.count == 1 for lease in leases):
                raise ModelError("INVALID_ARGUMENT", "decode plan requires query_width == 1 and start >= 1")
            max_kv_len = max(lease.end for lease in leases)
            expected_mask_shape = (batch_size, 1, 1, max_kv_len)

        attention_mask = plan.attention_mask
        if (
            attention_mask is None
            or attention_mask.device != embedding.device
            or attention_mask.dtype != embedding.dtype
            or tuple(attention_mask.shape) != expected_mask_shape
        ):
            raise ModelError("INVALID_ARGUMENT", "batched paged attention_mask shape, dtype, or device is invalid")

        hidden = reference._record("embedding", F.embedding(input_ids, embedding), None, op_hook)
        head_dim = spec.head_dim

        for layer in range(spec.num_layers):
            prefix = f"model.layers.{layer}"
            op = f"layer.{layer}"
            residual = hidden
            norm = reference._record(
                f"{op}.input_norm",
                reference._norm(hidden, prefix + ".input_layernorm.weight"),
                layer,
                op_hook,
            )
            query = reference._linear(norm, prefix + ".self_attn.q_proj", bias=True).view(
                batch_size, query_width, spec.num_attention_heads, head_dim
            ).transpose(1, 2)
            key = reference._linear(norm, prefix + ".self_attn.k_proj", bias=True).view(
                batch_size, query_width, spec.num_kv_heads, head_dim
            ).transpose(1, 2)
            value = reference._linear(norm, prefix + ".self_attn.v_proj", bias=True).view(
                batch_size, query_width, spec.num_kv_heads, head_dim
            ).transpose(1, 2)
            reference._record(f"{op}.q_projection", query, layer, op_hook)
            reference._record(f"{op}.k_projection", key, layer, op_hook)
            reference._record(f"{op}.v_projection", value, layer, op_hook)
            query, key = reference._rope(query, key, position_ids)
            reference._record(f"{op}.rope_q", query, layer, op_hook)
            reference._record(f"{op}.rope_k", key, layer, op_hook)

            if plan.is_prefill:
                for row, lease in enumerate(leases):
                    q_len = lease.count
                    lease.stage_layer(
                        layer,
                        key[row:row + 1, :, :q_len, :],
                        value[row:row + 1, :, :q_len, :],
                    )
                all_key = key
                all_value = value
            else:
                max_kv_len = expected_mask_shape[-1]
                all_key = torch.zeros(
                    (batch_size, spec.num_kv_heads, max_kv_len, head_dim),
                    dtype=key.dtype,
                    device=key.device,
                )
                all_value = torch.zeros_like(all_key)
                for row, lease in enumerate(leases):
                    prev_k, prev_v = gather_paged_kv(
                        store,
                        plan.block_tables[row],
                        layer,
                        lease.start,
                        plan.page_size_tokens,
                        expected_request_id=lease.page_table.request_id,
                    )
                    row_k = key[row:row + 1]
                    row_v = value[row:row + 1]
                    lease.stage_layer(layer, row_k, row_v)
                    all_key[row, :, :lease.start, :].copy_(prev_k[0])
                    all_value[row, :, :lease.start, :].copy_(prev_v[0])
                    all_key[row, :, lease.start:lease.end, :].copy_(row_k[0])
                    all_value[row, :, lease.start:lease.end, :].copy_(row_v[0])

            raw_scores = compute_paged_gqa_scores(
                query,
                all_key,
                attention_mask,
                head_dim,
                spec.num_attention_heads,
                spec.num_kv_heads,
            )
            scores = self._record_batch_scores(
                f"{op}.attention_scores",
                raw_scores,
                attention_mask,
                layer,
                op_hook,
            )
            probs, ctx = compute_paged_gqa_context(
                scores,
                all_value,
                query.dtype,
                spec.num_attention_heads,
                spec.num_kv_heads,
            )
            probabilities = reference._record(f"{op}.attention_probabilities", probs, layer, op_hook)
            del probabilities
            context = reference._record(f"{op}.attention_context", ctx, layer, op_hook)
            attention = reference._record(
                f"{op}.attention_output",
                reference._linear(
                    context.transpose(1, 2).contiguous().view(batch_size, query_width, -1),
                    prefix + ".self_attn.o_proj",
                ),
                layer,
                op_hook,
            )
            hidden = reference._record(f"{op}.attention_residual", residual + attention, layer, op_hook)
            residual = hidden
            norm = reference._record(
                f"{op}.post_attention_norm",
                reference._norm(hidden, prefix + ".post_attention_layernorm.weight"),
                layer,
                op_hook,
            )
            gate = reference._record(
                f"{op}.mlp_gate",
                reference._linear(norm, prefix + ".mlp.gate_proj"),
                layer,
                op_hook,
            )
            up = reference._record(
                f"{op}.mlp_up",
                reference._linear(norm, prefix + ".mlp.up_proj"),
                layer,
                op_hook,
            )
            activated = reference._record(f"{op}.mlp_silu", reference._silu(gate), layer, op_hook)
            product = reference._record(f"{op}.mlp_product", activated * up, layer, op_hook)
            mlp = reference._record(
                f"{op}.mlp_output",
                reference._linear(product, prefix + ".mlp.down_proj"),
                layer,
                op_hook,
            )
            hidden = reference._record(f"{op}.mlp_residual", residual + mlp, layer, op_hook)

        hidden = reference._record("final_norm", reference._norm(hidden, "model.norm.weight"), None, op_hook)
        logits = reference._linear(hidden, "lm_head")
        return reference._record("logits", logits, None, op_hook)

    @torch.inference_mode()
    def forward_paged_mixed(
        self,
        input_ids: Tensor,
        plan: AttentionPlanV2,
        leases: Sequence[PagedWriteLease],
        *,
        op_hook: OpHook | None = None,
    ) -> Tensor:
        """Execute one mixed/ragged decode + chunked-prefill/recompute step over PagedKVStore."""

        if not isinstance(self.layout, PagedKVLayoutSpec):
            raise ModelError("INVALID_ARGUMENT", "forward_paged_mixed requires PagedKVLayoutSpec")
        if not isinstance(plan, AttentionPlanV2):
            raise ModelError("INVALID_ARGUMENT", "forward_paged_mixed requires AttentionPlanV2")
        if plan.backend != "mixed_reference_v1":
            raise ModelError("UNSUPPORTED", f"unsupported AttentionPlanV2 backend: {plan.backend}")

        reference = self.reference
        spec = reference.spec
        embedding = reference.canonical_weight("model.embed_tokens.weight")
        _validate_execution_mode(embedding.device.type)
        if not leases:
            raise ModelError("INVALID_ARGUMENT", "forward_paged_mixed requires at least one PagedWriteLease")
        store = leases[0]._store
        if any(lease._store is not store for lease in leases):
            raise ModelError("INVALID_ARGUMENT", "all leases in forward_paged_mixed must share one PagedKVStore")
        plan.validate_against(store, leases)

        if input_ids.dtype != torch.int64 or input_ids.ndim != 2 or tuple(input_ids.shape) != (1, plan.padded_query_tokens):
            raise ModelError("INVALID_ARGUMENT", "mixed paged input_ids must be int64 [1, padded_query_tokens]")
        if input_ids.device != embedding.device:
            raise ModelError("INVALID_ARGUMENT", "mixed paged input_ids and model must be on the same device")
        if max(plan.sequence_lengths) > spec.max_position_embeddings:
            raise ModelError("RESOURCE_EXHAUSTED", "mixed paged positions exceed model max_position_embeddings")

        valid_tokens = plan.total_valid_query_tokens
        padded_tokens = plan.padded_query_tokens
        valid_ids = input_ids[:, :valid_tokens]
        if bool(((valid_ids < 0) | (valid_ids >= spec.vocab_size)).any().item()):
            raise ModelError("INVALID_ARGUMENT", "mixed paged input token is outside vocabulary")

        if padded_tokens > valid_tokens:
            safe_input_ids = input_ids.clone()
            safe_input_ids[:, valid_tokens:] = 0
        else:
            safe_input_ids = input_ids

        pos_list = list(plan.positions)
        if padded_tokens > valid_tokens:
            pos_list.extend([0] * (padded_tokens - valid_tokens))
        positions = torch.tensor([pos_list], dtype=torch.int64, device=embedding.device)

        embedded = F.embedding(safe_input_ids, embedding)
        if padded_tokens > valid_tokens:
            embedded[:, valid_tokens:, :] = 0
        hidden = reference._record("embedding", embedded, None, op_hook)
        head_dim = spec.head_dim

        for layer in range(spec.num_layers):
            prefix = f"model.layers.{layer}"
            op = f"layer.{layer}"
            residual = hidden
            norm = reference._record(
                f"{op}.input_norm",
                reference._norm(hidden, prefix + ".input_layernorm.weight"),
                layer,
                op_hook,
            )
            query = reference._linear(norm, prefix + ".self_attn.q_proj", bias=True).view(
                1, padded_tokens, spec.num_attention_heads, head_dim
            ).transpose(1, 2)
            key = reference._linear(norm, prefix + ".self_attn.k_proj", bias=True).view(
                1, padded_tokens, spec.num_kv_heads, head_dim
            ).transpose(1, 2)
            value = reference._linear(norm, prefix + ".self_attn.v_proj", bias=True).view(
                1, padded_tokens, spec.num_kv_heads, head_dim
            ).transpose(1, 2)
            reference._record(f"{op}.q_projection", query, layer, op_hook)
            reference._record(f"{op}.k_projection", key, layer, op_hook)
            reference._record(f"{op}.v_projection", value, layer, op_hook)
            query, key = reference._rope(query, key, positions)
            reference._record(f"{op}.rope_q", query, layer, op_hook)
            reference._record(f"{op}.rope_k", key, layer, op_hook)

            context_buf = torch.zeros(
                (1, spec.num_attention_heads, padded_tokens, head_dim),
                dtype=query.dtype,
                device=query.device,
            )
            for row in range(plan.num_rows):
                q_start = plan.query_indptr[row]
                q_end = plan.query_indptr[row + 1]
                q_len = plan.query_lengths[row]
                ctx_before = plan.context_lengths[row]
                seq_after = plan.sequence_lengths[row]

                row_q = query[:, :, q_start:q_end, :]
                row_k = key[:, :, q_start:q_end, :]
                row_v = value[:, :, q_start:q_end, :]

                if ctx_before > 0:
                    prev_k, prev_v = gather_paged_kv(
                        store,
                        plan.block_tables[row],
                        layer,
                        ctx_before,
                        plan.page_size_tokens,
                        expected_request_id=plan.request_ids[row],
                    )
                    all_k = torch.cat((prev_k, row_k), dim=2)
                    all_v = torch.cat((prev_v, row_v), dim=2)
                else:
                    all_k = row_k
                    all_v = row_v

                leases[row].stage_layer(layer, row_k, row_v)

                if q_len > 1:
                    q_pos = torch.arange(ctx_before, seq_after, device=hidden.device, dtype=torch.int64)
                    k_pos = torch.arange(seq_after, device=hidden.device, dtype=torch.int64)
                    blocked = k_pos.unsqueeze(0) > q_pos.unsqueeze(1)
                    causal_mask = torch.zeros((q_len, seq_after), device=hidden.device, dtype=hidden.dtype)
                    causal_mask.masked_fill_(blocked, torch.finfo(hidden.dtype).min)
                    row_mask: Tensor | None = causal_mask[None, None, :, :]
                else:
                    row_mask = None

                raw_scores = compute_paged_gqa_scores(
                    row_q,
                    all_k,
                    row_mask,
                    head_dim,
                    spec.num_attention_heads,
                    spec.num_kv_heads,
                )
                if row_mask is not None:
                    scores = self._record_batch_scores(
                        f"{op}.row_{row}.attention_scores",
                        raw_scores,
                        row_mask,
                        layer,
                        op_hook,
                    )
                else:
                    scores = reference._record(f"{op}.row_{row}.attention_scores", raw_scores, layer, op_hook)
                probs, row_ctx = compute_paged_gqa_context(
                    scores,
                    all_v,
                    row_q.dtype,
                    spec.num_attention_heads,
                    spec.num_kv_heads,
                )
                if op_hook is not None:
                    reference._record(f"{op}.row_{row}.attention_probabilities", probs, layer, op_hook)
                    reference._record(f"{op}.row_{row}.attention_context", row_ctx, layer, op_hook)
                else:
                    del probs
                context_buf[:, :, q_start:q_end, :].copy_(row_ctx)

            context = reference._record(f"{op}.attention_context", context_buf, layer, op_hook)
            attention = reference._record(
                f"{op}.attention_output",
                reference._linear(
                    context.transpose(1, 2).contiguous().view(1, padded_tokens, -1),
                    prefix + ".self_attn.o_proj",
                ),
                layer,
                op_hook,
            )
            hidden = reference._record(f"{op}.attention_residual", residual + attention, layer, op_hook)
            residual = hidden
            norm = reference._record(
                f"{op}.post_attention_norm",
                reference._norm(hidden, prefix + ".post_attention_layernorm.weight"),
                layer,
                op_hook,
            )
            gate = reference._record(
                f"{op}.mlp_gate",
                reference._linear(norm, prefix + ".mlp.gate_proj"),
                layer,
                op_hook,
            )
            up = reference._record(
                f"{op}.mlp_up",
                reference._linear(norm, prefix + ".mlp.up_proj"),
                layer,
                op_hook,
            )
            activated = reference._record(f"{op}.mlp_silu", reference._silu(gate), layer, op_hook)
            product = reference._record(f"{op}.mlp_product", activated * up, layer, op_hook)
            mlp = reference._record(
                f"{op}.mlp_output",
                reference._linear(product, prefix + ".mlp.down_proj"),
                layer,
                op_hook,
            )
            next_hidden = residual + mlp
            if padded_tokens > valid_tokens:
                next_hidden[:, valid_tokens:, :] = 0
            hidden = reference._record(f"{op}.mlp_residual", next_hidden, layer, op_hook)

        hidden = reference._record("final_norm", reference._norm(hidden, "model.norm.weight"), None, op_hook)
        logits = reference._linear(hidden, "lm_head")
        return reference._record("logits", logits, None, op_hook)

    def prepare_paged_mixed_inputs(
        self,
        input_ids: Tensor,
        plan: AttentionPlanV2,
        leases: Sequence[PagedWriteLease],
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Validate KV handles/inputs outside Dynamo and materialize padded tensor inputs."""
        if not isinstance(self.layout, PagedKVLayoutSpec):
            raise ModelError("INVALID_ARGUMENT", "forward_paged_mixed requires PagedKVLayoutSpec")
        if not isinstance(plan, AttentionPlanV2):
            raise ModelError("INVALID_ARGUMENT", "forward_paged_mixed requires AttentionPlanV2")
        if plan.backend != "mixed_reference_v1":
            raise ModelError("UNSUPPORTED", f"unsupported AttentionPlanV2 backend: {plan.backend}")

        reference = self.reference
        spec = reference.spec
        embedding = reference.canonical_weight("model.embed_tokens.weight")
        _validate_execution_mode(embedding.device.type)
        if not leases:
            raise ModelError("INVALID_ARGUMENT", "forward_paged_mixed requires at least one PagedWriteLease")
        store = leases[0]._store
        if any(lease._store is not store for lease in leases):
            raise ModelError("INVALID_ARGUMENT", "all leases in forward_paged_mixed must share one PagedKVStore")
        plan.validate_against(store, leases)

        if input_ids.dtype != torch.int64 or input_ids.ndim != 2 or tuple(input_ids.shape) != (1, plan.padded_query_tokens):
            raise ModelError("INVALID_ARGUMENT", "mixed paged input_ids must be int64 [1, padded_query_tokens]")
        if input_ids.device != embedding.device:
            raise ModelError("INVALID_ARGUMENT", "mixed paged input_ids and model must be on the same device")
        if max(plan.sequence_lengths) > spec.max_position_embeddings:
            raise ModelError("RESOURCE_EXHAUSTED", "mixed paged positions exceed model max_position_embeddings")

        valid_tokens = plan.total_valid_query_tokens
        padded_tokens = plan.padded_query_tokens
        valid_ids = input_ids[:, :valid_tokens]
        if bool(((valid_ids < 0) | (valid_ids >= spec.vocab_size)).any().item()):
            raise ModelError("INVALID_ARGUMENT", "mixed paged input token is outside vocabulary")

        if padded_tokens > valid_tokens:
            safe_input_ids = input_ids.clone()
            safe_input_ids[:, valid_tokens:] = 0
        else:
            safe_input_ids = input_ids

        pos_list = list(plan.positions)
        if padded_tokens > valid_tokens:
            pos_list.extend([0] * (padded_tokens - valid_tokens))
        positions = torch.tensor([pos_list], dtype=torch.int64, device=embedding.device)

        mask_flags = [True] * valid_tokens + [False] * (padded_tokens - valid_tokens)
        valid_mask_3d = torch.tensor(mask_flags, dtype=torch.bool, device=embedding.device).view(1, padded_tokens, 1)
        return safe_input_ids, positions, valid_mask_3d, embedding

    def compute_paged_mixed_attention_layer(
        self,
        *,
        layer: int,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        plan: AttentionPlanV2,
        leases: Sequence[PagedWriteLease],
        padded_tokens: int,
    ) -> Tensor:
        """Run KV gather, handle validation, lease staging, and per-row GQA attention outside Dynamo."""
        spec = self.reference.spec
        head_dim = spec.head_dim
        store = leases[0]._store
        context_buf = torch.zeros(
            (1, spec.num_attention_heads, padded_tokens, head_dim),
            dtype=query.dtype,
            device=query.device,
        )
        for row in range(plan.num_rows):
            q_start = plan.query_indptr[row]
            q_end = plan.query_indptr[row + 1]
            q_len = plan.query_lengths[row]
            ctx_before = plan.context_lengths[row]
            seq_after = plan.sequence_lengths[row]

            row_q = query[:, :, q_start:q_end, :]
            row_k = key[:, :, q_start:q_end, :]
            row_v = value[:, :, q_start:q_end, :]

            if ctx_before > 0:
                prev_k, prev_v = gather_paged_kv(
                    store,
                    plan.block_tables[row],
                    layer,
                    ctx_before,
                    plan.page_size_tokens,
                    expected_request_id=plan.request_ids[row],
                )
                all_k = torch.cat((prev_k, row_k), dim=2)
                all_v = torch.cat((prev_v, row_v), dim=2)
            else:
                all_k = row_k
                all_v = row_v

            leases[row].stage_layer(layer, row_k, row_v)

            if q_len > 1:
                q_pos = torch.arange(ctx_before, seq_after, device=query.device, dtype=torch.int64)
                k_pos = torch.arange(seq_after, device=query.device, dtype=torch.int64)
                blocked = k_pos.unsqueeze(0) > q_pos.unsqueeze(1)
                causal_mask = torch.zeros((q_len, seq_after), device=query.device, dtype=query.dtype)
                causal_mask.masked_fill_(blocked, torch.finfo(query.dtype).min)
                row_mask: Tensor | None = causal_mask[None, None, :, :]
            else:
                row_mask = None

            scores = compute_paged_gqa_scores(
                row_q,
                all_k,
                row_mask,
                head_dim,
                spec.num_attention_heads,
                spec.num_kv_heads,
            )
            _probs, row_ctx = compute_paged_gqa_context(
                scores,
                all_v,
                row_q.dtype,
                spec.num_attention_heads,
                spec.num_kv_heads,
            )
            context_buf[:, :, q_start:q_end, :].copy_(row_ctx)
        return context_buf

    @torch.inference_mode()
    def forward_paged_mixed_compiled(
        self,
        input_ids: Tensor,
        plan: AttentionPlanV2,
        leases: Sequence[PagedWriteLease],
        subgraph: PagedMixedSubgraphProtocol,
    ) -> Tensor:
        """Execute mixed/ragged step using Dynamo-clean compiled subgraphs with KV ops outside Dynamo."""
        safe_input_ids, positions, valid_mask_3d, embedding = self.prepare_paged_mixed_inputs(
            input_ids, plan, leases
        )
        reference = self.reference
        spec = reference.spec
        padded_tokens = plan.padded_query_tokens

        hidden = subgraph.embed_fn(safe_input_ids, valid_mask_3d, embedding)
        for layer in range(spec.num_layers):
            prefix = f"model.layers.{layer}"
            query, key, value = subgraph.qkv_rope_fn(
                hidden,
                positions,
                reference.canonical_weight(prefix + ".input_layernorm.weight"),
                reference.canonical_weight(prefix + ".self_attn.q_proj.weight"),
                reference.canonical_weight(prefix + ".self_attn.q_proj.bias"),
                reference.canonical_weight(prefix + ".self_attn.k_proj.weight"),
                reference.canonical_weight(prefix + ".self_attn.k_proj.bias"),
                reference.canonical_weight(prefix + ".self_attn.v_proj.weight"),
                reference.canonical_weight(prefix + ".self_attn.v_proj.bias"),
            )
            context_buf = self.compute_paged_mixed_attention_layer(
                layer=layer,
                query=query,
                key=key,
                value=value,
                plan=plan,
                leases=leases,
                padded_tokens=padded_tokens,
            )
            hidden = subgraph.post_attn_mlp_fn(
                hidden,
                context_buf,
                valid_mask_3d,
                reference.canonical_weight(prefix + ".self_attn.o_proj.weight"),
                reference.canonical_weight(prefix + ".post_attention_layernorm.weight"),
                reference.canonical_weight(prefix + ".mlp.gate_proj.weight"),
                reference.canonical_weight(prefix + ".mlp.up_proj.weight"),
                reference.canonical_weight(prefix + ".mlp.down_proj.weight"),
            )
        return subgraph.lm_head_fn(
            hidden,
            reference.canonical_weight("model.norm.weight"),
            reference.canonical_weight("lm_head.weight"),
        )
