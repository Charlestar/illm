"""M7b compile_only execution graph lifecycle, GraphKey, bucket routing, and compiled subgraph."""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib.metadata
import importlib.util
import os
import shutil
import sysconfig
from time import perf_counter_ns
from typing import Any, Callable, Literal, Mapping, Sequence, cast

import torch
from torch import Tensor
from torch.nn import functional as F

from illm.canonical import sha256_json
from illm.config import M7B_CANDIDATE_MODES
from illm.executor.fence import CompletionFence, ImmediateFence
from illm.kv_cache.paged import PagedKVStore, PagedWriteLease
from illm.model.incremental import IncrementalDecoder
from illm.model.loader import LoadedModel
from illm.model.paged_attention import AttentionPlanV2
from illm.model.spec import ModelError, SupportedModelSpec
from illm.optimization.adapter import (
    CapabilityManifest,
    CircuitBreakerConfig,
    GatedOptimizationAdapter,
    OptimizationAdapter,
    OptimizationDecision,
)

__all__ = [
    "CompiledPagedMixedSubgraph",
    "DEFAULT_M7B_TOKEN_BUCKETS",
    "GraphExecutor",
    "GraphInstance",
    "GraphKey",
    "GraphState",
    "M7B_CANDIDATE_MODES",
    "check_compile_backend_availability",
    "resolve_token_bucket",
]

DEFAULT_M7B_TOKEN_BUCKETS: tuple[int, ...] = (4, 8, 16, 32, 64, 96, 128, 256)
GraphState = Literal["WARMING", "READY", "IN_FLIGHT", "INVALID", "DESTROYED"]


def _triton_version_string() -> str:
    if importlib.util.find_spec("triton") is None:
        return "none"
    try:
        return str(importlib.metadata.version("triton"))
    except importlib.metadata.PackageNotFoundError:
        return "present"


def _has_python_headers() -> bool:
    scheme = sysconfig.get_default_scheme() if hasattr(sysconfig, "get_default_scheme") else "posix_prefix"
    if scheme == "posix_local":
        scheme = "posix_prefix"
    candidates: list[str] = []
    inc = sysconfig.get_paths(scheme=scheme).get("include")
    if inc:
        candidates.append(inc)
    default_inc = sysconfig.get_path("include")
    if default_inc:
        candidates.append(default_inc)
    for env_var in ("CPATH", "C_INCLUDE_PATH"):
        raw = os.environ.get(env_var, "")
        if raw:
            candidates.extend(p for p in raw.split(os.pathsep) if p)
    return any(os.path.isfile(os.path.join(d, "Python.h")) for d in candidates)


def check_compile_backend_availability(
    device: str,
    requested_backend: str | None = None,
) -> tuple[bool, str, str | None]:
    """Check whether the requested torch.compile backend is usable on this host."""
    backend = requested_backend if requested_backend is not None else "inductor"
    if not hasattr(torch, "compile"):
        return False, backend, "COMPILE_BACKEND_UNAVAILABLE:torch_compile_missing"
    if backend == "aot_eager":
        return True, "aot_eager", None
    if backend != "inductor":
        return False, backend, f"COMPILE_BACKEND_UNAVAILABLE:unsupported_backend:{backend}"

    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            return False, backend, "COMPILE_BACKEND_UNAVAILABLE:cuda_unavailable"
        if importlib.util.find_spec("triton") is None:
            return False, backend, "COMPILE_BACKEND_UNAVAILABLE:triton_missing"
        if os.name != "nt":
            has_cc = bool(os.environ.get("CC")) or any(
                shutil.which(compiler) is not None for compiler in ("gcc", "clang", "cc")
            )
            if not has_cc:
                return False, backend, "COMPILE_BACKEND_UNAVAILABLE:c_compiler_missing"
            if not _has_python_headers():
                return False, backend, "COMPILE_BACKEND_UNAVAILABLE:python_headers_missing"
        return True, backend, None

    # CPU inductor path: require platform C++ compiler (cl.exe on Windows; g++/clang++/cc + triton/inductor on POSIX)
    if os.name == "nt":
        if shutil.which("cl") is None:
            return False, backend, "COMPILE_BACKEND_UNAVAILABLE:cl_exe_missing"
        return True, backend, None

    has_cxx = any(
        shutil.which(compiler) is not None
        for compiler in ("g++", "clang++", "c++", "gcc", "clang", "cc")
    ) or bool(os.environ.get("CXX"))
    if not has_cxx or importlib.util.find_spec("triton") is None:
        return False, backend, "COMPILE_BACKEND_UNAVAILABLE:cpu_compiler_or_triton_missing"
    return True, backend, None


def resolve_token_bucket(
    total_valid_query_tokens: int,
    buckets: tuple[int, ...] = DEFAULT_M7B_TOKEN_BUCKETS,
) -> int | None:
    """Return smallest bucket >= total_valid_query_tokens, or None on bucket miss."""
    if type(total_valid_query_tokens) is not int or total_valid_query_tokens < 1:
        return None
    for bucket in buckets:
        if total_valid_query_tokens <= bucket:
            return bucket
    return None


@dataclass(frozen=True, slots=True)
class GraphKey:
    """Canonical identity for one compiled M7b bucket graph (no max_kv_bucket in compile_only)."""

    candidate_mode: str
    model_spec_id: str
    weights_digest: str
    runtime_dtype: str
    device: str
    kv_mode: str
    kv_layout_id: str
    page_size_tokens: int
    group_kind: str
    token_bucket: int
    compile_backend: str
    torch_version: str
    triton_version: str
    compile_options_digest: str

    def __post_init__(self) -> None:
        if self.candidate_mode not in M7B_CANDIDATE_MODES:
            raise ModelError("UNSUPPORTED", f"invalid M7b candidate_mode: {self.candidate_mode!r}")
        for field_name in (
            "model_spec_id",
            "weights_digest",
            "runtime_dtype",
            "device",
            "kv_mode",
            "kv_layout_id",
            "compile_backend",
            "torch_version",
            "triton_version",
            "compile_options_digest",
        ):
            val = getattr(self, field_name)
            if not isinstance(val, str) or not val:
                raise ModelError("INVALID_ARGUMENT", f"GraphKey {field_name} must be a non-empty string")
        if self.group_kind != "mixed":
            raise ModelError("UNSUPPORTED", f"GraphKey group_kind must be 'mixed', got {self.group_kind!r}")
        if type(self.page_size_tokens) is not int or self.page_size_tokens < 1:
            raise ModelError("INVALID_ARGUMENT", "GraphKey page_size_tokens must be >= 1")
        if type(self.token_bucket) is not int or self.token_bucket < 1:
            raise ModelError("INVALID_ARGUMENT", "GraphKey token_bucket must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_mode": self.candidate_mode,
            "model_spec_id": self.model_spec_id,
            "weights_digest": self.weights_digest,
            "runtime_dtype": self.runtime_dtype,
            "device": self.device,
            "kv_mode": self.kv_mode,
            "kv_layout_id": self.kv_layout_id,
            "page_size_tokens": self.page_size_tokens,
            "group_kind": self.group_kind,
            "token_bucket": self.token_bucket,
            "compile_backend": self.compile_backend,
            "torch_version": self.torch_version,
            "triton_version": self.triton_version,
            "compile_options_digest": self.compile_options_digest,
        }

    @property
    def digest(self) -> str:
        return sha256_json(self.to_dict())


class CompiledPagedMixedSubgraph:
    """Dynamo-clean, sync-free pure-tensor compiled subgraphs for M7b compile_only."""

    def __init__(
        self,
        spec: SupportedModelSpec,
        *,
        device: str,
        compile_backend: str,
        compile_options: Mapping[str, Any] | None = None,
    ) -> None:
        self.spec = spec
        self.device = device
        self.compile_backend = compile_backend
        self.compile_options = dict(compile_options or {})
        self.windows_cpu_bf16 = (
            os.name == "nt" and device == "cpu" and spec.runtime_dtype == "bf16"
        )

        head_dim = spec.head_dim
        num_attention_heads = spec.num_attention_heads
        num_kv_heads = spec.num_kv_heads
        rms_norm_eps = spec.rms_norm_eps
        rope_theta = spec.rope_theta
        win_bf16 = self.windows_cpu_bf16

        def _embed_fn(input_ids: Tensor, valid_mask_3d: Tensor, embed_weight: Tensor) -> Tensor:
            embedded = F.embedding(input_ids, embed_weight)
            zero = torch.zeros((), dtype=embedded.dtype, device=embedded.device)
            return torch.where(valid_mask_3d, embedded, zero)

        def _qkv_rope_fn(
            hidden: Tensor,
            positions: Tensor,
            norm_w: Tensor,
            q_w: Tensor,
            q_b: Tensor,
            k_w: Tensor,
            k_b: Tensor,
            v_w: Tensor,
            v_b: Tensor,
        ) -> tuple[Tensor, Tensor, Tensor]:
            original_dtype = hidden.dtype
            promoted = hidden.float()
            variance = (promoted * promoted).mean(dim=-1, keepdim=True)
            normed = (promoted * torch.rsqrt(variance + rms_norm_eps)).to(original_dtype) * norm_w
            if win_bf16:
                norm_f = normed.float()
                q = F.linear(norm_f, q_w.float(), q_b.float()).to(original_dtype)
                k = F.linear(norm_f, k_w.float(), k_b.float()).to(original_dtype)
                v = F.linear(norm_f, v_w.float(), v_b.float()).to(original_dtype)
            else:
                q = F.linear(normed, q_w, q_b)
                k = F.linear(normed, k_w, k_b)
                v = F.linear(normed, v_w, v_b)
            seq_len = hidden.shape[1]
            query = q.view(1, seq_len, num_attention_heads, head_dim).transpose(1, 2)
            key = k.view(1, seq_len, num_kv_heads, head_dim).transpose(1, 2)
            value = v.view(1, seq_len, num_kv_heads, head_dim).transpose(1, 2)
            indices = torch.arange(0, head_dim, 2, device=query.device, dtype=torch.float32)
            inv_freq = 1.0 / (rope_theta ** (indices / head_dim))
            frequencies = torch.matmul(inv_freq[None, :, None], positions[:, None, :].float()).transpose(1, 2)
            angles = torch.cat((frequencies, frequencies), dim=-1)
            cosine = torch.cos(angles).to(query.dtype).unsqueeze(1)
            sine = torch.sin(angles).to(query.dtype).unsqueeze(1)
            half = head_dim // 2
            q_rot = torch.cat((-query[..., half:], query[..., :half]), dim=-1)
            k_rot = torch.cat((-key[..., half:], key[..., :half]), dim=-1)
            return query * cosine + q_rot * sine, key * cosine + k_rot * sine, value

        def _post_attn_mlp_fn(
            hidden: Tensor,
            context: Tensor,
            valid_mask_3d: Tensor,
            o_w: Tensor,
            post_norm_w: Tensor,
            gate_w: Tensor,
            up_w: Tensor,
            down_w: Tensor,
        ) -> Tensor:
            original_dtype = hidden.dtype
            seq_len = hidden.shape[1]
            ctx_flat = context.transpose(1, 2).contiguous().view(1, seq_len, -1)
            if win_bf16:
                attn = F.linear(ctx_flat.float(), o_w.float(), None).to(original_dtype)
            else:
                attn = F.linear(ctx_flat, o_w, None)
            after_attn = hidden + attn
            promoted = after_attn.float()
            variance = (promoted * promoted).mean(dim=-1, keepdim=True)
            post_norm = (promoted * torch.rsqrt(variance + rms_norm_eps)).to(original_dtype) * post_norm_w
            if win_bf16:
                pn_f = post_norm.float()
                gate = F.linear(pn_f, gate_w.float(), None)
                up = F.linear(pn_f, up_w.float(), None)
                product = (F.silu(gate) * up).to(original_dtype)
                mlp = F.linear(product.float(), down_w.float(), None).to(original_dtype)
            else:
                gate = F.linear(post_norm, gate_w, None)
                up = F.linear(post_norm, up_w, None)
                product = F.silu(gate) * up
                mlp = F.linear(product, down_w, None)
            next_hidden = after_attn + mlp
            zero = torch.zeros((), dtype=next_hidden.dtype, device=next_hidden.device)
            return torch.where(valid_mask_3d, next_hidden, zero)

        def _lm_head_fn(hidden: Tensor, final_norm_w: Tensor, lm_head_w: Tensor) -> Tensor:
            original_dtype = hidden.dtype
            promoted = hidden.float()
            variance = (promoted * promoted).mean(dim=-1, keepdim=True)
            normed = (promoted * torch.rsqrt(variance + rms_norm_eps)).to(original_dtype) * final_norm_w
            if win_bf16:
                return F.linear(normed.float(), lm_head_w.float(), None).to(original_dtype)
            return F.linear(normed, lm_head_w, None)

        compile_fn = getattr(torch, "compile")
        compile_kwargs: dict[str, Any] = {
            "backend": compile_backend,
            "fullgraph": True,
        }
        if "mode" in self.compile_options:
            compile_kwargs["mode"] = self.compile_options["mode"]
        if "options" in self.compile_options and isinstance(self.compile_options["options"], Mapping):
            compile_kwargs["options"] = dict(self.compile_options["options"])

        self.embed_fn = cast(Callable[[Tensor, Tensor, Tensor], Tensor], compile_fn(_embed_fn, **compile_kwargs))
        self.qkv_rope_fn = cast(
            Callable[[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor], tuple[Tensor, Tensor, Tensor]],
            compile_fn(_qkv_rope_fn, **compile_kwargs),
        )
        self.post_attn_mlp_fn = cast(
            Callable[[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor], Tensor],
            compile_fn(_post_attn_mlp_fn, **compile_kwargs),
        )
        self.lm_head_fn = cast(Callable[[Tensor, Tensor, Tensor], Tensor], compile_fn(_lm_head_fn, **compile_kwargs))


@dataclass(slots=True)
class GraphInstance:
    """Lifecycle-managed compiled graph entry bound to one GraphKey."""

    graph_key: GraphKey
    subgraph: CompiledPagedMixedSubgraph | None = None
    state: GraphState = "WARMING"
    active_fence: CompletionFence | None = None
    compile_duration_ns: int = 0
    replay_count: int = 0
    invalid_reason: str | None = None
    pending_invalidate_reason: str | None = None

    def mark_ready(self, subgraph: CompiledPagedMixedSubgraph, *, compile_duration_ns: int = 0) -> None:
        if self.state != "WARMING":
            raise ModelError("INVALID_ARGUMENT", f"cannot mark_ready from state {self.state}")
        self.subgraph = subgraph
        self.compile_duration_ns = compile_duration_ns
        self.state = "READY"

    def begin_inflight(self, fence: CompletionFence | None = None) -> None:
        if self.state != "READY":
            raise ModelError("INVALID_ARGUMENT", f"cannot begin_inflight from state {self.state}")
        self.active_fence = fence
        self.state = "IN_FLIGHT"

    def attach_fence(self, fence: CompletionFence) -> None:
        if self.state != "IN_FLIGHT":
            raise ModelError("INVALID_ARGUMENT", f"cannot attach_fence in state {self.state}")
        self.active_fence = fence

    def end_inflight(self, fence: CompletionFence | None = None) -> None:
        if self.state != "IN_FLIGHT":
            return
        eff_fence = fence if fence is not None else self.active_fence
        if eff_fence is not None and eff_fence.is_complete() is not True:
            raise ModelError("EXECUTION_STATE_UNKNOWN", "cannot end GraphInstance IN_FLIGHT before fence completion")
        self.active_fence = None
        self.replay_count += 1
        if self.pending_invalidate_reason is not None:
            self.invalid_reason = self.pending_invalidate_reason
            self.pending_invalidate_reason = None
            self.state = "INVALID"
        else:
            self.state = "READY"

    def invalidate(self, reason: str) -> None:
        if self.state == "DESTROYED":
            return
        if self.state == "IN_FLIGHT":
            self.pending_invalidate_reason = reason
            return
        self.invalid_reason = reason
        self.state = "INVALID"

    def destroy(self, fence: CompletionFence | None = None) -> None:
        if self.state == "DESTROYED":
            return
        if self.state == "IN_FLIGHT":
            eff_fence = fence if fence is not None else self.active_fence
            if eff_fence is None:
                raise ModelError("EXECUTION_STATE_UNKNOWN", "cannot destroy IN_FLIGHT GraphInstance without fence")
            eff_fence.wait()
            if eff_fence.is_complete() is not True:
                raise ModelError("EXECUTION_STATE_UNKNOWN", "cannot destroy GraphInstance while fence is incomplete")
            self.active_fence = None
        self.subgraph = None
        self.state = "DESTROYED"


class GraphExecutor:
    """M7b compile_only executor integrating CapabilityManifest, GraphKey cache, and CircuitBreaker."""

    def __init__(
        self,
        loaded: LoadedModel,
        *,
        kv_mode: str,
        kv_layout_id: str,
        page_size_tokens: int,
        batching_mode: str,
        max_active_sequences: int,
        uses_prefix_cache: bool,
        candidate_id: str,
        candidate_mode: str = "compile_only",
        branch_config: Mapping[str, Any] | None = None,
        adapter: OptimizationAdapter | None = None,
    ) -> None:
        if candidate_mode not in M7B_CANDIDATE_MODES:
            raise ModelError("UNSUPPORTED", f"unsupported M7b candidate_mode: {candidate_mode!r}")
        self.loaded = loaded
        self.spec = loaded.spec
        self.device = str(loaded.reference.canonical_weight("model.embed_tokens.weight").device)
        self.kv_mode = kv_mode
        self.kv_layout_id = kv_layout_id
        self.page_size_tokens = page_size_tokens
        self.batching_mode = batching_mode
        self.max_active_sequences = max_active_sequences
        self.uses_prefix_cache = uses_prefix_cache
        self.candidate_id = candidate_id
        self.candidate_mode = candidate_mode

        cfg = dict(branch_config or {})
        raw_buckets = cfg.get("token_buckets")
        if raw_buckets is not None:
            self.buckets: tuple[int, ...] = tuple(int(b) for b in raw_buckets)
        else:
            self.buckets = DEFAULT_M7B_TOKEN_BUCKETS

        requested_backend = cfg.get("compile_backend")
        if requested_backend is not None and not isinstance(requested_backend, str):
            raise ModelError("INVALID_ARGUMENT", "compile_backend must be a string")
        available, resolved_backend, unavail_reason = check_compile_backend_availability(
            self.device,
            requested_backend=requested_backend,
        )
        self.requested_backend = resolved_backend
        self.backend_available = available
        self.backend_unavailable_reason = unavail_reason
        self.compile_options: dict[str, Any] = dict(cfg.get("compile_options") or {})
        self.compile_options_digest = sha256_json(self.compile_options)
        self.torch_version = str(torch.__version__)
        self.triton_version = _triton_version_string()
        self.weights_digest = str(loaded.weight_manifest["weights_digest"])

        supported_backends: tuple[str, ...] = ("aot_eager",) if not available else (resolved_backend, "aot_eager")
        if candidate_mode == "compile_only":
            cap_devices = (self.device,)
            cap_dtypes = (self.spec.runtime_dtype,)
            cap_kv_modes = ("paged",)
            cap_batching = ("continuous_sync",)
        else:
            # Other M7b enum modes fail capability check cleanly to eager reference in v1.1.0.
            cap_devices = ("__unimplemented_m7b_mode__",)
            cap_dtypes = (self.spec.runtime_dtype,)
            cap_kv_modes = ("paged",)
            cap_batching = ("continuous_sync",)

        self.capability = CapabilityManifest(
            branches=("m7b",),
            devices=cap_devices,
            runtime_dtypes=cap_dtypes,
            kv_modes=cap_kv_modes,
            batching_modes=cap_batching,
            max_batch_size=max_active_sequences,
            bucket_sizes=self.buckets,
            supports_mixed=True,
            supports_prefix_cache=True,
            supported_group_kinds=("mixed",),
            compile_backends=supported_backends,
        )
        if adapter is not None:
            self.adapter: OptimizationAdapter = adapter
        else:
            breaker = CircuitBreakerConfig(
                max_fallbacks=int(cfg.get("max_fallback_events", 32)),
                max_compiles=int(cfg.get("max_compile_events", 16)),
                max_bucket_misses=int(cfg.get("bucket_miss_limit", 32)),
                max_error_rate=float(cfg.get("max_error_rate", 0.25)),
            )
            self.adapter = GatedOptimizationAdapter(
                branch="m7b",
                candidate_id=candidate_id,
                capability=self.capability,
                breaker_config=breaker,
            )

        self._graphs: dict[str, GraphInstance] = {}
        self._destroyed_count = 0
        self._closed = False

    def build_graph_key(self, token_bucket: int) -> GraphKey:
        return GraphKey(
            candidate_mode=self.candidate_mode,
            model_spec_id=self.spec.spec_id,
            weights_digest=self.weights_digest,
            runtime_dtype=self.spec.runtime_dtype,
            device=self.device,
            kv_mode=self.kv_mode,
            kv_layout_id=self.kv_layout_id,
            page_size_tokens=self.page_size_tokens,
            group_kind="mixed",
            token_bucket=token_bucket,
            compile_backend=self.requested_backend,
            torch_version=self.torch_version,
            triton_version=self.triton_version,
            compile_options_digest=self.compile_options_digest,
        )

    def evaluate_step(
        self,
        *,
        group_kind: str,
        batch_size: int,
        token_count: int,
    ) -> tuple[OptimizationDecision, int | None, int]:
        """Evaluate capability and bucket routing BEFORE any KV/RNG/ticket side effects."""
        if self._closed:
            dec = OptimizationDecision(
                branch="m7b",
                candidate_id=self.candidate_id,
                execution_path="reference",
                capability_supported=False,
                fallback_reason="GRAPH_EXECUTOR_CLOSED",
                conversion_cost_ns=0,
            )
            return dec, None, 0

        eff_backend = self.requested_backend if self.backend_available else "COMPILE_BACKEND_UNAVAILABLE"
        decision = self.adapter.evaluate_step(
            branch="m7b",
            device=self.device,
            runtime_dtype=self.spec.runtime_dtype,
            kv_mode=self.kv_mode,
            batching_mode=self.batching_mode,
            batch_size=batch_size,
            group_kind=group_kind,
            token_count=token_count,
            uses_prefix_cache=self.uses_prefix_cache,
            compile_backend=eff_backend,
        )
        if decision.execution_path != "candidate":
            return decision, None, 0
        bucket = resolve_token_bucket(token_count, self.buckets)
        if bucket is None:
            self.adapter.record_fallback(f"BUCKET_MISS:{token_count}")
            return (
                OptimizationDecision(
                    branch="m7b",
                    candidate_id=self.candidate_id,
                    execution_path="fallback",
                    capability_supported=False,
                    fallback_reason=f"BUCKET_MISS:{token_count}",
                    conversion_cost_ns=0,
                ),
                None,
                0,
            )
        return decision, bucket, bucket - token_count

    def get_or_create_instance(self, key: GraphKey) -> GraphInstance:
        if self._closed:
            raise ModelError("INVALID_ARGUMENT", "GraphExecutor is closed")
        digest_key = key.digest
        existing = self._graphs.get(digest_key)
        if existing is not None and existing.state in {"WARMING", "READY", "IN_FLIGHT"}:
            return existing
        if existing is not None and existing.state == "INVALID":
            existing.destroy()
            self._destroyed_count += 1
        instance = GraphInstance(graph_key=key, state="WARMING")
        self._graphs[digest_key] = instance
        return instance

    def invalidate_mismatched(
        self,
        *,
        compile_backend: str | None = None,
        compile_options: Mapping[str, Any] | None = None,
        kv_layout_id: str | None = None,
        page_size_tokens: int | None = None,
        reason: str = "GRAPH_KEY_CHANGED",
    ) -> int:
        """Invalidate and destroy cached GraphInstances whose GraphKey context changed."""
        if compile_backend is not None:
            avail, resolved, unavail_reason = check_compile_backend_availability(
                self.device, requested_backend=compile_backend
            )
            self.backend_available = avail
            self.requested_backend = resolved
            self.backend_unavailable_reason = unavail_reason
        if compile_options is not None:
            self.compile_options = dict(compile_options)
            self.compile_options_digest = sha256_json(self.compile_options)
        if kv_layout_id is not None:
            self.kv_layout_id = kv_layout_id
        if page_size_tokens is not None:
            self.page_size_tokens = page_size_tokens

        invalidated = 0
        for key_digest, inst in list(self._graphs.items()):
            expected_key = self.build_graph_key(inst.graph_key.token_bucket)
            if expected_key.digest != key_digest:
                inst.invalidate(reason)
                if inst.state == "INVALID":
                    inst.destroy()
                    self._destroyed_count += 1
                    self._graphs.pop(key_digest, None)
                invalidated += 1
        return invalidated

    def invalidate_all(self, reason: str = "EXPLICIT_INVALIDATION") -> int:
        count = 0
        for key_digest, inst in list(self._graphs.items()):
            if inst.state != "DESTROYED":
                inst.invalidate(reason)
                if inst.state == "INVALID":
                    inst.destroy()
                    self._destroyed_count += 1
                    self._graphs.pop(key_digest, None)
                count += 1
        return count

    def _compile_subgraph(self, instance: GraphInstance) -> CompiledPagedMixedSubgraph:
        t0 = perf_counter_ns()
        self.adapter.record_compile_event()
        subgraph = CompiledPagedMixedSubgraph(
            self.spec,
            device=self.device,
            compile_backend=instance.graph_key.compile_backend,
            compile_options=self.compile_options,
        )
        instance.mark_ready(subgraph, compile_duration_ns=perf_counter_ns() - t0)
        return subgraph

    def execute_mixed(
        self,
        incremental: IncrementalDecoder,
        input_ids: Tensor,
        plan: AttentionPlanV2,
        leases: Sequence[PagedWriteLease],
    ) -> tuple[Tensor, GraphInstance]:
        """Execute mixed group through compiled bucket subgraph while KV ops stay outside Dynamo."""
        if self._closed:
            raise ModelError("INVALID_ARGUMENT", "GraphExecutor is closed")
        key = self.build_graph_key(plan.padded_query_tokens)
        instance = self.get_or_create_instance(key)
        if instance.state == "WARMING":
            try:
                self._compile_subgraph(instance)
            except Exception as exc:
                instance.invalidate("COMPILE_FAILED")
                try:
                    cleanup = ImmediateFence()
                    instance.destroy(cleanup)
                    self._destroyed_count += 1
                except Exception:
                    pass
                self._graphs.pop(key.digest, None)
                self.adapter.record_error(f"COMPILE_FAILED:{type(exc).__name__}")
                raise ModelError("EXECUTION_FAILED", f"M7b compile failed: {exc}") from exc

        cur_state: GraphState = instance.state
        if cur_state != "READY" or instance.subgraph is None:
            raise ModelError("EXECUTION_STATE_UNKNOWN", f"GraphInstance is not READY (state={cur_state})")

        instance.begin_inflight()
        try:
            logits = incremental.forward_paged_mixed_compiled(
                input_ids,
                plan,
                leases,
                instance.subgraph,
            )
            return logits, instance
        except Exception as exc:
            instance.invalidate(f"EXECUTION_ERROR:{type(exc).__name__}")
            self.adapter.record_error(f"EXECUTION_ERROR:{type(exc).__name__}")
            try:
                cleanup_fence = ImmediateFence()
                instance.end_inflight(cleanup_fence)
                instance.destroy(cleanup_fence)
                self._destroyed_count += 1
                self._graphs.pop(key.digest, None)
            except Exception:
                pass
            raise

    def record_runtime_error(self, instance: GraphInstance | None, reason: str) -> None:
        self.adapter.record_error(reason)
        if instance is not None:
            instance.invalidate(reason)
            if instance.state == "INVALID":
                instance.destroy()
                self._destroyed_count += 1
                self._graphs.pop(instance.graph_key.digest, None)

    @property
    def stats(self) -> dict[str, Any]:
        return {
            "candidate_mode": self.candidate_mode,
            "candidate_id": self.candidate_id,
            "compile_backend": self.requested_backend,
            "backend_available": self.backend_available,
            "backend_unavailable_reason": self.backend_unavailable_reason,
            "buckets": list(self.buckets),
            "cached_graphs": len(self._graphs),
            "destroyed_graphs": self._destroyed_count,
            "graph_states": {k: inst.state for k, inst in self._graphs.items()},
            "adapter": dict(self.adapter.stats),
        }

    def close(self) -> None:
        if self._closed:
            return
        for key_digest, inst in list(self._graphs.items()):
            inst.destroy()
            self._destroyed_count += 1
            self._graphs.pop(key_digest, None)
        self._closed = True
