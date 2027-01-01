"""Deterministic, immutable V0.2 single-request memory planning."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from illm.kv_cache import KVLayoutSpec, PagedKVLayoutSpec
from illm.kv_cache.layout import DTYPE_BYTES
from illm.model.loader import LoadedModel
from illm.model.spec import ModelError, digest


def _align_up(value: int, alignment: int = 256) -> int:
    return ((value + alignment - 1) // alignment) * alignment


@dataclass(frozen=True, slots=True)
class MemoryPlan:
    """Frozen capacity plan derived only from versioned model/config facts."""

    schema_version: int
    model_spec_id: str
    weights_digest: str
    weight_manifest_digest: str
    runtime_dtype: str
    device: str
    kv_mode: str
    kv_layout_id: str
    capacity_tokens: int
    memory_budget_bytes: int
    weights_bytes: int
    kv_bytes: int
    activation_bytes: int
    workspace_bytes: int
    io_bytes: int
    telemetry_bytes: int
    headroom_bytes: int
    required_bytes: int
    max_active_sequences: int = 1
    page_size_tokens: int | None = None
    max_kv_pages: int | None = None
    candidate_workspace_bytes: int = 0

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ModelError("INVALID_MODEL_CONFIG", "unsupported MemoryPlan schema")
        if type(self.max_active_sequences) is not int or self.max_active_sequences < 1:
            raise ModelError("INVALID_ARGUMENT", "MemoryPlan max_active_sequences must be a positive integer", field="max_active_sequences")
        if self.kv_mode not in {"none", "contiguous", "paged"}:
            raise ModelError("INVALID_ARGUMENT", "MemoryPlan kv_mode must be none, contiguous, or paged")
        if self.kv_mode == "paged":
            if type(self.page_size_tokens) is not int or self.page_size_tokens < 1:
                raise ModelError("INVALID_ARGUMENT", "MemoryPlan page_size_tokens must be a positive integer", field="page_size_tokens")
            if type(self.max_kv_pages) is not int or self.max_kv_pages < 1:
                raise ModelError("INVALID_ARGUMENT", "MemoryPlan max_kv_pages must be a positive integer", field="max_kv_pages")
        else:
            if self.page_size_tokens is not None or self.max_kv_pages is not None:
                raise ModelError("INVALID_ARGUMENT", "page_size_tokens and max_kv_pages require kv_mode='paged'")
        if (
            self.runtime_dtype not in DTYPE_BYTES
            or not isinstance(self.device, str)
            or not self.device
            or not isinstance(self.kv_layout_id, str)
            or not self.kv_layout_id
        ):
            raise ModelError("INVALID_MODEL_CONFIG", "MemoryPlan dtype/device binding is invalid")
        for field in ("model_spec_id", "weights_digest", "weight_manifest_digest"):
            value = getattr(self, field)
            if not isinstance(value, str) or len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
                raise ModelError("INVALID_MODEL_CONFIG", f"MemoryPlan {field} is not a SHA-256 identity", field=field)
        for field in (
            "capacity_tokens",
            "memory_budget_bytes",
            "weights_bytes",
            "activation_bytes",
            "workspace_bytes",
            "io_bytes",
            "telemetry_bytes",
            "headroom_bytes",
            "required_bytes",
        ):
            value = getattr(self, field)
            minimum = 1 if field in {"capacity_tokens", "memory_budget_bytes", "weights_bytes", "required_bytes"} else 0
            if type(value) is not int or value < minimum:
                raise ModelError("INVALID_MODEL_CONFIG", f"MemoryPlan {field} is invalid", field=field)
        if type(self.kv_bytes) is not int or self.kv_bytes < 0:
            raise ModelError("INVALID_MODEL_CONFIG", "MemoryPlan kv_bytes is invalid", field="kv_bytes")
        if type(self.candidate_workspace_bytes) is not int or self.candidate_workspace_bytes < 0:
            raise ModelError(
                "INVALID_MODEL_CONFIG",
                "MemoryPlan candidate_workspace_bytes is invalid",
                field="candidate_workspace_bytes",
            )
        components = (
            self.weights_bytes
            + self.kv_bytes
            + self.activation_bytes
            + self.workspace_bytes
            + self.candidate_workspace_bytes
            + self.io_bytes
            + self.telemetry_bytes
            + self.headroom_bytes
        )
        if self.required_bytes != components:
            raise ModelError("INVALID_MODEL_CONFIG", "MemoryPlan total differs from component sum")

    @property
    def fits_budget(self) -> bool:
        return self.required_bytes <= self.memory_budget_bytes

    def require_admission(self, requested_tokens: int) -> None:
        if type(requested_tokens) is not int or requested_tokens < 1:
            raise ModelError("INVALID_ARGUMENT", "requested token capacity must be a positive integer")
        if requested_tokens > self.capacity_tokens:
            raise ModelError(
                "RESOURCE_EXHAUSTED",
                "request exceeds precomputed MemoryPlan token capacity",
                field="capacity_tokens",
            )
        if not self.fits_budget:
            raise ModelError(
                "RESOURCE_EXHAUSTED",
                "precomputed MemoryPlan exceeds configured memory budget",
                field="memory_budget_bytes",
            )

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        if self.max_active_sequences == 1:
            value.pop("max_active_sequences")
        if self.page_size_tokens is None:
            value.pop("page_size_tokens")
        if self.max_kv_pages is None:
            value.pop("max_kv_pages")
        if self.candidate_workspace_bytes == 0:
            value.pop("candidate_workspace_bytes")
        return value

    @property
    def digest(self) -> str:
        return digest(self.to_dict())


def build_memory_plan(
    loaded: LoadedModel,
    kv_mode: str,
    capacity: int,
    memory_budget_bytes: int,
    *,
    device: str | None = None,
    telemetry_bytes: int = 1024 * 1024,
    max_active_sequences: int = 1,
    max_step_tokens: int | None = None,
    page_size_tokens: int | None = None,
    max_kv_pages: int | None = None,
    candidate_workspace_bytes: int = 0,
) -> MemoryPlan:
    """Build a plan without consulting allocator or live free-memory state."""

    spec = loaded.spec
    manifest = loaded.weight_manifest
    if kv_mode not in {"none", "contiguous", "paged"}:
        raise ModelError("INVALID_ARGUMENT", "kv_mode must be none, contiguous, or paged", field="kv_mode")
    if kv_mode != "paged" and (page_size_tokens is not None or max_kv_pages is not None):
        raise ModelError("INVALID_ARGUMENT", "page_size_tokens and max_kv_pages require kv_mode='paged'")
    if type(max_active_sequences) is not int or max_active_sequences < 1:
        raise ModelError("INVALID_ARGUMENT", "max_active_sequences must be a positive integer", field="max_active_sequences")
    if max_step_tokens is not None and (type(max_step_tokens) is not int or max_step_tokens < 1):
        raise ModelError("INVALID_ARGUMENT", "max_step_tokens must be a positive integer or None", field="max_step_tokens")
    if type(candidate_workspace_bytes) is not int or candidate_workspace_bytes < 0:
        raise ModelError(
            "INVALID_ARGUMENT",
            "candidate_workspace_bytes must be a nonnegative integer",
            field="candidate_workspace_bytes",
        )
    if kv_mode == "paged":
        eff_page_size: int | None = 16 if page_size_tokens is None else page_size_tokens
        if type(eff_page_size) is not int or eff_page_size < 1:
            raise ModelError("INVALID_ARGUMENT", "page_size_tokens must be a positive integer", field="page_size_tokens")
        if max_kv_pages is not None and (type(max_kv_pages) is not int or max_kv_pages < 1):
            raise ModelError("INVALID_ARGUMENT", "max_kv_pages must be a positive integer", field="max_kv_pages")
    else:
        eff_page_size = None
    if type(capacity) is not int or not 1 <= capacity <= min(loaded.max_context_tokens, spec.max_position_embeddings):
        raise ModelError("INVALID_ARGUMENT", "MemoryPlan capacity is outside model context contract", field="capacity")
    if type(memory_budget_bytes) is not int or memory_budget_bytes < 1:
        raise ModelError("INVALID_ARGUMENT", "memory budget must be a positive integer", field="memory_budget_bytes")
    if type(telemetry_bytes) is not int or telemetry_bytes < 0:
        raise ModelError("INVALID_ARGUMENT", "telemetry bytes must be a nonnegative integer", field="telemetry_bytes")
    loaded_device = str(loaded.reference.canonical_weight("model.embed_tokens.weight").device)
    if device is None:
        device = loaded_device
    if not isinstance(device, str) or not device:
        raise ModelError("INVALID_ARGUMENT", "device binding must be a nonempty string", field="device")
    if device != loaded_device:
        raise ModelError("INVALID_ARGUMENT", "MemoryPlan device differs from loaded model device", field="device")
    weights_digest = manifest.get("weights_digest")
    manifest_digest = manifest.get("manifest_digest")
    storages = manifest.get("storages")
    if (
        not isinstance(weights_digest, str)
        or not isinstance(manifest_digest, str)
        or not isinstance(storages, list)
        or not storages
        or manifest.get("spec_id") != spec.spec_id
        or manifest.get("runtime_dtype") != spec.runtime_dtype
        or manifest.get("finalized") is not True
        or manifest_digest != digest({key: value for key, value in manifest.items() if key != "manifest_digest"})
    ):
        raise ModelError("INVALID_WEIGHTS", "weight manifest cannot bind a MemoryPlan")
    weights_bytes = 0
    for storage in storages:
        if not isinstance(storage, dict) or type(storage.get("final_storage_bytes")) is not int or storage["final_storage_bytes"] < 1:
            raise ModelError("INVALID_WEIGHTS", "weight storage byte count is invalid")
        weights_bytes += storage["final_storage_bytes"]
    recomputed_weights_digest = digest(
        [
            {
                "name": storage.get("canonical_name"),
                "shape": storage.get("shape"),
                "source_dtype": storage.get("source_dtype"),
                "checksum": storage.get("checksum"),
            }
            for storage in storages
        ]
    )
    if recomputed_weights_digest != weights_digest:
        raise ModelError("INVALID_WEIGHTS", "weight manifest weights digest is invalid")

    dtype_bytes = DTYPE_BYTES[spec.runtime_dtype]

    # Conservative tensor-live-set planning for both full-context and cached
    # eager paths. Python loop locals can retain the preceding layer's tensors
    # until reassignment, and softmax/norm temporaries use FP32 even with FP16
    # weights. These are planned bytes, not measured allocator/free-memory facts.
    # CUDA library/internal allocator overhead is covered separately by fixed
    # workspace plus explicit headroom, never inferred from currently free VRAM.
    calculation_bytes = max(dtype_bytes, 4)
    vector_elements = capacity * (
        16 * spec.hidden_size
        + 8 * spec.intermediate_size
        + 4 * (spec.num_attention_heads + 2 * spec.num_kv_heads) * spec.head_dim
    )
    attention_elements = 16 * spec.num_attention_heads * capacity * capacity
    if max_active_sequences == 1:
        activation_bytes = _align_up((vector_elements + attention_elements) * calculation_bytes + 4 * capacity * capacity)
        workspace_bytes = _align_up(
            max(
                8 * spec.num_attention_heads * capacity * capacity * 4,
                4 * capacity * spec.intermediate_size * calculation_bytes,
                64 * 1024 * 1024 if device.startswith("cuda") else 1024 * 1024,
            )
        )
        # Reference forward materializes [1,T,V], not only the final [V]. Include
        # two whole logits buffers plus the exported final-row FP32/host scalars.
        io_bytes = _align_up(2 * capacity * 8 + 2 * capacity * spec.vocab_size * dtype_bytes + 64 * spec.vocab_size)
        telemetry_bytes = max(telemetry_bytes, capacity * 64 * 1024) if telemetry_bytes else 0
    else:
        step_tokens = capacity if max_step_tokens is None else max(capacity, max_step_tokens)
        activation_bytes = _align_up(
            max_active_sequences * ((vector_elements + attention_elements) * calculation_bytes + 4 * capacity * capacity)
        )
        workspace_bytes = _align_up(
            max(
                max_active_sequences * 8 * spec.num_attention_heads * capacity * capacity * 4,
                max_active_sequences * 4 * capacity * spec.intermediate_size * calculation_bytes,
                64 * 1024 * 1024 if device.startswith("cuda") else 1024 * 1024,
            )
        )
        io_bytes = _align_up(
            2 * max_active_sequences * capacity * 8
            + 2 * step_tokens * spec.vocab_size * dtype_bytes
            + 64 * max_active_sequences * spec.vocab_size
        )
        telemetry_bytes = max(telemetry_bytes, max_active_sequences * capacity * 64 * 1024) if telemetry_bytes else 0

    non_kv_subtotal = (
        weights_bytes
        + activation_bytes
        + workspace_bytes
        + candidate_workspace_bytes
        + io_bytes
        + telemetry_bytes
    )
    resolved_max_kv_pages: int | None = None
    if kv_mode == "contiguous":
        kv_layout = KVLayoutSpec.for_model(spec, device=device, capacity=capacity)
        kv_layout_id = kv_layout.layout_id
        kv_bytes = kv_layout.reserved_bytes * max_active_sequences
    elif kv_mode == "paged":
        assert eff_page_size is not None
        bytes_per_page = 2 * spec.num_layers * spec.num_kv_heads * eff_page_size * spec.head_dim * dtype_bytes
        if max_kv_pages is None:
            non_kv_headroom = _align_up((non_kv_subtotal + 9) // 10)
            remaining = memory_budget_bytes - (non_kv_subtotal + non_kv_headroom)
            if remaining < bytes_per_page:
                raise ModelError(
                    "RESOURCE_EXHAUSTED",
                    "memory budget leaves insufficient room for even one KV page",
                    field="max_kv_pages",
                )
            pages = max(1, (memory_budget_bytes * 10 // 11 - non_kv_subtotal) // bytes_per_page + 2)
            pages = min(pages, remaining // bytes_per_page)
            while pages >= 1:
                cand_subtotal = non_kv_subtotal + pages * bytes_per_page
                cand_total = cand_subtotal + _align_up((cand_subtotal + 9) // 10)
                if cand_total <= memory_budget_bytes:
                    break
                pages -= 1
            if pages < 1:
                raise ModelError(
                    "RESOURCE_EXHAUSTED",
                    "memory budget leaves insufficient room for even one KV page",
                    field="max_kv_pages",
                )
            resolved_max_kv_pages = pages
        else:
            resolved_max_kv_pages = max_kv_pages
        paged_layout = PagedKVLayoutSpec.for_model(
            spec,
            device=device,
            page_size_tokens=eff_page_size,
            num_pages=resolved_max_kv_pages,
        )
        kv_layout_id = paged_layout.layout_id
        kv_bytes = paged_layout.reserved_bytes
    else:
        kv_layout_id = spec.kv_layout_id
        kv_bytes = 0

    subtotal = non_kv_subtotal + kv_bytes
    headroom_bytes = _align_up((subtotal + 9) // 10)
    required_bytes = subtotal + headroom_bytes
    return MemoryPlan(
        schema_version=1,
        model_spec_id=spec.spec_id,
        weights_digest=weights_digest,
        weight_manifest_digest=manifest_digest,
        runtime_dtype=spec.runtime_dtype,
        device=device,
        kv_mode=kv_mode,
        kv_layout_id=kv_layout_id,
        capacity_tokens=capacity,
        memory_budget_bytes=memory_budget_bytes,
        weights_bytes=weights_bytes,
        kv_bytes=kv_bytes,
        activation_bytes=activation_bytes,
        workspace_bytes=workspace_bytes,
        io_bytes=io_bytes,
        telemetry_bytes=telemetry_bytes,
        headroom_bytes=headroom_bytes,
        required_bytes=required_bytes,
        max_active_sequences=max_active_sequences,
        page_size_tokens=eff_page_size,
        max_kv_pages=resolved_max_kv_pages,
        candidate_workspace_bytes=candidate_workspace_bytes,
    )


def build_candidate_memory_plan(
    loaded: LoadedModel,
    kv_mode: str,
    capacity: int,
    memory_budget_bytes: int,
    *,
    candidate_workspace_bytes: int,
    device: str | None = None,
    telemetry_bytes: int = 1024 * 1024,
    max_active_sequences: int = 1,
    max_step_tokens: int | None = None,
    page_size_tokens: int | None = None,
    max_kv_pages: int | None = None,
    reference_plan: MemoryPlan | None = None,
) -> MemoryPlan:
    """Build a candidate MemoryPlan preserving exact reference KV pages and capacity."""

    ref_plan = reference_plan
    if ref_plan is None:
        ref_plan = build_memory_plan(
            loaded,
            kv_mode,
            capacity,
            memory_budget_bytes,
            device=device,
            telemetry_bytes=telemetry_bytes,
            max_active_sequences=max_active_sequences,
            max_step_tokens=max_step_tokens,
            page_size_tokens=page_size_tokens,
            max_kv_pages=max_kv_pages,
            candidate_workspace_bytes=0,
        )
    cand_plan = build_memory_plan(
        loaded,
        kv_mode,
        capacity,
        memory_budget_bytes,
        device=device,
        telemetry_bytes=telemetry_bytes,
        max_active_sequences=max_active_sequences,
        max_step_tokens=max_step_tokens,
        page_size_tokens=ref_plan.page_size_tokens if kv_mode == "paged" else page_size_tokens,
        max_kv_pages=ref_plan.max_kv_pages if kv_mode == "paged" else max_kv_pages,
        candidate_workspace_bytes=candidate_workspace_bytes,
    )
    if cand_plan.max_kv_pages != ref_plan.max_kv_pages or cand_plan.capacity_tokens != ref_plan.capacity_tokens:
        raise ModelError(
            "RESOURCE_EXHAUSTED",
            "candidate MemoryPlan must preserve reference max_kv_pages and capacity_tokens",
            field="max_kv_pages",
        )
    return cand_plan
