"""Native tensor serialization shared by the candidate and oracle workers."""

from __future__ import annotations

import sys

import torch
from torch import Tensor

from illm.policy_tensor_evidence import EvidenceError, TensorPackWriter


_NATIVE_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}


def write_native_tensor(
    writer: TensorPackWriter, tensor_id: str, tensor: Tensor, runtime_dtype: str,
) -> None:
    """Write dense storage bits in C order without a numerical conversion."""
    if sys.byteorder != "little":
        raise EvidenceError("native tensor evidence requires a little-endian host")
    if (
        tensor.dtype != _NATIVE_DTYPES.get(runtime_dtype)
        or tensor.layout != torch.strided
        or tensor.ndim == 0
        or tensor.numel() == 0
    ):
        raise EvidenceError(f"native tensor dtype or layout differs: {tensor_id}")
    value = tensor.detach().cpu().contiguous()
    writer.write_tensor(tensor_id, runtime_dtype, tuple(value.shape), value.view(torch.uint8).numpy().tobytes())
