"""Read and write externally pinned CPU worker launch requests without a tensor runtime."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast

from illm.canonical import canonical_json_bytes, sha256_bytes
from illm.policy_cpu_numerical_contract import NumericalEvidenceError, plain_path, strict_json, write_json_exclusive
from illm.policy_tensor_evidence import EvidenceError, _read_small_file
from illm.reference_qualification import _digest, _fs
from illm.stateful_policy_gpu_worker import WorkerCase, _FIXED_CASE_IDS, _SLOTS


CPU_WORKER_SCOPE = "cpu-development"
_MAX_REQUEST_BYTES = 256 * 1024
_MAX_PATH_CHARS = 4096
_MAX_CONTEXT_TOKENS = 512
_MAX_NEW_TOKENS = 8
_MAX_TOKEN_ID = (1 << 31) - 1
_REQUEST_FIELDS = {
    "schema_version", "scope", "slot_id", "runtime_dtype", "phase", "role", "project_root", "output", "model",
    "model_spec_id", "weight_manifest_digest", "cases", "a_outputs", "b_outputs",
}
_CASE_FIELDS = {"case_id", "input_token_ids", "max_new_tokens"}


@dataclass(frozen=True, slots=True)
class CpuWorkerRequest:
    slot_id: str
    project_root: Path
    output: Path
    model: str
    model_spec_id: str
    weight_manifest_digest: str
    cases: tuple[WorkerCase, ...]
    a_outputs: Mapping[str, tuple[int, ...]] | None = None
    b_outputs: Mapping[str, tuple[int, ...]] | None = None

    @property
    def runtime_dtype(self) -> str:
        return _SLOTS[self.slot_id][0]

    @property
    def phase(self) -> str:
        return _SLOTS[self.slot_id][1]

    @property
    def role(self) -> str:
        return _SLOTS[self.slot_id][2]


def _closed(value: object, fields: set[str], label: str) -> dict[str, Any]:
    if type(value) is not dict or value.keys() != fields:
        raise EvidenceError(f"CPU worker request: {label} fields differ")
    return cast(dict[str, Any], value)


def _absolute_path(value: object, label: str) -> Path:
    if not isinstance(value, str) or not 1 <= len(value) <= _MAX_PATH_CHARS or any(ord(char) < 32 for char in value):
        raise EvidenceError(f"CPU worker request: {label} must be a bounded absolute path")
    path = Path(value)
    if not path.is_absolute() or ".." in path.parts:
        raise EvidenceError(f"CPU worker request: {label} must be an absolute path without parent traversal")
    return path


def _tokens(value: object, maximum: int, label: str) -> tuple[int, ...]:
    if (type(value) is not list or not 1 <= len(value) <= maximum
            or any(type(token) is not int or not 0 <= token <= _MAX_TOKEN_ID for token in value)):
        raise EvidenceError(f"CPU worker request: {label} tokens are outside the wire bounds")
    return tuple(value)


def _cases(value: object, phase: str) -> tuple[WorkerCase, ...]:
    case_ids = _FIXED_CASE_IDS if phase == "primary" else _FIXED_CASE_IDS[:1]
    if type(value) is not list or len(value) != len(case_ids):
        raise EvidenceError("CPU worker request: fixed case coverage differs")
    cases = []
    for raw, case_id in zip(value, case_ids, strict=True):
        row = _closed(raw, _CASE_FIELDS, "case")
        maximum = row["max_new_tokens"]
        if row["case_id"] != case_id or type(maximum) is not int or not 1 <= maximum <= _MAX_NEW_TOKENS:
            raise EvidenceError("CPU worker request: fixed case order or generation bound differs")
        tokens = _tokens(row["input_token_ids"], _MAX_CONTEXT_TOKENS - maximum, "input")
        cases.append(WorkerCase(case_id, tokens, maximum))
    return tuple(cases)


def _histories(
    value: object, *, required: bool, cases: tuple[WorkerCase, ...], label: str,
) -> Mapping[str, tuple[int, ...]] | None:
    if not required:
        if value is not None:
            raise EvidenceError(f"CPU worker request: {label} histories are forbidden for the slot")
        return None
    rows = _closed(value, {case.case_id for case in cases}, f"{label} histories")
    return MappingProxyType({
        case.case_id: _tokens(rows[case.case_id], case.max_new_tokens, label) for case in cases
    })


def _decode_request(value: object, expected_slot_id: str) -> CpuWorkerRequest:
    row = _closed(value, _REQUEST_FIELDS, "envelope")
    dtype, phase, role = _SLOTS[expected_slot_id]
    if (type(row["schema_version"]) is not int or row["schema_version"] != 1 or row["scope"] != CPU_WORKER_SCOPE
            or (row["slot_id"], row["runtime_dtype"], row["phase"], row["role"]) != (expected_slot_id, dtype, phase, role)):
        raise EvidenceError("CPU worker request: schema, scope or slot identity differs")
    if not _digest(row["model_spec_id"]) or not _digest(row["weight_manifest_digest"]):
        raise EvidenceError("CPU worker request: model spec and weight manifest SHA-256 pins are required")
    cases = _cases(row["cases"], phase)
    a_outputs = _histories(row["a_outputs"], required=role == "candidate" and phase == "primary", cases=cases, label="A")
    b_outputs = _histories(row["b_outputs"], required=role == "native", cases=cases, label="B")
    project_root = _absolute_path(row["project_root"], "project root")
    output = _absolute_path(row["output"], "output")
    model = row["model"]
    try:
        if not plain_path(_fs(project_root)).is_dir():
            raise EvidenceError("CPU worker request: project root must be an existing ordinary directory")
        checked_output = plain_path(_fs(output))
        if checked_output.exists() or not checked_output.parent.is_dir():
            raise EvidenceError("CPU worker request: output must be new under an existing ordinary directory")
        if model != "fixture:tiny-decoder":
            profile = _absolute_path(model, "local model profile")
            if not plain_path(_fs(profile)).is_file():
                raise EvidenceError("CPU worker request: model profile must be an existing ordinary file")
    except (OSError, NumericalEvidenceError) as exc:
        raise EvidenceError(f"CPU worker request: cannot verify filesystem paths: {exc}") from exc
    return CpuWorkerRequest(
        expected_slot_id, project_root, output, model, row["model_spec_id"], row["weight_manifest_digest"],
        cases, a_outputs, b_outputs,
    )


def _history_json(value: Mapping[str, tuple[int, ...]] | None) -> dict[str, list[int]] | None:
    return None if value is None else {case_id: list(tokens) for case_id, tokens in value.items()}


def write_cpu_worker_request(path: Path, request: CpuWorkerRequest) -> str:
    """Exclusively write a closed CPU request and return its file SHA-256."""
    if request.slot_id not in _SLOTS:
        raise EvidenceError("CPU worker request: unknown slot")
    payload = {
        "schema_version": 1, "scope": CPU_WORKER_SCOPE, "slot_id": request.slot_id,
        "runtime_dtype": request.runtime_dtype, "phase": request.phase, "role": request.role,
        "project_root": str(request.project_root), "output": str(request.output), "model": request.model,
        "model_spec_id": request.model_spec_id, "weight_manifest_digest": request.weight_manifest_digest,
        "cases": [{"case_id": case.case_id, "input_token_ids": list(case.input_token_ids),
                   "max_new_tokens": case.max_new_tokens} for case in request.cases],
        "a_outputs": _history_json(request.a_outputs), "b_outputs": _history_json(request.b_outputs),
    }
    validated = _decode_request(payload, request.slot_id)
    if _fs(path) == _fs(validated.output):
        raise EvidenceError("CPU worker request: request file and output must be separate")
    raw = canonical_json_bytes(payload) + b"\n"
    if len(raw) > _MAX_REQUEST_BYTES:
        raise EvidenceError("CPU worker request: request exceeds the wire byte limit")
    write_json_exclusive(_fs(path), payload)
    return sha256_bytes(raw)


def load_cpu_worker_request(path: Path, *, expected_sha256: str, expected_slot_id: str) -> CpuWorkerRequest:
    """Read an ordinary canonical request file using an external slot and byte pin."""
    if expected_slot_id not in _SLOTS or not _digest(expected_sha256):
        raise EvidenceError("CPU worker request: a known expected slot and request SHA-256 are required")
    try:
        raw = _read_small_file(_fs(path), _MAX_REQUEST_BYTES)
        if sha256_bytes(raw) != expected_sha256:
            raise EvidenceError("CPU worker request: request bytes differ from the external SHA-256")
        payload = strict_json(raw, label="CPU worker request")
    except (OSError, NumericalEvidenceError) as exc:
        raise EvidenceError(f"CPU worker request: cannot read request: {exc}") from exc
    if canonical_json_bytes(payload) + b"\n" != raw:
        raise EvidenceError("CPU worker request: canonical JSON bytes are required")
    return _decode_request(payload, expected_slot_id)
