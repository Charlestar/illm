"""Reopen pinned CPU development output before assembling decode archives."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import islice
import os
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast

from illm.canonical import canonical_json_bytes, sha256_bytes
from illm.policy_cpu_numerical_contract import NumericalEvidenceError, plain_path, strict_json
from illm.policy_tensor_evidence import EvidenceError, TensorPack, _read_small_file
from illm.reference_qualification import _digest, _fs
from illm.sampling import SamplingSpec
from illm.stateful_policy_gpu_process_records import WORKER_SLOTS


_SCOPE = "cpu-development"
_SLOTS = {"-".join(slot): slot for slot in WORKER_SLOTS}
_SAMPLING_DIGEST = SamplingSpec(actual_seed=7).digest
_METADATA_LIMIT = 4 * 1024**2
_RECEIPT_FIELDS = {"scope", "slot_id", "case_count", "pack_manifest_sha256", "cases_sha256"}
_ENVELOPE_FIELDS = {"schema_version", "scope", "slot_id", "cases"}
_CASE_FIELDS = {"case_id", "input_digest", "sampling_spec_digest", "paths"}
_CANDIDATE_ROLES = frozenset({"B", "C"})


@dataclass(frozen=True, slots=True)
class CpuWorkerOutput:
    root: Path
    slot_id: str
    runtime_dtype: str
    phase: str
    role: str
    cases_sha256: str
    cases: tuple[dict[str, Any], ...]
    pack_manifest_sha256: Mapping[str, str]


def _closed(value: object, fields: set[str], label: str) -> dict[str, Any]:
    if type(value) is not dict or value.keys() != fields:
        raise EvidenceError(f"CPU worker output: {label} fields differ")
    return cast(dict[str, Any], value)


def _case_rows(
    value: object, case_ids: tuple[str, ...], *, native: bool, primary: bool,
) -> tuple[dict[str, Any], ...]:
    if type(value) is not list or len(value) != len(case_ids):
        raise EvidenceError("CPU worker output: case inventory differs")
    fields = _CASE_FIELDS | ({"d_steps"} if native else {"forced_paths"} if primary else set())
    roles = {"A"} if native else set(_CANDIDATE_ROLES)
    cases = []
    for raw, case_id in zip(value, case_ids, strict=True):
        row = _closed(raw, fields, "case")
        if (row["case_id"] != case_id or not _digest(row["input_digest"])
                or row["sampling_spec_digest"] != _SAMPLING_DIGEST):
            raise EvidenceError("CPU worker output: case order, input or sampling identity differs")
        _closed(row["paths"], roles, "case paths")
        if native and type(row["d_steps"]) is not list:
            raise EvidenceError("CPU worker output: native history must be an array")
        if not native and primary:
            _closed(row["forced_paths"], roles, "forced paths")
        cases.append(row)
    return tuple(cases)


def _check_pack_scope(
    pack: TensorPack, *, component: str, roles: frozenset[str], case_ids: tuple[str, ...], dtype: str,
) -> None:
    expected = {(role, case_id) for role in roles for case_id in case_ids}
    observed = set()
    steps = {f"{index:03d}" for index in range(2 if component.startswith("per-op") else 8)}
    for identifier, record in pack.records.items():
        parts = identifier.split("/")
        if len(parts) != 5:
            raise EvidenceError(f"CPU worker output: {component} tensor ID structure differs")
        role, case_id, step, operation, position = parts
        identity = role, case_id
        position_valid = position == "full" or (
            len(position) == 3 and position.isascii() and position.isdecimal() and position <= "511"
        )
        if (identity not in expected or step not in steps or not operation or not position_valid
                or record["dtype"] != dtype):
            raise EvidenceError(f"CPU worker output: {component} tensor scope differs")
        observed.add(identity)
    if observed != expected:
        raise EvidenceError(f"CPU worker output: {component} case and path-role coverage differs")


def open_cpu_worker_output(
    root: Path, *, expected_slot_id: str, receipt: Mapping[str, object],
) -> CpuWorkerOutput:
    """Read an isolated worker directory using its caller-supplied byte pins."""
    if expected_slot_id not in _SLOTS:
        raise EvidenceError("CPU worker output: unknown expected slot")
    dtype, phase, role = _SLOTS[expected_slot_id]
    primary = phase == "primary"
    native = role == "native"
    case_ids = tuple(f"fixed-greedy-{index:02d}" for index in range(20 if primary else 1))
    base = "decode" if primary else "reproduction"
    per_op = "per-op" if primary else "per-op-reproduction"
    component_roles = {
        base: frozenset({"A", "D-native"}) if native else _CANDIDATE_ROLES,
        per_op: frozenset({"D-native"}) if native else _CANDIDATE_ROLES,
    }
    if primary:
        component_roles["compatibility"] = frozenset({"A"}) if native else _CANDIDATE_ROLES
    if (not isinstance(receipt, Mapping) or receipt.keys() != _RECEIPT_FIELDS
            or receipt["scope"] != _SCOPE or receipt["slot_id"] != expected_slot_id
            or type(receipt["case_count"]) is not int or receipt["case_count"] != len(case_ids)
            or not _digest(receipt["cases_sha256"])):
        raise EvidenceError("CPU worker output: receipt fields, scope, slot or case coverage differ")
    cases_pin = cast(str, receipt["cases_sha256"])
    pins = _closed(receipt["pack_manifest_sha256"], set(component_roles), "pack pins")
    if any(not _digest(pin) for pin in pins.values()):
        raise EvidenceError("CPU worker output: expected pack manifest byte pins are invalid")
    try:
        checked = plain_path(_fs(Path(os.path.abspath(root))))
        names = {"cases.json", *component_roles}
        if not checked.is_dir() or {item.name for item in islice(checked.iterdir(), len(names) + 1)} != names:
            raise EvidenceError("CPU worker output: root inventory differs")
        raw = _read_small_file(checked / "cases.json", _METADATA_LIMIT)
        if sha256_bytes(raw) != cases_pin:
            raise EvidenceError("CPU worker output: case metadata bytes differ from the pin")
        envelope = _closed(strict_json(raw, label="CPU worker case metadata"), _ENVELOPE_FIELDS, "case metadata")
    except (OSError, NumericalEvidenceError) as exc:
        raise EvidenceError(f"CPU worker output: cannot read case metadata: {exc}") from exc
    if (canonical_json_bytes(envelope) + b"\n" != raw
            or type(envelope["schema_version"]) is not int or envelope["schema_version"] != 1
            or envelope["scope"] != _SCOPE or envelope["slot_id"] != expected_slot_id):
        raise EvidenceError("CPU worker output: case metadata encoding, schema, scope or slot differs")
    cases = _case_rows(envelope["cases"], case_ids, native=native, primary=primary)
    for component, roles in component_roles.items():
        _check_pack_scope(
            TensorPack.open_native(checked / component, expected_manifest_sha256=pins[component]),
            component=component, roles=roles, case_ids=case_ids, dtype=dtype,
        )
    return CpuWorkerOutput(
        checked, expected_slot_id, dtype, phase, role, cases_pin, cases,
        MappingProxyType(dict(pins)),
    )
