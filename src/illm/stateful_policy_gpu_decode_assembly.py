"""Join pinned CPU worker outputs into numerical archives for offline replay."""

from __future__ import annotations

from collections.abc import Mapping
from itertools import combinations
import os
from pathlib import Path
from typing import Any

from illm.canonical import canonical_json_bytes, sha256_bytes
from illm.model.spec import SupportedModelSpec
from illm.policy_cpu_numerical_contract import plain_path, write_json_exclusive
from illm.policy_inputs import REAL_SUITE_DIGEST
from illm.policy_tensor_evidence import (
    EvidenceError,
    _MAX_MANIFEST_BYTES,
    _NATIVE_MAX_DATA_BYTES,
    _NATIVE_MAX_INDEX_BYTES,
    _open_regular_file,
)
from illm.reference_qualification import SOURCE_FIELDS, _digest, _fs
from illm.stateful_policy_decode_archive import (
    ARCHIVE_KIND,
    COMPATIBILITY_ARCHIVE_KIND,
    PER_OP_ARCHIVE_KIND,
    PER_OP_REPRODUCTION_ARCHIVE_KIND,
    REPRODUCTION_ARCHIVE_KIND,
    _CASE_FIELDS,
    verify_policy_real_decode_archive,
)
from illm.stateful_policy_gate_contract import INPUT_MANIFEST_DIGEST, PROTOCOL_SHA256, REAL_POLICY_MODEL_AUTHORITIES
from illm.stateful_policy_gpu_process_records import WORKER_SLOTS
from illm.stateful_policy_gpu_worker_intake import CpuWorkerOutput, open_cpu_worker_output


_COMPONENT_KINDS = {
    "decode": ARCHIVE_KIND,
    "reproduction": REPRODUCTION_ARCHIVE_KIND,
    "per-op": PER_OP_ARCHIVE_KIND,
    "compatibility": COMPATIBILITY_ARCHIVE_KIND,
    "per-op-reproduction": PER_OP_REPRODUCTION_ARCHIVE_KIND,
}
_FILE_LIMITS = {
    "data.bin": _NATIVE_MAX_DATA_BYTES,
    "index.jsonl": _NATIVE_MAX_INDEX_BYTES,
    "manifest.json": _MAX_MANIFEST_BYTES,
    "COMPLETE": _MAX_MANIFEST_BYTES,
}


def _case_rows(native: CpuWorkerOutput, candidate: CpuWorkerOutput) -> list[dict[str, Any]]:
    rows = []
    for left, right in zip(native.cases, candidate.cases, strict=True):
        identity = {key: left[key] for key in _CASE_FIELDS}
        if identity != {key: right[key] for key in _CASE_FIELDS}:
            raise EvidenceError("CPU worker case/input/sampling identities differ across roles")
        rows.append({**identity, "paths": {**left["paths"], **right["paths"]}, "d_steps": left["d_steps"]})
    return rows


def _copy_pack(source: Path, destination: Path) -> None:
    destination.mkdir()
    for name, limit in _FILE_LIMITS.items():
        with _open_regular_file(source / name) as reader:
            remaining = os.fstat(reader.fileno()).st_size
            if not 0 < remaining <= limit:
                raise EvidenceError(f"worker pack member size exceeds its limit: {name}")
            with (destination / name).open("xb") as writer:
                while remaining:
                    block = reader.read(min(remaining, 1024 * 1024))
                    if not block:
                        raise EvidenceError(f"worker pack member was truncated: {name}")
                    writer.write(block)
                    remaining -= len(block)
                writer.flush()
                os.fsync(writer.fileno())


def _write_component(
    root: Path, component: str, workers: tuple[CpuWorkerOutput, CpuWorkerOutput], fields: Mapping[str, object],
) -> str:
    root.mkdir()
    pack_pins = {}
    for worker in workers:
        _copy_pack(worker.root / component, root / worker.role)
        pack_pins[worker.role] = worker.pack_manifest_sha256[component]
    manifest = {"schema_version": 1, "report_kind": _COMPONENT_KINDS[component], **fields, "packs": pack_pins}
    write_json_exclusive(root / "manifest.json", manifest)
    return sha256_bytes(canonical_json_bytes(manifest) + b"\n")


def assemble_cpu_decode_archives(
    output: Path, *, slots: Mapping[str, tuple[Path, Mapping[str, object]]],
    spec: SupportedModelSpec, weight_manifest_digest: str, source_identity: Mapping[str, str],
    environment_manifest_digest: str, input_path: Path, v01_release_root: Path,
) -> dict[str, Any]:
    """Assemble one dtype's five components and replay all of them offline.

    The worker receipts and the supplied source/model/environment identities
    are external pins. Pack bytes are copied unchanged. A structurally valid
    numerical failure is kept in the CPU development receipt. During assembly
    the INCOMPLETE marker stays in place until the receipt is written.
    """
    dtype = spec.runtime_dtype
    if REAL_POLICY_MODEL_AUTHORITIES.get(dtype) != (spec.spec_id, weight_manifest_digest):
        raise EvidenceError("CPU decode assembly model or weights differ from the pinned native profile")
    source = dict(source_identity)
    if set(source) != SOURCE_FIELDS or not all(_digest(pin) for pin in (*source.values(), environment_manifest_digest)):
        raise EvidenceError("CPU decode assembly requires source and environment pins")
    expected = tuple((phase, role) for slot_dtype, phase, role in WORKER_SLOTS if slot_dtype == dtype)
    slot_ids = {(phase, role): f"{dtype}-{phase}-{role}" for phase, role in expected}
    if set(slots) != set(slot_ids.values()):
        raise EvidenceError("CPU decode assembly requires exactly four matching worker slots")
    output = plain_path(_fs(Path(os.path.abspath(output))))
    if output.exists() or not output.parent.is_dir():
        raise EvidenceError("CPU decode assembly requires a new output with an existing parent")
    input_path = plain_path(_fs(Path(os.path.abspath(input_path))))
    v01_release_root = plain_path(_fs(Path(os.path.abspath(v01_release_root))))
    workers = {}
    for key, slot_id in slot_ids.items():
        root, receipt = slots[slot_id]
        workers[key] = open_cpu_worker_output(root, expected_slot_id=slot_id, receipt=receipt)
    roots = [output, v01_release_root, *(worker.root for worker in workers.values())]
    if any(left.is_relative_to(right) or right.is_relative_to(left) for left, right in combinations(roots, 2)):
        raise EvidenceError("CPU decode assembly output, release and worker roots must be separate")

    native, candidate = workers["primary", "native"], workers["primary", "candidate"]
    primary = (native, candidate)
    repeated = (workers["reproduction", "native"], workers["reproduction", "candidate"])
    rows = _case_rows(*primary)
    repeated_row, = _case_rows(*repeated)
    forced = [{**{key: row[key] for key in _CASE_FIELDS}, "paths": row["forced_paths"]} for row in candidate.cases]
    bindings = {
        "protocol_sha256": PROTOCOL_SHA256, "runtime_dtype": dtype, "model_spec_id": spec.spec_id,
        "weight_manifest_digest": weight_manifest_digest, "source_identity": source,
        "environment_manifest_digest": environment_manifest_digest,
    }
    output.mkdir()
    marker = output / "INCOMPLETE"
    write_json_exclusive(marker, {"scope": "cpu-development", "runtime_dtype": dtype})
    pins: dict[str, str] = {}
    pins["decode"] = _write_component(output / "decode", "decode", primary, {
        **bindings, "input_manifest_digest": INPUT_MANIFEST_DIGEST, "real_suite_digest": REAL_SUITE_DIGEST,
        "model_spec": spec.to_dict(), "cases": rows,
    })
    companion = {**bindings, "primary_manifest_sha256": pins["decode"]}
    pins["reproduction"] = _write_component(
        output / "reproduction", "reproduction", repeated, {**companion, "case": repeated_row},
    )
    pins["per-op"] = _write_component(output / "per-op", "per-op", primary, companion)
    pins["compatibility"] = _write_component(
        output / "compatibility", "compatibility", primary, {**companion, "cases": forced},
    )
    pins["per-op-reproduction"] = _write_component(output / "per-op-reproduction", "per-op-reproduction", repeated, {
        **companion, "primary_per_op_manifest_sha256": pins["per-op"],
        "decode_reproduction_manifest_sha256": pins["reproduction"],
    })
    readback = verify_policy_real_decode_archive(
        output / "decode", manifest_sha256=pins["decode"], input_path=input_path, v01_release_root=v01_release_root,
        expected_source_identity=source, expected_environment_manifest_digest=environment_manifest_digest,
        expected_runtime_dtype=dtype,
        reproduction_root=output / "reproduction", reproduction_manifest_sha256=pins["reproduction"],
        per_op_root=output / "per-op", per_op_manifest_sha256=pins["per-op"],
        compatibility_root=output / "compatibility", compatibility_manifest_sha256=pins["compatibility"],
        per_op_reproduction_root=output / "per-op-reproduction", per_op_reproduction_manifest_sha256=pins["per-op-reproduction"],
    )
    result = {
        "schema_version": 1, "scope": "cpu-development", "runtime_dtype": dtype, "manifest_sha256": pins,
        "worker_receipts": {
            worker.slot_id: {
                "cases_sha256": worker.cases_sha256, "pack_manifest_sha256": dict(worker.pack_manifest_sha256),
            }
            for worker in workers.values()
        },
        "readback": readback,
    }
    write_json_exclusive(output / "assembly.json", result)
    marker.unlink()
    return result
