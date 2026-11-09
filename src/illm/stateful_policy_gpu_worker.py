"""Capture per-slot evidence on CPU while the GPU worker remains deferred."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any

from illm.canonical import sha256_bytes, sha256_json
from illm.policy_cpu_numerical_contract import plain_path, write_json_exclusive
from illm.policy_tensor_evidence import EvidenceError, TensorPackWriter
from illm.reference_qualification import _fs
from illm.sampling import SamplingSpec
from illm.stateful_policy_gpu_process_records import WORKER_SLOTS
from illm.stateful_policy_kv_evidence import validate_policy_request_geometry

if TYPE_CHECKING:
    from illm.model.policy import PolicyDecoder
    from illm.model.reference import ReferenceDecoder
    from illm.model.spec import SupportedModelSpec
    from illm.stateful_policy_gpu_native_oracle import NativeOracle


_SLOTS = {"-".join(slot): slot for slot in WORKER_SLOTS}
_FIXED_CASE_IDS = tuple(f"fixed-greedy-{index:02d}" for index in range(20))
_SAMPLING_DIGEST = SamplingSpec(actual_seed=7).digest


@dataclass(frozen=True, slots=True)
class WorkerCase:
    case_id: str
    input_token_ids: tuple[int, ...]
    max_new_tokens: int


def _validate_histories(
    histories: Mapping[str, tuple[int, ...]], cases: tuple[WorkerCase, ...], spec: SupportedModelSpec,
) -> dict[str, tuple[int, ...]]:
    expected = dict(histories)
    if expected.keys() != {case.case_id for case in cases}:
        raise EvidenceError("CPU worker history does not cover the slot cases")
    for case in cases:
        tokens = expected[case.case_id]
        if (type(tokens) is not tuple or not 1 <= len(tokens) <= case.max_new_tokens
                or any(type(token) is not int or not 0 <= token < spec.vocab_size for token in tokens)
                or spec.eos_token_id in tokens[:-1]
                or (len(tokens) < case.max_new_tokens and tokens[-1] != spec.eos_token_id)):
            raise EvidenceError("CPU worker history is not a complete output sequence for its case")
    return expected


def capture_cpu_worker_packs(
    output: Path,
    *,
    slot_id: str,
    cases: Sequence[WorkerCase],
    reference: ReferenceDecoder | None = None,
    oracle: NativeOracle | None = None,
    decoder: PolicyDecoder | None = None,
    a_outputs: Mapping[str, tuple[int, ...]] | None = None,
    b_outputs: Mapping[str, tuple[int, ...]] | None = None,
) -> dict[str, Any]:
    """Write CPU development packs for one role, with caller-supplied cross-role histories.

    D-native follows B's committed history. Primary candidate capture uses A's
    committed history for teacher forcing. Each role captures its own free path.
    """
    if slot_id not in _SLOTS:
        raise EvidenceError("unknown CPU worker slot")
    dtype, phase, role = _SLOTS[slot_id]
    primary = phase == "primary"
    cases = tuple(cases)
    expected_ids = _FIXED_CASE_IDS if primary else _FIXED_CASE_IDS[:1]
    if any(type(case) is not WorkerCase for case in cases) or tuple(case.case_id for case in cases) != expected_ids:
        raise EvidenceError("CPU worker cases differ from the fixed slot order and coverage")

    if role == "native":
        if reference is None or oracle is None or b_outputs is None or decoder is not None or a_outputs is not None:
            raise EvidenceError("native CPU worker requires a reference, oracle and committed B histories")
        if (reference.canonical_weight("model.embed_tokens.weight").device.type != "cpu"
                or oracle.device.type != "cpu" or oracle.spec.spec_id != reference.spec.spec_id):
            raise EvidenceError("native CPU worker requires matching CPU reference and oracle specs")
        spec = reference.spec
    else:
        if (decoder is None or reference is not None or oracle is not None or b_outputs is not None
                or (a_outputs is not None) != primary):
            raise EvidenceError("candidate CPU worker requires a decoder and A histories only for the primary slot")
        if decoder.reference.canonical_weight("model.embed_tokens.weight").device.type != "cpu":
            raise EvidenceError("candidate CPU worker requires a CPU decoder")
        spec = decoder.spec

    if spec.runtime_dtype != dtype:
        raise EvidenceError("CPU worker model dtype differs from the slot")
    for case in cases:
        validate_policy_request_geometry(
            spec, case_id=case.case_id, input_token_ids=case.input_token_ids,
            max_new_tokens=case.max_new_tokens, capacity_tokens=min(512, spec.max_position_embeddings),
        )
        if case.max_new_tokens > 8:
            raise EvidenceError("CPU worker maximum generation exceeds the archive bound")
    b_histories = _validate_histories(b_outputs, cases, spec) if b_outputs is not None else {}
    a_histories = _validate_histories(a_outputs, cases, spec) if a_outputs is not None else {}

    if role == "native":
        from illm.stateful_policy_gpu_native_paths import capture_legacy_path, capture_native_oracle_history
    else:
        from illm.stateful_policy_gpu_candidate import capture_candidate_case

    output = plain_path(_fs(output))
    output.mkdir()
    marker = output / "INCOMPLETE"
    write_json_exclusive(marker, {"slot_id": slot_id})
    base_name = "decode" if primary else "reproduction"
    op_name = "per-op" if primary else "per-op-reproduction"
    pack_names = (base_name, op_name, "compatibility") if primary else (base_name, op_name)
    writers: dict[str, TensorPackWriter] = {}
    pins: dict[str, str] = {}
    captured: list[dict[str, Any]] = []
    try:
        for name in pack_names:
            writers[name] = TensorPackWriter(output / name, schema_version=2)
        base_pack, op_pack = writers[base_name], writers[op_name]
        compatibility = writers.get("compatibility")
        for case in cases:
            row = {
                "case_id": case.case_id,
                "input_digest": sha256_json({"schema_version": 1, "input_token_ids": list(case.input_token_ids)}),
                "sampling_spec_digest": _SAMPLING_DIGEST,
            }
            if reference is not None and oracle is not None:
                a_path = capture_legacy_path(
                    reference, case_id=case.case_id, input_token_ids=case.input_token_ids,
                    max_new_tokens=case.max_new_tokens, base_pack=base_pack, compatibility_pack=compatibility,
                )
                d_steps = capture_native_oracle_history(
                    oracle, case_id=case.case_id, input_token_ids=case.input_token_ids,
                    committed_output_token_ids=b_histories[case.case_id], base_pack=base_pack, op_pack=op_pack,
                )
                captured.append({**row, "paths": {"A": a_path}, "d_steps": d_steps})
            else:
                assert decoder is not None
                paths = capture_candidate_case(
                    decoder, case_id=case.case_id, input_token_ids=case.input_token_ids,
                    max_new_tokens=case.max_new_tokens, base_pack=base_pack, op_pack=op_pack,
                )
                candidate = {**row, "paths": paths}
                if compatibility is not None:
                    candidate["forced_paths"] = capture_candidate_case(
                        decoder, case_id=case.case_id, input_token_ids=case.input_token_ids,
                        max_new_tokens=case.max_new_tokens,
                        base_pack=compatibility, op_pack=compatibility, forced_output_token_ids=a_histories[case.case_id],
                    )
                captured.append(candidate)
        for name in pack_names:
            writers[name].finalize()
            del writers[name]
            pins[name] = sha256_bytes((output / name / "manifest.json").read_bytes())
        metadata = output / "cases.json"
        write_json_exclusive(metadata, {
            "schema_version": 1, "scope": "cpu-development", "slot_id": slot_id, "cases": captured,
        })
        cases_pin = sha256_bytes(metadata.read_bytes())
        marker.unlink()
    except BaseException:
        for writer in writers.values():
            writer._fail()
        raise
    return {
        "scope": "cpu-development", "slot_id": slot_id, "case_count": len(cases),
        "pack_manifest_sha256": pins, "cases_sha256": cases_pin,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Numerical policy evidence worker", allow_abbrev=False)
    parser.add_argument("--slot", required=True, choices=_SLOTS)
    parser.add_argument("--output", required=True, type=Path)
    parser.parse_args(argv)
    print(json.dumps({"code": "GPU_NOT_AUTHORIZED", "message": "GPU worker execution is deferred"}), file=sys.stderr)
    return 77


if __name__ == "__main__":
    raise SystemExit(main())
