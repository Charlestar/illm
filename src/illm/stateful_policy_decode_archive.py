"""Verify one pinned BF16 or FP16 fixed-20 decode archive without executing it."""

from __future__ import annotations

from collections.abc import Mapping
from itertools import islice
from pathlib import Path
from typing import Any, cast

from illm.canonical import canonical_json_bytes, sha256_bytes, sha256_json
from illm.model.spec import SupportedModelSpec
from illm.policy_cpu_numerical_contract import plain_path, strict_json
from illm.policy_inputs import REAL_SUITE_DIGEST
from illm.policy_tensor_evidence import EvidenceError, TensorPack
from illm.reference_qualification import SOURCE_FIELDS, _digest, _fs
from illm.sampling import SamplingSpec
from illm.stateful_policy_decode_archive_tapes import DecodeArchiveTapes
from illm.stateful_policy_decode_evidence import DecodePathEvidence, verify_policy_decode_path, verify_policy_decode_sequence
from illm.stateful_policy_gate_contract import INPUT_MANIFEST_DIGEST, PROTOCOL_SHA256, REAL_POLICY_MODEL_AUTHORITIES
from illm.stateful_policy_real_golden import _REAL_CAPACITY_TOKENS, _compare_real_sequences, load_policy_real_golden
from illm.stateful_policy_release_documents import _read_bounded


ARCHIVE_KIND = "illm-v02-policy-real-decode-archive-v1"
_MANIFEST_LIMIT = 4 * 1024**2
_MANIFEST_FIELDS = {
    "schema_version", "report_kind", "protocol_sha256", "input_manifest_digest", "real_suite_digest",
    "runtime_dtype", "model_spec", "model_spec_id", "weight_manifest_digest", "source_identity",
    "environment_manifest_digest", "packs", "cases",
}
_CASE_FIELDS = ("case_id", "input_digest", "sampling_spec_digest")
_ROLES = ("A", "B", "C")
_PACKS = ("candidate", "native")


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise EvidenceError("real decode archive: " + reason)


def _closed(value: object, fields: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or value.keys() != fields:
        raise EvidenceError(f"real decode archive: {label} fields differ")
    return cast(dict[str, Any], value)


def _manifest(root: Path, expected_sha256: str, expected_source: Mapping[str, str] | None) -> tuple[dict[str, Any], SupportedModelSpec]:
    _require(_digest(expected_sha256), "an external manifest byte SHA-256 is required")
    names = {"manifest.json", *_PACKS}
    _require(root.is_dir() and {item.name for item in islice(root.iterdir(), len(names) + 1)} == names,
             "root must contain exactly the manifest and two role packs")
    raw = _read_bounded(root / "manifest.json", _MANIFEST_LIMIT, label="real decode archive manifest")
    _require(sha256_bytes(raw) == expected_sha256, "manifest bytes differ from the external pin")
    value = _closed(strict_json(raw.decode("utf-8"), label="real decode archive manifest"), _MANIFEST_FIELDS, "manifest")
    _require(type(value["schema_version"]) is int and value["schema_version"] == 1 and value["report_kind"] == ARCHIVE_KIND,
             "unsupported manifest schema or kind")
    _require(value["protocol_sha256"] == PROTOCOL_SHA256 and value["input_manifest_digest"] == INPUT_MANIFEST_DIGEST
             and value["real_suite_digest"] == REAL_SUITE_DIGEST, "protocol or approved input identity differs")
    source = _closed(value["source_identity"], SOURCE_FIELDS, "source identity")
    _require(all(_digest(item) for item in source.values()) and _digest(value["environment_manifest_digest"]),
             "invalid source or environment identity")
    if expected_source is not None:
        _require(source == dict(expected_source), "archive belongs to different source")
    packs = _closed(value["packs"], set(_PACKS), "pack byte pins")
    _require(all(_digest(item) for item in packs.values()), "pack manifest byte pins are invalid")

    fields = value["model_spec"]
    _require(isinstance(fields, dict), "model spec must be a complete descriptor")
    try:
        spec = SupportedModelSpec(**fields)
    except (TypeError, ValueError) as exc:
        raise EvidenceError("real decode archive: malformed model spec") from exc
    _require(canonical_json_bytes(fields) == canonical_json_bytes(spec.to_dict()) and value["runtime_dtype"] == spec.runtime_dtype
             and value["model_spec_id"] == spec.spec_id
             and REAL_POLICY_MODEL_AUTHORITIES.get(spec.runtime_dtype) == (spec.spec_id, value["weight_manifest_digest"]),
             "model or weight manifest differs from the approved native profile")
    return value, spec


def _sequence_claim(replayed: Mapping[str, object]) -> dict[str, object]:
    return {field: replayed[field] for field in ("output_token_ids", "finish_reason")}


def verify_policy_real_decode_archive(
    root: Path, *, manifest_sha256: str, input_path: Path, v01_release_root: Path,
    expected_source_identity: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Read every native tensor referenced by an aligned case and derive scoped facts.

    The manifest pin authenticates the bytes relative to the caller. Process,
    device and worker provenance require independently checked runtime evidence.
    """
    root = plain_path(_fs(root))
    value, spec = _manifest(root, manifest_sha256, expected_source_identity)
    golden = load_policy_real_golden(input_path, v01_release_root)
    expected_cases = golden["cases_by_dtype"][spec.runtime_dtype]["cases"]
    cases = value["cases"]
    _require(isinstance(cases, list) and len(cases) == len(expected_cases), "exact fixed-20 case coverage is required")
    checked_cases = []
    for raw_case, expected in zip(cases, expected_cases, strict=True):
        case = _closed(raw_case, {*_CASE_FIELDS, "paths", "d_steps"}, "case")
        _require(all(case[key] == expected[key] for key in _CASE_FIELDS), "case order or input/sampling identity differs")
        _closed(case["paths"], set(_ROLES), "decode roles")
        checked_cases.append(case)

    candidate = TensorPack.open_native(root / "candidate", expected_manifest_sha256=value["packs"]["candidate"])
    native = TensorPack.open_native(root / "native", expected_manifest_sha256=value["packs"]["native"])
    tapes = DecodeArchiveTapes(spec, candidate, native)
    sampling = SamplingSpec(actual_seed=7)
    observed: list[Mapping[str, object]] = []
    results: list[dict[str, Any]] = []
    for case, expected in zip(checked_cases, expected_cases, strict=True):
        case_id = case["case_id"]
        _require(sampling.digest == expected["sampling_spec_digest"], "approved greedy policy differs")
        paths = {role: tapes.decode_path(case_id, role, case["paths"][role]) for role in _ROLES}
        b, c = paths["B"], paths["C"]
        d = tapes.native_steps(case_id, case["d_steps"])
        _require(len(d) == len(b.steps) and all(oracle.context_token_ids == step.kv.context_token_ids
                 for oracle, step in zip(d, b.steps, strict=True)), "D-native steps must cover B's full committed history")
        input_tokens = tuple(expected["input_token_ids"])
        maximum = expected["max_new_tokens"]

        def replay(role: str, path: DecodePathEvidence) -> dict[str, object]:
            return verify_policy_decode_path(spec, case_id=case_id, input_token_ids=input_tokens, max_new_tokens=maximum,
                                             capacity_tokens=_REAL_CAPACITY_TOKENS, sampling_spec=sampling,
                                             path_id=role, path=path)

        a = replay("A", paths["A"])
        sequences = {"A": _sequence_claim(a)}
        case_result: dict[str, Any] = {"case_id": case_id, "a_verification_digest": a["verification_digest"]}
        if b.output_token_ids == c.output_token_ids:
            paired = verify_policy_decode_sequence(
                spec, case_id=case_id, input_token_ids=input_tokens, max_new_tokens=maximum,
                capacity_tokens=_REAL_CAPACITY_TOKENS, sampling_spec=sampling, b_path=b, c_path=c, d_steps=d,
            )
            sequences.update({role: _sequence_claim(paired) for role in ("B", "C")})
            case_result.update(alignment=paired, hard_failure=paired["hard_failure"])
        else:
            independent = {role: replay(role, paths[role]) for role in ("B", "C")}
            sequences.update({role: _sequence_claim(report) for role, report in independent.items()})
            case_result.update(
                hard_failure=True, alignment={"status": "incomplete", "reason": "b_c_histories_diverged"},
                independent_path_digests={role: report["verification_digest"] for role, report in independent.items()},
            )
        observed.append({**{key: expected[key] for key in _CASE_FIELDS}, "paths": sequences})
        case_result["output_sequences"] = sequences
        results.append(case_result)

    tapes.require_complete_inventory()
    sequence = _compare_real_sequences(golden, spec.runtime_dtype, observed)
    failed = sequence["hard_failure"] or any(case["hard_failure"] for case in results)
    result = {
        "schema_version": 1, "scope": "pinned-real-fixed20-decode-archive-only", "protocol_sha256": PROTOCOL_SHA256,
        "runtime_dtype": spec.runtime_dtype, "model_spec_id": spec.spec_id, "weight_manifest_digest": value["weight_manifest_digest"],
        "archive_manifest_sha256": manifest_sha256, "pack_manifest_sha256": value["packs"],
        "declared_source_identity": value["source_identity"], "declared_environment_manifest_digest": value["environment_manifest_digest"],
        "sequence_comparison": sequence, "cases": results, "status": "fail" if failed else "pass", "hard_failure": failed,
        "runtime_provenance_verified": False, "qualification_granted": False, "gpu_authorized": False,
    }
    result["verification_digest"] = sha256_json(result)
    return result
