"""Bind V0.2 real fixed inputs to the released V0.1 greedy outputs by dtype."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path
from typing import Any, cast

from illm.canonical import sha256_bytes, sha256_json
from illm.model.spec import SupportedModelSpec
from illm.policy_cpu_numerical_contract import NumericalEvidenceError, strict_json
from illm.policy_inputs import APPROVED_INPUT_BYTES_SHA256, parse_policy_inputs_json
from illm.sampling import SamplingSpec
from illm.stateful_policy_decode_evidence import DecodePathEvidence, verify_policy_decode_path
from illm.stateful_policy_gate_contract import PROTOCOL_SHA256, REAL_POLICY_MODEL_AUTHORITIES
from illm.stateful_policy_release_documents import _read_bounded


_V01_GPU_EVIDENCE_DIGEST = "7ec8f1bdfe38f6f5b1777ab348ce04ec04a770d5faa2e692a17f4986ea7d5f5c"
_GOLDEN_REPORTS = {
    "bf16": (0, "7c85183eb06a112b926ff551e5c5f7969fcc6b32aed70894fc9199103cc386eb"),
    "fp16": (1, "80cc177652b38b72f1d3dadb22c50aee7d77dd2d801d12c4973c51bee87fc59c"),
}
_TOKENIZER_ASSET_SHA256 = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
_ROLES = ("A", "B", "C")
_CASE_FIELDS = ("case_id", "input_digest", "sampling_spec_digest")
_VOCAB_SIZE = 151936
_EOS = 151643
_REAL_CAPACITY_TOKENS = 512


@dataclass(frozen=True, slots=True)
class RealDecodeCaseEvidence:
    """Role-specific free-running tapes for one approved real case."""

    case_id: str
    paths: Mapping[str, DecodePathEvidence]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise NumericalEvidenceError("real fixed-20 golden: " + message)


def _tokens(value: object, *, maximum: int) -> bool:
    return (isinstance(value, list) and 1 <= len(value) <= maximum
            and all(type(token) is int and 0 <= token < _VOCAB_SIZE for token in value)
            and _EOS not in value[:-1])


def load_policy_real_golden(input_path: Path, v01_release_root: Path) -> dict[str, Any]:
    """Read the released reports and rejoin the approved token IDs to both dtypes."""
    raw_inputs = _read_bounded(input_path, 512 * 1024)
    _require(sha256_bytes(raw_inputs) == APPROVED_INPUT_BYTES_SHA256, "input snapshot bytes differ from approval")
    inputs = parse_policy_inputs_json(raw_inputs)
    real, _ = cast(list[dict[str, Any]], inputs.to_dict()["suites"])
    evidence = (v01_release_root / "qualification/profiles/real-model-single-gpu-v1/evidence"
                / _V01_GPU_EVIDENCE_DIGEST / "validation")
    tokenizer = {"schema_version": 1, "kind": "hf-tokenizers-json", "revision": real["tokenizer_revision"],
                 "template_version": "raw-text-no-chat-v1", "default_add_bos": False,
                 "empty_input_policy": "bos_if_empty", "vocab_size": _VOCAB_SIZE}
    cases_by_dtype: dict[str, Any] = {}
    for dtype, (index, pin) in _GOLDEN_REPORTS.items():
        directory = evidence / f"model-{index}"
        raw = _read_bounded(directory / "validation-report.json", 4 * 1024**2)
        report = strict_json(raw, label=f"V0.1 {dtype} validation report")
        _require(isinstance(report, dict) and report.get("report_digest") == pin
                 and sha256_json({key: value for key, value in report.items() if key != "report_digest"}) == pin,
                 f"{dtype} report digest differs from the released authority")
        spec_id, load_digest = REAL_POLICY_MODEL_AUTHORITIES[dtype]
        _require(report["runtime_dtype"] == dtype and report["status"] == "pass"
                 and report["identity"] == {"capture_identity": "public-fixed-model-validation-v1", "fixture_id": None,
                                            "spec_id": spec_id, "load_manifest_digest": load_digest,
                                            "weights_digest": real["weights_digest"],
                                            "tokenizer_revision": real["tokenizer_revision"]},
                 f"{dtype} model, tokenizer or report identity differs")
        tokenizer_raw = _read_bounded(directory / "tokenizer-spec.json", 4096)
        _require(report["model_artifacts"]["tokenizer-spec.json"] == {
                     "path": "tokenizer-spec.json", "sha256": sha256_bytes(tokenizer_raw),
                 } and sha256_json(strict_json(tokenizer_raw, label="V0.1 tokenizer descriptor")) == sha256_json(tokenizer),
                 f"{dtype} tokenizer descriptor differs from the released authority")
        _require(report["fixed_input_count"] == len(real["cases"]) == len(report["greedy_reports"]) == 20,
                 f"{dtype} fixed-20 coverage differs")

        cases = []
        for approved, golden in zip(real["cases"], report["greedy_reports"], strict=True):
            identity = sha256_json({**tokenizer, "add_bos": real["add_bos"], "token_ids": approved["input_token_ids"]})
            tokens = golden["reference_tokens"]
            maximum = approved["max_new_tokens"]
            _require(golden["public_input_fixture_id"] == approved["case_id"] and golden["input_identity"] == identity,
                     f"{dtype} fixed case ID or V0.1 input identity differs")
            _require(golden["status"] == "pass" and _tokens(tokens, maximum=maximum)
                     and golden["oracle_tokens"] == tokens and golden["generated_count"] == len(tokens)
                     and (len(tokens) == maximum or tokens[-1] == _EOS),
                     f"{dtype} golden tokens or natural stop differs")
            cases.append({**{field: approved[field] for field in (*_CASE_FIELDS, "input_token_ids", "max_new_tokens")},
                          "input_identity": identity, "output_token_ids": tokens,
                          "finish_reason": "EOS" if tokens[-1] == _EOS else "MAX_NEW_TOKENS"})
        cases_by_dtype[dtype] = {"report_digest": pin, "report_sha256": sha256_bytes(raw), "cases": cases}

    result: dict[str, Any] = {
        "schema_version": 1, "scope": "real-fixed20-golden-authority-only", "protocol_sha256": PROTOCOL_SHA256,
        "v01_gpu_evidence_digest": _V01_GPU_EVIDENCE_DIGEST, "input_bytes_sha256": APPROVED_INPUT_BYTES_SHA256,
        "input_manifest_digest": inputs.manifest_digest, "real_suite_digest": real["suite_digest"],
        "model_revision": real["model_revision"], "tokenizer_asset_sha256": _TOKENIZER_ASSET_SHA256,
        "cases_by_dtype": cases_by_dtype, "gpu_authorized": False,
    }
    result["authority_digest"] = sha256_json(result)
    return result


def verify_policy_real_sequences(
    input_path: Path, v01_release_root: Path, *, runtime_dtype: str, observed: Sequence[Mapping[str, object]],
) -> dict[str, Any]:
    """Compare supplied A/B/C sequence results. Raw replay and provenance are separate gates."""
    _require(isinstance(runtime_dtype, str) and runtime_dtype in _GOLDEN_REPORTS, "runtime dtype must be BF16 or FP16")
    golden = load_policy_real_golden(input_path, v01_release_root)
    return _compare_real_sequences(golden, runtime_dtype, observed)


def _compare_real_sequences(
    golden: Mapping[str, Any], runtime_dtype: str, observed: Sequence[Mapping[str, object]],
) -> dict[str, Any]:
    expected_cases = golden["cases_by_dtype"][runtime_dtype]["cases"]
    _require(len(observed) == len(expected_cases), "observed evidence must cover all 20 cases")
    first_failure = None
    failures = comparisons = 0
    observed_cases = []
    for actual, expected in zip(observed, expected_cases, strict=True):
        _require(isinstance(actual, Mapping) and set(actual) == {*_CASE_FIELDS, "paths"}
                 and all(actual[key] == expected[key] for key in _CASE_FIELDS),
                 "observed case order or input/sampling identity differs")
        paths = actual["paths"]
        _require(isinstance(paths, Mapping) and set(paths) == set(_ROLES), "observed case must contain A/B/C paths")
        observed_paths = {}
        for role in _ROLES:
            path = cast(Mapping[str, Any], paths)[role]
            _require(isinstance(path, Mapping) and set(path) == {"output_token_ids", "finish_reason"}
                     and _tokens(path["output_token_ids"], maximum=expected["max_new_tokens"])
                     and path["finish_reason"] in ("EOS", "MAX_NEW_TOKENS"), "invalid observed token list or finish reason")
            actual_ids = list(path["output_token_ids"])
            finish = path["finish_reason"]
            observed_paths[role] = {"output_token_ids": actual_ids, "finish_reason": finish}
            comparisons += 1
            if actual_ids == expected["output_token_ids"] and finish == expected["finish_reason"]:
                continue
            failures += 1
            if first_failure is None:
                expected_ids = expected["output_token_ids"]
                first_difference = next((index for index, (want, got) in enumerate(zip_longest(expected_ids, actual_ids))
                                         if want != got), None)
                first_failure = {"case_id": expected["case_id"], "path_id": role,
                                 "first_token_difference": first_difference,
                                 "expected_token_ids": expected_ids, "actual_token_ids": actual_ids,
                                 "expected_finish_reason": expected["finish_reason"], "actual_finish_reason": finish}
        observed_cases.append({**{key: actual[key] for key in _CASE_FIELDS}, "paths": observed_paths})

    result: dict[str, Any] = {
        "schema_version": 1, "scope": "real-fixed20-sequence-comparison-only", "protocol_sha256": PROTOCOL_SHA256,
        "authority_digest": golden["authority_digest"], "runtime_dtype": runtime_dtype,
        "status": "fail" if failures else "pass", "hard_failure": bool(failures),
        "comparisons": comparisons, "failures": failures, "first_failure": first_failure,
        "observed_digest": sha256_json(observed_cases), "gpu_authorized": False,
    }
    result["verification_digest"] = sha256_json(result)
    return result


def verify_policy_real_decode_suite(
    input_path: Path, v01_release_root: Path, *, spec: SupportedModelSpec, weight_manifest_digest: str,
    cases: Iterable[RealDecodeCaseEvidence],
) -> dict[str, Any]:
    """Replay each role on its own history before comparing to the released golden.

    The caller binds each loader to a checked archive tensor and worker. The
    replay checks the sequence axis; aligned KV, native oracle and runtime
    evidence are separate requirements.
    """
    dtype = spec.runtime_dtype
    _require(REAL_POLICY_MODEL_AUTHORITIES.get(dtype) == (spec.spec_id, weight_manifest_digest),
             "model spec or weight load manifest differs from the approved dtype")
    golden = load_policy_real_golden(input_path, v01_release_root)
    sampling = SamplingSpec(actual_seed=7)
    observed: list[Mapping[str, object]] = []
    pins = []
    for actual, expected in zip_longest(cases, golden["cases_by_dtype"][dtype]["cases"]):
        if type(actual) is not RealDecodeCaseEvidence or expected is None or actual.case_id != expected["case_id"]:
            raise NumericalEvidenceError("real fixed-20 raw decode evidence must cover every approved case in order")
        _require(isinstance(actual.paths, Mapping) and set(actual.paths) == set(_ROLES),
                 "raw decode case must contain A/B/C paths")
        _require(sampling.digest == expected["sampling_spec_digest"], "raw decode sampling spec differs from approval")
        paths = {}
        path_pins = {}
        for role in _ROLES:
            replayed = verify_policy_decode_path(
                spec, case_id=actual.case_id, input_token_ids=tuple(expected["input_token_ids"]),
                max_new_tokens=expected["max_new_tokens"], capacity_tokens=_REAL_CAPACITY_TOKENS,
                sampling_spec=sampling, path_id=role, path=actual.paths[role],
            )
            paths[role] = {field: replayed[field] for field in ("output_token_ids", "finish_reason")}
            path_pins[role] = replayed["verification_digest"]
        observed.append({**{key: expected[key] for key in _CASE_FIELDS}, "paths": paths})
        pins.append({"case_id": actual.case_id, "paths": path_pins})

    sequence = _compare_real_sequences(golden, dtype, observed)
    result = {
        "schema_version": 1, "scope": "real-fixed20-raw-sequence-evidence-only", "protocol_sha256": PROTOCOL_SHA256,
        "runtime_dtype": dtype, "model_spec_id": spec.spec_id, "weight_manifest_digest": weight_manifest_digest,
        "sequence_comparison": sequence, "status": sequence["status"], "hard_failure": sequence["hard_failure"],
        "path_verification_digests": pins, "gpu_authorized": False,
    }
    result["verification_digest"] = sha256_json(result)
    return result
