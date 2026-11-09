"""Exercise fixed-20 sequence parity against the committed V0.1 real goldens."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any, cast

import pytest

from illm.canonical import canonical_json_bytes, sha256_json
from illm.policy_cpu_numerical_contract import NumericalEvidenceError
from illm.policy_inputs import GREEDY_SAMPLING_DIGEST, REAL_SUITE_DIGEST, REAL_SUITE_ID, load_policy_inputs
from illm.stateful_policy_gate_contract import PROTOCOL_SHA256
from illm.stateful_policy_real_golden import load_policy_real_golden, verify_policy_real_sequences


_PROJECT = Path(__file__).resolve().parents[2]
_INPUT = _PROJECT / "docs/implementation/v0.2-policy-inputs-draft.json"
_RELEASE = _PROJECT / "release/v0.1.0"
_VALIDATION = (Path("qualification/profiles/real-model-single-gpu-v1/evidence")
               / "7ec8f1bdfe38f6f5b1777ab348ce04ec04a770d5faa2e692a17f4986ea7d5f5c/validation")
_EOS = 151643
_FIRST = {
    "bf16": {
        "report_sha256": "5b811ef0a11be1ab78b5fcfd680296f17c46fd4512353bcc75c05b96e76157ed",
        "report_digest": "7c85183eb06a112b926ff551e5c5f7969fcc6b32aed70894fc9199103cc386eb",
        "tokens": [284, 330, 9707, 4337, 698, 1350, 3203, 4791],
    },
    "fp16": {
        "report_sha256": "1f15efa16ad79c18b18742a1eed176092a6ef052b0d9a455c05df6b57e5ba6e3",
        "report_digest": "80cc177652b38b72f1d3dadb22c50aee7d77dd2d801d12c4973c51bee87fc59c",
        "tokens": [3837, 99466, 52801, 3837, 104198, 30709, 30858, 3837],
    },
}


@pytest.fixture(scope="module")
def authority() -> dict[str, Any]:
    return load_policy_real_golden(_INPUT, _RELEASE)


def _observed(authority: dict[str, Any], dtype: str = "bf16") -> list[dict[str, Any]]:
    return [
        {
            "case_id": case["case_id"], "input_digest": case["input_digest"],
            "sampling_spec_digest": case["sampling_spec_digest"],
            "paths": {path: {"output_token_ids": list(case["output_token_ids"]), "finish_reason": case["finish_reason"]}
                      for path in ("A", "B", "C")},
        }
        for case in authority["cases_by_dtype"][dtype]["cases"]
    ]


def _verify(observed: list[dict[str, Any]], *, dtype: str = "bf16") -> dict[str, Any]:
    return verify_policy_real_sequences(_INPUT, _RELEASE, runtime_dtype=dtype, observed=observed)


def test_genuine_goldens_bind_both_dtypes_to_exact_frozen_input_suite(authority: dict[str, Any]) -> None:
    assert authority["scope"] == "real-fixed20-golden-authority-only"
    assert authority["protocol_sha256"] == PROTOCOL_SHA256
    assert authority["real_suite_digest"] == REAL_SUITE_DIGEST
    assert authority["model_revision"] == "060db6499f32faf8b98477b0a26969ef7d8b9987"
    assert authority["tokenizer_asset_sha256"] == "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
    assert authority["gpu_authorized"] is False
    assert authority["authority_digest"] == sha256_json({
        key: value for key, value in authority.items() if key != "authority_digest"
    })

    suites = cast(list[dict[str, Any]], load_policy_inputs(_INPUT).to_dict()["suites"])
    inputs = next(suite for suite in suites if suite["suite_id"] == REAL_SUITE_ID)
    assert set(authority["cases_by_dtype"]) == {"bf16", "fp16"}
    for dtype, records in authority["cases_by_dtype"].items():
        assert records["report_sha256"] == _FIRST[dtype]["report_sha256"]
        assert records["report_digest"] == _FIRST[dtype]["report_digest"]
        assert [case["case_id"] for case in records["cases"]] == [f"fixed-greedy-{i:02d}" for i in range(20)]
        first = records["cases"][0]
        assert first["input_identity"] == "269955b31a8f20a6958978bb677671c019364380a28c09b863cf7905941fb62b"
        assert first["output_token_ids"] == _FIRST[dtype]["tokens"]
        for case, approved in zip(records["cases"], inputs["cases"], strict=True):
            assert case["case_id"] == approved["case_id"]
            assert case["input_token_ids"] == approved["input_token_ids"]
            assert case["input_digest"] == approved["input_digest"]
            assert case["max_new_tokens"] == approved["max_new_tokens"] == 8
            assert case["sampling_spec_digest"] == approved["sampling_spec_digest"] == GREEDY_SAMPLING_DIGEST
            assert len(case["output_token_ids"]) == 8 and case["finish_reason"] == "MAX_NEW_TOKENS"


@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
def test_complete_ordered_path_observations_match_sixty_approved_sequences(authority: dict[str, Any], dtype: str) -> None:
    result = _verify(_observed(authority, dtype), dtype=dtype)
    assert result["scope"] == "real-fixed20-sequence-comparison-only"
    assert result["status"] == "pass" and result["hard_failure"] is False
    assert result["gpu_authorized"] is False
    assert result["comparisons"] == 60 and result["failures"] == 0 and result["first_failure"] is None
    assert result["authority_digest"] == authority["authority_digest"]
    assert result["verification_digest"] == sha256_json({
        key: value for key, value in result.items() if key != "verification_digest"
    })


def test_last_token_in_last_case_is_a_hard_failure_even_when_other_paths_match(authority: dict[str, Any]) -> None:
    observed = _observed(authority)
    observed[-1]["paths"]["C"]["output_token_ids"][-1] = 42
    result = _verify(observed)
    assert result["status"] == "fail" and result["hard_failure"] is True
    assert result["comparisons"] == 60 and result["failures"] == 1
    assert result["first_failure"]["case_id"] == "fixed-greedy-19"
    assert result["first_failure"]["path_id"] == "C"
    assert result["first_failure"]["actual_token_ids"][-1] == 42
    assert result["first_failure"]["expected_token_ids"][:-1] == result["first_failure"]["actual_token_ids"][:-1]


def test_all_three_paths_agreeing_on_early_eos_still_differs_from_golden(authority: dict[str, Any]) -> None:
    observed = _observed(authority)
    for path in observed[0]["paths"].values():
        path.update(output_token_ids=[_EOS], finish_reason="EOS")
    result = _verify(observed)
    assert result["status"] == "fail" and result["hard_failure"] is True
    assert result["comparisons"] == 60 and result["failures"] == 3
    assert result["first_failure"]["case_id"] == "fixed-greedy-00"
    assert result["first_failure"]["path_id"] == "A"
    assert result["first_failure"]["actual_finish_reason"] == "EOS"
    assert result["first_failure"]["expected_finish_reason"] == "MAX_NEW_TOKENS"


def test_dtype_specific_tokens_cannot_substitute_for_other_dtype(authority: dict[str, Any]) -> None:
    result = _verify(_observed(authority, "bf16"), dtype="fp16")
    assert result["hard_failure"] is True and result["failures"] >= 3
    assert result["first_failure"]["case_id"] == "fixed-greedy-00"


@pytest.mark.parametrize("fault", ["missing-case", "reordered", "repeated", "input", "sampling", "missing-path",
                                   "extra-path", "extra-field", "bool-token", "out-of-vocab", "tuple-token-list",
                                   "too-many-tokens", "tokens-after-eos", "unsupported-finish", "unsupported-dtype"])
def test_malformed_or_incomplete_observations_are_rejected(authority: dict[str, Any], fault: str) -> None:
    observed = _observed(authority)
    case = observed[0]
    path = case["paths"]["C"]
    dtype = "bf16"
    if fault == "missing-case":
        observed.pop()
    elif fault == "reordered":
        observed[0], observed[1] = observed[1], observed[0]
    elif fault == "repeated":
        observed[1] = deepcopy(case)
    elif fault in {"input", "sampling"}:
        case["input_digest" if fault == "input" else "sampling_spec_digest"] = "0" * 64
    elif fault == "missing-path":
        case["paths"].pop("A")
    elif fault == "extra-path":
        case["paths"]["D-native"] = deepcopy(path)
    elif fault == "extra-field":
        path["generated_count"] = 8
    elif fault == "bool-token":
        path["output_token_ids"][0] = False
    elif fault == "out-of-vocab":
        path["output_token_ids"][0] = 151936
    elif fault == "tuple-token-list":
        path["output_token_ids"] = tuple(path["output_token_ids"])
    elif fault == "too-many-tokens":
        path["output_token_ids"].append(42)
    elif fault == "tokens-after-eos":
        path["output_token_ids"][0] = _EOS
    elif fault == "unsupported-finish":
        path["finish_reason"] = "cancelled"
    else:
        dtype = "fp32"
    with pytest.raises(NumericalEvidenceError):
        _verify(observed, dtype=dtype)


def test_reformatted_input_authority_fails_exact_byte_pin(tmp_path: Path) -> None:
    changed = tmp_path / "inputs.json"
    changed.write_bytes(_INPUT.read_bytes() + b"\n")
    with pytest.raises(NumericalEvidenceError):
        load_policy_real_golden(changed, _RELEASE)


@pytest.mark.parametrize("fault", ["rehashed-report", "tokenizer-bytes"])
def test_modified_v01_goldens_cannot_replace_sealed_authority(tmp_path: Path, fault: str) -> None:
    for index in (0, 1):
        directory = _VALIDATION / f"model-{index}"
        (tmp_path / directory).mkdir(parents=True)
        for leaf in ("validation-report.json", "tokenizer-spec.json"):
            (tmp_path / directory / leaf).write_bytes((_RELEASE / directory / leaf).read_bytes())
    assert load_policy_real_golden(_INPUT, tmp_path)["scope"] == "real-fixed20-golden-authority-only"

    model = tmp_path / _VALIDATION / "model-0"
    if fault == "rehashed-report":
        path = model / "validation-report.json"
        report = json.loads(path.read_bytes())
        first = report["greedy_reports"][0]
        first["reference_tokens"][0] = first["oracle_tokens"][0] = 42
        report["report_digest"] = sha256_json({key: value for key, value in report.items() if key != "report_digest"})
        path.write_bytes(canonical_json_bytes(report) + b"\n")
    else:
        path = model / "tokenizer-spec.json"
        path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(NumericalEvidenceError):
        load_policy_real_golden(_INPUT, tmp_path)
