"""Exercise CPU worker archive assembly with real transport and stubbed numerical replay."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from illm import stateful_policy_decode_archive as archive
from illm import stateful_policy_gpu_decode_assembly as assembly
from illm.canonical import canonical_json_bytes, sha256_bytes
from illm.model.spec import SupportedModelSpec
from illm.numerical_policy import candidate_policy, legacy_policy
from illm.policy_cpu_numerical_contract import strict_json, tensor_id, write_json_exclusive
from illm.policy_tensor_evidence import EvidenceError, TensorPack, TensorPackWriter
from illm.sampling import SamplingState
from illm.stateful_policy_gate_contract import REAL_POLICY_MODEL_AUTHORITIES
from illm.stateful_policy_real_golden import load_policy_real_golden
from test_stateful_policy_attention_evidence import _load_spec
from test_stateful_policy_real_golden import _INPUT, _RELEASE


_COMPONENTS = {
    "decode": archive.ARCHIVE_KIND,
    "reproduction": archive.REPRODUCTION_ARCHIVE_KIND,
    "per-op": archive.PER_OP_ARCHIVE_KIND,
    "compatibility": archive.COMPATIBILITY_ARCHIVE_KIND,
    "per-op-reproduction": archive.PER_OP_REPRODUCTION_ARCHIVE_KIND,
}
_IDENTITY_FIELDS = ("case_id", "input_digest", "sampling_spec_digest")
_SOURCE = {"project_root_digest": "1" * 64, "bootstrap_digest": "2" * 64, "base_lock_digest": "3" * 64}
_ENVIRONMENT = "4" * 64


def _decode_rows(spec: SupportedModelSpec, case: dict[str, Any], role: str, *, forced: bool = False) -> list[dict[str, Any]]:
    rows = []
    for index, token in enumerate(case["output_token_ids"]):
        context = case["input_token_ids"] + case["output_token_ids"][:index]
        before = len(context) - 1 if role == "C" and index else 0
        row = {
            "step_index": index, "context_token_ids": context, "query_positions": list(range(before, len(context))),
            "query_tokens": len(context) - before, "kv_before": before,
            "kv_after": len(context) if role == "C" else 0, "fence_complete": True if role == "C" else None,
            "policy_digest": (legacy_policy(spec.runtime_dtype) if role == "A" else candidate_policy(spec.runtime_dtype)).digest,
            "kv_captured": role != "A" and index < 2,
        }
        if not forced:
            row["output_token_id"] = token
            for name, position in (("state_before", index), ("state_after", index + 1)):
                state = SamplingState(case["case_id"], case["sampling_spec_digest"], position)
                row[name] = {"value": state.to_dict(), "digest": state.digest}
        rows.append(row)
    return rows


def _case_row(spec: SupportedModelSpec, case: dict[str, Any], *, primary: bool, native: bool) -> dict[str, Any]:
    roles = ("A",) if native else ("B", "C")
    row = {key: case[key] for key in _IDENTITY_FIELDS}
    row["paths"] = {
        role: {"steps": _decode_rows(spec, case, role), "output_token_ids": case["output_token_ids"],
               "finish_reason": case["finish_reason"]}
        for role in roles
    }
    if native:
        row["d_steps"] = [{key: step[key] for key in ("step_index", "context_token_ids", "query_positions")}
                          for step in row["paths"]["A"]["steps"]]
    elif primary:
        row["forced_paths"] = {role: _decode_rows(spec, case, role, forced=True) for role in roles}
    return row


def _record_ids(component: str, native: bool, case_id: str) -> list[str]:
    if component in ("decode", "reproduction"):
        roles = (("A", "logits"), ("D-native", "logits")) if native else (("B", "full_logits"), ("C", "full_logits"))
        return [tensor_id(role, case_id, 0, op, None) for role, op in roles]
    if native:
        return [tensor_id("A" if component == "compatibility" else "D-native", case_id, 0, "embedding", None)]
    return [tensor_id(role, case_id, 0, "embedding", 0) for role in ("B", "C")]


def _worker_cases(inputs: dict[str, Any], phase: str, role: str) -> list[dict[str, Any]]:
    root, _ = inputs["slots"][f"bf16-{phase}-{role}"]
    metadata = strict_json((root / "cases.json").read_bytes(), label="assembly fixture case metadata")
    rows: list[dict[str, Any]] = metadata["cases"]
    return rows


@pytest.fixture(scope="module")
def approved_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = load_policy_real_golden(_INPUT, _RELEASE)["cases_by_dtype"]["bf16"]["cases"]
    return cases


@pytest.fixture
def inputs(tmp_path: Path, approved_cases: list[dict[str, Any]]) -> dict[str, Any]:
    spec = _load_spec("bf16")
    slots = {}
    for phase, components in (("primary", ("decode", "per-op", "compatibility")),
                              ("reproduction", ("reproduction", "per-op-reproduction"))):
        primary = phase == "primary"
        cases = approved_cases if primary else approved_cases[:1]
        for role in ("native", "candidate"):
            slot = f"bf16-{phase}-{role}"
            root = tmp_path / slot
            root.mkdir()
            native = role == "native"
            pins = {}
            for component in components:
                writer = TensorPackWriter(root / component, schema_version=2)
                for case in cases:
                    for identifier in _record_ids(component, native, case["case_id"]):
                        writer.write_tensor(identifier, spec.runtime_dtype, (1,), b"\x80\x3f")
                writer.finalize()
                pins[component] = sha256_bytes((root / component / "manifest.json").read_bytes())
            metadata = root / "cases.json"
            write_json_exclusive(metadata, {
                "schema_version": 1, "scope": "cpu-development", "slot_id": slot,
                "cases": [_case_row(spec, case, primary=primary, native=native) for case in cases],
            })
            slots[slot] = (root, {
                "scope": "cpu-development", "slot_id": slot, "case_count": len(cases),
                "pack_manifest_sha256": pins, "cases_sha256": sha256_bytes(metadata.read_bytes()),
            })
    return {"slots": slots, "spec": spec, "weight_manifest_digest": REAL_POLICY_MODEL_AUTHORITIES["bf16"][1],
            "source_identity": _SOURCE, "environment_manifest_digest": _ENVIRONMENT,
            "input_path": _INPUT, "v01_release_root": _RELEASE}


@pytest.mark.parametrize("status", ["pass", "fail"])
def test_assemble_pins_all_five_archives_and_preserves_reader_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inputs: dict[str, Any], status: str,
) -> None:
    output = tmp_path / "assembled"
    diagnostic = {"status": status, "hard_failure": status == "fail"}
    readback_calls = []

    def readback(primary_root: Path, **kwargs: Any) -> dict[str, Any]:
        assert primary_root.samefile(output / "decode")
        assert kwargs["input_path"].samefile(_INPUT) and kwargs["v01_release_root"].samefile(_RELEASE)
        assert kwargs["expected_source_identity"] == _SOURCE
        assert kwargs["expected_environment_manifest_digest"] == _ENVIRONMENT
        assert kwargs["expected_runtime_dtype"] == "bf16"
        for name in _COMPONENTS:
            root = output / name
            prefix = "" if name == "decode" else name.replace("-", "_") + "_"
            if prefix:
                assert kwargs[prefix + "root"].samefile(root)
            assert kwargs[prefix + "manifest_sha256"] == sha256_bytes((root / "manifest.json").read_bytes())
        readback_calls.append(primary_root)
        return diagnostic

    monkeypatch.setattr(assembly, "verify_policy_real_decode_archive", readback)
    receipt = assembly.assemble_cpu_decode_archives(output, **inputs)
    assert len(readback_calls) == 1 and readback_calls[0].samefile(output / "decode")
    assert receipt["scope"] == "cpu-development" and receipt["runtime_dtype"] == "bf16"
    assert receipt["readback"] == diagnostic
    assert set(receipt["manifest_sha256"]) == set(_COMPONENTS)
    assert set(receipt["worker_receipts"]) == set(inputs["slots"])
    assert not (output / "INCOMPLETE").exists()
    assert (output / "assembly.json").read_bytes() == canonical_json_bytes(receipt) + b"\n"

    for name, kind in _COMPONENTS.items():
        root = output / name
        raw = (root / "manifest.json").read_bytes()
        manifest = strict_json(raw.decode("utf-8"), label="archive assembly test")
        assert receipt["manifest_sha256"][name] == sha256_bytes(raw)
        assert manifest["report_kind"] == kind
        assert manifest["source_identity"] == _SOURCE and manifest["environment_manifest_digest"] == _ENVIRONMENT
        if name != "decode":
            assert manifest["primary_manifest_sha256"] == receipt["manifest_sha256"]["decode"]
        if name == "per-op-reproduction":
            assert manifest["primary_per_op_manifest_sha256"] == receipt["manifest_sha256"]["per-op"]
            assert manifest["decode_reproduction_manifest_sha256"] == receipt["manifest_sha256"]["reproduction"]
        phase = "reproduction" if "reproduction" in name else "primary"
        if name in ("decode", "reproduction"):
            rows = manifest["cases"] if name == "decode" else [manifest["case"]]
            native_cases = _worker_cases(inputs, phase, "native")
            candidate_cases = _worker_cases(inputs, phase, "candidate")
            for row, native, candidate in zip(rows, native_cases, candidate_cases, strict=True):
                assert row == {**native, "paths": {**native["paths"], **candidate["paths"]}}
        if name == "compatibility":
            candidate_cases = _worker_cases(inputs, phase, "candidate")
            for row, candidate in zip(manifest["cases"], candidate_cases, strict=True):
                assert row == {**{key: candidate[key] for key in _IDENTITY_FIELDS}, "paths": candidate["forced_paths"]}
        for role, pin in manifest["packs"].items():
            original, original_receipt = inputs["slots"][f"bf16-{phase}-{role}"]
            assert pin == original_receipt["pack_manifest_sha256"][name]
            copied = TensorPack.open_native(root / role, expected_manifest_sha256=pin)
            source = TensorPack.open_native(original / name, expected_manifest_sha256=pin)
            assert copied.records == source.records


@pytest.mark.parametrize("tamper", ["omit-slot", "cases", "pack", "scope", "rebound-input"])
def test_refuses_incomplete_or_substituted_worker_before_writing(
    tmp_path: Path, inputs: dict[str, Any], tamper: str,
) -> None:
    output = tmp_path / "assembled"
    key = "bf16-primary-native"
    root, receipt = inputs["slots"][key]
    if tamper == "omit-slot":
        del inputs["slots"][key]
    elif tamper == "scope":
        receipt["scope"] = "gpu"
    elif tamper == "rebound-input":
        path = root / "cases.json"
        metadata = strict_json(path.read_bytes(), label="assembly fixture case metadata")
        metadata["cases"][0]["input_digest"] = "0" * 64
        raw = canonical_json_bytes(metadata) + b"\n"
        path.write_bytes(raw)
        receipt["cases_sha256"] = sha256_bytes(raw)
    else:
        member = root / ("cases.json" if tamper == "cases" else "decode/data.bin")
        member.write_bytes(member.read_bytes() + b" ")
    with pytest.raises(EvidenceError):
        assembly.assemble_cpu_decode_archives(output, **inputs)
    assert not output.exists()


def test_refuses_existing_output_and_keeps_incomplete_on_reader_denial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inputs: dict[str, Any],
) -> None:
    output = tmp_path / "existing"
    output.mkdir()
    sentinel = output / "keep"
    sentinel.write_bytes(b"existing output")
    with pytest.raises(EvidenceError, match="new output"):
        assembly.assemble_cpu_decode_archives(output, **inputs)
    assert tuple(output.iterdir()) == (sentinel,) and sentinel.read_bytes() == b"existing output"

    def readback(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise EvidenceError("deliberate reader denial")

    monkeypatch.setattr(assembly, "verify_policy_real_decode_archive", readback)
    denied = tmp_path / "denied"
    with pytest.raises(EvidenceError, match="deliberate reader denial"):
        assembly.assemble_cpu_decode_archives(denied, **inputs)
    assert (denied / "INCOMPLETE").is_file()
    assert not (denied / "assembly.json").exists()
