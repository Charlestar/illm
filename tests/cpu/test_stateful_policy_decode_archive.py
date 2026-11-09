"""Check fixed-20 archive admission and replay orchestration without a runtime."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from illm import stateful_policy_correctness_plan as cli
from illm import stateful_policy_decode_archive as archive
from illm.canonical import canonical_json_bytes, sha256_bytes, sha256_json
from illm.model.spec import SupportedModelSpec
from illm.policy_inputs import GREEDY_SAMPLING_DIGEST, REAL_SUITE_DIGEST
from illm.policy_tensor_evidence import EvidenceError, EvidenceTensor, TensorPack
from illm.stateful_policy_decode_evidence import DecodePathEvidence, DecodeStepEvidence, NativeOracleLogitsStep
from illm.stateful_policy_gate_contract import INPUT_MANIFEST_DIGEST, PROTOCOL_SHA256, REAL_POLICY_MODEL_AUTHORITIES
from illm.stateful_policy_kv_evidence import KVStepEvidence
from illm.stateful_policy_real_golden import load_policy_real_golden
from test_stateful_policy_attention_evidence import _load_spec
from test_stateful_policy_real_golden import _INPUT, _RELEASE


_ROLES = ("A", "B", "C")
_CASE_FIELDS = ("case_id", "input_digest", "sampling_spec_digest")
_SOURCE = {key: sha256_bytes(key.encode()) for key in ("project_root_digest", "bootstrap_digest", "base_lock_digest")}
_OLD_KIND = "illm-stateful-differential-validation-v1"


@dataclass(frozen=True)
class _Archive:
    root: Path
    spec: SupportedModelSpec
    value: dict[str, Any]
    approved: list[dict[str, Any]]

    def write(self) -> str:
        raw = canonical_json_bytes(self.value) + b"\n"
        (self.root / "manifest.json").write_bytes(raw)
        return sha256_bytes(raw)

    def verify(self, pin: str, *, source: dict[str, str] | None = None) -> dict[str, Any]:
        return archive.verify_policy_real_decode_archive(
            self.root, manifest_sha256=pin, input_path=_INPUT, v01_release_root=_RELEASE,
            expected_source_identity=source,
        )


@pytest.fixture(scope="module")
def golden() -> dict[str, Any]:
    return load_policy_real_golden(_INPUT, _RELEASE)


def _make_archive(root: Path, golden: dict[str, Any], dtype: str = "bf16") -> _Archive:
    approved = golden["cases_by_dtype"][dtype]["cases"]
    spec = _load_spec(dtype)
    for pack in ("candidate", "native"):
        (root / pack).mkdir()
    cases = []
    for case in approved:
        paths = {role: {"output_token_ids": list(case["output_token_ids"]), "finish_reason": case["finish_reason"]}
                 for role in _ROLES}
        steps = [case["input_token_ids"] + case["output_token_ids"][:step] for step in range(len(case["output_token_ids"]))]
        cases.append({**{key: case[key] for key in _CASE_FIELDS}, "paths": paths, "d_steps": steps})
    return _Archive(root, spec, {
        "schema_version": 1, "report_kind": archive.ARCHIVE_KIND, "protocol_sha256": PROTOCOL_SHA256,
        "input_manifest_digest": INPUT_MANIFEST_DIGEST, "real_suite_digest": REAL_SUITE_DIGEST, "runtime_dtype": dtype,
        "model_spec": spec.to_dict(), "model_spec_id": spec.spec_id,
        "weight_manifest_digest": REAL_POLICY_MODEL_AUTHORITIES[dtype][1], "source_identity": dict(_SOURCE),
        "environment_manifest_digest": sha256_bytes(b"test environment"),
        "packs": {role: sha256_bytes(role.encode()) for role in ("candidate", "native")}, "cases": cases,
    }, approved)


@pytest.fixture
def carrier(tmp_path: Path, golden: dict[str, Any]) -> _Archive:
    return _make_archive(tmp_path, golden)


def _no_tensor() -> EvidenceTensor:
    raise AssertionError("orchestration fixtures contain no raw tensors")


def _reject_pack_open(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("archive admission must finish before opening the tensor packs")

    monkeypatch.setattr(TensorPack, "open_native", unexpected)


@dataclass
class _ReplayTrace:
    pack_opens: list[tuple[str, str]] = field(default_factory=list)
    paths: list[tuple[str, str]] = field(default_factory=list)
    independent: list[tuple[str, str, tuple[int, ...]]] = field(default_factory=list)
    paired: list[str] = field(default_factory=list)
    inventory_closed: bool = False


def _mock_tapes_and_replay(
    monkeypatch: pytest.MonkeyPatch, carrier: _Archive, *, hard_failure_case: str = "", extra_record: bool = False,
) -> _ReplayTrace:
    trace = _ReplayTrace()
    approved = {case["case_id"]: case for case in carrier.approved}

    def open_pack(root: Path, *, expected_manifest_sha256: str) -> str:
        assert root.samefile(carrier.root / root.name)
        trace.pack_opens.append((root.name, expected_manifest_sha256))
        return root.name

    class Tapes:
        def __init__(self, spec: SupportedModelSpec, candidate: str, native: str) -> None:
            assert spec == carrier.spec and (candidate, native) == ("candidate", "native")

        def decode_path(self, case_id: str, role: str, value: dict[str, Any]) -> DecodePathEvidence:
            trace.paths.append((case_id, role))
            prompt = tuple(approved[case_id]["input_token_ids"])
            output = tuple(value["output_token_ids"])
            steps = []
            for index, token in enumerate(output):
                context = prompt + output[:index]
                positions = (len(context) - 1,) if role == "C" and index else tuple(range(len(context)))
                kv = KVStepEvidence(index, context, token, len(positions), 0, 0, None, "unused", positions)
                steps.append(DecodeStepEvidence(kv, _no_tensor, {}, {}))
            return DecodePathEvidence(tuple(steps), output, value["finish_reason"])

        def native_steps(self, case_id: str, contexts: list[list[int]]) -> tuple[NativeOracleLogitsStep, ...]:
            assert case_id in approved
            return tuple(NativeOracleLogitsStep(index, tuple(context), tuple(range(len(context))), _no_tensor, _no_tensor)
                         for index, context in enumerate(contexts))

        def require_complete_inventory(self) -> None:
            if extra_record:
                raise EvidenceError("tensor inventory contains an unreferenced record")
            trace.inventory_closed = True

    def assert_request(spec: SupportedModelSpec, case_id: str, request: dict[str, Any]) -> None:
        case = approved[case_id]
        assert spec == carrier.spec and request["input_token_ids"] == tuple(case["input_token_ids"])
        assert request["max_new_tokens"] == case["max_new_tokens"] == 8 and request["capacity_tokens"] == 512
        assert request["sampling_spec"].digest == case["sampling_spec_digest"] == GREEDY_SAMPLING_DIGEST

    def replay(spec: SupportedModelSpec, *, case_id: str, path_id: str, path: DecodePathEvidence, **request: Any) -> dict[str, Any]:
        assert_request(spec, case_id, request)
        trace.independent.append((case_id, path_id, path.steps[-1].kv.context_token_ids))
        return {"output_token_ids": list(path.output_token_ids), "finish_reason": path.finish_reason,
                "verification_digest": sha256_json([case_id, path_id, path.output_token_ids])}

    def pair(spec: SupportedModelSpec, *, case_id: str, b_path: DecodePathEvidence, c_path: DecodePathEvidence,
             d_steps: tuple[NativeOracleLogitsStep, ...], **request: Any) -> dict[str, Any]:
        assert_request(spec, case_id, request)
        assert b_path.output_token_ids == c_path.output_token_ids
        assert [step.context_token_ids for step in d_steps] == [step.kv.context_token_ids for step in b_path.steps]
        trace.paired.append(case_id)
        return {"output_token_ids": list(b_path.output_token_ids), "finish_reason": b_path.finish_reason,
                "hard_failure": case_id == hard_failure_case}

    monkeypatch.setattr(TensorPack, "open_native", open_pack)
    monkeypatch.setattr(archive, "DecodeArchiveTapes", Tapes)
    monkeypatch.setattr(archive, "verify_policy_decode_path", replay)
    monkeypatch.setattr(archive, "verify_policy_decode_sequence", pair)
    return trace


@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
def test_replays_approved_fixed20_and_closes_pinned_packs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, golden: dict[str, Any], dtype: str,
) -> None:
    carrier = _make_archive(tmp_path, golden, dtype)
    trace = _mock_tapes_and_replay(monkeypatch, carrier)
    pin = carrier.write()

    report = carrier.verify(pin, source=_SOURCE)

    case_ids = [case["case_id"] for case in carrier.approved]
    assert trace.pack_opens == list(carrier.value["packs"].items())
    assert trace.paths == [(case_id, role) for case_id in case_ids for role in _ROLES]
    assert [(case_id, role) for case_id, role, _ in trace.independent] == [(case_id, "A") for case_id in case_ids]
    assert trace.paired == case_ids and trace.inventory_closed
    assert [case["case_id"] for case in report["cases"]] == case_ids
    assert report["sequence_comparison"]["comparisons"] == 60
    assert report["runtime_dtype"] == dtype and report["archive_manifest_sha256"] == pin
    assert report["status"] == "pass" and report["hard_failure"] is False
    assert report["scope"] == "pinned-real-fixed20-decode-archive-only"
    assert not any(report[key] for key in ("gpu_authorized", "qualification_granted", "runtime_provenance_verified"))
    assert report["verification_digest"] == sha256_json({key: item for key, item in report.items() if key != "verification_digest"})


def test_divergent_b_c_histories_replay_independently_and_fail(carrier: _Archive, monkeypatch: pytest.MonkeyPatch) -> None:
    trace = _mock_tapes_and_replay(monkeypatch, carrier)
    last = carrier.value["cases"][-1]
    case_id = last["case_id"]
    original = last["paths"]["B"]["output_token_ids"][0]
    changed = 0 if original else 1
    last["paths"]["C"]["output_token_ids"][0] = changed

    report = carrier.verify(carrier.write())

    assert case_id not in trace.paired and trace.inventory_closed
    assert [(case, role) for case, role, _ in trace.independent[-3:]] == [(case_id, role) for role in _ROLES]
    offset = len(carrier.approved[-1]["input_token_ids"])
    assert [context[offset] for _, _, context in trace.independent[-3:]] == [original, original, changed]
    assert report["status"] == "fail" and report["hard_failure"] is True
    assert report["cases"][-1]["alignment"] == {"status": "incomplete", "reason": "b_c_histories_diverged"}
    assert set(report["cases"][-1]["independent_path_digests"]) == {"B", "C"}
    sequences = report["cases"][-1]["output_sequences"]
    assert [sequences[role]["output_token_ids"][0] for role in _ROLES] == [original, original, changed]
    failure = report["sequence_comparison"]["first_failure"]
    assert (failure["case_id"], failure["path_id"], failure["first_token_difference"]) == (case_id, "C", 0)


def test_d_must_cover_b_history_before_replay(carrier: _Archive, monkeypatch: pytest.MonkeyPatch) -> None:
    trace = _mock_tapes_and_replay(monkeypatch, carrier)
    carrier.value["cases"][0]["d_steps"].pop()

    with pytest.raises(EvidenceError, match="D-native steps must cover B's full committed history"):
        carrier.verify(carrier.write())
    assert not trace.independent and not trace.paired


def test_tape_inventory_must_close_before_reporting(carrier: _Archive, monkeypatch: pytest.MonkeyPatch) -> None:
    trace = _mock_tapes_and_replay(monkeypatch, carrier, extra_record=True)

    with pytest.raises(EvidenceError, match="unreferenced record"):
        carrier.verify(carrier.write())
    assert len(trace.paired) == 20 and not trace.inventory_closed


def test_external_pin_binds_bytes_before_pack_read(carrier: _Archive, monkeypatch: pytest.MonkeyPatch) -> None:
    _reject_pack_open(monkeypatch)
    pin = carrier.write()
    (carrier.root / "manifest.json").write_bytes(canonical_json_bytes(carrier.value))

    with pytest.raises(EvidenceError, match="external pin"):
        carrier.verify(pin)
    with pytest.raises(EvidenceError, match="external manifest byte SHA-256"):
        carrier.verify("")


@pytest.mark.parametrize(("fault", "message"), [
    ("schema-bool", "unsupported manifest schema or kind"), ("dtype", "approved native profile"),
    ("model-incomplete", "approved native profile"), ("model-id", "approved native profile"),
    ("weight", "approved native profile"), ("source-pin", "different source"), ("source-fields", "source identity fields differ"),
    ("missing-case", "exact fixed-20 case coverage"), ("extra-case", "exact fixed-20 case coverage"),
    ("reorder", "case order or input/sampling identity differs"), ("duplicate", "case order or input/sampling identity differs"),
    ("input", "case order or input/sampling identity differs"), ("sampling", "case order or input/sampling identity differs"),
    ("extra-role", "decode roles fields differ"), ("extra-root", "exactly the manifest and two role packs"),
    ("missing-root", "exactly the manifest and two role packs"), ("legacy-kind", "unsupported manifest schema or kind"),
])
def test_refuses_invalid_carrier_even_with_its_actual_byte_pin(
    carrier: _Archive, monkeypatch: pytest.MonkeyPatch, fault: str, message: str,
) -> None:
    _reject_pack_open(monkeypatch)
    value = carrier.value
    cases = value["cases"]
    if fault == "schema-bool":
        value["schema_version"] = True
    elif fault == "dtype":
        value["runtime_dtype"] = "fp16"
    elif fault == "model-incomplete":
        del value["model_spec"]["activation"]
    elif fault == "model-id":
        value["model_spec_id"] = REAL_POLICY_MODEL_AUTHORITIES["fp16"][0]
    elif fault == "weight":
        value["weight_manifest_digest"] = REAL_POLICY_MODEL_AUTHORITIES["fp16"][1]
    elif fault == "source-pin":
        value["source_identity"]["bootstrap_digest"] = sha256_bytes(b"other bootstrap")
    elif fault == "source-fields":
        value["source_identity"]["git_head"] = "a" * 40
    elif fault == "missing-case":
        cases.pop()
    elif fault == "extra-case":
        cases.append(cases[-1])
    elif fault == "reorder":
        cases[0], cases[1] = cases[1], cases[0]
    elif fault == "duplicate":
        cases[-1] = cases[0]
    elif fault in {"input", "sampling"}:
        field_name = "input_digest" if fault == "input" else "sampling_spec_digest"
        cases[-1][field_name] = sha256_bytes(b"other case contract")
    elif fault == "extra-role":
        cases[-1]["paths"]["D-native"] = cases[-1]["paths"]["A"]
    elif fault == "extra-root":
        (carrier.root / "extra").touch()
    elif fault == "missing-root":
        (carrier.root / "native").rmdir()
    else:
        value["report_kind"] = _OLD_KIND

    with pytest.raises(EvidenceError, match=message):
        carrier.verify(carrier.write(), source=_SOURCE)


@pytest.mark.parametrize("hard_failure", [False, True])
def test_check_raw_decode_cli_returns_replay_status_with_source_binding(
    carrier: _Archive, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], hard_failure: bool,
) -> None:
    last_case = carrier.approved[-1]["case_id"] if hard_failure else ""
    _mock_tapes_and_replay(monkeypatch, carrier, hard_failure_case=last_case)
    source_calls: list[Path] = []

    def source_identity(path: Path) -> dict[str, str]:
        source_calls.append(path)
        return _SOURCE

    monkeypatch.setattr(cli, "reference_source_identity", source_identity)
    pin = carrier.write()
    source_root = _INPUT.parents[2]
    result = cli.main(["check-raw-decode", str(_INPUT), str(_RELEASE), str(carrier.root),
                       "--archive-manifest-sha256", pin, "--source-root", str(source_root)])

    assert result == (2 if hard_failure else 0) and source_calls == [source_root]
    captured = capsys.readouterr()
    assert not captured.err
    report = json.loads(captured.out)
    assert report["declared_source_identity"] == _SOURCE and report["archive_manifest_sha256"] == pin
    assert report["hard_failure"] is hard_failure and report["cases"][-1]["hard_failure"] is hard_failure
    assert report["sequence_comparison"]["status"] == "pass"


def test_check_raw_decode_cli_rejects_legacy_real_smoke_layout(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "report").mkdir()
    (tmp_path / "raw").mkdir()
    report = canonical_json_bytes({"schema_version": 1, "report_kind": _OLD_KIND, "mode": "real-smoke", "status": "fail"})
    (tmp_path / "report" / "stateful-validation-report.json").write_bytes(report)
    (tmp_path / "INCOMPLETE").touch()

    assert cli.main(["check-raw-decode", str(_INPUT), str(_RELEASE), str(tmp_path),
                     "--archive-manifest-sha256", sha256_bytes(report)]) == 1
    captured = capsys.readouterr()
    refusal = json.loads(captured.err)
    assert not captured.out and refusal["status"] == "invalid_input" and refusal["gpu_authorized"] is False
    assert "exactly the manifest and two role packs" in refusal["error"]
