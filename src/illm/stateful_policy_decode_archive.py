"""Verify one pinned BF16 or FP16 fixed-20 decode archive without executing it."""

from __future__ import annotations

from collections.abc import Mapping
from itertools import islice
from pathlib import Path
from typing import Any, cast

from illm.canonical import canonical_json_bytes, sha256_bytes, sha256_json
from illm.model.spec import SupportedModelSpec
from illm.policy_cpu_numerical_contract import plain_path, strict_json, tensor_id
from illm.policy_inputs import REAL_SUITE_DIGEST
from illm.policy_tensor_evidence import EvidenceError, EvidenceTensor, TensorPack
from illm.reference_qualification import SOURCE_FIELDS, _digest, _fs
from illm.sampling import SamplingSpec
from illm.stateful_policy_decode_archive_tapes import DecodeArchiveTapes
from illm.stateful_policy_decode_evidence import DecodePathEvidence, verify_policy_decode_path, verify_policy_decode_sequence
from illm.stateful_policy_gate_contract import INPUT_MANIFEST_DIGEST, PROTOCOL_SHA256, REAL_POLICY_MODEL_AUTHORITIES
from illm.stateful_policy_op_evidence import verify_policy_compatibility_case, verify_policy_op_case
from illm.stateful_policy_real_golden import _REAL_CAPACITY_TOKENS, _compare_real_sequences, load_policy_real_golden
from illm.stateful_policy_release_documents import _read_bounded


ARCHIVE_KIND = "illm-v02-policy-real-decode-archive-v1"
REPRODUCTION_ARCHIVE_KIND = "illm-v02-policy-real-decode-reproduction-v1"
PER_OP_ARCHIVE_KIND = "illm-v02-policy-real-op-archive-v1"
PER_OP_REPRODUCTION_ARCHIVE_KIND = "illm-v02-policy-real-op-reproduction-v1"
COMPATIBILITY_ARCHIVE_KIND = "illm-v02-policy-real-compatibility-archive-v1"
_MANIFEST_LIMIT = 4 * 1024**2
_MANIFEST_FIELDS = {
    "schema_version", "report_kind", "protocol_sha256", "input_manifest_digest", "real_suite_digest",
    "runtime_dtype", "model_spec", "model_spec_id", "weight_manifest_digest", "source_identity",
    "environment_manifest_digest", "packs", "cases",
}
_CASE_FIELDS = ("case_id", "input_digest", "sampling_spec_digest")
_ROLES = ("A", "B", "C")
_PACKS = ("candidate", "native")
_REPRODUCTION_CASE_ID = "fixed-greedy-00"
_COMPANION_BINDINGS = (
    "protocol_sha256", "runtime_dtype", "model_spec_id", "weight_manifest_digest", "source_identity", "environment_manifest_digest",
)
_COMPANION_FIELDS = {"schema_version", "report_kind", "primary_manifest_sha256", "packs", *_COMPANION_BINDINGS}


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise EvidenceError("real decode archive: " + reason)


def _closed(value: object, fields: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or value.keys() != fields:
        raise EvidenceError(f"real decode archive: {label} fields differ")
    return cast(dict[str, Any], value)


def _pinned_manifest(root: Path, expected_sha256: str, fields: set[str]) -> dict[str, Any]:
    _require(_digest(expected_sha256), "an external manifest byte SHA-256 is required")
    names = {"manifest.json", *_PACKS}
    _require(root.is_dir() and {item.name for item in islice(root.iterdir(), len(names) + 1)} == names,
             "root must contain exactly the manifest and two role packs")
    raw = _read_bounded(root / "manifest.json", _MANIFEST_LIMIT, label="real decode archive manifest")
    _require(sha256_bytes(raw) == expected_sha256, "manifest bytes differ from the external pin")
    value = _closed(strict_json(raw.decode("utf-8"), label="real decode archive manifest"), fields, "manifest")
    packs = _closed(value["packs"], set(_PACKS), "pack byte pins")
    _require(all(_digest(item) for item in packs.values()), "pack manifest byte pins are invalid")
    return value


def _manifest(root: Path, expected_sha256: str, expected_source: Mapping[str, str] | None) -> tuple[dict[str, Any], SupportedModelSpec]:
    value = _pinned_manifest(root, expected_sha256, _MANIFEST_FIELDS)
    _require(type(value["schema_version"]) is int and value["schema_version"] == 1 and value["report_kind"] == ARCHIVE_KIND,
             "unsupported manifest schema or kind")
    _require(value["protocol_sha256"] == PROTOCOL_SHA256 and value["input_manifest_digest"] == INPUT_MANIFEST_DIGEST
             and value["real_suite_digest"] == REAL_SUITE_DIGEST, "protocol or approved input identity differs")
    source = _closed(value["source_identity"], SOURCE_FIELDS, "source identity")
    _require(all(_digest(item) for item in source.values()) and _digest(value["environment_manifest_digest"]),
             "invalid source or environment identity")
    if expected_source is not None:
        _require(source == dict(expected_source), "archive belongs to different source")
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


def _companion_manifest(
    root: Path, pin: str, primary_root: Path, primary_pin: str, primary: Mapping[str, Any],
    *, label: str, kind: str, fields: set[str],
) -> dict[str, Any]:
    _require(not root.is_relative_to(primary_root) and not primary_root.is_relative_to(root),
             f"primary and {label} roots must be separate")
    value = _pinned_manifest(root, pin, fields)
    _require(type(value["schema_version"]) is int and value["schema_version"] == 1
             and value["report_kind"] == kind, f"unsupported {label} schema or kind")
    _require(value["primary_manifest_sha256"] == primary_pin and all(value[key] == primary[key] for key in _COMPANION_BINDINGS),
             f"{label} primary, dtype, model, source or environment binding differs")
    return value


def _reproduction_manifest(
    root: Path, pin: str, primary_root: Path, primary_pin: str, primary: Mapping[str, Any],
) -> dict[str, Any]:
    value = _companion_manifest(root, pin, primary_root, primary_pin, primary, label="reproduction",
                                kind=REPRODUCTION_ARCHIVE_KIND, fields={*_COMPANION_FIELDS, "case"})
    case = _closed(value["case"], {*_CASE_FIELDS, "paths", "d_steps"}, "reproduction case")
    _require(case["case_id"] == _REPRODUCTION_CASE_ID, "reproduction must contain fixed-greedy-00")
    _closed(case["paths"], set(_ROLES), "reproduction roles")
    return value


class _OpArchive:
    """Load captured boundaries by role and close the additional pack inventories."""

    def __init__(self, spec: SupportedModelSpec, root: Path, pin: str, pack_pins: Mapping[str, str]) -> None:
        self._spec = spec
        self._pin = pin
        self._pack_pins = dict(pack_pins)
        self._packs = {name: TensorPack.open_native(root / name, expected_manifest_sha256=pack_pins[name]) for name in _PACKS}
        self._used: dict[str, set[str]] = {name: set() for name in _PACKS}

    def load(self, role: str, case_id: str, step: int, op: str, position: int | None, shape: tuple[int, ...]) -> EvidenceTensor:
        _require(role in ("B", "C", "D-native"), "invalid per-op tensor role")
        name = "native" if role == "D-native" else "candidate"
        pack = self._packs[name]
        identifier = tensor_id(role, case_id, step, op, position)
        record = pack.records.get(identifier)
        if record is None:
            raise EvidenceError(f"per-op archive tensor is missing: {identifier}")
        _require(record["dtype"] == self._spec.runtime_dtype and record["shape"] == shape,
                 f"per-op tensor shape or storage dtype differs: {identifier}")
        self._used[name].add(identifier)
        return pack.tensor(identifier)

    def report(self, cases: list[dict[str, object]]) -> dict[str, object]:
        for name, pack in self._packs.items():
            _require(self._used[name] == set(pack.records), f"per-op {name} pack has unreferenced or foreign records")
        statuses = {case["status"] for case in cases}
        status = "fail" if "fail" in statuses else "incomplete" if "incomplete" in statuses else "pass"
        result: dict[str, object] = {
            "scope": "pinned-real-fixed20-per-op-archive-only", "archive_manifest_sha256": self._pin,
            "pack_manifest_sha256": self._pack_pins, "cases": cases, "status": status,
            "hard_failure": any(case["hard_failure"] is True for case in cases), "runtime_provenance_verified": False,
        }
        result["verification_digest"] = sha256_json(result)
        return result

    def compare_reproduction(
        self, root: Path, pin: str, manifest: Mapping[str, Any], fixed_case: Mapping[str, object],
    ) -> dict[str, object]:
        repeated = tuple(TensorPack.open_native(root / name, expected_manifest_sha256=manifest["packs"][name])
                         for name in _PACKS)
        reference = tuple(self._packs[name] for name in _PACKS)
        comparisons, failures, first = _compare_pack_records(_REPRODUCTION_CASE_ID, reference, repeated)
        incomplete = fixed_case["alignment_incomplete_reason"]
        result: dict[str, object] = {
            "scope": "fixed00-per-op-native-byte-parity-only", "case_id": _REPRODUCTION_CASE_ID,
            "runtime_dtype": self._spec.runtime_dtype, "primary_manifest_sha256": manifest["primary_manifest_sha256"],
            "primary_per_op_manifest_sha256": self._pin, "primary_per_op_pack_manifest_sha256": self._pack_pins,
            "decode_reproduction_manifest_sha256": manifest["decode_reproduction_manifest_sha256"],
            "per_op_reproduction_manifest_sha256": pin, "pack_manifest_sha256": manifest["packs"],
            "status": "fail" if failures else "incomplete" if incomplete else "pass",
            "hard_failure": bool(failures or incomplete), "alignment_incomplete_reason": incomplete,
            "tensor_comparisons": comparisons, "tensor_failures": failures, "first_tensor_failure": first,
            "process_independence_verified": False, "runtime_provenance_verified": False,
        }
        result["verification_digest"] = sha256_json(result)
        return result


def _compare_pack_records(
    case_id: str, reference_packs: tuple[TensorPack, ...], repeated_packs: tuple[TensorPack, ...],
) -> tuple[int, int, dict[str, object] | None]:
    comparisons = failures = 0
    first: dict[str, object] | None = None
    for name, reference, repeated in zip(_PACKS, reference_packs, repeated_packs, strict=True):
        expected_ids = {identifier for identifier in reference.records if identifier.split("/", 2)[1:2] == [case_id]}
        actual_ids = set(repeated.records)
        for identifier in sorted(expected_ids ^ actual_ids):
            failures += 1
            if first is None:
                first = {"pack": name, "tensor_id": identifier,
                         "reason": "missing_reproduction_tensor" if identifier in expected_ids else "extra_reproduction_tensor"}
        for identifier in sorted(expected_ids & actual_ids):
            comparisons += 1
            left, right = reference.records[identifier], repeated.records[identifier]
            same_layout = left["dtype"] == right["dtype"] and left["shape"] == right["shape"]
            if not same_layout or reference.tensor_bytes(identifier) != repeated.tensor_bytes(identifier):
                failures += 1
                if first is None:
                    first = {"pack": name, "tensor_id": identifier, "reason": "native_bytes" if same_layout else "layout",
                             "expected_sha256": left["sha256"], "actual_sha256": right["sha256"]}
    return comparisons, failures, first


def _compare_reproduction(
    spec: SupportedModelSpec, root: Path, pin: str, manifest: Mapping[str, Any],
    primary_case: Mapping[str, Any], primary_packs: tuple[TensorPack, TensorPack],
) -> dict[str, Any]:
    case_id = _REPRODUCTION_CASE_ID
    case = manifest["case"]
    _require(all(case[key] == primary_case[key] for key in _CASE_FIELDS), "reproduction case/input/sampling identity differs")
    candidate = TensorPack.open_native(root / "candidate", expected_manifest_sha256=manifest["packs"]["candidate"])
    native = TensorPack.open_native(root / "native", expected_manifest_sha256=manifest["packs"]["native"])
    tapes = DecodeArchiveTapes(spec, candidate, native)
    for role in _ROLES:
        tapes.decode_path(case_id, role, case["paths"][role])
    tapes.native_steps(case_id, case["d_steps"])
    tapes.require_complete_inventory()

    def role_digests(record: Mapping[str, Any]) -> dict[str, str]:
        return {**{role: sha256_json(record["paths"][role]) for role in _ROLES}, "D-native": sha256_json(record["d_steps"])}

    reference_digests, replay_digests = role_digests(primary_case), role_digests(case)
    mismatches = [role for role in reference_digests if reference_digests[role] != replay_digests[role]]
    comparisons, failures, first = _compare_pack_records(case_id, primary_packs, (candidate, native))

    failed = bool(mismatches or failures)
    result: dict[str, Any] = {
        "scope": "fixed00-decode-tape-and-native-byte-parity-only", "case_id": case_id, "runtime_dtype": spec.runtime_dtype,
        "primary_manifest_sha256": manifest["primary_manifest_sha256"], "reproduction_manifest_sha256": pin,
        "pack_manifest_sha256": manifest["packs"], "status": "fail" if failed else "pass", "hard_failure": failed,
        "tensor_comparisons": comparisons, "tensor_failures": failures, "first_tensor_failure": first,
        "primary_tape_digests": reference_digests, "reproduction_tape_digests": replay_digests, "metadata_mismatches": mismatches,
        "process_independence_verified": False, "runtime_provenance_verified": False,
    }
    result["verification_digest"] = sha256_json(result)
    return result


def verify_policy_real_decode_archive(
    root: Path, *, manifest_sha256: str, input_path: Path, v01_release_root: Path,
    expected_source_identity: Mapping[str, str] | None = None,
    expected_environment_manifest_digest: str | None = None, expected_runtime_dtype: str | None = None,
    reproduction_root: Path | None = None, reproduction_manifest_sha256: str | None = None,
    per_op_root: Path | None = None, per_op_manifest_sha256: str | None = None,
    compatibility_root: Path | None = None, compatibility_manifest_sha256: str | None = None,
    per_op_reproduction_root: Path | None = None, per_op_reproduction_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Read every native tensor referenced by an aligned case and derive scoped facts.

    The manifest pins bind the supplied archives. A matching reproduction
    proves parity of the captured decode data. Process, device and worker
    provenance require separately checked runtime evidence.

    A per-op companion contains captures for the comparable prefill and first
    decode inputs. An unaligned first decode is reported as incomplete.
    Per-op reproduction additionally compares all captured fixed-00 operator
    bytes against the pinned primary per-op inventory.
    A compatibility companion compares on A's independently replayed history
    and retains finite tolerance misses on a separate report-only axis.
    """
    root = plain_path(_fs(root))
    value, spec = _manifest(root, manifest_sha256, expected_source_identity)
    if expected_environment_manifest_digest is not None:
        _require(value["environment_manifest_digest"] == expected_environment_manifest_digest,
                 "archive belongs to a different environment")
    if expected_runtime_dtype is not None:
        _require(spec.runtime_dtype == expected_runtime_dtype, "archive belongs to a different runtime dtype")
    _require((reproduction_root is None) == (reproduction_manifest_sha256 is None),
             "reproduction root and manifest byte pin are both required")
    reproduction = None
    if reproduction_root is not None and reproduction_manifest_sha256 is not None:
        replay_root = plain_path(_fs(reproduction_root))
        replay_manifest = _reproduction_manifest(replay_root, reproduction_manifest_sha256, root, manifest_sha256, value)
        reproduction = (replay_root, reproduction_manifest_sha256, replay_manifest)
    _require((per_op_root is None) == (per_op_manifest_sha256 is None), "per-op root and manifest byte pin are both required")
    per_op = None
    if per_op_root is not None and per_op_manifest_sha256 is not None:
        op_root = plain_path(_fs(per_op_root))
        op_manifest = _companion_manifest(op_root, per_op_manifest_sha256, root, manifest_sha256, value,
                                          label="per-op", kind=PER_OP_ARCHIVE_KIND, fields=_COMPANION_FIELDS)
        per_op = (op_root, per_op_manifest_sha256, op_manifest["packs"])
    _require((compatibility_root is None) == (compatibility_manifest_sha256 is None),
             "compatibility root and manifest byte pin are both required")
    compatibility = None
    if compatibility_root is not None and compatibility_manifest_sha256 is not None:
        compat_root = plain_path(_fs(compatibility_root))
        compat_manifest = _companion_manifest(
            compat_root, compatibility_manifest_sha256, root, manifest_sha256, value, label="compatibility",
            kind=COMPATIBILITY_ARCHIVE_KIND, fields={*_COMPANION_FIELDS, "cases"},
        )
        compatibility = (compat_root, compatibility_manifest_sha256, compat_manifest)
    _require((per_op_reproduction_root is None) == (per_op_reproduction_manifest_sha256 is None),
             "per-op reproduction root and manifest byte pin are both required")
    per_op_reproduction = None
    if per_op_reproduction_root is not None and per_op_reproduction_manifest_sha256 is not None:
        if per_op is None or reproduction is None:
            raise EvidenceError("per-op reproduction requires primary per-op and decode reproduction archives")
        repeated_root = plain_path(_fs(per_op_reproduction_root))
        companion_roots = (per_op[0], reproduction[0]) if compatibility is None else (per_op[0], reproduction[0], compatibility[0])
        for companion_root in companion_roots:
            _require(not repeated_root.is_relative_to(companion_root) and not companion_root.is_relative_to(repeated_root),
                     "per-op reproduction and other companion roots must be separate")
        repeated_manifest = _companion_manifest(
            repeated_root, per_op_reproduction_manifest_sha256, root, manifest_sha256, value, label="per-op reproduction",
            kind=PER_OP_REPRODUCTION_ARCHIVE_KIND,
            fields={*_COMPANION_FIELDS, "primary_per_op_manifest_sha256", "decode_reproduction_manifest_sha256"},
        )
        _require(repeated_manifest["primary_per_op_manifest_sha256"] == per_op[1]
                 and repeated_manifest["decode_reproduction_manifest_sha256"] == reproduction[1],
                 "per-op reproduction companion manifest binding differs")
        per_op_reproduction = (repeated_root, per_op_reproduction_manifest_sha256, repeated_manifest)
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
    forced_cases = []
    if compatibility is not None:
        compat_cases = compatibility[2]["cases"]
        _require(isinstance(compat_cases, list) and len(compat_cases) == len(checked_cases),
                 "compatibility requires exact fixed-20 case coverage")
        for item, primary in zip(compat_cases, checked_cases, strict=True):
            compat_case = _closed(item, {*_CASE_FIELDS, "paths"}, "compatibility case")
            _require(all(compat_case[key] == primary[key] for key in _CASE_FIELDS),
                     "compatibility case order or input/sampling identity differs")
            forced_cases.append(_closed(compat_case["paths"], {"B", "C"}, "teacher-forced paths"))

    candidate = TensorPack.open_native(root / "candidate", expected_manifest_sha256=value["packs"]["candidate"])
    native = TensorPack.open_native(root / "native", expected_manifest_sha256=value["packs"]["native"])
    tapes = DecodeArchiveTapes(spec, candidate, native)
    op_archive = _OpArchive(spec, *per_op) if per_op is not None else None
    forced_tapes = None
    if compatibility is not None:
        compat_root, _, compat_manifest = compatibility
        forced_candidate = TensorPack.open_native(compat_root / "candidate", expected_manifest_sha256=compat_manifest["packs"]["candidate"])
        forced_native = TensorPack.open_native(compat_root / "native", expected_manifest_sha256=compat_manifest["packs"]["native"])
        forced_tapes = DecodeArchiveTapes(spec, forced_candidate, forced_native)
    sampling = SamplingSpec(actual_seed=7)
    observed: list[Mapping[str, object]] = []
    results: list[dict[str, Any]] = []
    op_cases: list[dict[str, object]] = []
    compatibility_cases: list[dict[str, object]] = []
    for index, (case, expected) in enumerate(zip(checked_cases, expected_cases, strict=True)):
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
        if op_archive is not None:
            op_cases.append(verify_policy_op_case(spec, case_id=case_id, b_path=b, c_path=c, d_steps=d, load=op_archive.load))
        if forced_tapes is not None:
            a_outputs = tuple(cast(list[int], a["output_token_ids"]))
            forced = forced_cases[index]
            compatibility_cases.append(verify_policy_compatibility_case(
                spec, case_id=case_id, a_path=paths["A"],
                b_steps=forced_tapes.forced_steps(case_id, "B", forced["B"], a_outputs),
                c_steps=forced_tapes.forced_steps(case_id, "C", forced["C"], a_outputs),
                load=forced_tapes.forced_operation,
            ))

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
    if reproduction is not None:
        replay_root, replay_pin, replay_manifest = reproduction
        report = _compare_reproduction(spec, replay_root, replay_pin, replay_manifest, checked_cases[0], (candidate, native))
        result["reproduction"] = report
        if report["hard_failure"]:
            result.update(status="fail", hard_failure=True)
    if op_archive is not None:
        op_report = op_archive.report(op_cases)
        result["per_op"] = op_report
        if op_report["hard_failure"] is True:
            result.update(status="fail", hard_failure=True)
        if per_op_reproduction is not None:
            op_replay_root, op_replay_pin, op_replay_manifest = per_op_reproduction
            op_replay = op_archive.compare_reproduction(op_replay_root, op_replay_pin, op_replay_manifest, op_cases[0])
            result["per_op_reproduction"] = op_replay
            if op_replay["hard_failure"] is True:
                result.update(status="fail", hard_failure=True)
    if compatibility is not None and forced_tapes is not None:
        forced_tapes.require_complete_inventory()
        _, compat_pin, compat_manifest = compatibility
        status = "fail" if any(case["status"] == "fail" for case in compatibility_cases) else "pass"
        hard = any(case["hard_failure"] is True for case in compatibility_cases)
        compat_report = {
            "scope": "pinned-real-fixed20-a-history-compatibility-only", "archive_manifest_sha256": compat_pin,
            "pack_manifest_sha256": compat_manifest["packs"], "status": status, "legacy_elementwise_compatibility": status,
            "hard_failure": hard, "runtime_provenance_verified": False, "cases": compatibility_cases,
        }
        compat_report["verification_digest"] = sha256_json(compat_report)
        result["compatibility"] = compat_report
        if hard:
            result.update(status="fail", hard_failure=True)
    result["verification_digest"] = sha256_json(result)
    return result
