"""Torch-free v1.1.0 External Gap Study manifests, equal-budget ledger, R2 skip writer, and verifier."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, NoReturn

from illm.benchmark.metrics import STUDY_METRIC_REGISTRY_ID, study_metric_registry, study_registry_digest
from illm.canonical import canonical_json_bytes, sha256_file, sha256_json
from illm.config import assert_plain_c_path, parse_json_in_yaml
from illm.domain.errors import ErrorCode, IllmError

__all__ = [
    "DEFAULT_EQUAL_BUDGET",
    "EXTERNAL_SKIP_FORBIDDEN_NUMERIC_KEYS",
    "EqualBudgetLedger",
    "ExternalBaselineManifestV1",
    "ExternalGapStudyManifestV1",
    "PINNED_SGLANG_TAG",
    "PINNED_VLLM_TAG",
    "R2_EXECUTION_POLICY",
    "R2_SKIP_REASON",
    "R2_SKIP_STATUS",
    "build_r2_skip_record",
    "default_external_baseline_manifest",
    "default_external_gap_metric_registry_schema",
    "render_r2_gap_report",
    "verify_external_gap_evidence",
    "write_r2_external_gap_outputs",
]

PINNED_VLLM_TAG = "v0.7.3"
PINNED_SGLANG_TAG = "v0.4.3.post2"
R2_EXECUTION_POLICY = "r2_skip_external_containers"
R2_SKIP_STATUS = "skipped_disk_policy"
R2_SKIP_REASON = "skipped_per_r2_disk_policy_external_containers_excluded"

DEFAULT_EQUAL_BUDGET: dict[str, Any] = {
    "timebox_weeks": 3,
    "max_gpu_hours": 8.0,
    "max_candidate_configs": 12,
    "max_pilots": 3,
    "confirmation_runs": 5,
}

EXTERNAL_SKIP_FORBIDDEN_NUMERIC_KEYS: frozenset[str] = frozenset({
    "goodput_rps",
    "ttft_s",
    "ttft_p99_s",
    "itl_s",
    "itl_p99_s",
    "tpot_s",
    "e2e_s",
    "server_e2e_p99_s",
    "client_e2e_p99_s",
    "throughput",
    "requests_per_second",
    "tokens_per_second",
    "peak_gpu_bytes",
    "illm.benchmark.request_goodput.slo.v1",
    "illm.server.ttft.request_weighted.p99.v1",
    "illm.server.itl.token_weighted.p99.v1",
    "illm.client.e2e.request_weighted.p99.v1",
})

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_GIT_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")


def _fail(message: str, details: Mapping[str, Any] | None = None) -> NoReturn:
    raise IllmError(ErrorCode.INVALID_ARGUMENT, message, dict(details) if details else None)


def _require_hex64(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or _HEX64_RE.fullmatch(value) is None:
        _fail(f"{field_name} must be a 64-character lowercase hex SHA-256 digest", {"field": field_name})
    return value


def _require_nonempty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail(f"{field_name} must be a non-empty string", {"field": field_name})
    return value


def _require_mapping(value: Any, field_name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping) or not value:
        _fail(f"{field_name} must be a non-empty mapping", {"field": field_name})
    return dict(value)


def _check_or_compute_digest(payload: Mapping[str, Any], provided: str, field_name: str) -> str:
    expected = sha256_json(payload)
    if not provided:
        return expected
    _require_hex64(provided, field_name)
    if provided != expected:
        _fail(
            f"{field_name} mismatch: expected {expected}, got {provided}",
            {"field": field_name, "expected": expected, "actual": provided},
        )
    return expected


def _validate_equal_budget(budget: Mapping[str, Any], *, label: str) -> dict[str, Any]:
    required_keys = {"timebox_weeks", "max_gpu_hours", "max_candidate_configs", "max_pilots", "confirmation_runs"}
    if set(budget.keys()) != required_keys:
        _fail(f"{label} keys must be {sorted(required_keys)}", {"keys": sorted(budget.keys())})
    if type(budget["timebox_weeks"]) is not int or not (1 <= budget["timebox_weeks"] <= 3):
        _fail(f"{label}.timebox_weeks must be in [1, 3]")
    gpu_hours = budget["max_gpu_hours"]
    if isinstance(gpu_hours, bool) or not isinstance(gpu_hours, (int, float)) or not math.isfinite(float(gpu_hours)) or float(gpu_hours) != 8.0:
        _fail(f"{label}.max_gpu_hours must equal 8.0")
    if type(budget["max_candidate_configs"]) is not int or budget["max_candidate_configs"] != 12:
        _fail(f"{label}.max_candidate_configs must equal 12")
    if type(budget["max_pilots"]) is not int or budget["max_pilots"] != 3:
        _fail(f"{label}.max_pilots must equal 3")
    if type(budget["confirmation_runs"]) is not int or budget["confirmation_runs"] != 5:
        _fail(f"{label}.confirmation_runs must equal 5")
    return {
        "timebox_weeks": int(budget["timebox_weeks"]),
        "max_gpu_hours": 8.0,
        "max_candidate_configs": 12,
        "max_pilots": 3,
        "confirmation_runs": 5,
    }


def _validate_engine_pin(entry: Mapping[str, Any], *, expected_engine: str, expected_tag: str) -> dict[str, Any]:
    required = {
        "engine",
        "release_tag",
        "upstream_repo",
        "release_url",
        "package_spec",
        "container_image",
        "commit_sha",
        "commit_metadata_status",
        "installed",
        "container_pulled",
        "selection_evidence",
    }
    if set(entry.keys()) != required:
        _fail(
            f"ExternalBaselineManifestV1.{expected_engine} keys do not match schema v1",
            {"missing": sorted(required - set(entry.keys())), "extra": sorted(set(entry.keys()) - required)},
        )
    if entry["engine"] != expected_engine:
        _fail(f"expected engine {expected_engine!r}, got {entry['engine']!r}")
    if entry["release_tag"] != expected_tag:
        _fail(f"{expected_engine} release_tag must be frozen to {expected_tag!r}, got {entry['release_tag']!r}")
    _require_nonempty_str(entry["upstream_repo"], f"{expected_engine}.upstream_repo")
    _require_nonempty_str(entry["release_url"], f"{expected_engine}.release_url")
    _require_nonempty_str(entry["package_spec"], f"{expected_engine}.package_spec")
    _require_nonempty_str(entry["container_image"], f"{expected_engine}.container_image")
    commit_sha = entry["commit_sha"]
    if commit_sha is not None and (not isinstance(commit_sha, str) or _GIT_SHA40_RE.fullmatch(commit_sha) is None):
        _fail(f"{expected_engine}.commit_sha must be None or a 40-char lowercase git SHA")
    _require_nonempty_str(entry["commit_metadata_status"], f"{expected_engine}.commit_metadata_status")
    if type(entry["installed"]) is not bool or type(entry["container_pulled"]) is not bool:
        _fail(f"{expected_engine}.installed and container_pulled must be bool")
    _require_nonempty_str(entry["selection_evidence"], f"{expected_engine}.selection_evidence")
    return dict(entry)


@dataclass(frozen=True, slots=True)
class ExternalBaselineManifestV1:
    """Frozen upstream vLLM/SGLang baseline selection & compatibility boundary."""

    vllm: dict[str, Any]
    sglang: dict[str, Any]
    compatibility_boundary: dict[str, Any]
    selection_rule: str
    schema_version: int = 1
    manifest_digest: str = ""

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "unsupported ExternalBaselineManifestV1 schema_version")
        vllm_clean = _validate_engine_pin(
            _require_mapping(self.vllm, "vllm"),
            expected_engine="vllm",
            expected_tag=PINNED_VLLM_TAG,
        )
        sglang_clean = _validate_engine_pin(
            _require_mapping(self.sglang, "sglang"),
            expected_engine="sglang",
            expected_tag=PINNED_SGLANG_TAG,
        )
        compat = _require_mapping(self.compatibility_boundary, "compatibility_boundary")
        for key in ("cuda_version", "pytorch_version", "driver_boundary", "hardware_class"):
            _require_nonempty_str(compat.get(key), f"compatibility_boundary.{key}")
        _require_nonempty_str(self.selection_rule, "selection_rule")

        payload = {
            "schema_version": self.schema_version,
            "vllm": vllm_clean,
            "sglang": sglang_clean,
            "compatibility_boundary": compat,
            "selection_rule": self.selection_rule,
        }
        digest_val = _check_or_compute_digest(payload, self.manifest_digest, "manifest_digest")
        object.__setattr__(self, "vllm", vllm_clean)
        object.__setattr__(self, "sglang", sglang_clean)
        object.__setattr__(self, "compatibility_boundary", compat)
        object.__setattr__(self, "manifest_digest", digest_val)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "vllm": dict(self.vllm),
            "sglang": dict(self.sglang),
            "compatibility_boundary": dict(self.compatibility_boundary),
            "selection_rule": self.selection_rule,
            "manifest_digest": self.manifest_digest,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ExternalBaselineManifestV1:
        required = {
            "schema_version",
            "vllm",
            "sglang",
            "compatibility_boundary",
            "selection_rule",
            "manifest_digest",
        }
        if set(raw.keys()) != required:
            raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "ExternalBaselineManifestV1 fields do not match schema v1")
        return cls(
            schema_version=raw["schema_version"],
            vllm=raw["vllm"],
            sglang=raw["sglang"],
            compatibility_boundary=raw["compatibility_boundary"],
            selection_rule=raw["selection_rule"],
            manifest_digest=raw["manifest_digest"],
        )


def default_external_baseline_manifest() -> ExternalBaselineManifestV1:
    """Return the frozen v1.1.0 ExternalBaselineManifestV1 pinning vLLM v0.7.3 and SGLang v0.4.3.post2."""
    return ExternalBaselineManifestV1(
        vllm={
            "engine": "vllm",
            "release_tag": PINNED_VLLM_TAG,
            "upstream_repo": "https://github.com/vllm-project/vllm",
            "release_url": f"https://github.com/vllm-project/vllm/releases/tag/{PINNED_VLLM_TAG}",
            "package_spec": "vllm==0.7.3",
            "container_image": f"vllm/vllm-openai:{PINNED_VLLM_TAG}",
            "commit_sha": None,
            "commit_metadata_status": "pinned_upstream_release_tag_r2_container_not_pulled",
            "installed": False,
            "container_pulled": False,
            "selection_evidence": (
                "Pinned upstream vLLM v0.7.3 selected as latest cutoff release compatible with "
                "CUDA 12.6 / PyTorch 2.6 / NVIDIA sm_86 (RTX 3070) single-GPU boundary; "
                "container and wheel excluded under R2 disk-space policy."
            ),
        },
        sglang={
            "engine": "sglang",
            "release_tag": PINNED_SGLANG_TAG,
            "upstream_repo": "https://github.com/sgl-project/sglang",
            "release_url": f"https://github.com/sgl-project/sglang/releases/tag/{PINNED_SGLANG_TAG}",
            "package_spec": "sglang==0.4.3.post2",
            "container_image": f"lmsysorg/sglang:{PINNED_SGLANG_TAG}",
            "commit_sha": None,
            "commit_metadata_status": "pinned_upstream_release_tag_r2_container_not_pulled",
            "installed": False,
            "container_pulled": False,
            "selection_evidence": (
                "Pinned upstream SGLang v0.4.3.post2 selected as latest cutoff release compatible with "
                "CUDA 12.6 / PyTorch 2.6 / NVIDIA sm_86 (RTX 3070) single-GPU boundary; "
                "container and wheel excluded under R2 disk-space policy."
            ),
        },
        compatibility_boundary={
            "cuda_version": "12.6",
            "pytorch_version": "2.6",
            "driver_boundary": ">=560.35.03 (CUDA 12.6 compatible)",
            "hardware_class": "single-gpu-nvidia-rtx-3070-sm86",
            "illm_runtime_torch": "2.8.0+cu126",
            "r2_disk_policy": R2_EXECUTION_POLICY,
        },
        selection_rule=(
            "Latest upstream release at SPEC freeze compatible with single-GPU NVIDIA RTX 3070 (sm_86), "
            "CUDA 12.6, PyTorch 2.6 boundary; never追随/follow latest after freeze."
        ),
    )


@dataclass(frozen=True, slots=True)
class ExternalGapStudyManifestV1:
    """Immutable run-plan binding iLLM v1.1.0 RC, ExternalBaselineManifestV1, equal budget, and R2 policy."""

    study_id: str
    illm_version: str
    illm_rc_identity: dict[str, Any]
    external_baseline_manifest_digest: str
    equal_budget: dict[str, Any]
    workload_suite_digest: str
    slo: dict[str, Any]
    metric_registry_schema_digest: str
    execution_policy: str = R2_EXECUTION_POLICY
    schema_version: int = 1
    study_digest: str = ""

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "unsupported ExternalGapStudyManifestV1 schema_version")
        _require_nonempty_str(self.study_id, "study_id")
        _require_nonempty_str(self.illm_version, "illm_version")
        rc_id = _require_mapping(self.illm_rc_identity, "illm_rc_identity")
        _require_hex64(self.external_baseline_manifest_digest, "external_baseline_manifest_digest")
        budget = _validate_equal_budget(_require_mapping(self.equal_budget, "equal_budget"), label="equal_budget")
        _require_hex64(self.workload_suite_digest, "workload_suite_digest")
        slo = _require_mapping(self.slo, "slo")
        _require_hex64(self.metric_registry_schema_digest, "metric_registry_schema_digest")
        if self.execution_policy != R2_EXECUTION_POLICY:
            raise IllmError(
                ErrorCode.UNSUPPORTED,
                f"ExternalGapStudyManifestV1 requires execution_policy={R2_EXECUTION_POLICY!r} in v1.1.0",
                {"execution_policy": self.execution_policy},
            )

        payload = {
            "schema_version": self.schema_version,
            "study_id": self.study_id,
            "illm_version": self.illm_version,
            "illm_rc_identity": rc_id,
            "external_baseline_manifest_digest": self.external_baseline_manifest_digest,
            "equal_budget": budget,
            "workload_suite_digest": self.workload_suite_digest,
            "slo": slo,
            "metric_registry_schema_digest": self.metric_registry_schema_digest,
            "execution_policy": self.execution_policy,
        }
        digest_val = _check_or_compute_digest(payload, self.study_digest, "study_digest")
        object.__setattr__(self, "illm_rc_identity", rc_id)
        object.__setattr__(self, "equal_budget", budget)
        object.__setattr__(self, "slo", slo)
        object.__setattr__(self, "study_digest", digest_val)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "study_id": self.study_id,
            "illm_version": self.illm_version,
            "illm_rc_identity": dict(self.illm_rc_identity),
            "external_baseline_manifest_digest": self.external_baseline_manifest_digest,
            "equal_budget": dict(self.equal_budget),
            "workload_suite_digest": self.workload_suite_digest,
            "slo": dict(self.slo),
            "metric_registry_schema_digest": self.metric_registry_schema_digest,
            "execution_policy": self.execution_policy,
            "study_digest": self.study_digest,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ExternalGapStudyManifestV1:
        required = {
            "schema_version",
            "study_id",
            "illm_version",
            "illm_rc_identity",
            "external_baseline_manifest_digest",
            "equal_budget",
            "workload_suite_digest",
            "slo",
            "metric_registry_schema_digest",
            "execution_policy",
            "study_digest",
        }
        if set(raw.keys()) != required:
            raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "ExternalGapStudyManifestV1 fields do not match schema v1")
        return cls(
            schema_version=raw["schema_version"],
            study_id=raw["study_id"],
            illm_version=raw["illm_version"],
            illm_rc_identity=raw["illm_rc_identity"],
            external_baseline_manifest_digest=raw["external_baseline_manifest_digest"],
            equal_budget=raw["equal_budget"],
            workload_suite_digest=raw["workload_suite_digest"],
            slo=raw["slo"],
            metric_registry_schema_digest=raw["metric_registry_schema_digest"],
            execution_policy=raw["execution_policy"],
            study_digest=raw["study_digest"],
        )


@dataclass(frozen=True, slots=True)
class EqualBudgetLedger:
    """Equal-budget tuning and execution ledger across iLLM, vLLM, and SGLang."""

    study_digest: str
    budget_per_engine: dict[str, Any]
    engines: dict[str, dict[str, Any]]
    execution_policy: str = R2_EXECUTION_POLICY
    schema_version: int = 1
    ledger_digest: str = ""

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "unsupported EqualBudgetLedger schema_version")
        _require_hex64(self.study_digest, "study_digest")
        if self.execution_policy != R2_EXECUTION_POLICY:
            raise IllmError(ErrorCode.UNSUPPORTED, "EqualBudgetLedger requires r2_skip_external_containers policy")
        budget = _validate_equal_budget(
            _require_mapping(self.budget_per_engine, "budget_per_engine"),
            label="budget_per_engine",
        )
        engines = _require_mapping(self.engines, "engines")
        if set(engines.keys()) != {"illm", "vllm", "sglang"}:
            _fail("EqualBudgetLedger.engines must contain exactly {'illm', 'vllm', 'sglang'}")

        illm_entry = _require_mapping(engines["illm"], "engines.illm")
        if illm_entry.get("status") != "measured" or illm_entry.get("installed") is not True:
            _fail("EqualBudgetLedger.engines.illm must have status='measured' and installed=True")
        if illm_entry.get("equal_budget_ledger_reserved") is not True:
            _fail("EqualBudgetLedger.engines.illm must reserve equal budget")
        gpu_h = illm_entry.get("consumed_gpu_hours")
        if isinstance(gpu_h, bool) or not isinstance(gpu_h, (int, float)) or not (0.0 <= float(gpu_h) <= 8.0):
            _fail("engines.illm.consumed_gpu_hours must be in [0.0, 8.0]")
        cfgs = illm_entry.get("consumed_configs")
        if type(cfgs) is not int or not (1 <= cfgs <= 12):
            _fail("engines.illm.consumed_configs must be in [1, 12]")
        pilots = illm_entry.get("consumed_pilots")
        if type(pilots) is not int or not (0 <= pilots <= 3):
            _fail("engines.illm.consumed_pilots must be in [0, 3]")
        confs = illm_entry.get("confirmation_runs_completed")
        if type(confs) is not int or not (1 <= confs <= 5):
            _fail("engines.illm.confirmation_runs_completed must be in [1, 5]")

        for ext_name in ("vllm", "sglang"):
            ext = _require_mapping(engines[ext_name], f"engines.{ext_name}")
            if ext.get("status") != R2_SKIP_STATUS or ext.get("reason") != R2_SKIP_REASON:
                _fail(f"EqualBudgetLedger.engines.{ext_name} must record R2 skip status and reason")
            if ext.get("installed") is not False or ext.get("container_pulled") is not False:
                _fail(f"EqualBudgetLedger.engines.{ext_name} must record installed=False and container_pulled=False")
            if ext.get("equal_budget_ledger_reserved") is not True:
                _fail(f"EqualBudgetLedger.engines.{ext_name} must record equal_budget_ledger_reserved=True")
            if (
                ext.get("consumed_gpu_hours") != 0.0
                or ext.get("consumed_configs") != 0
                or ext.get("consumed_pilots") != 0
                or ext.get("confirmation_runs_completed") != 0
            ):
                _fail(f"EqualBudgetLedger.engines.{ext_name} must have zero consumed runs when skipped")

        cleaned_engines = {k: dict(v) for k, v in engines.items()}
        payload = {
            "schema_version": self.schema_version,
            "study_digest": self.study_digest,
            "execution_policy": self.execution_policy,
            "budget_per_engine": budget,
            "engines": cleaned_engines,
        }
        digest_val = _check_or_compute_digest(payload, self.ledger_digest, "ledger_digest")
        object.__setattr__(self, "budget_per_engine", budget)
        object.__setattr__(self, "engines", cleaned_engines)
        object.__setattr__(self, "ledger_digest", digest_val)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "study_digest": self.study_digest,
            "execution_policy": self.execution_policy,
            "budget_per_engine": dict(self.budget_per_engine),
            "engines": {k: dict(v) for k, v in self.engines.items()},
            "ledger_digest": self.ledger_digest,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> EqualBudgetLedger:
        required = {
            "schema_version",
            "study_digest",
            "execution_policy",
            "budget_per_engine",
            "engines",
            "ledger_digest",
        }
        if set(raw.keys()) != required:
            raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "EqualBudgetLedger fields do not match schema v1")
        return cls(
            schema_version=raw["schema_version"],
            study_digest=raw["study_digest"],
            execution_policy=raw["execution_policy"],
            budget_per_engine=raw["budget_per_engine"],
            engines=raw["engines"],
            ledger_digest=raw["ledger_digest"],
        )


def default_external_gap_metric_registry_schema() -> dict[str, Any]:
    """Return the canonical metric-registry-schema.json payload for External Gap Study."""
    study_reg = study_metric_registry()
    return {
        "schema_version": 1,
        "registry_id": STUDY_METRIC_REGISTRY_ID,
        "study_registry_digest": study_registry_digest(),
        "base_registry_id": study_reg["base_registry_id"],
        "base_registry_digest": study_reg["base_registry_digest"],
        "metrics": study_reg["metrics"],
    }


def build_r2_skip_record(
    *,
    engine: str,
    release_tag: str,
    study_digest: str,
) -> dict[str, Any]:
    """Construct the structured R2 external-container skip record (zero fabricated metrics)."""
    if engine not in {"vllm", "sglang"}:
        _fail(f"R2 skip record only applies to external engines ('vllm' or 'sglang'), got {engine!r}")
    _require_nonempty_str(release_tag, "release_tag")
    _require_hex64(study_digest, "study_digest")
    return {
        "schema_version": 1,
        "engine": engine,
        "release_tag": release_tag,
        "study_digest": study_digest,
        "execution_policy": R2_EXECUTION_POLICY,
        "status": R2_SKIP_STATUS,
        "reason": R2_SKIP_REASON,
        "installed": False,
        "container_pulled": False,
        "equal_budget_ledger_reserved": True,
        "metrics": None,
    }


def _check_no_fabricated_external_numbers(obj: Any, *, engine: str) -> None:
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            key_str = str(key)
            if key_str in EXTERNAL_SKIP_FORBIDDEN_NUMERIC_KEYS and value is not None:
                _fail(
                    f"fabricated external metric {key_str!r} is forbidden in {engine} R2 skip record",
                    {"engine": engine, "field": key_str, "value": value},
                )
            if key_str == "metrics" and value is not None:
                _fail(
                    f"fabricated external metrics mapping is forbidden in {engine} R2 skip record",
                    {"engine": engine},
                )
            _check_no_fabricated_external_numbers(value, engine=engine)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _check_no_fabricated_external_numbers(item, engine=engine)


def _validate_illm_raw_run(raw: Mapping[str, Any], *, expected_study_digest: str) -> dict[str, Any]:
    if raw.get("engine") != "illm" or raw.get("status") != "measured":
        _fail("raw/illm-baseline.json must have engine='illm' and status='measured'")
    if raw.get("study_digest") != expected_study_digest:
        _fail("raw/illm-baseline.json study_digest mismatch")
    metrics = raw.get("metrics")
    if not isinstance(metrics, Mapping):
        _fail("raw/illm-baseline.json requires measured metrics object")
    required_metric_ids = (
        "illm.benchmark.request_goodput.slo.v1",
        "illm.server.ttft.request_weighted.p99.v1",
        "illm.server.itl.token_weighted.p99.v1",
        "illm.client.e2e.request_weighted.p99.v1",
        "illm.request.terminal.failure_rate.accepted_request_weighted.v1",
    )
    for mid in required_metric_ids:
        if mid not in metrics:
            _fail(f"raw/illm-baseline.json missing required metric {mid!r}")
    goodput = metrics["illm.benchmark.request_goodput.slo.v1"]
    if isinstance(goodput, bool) or not isinstance(goodput, (int, float)) or not math.isfinite(float(goodput)) or float(goodput) < 0.0:
        _fail("raw/illm-baseline.json goodput must be a finite non-negative number")
    failure_rate = metrics["illm.request.terminal.failure_rate.accepted_request_weighted.v1"]
    if isinstance(failure_rate, bool) or not isinstance(failure_rate, (int, float)) or not math.isfinite(float(failure_rate)) or not (0.0 <= float(failure_rate) <= 1.0):
        _fail("raw/illm-baseline.json failure_rate must be in [0.0, 1.0]")

    fb = raw.get("failure_breakdown")
    if not isinstance(fb, Mapping):
        _fail("raw/illm-baseline.json requires failure_breakdown with accepted_requests denominator")
    accepted = fb.get("accepted_requests")
    numerator = fb.get("failure_numerator")
    if type(accepted) is not int or accepted < 1:
        _fail("raw/illm-baseline.json accepted_requests must be >= 1")
    if type(numerator) is not int or not (0 <= numerator <= accepted):
        _fail("raw/illm-baseline.json failure_numerator must be in [0, accepted_requests]")
    if abs(float(failure_rate) - (numerator / accepted)) > 1e-9:
        _fail("raw/illm-baseline.json failure_rate disagrees with failure_numerator / accepted_requests")
    return dict(raw)


def render_r2_gap_report(
    *,
    baseline: ExternalBaselineManifestV1,
    study: ExternalGapStudyManifestV1,
    ledger: EqualBudgetLedger,
    illm_raw: Mapping[str, Any],
) -> str:
    """Render gap-report.md from measured iLLM raw runs + explicit R2 skipped/unknown external boundary."""
    m = illm_raw["metrics"]
    fb = illm_raw["failure_breakdown"]
    goodput = float(m["illm.benchmark.request_goodput.slo.v1"])
    ttft = m.get("illm.server.ttft.request_weighted.p99.v1")
    itl = m.get("illm.server.itl.token_weighted.p99.v1")
    client_e2e = m.get("illm.client.e2e.request_weighted.p99.v1")
    fail_rate = float(m["illm.request.terminal.failure_rate.accepted_request_weighted.v1"])

    lines = [
        f"# External Gap Study Report ({study.study_id})",
        "",
        "## 1. Execution Policy & Fairness Audit",
        f"- **Execution Policy**: `{study.execution_policy}`",
        f"- **Study Digest**: `{study.study_digest}`",
        f"- **External Baseline Manifest Digest**: `{baseline.manifest_digest}`",
        f"- **Metric Registry Schema Digest**: `{study.metric_registry_schema_digest}` (`{STUDY_METRIC_REGISTRY_ID}`)",
        f"- **Workload Suite Digest**: `{study.workload_suite_digest}`",
        f"- **Equal Budget Per Engine**: `{study.equal_budget['max_gpu_hours']} GPU-hours`, `{study.equal_budget['max_candidate_configs']} configs`, `{study.equal_budget['max_pilots']} pilots`, `{study.equal_budget['confirmation_runs']} confirmations`",
        f"- **Compatibility Boundary**: CUDA `{baseline.compatibility_boundary['cuda_version']}`, PyTorch `{baseline.compatibility_boundary['pytorch_version']}`, `{baseline.compatibility_boundary['hardware_class']}`",
        "",
        "## 2. Measured vs Skipped / Unknown Boundary",
        "",
        "| Engine | Pinned Release | Status | `illm.benchmark.request_goodput.slo.v1` | `illm.server.ttft.request_weighted.p99.v1` | `illm.server.itl.token_weighted.p99.v1` | `illm.client.e2e.request_weighted.p99.v1` | `illm.request.terminal.failure_rate.accepted_request_weighted.v1` |",
        "|---|---|---|---:|---:|---:|---:|---:|",
        (
            f"| iLLM | `v{study.illm_version}` | `measured` | `{goodput:.4f}` | "
            f"`{ttft if ttft is not None else 'null'}` | `{itl if itl is not None else 'null'}` | "
            f"`{client_e2e if client_e2e is not None else 'null'}` | "
            f"`{fail_rate:.4f}` (`{fb['failure_numerator']}/{fb['accepted_requests']}`) |"
        ),
        (
            f"| vLLM | `{baseline.vllm['release_tag']}` | `{R2_SKIP_STATUS}` | "
            "`unknown (skipped_per_r2_disk_policy)` | `unknown` | `unknown` | `unknown` | `unknown` |"
        ),
        (
            f"| SGLang | `{baseline.sglang['release_tag']}` | `{R2_SKIP_STATUS}` | "
            "`unknown (skipped_per_r2_disk_policy)` | `unknown` | `unknown` | `unknown` | `unknown` |"
        ),
        "",
        "## 3. Accepted-Request Failure Denominator & R2 Boundary Notes",
        (
            f"- **iLLM Failure Accounting**: `accepted_requests={fb['accepted_requests']}`, "
            f"`failed_count={fb.get('failed_count', 0)}`, "
            f"`deadline_exceeded_count={fb.get('deadline_exceeded_count', 0)}`, "
            f"`non_client_cancelled_count={fb.get('non_client_cancelled_count', 0)}`, "
            f"`failure_numerator={fb['failure_numerator']}`."
        ),
        f"- **External Containers**: Excluded per `{R2_SKIP_REASON}` (`installed=false`, `container_pulled=false`, `equal_budget_ledger_reserved=true`).",
        f"- **Relative Gap**: `unknown` (no fabricated external benchmark numbers; ledger digest `{ledger.ledger_digest}`).",
        "",
    ]
    return "\n".join(lines)


def write_r2_external_gap_outputs(
    *,
    output_dir: Path,
    baseline: ExternalBaselineManifestV1,
    study: ExternalGapStudyManifestV1,
    ledger: EqualBudgetLedger,
    illm_raw_run: Mapping[str, Any],
    metric_registry_schema: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write complete R2 external-gap artifacts and verify them fail-closed."""
    resolved_dir = assert_plain_c_path(output_dir, label="external_gap_output_dir", must_exist=False)
    if study.external_baseline_manifest_digest != baseline.manifest_digest:
        _fail("ExternalGapStudyManifestV1.external_baseline_manifest_digest does not match baseline manifest")
    if ledger.study_digest != study.study_digest:
        _fail("EqualBudgetLedger.study_digest does not match study manifest")

    reg_schema = (
        dict(metric_registry_schema)
        if metric_registry_schema is not None
        else default_external_gap_metric_registry_schema()
    )
    if sha256_json(reg_schema) != study.metric_registry_schema_digest:
        _fail("metric_registry_schema digest does not match ExternalGapStudyManifestV1.metric_registry_schema_digest")

    illm_clean = _validate_illm_raw_run(illm_raw_run, expected_study_digest=study.study_digest)
    vllm_skip = build_r2_skip_record(
        engine="vllm",
        release_tag=str(baseline.vllm["release_tag"]),
        study_digest=study.study_digest,
    )
    sglang_skip = build_r2_skip_record(
        engine="sglang",
        release_tag=str(baseline.sglang["release_tag"]),
        study_digest=study.study_digest,
    )

    resolved_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = resolved_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    (resolved_dir / "external-baseline-manifest.json").write_bytes(canonical_json_bytes(baseline.to_dict()) + b"\n")
    (resolved_dir / "study-manifest.json").write_bytes(canonical_json_bytes(study.to_dict()) + b"\n")
    (resolved_dir / "equal-budget-ledger.json").write_bytes(canonical_json_bytes(ledger.to_dict()) + b"\n")
    (resolved_dir / "metric-registry-schema.json").write_bytes(canonical_json_bytes(reg_schema) + b"\n")
    (raw_dir / "illm-baseline.json").write_bytes(canonical_json_bytes(illm_clean) + b"\n")
    (raw_dir / "vllm-skip.json").write_bytes(canonical_json_bytes(vllm_skip) + b"\n")
    (raw_dir / "sglang-skip.json").write_bytes(canonical_json_bytes(sglang_skip) + b"\n")

    report_md = render_r2_gap_report(baseline=baseline, study=study, ledger=ledger, illm_raw=illm_clean)
    (resolved_dir / "gap-report.md").write_text(report_md, encoding="utf-8")

    return verify_external_gap_evidence(resolved_dir)


def _read_json_file(path: Path, *, label: str) -> dict[str, Any]:
    plain = assert_plain_c_path(path, label=label, must_exist=True)
    try:
        text = plain.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, f"unable to read {label}") from exc
    return parse_json_in_yaml(text, source=label)


def verify_external_gap_evidence(
    external_gap_dir: Path,
    *,
    expected_registry_schema_digest: str | None = None,
) -> dict[str, Any]:
    """Verify external-gap directory fail-closed under R2 policy and reject fabricated external numbers."""
    plain_dir = assert_plain_c_path(external_gap_dir, label="external_gap_dir", must_exist=False)
    if not plain_dir.is_dir():
        _fail("external-gap directory does not exist", {"path": str(plain_dir)})

    baseline = ExternalBaselineManifestV1.from_dict(
        _read_json_file(plain_dir / "external-baseline-manifest.json", label="external-baseline-manifest.json")
    )
    study = ExternalGapStudyManifestV1.from_dict(
        _read_json_file(plain_dir / "study-manifest.json", label="study-manifest.json")
    )
    if study.external_baseline_manifest_digest != baseline.manifest_digest:
        _fail("external-gap study-manifest does not match external-baseline-manifest digest")

    ledger = EqualBudgetLedger.from_dict(
        _read_json_file(plain_dir / "equal-budget-ledger.json", label="equal-budget-ledger.json")
    )
    if ledger.study_digest != study.study_digest:
        _fail("equal-budget-ledger.json study_digest does not match study-manifest.json")

    reg_schema = _read_json_file(plain_dir / "metric-registry-schema.json", label="metric-registry-schema.json")
    reg_digest = sha256_json(reg_schema)
    if reg_digest != study.metric_registry_schema_digest:
        _fail("metric-registry-schema.json digest does not match study-manifest.json")
    if expected_registry_schema_digest is not None and reg_digest != expected_registry_schema_digest:
        _fail("metric-registry-schema.json digest does not match expected registry schema digest")

    raw_dir = plain_dir / "raw"
    if not raw_dir.is_dir():
        _fail("external-gap/raw directory is missing")

    illm_raw = _validate_illm_raw_run(
        _read_json_file(raw_dir / "illm-baseline.json", label="raw/illm-baseline.json"),
        expected_study_digest=study.study_digest,
    )

    for ext_engine, pin in (("vllm", baseline.vllm), ("sglang", baseline.sglang)):
        skip_path = raw_dir / f"{ext_engine}-skip.json"
        skip_obj = _read_json_file(skip_path, label=f"raw/{ext_engine}-skip.json")
        _check_no_fabricated_external_numbers(skip_obj, engine=ext_engine)
        if (
            skip_obj.get("engine") != ext_engine
            or skip_obj.get("release_tag") != pin["release_tag"]
            or skip_obj.get("study_digest") != study.study_digest
            or skip_obj.get("execution_policy") != R2_EXECUTION_POLICY
            or skip_obj.get("status") != R2_SKIP_STATUS
            or skip_obj.get("reason") != R2_SKIP_REASON
            or skip_obj.get("installed") is not False
            or skip_obj.get("container_pulled") is not False
            or skip_obj.get("equal_budget_ledger_reserved") is not True
        ):
            _fail(
                f"raw/{ext_engine}-skip.json violates R2 external-container skip contract",
                {"engine": ext_engine},
            )

    # Also reject any stray non-skip external raw JSON files in raw/
    allowed_raw = {"illm-baseline.json", "vllm-skip.json", "sglang-skip.json"}
    actual_raw = {p.name for p in raw_dir.iterdir() if p.is_file()}
    if actual_raw != allowed_raw:
        _fail(
            "external-gap/raw file set violates R2 policy",
            {"expected": sorted(allowed_raw), "actual": sorted(actual_raw)},
        )

    report_path = assert_plain_c_path(plain_dir / "gap-report.md", label="gap-report.md", must_exist=True)
    report_text = report_path.read_text(encoding="utf-8")
    if not report_text.strip():
        _fail("gap-report.md cannot be empty")
    for required_token in (
        baseline.vllm["release_tag"],
        baseline.sglang["release_tag"],
        R2_SKIP_STATUS,
        R2_SKIP_REASON,
        "unknown",
    ):
        if required_token not in report_text:
            _fail(
                "gap-report.md must explicitly document pinned tags, R2 skip status/reason, and unknown external boundary",
                {"missing_token": required_token},
            )

    return {
        "schema_version": 1,
        "execution_policy": study.execution_policy,
        "baseline_manifest_digest": baseline.manifest_digest,
        "study_digest": study.study_digest,
        "ledger_digest": ledger.ledger_digest,
        "metric_registry_schema_digest": reg_digest,
        "illm_raw_sha256": sha256_file(raw_dir / "illm-baseline.json"),
        "gap_report_sha256": sha256_file(report_path),
        "external_engines": {
            "vllm": {"release_tag": baseline.vllm["release_tag"], "status": R2_SKIP_STATUS},
            "sglang": {"release_tag": baseline.sglang["release_tag"], "status": R2_SKIP_STATUS},
        },
        "illm_goodput_rps": illm_raw["metrics"]["illm.benchmark.request_goodput.slo.v1"],
    }
