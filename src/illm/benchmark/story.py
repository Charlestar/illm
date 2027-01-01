"""Torch-free v1.1.0 Performance Investigation Story generator and verifier."""

from __future__ import annotations

import re
from typing import Any, Mapping, NoReturn

from illm.canonical import sha256_json
from illm.config import VALID_M7_BRANCHES
from illm.domain.errors import ErrorCode, IllmError
from illm.optimization.selection import VALID_OUTCOMES

__all__ = [
    "STORY_SCHEMA_VERSION",
    "build_performance_story",
    "verify_performance_story",
]

STORY_SCHEMA_VERSION = 1
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def _fail(message: str, details: Mapping[str, Any] | None = None) -> NoReturn:
    raise IllmError(ErrorCode.INVALID_ARGUMENT, message, dict(details) if details else None)


def _require_hex64(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or _HEX64_RE.fullmatch(value) is None:
        _fail(f"{field_name} must be a 64-character lowercase hex SHA-256 digest", {"field": field_name})
    return value


def _require_mapping(value: Any, field_name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping) or not value:
        _fail(f"{field_name} must be a non-empty mapping", {"field": field_name})
    return dict(value)


def _require_nonempty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail(f"{field_name} must be a non-empty string", {"field": field_name})
    return value


def build_performance_story(
    *,
    profile_gate: Mapping[str, Any],
    selection: Mapping[str, Any],
    dispatch_stats: Mapping[str, Any],
    memory_plan_diff: Mapping[str, Any],
    tuning_summary: Mapping[str, Any] | None,
    held_out_summary: Mapping[str, Any] | None,
    external_gap_summary: Mapping[str, Any],
    outcome_record: Mapping[str, Any],
    narrative: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build canonical ``performance-story.json`` linking all v1.1 evidence stages."""
    pg = _require_mapping(profile_gate, "profile_gate")
    sel = _require_mapping(selection, "selection")
    disp = dict(dispatch_stats) if isinstance(dispatch_stats, Mapping) else _fail("dispatch_stats must be a mapping")
    mp_diff = _require_mapping(memory_plan_diff, "memory_plan_diff")
    ext = _require_mapping(external_gap_summary, "external_gap_summary")
    out = _require_mapping(outcome_record, "outcome_record")

    selected_branch = sel.get("selected_branch")
    outcome = out.get("outcome")
    if outcome not in VALID_OUTCOMES or sel.get("outcome") != outcome:
        _fail("selection and outcome_record must agree on outcome in {'NoCandidate', 'Adopt', 'No-go'}")

    if selected_branch is None:
        if outcome != "NoCandidate":
            _fail("selected_branch=None requires outcome='NoCandidate'")
        if disp.get("dispatch_count", 0) != 0 or disp.get("candidate_count", 0) != 0:
            _fail("NoCandidate story requires dispatch_count=0 and candidate_count=0")
    else:
        if selected_branch not in VALID_M7_BRANCHES:
            _fail(f"invalid selected_branch {selected_branch!r}")
        if outcome not in {"Adopt", "No-go"}:
            _fail("non-null selected_branch requires outcome in {'Adopt', 'No-go'}")
        if tuning_summary is None or held_out_summary is None:
            _fail("non-null selected_branch requires both tuning_summary and held_out_summary")

    story_body: dict[str, Any] = {
        "schema_version": STORY_SCHEMA_VERSION,
        "selected_branch": selected_branch,
        "candidate_id": sel.get("candidate_id"),
        "outcome": outcome,
        "links": {
            "profile_gate_digest": _require_hex64(pg.get("profile_gate_digest"), "profile_gate.profile_gate_digest"),
            "selection_manifest_digest": _require_hex64(sel.get("manifest_digest"), "selection.manifest_digest"),
            "outcome_digest": _require_hex64(out.get("outcome_digest"), "outcome_record.outcome_digest"),
            "external_gap_study_digest": _require_hex64(
                ext.get("study_digest"), "external_gap_summary.study_digest"
            ),
        },
        "stages": {
            "profile_gate": pg,
            "selection": {
                "selected_branch": selected_branch,
                "candidate_id": sel.get("candidate_id"),
                "reference_config_digest": _require_hex64(
                    sel.get("reference_config_digest"), "selection.reference_config_digest"
                ),
                "trigger_evidence": _require_mapping(sel.get("trigger_evidence"), "selection.trigger_evidence"),
            },
            "dispatch_and_fallback": disp,
            "memory_plan_diff": mp_diff,
            "tuning": dict(tuning_summary) if tuning_summary is not None else {"status": "not_applicable_no_candidate"},
            "held_out": dict(held_out_summary) if held_out_summary is not None else {"status": "not_applicable_no_candidate"},
            "external_gap": ext,
            "decision": {
                "outcome": outcome,
                "recommended_config_path": _require_nonempty_str(
                    out.get("recommended_config_path"), "outcome_record.recommended_config_path"
                ),
                "revisit_trigger": _require_mapping(out.get("revisit_trigger"), "outcome_record.revisit_trigger"),
                "evidence_digests": _require_mapping(out.get("evidence_digests"), "outcome_record.evidence_digests"),
            },
        },
        "narrative": dict(narrative) if narrative is not None else {
            "evidence_chain": "ProfileGate -> 0..1 Selection -> Adapter/Dispatch -> MemoryPlanDiff -> Tuning/HeldOut -> ExternalGap -> Outcome",
            "causal_boundary": "Claims strictly scoped to frozen manifest, suite digests, and measured vs unknown boundaries.",
        },
    }
    story_body["story_digest"] = sha256_json(story_body)
    return verify_performance_story(story_body)


def verify_performance_story(story: Mapping[str, Any]) -> dict[str, Any]:
    """Validate canonical ``performance-story.json`` structure, digest, and invariants."""
    required_top = {
        "schema_version",
        "selected_branch",
        "candidate_id",
        "outcome",
        "links",
        "stages",
        "narrative",
        "story_digest",
    }
    if not isinstance(story, Mapping) or set(story.keys()) != required_top:
        _fail("performance-story.json fields do not match schema v1")
    if type(story.get("schema_version")) is not int or story["schema_version"] != STORY_SCHEMA_VERSION:
        raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "unsupported performance-story.json schema_version")

    stored_digest = _require_hex64(story.get("story_digest"), "story_digest")
    projection = {k: v for k, v in story.items() if k != "story_digest"}
    expected_digest = sha256_json(projection)
    if stored_digest != expected_digest:
        _fail("performance-story.json story_digest mismatch", {"expected": expected_digest, "actual": stored_digest})

    selected_branch = story["selected_branch"]
    outcome = story["outcome"]
    if outcome not in VALID_OUTCOMES:
        _fail(f"invalid story outcome {outcome!r}")

    links = _require_mapping(story["links"], "links")
    for link_key in ("profile_gate_digest", "selection_manifest_digest", "outcome_digest", "external_gap_study_digest"):
        _require_hex64(links.get(link_key), f"links.{link_key}")

    stages = _require_mapping(story["stages"], "stages")
    required_stages = {
        "profile_gate",
        "selection",
        "dispatch_and_fallback",
        "memory_plan_diff",
        "tuning",
        "held_out",
        "external_gap",
        "decision",
    }
    if set(stages.keys()) != required_stages:
        _fail("performance-story.json stages incomplete", {"keys": sorted(stages.keys())})

    disp = stages["dispatch_and_fallback"]
    if not isinstance(disp, Mapping):
        _fail("stages.dispatch_and_fallback must be a mapping")
    mp_diff = _require_mapping(stages["memory_plan_diff"], "stages.memory_plan_diff")
    decision = _require_mapping(stages["decision"], "stages.decision")
    if decision.get("outcome") != outcome:
        _fail("stages.decision.outcome disagrees with top-level outcome")
    rec_cfg = _require_nonempty_str(decision.get("recommended_config_path"), "stages.decision.recommended_config_path")

    if selected_branch is None:
        if outcome != "NoCandidate" or story["candidate_id"] is not None:
            _fail("NoCandidate story requires selected_branch=None, candidate_id=None, and outcome='NoCandidate'")
        if disp.get("dispatch_count", -1) != 0 or disp.get("candidate_count", -1) != 0:
            _fail("NoCandidate story requires zero candidate dispatches")
        if rec_cfg != "examples/v1.1/reference.yaml":
            _fail("NoCandidate story must recommend examples/v1.1/reference.yaml")
    else:
        if selected_branch not in VALID_M7_BRANCHES:
            _fail(f"invalid selected_branch {selected_branch!r}")
        if outcome not in {"Adopt", "No-go"}:
            _fail("non-null selected_branch requires outcome in {'Adopt', 'No-go'}")
        _require_nonempty_str(story["candidate_id"], "candidate_id")
        if outcome == "No-go" and rec_cfg != "examples/v1.1/reference.yaml":
            _fail("No-go story must recommend examples/v1.1/reference.yaml")
        if mp_diff.get("capacity_unchanged") is False or mp_diff.get("max_kv_pages_equal") is False:
            _fail("memory_plan_diff must confirm KV capacity preservation")

    return dict(story)
