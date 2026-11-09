"""SPEC shape tests use a transformed document as a unit-only fixture."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from illm.domain.errors import IllmError
from illm.stateful_policy_release_spec import verify_frozen_v02_policy_spec
from illm.stateful_release import verify_frozen_v02_spec


_CURRENT_SPEC = Path(__file__).resolve().parents[2] / "docs/specs/versions/v0.2-stateful-streaming.md"


@pytest.fixture
def frozen_text() -> str:
    title, opening, remainder = _CURRENT_SPEC.read_text(encoding="utf-8").partition("```yaml\n")
    header, closing, body = remainder.partition("\n```\n")
    assert opening and closing
    header = header.replace("status: accepted", "status: implemented").replace(
        "reason: spec_not_implemented", "reason: final_source_bound_gate_pending",
    )
    return title + opening + header + closing + body


@pytest.fixture
def accepted_text(frozen_text: str) -> str:
    return frozen_text.replace("status: implemented", "status: accepted", 2).replace(
        "reason: final_source_bound_gate_pending", "reason: spec_not_implemented", 3,
    )


def test_verifies_transformed_spec_with_both_checkout_line_endings(tmp_path: Path, frozen_text: str) -> None:
    path = tmp_path / "spec.md"
    for newline in ("\n", "\r\n"):
        path.write_text(frozen_text, encoding="utf-8", newline=newline)
        original = path.read_bytes()
        verify_frozen_v02_policy_spec(path)
        assert path.read_bytes() == original


def test_accepted_spec_refuses_source_freeze(tmp_path: Path, accepted_text: str) -> None:
    path = tmp_path / "spec.md"
    path.write_text(accepted_text, encoding="utf-8")
    with pytest.raises(IllmError, match="implemented, unqualified pre-gate snapshot"):
        verify_frozen_v02_policy_spec(path)


def test_keeps_frozen_spec_versions_distinct(tmp_path: Path, frozen_text: str) -> None:
    path = tmp_path / "spec.md"
    path.write_text(frozen_text, encoding="utf-8")
    with pytest.raises(IllmError):
        verify_frozen_v02_spec(path)
    path.write_text(frozen_text.replace("spec_version: 3", "spec_version: 2", 1), encoding="utf-8")
    verify_frozen_v02_spec(path)
    with pytest.raises(IllmError, match="spec_version must be 3"):
        verify_frozen_v02_policy_spec(path)


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        ("```yaml\n", "Notes before the YAML block\n\n```yaml\n", "metadata immediately after its title"),
        ("spec_version: 3", "spec_version: 3\nspec_version: 3", "unknown or repeated header field"),
        ("spec_version: 3", "unknown: value\nspec_version: 3", "unknown or repeated header field"),
        ("spec_version: 3\n", "", "missing fields"),
        ("release_stage: dev_snapshot", "release_stage: released", "release_stage must be dev_snapshot"),
        ("target_release: v0.2.0", "target_release: v0.3.0", "target_release must be v0.2.0"),
        ("depends_on: [v0.1.0]", "depends_on: [v0.0.0]", "depends_on must be"),
        ("previous_spec: ./v0.1-reference-runner.md", "previous_spec: ./other.md", "previous_spec must be"),
        ("status: implemented #", "status: implemented # ignored\u2028status: released #", "printable ASCII"),
        ("owners: [project-owner]", "owners: [", "invalid metadata"),
        ("qualification_profiles:", "qualification_profiles: []", "invalid qualification_profiles list"),
        ("profile_id: state-machine-cpu-v1", "profile_id: other-cpu", "all three registered profiles"),
        ("profile_id: clean-room-release-v1", "profile_id: state-machine-cpu-v1", "repeats a profile"),
        ("    result: not_run", "    result: not_run\n    result: not_run", "repeats a profile field"),
        ("    result: not_run", "    result: not_run\n    status: pass", "invalid profile entry"),
        ("    result: not_run", "    result: pass", "exact pre-gate facts"),
        ("    reason: final_source_bound_gate_pending\n", "", "exact pre-gate facts"),
        (
            "  - profile_id: clean-room-release-v1\n    result: not_run\n"
            "    reason: final_source_bound_gate_pending\n",
            "", "all three registered profiles",
        ),
    ],
)
def test_refuses_invalid_metadata(tmp_path: Path, frozen_text: str, old: str, new: str, reason: str) -> None:
    assert old in frozen_text
    path = tmp_path / "spec.md"
    path.write_text(frozen_text.replace(old, new, 1), encoding="utf-8")
    with pytest.raises(IllmError, match=reason):
        verify_frozen_v02_policy_spec(path)


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        (
            "## 12. Definition of Done\n  ## 12. Definition of Done ##\n"
            "### 12.1 Must\n- [ ] Check\n### 12.2 Conditional\n- [ ] Check\n",
            "one Definition of Done section",
        ),
        ("## 12. Definition of Done\n### 12.1 Must\n- [ ] Check\n", "ordered Must and Conditional"),
        (
            "## 12. Definition of Done\n### 12.2 Conditional\n- [ ] Check\n### 12.1 Must\n- [ ] Check\n",
            "ordered Must and Conditional",
        ),
        (
            "## 12. Definition of Done\n### 12.1 Must\n- [ ] Check\n  1. [X] Already done\n"
            "### 12.2 Conditional\n- [ ] Check\n", "cannot pre-check",
        ),
        (
            "## 12. Definition of Done\n### 12.1 Must\n- [ ] Check\n> - [x] Already done\n"
            "### 12.2 Conditional\n- [ ] Check\n", "cannot pre-check",
        ),
        (
            "## 12. Definition of Done\n### 12.1 Must\n- [ ] \n### 12.2 Conditional\n- [ ] Check\n",
            "nonempty pre-gate checklist in 12.1 Must",
        ),
        (
            "## 12. Definition of Done\n### 12.1 Must\n- [ ] Check\n### 12.2 Conditional\n"
            "```text\n- [ ] Example\n```\n",
            "nonempty pre-gate checklist in 12.2 Conditional",
        ),
        (
            "## 12. Definition of Done\n### 12.1 Must\n- [ ] Check\nInline `<!--`\n- [x] Already done\n"
            "Inline `-->`\n### 12.2 Conditional\n- [ ] Check\n", "unambiguous Markdown",
        ),
        (
            "```text\n<!--\n```\n## 12. Definition of Done\n### 12.1 Must\n- [ ] Check\n- [x] Already done\n"
            "### 12.2 Conditional\n- [ ] Check\n```text\n-->\n```\n", "cannot pre-check",
        ),
        (
            "~~~text\n## 12. Definition of Done\n### 12.1 Must\n- [ ] Check\n"
            "### 12.2 Conditional\n- [ ] Check\n~~~~\n", "one Definition of Done section",
        ),
    ],
)
def test_refuses_missing_or_prechecked_dod(tmp_path: Path, frozen_text: str, body: str, reason: str) -> None:
    path = tmp_path / "spec.md"
    header, close, _ = frozen_text.partition("\n```\n")
    assert close
    path.write_text(header + close + body, encoding="utf-8")
    with pytest.raises(IllmError, match=reason):
        verify_frozen_v02_policy_spec(path)


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        pytest.param(b" " * (512 * 1024 + 1), "exceeds 512 KiB", id="oversized"),
        pytest.param(b"\xff", "requires UTF-8", id="invalid-utf8"),
        pytest.param(b"\0", "invalid text", id="nul"),
    ],
)
def test_refuses_unbounded_or_malformed_text(tmp_path: Path, raw: bytes, reason: str) -> None:
    path = tmp_path / "spec.md"
    path.write_bytes(raw)
    with pytest.raises(IllmError, match=reason):
        verify_frozen_v02_policy_spec(path)


def test_refuses_nonfiles_and_hard_link_alias(tmp_path: Path, frozen_text: str) -> None:
    path = tmp_path / "spec.md"
    with pytest.raises(IllmError, match="readable plain file"):
        verify_frozen_v02_policy_spec(path)
    with pytest.raises(IllmError, match="ordinary file"):
        verify_frozen_v02_policy_spec(tmp_path)
    path.write_text(frozen_text, encoding="utf-8")
    alias = tmp_path / "alias.md"
    os.link(path, alias)
    with pytest.raises(IllmError, match="readable plain file"):
        verify_frozen_v02_policy_spec(alias)


def test_refuses_real_fifo(make_real_fifo: Callable[[str], Path]) -> None:
    with pytest.raises(IllmError, match="ordinary file"):
        verify_frozen_v02_policy_spec(make_real_fifo("spec.md"))


def test_maintainer_module_cli_reports_only_preflight_result(
    tmp_path: Path, frozen_text: str, accepted_text: str,
) -> None:
    path = tmp_path / "spec.md"
    path.write_text(frozen_text, encoding="utf-8")
    command = [sys.executable, "-m", "illm.stateful_policy_release_spec"]
    valid = subprocess.run([*command, str(path)], capture_output=True, encoding="utf-8", check=False)
    assert valid.returncode == 0, valid.stderr
    assert json.loads(valid.stdout) == {"scope": "spec-freeze-preflight-only", "status": "pass"}
    path.write_text(accepted_text, encoding="utf-8")
    accepted = subprocess.run([*command, str(path)], capture_output=True, encoding="utf-8", check=False)
    assert accepted.returncode == 64
    assert not accepted.stdout
    assert "implemented, unqualified pre-gate snapshot" in json.loads(accepted.stderr)["message"]
