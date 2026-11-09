"""Read-only preflight for the source-frozen V0.2 policy SPEC."""

from __future__ import annotations

import argparse
import json
import os
import re
import stat
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import NoReturn

from illm.domain.errors import ErrorCode, IllmError
from illm.policy_cpu_numerical_contract import plain_path
from illm.stateful_policy_gate_contract import POLICY_PROFILE_RUNTIME_IDS


_MAX_SPEC_BYTES = 512 * 1024
_TITLE = "# iLLM v0.2 Stateful Streaming SPEC"
_FROZEN_AXES = {
    "status": "implemented",
    "spec_status": "implemented",
    "release_stage": "dev_snapshot",
    "qualification_tier": "unqualified",
    "performance_outcome": "not_applicable",
    "lts_state": "not_applicable",
    "spec_version": "3",
    "target_release": "v0.2.0",
}
_SPEC_LINEAGE = {
    "release_type": "learning",
    "depends_on": "[v0.1.0]",
    "project_plan": "../../../AI_INFERENCE_ENGINE_PROJECT_PLAN.md",
    "previous_spec": "./v0.1-reference-runner.md",
}
_INFORMATIONAL_FIELDS = {
    "owners": re.compile(r"\[[A-Za-z0-9_-]+(?:, [A-Za-z0-9_-]+)*\]"),
    "created": re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}"),
    "last_updated": re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}"),
}
_HEADER_FIELDS = _FROZEN_AXES.keys() | _SPEC_LINEAGE.keys() | _INFORMATIONAL_FIELDS.keys() | {"qualification_profiles"}
_HEADER_FIELD = re.compile(r"([a-z_]+):(.*)")
_PROFILE_ID = re.compile(r"  - profile_id: ([a-z0-9-]+)")
_PROFILE_FIELD = re.compile(r"    (result|reason): ([a-z_]+)")
_PRE_GATE_PROFILE = {"result": "not_run", "reason": "final_source_bound_gate_pending"}
_DOD = "## 12. Definition of Done"
_CHECKLIST_HEADINGS = ("### 12.1 Must", "### 12.2 Conditional")
_CHECKED_ITEM = re.compile(r"^[ \t]*(?:>[ \t]*)*(?:[-+*]|[0-9]+[.)])[ \t]+\[[xX]\](?:[ \t]+|$)")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_ATX_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*)$")


def _invalid(message: str) -> NoReturn:
    raise IllmError(ErrorCode.INVALID_ARGUMENT, message)


def _read_bytes(path: Path) -> bytes:
    try:
        source = plain_path(path)
        expected = source.lstat()
        if not stat.S_ISREG(expected.st_mode):
            _invalid("V0.2 policy SPEC must be an ordinary file")
        # Nonblocking open on POSIX prevents a substituted FIFO from hanging the check.
        flags = (
            os.O_RDONLY | getattr(os, "O_BINARY", 0)
            | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        )
        with os.fdopen(os.open(source, flags), "rb") as stream:
            opened = os.fstat(stream.fileno())
            if not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1 or not os.path.samestat(expected, opened):
                _invalid("V0.2 policy SPEC must be an ordinary, unchanged file")
            raw = stream.read(_MAX_SPEC_BYTES + 1)
    except (OSError, ValueError) as exc:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "V0.2 policy SPEC path is not a readable plain file") from exc

    return raw


def _verify_header(lines: list[str]) -> int:
    if lines[:3] != [_TITLE, "", "```yaml"] or "```" not in lines[3:]:
        _invalid("V0.2 policy SPEC requires YAML metadata immediately after its title")
    end = lines.index("```", 3)
    fields: dict[str, str] = {}
    profiles: dict[str, dict[str, str]] = {}
    section = ""
    profile: dict[str, str] | None = None
    for line in lines[3:end]:
        if not line.isascii() or not line.isprintable():
            _invalid("V0.2 policy SPEC YAML metadata must use printable ASCII")
        if entry := _HEADER_FIELD.fullmatch(line):
            key, value = entry.groups()
            if key not in _HEADER_FIELDS or key in fields:
                _invalid(f"V0.2 policy SPEC has an unknown or repeated header field: {key}")
            if value and not value.startswith(" "):
                _invalid(f"V0.2 policy SPEC has invalid spacing for header field: {key}")
            fields[key] = value.partition(" #")[0].strip(" ")
            section = key
            profile = None
        elif section != "qualification_profiles":
            _invalid("V0.2 policy SPEC has an invalid header line")
        elif name := _PROFILE_ID.fullmatch(line):
            if name[1] in profiles:
                _invalid("V0.2 policy SPEC repeats a profile")
            profile = profiles[name[1]] = {}
        elif profile is not None and (entry := _PROFILE_FIELD.fullmatch(line)):
            key, value = entry.groups()
            if key in profile:
                _invalid("V0.2 policy SPEC repeats a profile field")
            profile[key] = value
        else:
            _invalid("V0.2 policy SPEC has an invalid profile entry")

    if fields.keys() != _HEADER_FIELDS or fields["qualification_profiles"]:
        _invalid("V0.2 policy SPEC has missing fields or an invalid qualification_profiles list")
    for key, value in _FROZEN_AXES.items():
        if fields[key] != value:
            _invalid(f"V0.2 policy SPEC must be an implemented, unqualified pre-gate snapshot ({key} must be {value})")
    for key, value in _SPEC_LINEAGE.items():
        if fields[key] != value:
            _invalid(f"V0.2 policy SPEC header field {key} must be {value}")
    for key, pattern in _INFORMATIONAL_FIELDS.items():
        if not pattern.fullmatch(fields[key]):
            _invalid(f"V0.2 policy SPEC has invalid metadata for header field: {key}")
    if profiles != {profile_id: _PRE_GATE_PROFILE for profile_id in POLICY_PROFILE_RUNTIME_IDS}:
        _invalid("V0.2 policy SPEC must declare all three registered profiles with exact pre-gate facts")
    return end


def _markdown_prose(lines: Sequence[str]) -> Iterator[str]:
    fence = ""
    for raw_line in lines:
        line = raw_line.rstrip(" \t")
        match = _FENCE.match(line)
        if fence:
            if match and match[1].startswith(fence) and not match[2]:
                fence = ""
        elif match:
            if match[1].startswith("`") and "`" in match[2]:
                _invalid("V0.2 policy SPEC has an invalid fenced example")
            fence = match[1]
        elif "<!--" in line or "-->" in line:
            _invalid("V0.2 policy SPEC requires unambiguous Markdown without HTML comment markers outside fenced examples")
        elif heading := _ATX_HEADING.match(line):
            title = heading[2]
            without_closer = title.rstrip("#")
            if without_closer.endswith((" ", "\t")):
                title = without_closer.rstrip(" \t")
            yield f"{heading[1]} {title}"
        else:
            yield line
    if fence:
        _invalid("V0.2 policy SPEC has an unclosed fenced example")


def _verify_checklists(lines: Sequence[str]) -> None:
    prose = list(_markdown_prose(lines))
    if prose.count(_DOD) != 1:
        _invalid("V0.2 policy SPEC requires one Definition of Done section")
    body = prose[prose.index(_DOD) + 1:]
    end = next((index for index, line in enumerate(body) if line.startswith("## ")), len(body))
    body = body[:end]
    if tuple(line for line in body if line in _CHECKLIST_HEADINGS) != _CHECKLIST_HEADINGS:
        _invalid("V0.2 policy SPEC requires ordered Must and Conditional sections")
    if any(_CHECKED_ITEM.match(line) for line in body):
        _invalid("V0.2 policy SPEC cannot pre-check its final gates")
    for heading in _CHECKLIST_HEADINGS:
        start = body.index(heading) + 1
        end = next((index for index in range(start, len(body)) if body[index].startswith("### ")), len(body))
        if not any(line.startswith("- [ ] ") and line[6:].strip() for line in body[start:end]):
            _invalid(f"V0.2 policy SPEC requires a nonempty pre-gate checklist in {heading.removeprefix('### ')}")


def verify_frozen_v02_policy_spec_bytes(raw: bytes) -> None:
    """Check the pre-gate metadata and checklists in one bounded SPEC snapshot."""
    if len(raw) > _MAX_SPEC_BYTES:
        _invalid("V0.2 policy SPEC exceeds 512 KiB")
    try:
        document = raw.decode("utf-8").replace("\r\n", "\n")
    except UnicodeDecodeError as exc:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, "V0.2 policy SPEC requires UTF-8") from exc
    if "\0" in document or "\r" in document:
        _invalid("V0.2 policy SPEC contains invalid text")
    lines = document.split("\n")
    end = _verify_header(lines)
    _verify_checklists(lines[end + 1:])


def verify_frozen_v02_policy_spec(path: Path) -> None:
    """Check SPEC v3 pre-gate metadata and checklists without changing evidence."""
    verify_frozen_v02_policy_spec_bytes(_read_bytes(path))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Path to the proposed source-frozen SPEC")
    args = parser.parse_args(argv)
    try:
        verify_frozen_v02_policy_spec(args.path)
    except IllmError as exc:
        print(json.dumps(exc.to_dict(), sort_keys=True), file=sys.stderr)
        return exc.exit_code
    print(json.dumps({"scope": "spec-freeze-preflight-only", "status": "pass"}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
