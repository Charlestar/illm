"""Verify copied V0.2 policy release documents against a pinned source identity."""

from __future__ import annotations

import argparse
import json
import os
import stat
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any, NoReturn, cast

from illm.canonical import sha256_bytes, sha256_json
from illm.domain.errors import ErrorCode, IllmError
from illm.policy_cpu_numerical_contract import plain_path, strict_json
from illm.reference_qualification import BASE_LOCKS, BOOTSTRAP_FILES, PROJECT_FILES, _digest, _entries_digest, _fs, _hash_map
from illm.stateful_policy_gate_contract import (
    APPROVAL_PATH,
    APPROVAL_SHA256,
    INPUT_BYTES_SHA256,
    INPUT_PATH,
    PROTOCOL_PATH,
    PROTOCOL_SHA256,
)
from illm.stateful_policy_release_spec import verify_frozen_v02_policy_spec_bytes
from illm.stateful_qualification import SOURCE_FIELDS, _V02_VERSION
from illm.stateful_release import DOCUMENT_SOURCES


_DOCUMENT_SOURCES = {
    **DOCUMENT_SOURCES,
    "ADR-006-stateful-streaming.md": "docs/adr/ADR-006-stateful-streaming.md",
    "ADR-007-numerical-execution-policies.md": "docs/adr/ADR-007-numerical-execution-policies.md",
    **{PurePosixPath(path).name: path for path in (PROTOCOL_PATH, APPROVAL_PATH, INPUT_PATH)},
}
_FROZEN_DIGESTS = {PROTOCOL_PATH: PROTOCOL_SHA256, APPROVAL_PATH: APPROVAL_SHA256, INPUT_PATH: INPUT_BYTES_SHA256}
_PROVENANCE_FIELDS = {"schema_version", "project_files", "base_lock_files", "project_name", "project_version", "source_identity"}
_MAX_DOCUMENT_BYTES = 512 * 1024
_MAX_PROVENANCE_BYTES = 4 * 1024**2
_MAX_IDENTITY_BYTES = 1024


def _fail(message: str, code: ErrorCode = ErrorCode.INVALID_ARGUMENT) -> NoReturn:
    raise IllmError(code, message)


def _read_bounded(path: Path, maximum: int, *, label: str = "V0.2 documentation input") -> bytes:
    source = plain_path(_fs(Path(os.path.abspath(path))))
    expected = source.lstat()
    if not stat.S_ISREG(expected.st_mode) or expected.st_nlink != 1:
        _fail(f"{label} must be an ordinary, unaliased file: {source.name}")
    if expected.st_size > maximum:
        _fail(f"{label} exceeds its byte limit: {source.name}")
    flags = (
        os.O_RDONLY | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    )
    with os.fdopen(os.open(source, flags), "rb") as stream:
        opened = os.fstat(stream.fileno())
        if not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1 or not os.path.samestat(expected, opened):
            _fail(f"{label} changed while opening: {source.name}")
        raw = stream.read(maximum + 1)
        after = os.fstat(stream.fileno())
    if len(raw) > maximum:
        _fail(f"{label} exceeds its byte limit: {source.name}")
    if (after.st_nlink != 1 or after.st_size != expected.st_size or after.st_mtime_ns != expected.st_mtime_ns
            or len(raw) != after.st_size):
        _fail(f"{label} changed while reading: {source.name}")
    return raw


def _json_object(path: Path, maximum: int) -> dict[str, Any]:
    value = strict_json(_read_bounded(path, maximum), label=path.name)
    if not isinstance(value, dict):
        _fail(f"V0.2 documentation requires a JSON object: {path.name}")
    return cast(dict[str, Any], value)


def _verify_provenance(path: Path, expected: Mapping[str, str]) -> dict[str, str]:
    if set(expected) != SOURCE_FIELDS or not all(_digest(value) for value in expected.values()):
        _fail("V0.2 documentation requires an independently supplied source identity with all three SHA-256 digests")
    provenance = _json_object(path, _MAX_PROVENANCE_BYTES)
    if set(provenance) != _PROVENANCE_FIELDS or type(provenance["schema_version"]) is not int or provenance["schema_version"] != 1:
        _fail("unsupported V0.2 documentation source provenance", ErrorCode.UNSUPPORTED_SCHEMA)
    version = provenance["project_version"]
    if provenance["project_name"] != "illm" or not isinstance(version, str) or not _V02_VERSION.fullmatch(version):
        _fail("V0.2 documentation provenance has an invalid project name or version")
    files = _hash_map(provenance["project_files"])
    base = _hash_map(provenance["base_lock_files"])
    if not set(PROJECT_FILES) <= files.keys() or not set(BOOTSTRAP_FILES) <= files.keys() or not set(BASE_LOCKS) < base.keys():
        _fail("V0.2 documentation provenance omits required source authority files")
    if (any(name not in BASE_LOCKS and not name.startswith("vendor/wheels/") for name in base)
            or any(base[name] != files[name] for name in BASE_LOCKS)):
        _fail("V0.2 documentation provenance has an inconsistent base lock inventory")
    actual = {
        "project_root_digest": _entries_digest(files),
        "bootstrap_digest": _entries_digest({name: files[name] for name in BOOTSTRAP_FILES}),
        "base_lock_digest": _entries_digest(base),
    }
    if actual != provenance["source_identity"] or actual != dict(expected):
        _fail("V0.2 documentation provenance differs from the pinned source identity", ErrorCode.TOOLCHAIN_MISMATCH)
    return files


def _bound_document_snapshot(
    documentation_root: Path, files: Mapping[str, str], *, exact_inventory: bool = True,
) -> tuple[dict[str, dict[str, str]], bytes]:
    root = plain_path(_fs(Path(os.path.abspath(documentation_root))))
    remaining = set(_DOCUMENT_SOURCES)
    with os.scandir(root) as entries:
        for entry in entries:
            if entry.name in remaining:
                remaining.remove(entry.name)
            elif exact_inventory:
                _fail(f"V0.2 documentation has an unexpected role: {entry.name}")
    if remaining:
        _fail("V0.2 documentation is missing roles: " + ", ".join(sorted(remaining)))

    documents: dict[str, dict[str, str]] = {}
    spec = b""
    for name, source_path in sorted(_DOCUMENT_SOURCES.items()):
        path = root / name
        raw = _read_bounded(path, _MAX_DOCUMENT_BYTES)
        digest = sha256_bytes(raw)
        if files.get(source_path) != digest:
            _fail(f"V0.2 document differs from source provenance: {name}", ErrorCode.TOOLCHAIN_MISMATCH)
        if source_path in _FROZEN_DIGESTS and digest != _FROZEN_DIGESTS[source_path]:
            _fail(f"V0.2 document differs from the frozen authority: {name}", ErrorCode.TOOLCHAIN_MISMATCH)
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, f"V0.2 document must be UTF-8: {name}") from exc
        if "\0" in text or len(text.strip()) < 40:
            _fail(f"V0.2 document is empty or malformed: {name}")
        if name == "spec.md":
            spec = raw
        documents[name] = {"source_path": source_path, "sha256": digest}
    return documents, spec


def _verify_policy_documents(
    root: Path, source_provenance: Path, *, expected_source_identity: Mapping[str, str], exact_inventory: bool,
) -> dict[str, Any]:
    files = _verify_provenance(source_provenance, expected_source_identity)
    documents, spec = _bound_document_snapshot(root, files, exact_inventory=exact_inventory)
    verify_frozen_v02_policy_spec_bytes(spec)
    report: dict[str, Any] = {
        "schema_version": 1,
        "report_kind": "illm-v02-policy-release-document-preflight-v1",
        "scope": "release-documents-only",
        "status": "pass",
        "source_identity": dict(expected_source_identity),
        "documents": documents,
    }
    report["documentation_digest"] = sha256_json(report)
    return report


def verify_policy_release_documents(
    documentation_root: Path, source_provenance: Path, *, expected_source_identity: Mapping[str, str],
) -> dict[str, Any]:
    """Check the exact flat document set and return a deterministic docs-only report."""
    return _verify_policy_documents(documentation_root, source_provenance,
                                    expected_source_identity=expected_source_identity, exact_inventory=True)


def _verify_policy_release_document_members(
    root: Path, source_provenance: Path, *, expected_source_identity: Mapping[str, str],
) -> dict[str, Any]:
    """Check document roles in a release root whose full inventory the caller validates."""
    return _verify_policy_documents(root, source_provenance,
                                    expected_source_identity=expected_source_identity, exact_inventory=False)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("documentation_root", type=Path, help="Directory containing only the copied document roles")
    parser.add_argument("source_provenance", type=Path, help="Copied schema-1 source-provenance.json")
    parser.add_argument("--expected-source-identity", required=True, type=Path,
                        help="JSON of the three digests from an independently trusted source")
    args = parser.parse_args(argv)
    try:
        expected = _json_object(args.expected_source_identity, _MAX_IDENTITY_BYTES)
        report = verify_policy_release_documents(args.documentation_root, args.source_provenance,
                                                 expected_source_identity=expected)
    except (OSError, ValueError) as exc:
        error = IllmError(ErrorCode.INVALID_ARGUMENT, "V0.2 documentation preflight failed", {"reason": str(exc)})
    except IllmError as exc:
        error = exc
    else:
        print(json.dumps(report, sort_keys=True))
        return 0
    print(json.dumps(error.to_dict(), sort_keys=True), file=sys.stderr)
    return error.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
