"""Exercise documentation binding with synthetic provenance and frozen header shape."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from illm import stateful_policy_release_documents
from illm.canonical import canonical_json_bytes, sha256_bytes, sha256_json
from illm.domain.errors import ErrorCode, IllmError
from illm.policy_cpu_numerical_contract import NumericalEvidenceError
from illm.reference_qualification import BASE_LOCKS, BOOTSTRAP_FILES, PROJECT_FILES
from illm.stateful_policy_release_documents import (
    _verify_policy_release_document_members,
    verify_policy_release_documents,
)
from illm.stateful_release import DOCUMENT_SOURCES


_ROOT = Path(__file__).resolve().parents[2]
_FROZEN_AUTHORITIES = {
    "v0.2-numerical-policy-protocol.md": "docs/implementation/v0.2-numerical-policy-protocol.md",
    "v0.2-policy-approval.json": "docs/implementation/v0.2-policy-approval.json",
    "v0.2-policy-inputs-draft.json": "docs/implementation/v0.2-policy-inputs-draft.json",
}
_ROLES = {
    **DOCUMENT_SOURCES,
    "ADR-006-stateful-streaming.md": "docs/adr/ADR-006-stateful-streaming.md",
    "ADR-007-numerical-execution-policies.md": "docs/adr/ADR-007-numerical-execution-policies.md",
    **_FROZEN_AUTHORITIES,
}


@dataclass(frozen=True)
class _DocumentsFixture:
    root: Path
    provenance: Path
    expected: dict[str, str]


def _write_json(path: Path, value: object) -> None:
    path.write_bytes(canonical_json_bytes(value) + b"\n")


def _seal_provenance(path: Path, metadata: dict[str, Any]) -> dict[str, str]:
    files = metadata["project_files"]
    identity = {
        "project_root_digest": sha256_json(sorted(files.items())),
        "bootstrap_digest": sha256_json(sorted((name, files[name]) for name in BOOTSTRAP_FILES)),
        "base_lock_digest": sha256_json(sorted(metadata["base_lock_files"].items())),
    }
    _write_json(path, {**metadata, "source_identity": identity})
    return identity


@pytest.fixture
def documents(tmp_path: Path) -> _DocumentsFixture:
    root = tmp_path / "docs-only"
    root.mkdir()
    files = {name: sha256_bytes(name.encode()) for name in (*PROJECT_FILES, *BOOTSTRAP_FILES)}
    for name, source in _ROLES.items():
        raw = (_ROOT / source).read_bytes()
        if name == "spec.md":
            opening, divider, rest = raw.partition(b"```yaml\n")
            header, close, body = rest.partition(b"\n```\n")
            assert divider and close
            header = header.replace(b"status: accepted", b"status: implemented").replace(
                b"reason: spec_not_implemented", b"reason: final_source_bound_gate_pending",
            )
            raw = opening + divider + header + close + body
        (root / name).write_bytes(raw)
        files[source] = sha256_bytes(raw)
    provenance = tmp_path / "source-provenance.json"
    base = {name: files[name] for name in BASE_LOCKS}
    base["vendor/wheels/unit.whl"] = sha256_bytes(b"synthetic wheel identity")
    expected = _seal_provenance(provenance, {
        "schema_version": 1, "project_files": files, "base_lock_files": base,
        "project_name": "illm", "project_version": "0.2.0",
    })
    return _DocumentsFixture(root, provenance, expected)


def _verify(fixture: _DocumentsFixture) -> dict[str, Any]:
    return verify_policy_release_documents(fixture.root, fixture.provenance, expected_source_identity=fixture.expected)


def _replace_and_reseal(fixture: _DocumentsFixture, name: str, raw: bytes) -> dict[str, str]:
    (fixture.root / name).write_bytes(raw)
    metadata = json.loads(fixture.provenance.read_bytes())
    assert isinstance(metadata, dict)
    metadata["project_files"][_ROLES[name]] = sha256_bytes(raw)
    return _seal_provenance(fixture.provenance, metadata)


def test_binds_closed_roles_and_deterministic_report(documents: _DocumentsFixture) -> None:
    report = _verify(documents)
    assert report["status"] == "pass"
    assert report["scope"] == "release-documents-only"
    assert report["source_identity"] == documents.expected
    assert report["documents"] == {
        name: {"source_path": source, "sha256": sha256_bytes((documents.root / name).read_bytes())}
        for name, source in _ROLES.items()
    }
    assert report["documentation_digest"] == sha256_json({
        key: value for key, value in report.items() if key != "documentation_digest"
    })
    assert _verify(documents) == report


def test_release_root_document_members_have_the_same_report(documents: _DocumentsFixture) -> None:
    report = _verify(documents)
    _write_json(documents.root / "manifest.json", {"schema_version": 3})
    assert _verify_policy_release_document_members(
        documents.root, documents.provenance, expected_source_identity=documents.expected,
    ) == report
    with pytest.raises(IllmError, match="unexpected role: manifest.json"):
        _verify(documents)


def test_release_root_rejects_modified_document_member(documents: _DocumentsFixture) -> None:
    _write_json(documents.root / "manifest.json", {"schema_version": 3})
    with (documents.root / "teach-back.md").open("ab") as stream:
        stream.write(b"\nEdited teaching material.\n")
    with pytest.raises(IllmError, match="differs from source provenance: teach-back.md") as caught:
        _verify_policy_release_document_members(
            documents.root, documents.provenance, expected_source_identity=documents.expected,
        )
    assert caught.value.code == ErrorCode.TOOLCHAIN_MISMATCH


def test_rejects_copied_bytes_differing_from_provenance(documents: _DocumentsFixture) -> None:
    (documents.root / "teach-back.md").write_bytes(b"A modified teaching document with an independent-looking title.\n")
    with pytest.raises(IllmError, match="differs from source provenance: teach-back.md"):
        _verify(documents)


def test_self_consistent_reseal_cannot_replace_independent_pin(documents: _DocumentsFixture) -> None:
    raw = (documents.root / "release-notes.md").read_bytes() + b"\nEdited release notes.\n"
    resigned = _replace_and_reseal(documents, "release-notes.md", raw)
    assert resigned["project_root_digest"] != documents.expected["project_root_digest"]
    with pytest.raises(IllmError, match="differs from the pinned source identity") as caught:
        _verify(documents)
    assert caught.value.code == ErrorCode.TOOLCHAIN_MISMATCH


@pytest.mark.parametrize("name", list(_FROZEN_AUTHORITIES))
def test_frozen_authority_requires_its_registered_bytes(documents: _DocumentsFixture, name: str) -> None:
    raw = (documents.root / name).read_bytes() + b"\n"
    expected = _replace_and_reseal(documents, name, raw)
    with pytest.raises(IllmError, match="differs from the frozen authority"):
        verify_policy_release_documents(documents.root, documents.provenance, expected_source_identity=expected)


def test_accepted_spec_refuses_even_with_matching_provenance(documents: _DocumentsFixture) -> None:
    expected = _replace_and_reseal(documents, "spec.md", (_ROOT / _ROLES["spec.md"]).read_bytes())
    with pytest.raises(IllmError, match="implemented, unqualified pre-gate snapshot"):
        verify_policy_release_documents(documents.root, documents.provenance, expected_source_identity=expected)


def test_spec_checks_the_same_bytes_as_the_source_digest(
    documents: _DocumentsFixture, monkeypatch: pytest.MonkeyPatch,
) -> None:
    frozen = (documents.root / "spec.md").read_bytes()
    accepted = (_ROOT / _ROLES["spec.md"]).read_bytes()
    expected = _replace_and_reseal(documents, "spec.md", accepted)
    original_read = stateful_policy_release_documents._read_bounded
    reads = 0

    def alternate_spec(path: Path, maximum: int) -> bytes:
        nonlocal reads
        if path.name != "spec.md":
            return original_read(path, maximum)
        reads += 1
        if reads > 1:
            path.write_bytes(accepted)
            return original_read(path, maximum)
        raw = original_read(path, maximum)
        path.write_bytes(frozen)
        return raw

    monkeypatch.setattr(stateful_policy_release_documents, "_read_bounded", alternate_spec)
    with pytest.raises(IllmError, match="implemented, unqualified pre-gate snapshot"):
        verify_policy_release_documents(documents.root, documents.provenance, expected_source_identity=expected)
    assert reads == 1


@pytest.mark.parametrize("kind", ["extra", "missing", "wrong-case"])
def test_role_inventory_is_exact(documents: _DocumentsFixture, kind: str) -> None:
    path = documents.root / "teach-back.md"
    if kind == "missing":
        path.unlink()
    elif kind == "wrong-case":
        raw = path.read_bytes()
        path.unlink()
        (documents.root / "Teach-back.md").write_bytes(raw)
    else:
        (documents.root / "local-notes").mkdir()
    with pytest.raises(IllmError, match="unexpected role|missing roles"):
        _verify(documents)


def test_invalid_provenance_and_missing_pin_fail_closed(documents: _DocumentsFixture) -> None:
    with pytest.raises(IllmError, match="independently supplied source identity"):
        verify_policy_release_documents(documents.root, documents.provenance, expected_source_identity={})
    raw = documents.provenance.read_bytes().replace(b'"schema_version":1', b'"schema_version":true')
    documents.provenance.write_bytes(raw)
    with pytest.raises(IllmError, match="unsupported V0.2 documentation source provenance"):
        _verify(documents)
    documents.provenance.write_bytes(raw.replace(b'"schema_version":true', b'"schema_version":1,"schema_version":1'))
    with pytest.raises(NumericalEvidenceError, match="duplicate JSON key"):
        _verify(documents)


def test_refuses_oversized_document_and_provenance(documents: _DocumentsFixture) -> None:
    with (documents.root / "commands.txt").open("wb") as stream:
        stream.truncate(512 * 1024 + 1)
    with pytest.raises(IllmError, match="exceeds its byte limit: commands.txt"):
        _verify(documents)
    with documents.provenance.open("wb") as stream:
        stream.truncate(4 * 1024**2 + 1)
    with pytest.raises(IllmError, match="exceeds its byte limit: source-provenance.json"):
        _verify(documents)


def test_refuses_hard_linked_document(tmp_path: Path, documents: _DocumentsFixture) -> None:
    try:
        os.link(documents.root / "commands.txt", tmp_path / "commands-alias.txt")
    except OSError:
        pytest.skip("hard links unavailable on test volume")
    with pytest.raises(NumericalEvidenceError, match="hard-link alias"):
        _verify(documents)


def test_refuses_fifo_provenance(documents: _DocumentsFixture, make_real_fifo: Callable[[str], Path]) -> None:
    with pytest.raises(IllmError, match="must be an ordinary, unaliased file"):
        verify_policy_release_documents(documents.root, make_real_fifo("source-provenance.json"),
                                        expected_source_identity=documents.expected)


def test_maintainer_cli_requires_separate_identity(tmp_path: Path, documents: _DocumentsFixture) -> None:
    expected = tmp_path / "expected.json"
    _write_json(expected, documents.expected)
    command = [sys.executable, "-m", "illm.stateful_policy_release_documents", str(documents.root),
               str(documents.provenance), "--expected-source-identity", str(expected)]
    completed = subprocess.run(command, capture_output=True, check=False)
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == _verify(documents)
    _write_json(expected, {})
    rejected = subprocess.run(command, capture_output=True, check=False)
    assert rejected.returncode == 64
    assert not rejected.stdout
    assert "independently supplied source identity" in json.loads(rejected.stderr)["message"]
