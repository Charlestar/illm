"""Synthetic archives exercise occupancy arithmetic, not consent or CUDA."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from illm.canonical import canonical_json_bytes, sha256_bytes
from illm.policy_cpu_numerical_contract import NumericalEvidenceError
from illm import stateful_policy_budget_history as history
from illm.stateful_policy_gate_contract import APPROVAL_SHA256, PROTOCOL_SHA256


def _receipt(attempt_id: str, start: int, end: int, *, domain: str = "boot-a", **extra: Any) -> dict[str, Any]:
    return {
        "schema_version": 1, "report_kind": history.RECEIPT_KIND, "attempt_id": attempt_id,
        "clock_domain": domain, "start_ns": start, "end_ns": end,
        "boundary": history.BOUNDARY, "safe_cleanup": True, "outcome": "pass", **extra,
    }


def _unknown(attempt_id: str) -> dict[str, str]:
    return {"attempt_id": attempt_id, "state": "unknown", "reason": "occupancy_receipt_unavailable"}


def _archive(tmp: Path, *values: dict[str, Any] | bytes, unknown: tuple[dict[str, str], ...] = (),
             coverage: str = "complete", **overrides: Any) -> tuple[Path, Path, str]:
    ledger, receipts = tmp / "ledger.json", tmp / "receipts"
    receipts.mkdir()
    attempts = list(unknown)
    for value in values:
        raw = value if isinstance(value, bytes) else canonical_json_bytes(value) + b"\n"
        digest = sha256_bytes(raw)
        (receipts / f"{digest}.json").write_bytes(raw)
        attempts.append({"attempt_id": json.loads(raw)["attempt_id"], "state": "measured", "receipt_sha256": digest})
    raw = canonical_json_bytes({
        "schema_version": 1, "report_kind": history.HISTORY_KIND, "cap_seconds": 3600,
        "protocol_sha256": PROTOCOL_SHA256, "approval_sha256": APPROVAL_SHA256,
        "coverage": coverage, "attempts": sorted(attempts, key=lambda a: a["attempt_id"]), **overrides,
    }) + b"\n"
    ledger.write_bytes(raw)
    return ledger, receipts, sha256_bytes(raw)


def _verify(archive: tuple[Path, Path, str]) -> dict[str, Any]:
    ledger, receipts, digest = archive
    return history.verify_policy_budget_history(ledger, receipts, expected_ledger_sha256=digest)


def test_complete_single_clock_unions_overlap_and_keeps_failed_usage(tmp_path: Path) -> None:
    archive = _archive(tmp_path, _receipt("a", 10, 30), _receipt("b", 25, 40, outcome="fail"),
                       _receipt("c", 40, 50, outcome="cancelled"), _receipt("d", 60, 65))
    result = _verify(archive)
    assert result["per_domain_ns"] == {"boot-a": 45}
    assert result["conditional_remaining_ns"] == history.CAP_NS - 45
    assert result["remaining_ns"] is None
    assert result["unresolved_reasons"] == []
    assert result["measured_attempt_count"] == result["attempt_count"] == 4
    assert result["ledger_sha256"] == archive[2]
    assert result["gpu_authorized"] is False


def test_incomplete_history_preserves_known_subtotal_but_not_a_balance(tmp_path: Path) -> None:
    missing = _unknown("unretained-failure")
    result = _verify(_archive(tmp_path, _receipt("a", 10, 30), unknown=(missing,), coverage="incomplete"))
    assert result["remaining_ns"] is result["conditional_remaining_ns"] is None
    assert result["unknown_attempts"] == [{"attempt_id": missing["attempt_id"], "reason": missing["reason"]}]
    assert result["per_domain_ns"] == {"boot-a": 20}
    assert result["unresolved_reasons"] == ["history_incomplete", "unknown_attempts"]
    assert result["gpu_authorized"] is False


def test_incomparable_clock_domains_are_never_combined(tmp_path: Path) -> None:
    result = _verify(_archive(tmp_path, _receipt("a", 10, 30, domain="host:boot-b"),
                              _receipt("b", 0, 20, domain="host:boot-a")))
    assert list(result["per_domain_ns"].items()) == [("host:boot-a", 20), ("host:boot-b", 20)]
    assert result["remaining_ns"] is result["conditional_remaining_ns"] is None
    assert result["unresolved_reasons"] == ["incomparable_clock_domains"]


def test_complete_exhaustion_has_zero_conditional_remaining(tmp_path: Path) -> None:
    result = _verify(_archive(tmp_path, _receipt("a", 30, history.CAP_NS + 30)))
    assert result["conditional_remaining_ns"] == 0
    assert result["remaining_ns"] is None
    assert result["unresolved_reasons"] == []
    assert result["overrun_ns_by_domain"] == {}


def test_measured_overrun_reported_even_with_incomplete_and_incomparable_history(tmp_path: Path) -> None:
    result = _verify(_archive(tmp_path, _receipt("a", 0, history.CAP_NS + 17),
                              _receipt("b", 0, 20, domain="boot-b"),
                              coverage="incomplete", unknown=(_unknown("c"),)))
    assert result["overrun_ns_by_domain"] == {"boot-a": 17}
    assert result["per_domain_ns"] == {"boot-a": history.CAP_NS + 17, "boot-b": 20}
    assert result["remaining_ns"] is result["conditional_remaining_ns"] is None
    assert result["unresolved_reasons"] == [
        "history_incomplete", "unknown_attempts", "incomparable_clock_domains", "budget_overrun",
    ]


def test_empty_complete_archive_cannot_reset_budget(tmp_path: Path) -> None:
    result = _verify(_archive(tmp_path))
    assert result["remaining_ns"] is result["conditional_remaining_ns"] is None
    assert result["unresolved_reasons"] == ["empty_history"]
    assert result["gpu_authorized"] is False


def test_external_pin_is_required_and_pins_exact_bytes(tmp_path: Path) -> None:
    ledger, receipts, digest = _archive(tmp_path)
    with pytest.raises(NumericalEvidenceError, match="exact lowercase ledger SHA-256 pin"):
        history.verify_policy_budget_history(ledger, receipts, expected_ledger_sha256=digest.upper())
    ledger.write_bytes(ledger.read_bytes() + b" ")
    with pytest.raises(NumericalEvidenceError, match="history SHA-256 differs"):
        _verify((ledger, receipts, digest))


@pytest.mark.parametrize("fault, message", [
    ("missing", "missing referenced members"), ("extra", "unexpected member"),
    ("tampered", "receipt SHA-256 differs"), ("directory", "ordinary file"),
    ("oversized", "bounded ordinary file"),
])
def test_receipt_directory_is_closed_and_each_file_is_pinned(tmp_path: Path, fault: str, message: str) -> None:
    archive = _archive(tmp_path, _receipt("a", 0, 10))
    receipts = archive[1]
    member, = receipts.iterdir()
    if fault == "missing":
        member.unlink()
    elif fault == "extra":
        (receipts / "other.json").write_bytes(b"{}")
    elif fault == "tampered":
        member.write_bytes(member.read_bytes() + b" ")
    elif fault == "directory":
        member.unlink()
        member.mkdir()
    else:
        member.write_bytes(b" " * (history.MAX_RECEIPT_BYTES + 1))
    with pytest.raises(NumericalEvidenceError, match=message):
        _verify(archive)


def test_hard_link_aliases_are_rejected(tmp_path: Path) -> None:
    archive = _archive(tmp_path, _receipt("a", 0, 10))
    member, = archive[1].iterdir()
    try:
        os.link(member, tmp_path / "receipt-alias.json")
    except OSError as exc:
        pytest.skip(f"hard links unavailable: {exc}")
    with pytest.raises(NumericalEvidenceError, match="without links"):
        _verify(archive)


def test_receipts_root_cannot_be_a_symlink(tmp_path: Path) -> None:
    ledger, receipts, digest = _archive(tmp_path, _receipt("a", 0, 10))
    alias = tmp_path / "receipts-alias"
    try:
        alias.symlink_to(receipts, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"directory symlinks unavailable: {exc}")
    with pytest.raises(NumericalEvidenceError, match="link or reparse"):
        _verify((ledger, alias, digest))


@pytest.mark.parametrize("target", ["ledger", "receipt"])
def test_pinned_duplicate_json_keys_rejected(tmp_path: Path, target: str) -> None:
    if target == "ledger":
        ledger, receipts, _ = _archive(tmp_path)
        raw = b'{"schema_version":1,' + ledger.read_bytes()[1:]
        ledger.write_bytes(raw)
        archive = ledger, receipts, sha256_bytes(raw)
    else:
        raw = b'{"start_ns":0,' + canonical_json_bytes(_receipt("a", 0, 10))[1:]
        archive = _archive(tmp_path, raw)
    with pytest.raises(NumericalEvidenceError, match="duplicate JSON key"):
        _verify(archive)


@pytest.mark.parametrize("attempts", [(_unknown("a"), _unknown("a")), (_unknown("b"), _unknown("a"))])
def test_attempt_ids_must_be_unique_and_sorted(tmp_path: Path, attempts: tuple[dict[str, str], ...]) -> None:
    with pytest.raises(NumericalEvidenceError, match="unique and sorted"):
        _verify(_archive(tmp_path, coverage="incomplete", attempts=list(attempts)))


@pytest.mark.parametrize("bad_id", ["../escape", "A", "nul.json", "final."])
def test_attempt_ids_are_portable(tmp_path: Path, bad_id: str) -> None:
    with pytest.raises(NumericalEvidenceError, match="portable lowercase identifier"):
        _verify(_archive(tmp_path, unknown=(_unknown(bad_id),), coverage="incomplete"))


@pytest.mark.parametrize("patch, message", [
    ({"start_ns": False}, "integer nanoseconds"), ({"end_ns": 5.0}, "integer nanoseconds"),
    ({"start_ns": 10}, "nonempty"), ({"start_ns": -1}, "nonempty"),
    ({"clock_domain": ""}, "clock domain"), ({"safe_cleanup": False}, "safe cleanup"),
    ({"safe_cleanup": 1}, "safe cleanup"), ({"boundary": "kernel_only"}, "safe cleanup"),
    ({"outcome": "timeout"}, "outcome"), ({"schema_version": True}, "receipt schema"),
    ({"kernel_duration_ns": 1}, "receipt fields"),
])
def test_receipt_shape_time_and_boundary_fail_closed(tmp_path: Path, patch: dict[str, Any], message: str) -> None:
    value = _receipt("a", 0, 10)
    value.update(patch)
    with pytest.raises(NumericalEvidenceError, match=message):
        _verify(_archive(tmp_path, value))


def test_receipt_binds_its_attempt_id(tmp_path: Path) -> None:
    value = _receipt("a", 0, 10)
    digest = sha256_bytes(canonical_json_bytes(value) + b"\n")
    with pytest.raises(NumericalEvidenceError, match="attempt binding differs"):
        _verify(_archive(tmp_path, value, attempts=[{"attempt_id": "b", "state": "measured", "receipt_sha256": digest}]))


@pytest.mark.parametrize("patch, message", [
    ({"schema_version": True}, "schema or kind"), ({"cap_seconds": 3600.0}, "3600-second cap"),
    ({"cap_seconds": 3601}, "3600-second cap"), ({"approval_sha256": "0" * 64}, "CPU approval digest"),
    ({"protocol_sha256": "0" * 64}, "frozen protocol"), ({"gpu_authorized": True}, "history fields"),
    ({"attempts": [None] * (history.MAX_ATTEMPTS + 1)}, "inventory exceeds"),
])
def test_history_pins_context_and_has_no_authorization_field(tmp_path: Path, patch: dict[str, Any], message: str) -> None:
    with pytest.raises(NumericalEvidenceError, match=message):
        _verify(_archive(tmp_path, **patch))


def test_complete_coverage_cannot_include_unknown_attempts(tmp_path: Path) -> None:
    with pytest.raises(NumericalEvidenceError, match="contradicts unknown"):
        _verify(_archive(tmp_path, unknown=(_unknown("a"),)))


def test_cli_reports_honest_unknown_without_writing_or_authorizing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ledger, receipts, digest = _archive(tmp_path, coverage="incomplete", unknown=(_unknown("a"),))
    original = ledger.read_bytes()
    assert history.main([str(ledger), str(receipts), "--ledger-sha256", digest]) == 0
    result = capsys.readouterr()
    assert not result.err
    report = json.loads(result.out)
    assert report["status"] == "verified_input"
    assert report["remaining_ns"] is report["conditional_remaining_ns"] is None
    assert report["gpu_authorized"] is False
    assert ledger.read_bytes() == original and list(receipts.iterdir()) == []
    assert history.main([str(ledger), str(receipts), "--ledger-sha256", "0" * 64]) != 0
    result = capsys.readouterr()
    assert not result.out
    assert json.loads(result.err)["status"] == "invalid_input"
