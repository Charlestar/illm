"""Join a recorded process window to a measured ledger receipt on the CPU."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from illm.canonical import canonical_json_bytes, sha256_bytes
from illm.policy_cpu_numerical_contract import NumericalEvidenceError
from illm.stateful_policy_budget_history import CAP_NS
from illm.stateful_policy_gpu_process_occupancy import verify_policy_process_occupancy
from test_stateful_policy_budget_history import _archive, _receipt, _unknown


def _pin(value: dict[str, Any]) -> str:
    return sha256_bytes(canonical_json_bytes(value) + b"\n")


def _verify(archive: tuple[Path, Path, str], receipt: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    ledger, receipts, ledger_pin = archive
    arguments = {
        "expected_ledger_sha256": ledger_pin,
        "attempt_id": receipt["attempt_id"],
        "receipt_sha256": _pin(receipt),
        "clock_domain": "boot-a",
        "started_ns": 20,
        "ended_ns": 30,
        **overrides,
    }
    return verify_policy_process_occupancy(ledger, receipts, **arguments)


def test_uses_the_full_occupancy_interval_and_retains_incomplete_history(tmp_path: Path) -> None:
    receipt = _receipt("formal-a", 10, 50)
    archive = _archive(tmp_path, receipt, unknown=(_unknown("old-failure"),), coverage="incomplete")
    result = _verify(archive, receipt)
    assert result == {
        "scope": "recorded-process-occupancy-only",
        "status": "verified_input",
        "ledger_sha256": archive[2],
        "attempt_id": "formal-a",
        "receipt_sha256": _pin(receipt),
        "clock_domain": "boot-a",
        "start_ns": 10,
        "end_ns": 50,
        "occupancy_ns": 40,
        "coverage": "incomplete",
        "unknown_attempt_count": 1,
        "conditional_remaining_ns": None,
        "unresolved_reasons": ["history_incomplete", "unknown_attempts"],
        "remaining_ns": None,
        "gpu_authorized": False,
    }


def test_conditional_balance_still_uses_all_verified_history(tmp_path: Path) -> None:
    formal = _receipt("formal-a", 10, 50)
    previous = _receipt("old-a", 0, 15, outcome="fail")
    result = _verify(_archive(tmp_path, formal, previous), formal, started_ns=10, ended_ns=50)
    assert result["occupancy_ns"] == 40
    assert result["conditional_remaining_ns"] == CAP_NS - 50
    assert result["remaining_ns"] is None and result["gpu_authorized"] is False


@pytest.mark.parametrize("fault", ["crossed-receipt", "unknown-attempt", "malformed-receipt-pin"])
def test_requires_the_exact_measured_attempt_and_receipt_pair(tmp_path: Path, fault: str) -> None:
    formal = _receipt("formal-a", 10, 50)
    previous = _receipt("old-a", 0, 15)
    archive = _archive(tmp_path, formal, previous, unknown=(_unknown("old-b"),), coverage="incomplete")
    overrides = {
        "crossed-receipt": {"receipt_sha256": _pin(previous)},
        "unknown-attempt": {"attempt_id": "old-b"},
        "malformed-receipt-pin": {"receipt_sha256": "../ledger"},
    }
    with pytest.raises(NumericalEvidenceError, match="not a measured ledger row"):
        _verify(archive, formal, **overrides[fault])


@pytest.mark.parametrize("outcome", ["fail", "cancelled"])
def test_measured_failure_or_cancellation_cannot_bind_a_successful_run(tmp_path: Path, outcome: str) -> None:
    receipt = _receipt("formal-a", 10, 50, outcome=outcome)
    with pytest.raises(NumericalEvidenceError, match="outcome must be pass"):
        _verify(_archive(tmp_path, receipt), receipt)


@pytest.mark.parametrize("overrides", [{"clock_domain": "boot-b"}, {"started_ns": 9}, {"ended_ns": 51}])
def test_requires_one_clock_and_a_receipt_covering_the_supervisor(tmp_path: Path, overrides: dict[str, Any]) -> None:
    receipt = _receipt("formal-a", 10, 50)
    with pytest.raises(NumericalEvidenceError, match="clock or supervisor interval differs"):
        _verify(_archive(tmp_path, receipt), receipt, **overrides)


@pytest.mark.parametrize("overrides", [{"started_ns": False}, {"ended_ns": 20}])
def test_refuses_invalid_supervisor_intervals(tmp_path: Path, overrides: dict[str, Any]) -> None:
    receipt = _receipt("formal-a", 10, 50)
    with pytest.raises(NumericalEvidenceError, match="invalid supervisor interval"):
        _verify(_archive(tmp_path, receipt), receipt, **overrides)


def test_unrelated_history_receipt_must_also_verify(tmp_path: Path) -> None:
    formal = _receipt("formal-a", 10, 50)
    previous = _receipt("old-a", 0, 15)
    archive = _archive(tmp_path, formal, previous)
    unrelated = archive[1] / f"{_pin(previous)}.json"
    unrelated.write_bytes(unrelated.read_bytes() + b" ")
    with pytest.raises(NumericalEvidenceError, match="receipt SHA-256 differs"):
        _verify(archive, formal)
