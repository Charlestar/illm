"""Cross-check a recorded supervisor interval against pinned occupancy history."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from illm.policy_cpu_numerical_contract import NumericalEvidenceError
from illm.stateful_policy_budget_history import (
    MAX_HISTORY_BYTES,
    MAX_NS,
    MAX_RECEIPT_BYTES,
    _pinned_json,
    verify_policy_budget_history,
)


def verify_policy_process_occupancy(
    ledger: Path,
    receipts: Path,
    *,
    expected_ledger_sha256: str,
    attempt_id: str,
    receipt_sha256: str,
    clock_domain: str,
    started_ns: int,
    ended_ns: int,
) -> dict[str, Any]:
    """Read the measured attempt's encompassing occupancy interval."""
    if type(started_ns) is not int or type(ended_ns) is not int or not 0 <= started_ns < ended_ns <= MAX_NS:
        raise NumericalEvidenceError("GPU process occupancy: invalid supervisor interval")
    if any(type(value) is not str for value in (attempt_id, receipt_sha256, clock_domain)):
        raise NumericalEvidenceError("GPU process occupancy: invalid attempt, receipt or clock identity")

    history = verify_policy_budget_history(ledger, receipts, expected_ledger_sha256=expected_ledger_sha256)
    measured = {"attempt_id": attempt_id, "state": "measured", "receipt_sha256": receipt_sha256}
    try:
        # Re-read the same externally pinned bytes to select the measured row.
        # Membership establishes a portable receipt filename before opening it.
        index = _pinned_json(ledger, digest=expected_ledger_sha256, limit=MAX_HISTORY_BYTES, label="occupancy history")
        if measured not in index["attempts"]:
            raise NumericalEvidenceError("GPU process occupancy: attempt and receipt are not a measured ledger row")
        receipt = _pinned_json(
            receipts / f"{receipt_sha256}.json", digest=receipt_sha256, limit=MAX_RECEIPT_BYTES, label="occupancy receipt",
        )
    except OSError as exc:
        raise NumericalEvidenceError("GPU process occupancy: pinned history or receipt became unreadable") from exc

    if receipt["outcome"] != "pass":
        raise NumericalEvidenceError("GPU process occupancy: the measured receipt outcome must be pass")
    start, end = receipt["start_ns"], receipt["end_ns"]
    if receipt["clock_domain"] != clock_domain or not start <= started_ns < ended_ns <= end:
        raise NumericalEvidenceError("GPU process occupancy: receipt clock or supervisor interval differs")

    return {
        "scope": "recorded-process-occupancy-only",
        "status": "verified_input",
        "ledger_sha256": history["ledger_sha256"],
        "attempt_id": attempt_id,
        "receipt_sha256": receipt_sha256,
        "clock_domain": clock_domain,
        "start_ns": start,
        "end_ns": end,
        "occupancy_ns": end - start,
        "coverage": history["coverage"],
        "unknown_attempt_count": len(history["unknown_attempts"]),
        "conditional_remaining_ns": history["conditional_remaining_ns"],
        "unresolved_reasons": history["unresolved_reasons"],
        "remaining_ns": None,
        "gpu_authorized": False,
    }
