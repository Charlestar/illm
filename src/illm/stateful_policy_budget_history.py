"""Verify externally pinned V0.2 GPU occupancy history offline.

The pin binds the exact ledger bytes. The caller supplies its provenance and
the inventory coverage claim. A complete single-clock input can yield a
conditional arithmetic result. The authoritative remaining budget stays
unknown and the archived CPU approval hash only binds protocol context.
"""

from __future__ import annotations

import argparse
import os
import re
import stat
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

from illm.canonical import canonical_json_text, sha256_bytes
from illm.policy_cpu_numerical_contract import NumericalEvidenceError, plain_path, strict_json
from illm.reference_qualification import _fs
from illm.stateful_policy_gate_contract import APPROVAL_SHA256, PROTOCOL_SHA256


HISTORY_KIND = "illm-v02-policy-gpu-occupancy-history-v1"
RECEIPT_KIND = "illm-v02-policy-gpu-occupancy-receipt-v1"
VERIFICATION_KIND = "illm-v02-policy-gpu-occupancy-history-verification-v1"
BOUNDARY = "before_initialization_to_safe_cleanup"
CAP_SECONDS = 3600
CAP_NS = CAP_SECONDS * 1_000_000_000
MAX_HISTORY_BYTES = 256 * 1024
MAX_RECEIPT_BYTES = 4096
MAX_ATTEMPTS = 1024
MAX_NS = (1 << 63) - 1

_SHA = re.compile(r"[0-9a-f]{64}")
_ATTEMPT = re.compile(r"[a-z0-9][a-z0-9._-]{0,127}")
_REASON = re.compile(r"[a-z][a-z0-9_-]{0,63}")
_DOMAIN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}")
_RESERVED_ID_BASES = frozenset({"con", "prn", "aux", "nul", "com0", "lpt0"}) | frozenset(
    f"{prefix}{number}" for prefix in ("com", "lpt") for number in range(1, 10)
)
_HISTORY_FIELDS = frozenset({
    "schema_version", "report_kind", "protocol_sha256", "approval_sha256", "cap_seconds", "coverage", "attempts",
})
_RECEIPT_FIELDS = frozenset({
    "schema_version", "report_kind", "attempt_id", "clock_domain", "start_ns", "end_ns",
    "boundary", "safe_cleanup", "outcome",
})


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise NumericalEvidenceError("GPU occupancy history: " + message)


def _matches(value: object, pattern: re.Pattern[str]) -> bool:
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def _ordinary_file(info: os.stat_result, limit: int) -> bool:
    return (stat.S_ISREG(info.st_mode) and info.st_nlink == 1
            and not (getattr(info, "st_file_attributes", 0) & 0x400)
            and 0 < info.st_size <= limit)


def _plain_native(path: Path) -> Path:
    return plain_path(_fs(Path(os.path.abspath(path))))


def _pinned_json(path: Path, *, digest: str, limit: int, label: str) -> Any:
    requested = _plain_native(path)
    initial = requested.lstat()
    _require(_ordinary_file(initial, limit), f"{label} must be a bounded ordinary file")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    flags |= getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(requested, flags), "rb") as handle:
        opened = os.fstat(handle.fileno())
        _require(_ordinary_file(opened, limit) and os.path.samestat(initial, opened),
                 f"{label} changed before reading")
        raw = handle.read(limit + 1)
        after = os.fstat(handle.fileno())
    _require(_ordinary_file(after, limit) and len(raw) == opened.st_size == after.st_size
             and opened.st_mtime_ns == after.st_mtime_ns,
             f"{label} changed while reading or exceeded its byte bound")
    _require(sha256_bytes(raw) == digest, f"{label} SHA-256 differs from its pin")
    return strict_json(raw, label=label)


def _check_receipt_members(directory: Path, expected: set[str]) -> None:
    root = _plain_native(directory)
    _require(root.is_dir(), "receipts must be an ordinary closed directory")
    pending = set(expected)
    with os.scandir(root) as entries:
        for entry in entries:
            _require(entry.name in pending, "receipt directory contains an unexpected member")
            # Windows DirEntry.stat can report st_nlink=0 for ordinary files.
            _require(_ordinary_file(Path(entry.path).lstat(), MAX_RECEIPT_BYTES),
                     "receipt member must be a bounded ordinary file without links")
            pending.remove(entry.name)
    _require(not pending, "receipt directory is missing referenced members")


def _verify_receipt(path: Path, *, attempt_id: str, digest: str) -> tuple[str, int, int]:
    value = _pinned_json(path, digest=digest, limit=MAX_RECEIPT_BYTES, label="occupancy receipt")
    _require(type(value) is dict and set(value) == _RECEIPT_FIELDS, "receipt fields differ")
    _require(type(value["schema_version"]) is int and value["schema_version"] == 1
             and value["report_kind"] == RECEIPT_KIND and value["attempt_id"] == attempt_id,
             "receipt schema, kind or attempt binding differs")
    _require(value["boundary"] == BOUNDARY and value["safe_cleanup"] is True,
             "receipt must cover initialization through verified safe cleanup")
    _require(value["outcome"] in ("pass", "fail", "cancelled"), "receipt outcome is invalid")
    domain, start, end = value["clock_domain"], value["start_ns"], value["end_ns"]
    _require(_matches(domain, _DOMAIN), "receipt clock domain is invalid")
    _require(type(start) is int and type(end) is int and 0 <= start < end <= MAX_NS,
             "receipt interval must be nonempty, forward integer nanoseconds")
    return cast(str, domain), cast(int, start), cast(int, end)


def _union_ns(intervals: list[tuple[int, int]]) -> int:
    ordered = sorted(intervals)
    start, end = ordered[0]
    total = 0
    for next_start, next_end in ordered[1:]:
        if next_start > end:
            total += end - start
            start, end = next_start, next_end
        else:
            end = max(end, next_end)
    return total + end - start


def _verify(ledger: Path, receipts: Path, expected_ledger_sha256: str) -> dict[str, Any]:
    _require(_matches(expected_ledger_sha256, _SHA), "an exact lowercase ledger SHA-256 pin is required")
    history = _pinned_json(ledger, digest=expected_ledger_sha256, limit=MAX_HISTORY_BYTES, label="occupancy history")
    _require(type(history) is dict and set(history) == _HISTORY_FIELDS, "history fields differ")
    _require(type(history["schema_version"]) is int and history["schema_version"] == 1
             and history["report_kind"] == HISTORY_KIND, "history schema or kind differs")
    _require(history["protocol_sha256"] == PROTOCOL_SHA256 and history["approval_sha256"] == APPROVAL_SHA256,
             "history frozen protocol or archived CPU approval digest differs")
    _require(type(history["cap_seconds"]) is int and history["cap_seconds"] == CAP_SECONDS,
             "history must retain the unchanged 3600-second cap")
    coverage, attempts = history["coverage"], history["attempts"]
    _require(coverage in ("complete", "incomplete"), "history coverage must be complete or incomplete")
    _require(type(attempts) is list and len(attempts) <= MAX_ATTEMPTS, "attempt inventory exceeds its bound or is not a list")

    previous = ""
    unknown: list[dict[str, str]] = []
    measured: dict[str, str] = {}
    for attempt in attempts:
        _require(type(attempt) is dict, "attempt must be an object")
        attempt_id = attempt.get("attempt_id")
        _require(_matches(attempt_id, _ATTEMPT) and not attempt_id.endswith(".")
                 and attempt_id.split(".", 1)[0] not in _RESERVED_ID_BASES,
                 "attempt ID must be a portable lowercase identifier")
        _require(attempt_id > previous, "attempt IDs must be unique and sorted")
        previous = attempt_id
        if attempt.get("state") == "unknown":
            _require(set(attempt) == {"attempt_id", "state", "reason"} and _matches(attempt.get("reason"), _REASON),
                     "unknown attempt fields or portable reason differ")
            unknown.append({"attempt_id": attempt_id, "reason": attempt["reason"]})
        else:
            _require(set(attempt) == {"attempt_id", "state", "receipt_sha256"} and attempt.get("state") == "measured"
                     and _matches(attempt.get("receipt_sha256"), _SHA), "measured attempt fields or receipt digest differ")
            digest = attempt["receipt_sha256"]
            _require(digest not in measured, "receipt digest is bound to multiple attempts")
            measured[digest] = attempt_id
    _require(coverage != "complete" or not unknown, "complete coverage contradicts unknown attempts")

    receipt_root = _plain_native(receipts)
    names = {f"{digest}.json" for digest in measured}
    _check_receipt_members(receipt_root, names)
    grouped: dict[str, list[tuple[int, int]]] = {}
    for digest, attempt_id in measured.items():
        domain, start, end = _verify_receipt(receipt_root / f"{digest}.json", attempt_id=attempt_id, digest=digest)
        grouped.setdefault(domain, []).append((start, end))
    _check_receipt_members(receipt_root, names)

    per_domain = {domain: _union_ns(grouped[domain]) for domain in sorted(grouped)}
    overrun = {domain: used - CAP_NS for domain, used in per_domain.items() if used > CAP_NS}
    reasons: list[str] = []
    if coverage == "incomplete":
        reasons.append("history_incomplete")
    if unknown:
        reasons.append("unknown_attempts")
    if not attempts:
        reasons.append("empty_history")
    if len(per_domain) > 1:
        reasons.append("incomparable_clock_domains")
    if overrun:
        reasons.append("budget_overrun")
    # No cross-domain timestamp arithmetic, and no reset by empty inventory.
    conditional_remaining = None if reasons else CAP_NS - next(iter(per_domain.values()))
    return {
        "schema_version": 1, "report_kind": VERIFICATION_KIND, "scope": "historical-occupancy-only",
        "status": "verified_input", "ledger_sha256": expected_ledger_sha256,
        "protocol_sha256": PROTOCOL_SHA256, "approval_sha256": APPROVAL_SHA256,
        "cap_seconds": CAP_SECONDS, "coverage": coverage, "attempt_count": len(attempts),
        "measured_attempt_count": len(measured), "unknown_attempts": unknown,
        "per_domain_ns": per_domain, "overrun_ns_by_domain": overrun,
        "unresolved_reasons": reasons, "conditional_remaining_ns": conditional_remaining,
        "remaining_ns": None, "gpu_authorized": False,
    }


def verify_policy_budget_history(ledger: Path, receipts: Path, *, expected_ledger_sha256: str) -> dict[str, Any]:
    """Check exact input bytes and report arithmetic conditional on claimed coverage."""
    try:
        return _verify(ledger, receipts, expected_ledger_sha256)
    except (OSError, ValueError) as exc:
        if isinstance(exc, NumericalEvidenceError):
            raise
        raise NumericalEvidenceError("GPU occupancy history: evidence path or read failed") from exc


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("--ledger-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        result = verify_policy_budget_history(args.ledger, args.receipts, expected_ledger_sha256=args.ledger_sha256)
    except NumericalEvidenceError as exc:
        print(canonical_json_text({"status": "invalid_input", "error": str(exc), "gpu_authorized": False}), file=sys.stderr)
        return 1
    print(canonical_json_text(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
