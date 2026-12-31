"""Four-field physical extent ownership and lease/ticket contracts (torch-free, time-free)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Mapping

from illm.domain.errors import ErrorCode, IllmError


_FORBIDDEN_OWNERSHIP_FIELDS = frozenset({"refcount", "cache_refcount"})
_EXACT_OWNERSHIP_FIELDS = frozenset(
    {
        "request_lease_count",
        "inflight_reader_writer_count",
        "cache_indexed",
        "cache_owner",
    }
)
AccessKind = Literal["read", "write", "read_write"]


@dataclass(frozen=True, slots=True)
class CacheOwnershipV1:
    """Explicit four-field physical KV page/extent ownership (format_frozen_for_v0)."""

    request_lease_count: int
    inflight_reader_writer_count: int
    cache_indexed: bool
    cache_owner: str | None

    def __post_init__(self) -> None:
        if type(self.request_lease_count) is not int or self.request_lease_count < 0:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "request_lease_count must be a nonnegative integer",
                details={"field": "request_lease_count"},
            )
        if type(self.inflight_reader_writer_count) is not int or self.inflight_reader_writer_count < 0:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "inflight_reader_writer_count must be a nonnegative integer",
                details={"field": "inflight_reader_writer_count"},
            )
        if type(self.cache_indexed) is not bool:
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "cache_indexed must be bool",
                details={"field": "cache_indexed"},
            )
        if self.cache_owner is not None and (
            not isinstance(self.cache_owner, str) or not self.cache_owner
        ):
            raise IllmError(
                ErrorCode.INVALID_ARGUMENT,
                "cache_owner must be None or a nonempty string",
                details={"field": "cache_owner"},
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_lease_count": self.request_lease_count,
            "inflight_reader_writer_count": self.inflight_reader_writer_count,
            "cache_indexed": self.cache_indexed,
            "cache_owner": self.cache_owner,
        }

    def is_evictable_given_leaf(self, expected_cache_owner: str) -> tuple[bool, str]:
        """Check whether an extent is eligible for leaf eviction; cache_owner never blocks itself."""
        if self.request_lease_count > 0:
            return False, "INELIGIBLE_REQUEST_LEASE"
        if self.inflight_reader_writer_count > 0:
            return False, "INELIGIBLE_INFLIGHT_ACCESS"
        if not self.cache_indexed:
            return False, "INELIGIBLE_NOT_INDEXED"
        if self.cache_owner != expected_cache_owner:
            return False, "INELIGIBLE_OWNER_MISMATCH"
        return True, "ELIGIBLE"


def validate_four_field_ownership(obj: Mapping[str, Any]) -> CacheOwnershipV1:
    """Validate a serialized four-field ownership mapping, rejecting generic refcounts."""
    if not isinstance(obj, Mapping):
        raise IllmError(ErrorCode.CAPTURE_CORRUPT, "ownership payload must be a mapping")
    keys = set(obj.keys())
    forbidden_present = keys & _FORBIDDEN_OWNERSHIP_FIELDS
    if forbidden_present:
        raise IllmError(
            ErrorCode.CAPTURE_CORRUPT,
            f"forbidden generic refcount field(s) in ownership: {sorted(forbidden_present)}",
            details={"forbidden_fields": sorted(forbidden_present)},
        )
    if keys != _EXACT_OWNERSHIP_FIELDS:
        raise IllmError(
            ErrorCode.CAPTURE_CORRUPT,
            "ownership mapping must contain exact four fields",
            details={"keys": sorted(str(k) for k in keys)},
        )
    req_leases = obj["request_lease_count"]
    inflight = obj["inflight_reader_writer_count"]
    indexed = obj["cache_indexed"]
    owner = obj["cache_owner"]
    if type(req_leases) is not int or req_leases < 0:
        raise IllmError(ErrorCode.CAPTURE_CORRUPT, "invalid request_lease_count in ownership")
    if type(inflight) is not int or inflight < 0:
        raise IllmError(ErrorCode.CAPTURE_CORRUPT, "invalid inflight_reader_writer_count in ownership")
    if type(indexed) is not bool:
        raise IllmError(ErrorCode.CAPTURE_CORRUPT, "invalid cache_indexed in ownership")
    if owner is not None and (not isinstance(owner, str) or not owner):
        raise IllmError(ErrorCode.CAPTURE_CORRUPT, "invalid cache_owner in ownership")
    return CacheOwnershipV1(
        request_lease_count=req_leases,
        inflight_reader_writer_count=inflight,
        cache_indexed=indexed,
        cache_owner=owner,
    )


@dataclass(frozen=True, slots=True)
class RequestLeaseV1:
    """Explicit request-held read lease over cached prefix extents and pages."""

    request_lease_id: str
    request_id: str
    extent_ids: tuple[str, ...]
    page_ids: tuple[int, ...]
    acquired_index_version: int

    def __post_init__(self) -> None:
        if not isinstance(self.request_lease_id, str) or not self.request_lease_id:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "request_lease_id must be a nonempty string")
        if not isinstance(self.request_id, str) or not self.request_id:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "request_id must be a nonempty string")
        if not isinstance(self.extent_ids, tuple) or any(not isinstance(e, str) or not e for e in self.extent_ids):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "extent_ids must be a tuple of nonempty strings")
        if not isinstance(self.page_ids, tuple) or any(type(p) is not int or p < 0 for p in self.page_ids):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "page_ids must be a tuple of nonnegative ints")
        if type(self.acquired_index_version) is not int or self.acquired_index_version < 0:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "acquired_index_version must be a nonnegative int")


@dataclass(frozen=True, slots=True)
class InflightAccessTicketV1:
    """Explicit in-flight reader/writer access ticket resolved only on completion fence."""

    ticket_id: str
    access_kind: AccessKind
    page_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.ticket_id, str) or not self.ticket_id:
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "ticket_id must be a nonempty string")
        if self.access_kind not in ("read", "write", "read_write"):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "access_kind must be read, write, or read_write")
        if not isinstance(self.page_ids, tuple) or any(type(p) is not int or p < 0 for p in self.page_ids):
            raise IllmError(ErrorCode.INVALID_ARGUMENT, "page_ids must be a tuple of nonnegative ints")
