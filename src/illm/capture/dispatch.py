"""Strict metadata-only dispatch; historical readers keep their own contracts."""

from __future__ import annotations

import json
import stat
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

from illm.domain.errors import ErrorCode, IllmError

if TYPE_CHECKING:
    from illm.capture.bundle import CaptureBundle
    from illm.capture.engine_r1 import EngineR1CaptureBundle
    from illm.capture.reference import ReferenceCaptureBundle
    from illm.capture.schedule import ScheduleCaptureBundle
    from illm.capture.streaming import StreamingCaptureBundle
    from illm.capture.policy_streaming import PolicyStreamingCaptureBundle

__all__ = [
    "capture_schema",
    "detect_capture_family",
    "open_any_capture",
    "open_capture",
    "open_streaming_capture",
]


def _plain(path: Path) -> None:
    for item in (path, *path.parents):
        try:
            info = item.lstat()
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "capture path is unreadable") from exc
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise IllmError(ErrorCode.CAPTURE_CORRUPT, "capture path cannot contain links or reparse points")


def _read_manifest_header(manifest_path: Path) -> dict[str, Any]:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise IllmError(ErrorCode.CAPTURE_CORRUPT, "duplicate capture manifest field")
            result[key] = value
        return result

    def nonfinite(value: str) -> NoReturn:
        raise IllmError(ErrorCode.CAPTURE_CORRUPT, "non-finite capture manifest value", {"value": value})

    try:
        header = json.loads(
            manifest_path.read_text(encoding="utf-8"),
            object_pairs_hook=unique,
            parse_constant=nonfinite,
        )
    except IllmError:
        raise
    except (ValueError, UnicodeError) as exc:
        raise IllmError(ErrorCode.CAPTURE_CORRUPT, "capture manifest is not valid JSON") from exc
    except OSError as exc:
        raise IllmError(ErrorCode.CAPTURE_INCOMPLETE, "capture manifest is unreadable") from exc
    if not isinstance(header, dict):
        raise IllmError(ErrorCode.CAPTURE_CORRUPT, "capture manifest must be a JSON object")
    return header


def capture_schema(path: Path) -> int:
    """Read only a strict discriminator, not a claim that the capture is valid."""
    requested = Path(path).absolute()
    manifest_path = requested / "capture-manifest.json"
    _plain(manifest_path)
    if not requested.is_dir() or not manifest_path.is_file():
        raise IllmError(ErrorCode.CAPTURE_INCOMPLETE, "capture manifest is missing or unreadable")

    header = _read_manifest_header(manifest_path)
    schema = header.get("schema_version")
    if type(schema) is not int or schema not in {0, 1, 2, 3}:
        raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "unsupported capture schema")
    return schema


def detect_capture_family(path: Path) -> str:
    """Detect capture bundle family without claiming full bundle validity."""
    requested = Path(path).absolute()
    _plain(requested)
    if not requested.is_dir():
        raise IllmError(ErrorCode.CAPTURE_INCOMPLETE, "capture path is missing or not a directory")

    v1_manifest = requested / "manifest.json"
    legacy_manifest = requested / "capture-manifest.json"
    _plain(v1_manifest)
    _plain(legacy_manifest)

    has_v1 = v1_manifest.exists()
    has_legacy = legacy_manifest.exists()
    if has_v1 and has_legacy:
        raise IllmError(
            ErrorCode.CAPTURE_CORRUPT,
            "capture directory contains both manifest.json and capture-manifest.json",
        )
    if has_v1:
        if not v1_manifest.is_file():
            raise IllmError(ErrorCode.CAPTURE_INCOMPLETE, "capture manifest.json is unreadable")
        header = _read_manifest_header(v1_manifest)
        bundle_ver = header.get("capture_bundle_version")
        if type(bundle_ver) is not int or bundle_ver != 1:
            raise IllmError(
                ErrorCode.UNSUPPORTED_SCHEMA,
                "unsupported capture_bundle_version",
                {"capture_bundle_version": bundle_ver},
            )
        return "engine_r1_v1"

    if has_legacy:
        if not legacy_manifest.is_file():
            raise IllmError(ErrorCode.CAPTURE_INCOMPLETE, "capture-manifest.json is unreadable")
        header = _read_manifest_header(legacy_manifest)
        if header.get("capture_kind") == "schedule_r0_v1":
            if header.get("schema_version") == 1:
                return "schedule_r0_v1"
            raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "unsupported schedule capture schema")
        schema = header.get("schema_version")
        if type(schema) is not int or schema not in {0, 1, 2, 3}:
            raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "unsupported capture schema")
        return {
            0: "toy_v0",
            1: "reference_v1",
            2: "streaming_v2",
            3: "policy_streaming_v3",
        }[schema]

    raise IllmError(ErrorCode.CAPTURE_INCOMPLETE, "capture manifest is missing or unreadable")


def open_streaming_capture(path: Path) -> StreamingCaptureBundle | PolicyStreamingCaptureBundle:
    """Fully verify one R0 stateful family, without broadening either reader."""
    schema = capture_schema(path)
    if schema == 2:
        from illm.capture.streaming import StreamingCaptureBundle
        return StreamingCaptureBundle.open(path)
    if schema == 3:
        from illm.capture.policy_streaming import PolicyStreamingCaptureBundle
        return PolicyStreamingCaptureBundle.open(path)
    raise IllmError(ErrorCode.UNSUPPORTED_SCHEMA, "request story requires a stateful capture", {"schema_version": schema})


def open_capture(path: Path) -> CaptureBundle | ReferenceCaptureBundle | StreamingCaptureBundle | PolicyStreamingCaptureBundle:
    """Fully verify a known family; a discriminator alone never grants replay."""
    schema = capture_schema(path)
    if schema == 0:
        from illm.capture.bundle import CaptureBundle
        return CaptureBundle.open(path)
    if schema == 1:
        from illm.capture.reference import ReferenceCaptureBundle
        return ReferenceCaptureBundle.open(path)
    return open_streaming_capture(path)


def open_any_capture(
    path: Path,
) -> (
    EngineR1CaptureBundle
    | ScheduleCaptureBundle
    | CaptureBundle
    | ReferenceCaptureBundle
    | StreamingCaptureBundle
    | PolicyStreamingCaptureBundle
):
    """Detect capture family and open via its dedicated strict verifier."""
    family = detect_capture_family(path)
    if family == "engine_r1_v1":
        from illm.capture.engine_r1 import EngineR1CaptureBundle
        return EngineR1CaptureBundle.open(path)
    if family == "schedule_r0_v1":
        from illm.capture.schedule import ScheduleCaptureBundle
        return ScheduleCaptureBundle.open(path)
    return open_capture(path)
