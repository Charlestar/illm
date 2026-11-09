"""Bounded byte transport for one gzip member split into ordered parts."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, ExitStack
from dataclasses import dataclass
import hashlib
import re
import struct
from typing import BinaryIO
import zlib


_BLOCK = 1 << 20
# DEFLATE, no optional fields, zero mtime, level-1 hint, unknown OS.
_GZIP_HEADER = bytes.fromhex("1f8b08000000000004ff")


@dataclass(frozen=True, slots=True)
class ByteIdentity:
    size: int
    sha256: str


@dataclass(frozen=True, slots=True)
class GzipEvidence:
    decoded: ByteIdentity
    parts: tuple[ByteIdentity, ...]


def _validate_limits(part_limit: int, raw_limit: int, packed_limit: int) -> None:
    if (any(type(limit) is not int for limit in (part_limit, raw_limit, packed_limit))
            or part_limit <= 0 or raw_limit < 0 or packed_limit <= 0):
        raise ValueError("invalid gzip transport limits")


def _validate_identity(identity: ByteIdentity) -> None:
    if (type(identity) is not ByteIdentity or type(identity.size) is not int or identity.size < 0
            or type(identity.sha256) is not str or re.fullmatch(r"[0-9a-f]{64}", identity.sha256) is None):
        raise ValueError("invalid gzip transport byte identity")


def _read(stream: BinaryIO, size: int) -> bytes:
    chunk = stream.read(size)
    if type(chunk) is not bytes or len(chunk) > size:
        raise OSError("invalid bounded read from binary stream")
    return chunk


def _write(stream: BinaryIO, data: bytes | memoryview) -> None:
    if stream.write(data) != len(data):
        raise OSError("short write to binary stream")


def encode_gzip_parts(
    source: BinaryIO,
    open_part: Callable[[int], AbstractContextManager[BinaryIO]],
    *,
    part_limit: int,
    raw_limit: int,
    packed_limit: int,
) -> GzipEvidence:
    """Write one member into zero-based parts, all but the last full."""
    _validate_limits(part_limit, raw_limit, packed_limit)
    encoder = zlib.compressobj(level=1, wbits=-zlib.MAX_WBITS)
    raw_hash = hashlib.sha256()
    raw_size = crc = packed_size = part_size = 0
    part_hash = hashlib.sha256()
    parts: list[ByteIdentity] = []
    part: BinaryIO | None = None

    with ExitStack() as stack:
        def close_part() -> None:
            nonlocal part, part_size, part_hash
            stack.close()
            parts.append(ByteIdentity(part_size, part_hash.hexdigest()))
            part = None
            part_size = 0
            part_hash = hashlib.sha256()

        def emit(data: bytes) -> None:
            nonlocal part, part_size, packed_size
            packed_size += len(data)
            if packed_size > packed_limit:
                raise ValueError("gzip packed bytes exceed limit")
            view = memoryview(data)
            while view:
                if part is None:
                    part = stack.enter_context(open_part(len(parts)))
                extent = min(len(view), part_limit - part_size)
                chunk, view = view[:extent], view[extent:]
                _write(part, chunk)
                part_hash.update(chunk)
                part_size += extent
                if part_size == part_limit:
                    close_part()

        emit(_GZIP_HEADER)
        while raw := _read(source, min(_BLOCK, raw_limit - raw_size + 1)):
            raw_size += len(raw)
            if raw_size > raw_limit:
                raise ValueError("gzip raw bytes exceed limit")
            raw_hash.update(raw)
            crc = zlib.crc32(raw, crc)
            emit(encoder.compress(raw))
        emit(encoder.flush())
        emit(struct.pack("<II", crc, raw_size & 0xFFFF_FFFF))
        if part is not None:
            close_part()
        return GzipEvidence(ByteIdentity(raw_size, raw_hash.hexdigest()), tuple(parts))
    raise ValueError("gzip part writer suppressed a transport error")


def decode_gzip_parts(
    open_part: Callable[[int], AbstractContextManager[BinaryIO]],
    output: BinaryIO,
    expected: GzipEvidence,
    *,
    part_limit: int,
    raw_limit: int,
    packed_limit: int,
) -> None:
    """Verify ordered parts and decode to a caller-owned temporary output."""
    _validate_limits(part_limit, raw_limit, packed_limit)
    if type(expected) is not GzipEvidence or type(expected.parts) is not tuple or not expected.parts:
        raise ValueError("invalid gzip transport evidence")
    _validate_identity(expected.decoded)
    if expected.decoded.size > raw_limit:
        raise ValueError("declared gzip raw bytes exceed limit")
    packed_size = 0
    for index, identity in enumerate(expected.parts):
        _validate_identity(identity)
        if not 0 < identity.size <= part_limit or (index < len(expected.parts) - 1 and identity.size != part_limit):
            raise ValueError("invalid gzip part size")
        packed_size += identity.size
        if packed_size > packed_limit:
            raise ValueError("declared gzip packed bytes exceed limit")

    decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
    raw_hash = hashlib.sha256()
    raw_size = 0
    header = _GZIP_HEADER

    def consume(data: bytes) -> None:
        nonlocal raw_size, header
        if decoder.eof:
            raise ValueError("trailing gzip bytes")
        if header:
            prefix = data[:len(header)]
            if prefix != header[:len(prefix)]:
                raise ValueError("unexpected gzip header")
            header = header[len(prefix):]
        while True:
            remaining = expected.decoded.size - raw_size
            # A positive max_length bounds each call. Read one byte past the
            # expected extent to detect overflow without writing that byte.
            limit = min(_BLOCK, remaining + 1)
            try:
                raw = decoder.decompress(data, max_length=limit)
            except zlib.error as exc:
                raise ValueError("invalid gzip member") from exc
            if len(raw) > remaining:
                raise ValueError("decoded gzip bytes exceed declared extent")
            if decoder.unused_data:
                raise ValueError("trailing gzip bytes")
            if raw:
                _write(output, raw)
                raw_hash.update(raw)
                raw_size += len(raw)
            data = decoder.unconsumed_tail
            if decoder.eof or (not data and len(raw) < limit):
                break

    for index, identity in enumerate(expected.parts):
        part_hash = hashlib.sha256()
        remaining = identity.size
        verified = False
        with open_part(index) as part:
            while remaining:
                data = _read(part, min(_BLOCK, remaining))
                if not data:
                    raise ValueError("truncated gzip part")
                remaining -= len(data)
                part_hash.update(data)
                consume(data)
            if _read(part, 1):
                raise ValueError("gzip part exceeds declared size")
            if part_hash.hexdigest() != identity.sha256:
                raise ValueError("gzip part SHA-256 differs")
            verified = True
        if not verified:
            raise ValueError("gzip part reader suppressed a transport error")
    if not decoder.eof:
        raise ValueError("truncated gzip member")
    if ByteIdentity(raw_size, raw_hash.hexdigest()) != expected.decoded:
        raise ValueError("decoded gzip identity differs")
