from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import replace
import gzip
import hashlib
import io
from typing import BinaryIO, NoReturn

import pytest

from illm import release_transport_codec as codec
from illm.release_transport_codec import ByteIdentity, GzipEvidence, decode_gzip_parts, encode_gzip_parts


def _identity(data: bytes) -> ByteIdentity:
    return ByteIdentity(len(data), hashlib.sha256(data).hexdigest())


class _Parts:
    def __init__(self, parts: tuple[bytes, ...] = ()) -> None:
        self.parts = list(parts)
        self.active = False

    @contextmanager
    def write(self, index: int) -> Iterator[BinaryIO]:
        assert index == len(self.parts) and not self.active
        self.active = True
        try:
            with io.BytesIO() as part:
                yield part
                self.parts.append(part.getvalue())
        finally:
            self.active = False

    @contextmanager
    def read(self, index: int) -> Iterator[BinaryIO]:
        if index >= len(self.parts):
            raise FileNotFoundError(f"missing part {index}")
        with io.BytesIO(self.parts[index]) as part:
            yield part


def _encode(raw: bytes, part_limit: int) -> tuple[_Parts, GzipEvidence]:
    parts = _Parts()
    identity = encode_gzip_parts(io.BytesIO(raw), parts.write, part_limit=part_limit,
                                 raw_limit=len(raw), packed_limit=16_384)
    return parts, identity


def _repin(packed: bytes, raw: bytes, part_limit: int) -> tuple[_Parts, GzipEvidence]:
    parts = tuple(packed[offset:offset + part_limit] for offset in range(0, len(packed), part_limit))
    return _Parts(parts), GzipEvidence(_identity(raw), tuple(map(_identity, parts)))


@pytest.mark.parametrize("part_limit", [1, 20, 61])
@pytest.mark.parametrize("raw", [b"", hashlib.shake_256(b"mixed").digest(500) + b"a" * 2_000])
def test_canonical_gzip_and_round_trip(raw: bytes, part_limit: int) -> None:
    parts, identity = _encode(raw, part_limit)
    packed = b"".join(parts.parts)
    with io.BytesIO() as reference:
        with gzip.GzipFile(filename="", mode="wb", fileobj=reference, compresslevel=1, mtime=0) as member:
            member.write(raw)
        assert packed == reference.getvalue()
    assert packed[:10] == bytes.fromhex("1f8b08000000000004ff")
    assert identity == GzipEvidence(_identity(raw), tuple(map(_identity, parts.parts)))
    assert all(part.size == part_limit for part in identity.parts[:-1])
    assert 0 < identity.parts[-1].size <= part_limit
    with io.BytesIO() as output:
        decode_gzip_parts(parts.read, output, identity, part_limit=part_limit, raw_limit=len(raw),
                          packed_limit=len(packed))
        assert output.getvalue() == raw


def test_short_reads_and_bounded_decoded_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(codec, "_BLOCK", 47)

    class ShortReader(io.BytesIO):
        def read(self, size: int | None = -1, /) -> bytes:
            assert size is not None and 0 < size <= 47
            return super().read(min(size, 11))

    raw = hashlib.shake_256(b"short read").digest(500) + b"a" * 2_000
    parts = _Parts()
    evidence = encode_gzip_parts(ShortReader(raw), parts.write, part_limit=211, raw_limit=len(raw),
                                 packed_limit=1_024)

    @contextmanager
    def open_part(index: int) -> Iterator[BinaryIO]:
        with ShortReader(parts.parts[index]) as part:
            yield part

    output = io.BytesIO()
    write = codec._write

    def bounded_write(stream: BinaryIO, data: bytes | memoryview) -> None:
        assert stream is output and 0 < len(data) <= 47
        write(stream, data)

    monkeypatch.setattr(codec, "_write", bounded_write)
    decode_gzip_parts(open_part, output, evidence, part_limit=211, raw_limit=len(raw), packed_limit=1_024)
    assert output.getvalue() == raw


@pytest.mark.parametrize("data_error", ["missing", "short", "long", "wrong_sha"])
def test_part_identity_or_extent_mismatch(data_error: str) -> None:
    parts, identity = _encode(b"abcdefgh" * 2, 256)
    if data_error == "missing":
        parts.parts.clear()
        failure: type[Exception] = FileNotFoundError
        reason = "missing part"
    else:
        failure = ValueError
        if data_error == "short":
            parts.parts[0] = parts.parts[0][:-1]
            reason = "truncated gzip part"
        elif data_error == "long":
            parts.parts[0] += b"!"
            reason = "part exceeds declared size"
        else:
            identity = replace(identity, parts=(replace(identity.parts[0], sha256="0" * 64),))
            reason = "part SHA-256 differs"
    with pytest.raises(failure, match=reason):
        decode_gzip_parts(parts.read, io.BytesIO(), identity, part_limit=256, raw_limit=100, packed_limit=256)


@pytest.mark.parametrize(
    ("damage", "part_limit", "reason"),
    [
        ("header", 5, "unexpected gzip header"),
        ("crc", 64, "invalid gzip member"),
        ("truncated", 13, "truncated gzip member"),
        ("junk", 64, "trailing gzip bytes"),
        ("concatenate", 64, "trailing gzip bytes"),
        ("concatenate", 20, "trailing gzip bytes"),
    ],
)
def test_rejects_invalid_gzip_even_with_matching_part_pins(damage: str, part_limit: int, reason: str) -> None:
    parts, _ = _encode(b"", 64)
    packed, = parts.parts
    altered = {
        "header": packed[:9] + b"\x03" + packed[10:],
        "crc": packed[:-8] + b"\x01" + packed[-7:],
        "truncated": packed[:-1],
        "junk": packed + b"!",
        "concatenate": packed * 2,
    }[damage]
    mutated, evidence = _repin(altered, b"", part_limit)
    with pytest.raises(ValueError, match=reason):
        decode_gzip_parts(mutated.read, io.BytesIO(), evidence, part_limit=part_limit, raw_limit=0, packed_limit=100)


def test_rejects_overexpansion_before_excess_bytes_are_written(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(codec, "_BLOCK", 127)
    parts, evidence = _encode(b"a" * 200_000, 256)
    claimed = _identity(b"a" * 255)
    output = io.BytesIO()
    with pytest.raises(ValueError, match="decoded gzip bytes exceed declared extent"):
        decode_gzip_parts(parts.read, output, replace(evidence, decoded=claimed),
                          part_limit=256, raw_limit=1_000, packed_limit=16_384)
    assert 0 < len(output.getvalue()) <= claimed.size


@pytest.mark.parametrize("identity_error", ["wrong_sha", "wrong_size"])
def test_decoded_identity_must_match(identity_error: str) -> None:
    parts, evidence = _encode(b"sample", 64)
    decoded = replace(evidence.decoded, sha256="0" * 64) if identity_error == "wrong_sha" else _identity(b"samples")
    with pytest.raises(ValueError, match="decoded gzip identity differs"):
        decode_gzip_parts(parts.read, io.BytesIO(), replace(evidence, decoded=decoded),
                          part_limit=64, raw_limit=100, packed_limit=100)


@pytest.mark.parametrize(("part_limit", "raw_limit", "packed_limit"), [(True, 0, 100), (1, -1, 100), (1, 0, 0)])
def test_invalid_limits_reject_before_stream_io(part_limit: int, raw_limit: int, packed_limit: int) -> None:
    def never_open(index: int) -> NoReturn:
        pytest.fail(f"opened part {index}")

    with pytest.raises(ValueError, match="invalid gzip transport limits"):
        encode_gzip_parts(io.BytesIO(), never_open,
                          part_limit=part_limit, raw_limit=raw_limit, packed_limit=packed_limit)
    with pytest.raises(ValueError, match="invalid gzip transport limits"):
        decode_gzip_parts(_Parts().read, io.BytesIO(), GzipEvidence(_identity(b""), ()),
                          part_limit=part_limit, raw_limit=raw_limit, packed_limit=packed_limit)


def test_encode_enforces_raw_and_packed_limits() -> None:
    parts = _Parts()
    source = io.BytesIO(b"a" * 100)
    with pytest.raises(ValueError, match="gzip raw bytes exceed limit"):
        encode_gzip_parts(source, parts.write, part_limit=16, raw_limit=9, packed_limit=100)
    assert source.tell() == 10
    with pytest.raises(ValueError, match="gzip packed bytes exceed limit"):
        encode_gzip_parts(io.BytesIO(), parts.write, part_limit=16, raw_limit=0, packed_limit=19)
    assert sum(map(len, parts.parts)) <= 19


def test_decode_validates_pins_and_caps_before_opening_parts() -> None:
    _, evidence = _encode(b"abc", 8)
    cases = (
        (evidence, 2, 100, "raw bytes exceed limit"),
        (evidence, 3, 16, "packed bytes exceed limit"),
        (replace(evidence, decoded=replace(evidence.decoded, size=True)), 3, 100, "byte identity"),
        (replace(evidence, parts=(ByteIdentity(7, "0" * 64), *evidence.parts[1:])), 3, 100, "part size"),
    )
    for candidate, raw_limit, packed_limit, reason in cases:
        # The empty part store fails immediately if validation ever opens it.
        with pytest.raises(ValueError, match=reason):
            decode_gzip_parts(_Parts().read, io.BytesIO(), candidate,
                              part_limit=8, raw_limit=raw_limit, packed_limit=packed_limit)


def test_part_context_cannot_suppress_transport_failure() -> None:
    @contextmanager
    def swallow(index: int) -> Iterator[BinaryIO]:
        with io.BytesIO() as part, suppress(ValueError):
            yield part

    with pytest.raises(ValueError, match="writer suppressed"):
        encode_gzip_parts(io.BytesIO(b"a"), swallow, part_limit=64, raw_limit=0, packed_limit=100)
    _, evidence = _encode(b"a", 64)
    with pytest.raises(ValueError, match="reader suppressed"):
        decode_gzip_parts(swallow, io.BytesIO(), evidence, part_limit=64, raw_limit=1, packed_limit=100)
