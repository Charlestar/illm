"""Pack or restore an ordinary evidence tree using local, digest-pinned parts."""

from __future__ import annotations

import argparse
import json
import os
import re
import stat
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO, NoReturn, cast

from illm.canonical import canonical_json_bytes
from illm.domain.errors import ErrorCode, IllmError
from illm.policy_cpu_numerical_contract import plain_path, strict_json
from illm.reference_qualification import _fs, _relative
from illm.release_transport_codec import ByteIdentity, GzipEvidence, decode_gzip_parts, encode_gzip_parts


_KIND = "illm-split-gzip-transport-v1"
_MAX_PART_BYTES = 64 * 1024**2
_MAX_MANIFEST_BYTES = 4 * 1024**2
_MAX_FILES = 4096
_MAX_TREE_ENTRIES = 16384
_MAX_PARTS = 16384
_INCOMPLETE = "INCOMPLETE"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_COMPONENT = re.compile(r"[A-Za-z0-9._-]{1,255}")


def _fail(message: str) -> NoReturn:
    raise IllmError(ErrorCode.INVALID_ARGUMENT, message)


@dataclass(frozen=True, slots=True)
class TransportLimits:
    """Local bounds supplied independently of an untrusted manifest."""

    max_expanded_bytes: int
    max_packed_bytes: int
    part_bytes: int = _MAX_PART_BYTES

    def __post_init__(self) -> None:
        if (type(self.max_expanded_bytes) is not int or self.max_expanded_bytes < 0
                or type(self.max_packed_bytes) is not int or self.max_packed_bytes < 1
                or type(self.part_bytes) is not int or not 1 <= self.part_bytes <= _MAX_PART_BYTES):
            _fail("transport byte limits must be bounded integers")


@dataclass(frozen=True, slots=True)
class PinnedTransportTree:
    """Verified source-relative byte pins placed under one portable prefix."""

    source: Path
    prefix: str
    files: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class _PackInput:
    path: Path
    info: os.stat_result
    sha256: str | None = None


@dataclass(frozen=True, slots=True)
class _Member:
    path: str
    evidence: GzipEvidence


def _member_path(value: object) -> str:
    name = _relative(value)
    components = name.split("/")
    if (len(name) > 1024 or len(components) > 64 or components[0].upper() == _INCOMPLETE
            or any(not _COMPONENT.fullmatch(part) or part.split(".")[0].upper() in {"COM0", "LPT0"}
                   for part in components)):
        _fail("transport member path is not portable")
    return name


def _check_names(names: Sequence[str]) -> None:
    aliases: dict[str, str] = {}
    directories: set[str] = set()
    files = set(names)
    if len(files) != len(names):
        _fail("transport member paths are duplicated")
    for name in names:
        pieces = name.split("/")
        for depth in range(1, len(pieces) + 1):
            prefix = "/".join(pieces[:depth])
            if aliases.setdefault(prefix.lower(), prefix) != prefix:
                _fail("transport member paths have case aliases")
            if depth < len(pieces):
                directories.add(prefix)
                if len(directories) + len(files) > _MAX_TREE_ENTRIES:
                    _fail("transport tree exceeds its entry limit")
    if files & directories:
        _fail("transport member is both a file and a directory")


def _plain(path: Path) -> Path:
    return plain_path(_fs(Path(os.path.abspath(path))))


def _regular(path: Path) -> os.stat_result:
    info = _plain(path).lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        _fail("transport input must be an ordinary unaliased file")
    return info


def _stat_identity(info: os.stat_result) -> tuple[int, ...]:
    # Windows ctime is creation time and may differ between path and handle
    # metadata. File type, identity, length and last write time are comparable.
    changed_ns = info.st_ctime_ns if os.name != "nt" else 0
    return info.st_dev, info.st_ino, stat.S_IFMT(info.st_mode), info.st_size, info.st_mtime_ns, changed_ns


@contextmanager
def _read_file(path: Path, expected: os.stat_result | None = None) -> Iterator[BinaryIO]:
    path = _plain(path)
    identity = _stat_identity(expected if expected is not None else _regular(path))
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        opened = os.fstat(stream.fileno())
        if _stat_identity(opened) != identity or opened.st_nlink != 1:
            _fail("transport input changed before read")
        yield cast(BinaryIO, stream)
        if _stat_identity(os.fstat(stream.fileno())) != identity or _stat_identity(_regular(path)) != identity:
            _fail("transport input changed during read")


def _snapshot(root: Path, raw_limit: int, *, restoring: bool = False) -> dict[str, os.stat_result]:
    files: dict[str, os.stat_result] = {}
    pending = [(root, "")]
    entries = size = 0
    while pending:
        directory, prefix = pending.pop()
        nonempty = False
        with os.scandir(_plain(directory)) as children:
            for child in children:
                path = Path(child.path)
                if restoring and not prefix and child.name == _INCOMPLETE:
                    _regular(path)
                    continue
                entries += 1
                if entries > _MAX_TREE_ENTRIES:
                    _fail("transport tree exceeds its entry limit")
                nonempty = True
                name = _member_path(prefix + child.name)
                # Windows DirEntry.stat omits inode, device and link count.
                info = path.lstat()
                if getattr(info, "st_file_attributes", 0) & 0x400 or stat.S_ISLNK(info.st_mode):
                    _fail("transport tree contains a link")
                if stat.S_ISDIR(info.st_mode):
                    pending.append((path, name + "/"))
                elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                    files[name] = info
                    size += info.st_size
                    if len(files) > _MAX_FILES or size > raw_limit:
                        _fail("transport tree exceeds its file or expanded-byte limit")
                else:
                    _fail("transport tree contains an aliased or nonregular file")
        if not nonempty:
            _fail("transport tree contains an empty directory")
    _check_names(tuple(files))
    return files


def _roots(source: Path, destination: Path) -> tuple[Path, Path]:
    source, destination = _plain(source), _plain(destination)
    if not source.is_dir() or not destination.parent.is_dir():
        _fail("transport source and destination parent must be ordinary directories")
    if destination.is_relative_to(source) or source.is_relative_to(destination) or destination.exists():
        _fail("transport destination must be fresh and disjoint from the source")
    _check_output_parent(source, destination.parent)
    return source, destination


def _check_output_parent(source: Path, parent: Path) -> None:
    source_info = source.stat()
    if any(os.path.samestat(source_info, directory.stat()) for directory in (parent, *parent.parents)):
        _fail("transport destination aliases the source directory tree")


def _begin(destination: Path) -> tuple[Path, os.stat_result]:
    destination.mkdir(mode=0o700)
    marker = destination / _INCOMPLETE
    with marker.open("xb") as stream:
        return marker, os.fstat(stream.fileno())


def _finish(marker: Path, identity: os.stat_result) -> None:
    if not os.path.samestat(identity, _regular(marker)):
        _fail("transport output marker was replaced")
    _plain(marker).unlink()


def _part_name(file_index: int, part_index: int) -> str:
    return f"{file_index:04x}-{part_index:04x}.part"


def _pack_inputs(
    inputs: Mapping[str, _PackInput], destination: Path, limits: TransportLimits,
    *, verify_after: Callable[[], None] | None = None,
) -> str:
    marker, marker_identity = _begin(destination)
    parts = destination / "parts"
    parts.mkdir()
    members: list[dict[str, object]] = []
    packed = part_count = 0
    for file_index, (name, member) in enumerate(sorted(inputs.items())):
        def open_part(index: int) -> BinaryIO:
            nonlocal part_count
            part_count += 1
            if part_count > _MAX_PARTS:
                _fail("transport exceeds its part count limit")
            return cast(BinaryIO, _plain(parts / _part_name(file_index, index)).open("xb"))

        with _read_file(member.path, member.info) as stream:
            evidence = encode_gzip_parts(stream, open_part, part_limit=limits.part_bytes,
                                         raw_limit=member.info.st_size, packed_limit=limits.max_packed_bytes - packed)
        if evidence.decoded.size != member.info.st_size:
            _fail("transport input length changed during packing")
        if member.sha256 is not None and evidence.decoded.sha256 != member.sha256:
            _fail(f"transport input bytes differ from the supplied pin: {name}")
        packed += sum(part.size for part in evidence.parts)
        members.append({"path": name, "decoded": asdict(evidence.decoded),
                        "parts": [asdict(part) for part in evidence.parts]})

    if verify_after is not None:
        verify_after()
    payload = canonical_json_bytes({"schema_version": 1, "kind": _KIND, "part_bytes": limits.part_bytes,
                                    "files": members}) + b"\n"
    if len(payload) > _MAX_MANIFEST_BYTES:
        _fail("transport manifest exceeds its byte limit")
    with (destination / "manifest.json").open("xb") as stream:
        stream.write(payload)
    _finish(marker, marker_identity)
    return sha256(payload).hexdigest()


def pack_transport(source: Path, destination: Path, *, limits: TransportLimits) -> str:
    """Write under a trusted parent and return the SHA-256 of the manifest bytes."""
    source, destination = _roots(source, destination)
    before = _snapshot(source, limits.max_expanded_bytes)

    def verify_after() -> None:
        after = _snapshot(source, limits.max_expanded_bytes)
        if before.keys() != after.keys() or any(
            _stat_identity(info) != _stat_identity(after[name]) for name, info in before.items()
        ):
            _fail("transport source tree changed during packing")

    inputs = {name: _PackInput(source / name, info) for name, info in before.items()}
    return _pack_inputs(inputs, destination, limits, verify_after=verify_after)


def pack_pinned_transport(
    trees: Sequence[PinnedTransportTree], destination: Path, *, limits: TransportLimits,
) -> str:
    """Pack only pinned files from verified trees, with no intermediate copy."""
    if not 1 <= len(trees) <= _MAX_FILES:
        _fail("transport requires a bounded set of pinned trees")
    inputs: dict[str, _PackInput] = {}
    expanded = 0
    for tree in trees:
        source, destination = _roots(tree.source, destination)
        if not isinstance(tree.files, Mapping) or not 1 <= len(tree.files) <= _MAX_FILES - len(inputs):
            _fail("transport pinned tree exceeds its file limit or is empty")
        prefix = "" if tree.prefix == "" else _member_path(tree.prefix) + "/"
        for relative, pin in tree.files.items():
            relative = _relative(relative)
            name = _member_path(prefix + relative)
            if name in inputs:
                _fail("transport member paths are duplicated")
            if not isinstance(pin, str) or not _SHA256.fullmatch(pin):
                _fail("transport pinned tree requires lowercase SHA-256 file pins")
            path = source / relative
            info = _regular(path)
            expanded += info.st_size
            if expanded > limits.max_expanded_bytes:
                _fail("transport pinned trees exceed the expanded-byte limit")
            inputs[name] = _PackInput(path, info, pin)
    _check_names(tuple(inputs))
    return _pack_inputs(inputs, destination, limits)


def _identity(value: object, *, minimum: int, maximum: int) -> ByteIdentity:
    if not isinstance(value, dict) or set(value) != {"size", "sha256"}:
        _fail("transport byte identity has unexpected fields")
    size, digest = value["size"], value["sha256"]
    if type(size) is not int or not minimum <= size <= maximum or not isinstance(digest, str) or not _SHA256.fullmatch(digest):
        _fail("transport byte identity is invalid")
    return ByteIdentity(size, digest)


def _manifest(path: Path, expected: str, limits: TransportLimits) -> tuple[int, tuple[_Member, ...]]:
    if not isinstance(expected, str) or not _SHA256.fullmatch(expected):
        _fail("transport requires an independently pinned lowercase manifest SHA-256")
    with _read_file(path) as stream:
        raw = stream.read(_MAX_MANIFEST_BYTES + 1)
    if len(raw) > _MAX_MANIFEST_BYTES or sha256(raw).hexdigest() != expected:
        _fail("transport manifest exceeds its bound or differs from its pinned bytes")
    try:
        value = strict_json(raw, label="transport manifest")
    except ValueError as exc:
        raise IllmError(ErrorCode.INVALID_ARGUMENT, str(exc)) from exc
    if (not isinstance(value, dict) or set(value) != {"schema_version", "kind", "part_bytes", "files"}
            or type(value["schema_version"]) is not int or value["schema_version"] != 1 or value["kind"] != _KIND):
        _fail("transport manifest has unsupported fields or identity")
    part_bytes, records = value["part_bytes"], value["files"]
    if type(part_bytes) is not int or not 1 <= part_bytes <= limits.part_bytes:
        _fail("transport declared part size exceeds its independent limit")
    if not isinstance(records, list) or not 1 <= len(records) <= _MAX_FILES:
        _fail("transport manifest has an invalid file count")

    expanded = packed = part_count = 0
    members: list[_Member] = []
    for record in records:
        if not isinstance(record, dict) or set(record) != {"path", "decoded", "parts"}:
            _fail("transport member has unexpected fields")
        name = _member_path(record["path"])
        decoded = _identity(record["decoded"], minimum=0, maximum=limits.max_expanded_bytes - expanded)
        expanded += decoded.size
        parts = record["parts"]
        if not isinstance(parts, list) or not 1 <= len(parts) <= _MAX_PARTS - part_count:
            _fail("transport manifest has an invalid part count")
        part_count += len(parts)
        identities = tuple(_identity(part, minimum=1, maximum=part_bytes) for part in parts)
        if any(part.size != part_bytes for part in identities[:-1]):
            _fail("transport contains a short nonfinal part")
        packed += sum(part.size for part in identities)
        if packed > limits.max_packed_bytes:
            _fail("transport exceeds its packed-byte limit")
        members.append(_Member(name, GzipEvidence(decoded, identities)))
    names = [item.path for item in members]
    if names != sorted(names):
        _fail("transport members must be sorted by canonical path")
    _check_names(names)
    return part_bytes, tuple(members)


def _check_parts(root: Path, members: Sequence[_Member]) -> None:
    with os.scandir(_plain(root)) as children:
        names = {child.name for _, child in zip(range(3), children)}
    if names != {"manifest.json", "parts"} or not _plain(root / "parts").is_dir():
        _fail("transport root has unexpected or missing entries")
    expected = {_part_name(file, index): part.size for file, member in enumerate(members)
                for index, part in enumerate(member.evidence.parts)}
    with os.scandir(root / "parts") as children:
        for child in children:
            size = expected.pop(child.name, None)
            if size is None or _regular(Path(child.path)).st_size != size:
                _fail("transport part inventory or size differs")
    if expected:
        _fail("transport is missing a pinned part")


def restore_transport(source: Path, destination: Path, *, manifest_sha256: str, limits: TransportLimits) -> None:
    """Restore under a trusted parent. A partial output has an INCOMPLETE marker."""
    source, destination = _roots(source, destination)
    part_bytes, members = _manifest(source / "manifest.json", manifest_sha256, limits)
    _check_parts(source, members)
    marker, marker_identity = _begin(destination)
    written: dict[str, tuple[int, ...]] = {}
    for file_index, member in enumerate(members):
        target = _plain(destination / member.path)
        target.parent.mkdir(parents=True, exist_ok=True)
        evidence = member.evidence
        with _plain(target).open("xb") as stream:
            created = os.fstat(stream.fileno())
            decode_gzip_parts(lambda index: _read_file(source / "parts" / _part_name(file_index, index)),
                              cast(BinaryIO, stream), evidence, part_limit=part_bytes, raw_limit=evidence.decoded.size,
                              packed_limit=sum(part.size for part in evidence.parts))
        finished = _regular(target)
        if not os.path.samestat(created, finished) or finished.st_size != evidence.decoded.size:
            _fail("restored transport member changed during write")
        written[member.path] = _stat_identity(finished)
    restored = _snapshot(destination, limits.max_expanded_bytes, restoring=True)
    if {name: _stat_identity(info) for name, info in restored.items()} != written:
        _fail("restored transport inventory differs")
    _check_parts(source, members)
    _finish(marker, marker_identity)


@contextmanager
def materialized_transport(
    source: Path, *, manifest_sha256: str, limits: TransportLimits, scratch_parent: Path,
) -> Iterator[Path]:
    """Yield a verified local restoration and clean only the owned temporary tree."""
    source, scratch_parent = _plain(source), _plain(scratch_parent)
    if not source.is_dir() or not scratch_parent.is_dir():
        _fail("transport and scratch parent must be ordinary directories")
    _check_output_parent(source, scratch_parent)
    with TemporaryDirectory(prefix="illm-release-verify-", dir=scratch_parent) as scratch:
        restored = Path(scratch) / "restored"
        restore_transport(source, restored, manifest_sha256=manifest_sha256, limits=limits)
        yield restored


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for action in ("pack", "restore"):
        command = commands.add_parser(action)
        command.add_argument("source", type=Path)
        command.add_argument("destination", type=Path)
        command.add_argument("--max-expanded-bytes", type=int, required=True)
        command.add_argument("--max-packed-bytes", type=int, required=True)
        command.add_argument("--part-bytes", type=int, default=_MAX_PART_BYTES)
        if action == "restore":
            command.add_argument("--manifest-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        limits = TransportLimits(args.max_expanded_bytes, args.max_packed_bytes, args.part_bytes)
        if args.command == "pack":
            digest = pack_transport(args.source, args.destination, limits=limits)
        else:
            digest = args.manifest_sha256
            restore_transport(args.source, args.destination, manifest_sha256=digest, limits=limits)
    except (OSError, ValueError) as exc:
        error = IllmError(ErrorCode.INVALID_ARGUMENT, "local transport failed", {"reason": str(exc)})
    except IllmError as exc:
        error = exc
    else:
        print(json.dumps({"scope": "local-transport-only", "status": "pass", "manifest_sha256": digest}, sort_keys=True))
        return 0
    print(json.dumps(error.to_dict(), sort_keys=True), file=sys.stderr)
    return error.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
