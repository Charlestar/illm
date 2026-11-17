"""Pack and verify the CPU portion of the V0.2 release layout."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Mapping, Sequence
from hashlib import sha256
from itertools import islice
from pathlib import Path
from typing import Any

from illm.canonical import canonical_json_text, sha256_bytes, sha256_json
from illm.domain.errors import ErrorCode, IllmError
from illm.policy_cpu_numerical_contract import NumericalEvidenceError, strict_json
from illm.reference_qualification import _digest
from illm.release_transport import (
    PinnedTransportTree, TransportLimits, _plain, _read_file, _roots, _snapshot, _stat_identity, pack_pinned_transport,
)
from illm.stateful_policy_cpu_preflight import CPU_PROFILE_ORDER, _VerifiedProfile, _verify_policy_cpu_prerequisites
from illm.stateful_policy_gate_contract import REQUIRED_POLICY_CAPTURE_IDS
from illm.stateful_policy_release_documents import _read_bounded
from illm.stateful_policy_rollback import _portable_rollback_member_pins
from illm.stateful_qualification import stateful_source_identity
from illm.stateful_release import PRIMARY, _profile_root
from illm.streaming_learning import LEARNING_FILES


_REPORT_KIND = "illm-v02-policy-cpu-release-transport-v1"
_VERIFY_KIND = "illm-v02-policy-cpu-release-components-readback-v1"
_SEAL_BYTE_LIMIT = 4 * 1024**2
_CAPTURE_FILES = frozenset({"capture-manifest.json", "checksums.json", "events.jsonl"})


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise NumericalEvidenceError("CPU release transport: " + message)


def _profile_member_pins(
    root: Path, profile: Mapping[str, Any], index: Mapping[str, Any],
) -> dict[str, str]:
    # The verifier already re-derived every evidence pin. Rebind the four
    # enclosing seal files to the exact metadata it returned.
    files: dict[str, str] = dict(index["files"])
    for name, expected in (("profile-result.json", profile), ("evidence-index.json", index)):
        raw = _read_bounded(root / name, _SEAL_BYTE_LIMIT, label="CPU profile seal")
        _require(sha256_json(strict_json(raw, label=name)) == sha256_json(expected),
                 f"{name} changed after profile verification")
        files[name] = sha256_bytes(raw)
    complete = _read_bounded(root / "COMPLETE", 65, label="CPU profile seal")
    _require(complete == (profile["profile_digest"] + "\n").encode("ascii"), "profile COMPLETE changed after verification")
    files["COMPLETE"] = sha256_bytes(complete)
    sums = _read_bounded(root / "SHA256SUMS.json", _SEAL_BYTE_LIMIT, label="CPU profile seal")
    _require(strict_json(sums, label="SHA256SUMS.json") == files, "profile checksum table changed after verification")
    files["SHA256SUMS.json"] = sha256_bytes(sums)
    return files


def _subtree(
    root: Path, files: Mapping[str, str], source: str, destination: str, names: frozenset[str],
) -> PinnedTransportTree:
    prefix = source + "/"
    members = {path.removeprefix(prefix): digest for path, digest in files.items() if path.startswith(prefix)}
    _require(members.keys() == names, f"verified {source} member list differs")
    return PinnedTransportTree(root / source, destination, members)


def _release_layout(
    profiles: Mapping[str, _VerifiedProfile], rollback_root: Path, rollback_report: Mapping[str, Any],
) -> tuple[dict[str, Any], list[PinnedTransportTree]]:
    profile_roots: dict[str, str] = {}
    trees: list[PinnedTransportTree] = []
    for profile_id, (root, profile, index) in sorted(profiles.items()):
        prefix = _profile_root(Path(), profile).as_posix()
        profile_roots[profile_id] = prefix
        trees.append(PinnedTransportTree(root, prefix, _profile_member_pins(root, profile, index)))
    trees.append(PinnedTransportTree(rollback_root, "rollback", _portable_rollback_member_pins(rollback_root, rollback_report)))

    primary_root, _, primary_index = profiles[PRIMARY]
    primary_files = primary_index["files"]
    capture_roots = {name: f"capture/{name}" for name in (*REQUIRED_POLICY_CAPTURE_IDS, "incomplete-exporter")}
    for name in REQUIRED_POLICY_CAPTURE_IDS:
        trees.append(_subtree(primary_root, primary_files, f"exercise/captures/{name}", capture_roots[name],
                              _CAPTURE_FILES | {"COMPLETE"}))
    trees.append(_subtree(primary_root, primary_files, "exercise/captures/required-write-failure",
                          capture_roots["incomplete-exporter"], _CAPTURE_FILES | {"INCOMPLETE"}))
    trees.append(_subtree(primary_root, primary_files, "learning", "screenshots", LEARNING_FILES))
    return {
        "member_count": sum(len(tree.files) for tree in trees),
        "profile_roots": profile_roots, "capture_roots": capture_roots,
        "rollback_root": "rollback", "learning_root": "screenshots",
    }, trees


def _require_directories(root: Path, names: set[str]) -> None:
    directory = _plain(root)
    _require(directory.is_dir(), f"expanded CPU directory is missing: {root.name}")
    entries = tuple(islice(directory.iterdir(), len(names) + 1))
    _require({entry.name for entry in entries} == names and all(_plain(entry).is_dir() for entry in entries),
             f"expanded CPU directory inventory differs: {root.name}")


def _expanded_profile_root(profiles: Path, profile_id: str) -> Path:
    _require_directories(profiles / profile_id, {"evidence"})
    evidence = profiles / profile_id / "evidence"
    entries = tuple(islice(evidence.iterdir(), 2))
    _require(len(entries) == 1 and _digest(entries[0].name) and _plain(entries[0]).is_dir(),
             f"expanded profile evidence directory is invalid for {profile_id}")
    root = entries[0]
    raw = _read_bounded(root / "profile-result.json", _SEAL_BYTE_LIMIT, label="expanded CPU profile header")
    profile = strict_json(raw, label="expanded CPU profile header")
    _require(isinstance(profile, dict) and profile.get("profile_id") == profile_id
             and profile.get("evidence_digest") == root.name, "profile evidence directory differs from its digest or role")
    return root


def _cpu_release_component_roots(root: Path) -> tuple[Path, Path, Path]:
    """Locate the three canonical role paths before reading expensive evidence."""
    root = _plain(root)
    _require_directories(root, {"qualification", "rollback", "capture", "screenshots"})
    _require_directories(root / "qualification", {"profiles"})
    profiles = root / "qualification/profiles"
    _require_directories(profiles, set(CPU_PROFILE_ORDER))
    windows_id, linux_id = CPU_PROFILE_ORDER
    rollback = root / "rollback"
    _require(not _plain(rollback / "local-only").exists(), "expanded CPU rollback inventory contains local-only")
    return _expanded_profile_root(profiles, windows_id), _expanded_profile_root(profiles, linux_id), rollback


def _verify_cpu_tree_members(
    root: Path, roots: tuple[Path, Path, Path], before: Mapping[str, os.stat_result],
    *, expected_source_identity: Mapping[str, str],
) -> tuple[dict[str, Any], dict[str, str]]:
    """Derive the CPU member pins and verify their release-facing copies."""
    windows_profile, linux_profile, rollback = roots
    prerequisites, profiles, (rollback_root, rollback_report) = _verify_policy_cpu_prerequisites(
        windows_profile=windows_profile, linux_profile=linux_profile, rollback=rollback,
        expected_source_identity=expected_source_identity, include_release_artifacts=True,
    )
    layout, trees = _release_layout(profiles, rollback_root, rollback_report)
    pins = {f"{tree.prefix}/{name}": pin for tree in trees for name, pin in tree.files.items()}
    prefixes = ("capture/", "screenshots/", "rollback/", *(f"qualification/profiles/{role}/" for role in CPU_PROFILE_ORDER))
    _require(pins.keys() == {name for name in before if name.startswith(prefixes)}, "expanded CPU member inventory differs")
    for tree in trees:
        if tree.prefix.startswith("capture/") or tree.prefix == "screenshots":
            for name, pin in tree.files.items():
                path = f"{tree.prefix}/{name}"
                digest = sha256()
                with _read_file(root / path, before[path]) as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(block)
                _require(digest.hexdigest() == pin, f"expanded CPU alias bytes differ: {path}")

    result = {
        "schema_version": 1, "report_kind": _VERIFY_KIND, "scope": "cpu-release-components-only", "status": "pass",
        "source_identity": prerequisites["source_identity"], **layout,
        "cpu_prerequisites": prerequisites,
        "release_candidate_created": False, "gpu_qualification_granted": False, "global_qualification_granted": False,
    }
    return {**result, "verification_digest": sha256_json(result)}, pins


def verify_policy_cpu_release_components(
    root: Path, *, expected_source_identity: Mapping[str, str],
) -> dict[str, Any]:
    """Re-derive CPU facts and verify all staged copies against their source bytes."""
    root = _plain(root)
    roots = _cpu_release_component_roots(root)
    before = _snapshot(root, sys.maxsize)
    result, pins = _verify_cpu_tree_members(root, roots, before, expected_source_identity=expected_source_identity)
    _require(before.keys() == pins.keys(), "expanded CPU member inventory differs")
    after = _snapshot(root, sys.maxsize)
    _require(before.keys() == after.keys() and all(
        _stat_identity(info) == _stat_identity(after[name]) for name, info in before.items()
    ), "expanded CPU members changed during verification")
    return result


def pack_policy_cpu_release_components(
    *, windows_profile: Path, linux_profile: Path, rollback: Path, output: Path,
    expected_source_identity: Mapping[str, str], limits: TransportLimits,
) -> dict[str, Any]:
    """Package the CPU portion with its release layout and untouched nested seals."""
    for root in (windows_profile, linux_profile, rollback):
        _roots(root, output)
    prerequisites, profiles, (rollback_root, rollback_report) = _verify_policy_cpu_prerequisites(
        windows_profile=windows_profile, linux_profile=linux_profile, rollback=rollback,
        expected_source_identity=expected_source_identity, include_release_artifacts=True,
    )
    layout, trees = _release_layout(profiles, rollback_root, rollback_report)
    manifest_pin = pack_pinned_transport(trees, output, limits=limits)
    result = {
        "schema_version": 1, "report_kind": _REPORT_KIND, "scope": "cpu-release-components-only", "status": "pass",
        "source_identity": prerequisites["source_identity"], "transport_manifest_sha256": manifest_pin, **layout,
        "cpu_prerequisites_report_digest": prerequisites["report_digest"],
        "release_artifacts": prerequisites["release_artifacts"],
        "release_candidate_created": False, "gpu_qualification_granted": False, "global_qualification_granted": False,
    }
    return {**result, "report_digest": sha256_json(result)}


def main(argv: Sequence[str] | None = None, *, default_source_root: Path | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=default_source_root, required=default_source_root is None)
    for name in ("windows-profile", "linux-profile", "rollback", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--max-expanded-bytes", type=int, required=True)
    parser.add_argument("--max-packed-bytes", type=int, required=True)
    args = parser.parse_args(argv)
    try:
        report = pack_policy_cpu_release_components(
            windows_profile=args.windows_profile, linux_profile=args.linux_profile, rollback=args.rollback,
            output=args.output, expected_source_identity=stateful_source_identity(args.source_root),
            limits=TransportLimits(args.max_expanded_bytes, args.max_packed_bytes),
        )
    except IllmError as exc:
        print(canonical_json_text(exc.to_dict()), file=sys.stderr)
        return exc.exit_code
    except (OSError, ValueError, TypeError, KeyError) as exc:
        error = IllmError(ErrorCode.INVALID_ARGUMENT, "CPU release transport failed", {"reason": str(exc)})
        print(canonical_json_text(error.to_dict()), file=sys.stderr)
        return error.exit_code
    print(canonical_json_text(report))
    return 0
