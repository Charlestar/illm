"""Stream verified V0.2 CPU release members into a local transport archive."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from illm.canonical import canonical_json_text, sha256_bytes, sha256_json
from illm.domain.errors import ErrorCode, IllmError
from illm.policy_cpu_numerical_contract import NumericalEvidenceError, strict_json
from illm.release_transport import PinnedTransportTree, TransportLimits, _roots, pack_pinned_transport
from illm.stateful_policy_cpu_preflight import _verify_policy_cpu_prerequisites
from illm.stateful_policy_gate_contract import REQUIRED_POLICY_CAPTURE_IDS
from illm.stateful_policy_release_documents import _read_bounded
from illm.stateful_policy_rollback import _portable_rollback_member_pins
from illm.stateful_qualification import stateful_source_identity
from illm.stateful_release import PRIMARY, _profile_root
from illm.streaming_learning import LEARNING_FILES


_REPORT_KIND = "illm-v02-policy-cpu-release-transport-v1"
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
    profile_roots: dict[str, str] = {}
    trees = []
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
    manifest_pin = pack_pinned_transport(trees, output, limits=limits)
    result = {
        "schema_version": 1, "report_kind": _REPORT_KIND, "scope": "cpu-release-components-only", "status": "pass",
        "source_identity": prerequisites["source_identity"], "transport_manifest_sha256": manifest_pin,
        "member_count": sum(len(tree.files) for tree in trees),
        "profile_roots": profile_roots, "capture_roots": capture_roots,
        "rollback_root": "rollback", "learning_root": "screenshots",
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
