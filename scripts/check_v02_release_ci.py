"""Compare a V0.2 release checkout with a specific GitHub Actions run attempt."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from check_v02_release_snapshot import PROJECT, check_snapshot

from illm.canonical import canonical_json_text
from illm.domain.errors import ErrorCode, IllmError
from illm.stateful_policy_release_ci import verify_policy_release_ci


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", required=True, help="Owner/name of the release repository")
    parser.add_argument("--commit", required=True, help="Full publication commit SHA checked out locally")
    parser.add_argument("--run-id", required=True, type=int)
    parser.add_argument("--run-attempt", required=True, type=int)
    for flag in ("manifest", "run-metadata", "jobs-metadata"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    for platform in ("windows", "linux"):
        parser.add_argument(f"--{platform}-artifact", required=True, type=Path, nargs=2,
                            metavar=("GITHUB_ARTIFACT_JSON", "RAW_ARTIFACT_ZIP"))
    args = parser.parse_args(argv)
    try:
        snapshot = check_snapshot(args.manifest, PROJECT, ci=True, event_sha=args.commit)
        result = verify_policy_release_ci(
            run_metadata=args.run_metadata, jobs_metadata=args.jobs_metadata,
            windows_artifact=(args.windows_artifact[0], args.windows_artifact[1]),
            linux_artifact=(args.linux_artifact[0], args.linux_artifact[1]),
            repository=args.repository, run_id=args.run_id, run_attempt=args.run_attempt, local_snapshot=snapshot,
        )
    except IllmError as exc:
        print(canonical_json_text(exc.to_dict()), file=sys.stderr)
        return exc.exit_code
    except (OSError, ValueError, TypeError, KeyError) as exc:
        failure = IllmError(ErrorCode.INVALID_ARGUMENT, "V0.2 CI evidence could not be verified", {"reason": str(exc)})
        print(canonical_json_text(failure.to_dict()), file=sys.stderr)
        return failure.exit_code
    print(canonical_json_text(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
