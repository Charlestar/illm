"""Recompute source-matched CPU profile/rollback prerequisites without promoting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from _toolchain_common import bootstrap_digest, lock_digest, project_digest
from illm.domain.errors import IllmError
from illm.stateful_policy_cpu_preflight import verify_policy_cpu_prerequisites


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows-profile", type=Path, required=True)
    parser.add_argument("--linux-profile", type=Path, required=True)
    parser.add_argument("--rollback", type=Path, required=True)
    parser.add_argument("--include-release-artifacts", action="store_true",
                        help="Project capture and test references from the verified CPU inputs.")
    args = parser.parse_args(argv)
    project = Path(__file__).resolve().parents[1]
    try:
        report = verify_policy_cpu_prerequisites(
            windows_profile=args.windows_profile, linux_profile=args.linux_profile, rollback=args.rollback,
            expected_source_identity={"project_root_digest": project_digest(project),
                                      "bootstrap_digest": bootstrap_digest(project), "base_lock_digest": lock_digest(project)},
            include_release_artifacts=args.include_release_artifacts,
        )
        print(json.dumps(report, ensure_ascii=False, sort_keys=True, allow_nan=False))
        return 0
    except IllmError as exc:
        print(json.dumps(exc.to_dict(), sort_keys=True), file=sys.stderr)
        return exc.exit_code
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(json.dumps({"status": "fail", "exception_type": type(exc).__name__, "message": str(exc)},
                         ensure_ascii=False, sort_keys=True), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
