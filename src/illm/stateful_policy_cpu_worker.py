"""Execute a pinned CPU worker request in an isolated subprocess."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import os
from pathlib import Path
import sys

from illm.canonical import canonical_json_bytes
from illm.stateful_policy_cpu_worker_wire import CPU_WORKER_SCOPE, load_cpu_worker_request


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--request-sha256", required=True)
    parser.add_argument("--slot", required=True)
    args = parser.parse_args(argv)
    try:
        if (not sys.flags.isolated or not sys.dont_write_bytecode or os.environ.get("CUDA_VISIBLE_DEVICES") != ""
                or os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("TRANSFORMERS_OFFLINE") != "1"):
            raise ValueError("CPU worker requires an isolated, offline CPU launch")
        request = load_cpu_worker_request(args.request, expected_sha256=args.request_sha256, expected_slot_id=args.slot)
        from illm.stateful_policy_cpu_worker_execution import execute_cpu_worker

        execution: dict[str, object] = {}
        receipt = execute_cpu_worker(request, observe_execution=execution.update)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"CPU_WORKER_FAILED: {exc}", file=sys.stderr)
        return 2

    observation = {
        "schema_version": 2, "scope": CPU_WORKER_SCOPE, "slot_id": args.slot, "request_sha256": args.request_sha256,
        "worker_pid": os.getpid(), "parent_pid": os.getppid(), "worker_receipt": receipt, "execution": execution,
    }
    sys.stdout.buffer.write(canonical_json_bytes(observation) + b"\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
