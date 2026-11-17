"""Launch one frozen Passage scientific score exactly once.

This wrapper owns the cross-experiment lock around the child process, verifies
the frozen helper binding before launch, and re-checks the result path after
the lock is acquired.  The second result check closes the common race where
two attached agents both observe a frozen experiment as ready before either
has written its result receipt.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
from typing import Any, Mapping, Sequence

from pipeline.passage.benchmark.freeze_guard import verify_freeze_helper
from pipeline.passage.training.resource_policy import exclusive_heavy_job


ROOT = Path(__file__).resolve().parents[3]


def _read_result(path: Path) -> Mapping[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"scientific result must be a JSON object: {path}")
    return payload


def run_scientific_command(
    *,
    root: Path,
    action: str,
    helper: Path,
    receipt: Path,
    result: Path,
    command: Sequence[str],
) -> dict[str, Any]:
    root = root.expanduser().resolve()
    helper = helper.expanduser().resolve()
    receipt = receipt.expanduser().resolve()
    result = result.expanduser().resolve()
    if not command:
        raise ValueError("scientific run requires a child command")
    if result.exists():
        raise FileExistsError(f"scientific result already exists: {result}")

    guard = verify_freeze_helper(receipt, helper, require_committed=True)
    if not guard["valid"]:
        raise RuntimeError(f"frozen helper binding is not valid: {json.dumps(guard, sort_keys=True)}")

    with exclusive_heavy_job(root, action=action):
        # Another launcher can finish between the initial status check and our
        # lock acquisition.  Never launch after that result becomes durable.
        if result.exists():
            raise FileExistsError(f"scientific result appeared before launch: {result}")

        env = dict(os.environ)
        # The parent wrapper already owns the global lock.  Existing helpers
        # that also use exclusive_heavy_job may nest safely inside this child.
        env["SMARTCAMPUS_PASSAGE_ALLOW_CONCURRENT"] = "1"
        completed = subprocess.run(list(command), cwd=root, env=env, check=False)
        if completed.returncode != 0:
            raise RuntimeError(f"scientific child command failed with exit {completed.returncode}")
        if not result.is_file():
            raise RuntimeError(f"scientific child exited successfully without result receipt: {result}")

        payload = _read_result(result)
        result_bindings = payload.get("bindings")
        frozen_helper = guard["expected_sha256"]
        if isinstance(result_bindings, Mapping) and result_bindings.get("helper_sha256") not in (None, frozen_helper):
            raise RuntimeError("result helper binding does not match the frozen helper")
        return {
            "kind": "passage_scientific_run",
            "action": action,
            "command": list(command),
            "result": str(result),
            "decision": payload.get("decision"),
            "helper_sha256": frozen_helper,
            "valid": True,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", required=True)
    parser.add_argument("--helper", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    payload = run_scientific_command(
        root=ROOT,
        action=str(args.action),
        helper=args.helper,
        receipt=args.receipt,
        result=args.result,
        command=command,
    )
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
