"""Launch the lightweight SmartCampus operator client."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "pipeline" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcampus.edge.operator import run_operator  # noqa: E402
from smartcampus.preview_ipc import default_ipc_dir  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the SmartCampus operator client")
    parser.add_argument("--ipc-dir", type=Path, default=default_ipc_dir())
    args = parser.parse_args()
    raise SystemExit(run_operator(ipc_dir=args.ipc_dir.expanduser().resolve()))


if __name__ == "__main__":
    main()
