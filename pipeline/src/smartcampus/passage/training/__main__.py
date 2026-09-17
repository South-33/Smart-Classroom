"""Passage development commands; no work starts without an explicit action."""

from __future__ import annotations

import argparse
from typing import Sequence


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="dev.ps1 validate passage",
        description="Passage development. Read docs/passage.md before training or changing the harness.",
    )
    actions = parser.add_subparsers(dest="action")
    actions.add_parser(
        "train", add_help=False,
        help="Train/evaluate the small bbox+pose baseline (development evidence only)",
    )
    args, remaining = parser.parse_known_args(argv)
    if args.action == "train":
        from .train import main as train

        train(remaining)
    elif remaining:
        parser.error(f"unrecognized arguments: {' '.join(remaining)}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
