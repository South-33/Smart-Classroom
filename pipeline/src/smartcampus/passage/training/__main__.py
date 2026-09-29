"""Passage development commands; no work starts without an explicit action."""

from __future__ import annotations

import argparse
from importlib import import_module
from typing import Sequence


# One catalog for help and lazy dispatch. Listing commands never imports models.
COMMANDS = {
    "status": ("development_status", "Show the goal, configured runtime and development loop"),
    "reconstruct": ("failure_reconstruction", "Turn a reviewed real failure into a synthetic family"),
    "curriculum": ("curriculum", "Inspect/generate synthetic world coverage without training"),
    "train": ("train", "Train/evaluate camera-local bbox+pose models"),
    "train-scene-crossing": ("scene_crossing", "Train continuous anonymous two-camera crossing inference"),
    "train-cardinality": ("cardinality", "Train cardinality on production-shaped synthetic windows"),
    "evaluate-synthetic": ("synthetic_evaluation", "Score a checkpoint on independent synthetic worlds"),
    "evaluate-runtime": ("synthetic_runtime_evaluation", "Replay synthetic worlds through the actual runtime"),
    "evaluate-runtime-matrix": ("runtime_matrix", "Compare seeds with source-bound resumable runtime scoring"),
    "evidence": ("recording_evidence", "Summarize bounded installed-camera recording evidence"),
    "replay-installed": ("installed_replay", "Replay recordings through the production person stack"),
    "evaluate-installed": ("installed_evaluation", "Score saved real lifecycle traces with an explicit checkpoint"),
    "benchmark-installed": ("installed_benchmark", "Compare one explicit installed-camera suite"),
}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="dev.ps1 validate passage",
        description="Passage development. Read docs/passage.md before training or changing the harness.",
    )
    actions = parser.add_subparsers(dest="action")
    for name, (_, description) in COMMANDS.items():
        actions.add_parser(name, add_help=False, help=description)
    args, remaining = parser.parse_known_args(argv)
    if args.action is not None:
        module_name, _ = COMMANDS[args.action]
        import_module(f".{module_name}", package=__package__).main(remaining)
    elif remaining:
        parser.error(f"unrecognized arguments: {' '.join(remaining)}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
