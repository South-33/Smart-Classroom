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
        "status", add_help=False,
        help="Show the active synthetic -> train -> real-failure reconstruction loop",
    )
    actions.add_parser(
        "reconstruct", add_help=False,
        help="Create a real-failure -> parameterized synthetic-family work item",
    )
    actions.add_parser(
        "curriculum", add_help=False,
        help="Inspect/generate the active synthetic curriculum manifest without training",
    )
    actions.add_parser(
        "train", add_help=False,
        help="Train/evaluate the current bbox+pose Passage model",
    )
    actions.add_parser(
        "train-scene-crossing", add_help=False,
        help="Train the continuous anonymous two-camera crossing candidate",
    )
    actions.add_parser(
        "train-cardinality", add_help=False,
        help="Train scene cardinality on exact production-shaped synthetic windows",
    )
    actions.add_parser(
        "evaluate-synthetic", add_help=False,
        help="Score an existing checkpoint on independent synthetic worlds/families",
    )
    actions.add_parser(
        "evaluate-runtime", add_help=False,
        help="Replay synthetic worlds through the actual production Passage runtime",
    )
    actions.add_parser(
        "evaluate-runtime-matrix", add_help=False,
        help="Compare multiple synthetic seeds with source-bound resumable runtime scoring",
    )
    actions.add_parser(
        "evidence", add_help=False,
        help="Summarize bounded installed-camera recording evidence",
    )
    actions.add_parser(
        "replay-installed", add_help=False,
        help="Replay hash-bound installed-camera video through the production person stack",
    )
    actions.add_parser(
        "evaluate-installed", add_help=False,
        help="Score saved installed-camera lifecycle traces with an explicit model checkpoint",
    )
    actions.add_parser(
        "benchmark-installed", add_help=False,
        help="Score one bounded explicit development/heldout installed-camera suite",
    )
    args, remaining = parser.parse_known_args(argv)
    if args.action == "status":
        from .development_status import main as status

        status(remaining)
    elif args.action == "reconstruct":
        from .failure_reconstruction import main as reconstruct

        reconstruct(remaining)
    elif args.action == "curriculum":
        from .curriculum import main as curriculum

        curriculum(remaining)
    elif args.action == "train":
        from .train import main as train

        train(remaining)
    elif args.action == "train-scene-crossing":
        from .scene_crossing import main as train_scene_crossing

        train_scene_crossing(remaining)
    elif args.action == "train-cardinality":
        from .cardinality import main as train_cardinality

        train_cardinality(remaining)
    elif args.action == "evaluate-synthetic":
        from .synthetic_evaluation import main as evaluate_synthetic

        evaluate_synthetic(remaining)
    elif args.action == "evaluate-runtime":
        from .synthetic_runtime_evaluation import main as evaluate_runtime

        evaluate_runtime(remaining)
    elif args.action == "evaluate-runtime-matrix":
        from .runtime_matrix import main as evaluate_runtime_matrix

        evaluate_runtime_matrix(remaining)
    elif args.action == "evidence":
        from .recording_evidence import main as evidence

        evidence(remaining)
    elif args.action == "replay-installed":
        from .installed_replay import main as replay_installed

        replay_installed(remaining)
    elif args.action == "evaluate-installed":
        from .installed_evaluation import main as evaluate_installed

        evaluate_installed(remaining)
    elif args.action == "benchmark-installed":
        from .installed_benchmark import main as benchmark_installed

        benchmark_installed(remaining)
    elif remaining:
        parser.error(f"unrecognized arguments: {' '.join(remaining)}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
