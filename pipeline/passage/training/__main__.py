"""One front door for Passage development and evaluation."""

from __future__ import annotations

import argparse
from importlib import import_module
import json
from pathlib import Path
import sys
from typing import Sequence

from pipeline.passage.training.resource_policy import (
    configure_development_environment,
    exclusive_heavy_job,
    lower_current_process_priority,
    print_resource_summary,
    with_default_dataset_workers,
    with_default_training_batch_size,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CURRENT_MANIFEST = _REPO_ROOT / "pipeline" / "passage" / "review" / "labels" / "passage_current_real_benchmark.json"

COMMANDS = {
    "status": (None, "Show the configured model and reviewed-real benchmark inventory"),
    "crowd-probe": ("benchmark.crowd_probe", "Check 15 fixed reviewed crowd and close-crossing controls"),
    "weak-source": ("benchmark.weak_source", "Replay synthetic second crossings against matched turnbacks"),
    "bench": ("benchmark.installed_benchmark", "Audit or score the canonical reviewed-real benchmark"),
    "render": ("training.rendered_observation", "Render one synthetic route through production perception"),
    "render-busy": ("training.rendered_busy_observation", "Render a source-bound busy world or observer-only window"),
    "train": ("training.scene_crossing", "Train and calibrate on synthetic data on the laptop"),
}

def _status() -> None:
    config = json.loads((_REPO_ROOT / "pipeline/runtime/config.json").read_text(encoding="utf-8-sig"))
    passage = config.get("passage") or {}
    model_path = str(passage.get("model_path") or "")
    resolved_model = _REPO_ROOT / "pipeline/runtime" / model_path
    manifest = json.loads(_CURRENT_MANIFEST.read_text(encoding="utf-8-sig")) if _CURRENT_MANIFEST.is_file() else {"sessions": []}
    sessions = manifest.get("sessions") or []
    aggregate = [row for row in sessions if row.get("aggregate_metrics", True)]
    print(json.dumps({
        "branch_contract": "main",
        "production": {
            "enabled": passage.get("enabled"),
            "model_path": passage.get("model_path"),
            "model_present": bool(model_path) and resolved_model.is_file(),
        },
        "real_benchmark": {
            "manifest": str(_CURRENT_MANIFEST.relative_to(_REPO_ROOT)),
            "session_count": len(sessions),
            "aggregate_session_count": len(aggregate),
        },
        "research_guide": "pipeline/passage/passage.md",
    }, indent=2))


def main(argv: Sequence[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="dev.ps1 validate passage",
        description="Passage model and benchmark tools. Start at pipeline/passage/passage.md.",
    )
    actions = parser.add_subparsers(dest="action")
    for name, (_, description) in COMMANDS.items():
        actions.add_parser(name, add_help=False, help=description)
    args, remaining = parser.parse_known_args(argv)
    if args.action is None:
        if remaining:
            parser.error(f"unrecognized arguments: {' '.join(remaining)}")
        parser.print_help()
        return

    if args.action == "status":
        if remaining and remaining != ["--help"]:
            parser.error("status takes no arguments")
        _status()
        return
    module_name, _ = COMMANDS[args.action]
    if module_name is None:
        raise RuntimeError(f"no dispatch target for {args.action}")
    if remaining in (["--help"], ["-h"]) or (args.action in {"bench", "crowd-probe"} and "--audit" in remaining):
        import_module(f"pipeline.passage.{module_name}").main(remaining)
        return
    configure_development_environment()
    lower_current_process_priority()
    print_resource_summary()
    if args.action == "train":
        remaining = with_default_dataset_workers(remaining)
        remaining = with_default_training_batch_size(
            remaining, root=_REPO_ROOT
        )
    with exclusive_heavy_job(_REPO_ROOT, action=args.action):
        import_module(f"pipeline.passage.{module_name}").main(remaining)


if __name__ == "__main__":
    main()
