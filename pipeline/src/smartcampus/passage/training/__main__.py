"""One front door for Passage development and evaluation."""

from __future__ import annotations

import argparse
from importlib import import_module
import json
from pathlib import Path
import subprocess
import sys
from typing import Sequence

from .resource_policy import (
    configure_development_environment,
    exclusive_heavy_job,
    lower_current_process_priority,
    print_resource_summary,
    with_default_dataset_workers,
)

_REPO_ROOT = Path(__file__).resolve().parents[5]
_VIDEO_HARNESS = _REPO_ROOT / "pipeline" / "validation" / "video_agent_harness.py"
_VIDEO_NATIVE_HARNESS = _REPO_ROOT / "pipeline" / "validation" / "video_review_harness.py"
_CURRENT_MANIFEST = _REPO_ROOT / "pipeline" / "validation" / "ground_truth" / "passage_current_real_benchmark.json"
_CURRENT_REFERENCE = (
    _REPO_ROOT
    / "output"
    / "passage"
    / "scene-crossing-p043-dense-crowd-mixed-cadence.pt"
)

COMMANDS = {
    "status": (None, "Show the current reference, deployment mode, and benchmark inventory"),
    "review": (None, "Catalog and visually review recordings with the adaptive video harness"),
    "video": (None, "Prepare compact whole-video review packages for video-capable agents"),
    "label": (None, "Freeze one reviewed packet into source-bound Passage ground truth"),
    "bench": ("installed_benchmark", "Audit or score the canonical reviewed-real benchmark"),
    "train": ("scene_crossing", "Train the current model from synthetic data only"),
}


def _run_video(args: list[str]) -> None:
    completed = subprocess.run([sys.executable, str(_VIDEO_HARNESS), *args], check=False)
    if completed.returncode:
        raise SystemExit(completed.returncode)


def _run_video_native(args: list[str]) -> None:
    completed = subprocess.run([sys.executable, str(_VIDEO_NATIVE_HARNESS), *args], check=False)
    if completed.returncode:
        raise SystemExit(completed.returncode)


def _status() -> None:
    config = json.loads((_REPO_ROOT / "config.json").read_text(encoding="utf-8-sig"))
    passage = config.get("passage") or {}
    manifest = json.loads(_CURRENT_MANIFEST.read_text(encoding="utf-8-sig")) if _CURRENT_MANIFEST.is_file() else {"sessions": []}
    sessions = manifest.get("sessions") or []
    aggregate = [row for row in sessions if row.get("aggregate_metrics", True)]
    print(json.dumps({
        "branch_contract": "main",
        "reference_model": str(_CURRENT_REFERENCE.relative_to(_REPO_ROOT)),
        "reference_model_present": _CURRENT_REFERENCE.is_file(),
        "production": {
            "enabled": passage.get("enabled"),
            "mode": passage.get("mode"),
            "candidate_id": passage.get("candidate_id"),
            "shadow": passage.get("shadow"),
            "model_path": passage.get("model_path"),
        },
        "real_benchmark": {
            "manifest": str(_CURRENT_MANIFEST.relative_to(_REPO_ROOT)),
            "session_count": len(sessions),
            "aggregate_session_count": len(aggregate),
        },
        "workflow": ["review", "video", "label", "bench", "train", "jetson deploy"],
    }, indent=2))


def main(argv: Sequence[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="dev.ps1 validate passage",
        description="Passage workflow: review real recordings, freeze truth, benchmark, then train synthetic-only candidates.",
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
    if args.action == "review":
        _run_video(remaining or ["--help"])
        return
    if args.action == "video":
        _run_video_native(remaining or ["--help"])
        return
    if args.action == "label":
        _run_video(["promote-passage", *(remaining or ["--help"])])
        return

    module_name, _ = COMMANDS[args.action]
    if module_name is None:
        raise RuntimeError(f"no dispatch target for {args.action}")
    if remaining in (["--help"], ["-h"]):
        import_module(f".{module_name}", package=__package__).main(remaining)
        return
    configure_development_environment()
    lower_current_process_priority()
    print_resource_summary()
    if args.action == "train":
        remaining = with_default_dataset_workers(remaining)
    with exclusive_heavy_job(_REPO_ROOT, action=args.action):
        import_module(f".{module_name}", package=__package__).main(remaining)


if __name__ == "__main__":
    main()
