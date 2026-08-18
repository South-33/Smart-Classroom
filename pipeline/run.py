"""Run the SmartCampus production engine."""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
import signal
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "pipeline" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcampus.runtime_env import configure_inference_process_environment  # noqa: E402

configure_inference_process_environment()

from smartcampus.edge.engine import ProductionEngine  # noqa: E402
from smartcampus.logging_config import configure_application_logging  # noqa: E402
from smartcampus.preview_ipc import default_ipc_dir  # noqa: E402


logger = logging.getLogger("smartcampus.production_engine")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the SmartCampus production engine")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT_DIR / ".codex" / "jetson_production_config.json",
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=ROOT_DIR / "data" / "runtime" / "enrollment_registry.json",
    )
    parser.add_argument("--ipc-dir", type=Path, default=default_ipc_dir())
    parser.add_argument("--camera-a", type=int)
    parser.add_argument("--camera-b", type=int)
    parser.add_argument("--preview-fps", type=float)
    parser.add_argument("--detector-model", type=Path)
    parser.add_argument("--detector-task", choices=("detect", "pose"))
    parser.add_argument("--tracker-config", type=Path)
    parser.add_argument("--topdown-pose-model", type=Path)
    parser.add_argument("--topdown-pose-input", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--topdown-detect-every", type=int)
    parser.add_argument("--topdown-pose-schedule", choices=("all", "skip"))
    parser.add_argument("--topdown-pose-cache-frames", type=int)
    parser.add_argument(
        "--topdown-adaptive-confirm",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    return parser.parse_args()


def _model_overrides(args: argparse.Namespace) -> dict[str, object]:
    overrides: dict[str, object] = {}
    if args.detector_model is not None:
        overrides["yolo_model"] = str(args.detector_model.expanduser().resolve())
    if args.detector_task is not None:
        overrides["yolo_task"] = str(args.detector_task)
    if args.tracker_config is not None:
        overrides["tracker"] = str(args.tracker_config)
    if args.topdown_pose_model is not None:
        overrides["topdown_pose_model"] = str(args.topdown_pose_model.expanduser().resolve())
    if args.topdown_pose_input is not None:
        overrides["topdown_pose_input"] = [int(value) for value in args.topdown_pose_input]
    if args.topdown_detect_every is not None:
        overrides["topdown_detect_every"] = int(args.topdown_detect_every)
    if args.topdown_pose_schedule is not None:
        overrides["topdown_pose_schedule"] = str(args.topdown_pose_schedule)
    if args.topdown_pose_cache_frames is not None:
        overrides["topdown_pose_cache_frames"] = int(args.topdown_pose_cache_frames)
    if args.topdown_adaptive_confirm is not None:
        overrides["topdown_adaptive_confirm"] = bool(args.topdown_adaptive_confirm)
    return overrides


def main() -> None:
    args = parse_args()
    configure_application_logging()
    engine = ProductionEngine(
        config_path=args.config.expanduser().resolve(),
        registry_path=args.registry.expanduser().resolve(),
        ipc_dir=args.ipc_dir.expanduser().resolve(),
        camera_a=args.camera_a,
        camera_b=args.camera_b,
        preview_fps=args.preview_fps,
        model_overrides=_model_overrides(args),
    )
    signal.signal(signal.SIGINT, engine.request_stop)
    signal.signal(signal.SIGTERM, engine.request_stop)
    try:
        engine.run()
    except Exception as exc:
        logger.critical("Production engine failed: %s", exc, exc_info=True)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
