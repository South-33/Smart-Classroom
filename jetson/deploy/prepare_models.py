"""Build the artifacts selected by the production config on this Jetson."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

from pipeline.production.config import PRODUCTION_CONFIG_PATH, check_production_config


def prepare(config_path: Path, *, force: bool = False) -> None:
    config_path = config_path.expanduser().resolve()
    selected = check_production_config(config_path)
    model = selected.app.model
    builds = [
        ("pipeline.production.detection.build", model.yolo_model, model.yolo_engine_path,
         ["--task", "detect", "--imgsz", str(model.detector_max_side)]),
        ("pipeline.production.detection.build", model.topdown_pose_model,
         model.topdown_pose_engine_path, ["--task", "pose", "--imgsz", str(max(model.topdown_pose_input))]),
        ("pipeline.production.recognition.build_adaface", model.adaface_model_path,
         model.adaface_engine_path, []),
    ]
    pad = selected.anti_spoof
    if pad.enabled and pad.runtime == "tensorrt":
        builds.append(("pipeline.production.recognition.build_pad", pad.model_path, pad.engine_path, []))
    for _, source, output, _ in builds:
        if not source or not Path(source).is_file():
            raise FileNotFoundError(f"Selected model is missing: {source}. Sync its weights with -WithModels.")
        if not output:
            raise ValueError(f"Selected model has no engine destination: {source}")
    for module, source, output, options in builds:
        command = [sys.executable, "-m", module, "--model", source, "--output", output, *options]
        if force:
            command.append("--force")
        # Separate processes release CUDA memory between model exports.
        subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PRODUCTION_CONFIG_PATH)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    prepare(args.config, force=args.force)


if __name__ == "__main__":
    main()
