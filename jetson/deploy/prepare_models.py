"""Build the artifacts selected by the production config on this Jetson."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

from pipeline.production.config import PRODUCTION_CONFIG_PATH, check_production_config


_REPO_ROOT = Path(__file__).resolve().parents[2]

# The live Jetson still has these source artifacts at their pre-owner-move
# locations. Keep this migration narrow and selected-config driven so a normal
# deploy can reuse the existing large files without resending them. Engines are
# rebuildable products and are intentionally not migrated.
_LEGACY_SOURCE_MIGRATIONS = (
    (
        Path("pipeline/src/smartcampus/person/models/yolo26n.pt"),
        Path("pipeline/production/detection/models/yolo26n.pt"),
    ),
    (
        Path("pipeline/src/smartcampus/person/models/yolo26n-pose.pt"),
        Path("pipeline/production/pose/models/yolo26n-pose.pt"),
    ),
    (
        Path("pipeline/src/smartcampus/face/models/adaface_ir101_webface12m.pt"),
        Path("pipeline/production/recognition/models/adaface_ir101_webface12m.pt"),
    ),
    (
        Path("pipeline/src/smartcampus/face/models/minifasnetv2.onnx"),
        Path("pipeline/production/recognition/models/minifasnetv2.onnx"),
    ),
)


def _selected_source_paths(selected) -> set[Path]:
    model = selected.app.model
    paths = {
        Path(model.yolo_model).resolve(),
        Path(model.topdown_pose_model).resolve(),
        Path(model.adaface_model_path).resolve(),
    }
    pad = selected.anti_spoof
    if pad.enabled and pad.model_path:
        paths.add(Path(pad.model_path).resolve())
    return paths


def migrate_legacy_model_sources(selected, *, repo_root: Path = _REPO_ROOT) -> list[Path]:
    """Copy selected pre-owner-move model sources into their current owners."""
    root = repo_root.resolve()
    selected_paths = _selected_source_paths(selected)
    migrated: list[Path] = []
    for legacy_relative, current_relative in _LEGACY_SOURCE_MIGRATIONS:
        target = (root / current_relative).resolve()
        if target not in selected_paths or target.exists():
            continue
        source = root / legacy_relative
        if not source.is_file():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.{os.getpid()}.migrating")
        try:
            shutil.copy2(source, temporary)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        migrated.append(target)
        print(f"Migrated device-local model source: {source} -> {target}")
    return migrated


def prepare(config_path: Path, *, force: bool = False) -> None:
    selected = check_production_config(config_path)
    migrate_legacy_model_sources(selected)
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
