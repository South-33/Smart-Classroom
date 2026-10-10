from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import warnings
from typing import Any


warnings.filterwarnings(
    "ignore",
    message="Unable to import Axes3D.*",
    category=UserWarning,
)


ROOT_DIR = Path(__file__).resolve().parents[3]
SRC_DIR = ROOT_DIR / "."
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pipeline.production.config import (
    DEFAULT_DETECTOR_SOURCE,
    DEFAULT_DETECTOR_NMS,
    DEFAULT_YOLO_EXPORT_IMGSZ,
    DEFAULT_YOLO_TASK,
    DEFAULT_YOLO_ENGINE_BATCH,
    DEFAULT_TOPDOWN_POSE_ENGINE_BATCH,
)


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be >= 1")
    return parsed


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _build_device_fingerprint() -> dict[str, Any]:
    """Describe the CUDA device that owns a serialized TensorRT plan."""

    model_path = Path("/proc/device-tree/model")
    model = None
    if model_path.is_file():
        try:
            model = model_path.read_bytes().rstrip(b"\0").decode("utf-8", errors="replace")
        except OSError:
            model = None
    try:
        import torch

        if torch.cuda.is_available():
            properties = torch.cuda.get_device_properties(0)
            capability = torch.cuda.get_device_capability(0)
            return {
                "platform_model": model,
                "cuda_device_name": str(properties.name),
                "cuda_compute_capability": [int(capability[0]), int(capability[1])],
                "cuda_multiprocessor_count": int(properties.multi_processor_count),
            }
    except (ImportError, RuntimeError):
        pass
    return {
        "platform_model": model,
        "cuda_device_name": None,
        "cuda_compute_capability": None,
        "cuda_multiprocessor_count": None,
    }


def _manifest(args: argparse.Namespace, model_path: Path) -> dict[str, Any]:
    import ultralytics

    try:
        import tensorrt as trt

        tensorrt_version = trt.__version__
    except ImportError:
        tensorrt_version = None
    return {
        "schema_version": 2,
        "task": str(args.task),
        "source_sha256": _sha256(model_path),
        "imgsz": int(args.imgsz),
        "batch": int(args.batch),
        "dynamic": bool(args.dynamic),
        "nms": DEFAULT_DETECTOR_NMS,
        "precision": "fp16",
        "ultralytics_version": str(ultralytics.__version__),
        "tensorrt_version": tensorrt_version,
        "build_device": _build_device_fingerprint(),
    }


def _current(output_path: Path, expected: dict[str, Any]) -> bool:
    manifest_path = output_path.with_suffix(output_path.suffix + ".json")
    if not output_path.is_file() or not manifest_path.is_file():
        return False
    try:
        actual = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return all(actual.get(key) == value for key, value in expected.items())


def _export_engine(args: argparse.Namespace) -> Path:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Ultralytics is not installed. Activate the SmartCampus Jetson venv first."
        ) from exc

    if args.task != DEFAULT_YOLO_TASK and not args.model:
        raise ValueError("non-production YOLO tasks require an explicit --model")
    default_model = DEFAULT_DETECTOR_SOURCE
    model_path = Path(args.model or default_model)
    output_path = Path(args.output) if args.output else model_path.with_suffix(".engine")
    if not model_path.is_absolute():
        model_path = ROOT_DIR / model_path
    if not output_path.is_absolute():
        output_path = ROOT_DIR / output_path

    if not model_path.is_file():
        raise FileNotFoundError(f"YOLO source model is missing: {model_path}")
    expected = _manifest(args, model_path)
    if not args.force and _current(output_path, expected):
        print(f"TensorRT engine already current: {output_path}")
        return output_path

    model = YOLO(str(model_path), task=args.task)
    export_kwargs: dict[str, Any] = {
        "format": "engine",
        "dynamic": bool(args.dynamic),
        "batch": int(args.batch),
        "imgsz": int(args.imgsz),
        "workspace": float(args.workspace),
        "verbose": bool(args.verbose),
    }
    # Both YOLO26 tasks need explicit head selection. Omitting nms also turns
    # pose into raw output, disables its CUDA graphs and leaves cold enrollment
    # without the batch timings required for deadline admission.
    export_kwargs["nms"] = DEFAULT_DETECTOR_NMS
    try:
        exported = Path(model.export(**export_kwargs, quantize=16))
    except (TypeError, SyntaxError, ValueError):
        exported = Path(model.export(**export_kwargs, half=True))

    if not exported.is_absolute():
        exported = ROOT_DIR / exported
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if exported.resolve() != output_path.resolve():
        if output_path.exists():
            output_path.unlink()
        shutil.move(str(exported), str(output_path))
    manifest_path = output_path.with_suffix(output_path.suffix + ".json")
    manifest_path.write_text(
        json.dumps(
            {
                **expected,
                "engine_bytes": output_path.stat().st_size,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"engine ready: {output_path}")
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a Jetson-local TensorRT YOLO artifact. Production policy "
            "always comes from pipeline/production/config.json; this command never rewrites it."
        )
    )
    parser.add_argument(
        "--task",
        choices=("detect", "pose"),
        default=DEFAULT_YOLO_TASK,
        help="Ultralytics task.",
    )
    parser.add_argument("--model", help="Source YOLO .pt model path. Defaults from --task.")
    parser.add_argument("--output", help="Destination .engine path. Defaults beside the source model.")
    parser.add_argument(
        "--imgsz",
        type=_positive_int,
        default=DEFAULT_YOLO_EXPORT_IMGSZ,
        help="Export image size. Defaults to the production detector size.",
    )
    parser.add_argument("--batch", type=_positive_int, help="Maximum TensorRT batch size (detect B2, pose B4).")
    parser.add_argument("--workspace", type=float, default=2.0, help="TensorRT workspace size in GiB.")
    parser.add_argument("--static", dest="dynamic", action="store_false", help="Build a static-shape engine.")
    parser.add_argument("--force", action="store_true", help="Rebuild even when the output engine exists.")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose export logging.")
    parser.set_defaults(dynamic=True)
    args = parser.parse_args()
    if args.batch is None:
        args.batch = DEFAULT_TOPDOWN_POSE_ENGINE_BATCH if args.task == "pose" else DEFAULT_YOLO_ENGINE_BATCH
    return args


def main() -> int:
    try:
        _export_engine(parse_args())
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
