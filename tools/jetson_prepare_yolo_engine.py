from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be >= 1")
    return parsed


def _export_engine(args: argparse.Namespace) -> Path:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Ultralytics is not installed. Activate the SmartCampus Jetson venv first.") from exc

    model_path = Path(args.model)
    output_path = Path(args.output) if args.output else model_path.with_suffix(".engine")
    if not model_path.is_absolute():
        model_path = ROOT_DIR / model_path
    if not output_path.is_absolute():
        output_path = ROOT_DIR / output_path

    if output_path.exists() and not args.force:
        print(f"engine already exists: {output_path}")
        print("pass --force to rebuild it")
        return output_path

    model = YOLO(str(model_path), task="detect")
    export_kwargs: dict[str, Any] = {
        "format": "engine",
        "dynamic": bool(args.dynamic),
        "batch": int(args.batch),
        "imgsz": int(args.imgsz),
        "workspace": float(args.workspace),
        "verbose": bool(args.verbose),
    }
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
    print(f"engine ready: {output_path}")
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a Jetson-local TensorRT engine for the YOLO detector.")
    parser.add_argument("--model", default="yolo26s.pt", help="Source YOLO .pt model path.")
    parser.add_argument("--output", help="Destination .engine path. Defaults beside the source model.")
    parser.add_argument("--imgsz", type=_positive_int, default=800, help="Export image size.")
    parser.add_argument("--batch", type=_positive_int, default=2, help="Maximum TensorRT batch size.")
    parser.add_argument("--workspace", type=float, default=2.0, help="TensorRT workspace size in GiB.")
    parser.add_argument("--static", dest="dynamic", action="store_false", help="Build a static-shape engine.")
    parser.add_argument("--force", action="store_true", help="Rebuild even when the output engine already exists.")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose export logging.")
    parser.set_defaults(dynamic=True)
    return parser.parse_args()


def main() -> int:
    try:
        _export_engine(parse_args())
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
