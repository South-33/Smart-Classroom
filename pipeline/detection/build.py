from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import warnings
from typing import Any


warnings.filterwarnings(
    "ignore",
    message="Unable to import Axes3D.*",
    category=UserWarning,
)


ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "."
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pipeline.runtime.config import (
    DEFAULT_DETECTOR_SOURCE,
    DEFAULT_DETECTOR_NMS,
    DEFAULT_YOLO_EXPORT_IMGSZ,
    DEFAULT_YOLO_TASK,
    DEFAULT_YOLO_ENGINE_BATCH,
    DEFAULT_TOPDOWN_POSE_INPUT,
    DEFAULT_TOPDOWN_POSE_ENGINE_BATCH,
)
from pipeline.runtime.tensorrt_manifest import (
    TENSORRT_DEVICE_MANIFEST_SCHEMA,
    build_device_fingerprint,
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


def _manifest(args: argparse.Namespace, model_path: Path) -> dict[str, Any]:
    import ultralytics

    try:
        import tensorrt as trt

        tensorrt_version = trt.__version__
    except ImportError:
        tensorrt_version = None
    opt_height, opt_width = (
        (int(DEFAULT_TOPDOWN_POSE_INPUT[1]), int(DEFAULT_TOPDOWN_POSE_INPUT[0]))
        if bool(args.dynamic) and int(args.imgsz) == 640
        else (int(args.imgsz), int(args.imgsz))
    )
    return {
        "schema_version": TENSORRT_DEVICE_MANIFEST_SCHEMA,
        "task": str(args.task),
        "source_sha256": _sha256(model_path),
        "imgsz": int(args.imgsz),
        "batch": int(args.batch),
        "dynamic": bool(args.dynamic),
        "nms": DEFAULT_DETECTOR_NMS,
        "precision": "fp16",
        "input_precision": "fp16",
        "opt_shape": [min(2, int(args.batch)), 3, opt_height, opt_width],
        "ultralytics_version": str(ultralytics.__version__),
        "tensorrt_version": tensorrt_version,
        "build_device": build_device_fingerprint(),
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


def _build_tensorrt_from_onnx(
    onnx_path: Path,
    output_path: Path,
    *,
    metadata: dict[str, Any],
    imgsz: int,
    batch: int,
    dynamic: bool,
    workspace_gib: float,
) -> Path:
    """Build an FP16-input TensorRT engine tuned for the production camera shape."""
    import tensorrt as trt

    trt.init_libnvinfer_plugins(None, "")
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path.read_bytes()):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("YOLO ONNX parse failed: " + " | ".join(errors))
    network.get_input(0).dtype = trt.float16
    config = builder.create_builder_config()
    config.set_memory_pool_limit(
        trt.MemoryPoolType.WORKSPACE,
        max(256, int(round(float(workspace_gib) * 1024))) * (1 << 20),
    )
    config.set_flag(trt.BuilderFlag.FP16)
    if dynamic:
        opt_h, opt_w = (
            (int(DEFAULT_TOPDOWN_POSE_INPUT[1]), int(DEFAULT_TOPDOWN_POSE_INPUT[0]))
            if int(imgsz) == 640
            else (int(imgsz), int(imgsz))
        )
        profile = builder.create_optimization_profile()
        input_name = network.get_input(0).name
        profile.set_shape(
            input_name,
            (1, 3, min(opt_h, int(imgsz)), min(opt_w, int(imgsz))),
            (min(2, int(batch)), 3, opt_h, opt_w),
            (int(batch), 3, int(imgsz), int(imgsz)),
        )
        config.add_optimization_profile(profile)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"YOLO TensorRT build failed for {onnx_path}")
    meta_bytes = json.dumps(metadata, separators=(",", ":")).encode("utf-8")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(
        struct.pack("<I", len(meta_bytes)) + meta_bytes + bytes(serialized)
    )
    return output_path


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

    # Ultralytics exports beside the .pt; build from a temp copy so failures cannot overwrite live engines.
    with tempfile.TemporaryDirectory(prefix="smartcampus-yolo-trt-") as directory:
        temporary_model = Path(directory) / model_path.name
        shutil.copy2(model_path, temporary_model)
        model = YOLO(str(temporary_model), task=args.task)
        try:
            import tensorrt  # noqa: F401

            has_trt = True
        except ImportError:
            has_trt = False
        export_kwargs: dict[str, Any] = {
            "format": "onnx" if has_trt else "engine",
            "dynamic": bool(args.dynamic),
            "batch": int(args.batch),
            "imgsz": int(args.imgsz),
            "workspace": float(args.workspace),
            "verbose": bool(args.verbose),
        }
        # Both YOLO26 tasks require explicit nms selection; omitting it breaks pose CUDA graphs.
        export_kwargs["nms"] = DEFAULT_DETECTOR_NMS
        if has_trt:
            export_kwargs.pop("workspace", None)
            onnx_exported = Path(model.export(**export_kwargs))
            if not onnx_exported.is_absolute():
                onnx_exported = temporary_model.parent / onnx_exported
            inner = getattr(model, "model", None)
            raw_names = getattr(inner, "names", None) or getattr(model, "names", None) or {0: "person"}
            names = (
                {int(k): str(v) for k, v in raw_names.items()}
                if isinstance(raw_names, dict)
                else {idx: str(v) for idx, v in enumerate(raw_names)}
            )
            metadata: dict[str, Any] = {
                "task": str(args.task),
                "end2end": True,
                "batch": int(args.batch),
                "imgsz": [int(args.imgsz), int(args.imgsz)],
                "names": names,
            }
            kpt_shape = getattr(inner, "kpt_shape", None)
            if kpt_shape is not None:
                metadata["kpt_shape"] = [int(v) for v in kpt_shape]
            exported = _build_tensorrt_from_onnx(
                onnx_exported,
                temporary_model.with_suffix(".engine"),
                metadata=metadata,
                imgsz=int(args.imgsz),
                batch=int(args.batch),
                dynamic=bool(args.dynamic),
                workspace_gib=float(args.workspace),
            )
        else:
            try:
                exported = Path(model.export(**export_kwargs, quantize=16))
            except (TypeError, SyntaxError, ValueError):
                exported = Path(model.export(**export_kwargs, half=True))
            if not exported.is_absolute():
                exported = temporary_model.parent / exported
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
            "always comes from pipeline/runtime/config.json; this command never rewrites it."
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
