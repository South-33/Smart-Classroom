"""Report Jetson runtime readiness without running heavy inference."""

from __future__ import annotations

import argparse
import importlib
import json
import platform
import sys
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "."
for path in (ROOT_DIR, SRC_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from pipeline.production.logging_config import preload_onnxruntime  # noqa: E402
from pipeline.production.pipeline_contract import (
    CANONICAL_ADAFACE_MODEL_SOURCE,
    CANONICAL_DETECTOR_ENGINE,
    CANONICAL_DETECTOR_NMS,
    CANONICAL_DETECTOR_SOURCE,
    CANONICAL_YOLO_TASK,
    CANONICAL_TOPDOWN_POSE_ENGINE,
    CANONICAL_TOPDOWN_POSE_ENGINE_BATCH,
    CANONICAL_TOPDOWN_POSE_MODEL_SOURCE,
    CANONICAL_YOLO_ENGINE_BATCH,
    CANONICAL_YOLO_ENGINE_DYNAMIC,
    CANONICAL_YOLO_EXPORT_IMGSZ,
)


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _module_status(name: str) -> dict[str, Any]:
    try:
        module = importlib.import_module(name)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return {
        "ok": True,
        "version": getattr(module, "__version__", None),
        "file": getattr(module, "__file__", None),
    }


def _torch_info() -> dict[str, Any]:
    status = _module_status("torch")
    if not status["ok"]:
        return status
    import torch

    cuda_available = bool(torch.cuda.is_available())
    return {
        **status,
        "cuda_available": cuda_available,
        "torch_cuda_version": getattr(torch.version, "cuda", None),
        "cuda_device": torch.cuda.get_device_name(0) if cuda_available else None,
        "device_count": torch.cuda.device_count() if cuda_available else 0,
    }


def _onnxruntime_info() -> dict[str, Any]:
    try:
        ort = preload_onnxruntime()
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    return {
        "ok": True,
        "version": getattr(ort, "__version__", None),
        "file": getattr(ort, "__file__", None),
        "providers": ort.get_available_providers(),
    }


def _opencv_info(include_build: bool) -> dict[str, Any]:
    status = _module_status("cv2")
    if not status["ok"]:
        return status
    import cv2

    info: dict[str, Any] = {
        **status,
        "has_gstreamer_hint": None,
        "videoio_backends": [],
    }
    try:
        info["videoio_backends"] = [int(backend) for backend in cv2.videoio_registry.getBackends()]
    except Exception as exc:
        info["videoio_backends_error"] = f"{type(exc).__name__}: {exc}"
    try:
        build_info = cv2.getBuildInformation()
        info["has_gstreamer_hint"] = "GStreamer:                   YES" in build_info
        if include_build:
            info["build_info"] = build_info
    except Exception as exc:
        info["build_info_error"] = f"{type(exc).__name__}: {exc}"
    return info


def _jetson_release_info() -> dict[str, Any]:
    nv_tegra = _read_text(Path("/etc/nv_tegra_release"))
    os_release = _read_text(Path("/etc/os-release"))
    device_tree_model = _read_text(Path("/proc/device-tree/model"))
    return {
        "is_probably_jetson": bool(nv_tegra or (device_tree_model and "NVIDIA Jetson" in device_tree_model)),
        "nv_tegra_release": nv_tegra,
        "device_tree_model": device_tree_model,
        "os_release": os_release,
    }


def _yolo_engine_file_info(path: Path, *, task: str) -> dict[str, Any]:
    info: dict[str, Any] = {
        "exists": path.exists(),
        "path": str(path),
        "size_mb": round(path.stat().st_size / (1024 * 1024), 2) if path.exists() else None,
    }
    manifest_path = path.with_suffix(path.suffix + ".json")
    info["manifest_path"] = str(manifest_path)
    info["manifest_exists"] = manifest_path.exists()
    if not path.exists() or not manifest_path.exists():
        info["profile_ok"] = False
        return info
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        info["profile_ok"] = False
        info["manifest_error"] = f"{type(exc).__name__}: {exc}"
        return info
    expected = {
        "task": task,
        "imgsz": CANONICAL_YOLO_EXPORT_IMGSZ,
        "batch": CANONICAL_TOPDOWN_POSE_ENGINE_BATCH if task == "pose" else CANONICAL_YOLO_ENGINE_BATCH,
        "dynamic": CANONICAL_YOLO_ENGINE_DYNAMIC,
    }
    if task == CANONICAL_YOLO_TASK:
        expected["nms"] = CANONICAL_DETECTOR_NMS
    info["manifest"] = {
        key: manifest.get(key)
        for key in ("task", "imgsz", "batch", "dynamic", "nms", "precision")
    }
    info["profile_ok"] = all(manifest.get(key) == value for key, value in expected.items())
    return info


def _model_file_info() -> dict[str, Any]:
    paths = {
        "canonical_yolo_detect": ROOT_DIR / CANONICAL_DETECTOR_SOURCE,
        "canonical_yolo_detect_engine": ROOT_DIR / CANONICAL_DETECTOR_ENGINE,
        "canonical_yolo_pose": ROOT_DIR / CANONICAL_TOPDOWN_POSE_MODEL_SOURCE,
        "canonical_yolo_pose_engine": ROOT_DIR / CANONICAL_TOPDOWN_POSE_ENGINE,
        "adaface_ir101_webface12m": ROOT_DIR / CANONICAL_ADAFACE_MODEL_SOURCE,
    }
    info = {
        name: {
            "exists": path.exists(),
            "path": str(path),
            "size_mb": round(path.stat().st_size / (1024 * 1024), 2) if path.exists() else None,
        }
        for name, path in paths.items()
    }
    info["canonical_yolo_detect_engine"] = _yolo_engine_file_info(
        paths["canonical_yolo_detect_engine"], task="detect"
    )
    info["canonical_yolo_pose_engine"] = _yolo_engine_file_info(
        paths["canonical_yolo_pose_engine"], task="pose"
    )
    return info


def _missing_model_files(models: dict[str, Any]) -> list[str]:
    return [
        name
        for name, status in models.items()
        if not status.get("exists") or status.get("profile_ok") is False
    ]


def _project_import_info() -> dict[str, Any]:
    modules = [
        "pipeline.production.config",
        "pipeline.production.engine",
        "ui.dashboard.terminal.app",
        "ui.dashboard.client.client",
        "pipeline.production.cameras.camera_reader_process",
        "pipeline.production.tracking.tracker",
        "pipeline.production.recognition.adaface_embedder",
    ]
    return {name: _module_status(name) for name in modules}


def _camera_probe(camera: int | None) -> dict[str, Any] | None:
    if camera is None:
        return None
    try:
        import cv2
    except Exception as exc:
        return {"ok": False, "error": f"cv2 import failed: {type(exc).__name__}: {exc}"}

    capture = cv2.VideoCapture(camera)
    try:
        opened = bool(capture.isOpened())
        grabbed = False
        width = height = fps = None
        if opened:
            grabbed, _frame = capture.read()
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        return {
            "ok": opened and bool(grabbed),
            "camera": camera,
            "opened": opened,
            "grabbed_frame": bool(grabbed),
            "width": width,
            "height": height,
            "fps": fps,
        }
    finally:
        capture.release()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Report SmartCampus Jetson readiness facts without running heavy inference."
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    parser.add_argument("--json-output", type=Path, help="Optional path to write the JSON report.")
    parser.add_argument("--camera", type=int, help="Optionally try one OpenCV frame read from this camera index.")
    parser.add_argument(
        "--include-opencv-build",
        action="store_true",
        help="Include full cv2.getBuildInformation() output in JSON/text.",
    )
    args = parser.parse_args()

    report = {
        "platform": {
            "python": sys.version,
            "executable": sys.executable,
            "machine": platform.machine(),
            "platform": platform.platform(),
        },
        "jetson": _jetson_release_info(),
        "packages": {
            "numpy": _module_status("numpy"),
            "cv2": _opencv_info(args.include_opencv_build),
            "ultralytics": _module_status("ultralytics"),
            "onnxruntime": _onnxruntime_info(),
            "torch": _torch_info(),
            "PySide6": _module_status("PySide6"),
        },
        "models": _model_file_info(),
        "project_imports": _project_import_info(),
        "camera_probe": _camera_probe(args.camera),
    }

    required_import_failures = [
        name
        for name, status in report["project_imports"].items()
        if not status.get("ok")
    ]
    package_failures = [
        name
        for name in ("numpy", "cv2", "ultralytics")
        if not report["packages"][name].get("ok")
    ]
    model_failures = _missing_model_files(report["models"])
    exit_code = 1 if required_import_failures or package_failures or model_failures else 0
    report["summary"] = {
        "ok": exit_code == 0,
        "required_import_failures": required_import_failures,
        "package_failures": package_failures,
        "model_failures": model_failures,
        "notes": [
            "CUDA/TensorRT availability is reported here but not enforced; run jetson/hardware/check_acceleration.py to enforce it.",
        ],
    }

    json_payload = json.dumps(report, indent=2, sort_keys=True)
    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json_payload, encoding="utf-8")

    if args.json:
        print(json_payload)
    else:
        print(f"python: {report['platform']['executable']}")
        print(f"platform: {report['platform']['platform']} ({report['platform']['machine']})")
        print(f"jetson: {report['jetson']['is_probably_jetson']}")
        if report["jetson"].get("device_tree_model"):
            print(f"device: {report['jetson']['device_tree_model']}")
        if report["jetson"].get("nv_tegra_release"):
            print(f"nv_tegra: {report['jetson']['nv_tegra_release']}")
        print()
        for name, status in report["packages"].items():
            if status.get("ok"):
                extra = ""
                if name == "onnxruntime":
                    extra = f" providers={status.get('providers')}"
                elif name == "torch":
                    extra = f" cuda={status.get('cuda_available')} device={status.get('cuda_device')}"
                elif name == "cv2":
                    extra = f" gstreamer={status.get('has_gstreamer_hint')}"
                print(f"{name}: ok version={status.get('version')}{extra}")
            else:
                print(f"{name}: FAIL {status.get('error')}")
        print()
        for name, status in report["project_imports"].items():
            print(f"{name}: {'ok' if status.get('ok') else 'FAIL ' + str(status.get('error'))}")
        print()
        for name, status in report["models"].items():
            print(f"{name}: exists={status['exists']} size_mb={status['size_mb']} path={status['path']}")
        if report["camera_probe"] is not None:
            print()
            print(f"camera_probe: {report['camera_probe']}")
        print()
        print(f"summary: {'ok' if exit_code == 0 else 'failed'}")
        for note in report["summary"]["notes"]:
            print(f"- {note}")

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
