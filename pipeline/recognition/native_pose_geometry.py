"""Synchronous geometry bindings; local arrays own each borrowed call buffer.

Cast integer addresses to avoid the cyclic pointer ownership of data_as.
"""
from __future__ import annotations

import ctypes
import hashlib
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np


logger = logging.getLogger(__name__)
_ABI_VERSION = 1
_SOURCE = Path(__file__).with_suffix(".cpp")
_OUTPUT_DIR = Path(__file__).resolve().parent / "output" / "native-pose-geometry"
_DLL_CACHE: dict[Path, ctypes.CDLL] = {}
_LOADED_LIBRARY: ctypes.CDLL | None = None
_LOAD_ERROR: Exception | None = None
_WARNED = False


def _source_key() -> str:
    digest = hashlib.sha256()
    digest.update(_SOURCE.read_bytes())
    digest.update(f"abi={_ABI_VERSION}\n".encode())
    digest.update(sys.platform.encode())
    return digest.hexdigest()[:20]


def _library_path() -> Path:
    return _OUTPUT_DIR / f"pose-geometry-native-{_source_key()}.so"


def _compiler() -> str:
    configured = os.environ.get("CXX", "").strip()
    candidates = [configured] if configured else []
    candidates.append("g++")
    for candidate in candidates:
        if path := shutil.which(candidate):
            return path
    raise RuntimeError("Native pose geometry requires g++ or CXX")


def build_native_pose_geometry() -> Path:
    if not sys.platform.startswith("linux"):
        raise RuntimeError("Native pose geometry is qualified only on Linux")
    include_root = Path("/usr/include/opencv4")
    if not (include_root / "opencv2" / "calib3d.hpp").is_file():
        raise RuntimeError("Native pose geometry requires OpenCV development headers")
    output = _library_path()
    if output.is_file():
        return output
    _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + f".tmp-{os.getpid()}")
    command = [
        _compiler(),
        "-O3",
        "-std=c++17",
        "-DNDEBUG",
        "-fPIC",
        "-shared",
        f"-I{include_root}",
        str(_SOURCE),
        "-o",
        str(temporary),
        "-lopencv_calib3d",
        "-lopencv_imgproc",
        "-lopencv_core",
    ]
    try:
        completed = subprocess.run(command, check=False, capture_output=True, text=True)
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout).strip()
            raise RuntimeError(
                "Native pose geometry build failed"
                + (f": {detail}" if detail else f" (exit {completed.returncode})")
            )
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def _load_library() -> ctypes.CDLL:
    path = build_native_pose_geometry().resolve()
    if cached := _DLL_CACHE.get(path):
        return cached
    dll = ctypes.CDLL(str(path))
    float_p = ctypes.POINTER(ctypes.c_float)
    double_p = ctypes.POINTER(ctypes.c_double)
    int32_p = ctypes.POINTER(ctypes.c_int32)
    uint8_p = ctypes.POINTER(ctypes.c_uint8)
    dll.npg_abi_version.argtypes = []
    dll.npg_abi_version.restype = ctypes.c_int
    dll.npg_geometry.argtypes = [
        float_p,
        int32_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        float_p,
        double_p,
        float_p,
        int32_p,
        double_p,
        double_p,
        uint8_p,
    ]
    dll.npg_geometry.restype = ctypes.c_int
    version = int(dll.npg_abi_version())
    if version != _ABI_VERSION:
        raise RuntimeError(
            f"Native pose geometry ABI mismatch: expected {_ABI_VERSION}, got {version}"
        )
    _DLL_CACHE[path] = dll
    return dll


def _try_library() -> ctypes.CDLL | None:
    global _LOADED_LIBRARY, _LOAD_ERROR, _WARNED
    if not sys.platform.startswith("linux") or _LOAD_ERROR is not None:
        return None
    if _LOADED_LIBRARY is not None:
        return _LOADED_LIBRARY
    try:
        _LOADED_LIBRARY = _load_library()
        return _LOADED_LIBRARY
    except Exception as exc:
        _LOAD_ERROR = exc
        if not _WARNED:
            logger.warning("Native pose geometry unavailable; using OpenCV: %s", exc)
            _WARNED = True
        return None


def warm_native_pose_geometry() -> bool:
    """Build/load the optional native batch before live frame processing."""
    return _try_library() is not None


def solve_pose_geometry(
    points: np.ndarray,
    boxes: np.ndarray,
    *,
    frame_width: int,
    frame_height: int,
    min_confidence: float,
    min_eye_ratio: float,
    max_nose_ratio: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Solve default production pose geometry in one exact OpenCV C++ batch."""
    points = np.ascontiguousarray(points, dtype=np.float32)
    boxes = np.ascontiguousarray(boxes, dtype=np.int32)
    if points.ndim != 3 or points.shape[1:] != (3, 3):
        raise ValueError("points must have shape Nx3x3")
    if boxes.shape != (points.shape[0], 4):
        raise ValueError("boxes must have shape Nx4")
    if not len(points):
        return (
            np.empty((0, 3, 2), dtype=np.float32),
            np.empty((0, 2, 3), dtype=np.float64),
            np.empty((0, 5, 2), dtype=np.float32),
            np.empty((0, 4), dtype=np.int32),
            np.empty((0,), dtype=np.float64),
            np.empty((0,), dtype=np.float64),
            np.empty((0,), dtype=np.uint8),
        )
    dll = _try_library()
    if dll is None:
        return None

    count = int(points.shape[0])
    ordered = np.empty((count, 3, 2), dtype=np.float32)
    transforms = np.empty((count, 2, 3), dtype=np.float64)
    predicted = np.empty((count, 5, 2), dtype=np.float32)
    face_boxes = np.empty((count, 4), dtype=np.int32)
    confidence = np.empty((count,), dtype=np.float64)
    score = np.empty((count,), dtype=np.float64)
    status = np.empty((count,), dtype=np.uint8)
    float_p = ctypes.POINTER(ctypes.c_float)
    double_p = ctypes.POINTER(ctypes.c_double)
    int32_p = ctypes.POINTER(ctypes.c_int32)
    uint8_p = ctypes.POINTER(ctypes.c_uint8)
    result = int(
        dll.npg_geometry(
            ctypes.cast(points.ctypes.data, float_p),
            ctypes.cast(boxes.ctypes.data, int32_p),
            count,
            int(frame_width),
            int(frame_height),
            float(min_confidence),
            float(min_eye_ratio),
            -1.0 if max_nose_ratio is None else float(max_nose_ratio),
            ctypes.cast(ordered.ctypes.data, float_p),
            ctypes.cast(transforms.ctypes.data, double_p),
            ctypes.cast(predicted.ctypes.data, float_p),
            ctypes.cast(face_boxes.ctypes.data, int32_p),
            ctypes.cast(confidence.ctypes.data, double_p),
            ctypes.cast(score.ctypes.data, double_p),
            ctypes.cast(status.ctypes.data, uint8_p),
        )
    )
    if result != 0:
        raise RuntimeError(f"Native pose geometry failed with code {result}")
    return ordered, transforms, predicted, face_boxes, confidence, score, status
