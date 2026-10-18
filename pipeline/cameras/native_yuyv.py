"""Synchronous YUYV bindings; local arrays own each borrowed call buffer.

Cast integer addresses to avoid the cyclic pointer ownership of data_as.
"""
from __future__ import annotations

import ctypes
import hashlib
import logging
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import numpy as np


logger = logging.getLogger(__name__)
_ABI_VERSION = 2
_SOURCE = Path(__file__).with_suffix(".cpp")
_OUTPUT_DIR = Path(__file__).resolve().parent / "output" / "native-yuyv"
_DLL_CACHE: dict[Path, ctypes.CDLL] = {}
_LOADED_LIBRARY: ctypes.CDLL | None = None
_LOAD_ERROR: Exception | None = None
_WARNED = False
_QUALIFIED_SOURCE_SHAPE = (1080, 1920, 2)
_QUALIFIED_OUTPUT_SHAPE = (384, 640, 3)
_QUALIFIED_RECORDING_OUTPUT_SHAPE = (540, 960, 3)


def _source_key() -> str:
    digest = hashlib.sha256()
    digest.update(_SOURCE.read_bytes())
    digest.update(f"abi={_ABI_VERSION}\n".encode())
    digest.update(sys.platform.encode())
    digest.update(platform.machine().encode())
    return digest.hexdigest()[:20]


def _library_path() -> Path:
    return _OUTPUT_DIR / f"yuyv-native-{_source_key()}.so"


def _compiler() -> str:
    configured = os.environ.get("CXX", "").strip()
    candidates = [configured] if configured else []
    candidates.append("g++")
    for candidate in candidates:
        if path := shutil.which(candidate):
            return path
    raise RuntimeError("Native YUYV preparation requires g++ or CXX")


def build_native_yuyv() -> Path:
    if not sys.platform.startswith("linux"):
        raise RuntimeError("Native YUYV preparation is qualified only on Linux")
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
        "-fopenmp",
        "-shared",
        str(_SOURCE),
        "-o",
        str(temporary),
    ]
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout).strip()
            raise RuntimeError(
                "Native YUYV build failed"
                + (f": {detail}" if detail else f" (exit {completed.returncode})")
            )
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def _load_library() -> ctypes.CDLL:
    path = build_native_yuyv().resolve()
    if cached := _DLL_CACHE.get(path):
        return cached
    dll = ctypes.CDLL(str(path))
    uint8_p = ctypes.POINTER(ctypes.c_uint8)
    dll.nyuv_abi_version.argtypes = []
    dll.nyuv_abi_version.restype = ctypes.c_int
    dll.nyuv_prepare_detector_1080p_640.argtypes = [
        uint8_p,
        ctypes.c_int,
        uint8_p,
        ctypes.c_int,
    ]
    dll.nyuv_prepare_detector_1080p_640.restype = ctypes.c_int
    dll.nyuv_prepare_recording_1080p_960x540.argtypes = [
        uint8_p,
        ctypes.c_int,
        uint8_p,
        ctypes.c_int,
    ]
    dll.nyuv_prepare_recording_1080p_960x540.restype = ctypes.c_int
    version = int(dll.nyuv_abi_version())
    if version != _ABI_VERSION:
        raise RuntimeError(
            f"Native YUYV ABI mismatch: expected {_ABI_VERSION}, got {version}"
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
            logger.warning(
                "Native YUYV detector preparation unavailable; using OpenCV: %s",
                exc,
            )
            _WARNED = True
        return None


def warm_native_yuyv() -> bool:
    """Build/load the optional exact Camera B detector converter before capture."""

    return _try_library() is not None


def prepare_detector_frame_native(
    frame: np.ndarray,
    max_side: int,
) -> np.ndarray | None:
    """Return the exact qualified detector canvas, or None for OpenCV fallback."""

    if (
        tuple(frame.shape) != _QUALIFIED_SOURCE_SHAPE
        or frame.dtype != np.uint8
        or int(max_side) != 640
    ):
        raise ValueError(
            "native YUYV detector preparation is qualified only for "
            "uint8 1920x1080 -> 640"
        )
    if not frame.flags.c_contiguous:
        return None
    dll = _try_library()
    if dll is None:
        return None
    output = np.empty(_QUALIFIED_OUTPUT_SHAPE, dtype=np.uint8)
    uint8_p = ctypes.POINTER(ctypes.c_uint8)
    status = int(
        dll.nyuv_prepare_detector_1080p_640(
            ctypes.cast(frame.ctypes.data, uint8_p),
            int(frame.strides[0]),
            ctypes.cast(output.ctypes.data, uint8_p),
            int(output.strides[0]),
        )
    )
    if status != 0:
        raise RuntimeError(f"Native YUYV detector preparation failed: {status}")
    return output


def prepare_recording_frame_native(
    frame: np.ndarray,
    *,
    dst: np.ndarray | None = None,
) -> np.ndarray | None:
    """Return exact 960x540 recording BGR from qualified 1080p YUYV.

    The native helper fuses the same OpenCV YUY2->BGR conversion with the
    exact 2x2 INTER_AREA average. Unsupported storage/builds return ``None``
    so the recording publisher keeps its existing OpenCV fallback.
    """

    if tuple(frame.shape) != _QUALIFIED_SOURCE_SHAPE or frame.dtype != np.uint8:
        raise ValueError(
            "native YUYV recording preparation is qualified only for "
            "uint8 1920x1080 -> 960x540"
        )
    if not frame.flags.c_contiguous:
        return None
    if (
        dst is None
        or tuple(dst.shape) != _QUALIFIED_RECORDING_OUTPUT_SHAPE
        or dst.dtype != np.uint8
        or not dst.flags.c_contiguous
    ):
        dst = np.empty(_QUALIFIED_RECORDING_OUTPUT_SHAPE, dtype=np.uint8)
    dll = _try_library()
    if dll is None:
        return None
    uint8_p = ctypes.POINTER(ctypes.c_uint8)
    status = int(
        dll.nyuv_prepare_recording_1080p_960x540(
            ctypes.cast(frame.ctypes.data, uint8_p),
            int(frame.strides[0]),
            ctypes.cast(dst.ctypes.data, uint8_p),
            int(dst.strides[0]),
        )
    )
    if status != 0:
        raise RuntimeError(f"Native YUYV recording preparation failed: {status}")
    return dst
