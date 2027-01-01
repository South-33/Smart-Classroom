"""Synchronous native CIE Lab clothing descriptor batch helper.

Cast integer addresses to avoid the cyclic pointer ownership of data_as.
"""
from __future__ import annotations

import ctypes
import logging
from pathlib import Path
import sys

import numpy as np

from pipeline.runtime.native_build import build_native_library


logger = logging.getLogger(__name__)
_ABI_VERSION = 1
_SOURCE = Path(__file__).with_suffix(".cpp")
_OUTPUT_DIR = Path(__file__).resolve().parent / "output" / "native-appearance"
_DLL_CACHE: dict[Path, ctypes.CDLL] = {}
_LOADED_LIBRARY: ctypes.CDLL | None = None
_LOAD_ERROR: Exception | None = None
_WARNED = False


def build_native_appearance() -> Path:
    if not sys.platform.startswith("linux"):
        raise RuntimeError("Native appearance extraction is qualified only on Linux")
    include_root = Path("/usr/include/opencv4")
    if not (include_root / "opencv2" / "imgproc.hpp").is_file():
        raise RuntimeError("Native appearance extraction requires OpenCV development headers")
    return build_native_library(
        source=_SOURCE,
        output_dir=_OUTPUT_DIR,
        prefix="appearance-native",
        abi_version=_ABI_VERSION,
        label="Native appearance extraction",
        linux_only=True,
        arm64_native=True,
        extra_compile_flags=(f"-I{include_root}",),
        extra_link_flags=("-lopencv_imgproc", "-lopencv_core"),
    )


def _load_library() -> ctypes.CDLL:
    path = build_native_appearance().resolve()
    if cached := _DLL_CACHE.get(path):
        return cached
    dll = ctypes.CDLL(str(path))
    uint8_p = ctypes.POINTER(ctypes.c_uint8)
    int32_p = ctypes.POINTER(ctypes.c_int32)
    dll.na_abi_version.argtypes = []
    dll.na_abi_version.restype = ctypes.c_int
    dll.na_extract_lab_batch.argtypes = [
        uint8_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        int32_p,
        uint8_p,
        ctypes.c_int,
        int32_p,
        int32_p,
    ]
    dll.na_extract_lab_batch.restype = ctypes.c_int
    version = int(dll.na_abi_version())
    if version != _ABI_VERSION:
        raise RuntimeError(
            f"Native appearance ABI mismatch: expected {_ABI_VERSION}, got {version}"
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
            logger.warning("Native appearance unavailable; using Python: %s", exc)
            _WARNED = True
        return None


def warm_native_appearance() -> bool:
    """Build/load the optional native batch before live frame processing."""
    return _try_library() is not None


def extract_lab_stats_batch(
    frame_bgr: np.ndarray,
    boxes: np.ndarray,
    include_std: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute exact OpenCV Lab median (and optional float32 std) for all boxes in one C++ call."""
    if (
        frame_bgr.dtype != np.uint8
        or frame_bgr.ndim != 3
        or frame_bgr.shape[2] != 3
        or frame_bgr.strides[2] != 1
        or frame_bgr.strides[1] != 3
        or frame_bgr.strides[0] < frame_bgr.shape[1] * 3
    ):
        return None
    dll = _try_library()
    if dll is None:
        return None
    boxes_arr = np.ascontiguousarray(boxes, dtype=np.int32)
    std_arr = np.ascontiguousarray(include_std, dtype=np.uint8)
    count = int(boxes_arr.shape[0])
    if boxes_arr.ndim != 2 or boxes_arr.shape[1] != 4 or std_arr.shape != (count,):
        raise ValueError("boxes must be Nx4 int32 and include_std must be N uint8")
    if count == 0:
        return np.empty((0, 3), dtype=np.int32), np.empty((0, 3), dtype=np.int32)

    out_med = np.empty((count, 3), dtype=np.int32)
    out_std = np.empty((count, 3), dtype=np.int32)
    uint8_p = ctypes.POINTER(ctypes.c_uint8)
    int32_p = ctypes.POINTER(ctypes.c_int32)
    result = int(
        dll.na_extract_lab_batch(
            ctypes.cast(frame_bgr.ctypes.data, uint8_p),
            int(frame_bgr.shape[0]),
            int(frame_bgr.shape[1]),
            int(frame_bgr.strides[0]),
            ctypes.cast(boxes_arr.ctypes.data, int32_p),
            ctypes.cast(std_arr.ctypes.data, uint8_p),
            count,
            ctypes.cast(out_med.ctypes.data, int32_p),
            ctypes.cast(out_std.ctypes.data, int32_p),
        )
    )
    if result != 0:
        raise RuntimeError(f"Native appearance extraction failed with code {result}")
    return out_med, out_std
