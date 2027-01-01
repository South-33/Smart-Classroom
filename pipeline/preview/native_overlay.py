"""Synchronous native preview overlay renderer; local arrays own call buffers.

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
_OUTPUT_DIR = Path(__file__).resolve().parent / "output" / "native-overlay"
_DLL_CACHE: dict[Path, ctypes.CDLL] = {}
_LOADED_LIBRARY: ctypes.CDLL | None = None
_LOAD_ERROR: Exception | None = None
_WARNED = False


def build_native_overlay() -> Path:
    if not sys.platform.startswith("linux"):
        raise RuntimeError("Native preview overlay is qualified only on Linux")
    include_root = Path("/usr/include/opencv4")
    if not (include_root / "opencv2" / "imgproc.hpp").is_file():
        raise RuntimeError("Native preview overlay requires OpenCV development headers")
    return build_native_library(
        source=_SOURCE,
        output_dir=_OUTPUT_DIR,
        prefix="overlay-native",
        abi_version=_ABI_VERSION,
        label="Native preview overlay",
        linux_only=True,
        extra_compile_flags=(f"-I{include_root}", "-ffp-contract=off"),
        extra_link_flags=("-lopencv_imgproc", "-lopencv_core"),
    )


def _load_library() -> ctypes.CDLL:
    path = build_native_overlay().resolve()
    if cached := _DLL_CACHE.get(path):
        return cached
    dll = ctypes.CDLL(str(path))
    uint8_p = ctypes.POINTER(ctypes.c_uint8)
    int32_p = ctypes.POINTER(ctypes.c_int32)
    double_p = ctypes.POINTER(ctypes.c_double)
    dll.nov_abi_version.argtypes = []
    dll.nov_abi_version.restype = ctypes.c_int
    dll.nov_draw_poses_and_boxes.argtypes = [
        uint8_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        int32_p,
        uint8_p,
        ctypes.c_int,
        int32_p,
        double_p,
        ctypes.c_int,
        ctypes.c_double,
    ]
    dll.nov_draw_poses_and_boxes.restype = ctypes.c_int
    version = int(dll.nov_abi_version())
    if version != _ABI_VERSION:
        raise RuntimeError(
            f"Native preview overlay ABI {version} does not match expected {_ABI_VERSION}"
        )
    _DLL_CACHE[path] = dll
    return dll


def _try_library() -> ctypes.CDLL | None:
    global _LOADED_LIBRARY, _LOAD_ERROR, _WARNED
    if _LOADED_LIBRARY is not None:
        return _LOADED_LIBRARY
    if _LOAD_ERROR is not None:
        return None
    if not sys.platform.startswith("linux"):
        return None
    try:
        _LOADED_LIBRARY = _load_library()
        return _LOADED_LIBRARY
    except Exception as exc:
        _LOAD_ERROR = exc
        if not _WARNED:
            _WARNED = True
            logger.warning(
                "Native preview overlay unavailable; using Python preview drawing (%s)",
                exc,
            )
        return None


def warm_native_overlay() -> bool:
    return _try_library() is not None


def draw_poses_and_boxes_native(
    frame: np.ndarray,
    *,
    boxes: list[tuple[int, int, int, int]],
    box_colors: list[tuple[int, int, int]],
    pose_offsets: list[int],
    pose_kpts: list[tuple[float, float, float]],
    show_boxes: bool,
    show_pose: bool,
    scale: float,
) -> bool:
    dll = _try_library()
    if dll is None:
        return False
    if (
        frame.ndim != 3
        or frame.shape[2] != 3
        or frame.dtype != np.uint8
        or not frame.flags.c_contiguous
        or not frame.flags.writeable
    ):
        return False
    n_items = len(boxes) if show_boxes else (len(pose_offsets) - 1)
    if n_items <= 0:
        return True

    uint8_p = ctypes.POINTER(ctypes.c_uint8)
    int32_p = ctypes.POINTER(ctypes.c_int32)
    double_p = ctypes.POINTER(ctypes.c_double)

    boxes_c = (
        np.ascontiguousarray(np.asarray(boxes, dtype=np.int32))
        if show_boxes
        else None
    )
    colors_c = (
        np.ascontiguousarray(np.asarray(box_colors, dtype=np.uint8))
        if show_boxes
        else None
    )
    offsets_c = (
        np.ascontiguousarray(np.asarray(pose_offsets, dtype=np.int32))
        if show_pose
        else None
    )
    kpts_c = (
        np.ascontiguousarray(np.asarray(pose_kpts, dtype=np.float64))
        if (show_pose and pose_kpts)
        else None
    )

    rc = int(
        dll.nov_draw_poses_and_boxes(
            ctypes.cast(frame.ctypes.data, uint8_p),
            int(frame.shape[0]),
            int(frame.shape[1]),
            int(frame.strides[0]),
            n_items,
            ctypes.cast(boxes_c.ctypes.data, int32_p) if boxes_c is not None else int32_p(),
            ctypes.cast(colors_c.ctypes.data, uint8_p) if colors_c is not None else uint8_p(),
            1 if show_boxes else 0,
            ctypes.cast(offsets_c.ctypes.data, int32_p) if offsets_c is not None else int32_p(),
            ctypes.cast(kpts_c.ctypes.data, double_p) if kpts_c is not None else double_p(),
            1 if show_pose else 0,
            float(scale),
        )
    )
    return rc == 0
