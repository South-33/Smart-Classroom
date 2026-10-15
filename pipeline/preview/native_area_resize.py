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
_ABI_VERSION = 1
_SOURCE = Path(__file__).with_suffix(".cpp")
_OUTPUT_DIR = Path(__file__).resolve().parent / "output" / "native-area-resize"
_DLL_CACHE: dict[Path, ctypes.CDLL] = {}
_LOADED_LIBRARY: ctypes.CDLL | None = None
_LOAD_ERROR: Exception | None = None
_WARNED = False
_SOURCE_SHAPE = (1080, 1920, 3)
_OUTPUT_SHAPE = (360, 640, 3)


def _source_key() -> str:
    digest = hashlib.sha256()
    digest.update(_SOURCE.read_bytes())
    digest.update(f"abi={_ABI_VERSION}\n".encode())
    digest.update(sys.platform.encode())
    digest.update(platform.machine().encode())
    return digest.hexdigest()[:20]


def _library_path() -> Path:
    return _OUTPUT_DIR / f"area-resize-{_source_key()}.so"


def _compiler() -> str:
    configured = os.environ.get("CXX", "").strip()
    candidates = [configured] if configured else []
    candidates.append("g++")
    for candidate in candidates:
        if path := shutil.which(candidate):
            return path
    raise RuntimeError("Native preview resize requires g++ or CXX")


def build_native_area_resize() -> Path:
    if not sys.platform.startswith("linux"):
        raise RuntimeError("Native preview resize is qualified only on Linux")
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
    ]
    if platform.machine().lower() in {"aarch64", "arm64"}:
        command.append("-mcpu=native")
    command.extend((str(_SOURCE), "-o", str(temporary)))
    try:
        completed = subprocess.run(command, check=False, capture_output=True, text=True)
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout).strip()
            raise RuntimeError(
                "Native preview resize build failed"
                + (f": {detail}" if detail else f" (exit {completed.returncode})")
            )
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def _load_library() -> ctypes.CDLL:
    path = build_native_area_resize().resolve()
    if cached := _DLL_CACHE.get(path):
        return cached
    dll = ctypes.CDLL(str(path))
    uint8_p = ctypes.POINTER(ctypes.c_uint8)
    dll.npar_abi_version.argtypes = []
    dll.npar_abi_version.restype = ctypes.c_int
    dll.npar_resize_bgr_1080p_to_640x360_area3.argtypes = [
        uint8_p,
        ctypes.c_int,
        uint8_p,
        ctypes.c_int,
    ]
    dll.npar_resize_bgr_1080p_to_640x360_area3.restype = ctypes.c_int
    version = int(dll.npar_abi_version())
    if version != _ABI_VERSION:
        raise RuntimeError(
            f"Native preview resize ABI mismatch: expected {_ABI_VERSION}, got {version}"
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
            logger.warning("Native preview resize unavailable; using OpenCV: %s", exc)
            _WARNED = True
        return None


def warm_native_area_resize() -> bool:
    """Build/load the exact fixed-third preview reducer before worker use."""

    return _try_library() is not None


def resize_bgr_1080p_to_640x360_area(
    frame: np.ndarray,
    dst: np.ndarray,
) -> bool:
    """Fill *dst* with exact INTER_AREA pixels; return False for fallback."""

    if (
        tuple(frame.shape) != _SOURCE_SHAPE
        or frame.dtype != np.uint8
        or tuple(dst.shape) != _OUTPUT_SHAPE
        or dst.dtype != np.uint8
        or not frame.flags.c_contiguous
        or not dst.flags.c_contiguous
    ):
        return False
    dll = _try_library()
    if dll is None:
        return False
    uint8_p = ctypes.POINTER(ctypes.c_uint8)
    status = int(
        dll.npar_resize_bgr_1080p_to_640x360_area3(
            ctypes.cast(frame.ctypes.data, uint8_p),
            int(frame.strides[0]),
            ctypes.cast(dst.ctypes.data, uint8_p),
            int(dst.strides[0]),
        )
    )
    if status != 0:
        raise RuntimeError(f"Native preview resize failed: {status}")
    return True
