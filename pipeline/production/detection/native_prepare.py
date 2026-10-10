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
_ROOT = Path(__file__).resolve().parents[3]
_OUTPUT_DIR = _ROOT / "output" / "native-detector-prepare"
_DLL_CACHE: dict[Path, ctypes.CDLL] = {}
_LOADED_LIBRARY: ctypes.CDLL | None = None
_LOAD_ERROR: Exception | None = None
_WARNED = False


def _source_key() -> str:
    digest = hashlib.sha256()
    digest.update(_SOURCE.read_bytes())
    digest.update(f"abi={_ABI_VERSION}\n".encode())
    digest.update(platform.system().encode())
    digest.update(platform.machine().encode())
    return digest.hexdigest()[:20]


def _library_path() -> Path:
    extension = ".dll" if sys.platform == "win32" else ".so"
    return _OUTPUT_DIR / f"detector-prepare-native-{_source_key()}{extension}"


def _compiler() -> str:
    configured = os.environ.get("CXX", "").strip()
    candidates = [configured] if configured else []
    candidates.append("g++")
    for candidate in candidates:
        if path := shutil.which(candidate):
            return path
    raise RuntimeError("Native detector preparation requires g++ or CXX")


def build_native_detector_prepare() -> Path:
    output = _library_path()
    if output.is_file():
        return output
    _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + f".tmp-{os.getpid()}")
    command = [_compiler(), "-O3", "-std=c++17", "-DNDEBUG"]
    if sys.platform == "win32":
        command.extend(["-shared", "-static"])
    else:
        command.extend(["-fPIC", "-shared"])
    command.extend(["-o", str(temporary), str(_SOURCE)])
    try:
        completed = subprocess.run(command, check=False, capture_output=True, text=True)
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout).strip()
            raise RuntimeError(
                "Native detector preparation build failed"
                + (f": {detail}" if detail else f" (exit {completed.returncode})")
            )
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def _load_library() -> ctypes.CDLL:
    path = build_native_detector_prepare().resolve()
    if cached := _DLL_CACHE.get(path):
        return cached
    dll = ctypes.CDLL(str(path))
    uint8_p = ctypes.POINTER(ctypes.c_uint8)
    dll.dp_abi_version.argtypes = []
    dll.dp_abi_version.restype = ctypes.c_int
    dll.dp_prepare_bgr_1080p_640.argtypes = [
        uint8_p,
        ctypes.c_size_t,
        uint8_p,
        ctypes.c_size_t,
    ]
    dll.dp_prepare_bgr_1080p_640.restype = ctypes.c_int
    version = int(dll.dp_abi_version())
    if version != _ABI_VERSION:
        raise RuntimeError(
            f"Native detector preparation ABI mismatch: expected {_ABI_VERSION}, got {version}"
        )
    _DLL_CACHE[path] = dll
    return dll


def _try_library() -> ctypes.CDLL | None:
    global _LOADED_LIBRARY, _LOAD_ERROR, _WARNED
    if _LOADED_LIBRARY is not None:
        return _LOADED_LIBRARY
    if _LOAD_ERROR is not None:
        return None
    try:
        _LOADED_LIBRARY = _load_library()
        return _LOADED_LIBRARY
    except Exception as exc:
        _LOAD_ERROR = exc
        if not _WARNED:
            logger.warning("Native detector preparation unavailable; using OpenCV: %s", exc)
            _WARNED = True
        return None


def prepare_bgr_1080p_640(frame: np.ndarray) -> np.ndarray | None:
    """Return the exact 384x640 production letterbox for a 1080p BGR frame."""
    if (
        frame.shape != (1080, 1920, 3)
        or frame.dtype != np.uint8
        or frame.strides[1:] != (3, 1)
        or frame.strides[0] < 1920 * 3
    ):
        return None
    dll = _try_library()
    if dll is None:
        return None
    output = np.empty((384, 640, 3), dtype=np.uint8)
    uint8_p = ctypes.POINTER(ctypes.c_uint8)
    result = int(
        dll.dp_prepare_bgr_1080p_640(
            frame.ctypes.data_as(uint8_p),
            frame.strides[0],
            output.ctypes.data_as(uint8_p),
            output.strides[0],
        )
    )
    if result != 0:
        raise RuntimeError(f"Native detector preparation failed with code {result}")
    return output
