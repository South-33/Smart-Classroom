"""Synchronous tracker bindings; locals/self own each borrowed call buffer.

Cast integer addresses to avoid the cyclic pointer ownership of data_as.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
from math import isfinite
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Any

import numpy as np


_ABI_VERSION = 3
_ASSOCIATION_STAGES = {1: "new", 2: "main", 3: "unconfirmed"}
_SOURCE = Path(__file__).with_suffix(".cpp")
_OUTPUT_DIR = Path(__file__).resolve().parent / "output" / "native-tracktrack"
_DLL_CACHE: dict[Path, ctypes.CDLL] = {}


class _Config(ctypes.Structure):
    _fields_ = [
        ("high_thresh", ctypes.c_float),
        ("low_thresh", ctypes.c_float),
        ("new_track_thresh", ctypes.c_float),
        ("track_buffer", ctypes.c_int),
        ("match_thresh", ctypes.c_float),
        ("conf_weight", ctypes.c_float),
        ("angle_weight", ctypes.c_float),
        ("penalty_low", ctypes.c_float),
        ("reduce_step", ctypes.c_float),
        ("tai_thresh", ctypes.c_float),
        ("min_track_len", ctypes.c_int),
    ]


@dataclass(slots=True, frozen=True)
class NativeTrackState:
    track_id: int
    is_activated: bool = True
    association_stage: str | None = None
    association_cost: float | None = None
    association_margin: float | None = None
    association_reciprocal: bool | None = None
    birth_predecessor_track_id: int | None = None
    birth_predecessor_cost: float | None = None
    birth_predecessor_margin: float | None = None
    birth_predecessor_reciprocal: bool | None = None


def _source_key() -> str:
    digest = hashlib.sha256()
    digest.update(_SOURCE.read_bytes())
    digest.update(f"abi={_ABI_VERSION}\n".encode())
    digest.update(platform.system().encode())
    digest.update(platform.machine().encode())
    return digest.hexdigest()[:20]


def _library_path() -> Path:
    extension = ".dll" if sys.platform == "win32" else ".so"
    return _OUTPUT_DIR / f"tracktrack-native-{_source_key()}{extension}"


def _compiler() -> str:
    configured = os.environ.get("CXX", "").strip()
    candidates = [configured] if configured else []
    candidates.append("g++")
    for candidate in candidates:
        path = shutil.which(candidate)
        if path:
            return path
    raise RuntimeError(
        "Native TrackTrack requires a C++17 compiler. Install g++ or set CXX."
    )


def build_native_tracktrack() -> Path:
    """Build the hash-addressed native TrackTrack library if needed."""
    output = _library_path()
    if output.is_file():
        return output
    _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + f".tmp-{os.getpid()}")
    compiler = _compiler()
    command = [
        compiler,
        "-O3",
        "-std=c++17",
        "-ffp-contract=off",
        "-DNDEBUG",
    ]
    if sys.platform == "win32":
        command.extend(["-shared", "-static"])
    else:
        command.extend(["-fPIC", "-shared"])
    command.extend(["-o", str(temporary), str(_SOURCE)])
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
                "Native TrackTrack build failed"
                + (f": {detail}" if detail else f" (exit {completed.returncode})")
            )
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def _load_library() -> tuple[ctypes.CDLL, Path]:
    path = build_native_tracktrack().resolve()
    cached = _DLL_CACHE.get(path)
    if cached is not None:
        return cached, path

    dll = ctypes.CDLL(str(path))
    float_p = ctypes.POINTER(ctypes.c_float)
    int64_p = ctypes.POINTER(ctypes.c_int64)
    uint8_p = ctypes.POINTER(ctypes.c_uint8)

    dll.tt_abi_version.argtypes = []
    dll.tt_abi_version.restype = ctypes.c_int
    dll.tt_create.argtypes = [ctypes.POINTER(_Config)]
    dll.tt_create.restype = ctypes.c_void_p
    dll.tt_destroy.argtypes = [ctypes.c_void_p]
    dll.tt_reset.argtypes = [ctypes.c_void_p]
    dll.tt_update.argtypes = [
        ctypes.c_void_p,
        float_p,
        ctypes.c_int,
        float_p,
        ctypes.c_int,
    ]
    dll.tt_update.restype = ctypes.c_int
    dll.tt_filter_detector_rows.argtypes = [
        float_p,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int,
        float_p,
        ctypes.c_int,
        float_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    dll.tt_filter_detector_rows.restype = ctypes.c_int
    dll.tt_copy_tracked_state.argtypes = [
        ctypes.c_void_p,
        int64_p,
        uint8_p,
        float_p,
        ctypes.c_int,
    ]
    dll.tt_copy_tracked_state.restype = ctypes.c_int
    dll.tt_copy_birth_predecessor_state.argtypes = [
        ctypes.c_void_p,
        int64_p,
        float_p,
        ctypes.c_int,
    ]
    dll.tt_copy_birth_predecessor_state.restype = ctypes.c_int
    dll.tt_copy_lost_ids.argtypes = [ctypes.c_void_p, int64_p, ctypes.c_int]
    dll.tt_copy_lost_ids.restype = ctypes.c_int
    dll.tt_storage_count.argtypes = [ctypes.c_void_p]
    dll.tt_storage_count.restype = ctypes.c_int
    dll.tt_removed_count.argtypes = [ctypes.c_void_p]
    dll.tt_removed_count.restype = ctypes.c_int

    version = int(dll.tt_abi_version())
    if version != _ABI_VERSION:
        raise RuntimeError(
            f"Native TrackTrack ABI mismatch: expected {_ABI_VERSION}, got {version}"
        )
    _DLL_CACHE[path] = dll
    return dll, path


class NativeDetectorRowFilter:
    """Exact native equivalent of the production detector row split + NMS."""

    def __init__(
        self,
        *,
        person_capacity: int = 50,
        auxiliary_capacity: int = 12,
    ) -> None:
        if person_capacity < 0 or auxiliary_capacity < 0:
            raise ValueError("detector row capacities must be non-negative")
        self._dll, self.library_path = _load_library()
        self.person_capacity = int(person_capacity)
        self.auxiliary_capacity = int(auxiliary_capacity)
        self._people = np.empty((self.person_capacity, 6), dtype=np.float32)
        self._auxiliary = np.empty((self.auxiliary_capacity, 6), dtype=np.float32)

    def filter(
        self,
        rows: object,
        *,
        confidence: float,
        person_confidence: float,
        person_iou: float | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        values = np.asarray(rows, dtype=np.float32).reshape(-1, 6)
        if not values.flags.c_contiguous:
            values = np.ascontiguousarray(values, dtype=np.float32)
        float_p = ctypes.POINTER(ctypes.c_float)
        people_count = ctypes.c_int()
        auxiliary_count = ctypes.c_int()
        status = int(
            self._dll.tt_filter_detector_rows(
                ctypes.cast(values.ctypes.data, float_p) if len(values) else ctypes.cast(0, float_p),
                len(values),
                ctypes.c_float(float(confidence)),
                ctypes.c_float(float(person_confidence)),
                ctypes.c_float(-1.0 if person_iou is None else float(person_iou)),
                self.person_capacity,
                self.auxiliary_capacity,
                ctypes.cast(self._people.ctypes.data, float_p),
                self.person_capacity,
                ctypes.cast(self._auxiliary.ctypes.data, float_p),
                self.auxiliary_capacity,
                ctypes.byref(people_count),
                ctypes.byref(auxiliary_count),
            )
        )
        if status != 0:
            raise RuntimeError(f"Native detector row filtering failed: {status}")
        return (
            self._people[: people_count.value].copy(),
            self._auxiliary[: auxiliary_count.value].copy(),
        )


def _validate_config(args: object) -> None:
    if str(getattr(args, "tracker_type", "")).strip().lower() != "tracktrack":
        raise ValueError("NativeTrackTrack requires tracker_type: tracktrack")
    if bool(getattr(args, "with_reid", False)):
        raise ValueError("NativeTrackTrack production path does not support body ReID")
    if str(getattr(args, "gmc_method", "none")).strip().lower() != "none":
        raise ValueError("NativeTrackTrack production path requires gmc_method: none")
    if float(getattr(args, "lost_match_thr", 0.0)) != 0.0:
        raise ValueError("NativeTrackTrack production path requires lost_match_thr: 0")


class NativeTrackTrack:
    """Stateful motion-only TrackTrack core with the production TRACKTRACK surface."""

    _state_capacity = 4096
    _output_capacity = 256

    def __init__(self, args: object, frame_rate: int = 30):
        del frame_rate
        _validate_config(args)
        self.args = args
        self._dll, self.library_path = _load_library()
        native_config = _Config(
            float(args.track_high_thresh),
            float(args.track_low_thresh),
            float(args.new_track_thresh),
            int(args.track_buffer),
            float(args.match_thresh),
            float(getattr(args, "conf_weight", 0.1)),
            float(getattr(args, "angle_weight", 0.05)),
            float(getattr(args, "penalty_p", 0.2)),
            float(getattr(args, "reduce_step", 0.05)),
            float(getattr(args, "tai_thr", 0.55)),
            int(getattr(args, "min_track_len", 3)),
        )
        self._handle = self._dll.tt_create(ctypes.byref(native_config))
        if not self._handle:
            raise RuntimeError("Native TrackTrack allocation failed")
        self._output = np.empty((self._output_capacity, 8), dtype=np.float32)
        self._id_buffer = np.empty(self._state_capacity, dtype=np.int64)
        self._activation_buffer = np.empty(self._state_capacity, dtype=np.uint8)
        self._association_buffer = np.empty((self._state_capacity, 4), dtype=np.float32)
        self._predecessor_id_buffer = np.empty(self._state_capacity, dtype=np.int64)
        self._predecessor_buffer = np.empty((self._state_capacity, 3), dtype=np.float32)
        self.tracked_stracks: tuple[NativeTrackState, ...] = ()
        self.lost_stracks: tuple[NativeTrackState, ...] = ()
        self.removed_stracks: tuple[NativeTrackState, ...] = ()
        self.frame_id = 0

    def close(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle:
            self._dll.tt_destroy(handle)
            self._handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @staticmethod
    def _rows(results: object) -> np.ndarray:
        raw: Any = getattr(results, "data", results)
        if hasattr(raw, "detach"):
            raw = raw.detach()
        if hasattr(raw, "cpu"):
            raw = raw.cpu()
        if hasattr(raw, "numpy") and not isinstance(raw, np.ndarray):
            raw = raw.numpy()
        values = np.asarray(raw, dtype=np.float32)
        if values.size == 0:
            return np.empty((0, 6), dtype=np.float32)
        return np.ascontiguousarray(values.reshape(-1, 6), dtype=np.float32)

    def _refresh_state(self) -> None:
        int64_p = ctypes.POINTER(ctypes.c_int64)
        uint8_p = ctypes.POINTER(ctypes.c_uint8)
        float_p = ctypes.POINTER(ctypes.c_float)
        tracked_count = self._dll.tt_copy_tracked_state(
            self._handle,
            ctypes.cast(self._id_buffer.ctypes.data, int64_p),
            ctypes.cast(self._activation_buffer.ctypes.data, uint8_p),
            ctypes.cast(self._association_buffer.ctypes.data, float_p),
            len(self._id_buffer),
        )
        if tracked_count < 0:
            raise RuntimeError(
                f"Native TrackTrack tracked-state copy failed: {tracked_count}"
            )
        predecessor_count = self._dll.tt_copy_birth_predecessor_state(
            self._handle,
            ctypes.cast(self._predecessor_id_buffer.ctypes.data, int64_p),
            ctypes.cast(self._predecessor_buffer.ctypes.data, float_p),
            len(self._predecessor_id_buffer),
        )
        if predecessor_count != tracked_count:
            raise RuntimeError(
                "Native TrackTrack predecessor-state copy diverged: "
                f"{predecessor_count} != {tracked_count}"
            )
        self.tracked_stracks = tuple(
            NativeTrackState(
                int(track_id), bool(activated),
                association_stage=_ASSOCIATION_STAGES[int(association[0])],
                association_cost=association[1] if isfinite(association[1]) else None,
                association_margin=association[2] if isfinite(association[2]) else None,
                association_reciprocal=bool(association[3]) if association[0] != 1 else None,
                birth_predecessor_track_id=(
                    int(predecessor_id) if int(predecessor_id) > 0 else None
                ),
                birth_predecessor_cost=(
                    predecessor[0] if isfinite(predecessor[0]) else None
                ),
                birth_predecessor_margin=(
                    predecessor[1] if isfinite(predecessor[1]) else None
                ),
                birth_predecessor_reciprocal=(
                    bool(predecessor[2]) if int(predecessor_id) > 0 else None
                ),
            )
            for track_id, activated, association, predecessor_id, predecessor in zip(
                self._id_buffer[:tracked_count],
                self._activation_buffer[:tracked_count],
                self._association_buffer[:tracked_count].tolist(),
                self._predecessor_id_buffer[:tracked_count],
                self._predecessor_buffer[:tracked_count].tolist(),
                strict=True,
            )
        )
        lost_count = self._dll.tt_copy_lost_ids(
            self._handle,
            ctypes.cast(self._id_buffer.ctypes.data, int64_p),
            len(self._id_buffer),
        )
        if lost_count < 0:
            raise RuntimeError(f"Native TrackTrack lost-state copy failed: {lost_count}")
        self.lost_stracks = tuple(
            NativeTrackState(int(track_id), True)
            for track_id in self._id_buffer[:lost_count]
        )

    def update(
        self,
        results: object,
        img: object | None = None,
        feats: object | None = None,
    ) -> np.ndarray:
        del img, feats
        values = self._rows(results)
        if len(values) > self._output_capacity:
            raise RuntimeError(
                f"Native TrackTrack input exceeds capacity: {len(values)} > "
                f"{self._output_capacity}"
            )
        float_p = ctypes.POINTER(ctypes.c_float)
        input_pointer = (
            ctypes.cast(values.ctypes.data, float_p)
            if len(values)
            else ctypes.cast(0, float_p)
        )
        count = self._dll.tt_update(
            self._handle,
            input_pointer,
            len(values),
            ctypes.cast(self._output.ctypes.data, float_p),
            len(self._output),
        )
        if count < 0:
            raise RuntimeError(f"Native TrackTrack update failed: {count}")
        self.frame_id += 1
        self._refresh_state()
        return self._output[:count].copy()

    def reset(self) -> None:
        self._dll.tt_reset(self._handle)
        self.tracked_stracks = ()
        self.lost_stracks = ()
        self.removed_stracks = ()
        self.frame_id = 0

    @property
    def storage_count(self) -> int:
        return int(self._dll.tt_storage_count(self._handle))

    @property
    def removed_count(self) -> int:
        return int(self._dll.tt_removed_count(self._handle))
