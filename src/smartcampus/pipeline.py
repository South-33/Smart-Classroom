from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
import json
import logging
from math import hypot
from pathlib import Path
import shutil
import subprocess
import sys
import threading
from time import perf_counter, sleep

import cv2
import numpy as np

from .backends.factory import create_face_embedder
from .backends.ultralytics_tracker import UltralyticsTrackerBackend
from .camera_controls import require_arducam_superspeed
from .camera_denoise import CameraDenoiseResult, create_camera_denoiser
from .config import AppConfig
from .entry_reconciler import (
    DoorEntryReconciler,
    EntryHypothesis,
    PresenceObservation,
    ReconciledEntryEvent,
    ReconcilerConfig,
    identity_key_from_snapshot,
)
from .face_quality import FaceQualityGate, FaceQualityResult
from .guest_memory import GuestMemoryDecision, GuestMemoryStore, GuestSample, sample_usefulness
from .identity import EnrollmentStore
from .liveness import LivenessGate
from .passage_counter import DoorPassageCounter, PassageCounterConfig
from .types import DoorEvent, FaceObservation, FaceSearchResult, IdentityState, PersonTrack, SceneDetection, TrackSnapshot
from .utils import clamp_box


def _disabled_enrollment_match() -> object:
    return type(
        "DisabledEnrollmentMatch",
        (),
        {
            "best_label": None,
            "best_score": None,
            "second_label": None,
            "second_score": None,
            "score_margin": None,
            "accepted_label": None,
            "is_known": False,
            "status": "disabled",
        },
    )()


RECENT_GUEST_REUSE_MAX_GAP_FRAMES = 30
RECENT_GUEST_REUSE_MAX_DISTANCE_RATIO = 0.65
RECENT_GUEST_REUSE_MIN_IOU = 0.08
RECENT_GUEST_REUSE_MIN_AREA_RATIO = 0.15
RECENT_GUEST_REUSE_MIN_SCORE_MARGIN = 0.08

logger = logging.getLogger(__name__)
FRESHNESS_WINDOW_MS = 10_000.0
CURRENT_FRESHNESS_WINDOW_MS = 2_000.0


def _track_box_area(box: tuple[int, int, int, int]) -> int:
    return max(0, int(box[2]) - int(box[0])) * max(0, int(box[3]) - int(box[1]))


def _track_box_iou(left: tuple[int, int, int, int], right: tuple[int, int, int, int]) -> float:
    left_area = _track_box_area(left)
    right_area = _track_box_area(right)
    if left_area <= 0 or right_area <= 0:
        return 0.0
    inter_x1 = max(left[0], right[0])
    inter_y1 = max(left[1], right[1])
    inter_x2 = min(left[2], right[2])
    inter_y2 = min(left[3], right[3])
    inter_area = _track_box_area((inter_x1, inter_y1, inter_x2, inter_y2))
    union_area = left_area + right_area - inter_area
    return float(inter_area) / float(union_area) if union_area > 0 else 0.0


def _track_box_containment(inner: tuple[int, int, int, int], outer: tuple[int, int, int, int]) -> float:
    inner_area = _track_box_area(inner)
    if inner_area <= 0:
        return 0.0
    inter_x1 = max(inner[0], outer[0])
    inter_y1 = max(inner[1], outer[1])
    inter_x2 = min(inner[2], outer[2])
    inter_y2 = min(inner[3], outer[3])
    inter_area = _track_box_area((inter_x1, inter_y1, inter_x2, inter_y2))
    return float(inter_area) / float(inner_area)


def _person_tracks_overlap_same_subject(left: PersonTrack, right: PersonTrack) -> bool:
    left_area = _track_box_area(left.bbox)
    right_area = _track_box_area(right.bbox)
    if left_area <= 0 or right_area <= 0:
        return False
    iou = _track_box_iou(left.bbox, right.bbox)
    if iou >= 0.85:
        return True
    smaller, larger = (left.bbox, right.bbox) if left_area <= right_area else (right.bbox, left.bbox)
    containment = _track_box_containment(smaller, larger)
    area_ratio = float(min(left_area, right_area)) / float(max(left_area, right_area))
    if iou >= 0.55 and containment >= 0.85:
        return True
    if iou >= 0.62 and containment >= 0.80:
        return True
    if area_ratio <= 0.25 and containment >= 0.65:
        return True
    return area_ratio <= 0.12 and _track_box_center_inside_expanded(smaller, larger, expansion_ratio=0.18)


def _track_box_center_inside_expanded(
    inner: tuple[int, int, int, int],
    outer: tuple[int, int, int, int],
    *,
    expansion_ratio: float,
) -> bool:
    outer_width = max(1, int(outer[2]) - int(outer[0]))
    outer_height = max(1, int(outer[3]) - int(outer[1]))
    margin_x = outer_width * expansion_ratio
    margin_y = outer_height * expansion_ratio
    center_x = (inner[0] + inner[2]) / 2.0
    center_y = (inner[1] + inner[3]) / 2.0
    return (
        outer[0] - margin_x <= center_x <= outer[2] + margin_x
        and outer[1] - margin_y <= center_y <= outer[3] + margin_y
    )


def _fps_from_timestamp_window(timestamps_ms: deque[float], current_timestamp_ms: float, window_ms: float) -> float | None:
    cutoff_ms = current_timestamp_ms - window_ms
    values = [timestamp for timestamp in timestamps_ms if timestamp >= cutoff_ms]
    if len(values) < 2:
        return None
    elapsed_ms = values[-1] - values[0]
    if elapsed_ms <= 0.0:
        return None
    return (len(values) - 1) * 1000.0 / elapsed_ms


@dataclass
class _PreDetectResult:
    """Intermediate result between SCRFD detection and AdaFace embedding.

    Produced by DoorwayPipeline._detect_track_face_twostep(); consumed by
    _update_identity(). Carries the aligned 112x112 crop (inside raw_det) so
    embed_detection() can be called without re-running SCRFD.
    full_frame_bbox is in full camera-frame pixel coordinates (after region offset).
    raw_det is the backend-internal _FaceDetection object — opaque to the pipeline.
    """
    full_frame_bbox: tuple[int, int, int, int]
    full_frame_pad_bbox: tuple[int, int, int, int]
    confidence: float
    blur_score: float | None
    brightness_score: float | None
    pose: object           # FacePose | None
    crop: object           # np.ndarray, raw BGR crop
    raw_det: object        # _FaceDetection (opaque; passed to embed_detection())
    landmarks: np.ndarray | None = None


@dataclass(slots=True)
class _IdentityBatchCandidate:
    track: PersonTrack
    pre: _PreDetectResult
    antispoof: object | None
    quality: FaceQualityResult


@dataclass(slots=True)
class RecentGuestTrack:
    track_id: int
    bbox: tuple[int, int, int, int]
    frame_index: int


@dataclass(slots=True)
class CaptureNegotiation:
    requested_backend: str | None = None
    delivered_backend: str | None = None
    requested_fourcc: str | None = None
    delivered_fourcc: str | None = None
    requested_width: int | None = None
    requested_height: int | None = None
    delivered_width: int | None = None
    delivered_height: int | None = None
    requested_fps: float | None = None
    delivered_fps: float | None = None
    profile_id: str = "default"


@dataclass(slots=True)
class _FrameFreshnessMonitor:
    first_timestamp_ms: float | None = None
    total_frames: int = 0
    unique_frames: int = 0
    repeated_frames: int = 0
    current_repeat_run: int = 0
    max_repeat_run: int = 0
    previous_sample: np.ndarray | None = None
    previous_frame_id: int | None = None
    recent_frame_timestamps_ms: deque[float] = field(default_factory=deque)
    recent_unique_timestamps_ms: deque[float] = field(default_factory=deque)

    def update(self, frame: np.ndarray, timestamp_ms: float, frame_id: int | None = None) -> dict[str, float | int | None]:
        if self.first_timestamp_ms is None:
            self.first_timestamp_ms = timestamp_ms

        self.recent_frame_timestamps_ms.append(timestamp_ms)
        cutoff_ms = timestamp_ms - FRESHNESS_WINDOW_MS
        while self.recent_frame_timestamps_ms and self.recent_frame_timestamps_ms[0] < cutoff_ms:
            self.recent_frame_timestamps_ms.popleft()

        if frame_id is not None and self.previous_frame_id is not None:
            repeated = frame_id == self.previous_frame_id
        else:
            sample = frame[::16, ::16, 1]
            repeated = self.previous_sample is not None and np.array_equal(sample, self.previous_sample)
            self.previous_sample = np.array(sample, copy=True)
        if frame_id is not None:
            self.previous_frame_id = frame_id
        self.total_frames += 1
        if repeated:
            self.repeated_frames += 1
            self.current_repeat_run += 1
            self.max_repeat_run = max(self.max_repeat_run, self.current_repeat_run)
        else:
            self.unique_frames += 1
            self.current_repeat_run = 0
            self.recent_unique_timestamps_ms.append(timestamp_ms)
            while self.recent_unique_timestamps_ms and self.recent_unique_timestamps_ms[0] < cutoff_ms:
                self.recent_unique_timestamps_ms.popleft()
        if repeated:
            while self.recent_unique_timestamps_ms and self.recent_unique_timestamps_ms[0] < cutoff_ms:
                self.recent_unique_timestamps_ms.popleft()

        current_delivered_fps = _fps_from_timestamp_window(
            self.recent_frame_timestamps_ms,
            timestamp_ms,
            CURRENT_FRESHNESS_WINDOW_MS,
        )
        delivered_fps = _fps_from_timestamp_window(self.recent_frame_timestamps_ms, timestamp_ms, FRESHNESS_WINDOW_MS)
        current_unique_fps = _fps_from_timestamp_window(
            self.recent_unique_timestamps_ms,
            timestamp_ms,
            CURRENT_FRESHNESS_WINDOW_MS,
        )
        unique_fps = _fps_from_timestamp_window(self.recent_unique_timestamps_ms, timestamp_ms, FRESHNESS_WINDOW_MS)

        repeat_ratio = (self.repeated_frames / self.total_frames) if self.total_frames else None
        return {
            "current_delivered_fps": None if current_delivered_fps is None else round(float(current_delivered_fps), 2),
            "delivered_fps": None if delivered_fps is None else round(float(delivered_fps), 2),
            "current_unique_fps": None if current_unique_fps is None else round(float(current_unique_fps), 2),
            "unique_fps": None if unique_fps is None else round(float(unique_fps), 2),
            "total_frames": int(self.total_frames),
            "unique_frames": int(self.unique_frames),
            "repeated_frames": int(self.repeated_frames),
            "repeat_ratio": None if repeat_ratio is None else round(float(repeat_ratio), 4),
            "max_repeat_run": int(self.max_repeat_run),
        }


def _frame_has_signal(frame: np.ndarray | None) -> bool:
    if frame is None or frame.size == 0:
        return False
    return bool(frame.max() > 4 or frame.mean() > 1.0)


def _liveness_rejection_label(status: str, reason: str | None, *, pre_embed: bool = False) -> str:
    prefix = "Liveness uncertain" if status == "uncertain" else "Spoof detected"
    if pre_embed:
        prefix = f"{prefix} (pre-embed)"
    return f"{prefix}: {reason}" if reason else prefix


def normalize_camera_frame(frame: np.ndarray, camera_cfg: "CameraConfig") -> np.ndarray:
    profile = camera_cfg.active_profile()
    flip_code = None
    if profile.flip_vertical and profile.flip_horizontal:
        flip_code = -1
    elif profile.flip_vertical:
        flip_code = 0
    elif profile.flip_horizontal:
        flip_code = 1
    if flip_code is not None:
        return cv2.flip(frame, flip_code)
    return frame


def _format_v4l2_control_value(value: int | float | bool) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    return ("%f" % float(value)).rstrip("0").rstrip(".")


def _apply_v4l2_uvc_controls(camera_index: int | None, camera_cfg: "CameraConfig") -> None:
    if camera_index is None or not sys.platform.startswith("linux"):
        return
    profile = camera_cfg.active_profile()
    if not profile.uvc_controls:
        return
    v4l2_ctl = shutil.which("v4l2-ctl")
    if not v4l2_ctl:
        logger.debug("Skipping UVC camera controls because v4l2-ctl is unavailable")
        return
    controls = ",".join(
        f"{name}={_format_v4l2_control_value(value)}"
        for name, value in profile.uvc_controls.items()
        if str(name).strip()
    )
    if not controls:
        return
    try:
        subprocess.run(
            [v4l2_ctl, "-d", f"/dev/video{int(camera_index)}", "--set-ctrl", controls],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
    except Exception as exc:
        logger.debug("Unable to apply V4L2 UVC controls for camera %s: %s", camera_index, exc)


def _apply_camera_controls(
    capture: cv2.VideoCapture,
    camera_cfg: "CameraConfig",
    *,
    camera_index: int | None = None,
) -> None:
    _apply_v4l2_uvc_controls(camera_index, camera_cfg)
    profile = camera_cfg.active_profile()
    if profile.fps is not None:
        capture.set(cv2.CAP_PROP_FPS, float(profile.fps))
    uvc_owns_backlight = "backlight_compensation" in profile.uvc_controls
    if profile.backlight_compensation is not None and not uvc_owns_backlight:
        capture.set(cv2.CAP_PROP_BACKLIGHT, float(profile.backlight_compensation))
    uvc_owns_exposure = "exposure_time_absolute" in profile.uvc_controls or "auto_exposure" in profile.uvc_controls
    if profile.exposure is not None and sys.platform != "win32" and not uvc_owns_exposure:
        manual_exposure = 1.0 if sys.platform.startswith("linux") else 0.25
        capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, manual_exposure)
        capture.set(cv2.CAP_PROP_EXPOSURE, float(profile.exposure))


def apply_native_camera_controls(camera_index: int, camera_cfg: "CameraConfig") -> None:
    profile = camera_cfg.active_profile()
    if sys.platform != "win32":
        return
    try:
        from .windows_camera_controls import apply_windows_camera_controls
    except Exception:
        return
    apply_windows_camera_controls(
        camera_index,
        profile.uvc_controls,
        exposure=profile.exposure,
    )


def _fourcc_to_str(value: float | int | None) -> str | None:
    if value is None:
        return None
    code = int(value)
    if code <= 0:
        return None
    chars = []
    for shift in range(4):
        char_code = (code >> (8 * shift)) & 0xFF
        if char_code == 0:
            break
        chars.append(chr(char_code))
    text = "".join(chars).strip()
    return text or None


def capture_fourcc(capture: cv2.VideoCapture) -> str:
    return _fourcc_to_str(capture.get(cv2.CAP_PROP_FOURCC)) or ""


def _backend_to_name(value: int | None) -> str | None:
    if value is None:
        return None
    backend_map = {
        getattr(cv2, "CAP_MSMF", None): "MSMF",
        getattr(cv2, "CAP_DSHOW", None): "DSHOW",
        getattr(cv2, "CAP_V4L2", None): "V4L2",
    }
    return backend_map.get(value, None)


class DirectShowCameraCapture:
    """Minimal cv2.VideoCapture-compatible wrapper with explicit DSHOW mode selection."""

    def __init__(self, camera_index: int, camera_cfg: "CameraConfig") -> None:
        if sys.platform != "win32":
            raise RuntimeError("DirectShow capture is only available on Windows")
        self._com_library = None
        self._com_initialized = False
        for import_name in ("pythoncom", "comtypes"):
            try:
                com_library = __import__(import_name)  # type: ignore
            except Exception:
                continue
            coinitialize = getattr(com_library, "CoInitialize", None)
            if coinitialize is None:
                continue
            coinitialize()
            self._com_library = com_library
            self._com_initialized = True
            break
        try:
            from pygrabber import dshow_graph
            from pygrabber.dshow_graph import FilterGraph
        except Exception as exc:
            raise RuntimeError(f"pygrabber is unavailable for DirectShow capture: {exc}") from exc
        # Some UVC drivers expose standard pixel formats that older pygrabber
        # builds do not list. get_formats() indexes this map directly, so patch
        # known FourCC subtype GUIDs before enumerating device formats.
        dshow_graph.subtypes.setdefault("{30323449-0000-0010-8000-00AA00389B71}", "I420")
        dshow_graph.subtypes.setdefault("{3231564E-0000-0010-8000-00AA00389B71}", "NV12")

        self.camera_index = camera_index
        self.camera_cfg = camera_cfg
        self.profile = camera_cfg.active_profile()
        self.graph = FilterGraph()
        self.frames: list[np.ndarray] = []
        self.frame_counter = 0
        self.latest_frame: np.ndarray | None = None
        self.latest_frame_timestamp_ms: float | None = None
        self.last_delivered_frame_counter = 0
        self.last_delivered_frame_timestamp_ms: float | None = None
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.capture_thread: threading.Thread | None = None
        self.last_fps_update_counter = 0
        self.last_fps_update_time = perf_counter()
        self.observed_fps = 0.0
        self.opened = False
        self.selected_format: dict[str, object] | None = None

        self.graph.add_video_input_device(camera_index)
        formats = self.graph.get_input_device().get_formats()
        selected = self._select_format(formats)
        if selected is None:
            raise RuntimeError("No DirectShow camera format matched the configured preferred resolutions")
        self.selected_format = selected
        self.graph.get_input_device().set_format(int(selected["index"]))
        apply_native_camera_controls(camera_index, camera_cfg)

        def on_frame(frame: np.ndarray) -> None:
            copied = frame.copy()
            now = perf_counter()
            with self.lock:
                self.latest_frame = copied
                self.latest_frame_timestamp_ms = now * 1000.0
                self.frames.append(copied)
                self.frame_counter += 1
                if len(self.frames) > 2:
                    del self.frames[:-2]
                elapsed = now - self.last_fps_update_time
                if elapsed >= 1.0:
                    frame_delta = self.frame_counter - self.last_fps_update_counter
                    self.observed_fps = frame_delta / elapsed
                    self.last_fps_update_counter = self.frame_counter
                    self.last_fps_update_time = now

        self.graph.add_sample_grabber(on_frame)
        self.graph.add_null_render()
        self.graph.prepare_preview_graph()
        self.graph.run()
        self.opened = True
        self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.capture_thread.start()

    def _format_fps(self, fmt: dict[str, object]) -> float:
        fps_values = [
            float(fmt[key])
            for key in ("max_framerate", "min_framerate")
            if key in fmt and float(fmt[key]) > 0
        ]
        if fps_values:
            return max(fps_values)
        if self.profile.fps is not None:
            return float(self.profile.fps)
        if self.profile.forced_fps is not None:
            return float(self.profile.forced_fps)
        if self.profile.preferred_fps:
            return float(self.profile.preferred_fps[0])
        return 0.0

    def _select_format(self, formats: list[dict[str, object]]) -> dict[str, object] | None:
        desired_fps = self.profile.fps or self.profile.forced_fps or (
            self.profile.preferred_fps[0] if self.profile.preferred_fps else 0.0
        )

        def _score(fmt: dict[str, object]) -> tuple[int, float, float]:
            media = str(fmt.get("media_type_str") or "").upper()
            if self.profile.prefer_mjpeg:
                preferred_media = ("MJPG", "YUY2", "NV12")
            else:
                preferred_media = ("YUY2", "MJPG", "NV12")
            try:
                media_score = preferred_media.index(media)
            except ValueError:
                media_score = len(preferred_media)
            fmt_fps = self._format_fps(fmt)
            fps_penalty = abs(fmt_fps - desired_fps) if desired_fps else 0.0
            return (media_score, fps_penalty, -fmt_fps)

        for width, height in self.profile.preferred_resolutions:
            candidates = [
                fmt
                for fmt in formats
                if int(fmt.get("width", 0)) == int(width) and int(fmt.get("height", 0)) == int(height)
            ]
            if candidates:
                return min(candidates, key=_score)
        return None

    def isOpened(self) -> bool:
        return self.opened

    def _capture_loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                self.graph.grab_frame()
            except Exception:
                self.stop_event.set()
                break
            sleep(0.001)

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self.opened:
            return False, None
        deadline = perf_counter() + 0.75
        frame: np.ndarray | None = None
        delivered_counter: int | None = None
        delivered_timestamp_ms: float | None = None
        while perf_counter() < deadline:
            with self.lock:
                if self.latest_frame is not None and self.frame_counter > self.last_delivered_frame_counter:
                    frame = self.latest_frame.copy()
                    delivered_counter = int(self.frame_counter)
                    delivered_timestamp_ms = self.latest_frame_timestamp_ms
                    self.last_delivered_frame_counter = delivered_counter
                    self.last_delivered_frame_timestamp_ms = delivered_timestamp_ms
                    break
            sleep(0.001)
        if frame is None:
            return False, None
        return True, frame

    def get(self, prop_id: int) -> float:
        fmt = self.selected_format or {}
        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            return float(fmt.get("width") or 0)
        if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(fmt.get("height") or 0)
        if prop_id == cv2.CAP_PROP_FPS:
            if self.observed_fps > 0:
                return float(self.observed_fps)
            return self._format_fps(fmt)
        if prop_id == cv2.CAP_PROP_FOURCC:
            media = str(fmt.get("media_type_str") or "")
            if len(media) == 4:
                return float(cv2.VideoWriter_fourcc(*media))
            return 0.0
        if prop_id == cv2.CAP_PROP_EXPOSURE:
            return float(self.profile.exposure) if self.profile.exposure is not None else 0.0
        if prop_id == cv2.CAP_PROP_AUTO_EXPOSURE:
            return 0.0 if self.profile.exposure is not None else 1.0
        if prop_id == cv2.CAP_PROP_BACKEND:
            return float(getattr(cv2, "CAP_DSHOW", 0) or 0)
        return 0.0

    def set(self, _prop_id: int, _value: float) -> bool:
        return False

    def release(self) -> None:
        if self.opened:
            self.stop_event.set()
            if self.capture_thread is not None:
                self.capture_thread.join(timeout=1.0)
            self.graph.stop()
        self.opened = False
        if self._com_initialized and self._com_library is not None:
            try:
                self._com_library.CoUninitialize()
            except Exception:
                pass
            self._com_initialized = False


def configure_camera_capture(
    capture: cv2.VideoCapture,
    camera_cfg: "CameraConfig",
    *,
    camera_index: int | None = None,
) -> CaptureNegotiation:
    """Negotiate format and resolution with the capture device.

    Behaviour is driven entirely by ``camera_cfg`` so changing cameras
    (laptop webcam, USB industrial cam, IP stream) only requires a config
    change, not a code change:

    * ``prefer_mjpeg``           — set MJPEG fourcc before negotiating
                                   resolution (unlocks 1920x1080 on UVC cams).
    * ``preferred_resolutions``  — tried in order; first one the driver
                                   actually delivers wins.
    """
    profile = camera_cfg.active_profile()
    negotiation = CaptureNegotiation(
        requested_fourcc="MJPG" if profile.prefer_mjpeg else None,
        profile_id=camera_cfg.profile_id,
    )

    if profile.prefer_mjpeg:
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

    _apply_camera_controls(capture, camera_cfg, camera_index=camera_index)

    # Keep the driver buffer shallow so read() tracks live delivery without
    # building stale-frame lag. Some UVC drivers on Jetson halve throughput
    # when forced to a single buffer, while two buffers keeps latency low and
    # preserves the advertised frame cadence.
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 2)

    fps_candidates = (
        (profile.forced_fps,)
        if profile.forced_fps is not None
        else profile.preferred_fps
    )

    for width, height in profile.preferred_resolutions:
        for fps in fps_candidates:
            negotiation.requested_width = int(width)
            negotiation.requested_height = int(height)
            negotiation.requested_fps = float(fps)
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            capture.set(cv2.CAP_PROP_FPS, float(fps))
            _apply_camera_controls(capture, camera_cfg, camera_index=camera_index)
            for _ in range(4):
                ok, frame = capture.read()
                if not ok:
                    _apply_camera_controls(capture, camera_cfg, camera_index=camera_index)
                    continue
                frame = normalize_camera_frame(frame, camera_cfg)
                if _frame_has_signal(frame):
                    # Some UVC controls only stick after streaming begins.
                    # Reapply the profile's normal startup state here; the
                    # The adaptive UVC controller may update brightness later
                    # without restarting format/FPS negotiation.
                    _apply_v4l2_uvc_controls(camera_index, camera_cfg)
                    actual_h, actual_w = frame.shape[:2]
                    negotiation.delivered_width = int(actual_w)
                    negotiation.delivered_height = int(actual_h)
                    negotiation.delivered_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0) or None
                    negotiation.delivered_fourcc = _fourcc_to_str(capture.get(cv2.CAP_PROP_FOURCC))
                    return negotiation

    # Fallback: lock to the last (lowest) preferred resolution.
    last_w, last_h = profile.preferred_resolutions[-1]
    negotiation.requested_width = int(last_w)
    negotiation.requested_height = int(last_h)
    negotiation.requested_fps = float(fps_candidates[0]) if fps_candidates else None
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, last_w)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, last_h)
    if negotiation.requested_fps is not None:
        capture.set(cv2.CAP_PROP_FPS, float(negotiation.requested_fps))
    _apply_camera_controls(capture, camera_cfg, camera_index=camera_index)
    negotiation.delivered_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0) or None
    negotiation.delivered_fourcc = _fourcc_to_str(capture.get(cv2.CAP_PROP_FOURCC))
    return negotiation


def open_video_capture(
    source: int | str,
    camera_cfg: "CameraConfig | None" = None,
) -> tuple[cv2.VideoCapture, CaptureNegotiation | None]:
    """Open a video capture and configure it.

    For camera (integer) sources the format/resolution negotiation in
    ``configure_camera_capture`` is applied.  For file/RTSP string sources
    the capture is returned as-is (the driver manages format).
    """
    from .config import CameraConfig as _CC
    cfg = camera_cfg if camera_cfg is not None else _CC()

    if isinstance(source, str):
        return cv2.VideoCapture(source), None

    require_arducam_superspeed(source)
    profile = cfg.active_profile()
    if sys.platform.startswith("linux") and profile.prefer_mjpeg and profile.gstreamer_mjpeg_decode:
        from .linux_camera_capture import open_linux_camera

        opened = open_linux_camera(source, cfg)
        if opened is not None:
            capture, _probe, capture_info = opened
            logger.info(
                "Camera %s using %s capture at %sx%s@%s",
                source,
                capture_info["delivered_backend"],
                capture_info["delivered_width"],
                capture_info["delivered_height"],
                capture_info["delivered_fps"],
            )
            return capture, CaptureNegotiation(**capture_info)
    dshow_native_only = sys.platform == "win32" and profile.prefer_mjpeg and "DSHOW" in profile.preferred_backend_order

    backend_map = {
        "MSMF": getattr(cv2, "CAP_MSMF", None),
        "DSHOW": getattr(cv2, "CAP_DSHOW", None),
        "V4L2": getattr(cv2, "CAP_V4L2", None),
        "DEFAULT": None,
    }

    for backend_name in profile.preferred_backend_order:
        if sys.platform != "win32" and backend_name in {"MSMF", "DSHOW"}:
            continue
        if sys.platform == "win32" and backend_name == "V4L2":
            continue
        if backend_name == "DSHOW" and sys.platform == "win32":
            try:
                capture = DirectShowCameraCapture(source, cfg)  # type: ignore[assignment]
            except Exception as exc:
                logger.warning("DirectShow explicit capture failed for index %s: %s", source, exc)
            else:
                selected = capture.selected_format or {}
                delivered_fps = capture.get(cv2.CAP_PROP_FPS) or None
                negotiation = CaptureNegotiation(
                    requested_backend="DSHOW",
                    delivered_backend="DSHOW",
                    requested_fourcc=str(selected.get("media_type_str") or "") or ("MJPG" if profile.prefer_mjpeg else None),
                    delivered_fourcc=str(selected.get("media_type_str") or "") or None,
                    requested_width=int(selected.get("width") or 0) or None,
                    requested_height=int(selected.get("height") or 0) or None,
                    delivered_width=int(selected.get("width") or 0) or None,
                    delivered_height=int(selected.get("height") or 0) or None,
                    requested_fps=profile.fps or profile.forced_fps or delivered_fps,
                    delivered_fps=None if delivered_fps is None else float(delivered_fps),
                    profile_id=cfg.profile_id,
                )
                return capture, negotiation

        if dshow_native_only and backend_name in {"MSMF", "DEFAULT"}:
            logger.warning(
                "Skipping %s fallback for camera index %s after DirectShow-native path failed",
                backend_name,
                source,
            )
            continue

        backend = backend_map.get(backend_name)
        capture = cv2.VideoCapture(source) if backend is None else cv2.VideoCapture(source, backend)
        if capture.isOpened():
            negotiation = configure_camera_capture(capture, cfg, camera_index=source)
            if negotiation.delivered_width is None or negotiation.delivered_height is None:
                logger.warning(
                    "Camera index %s opened via %s but never delivered a usable frame",
                    source,
                    backend_name,
                )
                capture.release()
                continue
            negotiation.requested_backend = backend_name
            try:
                backend_value = int(capture.get(cv2.CAP_PROP_BACKEND) or 0)
            except Exception:
                backend_value = None
            negotiation.delivered_backend = _backend_to_name(backend_value) or backend_name
            return capture, negotiation
        capture.release()

    return cv2.VideoCapture(), None


class DoorwayPipeline:
    def __init__(
        self,
        config: AppConfig,
        enrollment_store: EnrollmentStore,
        *,
        enable_tracker: bool = True,
        guest_memory_store: GuestMemoryStore | None = None,
        entry_reconciler: DoorEntryReconciler | None = None,
        shared_face_embedding_source: object | None = None,
        shared_reconciler_lock: threading.RLock | None = None,
    ) -> None:
        self.config = config
        self.enrollment_store = enrollment_store
        self.guest_memory_store = (
            guest_memory_store
            if guest_memory_store is not None
            else GuestMemoryStore(config=config.guest_memory)
            if config.guest_memory.enabled
            else None
        )
        self._reconciler_lock = shared_reconciler_lock or threading.RLock()
        self.tracker = (
            UltralyticsTrackerBackend(
                model_name=config.model.yolo_model,
                tracker_name=config.model.tracker,
                confidence=config.model.person_confidence,
                detector_max_side=config.model.detector_max_side,
                detector_iou=config.model.detector_iou,
            )
            if enable_tracker
            else None
        )
        self.face_embedder = (
            create_face_embedder(config)
            if shared_face_embedding_source is None
            else create_face_embedder(config, shared_embedding_source=shared_face_embedding_source)
        )
        self.doorway = DoorPassageCounter(
            PassageCounterConfig(
                min_track_frames=config.doorway.passage_min_track_frames,
                lost_frames=config.doorway.passage_lost_frames,
                edge_margin=config.doorway.passage_edge_margin,
                near_area_fraction=config.doorway.passage_near_area_fraction,
                min_final_area_fraction=config.doorway.passage_min_final_area_fraction,
                approach_growth_ratio=config.doorway.passage_growth_ratio,
                exit_shrink_ratio=config.doorway.passage_growth_ratio,
                reversal_tolerance=config.doorway.passage_reversal_tolerance,
                min_progress_ratio=config.doorway.passage_min_progress_ratio,
                min_secondary_progress_ratio=config.doorway.passage_min_secondary_progress_ratio,
                stable_window_fraction=config.doorway.passage_stable_window_fraction,
                event_direction=config.doorway.passage_direction,
            )
        )
        self.face_quality_gate = FaceQualityGate(config.face_quality)
        self.identity_states: dict[int, IdentityState] = {}
        self._enrollment_store_revision = getattr(enrollment_store, "revision", 0)
        self.next_guest_number = 1
        self.passage_counts: dict[tuple[str, str], int] = {}
        self.total_passage_count = 0
        self.entry_reconciler = entry_reconciler or DoorEntryReconciler(
            ReconcilerConfig(motion_handoff_window_ms=config.doorway.motion_handoff_window_ms)
        )
        self.last_reconciled_entry_events: list[ReconciledEntryEvent] = []
        self._reconciled_decision_keys: set[tuple[int, int, str, float]] = set()
        self.entry_shadow_model = None
        self.entry_shadow_scene = None
        self.entry_shadow_last_evaluated_samples: dict[int, int] = {}
        self.last_entry_shadow_confirmation: dict[str, object] | None = None
        self.motion_classifier = None
        self.motion_scene = None
        self.motion_last_evaluated_samples: dict[int, int] = {}
        self.last_motion_prediction: dict[str, object] | None = None
        self._motion_emitted_tracks: set[tuple[str, int, str]] = set()
        self._identity_sequence_index = -1
        self._identity_sequence_source_frame_index = -1
        self._initialize_entry_shadow()
        self._initialize_motion_classifier()
        # Track IDs with an active (collecting) enrollment session — face-check cap is
        # bypassed for these so the session can always get a fresh live embedding.
        self.active_enrollment_track_ids: set[int] = set()
        self.last_active_track_ids: set[int] = set()
        self.last_track_boxes: dict[int, tuple[int, int, int, int]] = {}
        self.display_track_boxes: dict[int, tuple[float, float, float, float]] = {}
        self.recent_guest_tracks: dict[int, RecentGuestTrack] = {}
        self.liveness_gate: LivenessGate | None = None
        if config.liveness.enabled:
            try:
                self.liveness_gate = LivenessGate(config.liveness)
            except Exception as exc:  # noqa: BLE001
                import logging
                logging.getLogger(__name__).error(
                    "Liveness gate disabled — failed to initialise: %s", exc
                )

    def _ensure_runtime_state(self) -> None:
        if not hasattr(self, "active_enrollment_track_ids"):
            self.active_enrollment_track_ids = set()
        if not hasattr(self, "_enrollment_store_revision"):
            self._enrollment_store_revision = getattr(self.enrollment_store, "revision", 0)
        if not hasattr(self, "last_active_track_ids"):
            self.last_active_track_ids = set()
        if not hasattr(self, "last_track_boxes"):
            self.last_track_boxes = {}
        if not hasattr(self, "display_track_boxes"):
            self.display_track_boxes = {}
        if not hasattr(self, "recent_guest_tracks"):
            self.recent_guest_tracks = {}
        if not hasattr(self, "liveness_gate"):
            self.liveness_gate = None
        if not hasattr(self, "face_quality_gate"):
            self.face_quality_gate = FaceQualityGate(self.config.face_quality)
        if not hasattr(self, "guest_memory_store"):
            self.guest_memory_store = (
                GuestMemoryStore(config=self.config.guest_memory)
                if getattr(self.config, "guest_memory", None) is not None and self.config.guest_memory.enabled
                else None
            )
        if not hasattr(self, "last_frame_breakdown"):
            self.last_frame_breakdown = None
        if not hasattr(self, "_frame_face_gate_counts"):
            self._frame_face_gate_counts = None
        if not hasattr(self, "entry_reconciler"):
            self.entry_reconciler = DoorEntryReconciler()
        if not hasattr(self, "last_reconciled_entry_events"):
            self.last_reconciled_entry_events = []
        if not hasattr(self, "_reconciled_decision_keys"):
            self._reconciled_decision_keys = set()
        if not hasattr(self, "entry_shadow_model"):
            self.entry_shadow_model = None
        if not hasattr(self, "entry_shadow_scene"):
            self.entry_shadow_scene = None
        if not hasattr(self, "entry_shadow_last_evaluated_samples"):
            self.entry_shadow_last_evaluated_samples = {}
        if not hasattr(self, "last_entry_shadow_confirmation"):
            self.last_entry_shadow_confirmation = None
        if not hasattr(self, "motion_classifier"):
            self.motion_classifier = None
        if not hasattr(self, "motion_scene"):
            self.motion_scene = None
        if not hasattr(self, "motion_last_evaluated_samples"):
            self.motion_last_evaluated_samples = {}
        if not hasattr(self, "last_motion_prediction"):
            self.last_motion_prediction = None
        if not hasattr(self, "_motion_emitted_tracks"):
            self._motion_emitted_tracks = set()
        if not hasattr(self, "_identity_sequence_index"):
            self._identity_sequence_index = -1
        if not hasattr(self, "_identity_sequence_source_frame_index"):
            self._identity_sequence_source_frame_index = -1

    def _initialize_entry_shadow(self) -> None:
        doorway = self.config.doorway
        if not doorway.entry_shadow_enabled or self.config.camera.camera_role != "inside_cam":
            return
        try:
            import onnxruntime as ort

            from .doorway_sim import load_scene

            self.entry_shadow_model = ort.InferenceSession(
                str(doorway.entry_classifier_model_path),
                providers=["CPUExecutionProvider"],
            )
            self.entry_shadow_scene = load_scene(Path(str(doorway.entry_scene_path)))
        except Exception as exc:  # noqa: BLE001
            self.entry_shadow_model = None
            self.entry_shadow_scene = None
            logger.error("Entry shadow evaluator disabled: %s", exc)

    def _initialize_motion_classifier(self) -> None:
        doorway = self.config.doorway
        if not doorway.motion_classifier_enabled:
            return
        role = self.config.camera.camera_role
        if role not in {"outside_cam", "inside_cam"}:
            return
        model_path = (
            doorway.outside_motion_model_path
            if role == "outside_cam"
            else doorway.inside_motion_model_path
            if role == "inside_cam"
            else None
        )
        if not model_path or not doorway.motion_scene_path:
            logger.error("Doorway motion classifier disabled: no model for camera role %s", role)
            return
        try:
            from .doorway_motion import OnnxMotionClassifier
            from .doorway_sim import load_scene

            self.motion_classifier = OnnxMotionClassifier(model_path)
            self.motion_scene = load_scene(Path(str(doorway.motion_scene_path)))
        except Exception as exc:  # noqa: BLE001
            self.motion_classifier = None
            self.motion_scene = None
            logger.error("Doorway motion classifier disabled: %s", exc)

    def _reset_frame_face_gate_counts(self, track_count: int) -> None:
        self._frame_face_gate_counts = {
            "tracked_persons": int(track_count),
            "locked_skip_tracks": 0,
            "max_face_checks_skip_tracks": 0,
            "cadence_skip_tracks": 0,
            "face_checks_scheduled": 0,
            "face_detect_runs": 0,
            "face_detect_region_runs": 0,
            "quality_runs": 0,
            "quality_passes": 0,
            "quality_skips": 0,
            "antispoof_runs": 0,
            "embed_runs": 0,
            "variance_runs": 0,
            "match_runs": 0,
        }

    def _count_face_gate(self, key: str, amount: int = 1) -> None:
        if self._frame_face_gate_counts is None:
            return
        self._frame_face_gate_counts[key] = int(self._frame_face_gate_counts.get(key, 0)) + int(amount)

    def _record_quality_result(self, state: IdentityState, quality: FaceQualityResult) -> None:
        state.last_face_quality_score = quality.quality_score
        state.last_face_quality_reasons = list(quality.reasons)
        state.last_face_quality_metrics = dict(quality.metrics)
        self._count_face_gate("quality_runs")
        if quality.passed:
            self._count_face_gate("quality_passes")
            return
        self._count_face_gate("quality_skips")
        for reason in quality.reasons:
            self._count_face_gate(f"quality_skip_{reason}")

    @staticmethod
    def _restore_face_check_marker(
        state: IdentityState,
        previous_frame_index: int,
        previous_sequence_index: int,
    ) -> None:
        state.face_checks = max(0, state.face_checks - 1)
        state.last_face_check_frame_index = previous_frame_index
        state.last_face_check_sequence_index = previous_sequence_index

    def _evaluate_face_quality(
        self,
        frame: np.ndarray,
        state: IdentityState,
        *,
        face_bbox: tuple[int, int, int, int],
        face_crop: np.ndarray,
        landmarks: np.ndarray | None,
    ) -> FaceQualityResult:
        quality = self.face_quality_gate.evaluate(
            frame=frame,
            face_bbox=face_bbox,
            face_crop=face_crop,
            landmarks=landmarks,
        )
        self._record_quality_result(state, quality)
        if not quality.passed:
            reason = ", ".join(quality.reasons) if quality.reasons else "low_quality_score"
            state.last_face_rejection_reason = f"Face quality deferred: {reason}"
        return quality

    def _remember_recent_guest_tracks(self, disappeared_track_ids: set[int], frame_index: int) -> None:
        for track_id in disappeared_track_ids:
            state = self.identity_states.get(track_id)
            bbox = self.last_track_boxes.get(track_id)
            if state is None or bbox is None:
                if self.liveness_gate is not None:
                    self.liveness_gate.evict(track_id)
                continue
            self.recent_guest_tracks[track_id] = RecentGuestTrack(
                track_id=track_id,
                bbox=bbox,
                frame_index=frame_index
            )

    def _prune_recent_guest_tracks(self, frame_index: int) -> None:
        stale_track_ids = [
            track_id
            for track_id, recent_track in self.recent_guest_tracks.items()
            if frame_index - recent_track.frame_index > RECENT_GUEST_REUSE_MAX_GAP_FRAMES
        ]
        for track_id in stale_track_ids:
            self.recent_guest_tracks.pop(track_id, None)
            if track_id not in self.active_enrollment_track_ids:
                self.identity_states.pop(track_id, None)
            if self.liveness_gate is not None:
                self.liveness_gate.evict(track_id)

    def _bbox_iou(
        self,
        left: tuple[int, int, int, int],
        right: tuple[int, int, int, int]
    ) -> float:
        left_x1, left_y1, left_x2, left_y2 = left
        right_x1, right_y1, right_x2, right_y2 = right
        inter_x1 = max(left_x1, right_x1)
        inter_y1 = max(left_y1, right_y1)
        inter_x2 = min(left_x2, right_x2)
        inter_y2 = min(left_y2, right_y2)
        inter_width = max(0, inter_x2 - inter_x1)
        inter_height = max(0, inter_y2 - inter_y1)
        if inter_width <= 0 or inter_height <= 0:
            return 0.0
        intersection = inter_width * inter_height
        left_area = max(0, left_x2 - left_x1) * max(0, left_y2 - left_y1)
        right_area = max(0, right_x2 - right_x1) * max(0, right_y2 - right_y1)
        union = left_area + right_area - intersection
        if union <= 0:
            return 0.0
        return intersection / union

    def _maybe_reuse_recent_guest_state(self, track: PersonTrack, frame_index: int) -> None:
        if track.track_id in self.identity_states:
            return

        best_candidate: RecentGuestTrack | None = None
        best_score: tuple[float, float, float] | None = None
        second_score: tuple[float, float, float] | None = None
        new_x1, new_y1, new_x2, new_y2 = track.bbox
        new_width = max(1, new_x2 - new_x1)
        new_height = max(1, new_y2 - new_y1)
        new_area = new_width * new_height
        new_cx = (new_x1 + new_x2) / 2.0
        new_cy = (new_y1 + new_y2) / 2.0

        for recent_track in self.recent_guest_tracks.values():
            gap_frames = frame_index - recent_track.frame_index
            if gap_frames < 0 or gap_frames > RECENT_GUEST_REUSE_MAX_GAP_FRAMES:
                continue

            old_x1, old_y1, old_x2, old_y2 = recent_track.bbox
            old_width = max(1, old_x2 - old_x1)
            old_height = max(1, old_y2 - old_y1)
            old_area = old_width * old_height
            area_ratio = min(new_area, old_area) / max(new_area, old_area)
            if area_ratio < RECENT_GUEST_REUSE_MIN_AREA_RATIO:
                continue

            old_cx = (old_x1 + old_x2) / 2.0
            old_cy = (old_y1 + old_y2) / 2.0
            distance = hypot(new_cx - old_cx, new_cy - old_cy)
            max_distance = max(new_width, new_height, old_width, old_height) * RECENT_GUEST_REUSE_MAX_DISTANCE_RATIO
            iou = self._bbox_iou(track.bbox, recent_track.bbox)
            if iou < RECENT_GUEST_REUSE_MIN_IOU and distance > max_distance:
                continue

            score = (iou, area_ratio, -distance)
            if best_score is None or score > best_score:
                second_score = best_score
                best_candidate = recent_track
                best_score = score
            elif second_score is None or score > second_score:
                second_score = score

        if best_candidate is None:
            return
        if second_score is not None:
            best_iou, best_area_ratio, best_negative_distance = best_score or (0.0, 0.0, 0.0)
            second_iou, second_area_ratio, second_negative_distance = second_score
            iou_margin = best_iou - second_iou
            area_margin = best_area_ratio - second_area_ratio
            distance_margin = best_negative_distance - second_negative_distance
            if (
                iou_margin < RECENT_GUEST_REUSE_MIN_SCORE_MARGIN
                and area_margin < RECENT_GUEST_REUSE_MIN_SCORE_MARGIN
                and distance_margin < max(new_width, new_height) * RECENT_GUEST_REUSE_MIN_SCORE_MARGIN
            ):
                return

        state = self.identity_states.pop(best_candidate.track_id, None)
        if state is None:
            return

        self.identity_states[track.track_id] = state
        self.recent_guest_tracks.pop(best_candidate.track_id, None)

        if self.liveness_gate is not None:
            states_dict = getattr(self.liveness_gate, "_states", None)
            if isinstance(states_dict, dict):
                liveness_state = states_dict.pop(best_candidate.track_id, None)
                if liveness_state is not None:
                    states_dict[track.track_id] = liveness_state

    def _identity_state(self, track_id: int) -> IdentityState:
        if track_id not in self.identity_states:
            guest_label = f"Unknown-{self.next_guest_number}"
            self.next_guest_number += 1
            self.identity_states[track_id] = IdentityState(guest_label=guest_label)
        return self.identity_states[track_id]

    def _sync_enrollment_store_revision(self) -> None:
        """Discard locked labels/evidence whenever enrollment memory changes."""
        revision = getattr(self.enrollment_store, "revision", 0)
        if revision == self._enrollment_store_revision:
            return
        reset_count = len(self.identity_states)
        self.identity_states = {
            track_id: IdentityState(guest_label=state.guest_label)
            for track_id, state in self.identity_states.items()
        }
        self.recent_guest_tracks.clear()
        self._enrollment_store_revision = revision
        if reset_count:
            logger.info(
                "Enrollment memory changed; reset cached identity evidence for %d live track(s)",
                reset_count,
            )

    def _identity_display_label(self, state: IdentityState) -> str:
        return state.locked_label or state.guest_memory_label or state.guest_label

    def _should_run_face_check(self, state: IdentityState, frame_index: int) -> bool:
        interval = max(1, int(self.config.face.face_check_interval))
        if (
            self.config.guest_memory.enabled
            and state.locked_label is None
            and state.guest_memory_label is not None
            and state.guest_memory_status in {"matched", "updated", "held"}
        ):
            interval = max(interval, int(self.config.guest_memory.recheck_interval_frames))
        sequence_index = (
            self._identity_sequence_index
            if self._identity_sequence_source_frame_index == frame_index
            else frame_index
        )
        if state.last_face_check_sequence_index < 0:
            return True
        return (sequence_index - state.last_face_check_sequence_index) >= interval

    def _sample_state(self, state: IdentityState, frame_index: int) -> tuple[str, int | None]:
        if state.last_face_frame_index < 0:
            return "none", None
        sample_age_frames = frame_index - state.last_face_frame_index
        if sample_age_frames <= 0:
            return "live", 0
        if sample_age_frames <= self.config.face.face_check_interval * 2:
            return "recent", sample_age_frames
        return "stale", sample_age_frames

    @staticmethod
    def _project_face_bbox(
        face_bbox: tuple[int, int, int, int] | None,
        source_track_bbox: tuple[int, int, int, int] | None,
        current_track_bbox: tuple[int, int, int, int],
    ) -> tuple[int, int, int, int] | None:
        """Carry a detected face region with its live person track.

        Identity work deliberately stops after a track is accepted. Keeping
        the face rectangle in absolute frame coordinates would therefore
        become stale as the person moves. Projecting its position and size
        relative to the current YOLO track preserves the useful metering prior
        without scheduling more SCRFD/AdaFace work.
        """
        if face_bbox is None or source_track_bbox is None:
            return None
        sx1, sy1, sx2, sy2 = source_track_bbox
        cx1, cy1, cx2, cy2 = current_track_bbox
        source_width = sx2 - sx1
        source_height = sy2 - sy1
        current_width = cx2 - cx1
        current_height = cy2 - cy1
        if min(source_width, source_height, current_width, current_height) <= 0:
            return None

        fx1, fy1, fx2, fy2 = face_bbox
        projected = (
            round(cx1 + ((fx1 - sx1) / source_width) * current_width),
            round(cy1 + ((fy1 - sy1) / source_height) * current_height),
            round(cx1 + ((fx2 - sx1) / source_width) * current_width),
            round(cy1 + ((fy2 - sy1) / source_height) * current_height),
        )
        px1, py1, px2, py2 = projected
        px1 = max(cx1, min(cx2, px1))
        px2 = max(cx1, min(cx2, px2))
        py1 = max(cy1, min(cy2, py1))
        py2 = max(cy1, min(cy2, py2))
        if px2 <= px1 or py2 <= py1:
            return None
        return px1, py1, px2, py2

    def _face_search_regions(
        self,
        bbox: tuple[int, int, int, int],
        frame_width: int,
        frame_height: int
    ) -> list[tuple[int, int, int, int]]:
        x1, y1, x2, y2 = clamp_box(bbox, frame_width, frame_height)
        width = x2 - x1
        height = y2 - y1
        if width <= 0 or height <= 0:
            return []

        regions: list[tuple[int, int, int, int]] = []
        head_region_height = max(
            self.config.face.min_face_size,
            min(height, int(round(height * 0.72)))
        )
        if head_region_height < height:
            regions.append((x1, y1, x2, y1 + head_region_height))
        else:
            regions.append((x1, y1, x2, y2))
        return regions

    def _search_track_face(
        self,
        frame: np.ndarray,
        bbox: tuple[int, int, int, int]
    ) -> FaceSearchResult:
        frame_height, frame_width = frame.shape[:2]
        regions = self._face_search_regions(bbox, frame_width, frame_height)
        if not regions:
            return FaceSearchResult(observation=None, rejection_reason="Track crop unavailable")

        best_rejection_reason: str | None = None
        rejection_priority = {
            "Track crop unavailable": 5,
            "Face too blurry": 4,
            "Face confidence below minimum": 3,
            "Track crop too dark for a usable face": 2,
            "Face too small": 1,
            "No face detected in track crop": 0
        }

        for region_x1, region_y1, region_x2, region_y2 in regions:
            if (
                region_x2 - region_x1 < self.config.face.min_face_size
                or region_y2 - region_y1 < self.config.face.min_face_size
            ):
                if best_rejection_reason is None or rejection_priority.get("Face too small", -1) > rejection_priority.get(best_rejection_reason, -1):
                    best_rejection_reason = "Face too small"
                continue
            crop = frame[region_y1:region_y2, region_x1:region_x2]
            if crop.size == 0:
                best_rejection_reason = "Track crop unavailable"
                continue

            self._count_face_gate("face_detect_region_runs")
            search_result = self.face_embedder.best_face(crop)
            observation = search_result.observation
            if observation is not None:
                face_x1, face_y1, face_x2, face_y2 = observation.bbox
                landmarks = None
                if observation.landmarks is not None:
                    landmarks = np.asarray(observation.landmarks, dtype=np.float32).reshape(-1, 2) + np.float32([region_x1, region_y1])
                return FaceSearchResult(
                    observation=FaceObservation(
                        embedding=np.array(observation.embedding, dtype=np.float32, copy=True),
                        confidence=observation.confidence,
                        bbox=(
                            region_x1 + face_x1,
                            region_y1 + face_y1,
                            region_x1 + face_x2,
                            region_y1 + face_y2
                        ),
                        blur_score=observation.blur_score,
                        brightness_score=observation.brightness_score,
                        crop=observation.crop,
                        pose=observation.pose,
                        pad_bbox=None if observation.pad_bbox is None else (
                            region_x1 + observation.pad_bbox[0],
                            region_y1 + observation.pad_bbox[1],
                            region_x1 + observation.pad_bbox[2],
                            region_y1 + observation.pad_bbox[3],
                        ),
                        landmarks=landmarks,
                    ),
                    rejection_reason=None
                )

            reason = search_result.rejection_reason
            if reason is None:
                continue
            if best_rejection_reason is None or rejection_priority.get(reason, -1) > rejection_priority.get(best_rejection_reason, -1):
                best_rejection_reason = reason

        return FaceSearchResult(observation=None, rejection_reason=best_rejection_reason)

    def _detect_track_face_twostep(
        self,
        frame: np.ndarray,
        bbox: tuple[int, int, int, int],
    ) -> tuple[_PreDetectResult | None, str | None]:
        """SCRFD-only face detection for the two-step liveness pipeline.

        Returns (pre_detect, None) on success or (None, rejection_reason) on failure.
        The caller should then run liveness_gate.check_antispoof() on the returned
        full_frame_bbox. By default PAD is advisory, so AdaFace can still run on
        PAD-rejected frames; set liveness.antispoof_blocks_identity=true to make
        PAD reject before embedding.
        """
        frame_height, frame_width = frame.shape[:2]
        regions = self._face_search_regions(bbox, frame_width, frame_height)
        if not regions:
            return None, "Track crop unavailable"

        best_rejection_reason: str | None = None
        rejection_priority = {
            "Track crop unavailable": 5,
            "Face too blurry": 4,
            "Face confidence below minimum": 3,
            "Track crop too dark for a usable face": 2,
            "Face too small": 1,
            "No face detected in track crop": 0,
        }
        for region_x1, region_y1, region_x2, region_y2 in regions:
            if (
                region_x2 - region_x1 < self.config.face.min_face_size
                or region_y2 - region_y1 < self.config.face.min_face_size
            ):
                if best_rejection_reason is None or rejection_priority.get("Face too small", -1) > rejection_priority.get(best_rejection_reason, -1):
                    best_rejection_reason = "Face too small"
                continue
            crop = frame[region_y1:region_y2, region_x1:region_x2]
            if crop.size == 0:
                best_rejection_reason = "Track crop unavailable"
                continue
            self._count_face_gate("face_detect_region_runs")
            det, rejection = self.face_embedder.detect_best(crop)  # type: ignore[attr-defined]
            if det is not None:
                face_x1, face_y1, face_x2, face_y2 = det.bbox
                full_bbox = (
                    region_x1 + face_x1, region_y1 + face_y1,
                    region_x1 + face_x2, region_y1 + face_y2,
                )
                pad_x1, pad_y1, pad_x2, pad_y2 = det.pad_bbox
                full_pad_bbox = (
                    region_x1 + pad_x1, region_y1 + pad_y1,
                    region_x1 + pad_x2, region_y1 + pad_y2,
                )
                landmarks = getattr(det, "landmarks", None)
                full_landmarks = None
                if landmarks is not None:
                    full_landmarks = np.asarray(landmarks, dtype=np.float32).reshape(-1, 2) + np.float32([region_x1, region_y1])
                return _PreDetectResult(
                    full_frame_bbox=full_bbox,
                    full_frame_pad_bbox=full_pad_bbox,
                    confidence=det.confidence,
                    blur_score=det.blur_score,
                    brightness_score=det.brightness_score,
                    pose=det.pose,
                    crop=det.crop,
                    raw_det=det,
                    landmarks=full_landmarks,
                ), None
            if rejection is not None:
                if (
                    best_rejection_reason is None
                    or rejection_priority.get(rejection, -1)
                    > rejection_priority.get(best_rejection_reason, -1)
                ):
                    best_rejection_reason = rejection
        return None, best_rejection_reason

    def _set_decision(
        self,
        state: IdentityState,
        status: str,
        label: str | None,
        score: float | None,
        reason: str
    ) -> None:
        state.decision_status = status
        state.decision_label = label
        state.decision_score = score
        state.decision_reason = reason

    def _leading_evidence(self, state: IdentityState) -> tuple[str | None, float | None, int]:
        if not state.strong_match_scores:
            return None, None, 0

        winner_label = None
        winner_count = -1
        winner_average = -1.0
        for label, scores in state.strong_match_scores.items():
            if not scores:
                continue
            count = len(scores)
            average = float(sum(scores) / count)
            if count > winner_count or (count == winner_count and average > winner_average):
                winner_label = label
                winner_count = count
                winner_average = average

        if winner_label is None:
            return None, None, 0
        return winner_label, winner_average, winner_count

    def _update_decision_from_match(
        self,
        state: IdentityState,
        match,
        embedding: np.ndarray | None = None,
    ) -> None:
        if state.locked_label is not None:
            self._set_decision(
                state,
                status="accepted",
                label=state.locked_label,
                score=state.locked_score,
                reason="Accepted after repeated strong face matches"
            )
            return

        if match.status == "incompatible_backend":
            self._set_decision(state, "unknown", None, None, "Enrollment memory uses a different face backend")
            return
        if match.status == "disabled":
            self._set_decision(state, "unknown", None, None, "Enrollment memory disabled for this run")
            return
        if match.status == "no_enrollment":
            self._set_decision(state, "unknown", None, None, "No enrollment memory loaded for this backend")
            return
        if match.best_label is None or match.best_score is None:
            self._set_decision(state, "unknown", None, None, "No usable face match yet")
            return

        state.tentative_label = match.best_label
        state.tentative_score = match.best_score

        if match.best_score < self.config.face.hold_threshold:
            self._set_decision(state, "unknown", None, match.best_score, "Best match is still below the hold threshold")
            return

        if (
            match.second_label is not None
            and match.score_margin is not None
            and match.score_margin < self.config.face.match_margin
        ):
            self._set_decision(
                state,
                "hold",
                match.best_label,
                match.best_score,
                f"Need clearer separation from {match.second_label}"
            )
            return

        if match.best_score < self.config.face.match_threshold:
            self._set_decision(state, "hold", match.best_label, match.best_score, "Need a stronger match score before accepting")
            return

        state.known_labels.append(match.best_label)
        state.known_scores.append(match.best_score)
        state.strong_match_scores.setdefault(match.best_label, []).append(match.best_score)

        if state.best_seen_score is None or match.best_score > state.best_seen_score:
            state.best_seen_score = match.best_score
            state.best_seen_label = match.best_label

        winner_label, winner_average, winner_count = self._leading_evidence(state)
        if winner_label is None or winner_average is None:
            self._set_decision(state, "hold", match.best_label, match.best_score, "Collecting strong face evidence")
            return

        if winner_count >= self.config.face.min_track_face_hits:
            state.locked_label = winner_label
            state.locked_score = winner_average
            self._resolve_guest_memory_as_enrolled(state, winner_label, embedding)
            self._set_decision(
                state,
                "accepted",
                winner_label,
                winner_average,
                "Accepted after repeated strong face matches"
            )
            return

        remaining = self.config.face.min_track_face_hits - winner_count
        self._set_decision(
            state,
            "hold",
            winner_label,
            winner_average,
            f"Need {remaining} more strong sample{'s' if remaining != 1 else ''} to accept"
        )

    def _guest_memory_decision(
        self,
        *,
        state: IdentityState,
        observation: FaceObservation,
        track: PersonTrack,
        frame_index: int,
        timestamp_ms: float,
        student_match,
    ) -> GuestMemoryDecision | None:
        store = self.guest_memory_store
        if store is None or not self.config.guest_memory.enabled:
            state.guest_memory_label = None
            state.guest_memory_id = None
            state.guest_memory_status = "disabled"
            state.guest_memory_reason = "Guest memory disabled"
            state.guest_memory_needs = []
            return None
        if state.locked_label is not None:
            state.guest_memory_status = "student_locked"
            state.guest_memory_reason = "Student identity already accepted"
            state.guest_memory_needs = []
            return None
        if student_match.status == "incompatible_backend":
            state.guest_memory_status = "rejected"
            state.guest_memory_reason = "Student enrollment backend is incompatible"
            state.guest_memory_needs = []
            return None
        if (
            student_match.best_score is not None
            and student_match.best_score
            >= max(self.config.face.hold_threshold, self.config.face.match_threshold - self.config.guest_memory.student_guard_margin)
        ):
            state.guest_memory_status = "student_guard"
            state.guest_memory_reason = "Face is too close to a student identity"
            state.guest_memory_needs = []
            return None
        if state.last_liveness_status in {"spoof", "uncertain"}:
            state.guest_memory_status = "rejected"
            state.guest_memory_reason = "Liveness is not strong enough for guest memory"
            state.guest_memory_needs = []
            return None
        if state.last_face_quality_score is None:
            state.guest_memory_status = "rejected"
            state.guest_memory_reason = "No face quality score for guest memory"
            state.guest_memory_needs = []
            return None

        pose = observation.pose
        face_size = None if pose is None else pose.face_size
        usefulness = sample_usefulness(
            quality_score=state.last_face_quality_score,
            detection_score=observation.confidence,
            face_size=face_size,
            liveness_status=state.last_liveness_status,
            liveness_score=state.last_liveness_score,
            pose_bucket=None if pose is None else pose.bucket,
        )
        sample = GuestSample(
            embedding=np.asarray(observation.embedding, dtype=np.float32),
            quality_score=float(state.last_face_quality_score),
            usefulness=usefulness,
            liveness_status=state.last_liveness_status,
            liveness_score=state.last_liveness_score,
            embedding_norm=observation.embedding_norm,
            pose_bucket=None if pose is None else pose.bucket,
            face_size=face_size,
            frame_index=frame_index,
            timestamp_ms=timestamp_ms,
            source_track_id=track.track_id,
        )
        decision = store.remember(
            sample,
            embedding_backend=self.face_embedder.backend_id,
            matched_guest_id=state.guest_memory_id,
        )
        state.guest_memory_label = decision.label
        state.guest_memory_id = decision.guest_id
        state.guest_memory_score = decision.score
        state.guest_memory_strength = decision.strength
        state.guest_memory_status = decision.status
        state.guest_memory_reason = decision.reason
        state.guest_memory_needs = list(decision.needs)
        if decision.label is not None and state.decision_status in {"unknown", "hold"}:
            self._set_decision(
                state,
                "guest",
                decision.label,
                decision.score,
                decision.reason,
            )
        return decision

    def _resolve_guest_memory_as_enrolled(
        self,
        state: IdentityState,
        label: str,
        embedding: np.ndarray | None = None,
    ) -> None:
        store = self.guest_memory_store
        if store is None:
            return
        timestamp_ms = getattr(self, "_current_timestamp_ms", float(state.last_face_frame_index) * 33.333)
        resolved_guest_ids: list[str] = []
        if state.guest_memory_id is not None and store.resolve(state.guest_memory_id, label, timestamp_ms):
            resolved_guest_ids.append(state.guest_memory_id)
        if embedding is not None:
            threshold = (
                max(self.config.guest_memory.update_threshold, self.config.face.match_threshold)
                if resolved_guest_ids
                else max(
                    self.config.guest_memory.assign_threshold,
                    self.config.face.hold_threshold,
                )
            )
            for guest_id in store.resolve_matching_all(
                np.asarray(embedding, dtype=np.float32),
                self.face_embedder.backend_id,
                label,
                timestamp_ms,
                threshold=threshold,
            ):
                if guest_id not in resolved_guest_ids:
                    resolved_guest_ids.append(guest_id)
        if resolved_guest_ids:
            state.guest_memory_label = None
            state.guest_memory_id = None
            state.guest_memory_score = None
            state.guest_memory_strength = None
            state.guest_memory_status = "resolved_to_enrollment"
            state.guest_memory_reason = f"Guest profile resolved to {label}"
            state.guest_memory_needs = []

    def _update_identity(self, frame: np.ndarray, track: PersonTrack, frame_index: int) -> str:
        self._ensure_runtime_state()
        state = self._identity_state(track.track_id)

        is_enrollment_active = track.track_id in self.active_enrollment_track_ids
        if state.locked_label is not None and not is_enrollment_active:
            self._count_face_gate("locked_skip_tracks")
            self._set_decision(
                state, "accepted", state.locked_label, state.locked_score,
                "Accepted after repeated strong face matches"
            )
            return state.locked_label

        if (
            self.config.face.max_face_checks_per_track is not None
            and state.face_checks >= self.config.face.max_face_checks_per_track
            and not is_enrollment_active
        ):
            self._count_face_gate("max_face_checks_skip_tracks")
            return self._identity_display_label(state)
        if not self._should_run_face_check(state, frame_index):
            self._count_face_gate("cadence_skip_tracks")
            return self._identity_display_label(state)

        previous_face_check_frame_index = state.last_face_check_frame_index
        previous_face_check_sequence_index = state.last_face_check_sequence_index
        state.face_checks += 1
        state.last_face_check_frame_index = frame_index
        state.last_face_check_sequence_index = (
            self._identity_sequence_index
            if self._identity_sequence_source_frame_index == frame_index
            else frame_index
        )
        self._count_face_gate("face_checks_scheduled")

        # ── Two-step path: detect → antispoof → embed → variance → match ──────
        # Used when the backend supports detect_best() (currently AdaFace only)
        # and a liveness gate is active. PAD runs before AdaFace, but is advisory
        # by default because current PAD models are too noisy to own identity.
        use_twostep = (
            self.liveness_gate is not None
            and hasattr(self.face_embedder, "detect_best")
        )

        if use_twostep:
            # 1. SCRFD detect. The AdaFace backend prefers CUDA and falls
            # back to CPU through its ONNX provider list.
            self._count_face_gate("face_detect_runs")
            pre, rejection = self._detect_track_face_twostep(frame, track.bbox)
            state.last_face_rejection_reason = rejection
            if pre is None:
                return self._identity_display_label(state)

            state.last_face_confidence = pre.confidence
            state.last_face_blur_score = pre.blur_score
            state.last_face_brightness_score = pre.brightness_score
            state.last_face_bbox = pre.full_frame_bbox
            state.last_face_track_bbox = track.bbox
            state.last_face_frame_index = frame_index

            quality = self._evaluate_face_quality(
                frame,
                state,
                face_bbox=pre.full_frame_bbox,
                face_crop=pre.crop,
                landmarks=pre.landmarks,
            )
            if not quality.usable_for_liveness and not quality.usable_for_face_id:
                self._restore_face_check_marker(
                    state, previous_face_check_frame_index, previous_face_check_sequence_index
                )
                return self._identity_display_label(state)

            # 2. Optional FaceNox PAD on CPU. When enabled, it runs before
            # AdaFace so status can be displayed/recorded; blocking is opt-in.
            antispoof = None
            if quality.usable_for_liveness and self.config.liveness.antispoof_enabled:
                self._count_face_gate("antispoof_runs")
                antispoof = self.liveness_gate.check_antispoof(
                    frame, pre.full_frame_pad_bbox, track.track_id
                )
                state.last_liveness_status = antispoof.status
                state.last_liveness_score = antispoof.antispoof_score
                state.last_liveness_variance = None
                if not antispoof.is_live:
                    state.last_face_rejection_reason = _liveness_rejection_label(
                        antispoof.status,
                        antispoof.reason,
                        pre_embed=True,
                    )
                    if self.config.liveness.antispoof_blocks_identity:
                        return self._identity_display_label(state)  # AdaFace GPU skipped only in blocking mode

            if not quality.usable_for_face_id:
                self._restore_face_check_marker(
                    state, previous_face_check_frame_index, previous_face_check_sequence_index
                )
                return self._identity_display_label(state)

            # 3. AdaFace embedding on GPU. PAD failure does not block by default.
            self._count_face_gate("embed_runs")
            observation = self.face_embedder.embed_detection(pre.raw_det)  # type: ignore[attr-defined]
            state.last_face_embedding = np.array(observation.embedding, dtype=np.float32, copy=True)
            state.last_face_embedding_norm = observation.embedding_norm
            state.last_face_pose = observation.pose
            if antispoof is None or antispoof.is_live:
                state.last_face_rejection_reason = None

            if state.locked_label is not None:  # enrollment-only early return
                self._set_decision(
                    state, "accepted", state.locked_label, state.locked_score,
                    "Accepted after repeated strong face matches"
                )
                return state.locked_label

            # 4. Embedding variance gate (zero extra compute)
            self._count_face_gate("variance_runs")
            variance = self.liveness_gate.check_variance(
                observation.embedding, track.track_id,
                antispoof_score=None if antispoof is None else antispoof.antispoof_score
            )
            state.last_liveness_variance = variance.variance
            if not variance.is_live:
                state.last_liveness_status = variance.status
                state.last_face_rejection_reason = _liveness_rejection_label(
                    variance.status,
                    variance.reason,
                )
                return self._identity_display_label(state)
            if antispoof is None or antispoof.is_live:
                state.last_liveness_status = variance.status

            embedding = observation.embedding

        # ── Single-step path: unchanged behaviour for other backends ──────────
        else:
            self._count_face_gate("face_detect_runs")
            search_result = self._search_track_face(frame, track.bbox)
            state.last_face_rejection_reason = search_result.rejection_reason
            observation = search_result.observation
            if observation is None:
                return self._identity_display_label(state)

            face_x1, face_y1, face_x2, face_y2 = observation.bbox
            state.last_face_embedding = np.array(observation.embedding, dtype=np.float32, copy=True)
            state.last_face_embedding_norm = observation.embedding_norm
            state.last_face_pose = observation.pose
            state.last_face_confidence = observation.confidence
            state.last_face_blur_score = observation.blur_score
            state.last_face_brightness_score = observation.brightness_score
            state.last_face_frame_index = frame_index
            state.last_face_bbox = (face_x1, face_y1, face_x2, face_y2)
            state.last_face_track_bbox = track.bbox

            quality = self._evaluate_face_quality(
                frame,
                state,
                face_bbox=(face_x1, face_y1, face_x2, face_y2),
                face_crop=observation.crop,
                landmarks=observation.landmarks,
            )
            if not quality.usable_for_liveness and not quality.usable_for_face_id:
                self._restore_face_check_marker(
                    state, previous_face_check_frame_index, previous_face_check_sequence_index
                )
                return self._identity_display_label(state)

            if state.locked_label is not None:
                self._set_decision(
                    state, "accepted", state.locked_label, state.locked_score,
                    "Accepted after repeated strong face matches"
                )
                return state.locked_label

            if (
                self.liveness_gate is not None
                and quality.usable_for_liveness
                and self.config.liveness.antispoof_enabled
            ):
                pad_bbox = observation.pad_bbox or (face_x1, face_y1, face_x2, face_y2)
                self._count_face_gate("antispoof_runs")
                liveness = self.liveness_gate.check(
                    frame, pad_bbox,
                    observation.embedding, track.track_id
                )
                state.last_liveness_status = liveness.status
                state.last_liveness_score = liveness.antispoof_score
                state.last_liveness_variance = liveness.variance
                if not liveness.is_live:
                    state.last_face_rejection_reason = _liveness_rejection_label(
                        liveness.status,
                        liveness.reason,
                    )
                    if self.config.liveness.antispoof_blocks_identity:
                        return self._identity_display_label(state)
            elif self.liveness_gate is not None:
                self._count_face_gate("variance_runs")
                variance = self.liveness_gate.check_variance(
                    observation.embedding,
                    track.track_id,
                    antispoof_score=None,
                )
                state.last_liveness_variance = variance.variance
                if not variance.is_live:
                    state.last_liveness_status = variance.status
                    state.last_face_rejection_reason = _liveness_rejection_label(
                        variance.status,
                        variance.reason,
                    )
                    return self._identity_display_label(state)
                state.last_liveness_status = variance.status

            if not quality.usable_for_face_id:
                self._restore_face_check_marker(
                    state, previous_face_check_frame_index, previous_face_check_sequence_index
                )
                return self._identity_display_label(state)

            embedding = observation.embedding

        # ── Common: identity match (both paths converge here) ─────────────────
        match = (
            self.enrollment_store.match(
                embedding,
                self.config.face.match_threshold,
                self.face_embedder.backend_id
            )
            if self.config.face.use_enrollment_memory
            else _disabled_enrollment_match()
        )
        self._count_face_gate("match_runs")
        state.last_match_label = match.best_label
        state.last_match_score = match.best_score
        state.last_second_match_label = match.second_label
        state.last_second_match_score = match.second_score
        state.last_match_margin = match.score_margin
        state.last_match_status = match.status
        state.face_hits += 1
        self._update_decision_from_match(state, match, embedding)

        if state.locked_label is not None:
            return state.locked_label
        self._guest_memory_decision(
            state=state,
            observation=observation,
            track=track,
            frame_index=frame_index,
            timestamp_ms=getattr(self, "_current_timestamp_ms", float(frame_index) * 33.333),
            student_match=match,
        )
        return state.guest_memory_label or state.guest_label

    def _batch_process_identities(
        self,
        frame: np.ndarray,
        tracks: list[PersonTrack],
        frame_index: int,
    ) -> dict[int, str]:
        """Two-step identity pipeline with a single batched AdaFace GPU call.

        Phase 1 (CPU, per-track): SCRFD detection + PAD scoring.
        Phase 2 (GPU, one call):  AdaFace embedding for all scheduled candidates.
        Phase 3 (CPU, per-track): embedding variance gate + identity match.
        """
        labels, pending = self.begin_batched_identity_resolution(frame, tracks, frame_index)
        if pending:
            self._count_face_gate("embed_runs", len(pending))
            observations = self.face_embedder.embed_detections_batch(  # type: ignore[attr-defined]
                [candidate.pre.raw_det for candidate in pending]
            )
            self.finish_batched_identity_resolution(labels, pending, observations)
        return labels

    def begin_batched_identity_resolution(
        self,
        frame: np.ndarray,
        tracks: list[PersonTrack],
        frame_index: int,
    ) -> tuple[dict[int, str], list[_IdentityBatchCandidate]]:
        labels: dict[int, str] = {}
        pending: list[_IdentityBatchCandidate] = []

        # ── Phase 1: per-track CPU work ───────────────────────────────────────
        for track in tracks:
            state = self._identity_state(track.track_id)
            is_enrollment_active = track.track_id in self.active_enrollment_track_ids

            if state.locked_label is not None and not is_enrollment_active:
                self._count_face_gate("locked_skip_tracks")
                self._set_decision(
                    state, "accepted", state.locked_label, state.locked_score,
                    "Accepted after repeated strong face matches",
                )
                labels[track.track_id] = state.locked_label
                continue

            if (
                self.config.face.max_face_checks_per_track is not None
                and state.face_checks >= self.config.face.max_face_checks_per_track
                and not is_enrollment_active
            ):
                self._count_face_gate("max_face_checks_skip_tracks")
                labels[track.track_id] = self._identity_display_label(state)
                continue

            if not self._should_run_face_check(state, frame_index):
                self._count_face_gate("cadence_skip_tracks")
                labels[track.track_id] = self._identity_display_label(state)
                continue

            previous_face_check_frame_index = state.last_face_check_frame_index
            previous_face_check_sequence_index = state.last_face_check_sequence_index
            state.face_checks += 1
            state.last_face_check_frame_index = frame_index
            state.last_face_check_sequence_index = (
                self._identity_sequence_index
                if self._identity_sequence_source_frame_index == frame_index
                else frame_index
            )
            self._count_face_gate("face_checks_scheduled")

            self._count_face_gate("face_detect_runs")
            pre, rejection = self._detect_track_face_twostep(frame, track.bbox)
            state.last_face_rejection_reason = rejection
            if pre is None:
                labels[track.track_id] = self._identity_display_label(state)
                continue

            state.last_face_confidence = pre.confidence
            state.last_face_blur_score = pre.blur_score
            state.last_face_brightness_score = pre.brightness_score
            state.last_face_bbox = pre.full_frame_bbox
            state.last_face_track_bbox = track.bbox
            state.last_face_frame_index = frame_index

            quality = self._evaluate_face_quality(
                frame,
                state,
                face_bbox=pre.full_frame_bbox,
                face_crop=pre.crop,
                landmarks=pre.landmarks,
            )
            if not quality.usable_for_liveness and not quality.usable_for_face_id:
                self._restore_face_check_marker(
                    state, previous_face_check_frame_index, previous_face_check_sequence_index
                )
                labels[track.track_id] = self._identity_display_label(state)
                continue

            antispoof = None
            if quality.usable_for_liveness and self.config.liveness.antispoof_enabled:
                self._count_face_gate("antispoof_runs")
                antispoof = self.liveness_gate.check_antispoof(  # type: ignore[union-attr]
                    frame, pre.full_frame_pad_bbox, track.track_id,
                )
                state.last_liveness_status = antispoof.status
                state.last_liveness_score = antispoof.antispoof_score
                state.last_liveness_variance = None
                if not antispoof.is_live:
                    state.last_face_rejection_reason = _liveness_rejection_label(
                        antispoof.status,
                        antispoof.reason,
                        pre_embed=True,
                    )
                    if self.config.liveness.antispoof_blocks_identity:
                        labels[track.track_id] = self._identity_display_label(state)
                        continue

            if not quality.usable_for_face_id:
                self._restore_face_check_marker(
                    state, previous_face_check_frame_index, previous_face_check_sequence_index
                )
                labels[track.track_id] = self._identity_display_label(state)
                continue

            pending.append(_IdentityBatchCandidate(track=track, pre=pre, antispoof=antispoof, quality=quality))

        return labels, pending


    def finish_batched_identity_resolution(
        self,
        labels: dict[int, str],
        pending: list[_IdentityBatchCandidate],
        observations: list[object],
    ) -> None:
        for candidate, observation in zip(pending, observations):
            track = candidate.track
            antispoof = candidate.antispoof
            state = self._identity_state(track.track_id)
            state.last_face_embedding = np.array(observation.embedding, dtype=np.float32, copy=True)
            state.last_face_embedding_norm = getattr(observation, "embedding_norm", None)
            state.last_face_pose = observation.pose
            if antispoof is None or antispoof.is_live:
                state.last_face_rejection_reason = None

            if state.locked_label is not None:
                self._set_decision(
                    state, "accepted", state.locked_label, state.locked_score,
                    "Accepted after repeated strong face matches",
                )
                labels[track.track_id] = state.locked_label
                continue

            self._count_face_gate("variance_runs")
            variance = self.liveness_gate.check_variance(  # type: ignore[union-attr]
                observation.embedding, track.track_id,
                antispoof_score=None if antispoof is None else antispoof.antispoof_score,
            )
            state.last_liveness_variance = variance.variance
            if not variance.is_live:
                state.last_liveness_status = variance.status
                state.last_face_rejection_reason = _liveness_rejection_label(
                    variance.status,
                    variance.reason,
                )
                labels[track.track_id] = self._identity_display_label(state)
                continue
            if antispoof is None or antispoof.is_live:
                state.last_liveness_status = variance.status

            self._count_face_gate("match_runs")
            match = (
                self.enrollment_store.match(
                    observation.embedding,
                    self.config.face.match_threshold,
                    self.face_embedder.backend_id,
                )
                if self.config.face.use_enrollment_memory
                else _disabled_enrollment_match()
            )
            state.last_match_label = match.best_label
            state.last_match_score = match.best_score
            state.last_second_match_label = match.second_label
            state.last_second_match_score = match.second_score
            state.last_match_margin = match.score_margin
            state.last_match_status = match.status
            state.face_hits += 1
            self._update_decision_from_match(state, match, observation.embedding)
            if state.locked_label is None:
                self._guest_memory_decision(
                    state=state,
                    observation=observation,
                    track=track,
                    frame_index=state.last_face_frame_index,
                    timestamp_ms=getattr(self, "_current_timestamp_ms", float(state.last_face_frame_index) * 33.333),
                    student_match=match,
                )
            labels[track.track_id] = self._identity_display_label(state)

    def process_frame(
        self,
        frame: np.ndarray,
        frame_index: int,
        timestamp_ms: float,
        *,
        detector_frame: np.ndarray | None = None,
    ) -> tuple[np.ndarray, list[TrackSnapshot], list[DoorEvent]]:
        self._ensure_runtime_state()
        if self.tracker is None:
            raise RuntimeError("DoorwayPipeline tracker is disabled; use process_frame_with_tracks()")
        detect_started = perf_counter()
        tracks = self.tracker.track(detector_frame if detector_frame is not None else frame)
        detect_ms = (perf_counter() - detect_started) * 1000.0
        return self.process_frame_with_tracks(frame, frame_index, timestamp_ms, tracks, detect_ms=detect_ms)

    def process_frame_with_tracks(
        self,
        frame: np.ndarray,
        frame_index: int,
        timestamp_ms: float,
        tracks: list[PersonTrack],
        *,
        non_person_detections: list[SceneDetection] | None = None,
        detect_ms: float = 0.0,
    ) -> tuple[np.ndarray, list[TrackSnapshot], list[DoorEvent]]:
        self._ensure_runtime_state()
        tracks = self._suppress_duplicate_person_tracks(tracks)
        current_track_ids = self.prepare_identity_frame(frame_index, tracks, non_person_detections)
        self._current_timestamp_ms = float(timestamp_ms)
        if not tracks:
            track_labels = {}
            face_ms = 0.0
        else:
            face_started = perf_counter()
            if self.can_batch_identity_embeddings():
                track_labels = self._batch_process_identities(frame, tracks, frame_index)
            else:
                track_labels = {
                    track.track_id: self._update_identity(frame, track, frame_index)
                    for track in tracks
                }
            face_ms = (perf_counter() - face_started) * 1000.0
        return self.render_frame_with_resolved_identities(
            frame,
            frame_index,
            timestamp_ms,
            tracks,
            track_labels,
            detect_ms=detect_ms,
            face_ms=face_ms,
            current_track_ids=current_track_ids,
        )

    def _suppress_duplicate_person_tracks(self, tracks: list[PersonTrack]) -> list[PersonTrack]:
        if len(tracks) < 2:
            return tracks

        kept: list[PersonTrack] = []
        for track in sorted(tracks, key=self._track_duplicate_rank, reverse=True):
            if any(
                _person_tracks_overlap_same_subject(track, existing)
                or self._should_suppress_locked_identity_fragment(track, existing)
                for existing in kept
            ):
                continue
            kept.append(track)
        kept_ids = {track.track_id for track in kept}
        return [track for track in tracks if track.track_id in kept_ids]

    def _should_suppress_locked_identity_fragment(self, track: PersonTrack, existing: PersonTrack) -> bool:
        existing_state = self.identity_states.get(existing.track_id)
        track_state = self.identity_states.get(track.track_id)
        if existing_state is None or existing_state.locked_label is None:
            return False
        if track_state is not None and track_state.locked_label is not None:
            return False

        track_area = _track_box_area(track.bbox)
        existing_area = _track_box_area(existing.bbox)
        if track_area <= 0 or existing_area <= 0:
            return False
        if track_area > existing_area * 0.85:
            return False

        containment = _track_box_containment(track.bbox, existing.bbox)
        if containment < 0.72:
            return False

        return _track_box_center_inside_expanded(track.bbox, existing.bbox, expansion_ratio=0.12)

    def _track_duplicate_rank(self, track: PersonTrack) -> tuple[int, int, int, float, int]:
        state = self.identity_states.get(track.track_id)
        locked = 1 if state is not None and state.locked_label is not None else 0
        accepted = 1 if state is not None and state.decision_status == "accepted" else 0
        face_hits = 0 if state is None else int(state.face_hits)
        return (
            locked,
            accepted,
            face_hits,
            float(track.confidence),
            _track_box_area(track.bbox),
        )

    def can_batch_identity_embeddings(self) -> bool:
        return self.liveness_gate is not None and hasattr(self.face_embedder, "embed_detections_batch")

    def prepare_identity_frame(
        self,
        frame_index: int,
        tracks: list[PersonTrack],
        non_person_detections: list[SceneDetection] | None = None,
    ) -> set[int]:
        self._ensure_runtime_state()
        self._sync_enrollment_store_revision()
        self._identity_sequence_index += 1
        self._identity_sequence_source_frame_index = frame_index
        if self.tracker is not None and hasattr(self.tracker, "last_non_person_detections"):
            self.tracker.last_non_person_detections = list(non_person_detections or [])
        current_track_ids = {track.track_id for track in tracks}
        disappeared_track_ids = self.last_active_track_ids - current_track_ids
        self._remember_recent_guest_tracks(disappeared_track_ids, frame_index)
        for track_id in disappeared_track_ids:
            self.motion_last_evaluated_samples.pop(track_id, None)
            self.entry_shadow_last_evaluated_samples.pop(track_id, None)
        if disappeared_track_ids:
            self._motion_emitted_tracks = {
                key for key in self._motion_emitted_tracks if key[1] not in disappeared_track_ids
            }
        self._prune_recent_guest_tracks(frame_index)

        for track in tracks:
            self._maybe_reuse_recent_guest_state(track, frame_index)
        self._reset_frame_face_gate_counts(len(tracks))
        return current_track_ids

    def render_frame_with_resolved_identities(
        self,
        frame: np.ndarray,
        frame_index: int,
        timestamp_ms: float,
        tracks: list[PersonTrack],
        track_labels: dict[int, str],
        *,
        detect_ms: float,
        face_ms: float,
        current_track_ids: set[int],
        render_overlays: bool = True,
    ) -> tuple[np.ndarray, list[TrackSnapshot], list[DoorEvent]]:

        post_started = perf_counter()
        rendered = frame
        snapshots: list[TrackSnapshot] = []
        previous_decision_count = len(self.doorway.decisions)
        raw_events = self.doorway.update(
            tracks=tracks,
            frame_width=frame.shape[1],
            frame_height=frame.shape[0],
            frame_index=frame_index,
            timestamp_ms=timestamp_ms,
            labels=track_labels,
        )
        events = [] if self.config.camera.camera_role in {"outside_cam", "inside_cam"} else raw_events
        for event in events:
            self._record_passage_event(event)

        for track in tracks:
            label = track_labels[track.track_id]
            state = self._identity_state(track.track_id)
            display_label = label
            if state.decision_status == "hold" and state.decision_label:
                display_label = f"{state.decision_label}?"
            sample_state, sample_age_frames = self._sample_state(state, frame_index)
            face_score = state.best_seen_score if state.locked_label is not None else state.last_match_score

            snapshots.append(
                TrackSnapshot(
                    track_id=track.track_id,
                    frame_index=frame_index,
                    timestamp_ms=timestamp_ms,
                    bbox=track.bbox,
                    confidence=track.confidence,
                    label=label,
                    is_known=state.locked_label is not None,
                    candidate_label=None if state.locked_label is not None else state.last_match_label,
                    candidate_score=None if state.locked_label is not None else state.last_match_score,
                    second_candidate_label=state.last_second_match_label,
                    second_candidate_score=state.last_second_match_score,
                    candidate_margin=state.last_match_margin,
                    decision_status=state.decision_status,
                    decision_label=state.decision_label,
                    decision_score=state.decision_score,
                    decision_reason=state.decision_reason,
                    face_confidence=state.last_face_confidence,
                    face_blur_score=state.last_face_blur_score,
                    face_brightness_score=state.last_face_brightness_score,
                    face_match_score=state.last_match_score,
                    face_match_status=state.last_match_status,
                    face_rejection_reason=state.last_face_rejection_reason,
                    pose_bucket=None if state.last_face_pose is None else state.last_face_pose.bucket,
                    pose_verified=False if state.last_face_pose is None else state.last_face_pose.verified,
                    pose_yaw_deg=None if state.last_face_pose is None else state.last_face_pose.yaw_deg,
                    pose_pitch_deg=None if state.last_face_pose is None else state.last_face_pose.pitch_deg,
                    pose_roll_deg=None if state.last_face_pose is None else state.last_face_pose.roll_deg,
                    pose_face_size=None if state.last_face_pose is None else state.last_face_pose.face_size,
                    pose_reason=None if state.last_face_pose is None else state.last_face_pose.reason,
                    face_hits=state.face_hits,
                    face_checks=state.face_checks,
                    face_checks_limit=self.config.face.max_face_checks_per_track,
                    face_checks_exhausted=(
                        self.config.face.max_face_checks_per_track is not None
                        and state.face_checks >= self.config.face.max_face_checks_per_track
                    ),
                    registerable=state.last_face_embedding is not None,
                    sample_state=sample_state,
                    sample_age_frames=sample_age_frames,
                    face_bbox=state.last_face_bbox,
                    metering_face_bbox=(
                        state.last_face_bbox
                        if sample_age_frames == 0
                        else self._project_face_bbox(
                            state.last_face_bbox,
                            state.last_face_track_bbox,
                            track.bbox,
                        )
                    ),
                    embedding_backend=None if state.last_face_embedding is None else self.face_embedder.backend_id,
                    embedding=None if state.last_face_embedding is None else np.array(state.last_face_embedding, copy=True),
                    embedding_norm=state.last_face_embedding_norm,
                    liveness_status=state.last_liveness_status,
                    liveness_score=state.last_liveness_score,
                    liveness_variance=state.last_liveness_variance,
                    face_quality_score=state.last_face_quality_score,
                    face_quality_reasons=list(state.last_face_quality_reasons),
                    face_quality_metrics=dict(state.last_face_quality_metrics),
                    guest_memory_label=state.guest_memory_label,
                    guest_memory_id=state.guest_memory_id,
                    guest_memory_score=state.guest_memory_score,
                    guest_memory_strength=state.guest_memory_strength,
                    guest_memory_status=state.guest_memory_status,
                    guest_memory_reason=state.guest_memory_reason,
                    guest_memory_needs=list(state.guest_memory_needs),
                )
            )

        self.last_reconciled_entry_events = self._reconcile_entry_evidence(
            snapshots=snapshots,
            previous_decision_count=previous_decision_count,
            timestamp_ms=timestamp_ms,
            frame_width=frame.shape[1],
            frame_height=frame.shape[0],
        )
        post_ms = (perf_counter() - post_started) * 1000.0

        render_started = perf_counter()
        if render_overlays:
            for track in tracks:
                label = track_labels[track.track_id]
                state = self._identity_state(track.track_id)
                display_label = label
                if state.decision_status == "hold" and state.decision_label:
                    display_label = f"{state.decision_label}?"
                sample_state, sample_age_frames = self._sample_state(state, frame_index)
                face_score = state.best_seen_score if state.locked_label is not None else state.last_match_score
                self._draw_track(rendered, self._display_track(track), display_label, face_score=face_score)
                if state.last_face_bbox is not None and sample_age_frames == 0:
                    self._draw_face_box(
                        rendered,
                        state.last_face_bbox,
                        liveness_status=state.last_liveness_status,
                        liveness_score=state.last_liveness_score,
                    )

            for event in events:
                self._draw_event(rendered, event)

            self._draw_zones(rendered)
            self._draw_status(rendered)
        render_ms = (perf_counter() - render_started) * 1000.0

        self.last_frame_breakdown = {
            "detect_ms": round(detect_ms, 2),
            "face_ms": round(face_ms, 2),
            "post_ms": round(post_ms, 2),
            "render_ms": round(render_ms, 2),
        }
        if self._frame_face_gate_counts is not None:
            self.last_frame_breakdown.update(self._frame_face_gate_counts)
        self.last_active_track_ids = current_track_ids
        self.last_track_boxes = {track.track_id: track.bbox for track in tracks}
        self.display_track_boxes = {
            track_id: bbox
            for track_id, bbox in self.display_track_boxes.items()
            if track_id in current_track_ids
        }
        return rendered, snapshots, events

    def _display_track(self, track: PersonTrack) -> PersonTrack:
        beta = float(self.config.model.track_bbox_smoothing_beta)
        if beta >= 1.0:
            self.display_track_boxes[track.track_id] = tuple(float(v) for v in track.bbox)
            return track

        current = tuple(float(v) for v in track.bbox)
        previous = self.display_track_boxes.get(track.track_id)
        if previous is None:
            smoothed = current
        else:
            smoothed = tuple((beta * curr) + ((1.0 - beta) * prev) for curr, prev in zip(current, previous))
        self.display_track_boxes[track.track_id] = smoothed
        display_bbox = tuple(int(round(v)) for v in smoothed)
        return PersonTrack(
            track_id=track.track_id,
            bbox=display_bbox,
            confidence=track.confidence,
            class_id=track.class_id,
            class_name=track.class_name,
        )

    def process_source(
        self,
        source: str,
        output_video: str | None = None,
        events_path: str | None = None,
        display: bool = False,
        should_stop: Callable[[], bool] | None = None,
        on_frame_processed: Callable[[np.ndarray, list[TrackSnapshot], list[DoorEvent], int, float], None] | None = None,
        on_source_opened: Callable[[float, int, int, dict | None], None] | None = None,
        on_frame_timing: Callable[[int, float, float, dict | None], None] | None = None,
        on_rendered_frame: Callable[[np.ndarray, int, float], None] | None = None,
        on_tracks: Callable[[list[TrackSnapshot]], None] | None = None
    ) -> None:
        is_camera = source.isdigit()
        capture_source: int | str = int(source) if is_camera else source
        capture, capture_negotiation = self._open_capture(capture_source)
        if not capture.isOpened():
            raise RuntimeError(f"Unable to open source: {source}")

        # For live cameras, keep the driver/negotiated FPS as the nominal
        # source rate and let the freshness monitor report the actual delivered
        # frame cadence. Measuring startup bursts here can produce nonsense
        # values (e.g. draining buffered frames at hundreds of FPS) and makes
        # the UI report impossible "driver" rates.
        reported_fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        active_camera_profile = self.config.camera.active_profile()
        if active_camera_profile.forced_fps is not None:
            fps = active_camera_profile.forced_fps
        elif is_camera:
            # Read one frame to get actual frame dimensions.
            _ok, _probe = capture.read()
            if _ok and _probe is not None:
                _probe = normalize_camera_frame(_probe, self.config.camera)
                height, width = _probe.shape[:2]
            if capture_negotiation is not None and capture_negotiation.delivered_fps is not None:
                fps = capture_negotiation.delivered_fps
            elif capture_negotiation is not None and capture_negotiation.requested_fps is not None:
                fps = capture_negotiation.requested_fps
            else:
                fps = reported_fps
        else:
            fps = reported_fps

        if on_source_opened is not None:
            capture_info = None
            if capture_negotiation is not None:
                capture_negotiation.delivered_width = width
                capture_negotiation.delivered_height = height
                capture_info = asdict(capture_negotiation)
            on_source_opened(float(fps), width, height, capture_info)

        writer = None
        if output_video is not None:
            target = Path(output_video)
            target.parent.mkdir(parents=True, exist_ok=True)
            writer_target = target
        else:
            writer_target = None

        event_file = None
        if events_path is not None:
            target = Path(events_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            event_file = target.open("w", encoding="utf-8")

        import time as _wc_time
        _pipeline_wall_start = _wc_time.monotonic()

        frame_index = 0
        freshness_monitor = _FrameFreshnessMonitor()
        camera_denoiser = create_camera_denoiser(self.config.camera) if is_camera else None
        last_denoise_result: CameraDenoiseResult | None = None
        try:
            while True:
                if should_stop is not None and should_stop():
                    break

                ok, frame = capture.read()
                if not ok:
                    if frame_index == 0:
                        raise RuntimeError(f"Unable to read frames from source: {source}")
                    break
                frame_started_monotonic = cv2.getTickCount()
                if is_camera:
                    frame = normalize_camera_frame(frame, self.config.camera)
                    detector_frame = frame
                    if camera_denoiser is not None:
                        last_denoise_result = camera_denoiser.process(frame)
                        detector_frame = last_denoise_result.frame
                else:
                    detector_frame = None

                # Wall-clock timestamp: immune to driver FPS lies.
                timestamp_ms = (_wc_time.monotonic() - _pipeline_wall_start) * 1000.0
                freshness_metrics = freshness_monitor.update(
                    detector_frame if detector_frame is not None else frame,
                    timestamp_ms,
                )

                if writer is None and writer_target is not None:
                    frame_height, frame_width = frame.shape[:2]
                    writer = cv2.VideoWriter(
                        str(writer_target),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        fps,
                        (frame_width, frame_height)
                    )

                rendered, snapshots, frame_events = self.process_frame(
                    frame,
                    frame_index,
                    timestamp_ms,
                    detector_frame=detector_frame,
                )
                if event_file is not None:
                    for event in frame_events:
                        event_file.write(json.dumps(asdict(event)) + "\n")
                if on_frame_processed is not None:
                    on_frame_processed(rendered, snapshots, frame_events, frame_index, timestamp_ms)
                else:
                    if on_rendered_frame is not None:
                        on_rendered_frame(rendered, frame_index, timestamp_ms)
                    if on_tracks is not None:
                        on_tracks(snapshots)

                if writer is not None:
                    writer.write(rendered)
                if display:
                    cv2.imshow("SmartCampus Doorway", rendered)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                if on_frame_timing is not None:
                    elapsed_ms = ((cv2.getTickCount() - frame_started_monotonic) / cv2.getTickFrequency()) * 1000.0
                    timing_payload = dict(freshness_metrics or {})
                    if self.last_frame_breakdown:
                        timing_payload.update(self.last_frame_breakdown)
                    if last_denoise_result is not None:
                        timing_payload["camera_denoise_active"] = last_denoise_result.active
                        timing_payload["camera_denoise_metric"] = round(last_denoise_result.metric, 3)
                        timing_payload["camera_denoise_ms"] = round(last_denoise_result.processing_ms, 2)
                    on_frame_timing(frame_index, timestamp_ms, elapsed_ms, timing_payload or None)
                frame_index += 1
        finally:
            capture.release()
            if writer is not None:
                writer.release()
            if event_file is not None:
                event_file.close()
            if display:
                cv2.destroyAllWindows()

    def _open_capture(self, source: int | str) -> tuple[cv2.VideoCapture, CaptureNegotiation | None]:
        return open_video_capture(source, self.config.camera)

    @staticmethod
    def _put_text_plate(
        frame: np.ndarray,
        lines: list[str],
        anchor: tuple[int, int],
        font_scale: float,
        thickness: int,
        *,
        color: tuple[int, int, int] = (245, 248, 250),
        background: tuple[int, int, int] = (20, 24, 28),
    ) -> None:
        if not lines:
            return
        height, width = frame.shape[:2]
        line_sizes = [
            cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
            for line in lines
        ]
        pad_x = max(8, int(round(9 * font_scale)))
        pad_y = max(6, int(round(8 * font_scale)))
        gap = max(5, int(round(7 * font_scale)))
        text_width = max(size[0] for size in line_sizes)
        text_height = max(size[1] for size in line_sizes)
        plate_width = text_width + pad_x * 2
        plate_height = text_height * len(lines) + gap * (len(lines) - 1) + pad_y * 2
        x = min(max(0, int(anchor[0])), max(0, width - plate_width - 1))
        y = min(max(0, int(anchor[1])), max(0, height - plate_height - 1))
        roi = frame[y : y + plate_height, x : x + plate_width]
        overlay = roi.copy()
        cv2.rectangle(overlay, (0, 0), (plate_width, plate_height), background, -1)
        cv2.addWeighted(overlay, 0.78, roi, 0.22, 0, dst=roi)
        baseline_y = y + pad_y + text_height
        for index, line in enumerate(lines):
            line_y = baseline_y + index * (text_height + gap)
            cv2.putText(
                frame,
                line,
                (x + pad_x, line_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                color,
                thickness,
                cv2.LINE_AA,
            )

    @staticmethod
    def _overlay_scale(frame: np.ndarray) -> float:
        if len(frame.shape) < 2:
            return 1.0
        height, width = frame.shape[:2]
        return max(1.15, min(2.6, max(float(width), float(height)) / 1120.0))

    def _draw_track(self, frame: np.ndarray, track: PersonTrack, label: str, *, face_score: float | None = None) -> None:
        x1, y1, x2, y2 = track.bbox
        scale = self._overlay_scale(frame)
        line_thickness = max(2, int(round(2 * scale)))
        text_thickness = max(2, int(round(1.4 * scale)))
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 255), line_thickness)
        det_str = f"det:{track.confidence:.2f}" if track.confidence is not None else "det:?"
        id_str = f"id:{face_score:.2f}" if face_score is not None else "id:--"
        self._put_text_plate(
            frame,
            [f"{label} #{track.track_id}", f"{det_str}  {id_str}"],
            (x1, y1 - int(round(86 * scale))),
            font_scale=0.84 * scale,
            thickness=text_thickness
        )

    def _draw_face_box(
        self,
        frame: np.ndarray,
        face_bbox: tuple[int, int, int, int],
        *,
        liveness_status: str = "disabled",
        liveness_score: float | None = None,
    ) -> None:
        x1, y1, x2, y2 = face_bbox
        # Box color: green = live, red = spoof, amber = uncertain, teal = disabled/warmup
        if liveness_status == "live":
            box_color = (30, 200, 60)    # green (BGR)
        elif liveness_status == "spoof":
            box_color = (30, 30, 220)    # red (BGR)
        elif liveness_status == "uncertain":
            box_color = (35, 165, 235)   # amber (BGR)
        else:
            box_color = (255, 80, 80)    # teal — disabled / warming up
        scale = self._overlay_scale(frame)
        line_thickness = max(2, int(round(2 * scale)))
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, line_thickness)

        # Label: "live: 99.8%", "spoof: 99.0%", or "uncertain: 42.0%"
        if liveness_score is not None and liveness_status in {"live", "spoof", "uncertain"}:
            if liveness_status == "live":
                label = f"live: {liveness_score * 100:.1f}%"
                background = (24, 34, 28)
            elif liveness_status == "spoof":
                # show spoof confidence = 1 - live_score
                label = f"spoof: {(1.0 - liveness_score) * 100:.1f}%"
                background = (36, 22, 24)
            else:
                label = f"uncertain: {liveness_score * 100:.1f}%"
                background = (42, 34, 20)
            self._put_text_plate(
                frame,
                [label],
                (x1, max(int(round(22 * scale)), y1 - int(round(6 * scale)))),
                font_scale=0.62 * scale,
                thickness=max(1, int(round(scale))),
                background=background,
            )

    def _draw_scene_detection(self, frame: np.ndarray, detection: SceneDetection) -> None:
        x1, y1, x2, y2 = detection.bbox
        scale = self._overlay_scale(frame)
        line_thickness = max(2, int(round(2 * scale)))
        cv2.rectangle(frame, (x1, y1), (x2, y2), (190, 120, 40), line_thickness)
        label = detection.class_name or f"class:{detection.class_id}" if detection.class_id is not None else "object"
        conf = f"{detection.confidence:.2f}" if detection.confidence is not None else "?"
        track = f" #{detection.track_id}" if detection.track_id is not None else ""
        self._put_text_plate(
            frame,
            [f"{label}{track} {conf}"],
            (x1, max(int(round(36 * scale)), y1 - int(round(10 * scale)))),
            font_scale=0.68 * scale,
            thickness=max(2, int(round(2 * scale)))
        )

    def _draw_zones(self, frame: np.ndarray) -> None:
        pass  # zone boundary lines removed — not needed for benchmark review

    def _draw_status(self, frame: np.ndarray) -> None:
        pass  # occupancy overlay removed — shown in the UI event stream instead

    def _record_passage_event(self, event: DoorEvent) -> None:
        if not hasattr(self, "passage_counts"):
            self.passage_counts = {}
        if not hasattr(self, "total_passage_count"):
            self.total_passage_count = 0
        key = (event.direction, event.label)
        self.passage_counts[key] = self.passage_counts.get(key, 0) + 1
        self.total_passage_count += 1

    def _reconcile_entry_evidence(
        self,
        *,
        snapshots: list[TrackSnapshot],
        previous_decision_count: int,
        timestamp_ms: float,
        frame_width: int,
        frame_height: int,
    ) -> list[ReconciledEntryEvent]:
        lock = getattr(self, "_reconciler_lock", None)
        if lock is None:
            lock = threading.RLock()
            self._reconciler_lock = lock
        with lock:
            updated: list[ReconciledEntryEvent] = []
            camera_role = self.config.camera.camera_role
            if camera_role == "standalone":
                for decision in self.doorway.decisions[previous_decision_count:]:
                    hypothesis = self._entry_hypothesis_from_passage_decision(decision)
                    if hypothesis is None:
                        continue
                    event = self.entry_reconciler.add_entry_hypothesis(hypothesis)
                    if event is not None:
                        updated.append(event)
            if camera_role == "outside_cam":
                for snapshot in snapshots:
                    prediction = self._motion_prediction_from_snapshot(
                        snapshot,
                        frame_width=frame_width,
                        frame_height=frame_height,
                    )
                    if prediction is None or prediction.label != "outside_approach":
                        continue
                    key = (camera_role, snapshot.track_id, prediction.label)
                    if key in self._motion_emitted_tracks:
                        continue
                    self._motion_emitted_tracks.add(key)
                    hypothesis = self._entry_hypothesis_from_motion(snapshot, prediction)
                    event = self.entry_reconciler.add_entry_hypothesis(hypothesis)
                    if event is not None:
                        updated.append(event)
            if camera_role == "inside_cam":
                for snapshot in snapshots:
                    prediction = self._motion_prediction_from_snapshot(
                        snapshot,
                        frame_width=frame_width,
                        frame_height=frame_height,
                    )
                    if prediction is None or prediction.label != "inside_arrival_away":
                        continue
                    observation = self._motion_arrival_observation(snapshot, prediction)
                    updated.extend(self.entry_reconciler.observe_doorway_arrival(observation))
            updated.extend(self.entry_reconciler.expire_stale(timestamp_ms))
            self.entry_reconciler.prune_stale_events(timestamp_ms)
            return updated

    def _motion_prediction_from_snapshot(
        self,
        snapshot: TrackSnapshot,
        *,
        frame_width: int,
        frame_height: int,
    ):
        if self.motion_classifier is None or self.motion_scene is None:
            return None
        state = self.doorway.states.get(snapshot.track_id)
        minimum = max(4, self.config.doorway.passage_min_track_frames)
        if state is None or len(state.samples) < minimum:
            return None
        sample_count = int(getattr(state, "sample_count_total", len(state.samples)))
        previous_count = self.motion_last_evaluated_samples.get(snapshot.track_id, 0)
        if (
            previous_count
            and sample_count - previous_count < self.config.doorway.motion_classifier_interval_frames
        ):
            return None
        self.motion_last_evaluated_samples[snapshot.track_id] = sample_count

        role = self.config.camera.camera_role
        scene_role = "hall_facing" if role == "outside_cam" else "inside_facing"
        camera = next(
            (item for item in self.motion_scene.cameras if item.role == scene_role),
            self.motion_scene.camera,
        )
        samples = list(state.samples)
        timestamps = [float(item.timestamp_ms) for item in samples]
        duration_ms = timestamps[-1] - timestamps[0] if len(timestamps) >= 2 else 0.0
        effective_fps = ((len(timestamps) - 1) * 1000.0 / duration_ms) if duration_ms > 0 else 10.0
        frames = []
        for index, item in enumerate(samples):
            frames.append(
                {
                    "frame_index": index,
                    "timestamp_ms": float(item.timestamp_ms),
                    "track_id": snapshot.track_id,
                    "bbox_xyxy": [
                        round((item.cx - (item.width * 0.5)) * frame_width),
                        round((item.cy - (item.height * 0.5)) * frame_height),
                        round((item.cx + (item.width * 0.5)) * frame_width),
                        round((item.cy + (item.height * 0.5)) * frame_height),
                    ],
                    "visible_fraction": 1.0,
                }
            )
        sample = {
            "label": "unknown",
            "frames": frames,
            "params": {
                "camera_role": scene_role,
                "frame_width": frame_width,
                "frame_height": frame_height,
                "fps": effective_fps,
                "fov_deg": camera.fov_deg,
                "vfov_deg": camera.vfov_deg,
                "camera_x": camera.position[0],
                "camera_y": camera.position[1],
                "camera_height": camera.position[2],
                "camera_yaw_deg": camera.yaw_deg,
                "camera_pitch_deg": camera.pitch_deg,
                "door_center_x": self.motion_scene.door.center[0],
                "door_width": self.motion_scene.door.width,
                "entry_commit_y": self.motion_scene.entry_commit_y,
            },
        }
        prediction = self.motion_classifier.predict(sample)
        self.last_motion_prediction = {
            "track_id": snapshot.track_id,
            "frame_index": snapshot.frame_index,
            "sample_count": sample_count,
            "effective_fps": round(effective_fps, 3),
            "label": prediction.label,
            "raw_label": prediction.raw_label,
            "confidence": round(prediction.confidence, 6),
            "reason": prediction.reason,
        }
        return prediction

    def _entry_hypothesis_from_motion(self, snapshot: TrackSnapshot, prediction) -> EntryHypothesis:
        identity_key = identity_key_from_snapshot(
            decision_label=snapshot.decision_label if snapshot.decision_status == "accepted" else None,
            guest_memory_id=snapshot.guest_memory_id,
            label=snapshot.label,
        )
        return EntryHypothesis(
            camera_id=self._reconciler_camera_id(),
            track_id=snapshot.track_id,
            timestamp_ms=snapshot.timestamp_ms,
            frame_index=snapshot.frame_index,
            confidence=prediction.confidence,
            identity_key=identity_key,
            label=snapshot.decision_label or snapshot.label,
            evidence=prediction.reason,
            source="paired_motion",
        )

    def _motion_arrival_observation(self, snapshot: TrackSnapshot, prediction) -> PresenceObservation:
        identity_key = identity_key_from_snapshot(
            decision_label=snapshot.decision_label if snapshot.decision_status == "accepted" else None,
            guest_memory_id=snapshot.guest_memory_id,
            label=snapshot.label,
        )
        return PresenceObservation(
            camera_id=self._reconciler_camera_id(),
            camera_role="inside_cam",
            timestamp_ms=snapshot.timestamp_ms,
            frame_index=snapshot.frame_index,
            confidence=prediction.confidence,
            identity_key=identity_key,
            label=snapshot.decision_label or snapshot.label,
            track_id=snapshot.track_id,
            evidence=prediction.reason,
            doorway_arrival=True,
        )

    def _inside_entry_shadow_confirms(
        self,
        snapshot: TrackSnapshot,
        *,
        frame_width: int,
        frame_height: int,
    ) -> bool:
        doorway = self.config.doorway
        if not doorway.entry_shadow_enabled:
            return True
        if self.entry_shadow_model is None or self.entry_shadow_scene is None:
            return False
        state = self.doorway.states.get(snapshot.track_id)
        if state is None or len(state.samples) < doorway.passage_min_track_frames:
            return False
        sample_count = int(getattr(state, "sample_count_total", len(state.samples)))
        previous_count = self.entry_shadow_last_evaluated_samples.get(snapshot.track_id, 0)
        if previous_count and sample_count - previous_count < doorway.entry_classifier_interval_frames:
            return False
        self.entry_shadow_last_evaluated_samples[snapshot.track_id] = sample_count

        from .entry_classifier import (
            evaluate_inside_entry_confirmation,
            features_from_sample,
        )

        camera = next(
            (item for item in self.entry_shadow_scene.cameras if item.role == "inside_facing"),
            self.entry_shadow_scene.camera,
        )
        samples = list(state.samples)
        timestamps = [float(item.timestamp_ms) for item in samples]
        duration_ms = timestamps[-1] - timestamps[0] if len(timestamps) >= 2 else 0.0
        effective_fps = ((len(timestamps) - 1) * 1000.0 / duration_ms) if duration_ms > 0 else 10.0
        frames = []
        for index, item in enumerate(samples):
            x1 = round((item.cx - (item.width * 0.5)) * frame_width)
            y1 = round((item.cy - (item.height * 0.5)) * frame_height)
            x2 = round((item.cx + (item.width * 0.5)) * frame_width)
            y2 = round((item.cy + (item.height * 0.5)) * frame_height)
            frames.append(
                {
                    "frame_index": index,
                    "timestamp_ms": float(item.timestamp_ms),
                    "track_id": snapshot.track_id,
                    "bbox_xyxy": [x1, y1, x2, y2],
                    "visible_fraction": 1.0,
                }
            )
        sample = {
            "label": "unknown",
            "frames": frames,
            "params": {
                "frame_width": frame_width,
                "frame_height": frame_height,
                "fps": effective_fps,
                "fov_deg": 80.0,
                "camera_x": camera.position[0],
                "camera_y": camera.position[1],
                "camera_height": camera.position[2],
                "camera_yaw_deg": camera.yaw_deg,
                "camera_pitch_deg": camera.pitch_deg,
                "door_center_x": self.entry_shadow_scene.door.center[0],
                "door_width": self.entry_shadow_scene.door.width,
                "entry_commit_y": self.entry_shadow_scene.entry_commit_y,
            },
        }
        features = features_from_sample(sample, frame_width=frame_width, frame_height=frame_height)
        input_name = self.entry_shadow_model.get_inputs()[0].name
        outputs = self.entry_shadow_model.run(None, {input_name: features.reshape(1, -1).astype(np.float32)})
        probability_output = next(
            np.asarray(output)
            for output in outputs
            if np.asarray(output).ndim == 2 and np.asarray(output).shape[1] >= 2
        )
        probability = float(probability_output[0, 1])
        confirmation = evaluate_inside_entry_confirmation(
            probability,
            features,
            probability_threshold=doorway.entry_probability_threshold,
            min_visible_tail_ratio=doorway.entry_min_visible_tail_ratio,
            min_peak_area_fraction=doorway.entry_min_peak_area_fraction,
        )
        self.last_entry_shadow_confirmation = {
            "track_id": snapshot.track_id,
            "frame_index": snapshot.frame_index,
            "sample_count": sample_count,
            "effective_fps": round(effective_fps, 3),
            "confirmed": confirmation.confirmed,
            "probability": round(confirmation.probability, 6),
            "visible_tail_ratio": round(confirmation.visible_tail_ratio, 6),
            "peak_area": round(confirmation.peak_area, 6),
            "size_committed": confirmation.size_committed,
            "floor_last_commit_margin": round(confirmation.floor_last_commit_margin, 6),
            "reason": confirmation.reason,
        }
        return confirmation.confirmed

    def _entry_hypothesis_from_active_snapshot(self, snapshot: TrackSnapshot) -> EntryHypothesis | None:
        state = self.doorway.states.get(snapshot.track_id)
        if state is None or len(state.samples) < self.config.doorway.passage_min_track_frames:
            return None
        decision_key = (snapshot.track_id, -1, "active_pending", 0.45)
        if decision_key in self._reconciled_decision_keys:
            return None
        self._reconciled_decision_keys.add(decision_key)
        identity_key = identity_key_from_snapshot(
            decision_label=snapshot.decision_label if snapshot.decision_status == "accepted" else None,
            guest_memory_id=snapshot.guest_memory_id,
            label=snapshot.label,
        )
        return EntryHypothesis(
            camera_id=self._reconciler_camera_id(),
            track_id=snapshot.track_id,
            timestamp_ms=snapshot.timestamp_ms,
            frame_index=snapshot.frame_index,
            confidence=0.45,
            identity_key=identity_key,
            label=snapshot.decision_label or snapshot.label,
            evidence="coherent outside doorway track; awaiting inside-camera arrival",
        )

    def _has_matching_provisional_entry(self, identity_key: str | None) -> bool:
        if identity_key is None:
            return False
        return any(
            event.status == "provisional" and event.identity_key == identity_key
            for event in self.entry_reconciler.events.values()
        )

    def _entry_hypothesis_from_passage_decision(self, decision: object) -> EntryHypothesis | None:
        direction = getattr(decision, "direction", None)
        reason = str(getattr(decision, "reason", ""))
        confidence = float(getattr(decision, "confidence", 0.0) or 0.0)
        if direction != "entry":
            return None
        track_id = int(getattr(decision, "track_id", -1))
        if track_id < 0:
            return None
        decision_key = (
            track_id,
            int(getattr(decision, "frame_index", -1)),
            str(direction or "pending"),
            round(confidence, 3),
        )
        if decision_key in self._reconciled_decision_keys:
            return None
        self._reconciled_decision_keys.add(decision_key)

        identity_state = self.identity_states.get(track_id)
        identity_key = None
        label = None
        if identity_state is not None:
            label = self._identity_display_label(identity_state)
            identity_key = identity_key_from_snapshot(
                decision_label=identity_state.locked_label or identity_state.decision_label,
                guest_memory_id=identity_state.guest_memory_id,
                label=label,
            )

        confidence = max(0.70, confidence)

        return EntryHypothesis(
            camera_id=self._reconciler_camera_id(),
            track_id=track_id,
            timestamp_ms=float(getattr(decision, "timestamp_ms", 0.0) or 0.0),
            frame_index=int(getattr(decision, "frame_index", -1)),
            confidence=confidence,
            identity_key=identity_key,
            label=label,
            evidence=reason,
        )

    def _presence_observation_from_snapshot(
        self,
        snapshot: TrackSnapshot,
        *,
        frame_width: int,
        frame_height: int,
        require_doorway_arrival: bool,
    ) -> PresenceObservation | None:
        identity_key = identity_key_from_snapshot(
            decision_label=snapshot.decision_label if snapshot.decision_status == "accepted" else None,
            guest_memory_id=snapshot.guest_memory_id,
            label=snapshot.label,
        )
        if identity_key is None:
            return None
        confidence = self._presence_confidence(snapshot)
        if confidence <= 0.0:
            return None
        doorway_arrival = self._snapshot_is_doorway_arrival(
            snapshot,
            frame_width=frame_width,
            frame_height=frame_height,
        )
        if require_doorway_arrival and not doorway_arrival:
            return None
        return PresenceObservation(
            camera_id=self._reconciler_camera_id(),
            camera_role=self.config.camera.camera_role,
            timestamp_ms=float(snapshot.timestamp_ms),
            frame_index=int(snapshot.frame_index),
            confidence=confidence,
            identity_key=identity_key,
            label=snapshot.decision_label or snapshot.label,
            track_id=snapshot.track_id,
            evidence=(
                f"doorway_arrival; {snapshot.decision_reason}"
                if doorway_arrival
                else f"generic_presence; {snapshot.decision_reason}"
            ),
            doorway_arrival=doorway_arrival,
        )

    def _presence_observation_from_passage_decision(self, decision: object) -> PresenceObservation | None:
        direction = getattr(decision, "direction", None)
        if direction not in {"entry", None}:
            return None
        confidence = float(getattr(decision, "confidence", 0.0) or 0.0)
        if direction is None and confidence < 0.45:
            return None
        track_id = int(getattr(decision, "track_id", -1))
        if track_id < 0:
            return None
        identity_state = self.identity_states.get(track_id)
        if identity_state is None:
            return None
        label = self._identity_display_label(identity_state)
        identity_key = identity_key_from_snapshot(
            decision_label=identity_state.locked_label or identity_state.decision_label,
            guest_memory_id=identity_state.guest_memory_id,
            label=label,
        )
        if identity_key is None:
            return None
        identity_confidence = self._identity_state_presence_confidence(identity_state)
        if identity_confidence <= 0.0:
            return None
        return PresenceObservation(
            camera_id=self._reconciler_camera_id(),
            camera_role=self.config.camera.camera_role,
            timestamp_ms=float(getattr(decision, "timestamp_ms", 0.0) or 0.0),
            frame_index=int(getattr(decision, "frame_index", -1)),
            confidence=min(1.0, max(identity_confidence, 0.72) * max(0.72, confidence)),
            identity_key=identity_key,
            label=label,
            track_id=track_id,
            evidence=f"inside doorway decision; {getattr(decision, 'reason', '')}",
            doorway_arrival=True,
        )

    def _snapshot_is_doorway_arrival(self, snapshot: TrackSnapshot, *, frame_width: int, frame_height: int) -> bool:
        x1, y1, x2, y2 = snapshot.bbox
        width = max(1.0, float(x2 - x1))
        height = max(1.0, float(y2 - y1))
        area_fraction = (width * height) / max(1.0, float(frame_width * frame_height))
        margin = self.config.doorway.passage_edge_margin
        touches_edge = (
            x1 <= frame_width * margin
            or y1 <= frame_height * margin
            or x2 >= frame_width * (1.0 - margin)
            or y2 >= frame_height * (1.0 - margin)
        )
        near_area = area_fraction >= max(0.01, self.config.doorway.passage_near_area_fraction * 0.65)
        final_area = area_fraction >= max(0.01, self.config.doorway.passage_min_final_area_fraction * 0.55)
        return final_area or (touches_edge and near_area)

    def _presence_confidence(self, snapshot: TrackSnapshot) -> float:
        if snapshot.is_known or snapshot.decision_status == "accepted":
            return max(0.92, float(snapshot.decision_score or snapshot.face_match_score or 0.0))
        if snapshot.guest_memory_id is not None and snapshot.guest_memory_status in {"matched", "updated", "held"}:
            return max(0.78, float(snapshot.guest_memory_score or 0.0))
        return 0.0

    def _identity_state_presence_confidence(self, state: IdentityState) -> float:
        if state.locked_label is not None or state.decision_status == "accepted":
            return max(0.92, float(state.decision_score or state.last_match_score or state.locked_score or 0.0))
        if state.guest_memory_id is not None and state.guest_memory_status in {"matched", "updated", "held"}:
            return max(0.78, float(state.guest_memory_score or 0.0))
        return 0.0

    def _reconciler_camera_id(self) -> str:
        room_id = self.config.camera.room_id.strip() or "default_room"
        return f"{room_id}:{self.config.camera.camera_role}"

    def _draw_event(self, frame: np.ndarray, event: DoorEvent) -> None:
        scale = self._overlay_scale(frame)
        action = "ENTERED" if event.direction == "entry" else "LEFT"
        count = getattr(self, "passage_counts", {}).get((event.direction, event.label), 1)
        total = getattr(self, "total_passage_count", event.occupancy)
        self._put_text_plate(
            frame,
            [f"{action}: {event.label}", f"{event.direction} count: {count}  total: {total}"],
            (int(round(20 * scale)), int(round(65 * scale))),
            font_scale=0.76 * scale,
            thickness=max(2, int(round(2 * scale))),
            color=(245, 248, 250),
            background=(22, 42, 32) if event.direction == "entry" else (42, 30, 22),
        )
