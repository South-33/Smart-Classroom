from __future__ import annotations

from dataclasses import dataclass
import sys

import cv2
import numpy as np

from pipeline.production.config import CameraConfig


@dataclass(slots=True)
class CaptureNegotiation:
    requested_backend: str | None = None
    delivered_backend: str | None = None
    delivered_width: int | None = None
    delivered_height: int | None = None
    delivered_fps: float | None = None
    delivered_fourcc: str | None = None


def frame_has_signal(frame: np.ndarray | None) -> bool:
    return bool(
        frame is not None
        and frame.size
        and (frame.max() > 4 or frame.mean() > 1.0)
    )


def normalize_camera_frame(frame: np.ndarray, camera: CameraConfig) -> np.ndarray:
    profile = camera.active_profile()
    if profile.flip_vertical and profile.flip_horizontal:
        return cv2.flip(frame, -1)
    if profile.flip_vertical:
        return cv2.flip(frame, 0)
    if profile.flip_horizontal:
        return cv2.flip(frame, 1)
    return frame


def open_video_capture(
    source: int | str,
    camera: CameraConfig | None = None,
) -> tuple[cv2.VideoCapture, CaptureNegotiation | None]:
    """Small portable capture helper; Linux production uses its native path."""
    if isinstance(source, str):
        return cv2.VideoCapture(source), None
    config = CameraConfig() if camera is None else camera
    if sys.platform.startswith("linux"):
        from pipeline.production.cameras.linux_camera_capture import open_linux_camera

        opened = open_linux_camera(source, config)
        if opened is None:
            return cv2.VideoCapture(), None
        capture, _first_frame, info = opened
        return capture, CaptureNegotiation(
            requested_backend=str(info.get("requested_backend") or "") or None,
            delivered_backend=str(info.get("delivered_backend") or "") or None,
            delivered_width=int(info.get("delivered_width") or 0) or None,
            delivered_height=int(info.get("delivered_height") or 0) or None,
            delivered_fps=float(info.get("delivered_fps") or 0.0) or None,
            delivered_fourcc=str(info.get("delivered_fourcc") or "") or None,
        )

    profile = config.active_profile()
    backend_values = {
        "MSMF": getattr(cv2, "CAP_MSMF", None),
        "DSHOW": getattr(cv2, "CAP_DSHOW", None),
        "DEFAULT": None,
    }
    for backend_name in profile.preferred_backend_order:
        backend = backend_values.get(backend_name)
        capture = (
            cv2.VideoCapture(source)
            if backend is None
            else cv2.VideoCapture(source, backend)
        )
        if not capture.isOpened():
            capture.release()
            continue
        if profile.fps is not None:
            capture.set(cv2.CAP_PROP_FPS, profile.fps)
        for width, height in profile.preferred_resolutions:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            ok, frame = capture.read()
            if ok and frame_has_signal(frame):
                actual_height, actual_width = frame.shape[:2]
                return capture, CaptureNegotiation(
                    requested_backend=backend_name,
                    delivered_backend=backend_name,
                    delivered_width=actual_width,
                    delivered_height=actual_height,
                    delivered_fps=float(capture.get(cv2.CAP_PROP_FPS) or 0.0) or None,
                )
        capture.release()
    return cv2.VideoCapture(), None
