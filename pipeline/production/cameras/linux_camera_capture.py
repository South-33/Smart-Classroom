"""Lightweight Linux camera opening for isolated Jetson reader processes."""
from __future__ import annotations

import logging
import shutil
import subprocess
import time
from typing import Any

import cv2
import numpy as np

from pipeline.production.cameras.camera_controls import require_arducam_superspeed


logger = logging.getLogger(__name__)

_NATIVE_YUYV_OPEN_ATTEMPTS = 2
_NATIVE_YUYV_PROBES_PER_OPEN = 2
_NATIVE_YUYV_REOPEN_DELAY_SECONDS = 0.05


def frame_has_signal(frame: np.ndarray | None) -> bool:
    if frame is None or not frame.size:
        return False
    signal = frame[..., 0] if frame.ndim == 3 and frame.shape[2] == 2 else frame
    return bool(signal.max() > 4 or signal.mean() > 1.0)


def normalize_frame(frame: np.ndarray, camera_cfg: Any) -> np.ndarray:
    profile = camera_cfg.active_profile()
    if profile.flip_vertical and profile.flip_horizontal:
        return cv2.flip(frame, -1)
    if profile.flip_vertical:
        return cv2.flip(frame, 0)
    if profile.flip_horizontal:
        return cv2.flip(frame, 1)
    return frame


def _fourcc(value: float | int | None) -> str | None:
    code = int(value or 0)
    if code <= 0:
        return None
    text = "".join(chr((code >> (8 * shift)) & 0xFF) for shift in range(4)).strip("\x00 ")
    return text or None


def _format_control(value: int | float | bool) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    return ("%f" % float(value)).rstrip("0").rstrip(".")


def apply_v4l2_controls(camera_index: int, camera_cfg: Any) -> None:
    profile = camera_cfg.active_profile()
    if not profile.uvc_controls:
        return
    executable = shutil.which("v4l2-ctl")
    if not executable:
        return
    controls = ",".join(
        f"{name}={_format_control(value)}"
        for name, value in profile.uvc_controls.items()
        if str(name).strip()
    )
    if not controls:
        return
    try:
        subprocess.run(
            [executable, "--device", f"/dev/video{camera_index}", "--set-ctrl", controls],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
    except Exception as exc:
        logger.debug("Unable to apply camera %s V4L2 controls: %s", camera_index, exc)


def _probe(capture: cv2.VideoCapture, attempts: int = 6) -> np.ndarray | None:
    for _ in range(attempts):
        ok, frame = capture.read()
        if ok and frame_has_signal(frame):
            return frame
    return None


def _capture_info(
    *,
    backend: str,
    profile_id: str,
    capture: cv2.VideoCapture,
    frame: np.ndarray,
    requested_fourcc: str | None,
    requested_width: int,
    requested_height: int,
    requested_fps: float,
) -> dict[str, Any]:
    return {
        "requested_backend": backend,
        "delivered_backend": backend,
        "requested_fourcc": requested_fourcc,
        "delivered_fourcc": (
            requested_fourcc
            if backend == "GSTREAMER"
            else _fourcc(capture.get(cv2.CAP_PROP_FOURCC)) or requested_fourcc
        ),
        "requested_width": requested_width,
        "requested_height": requested_height,
        "delivered_width": int(frame.shape[1]),
        "delivered_height": int(frame.shape[0]),
        "requested_fps": float(requested_fps),
        "delivered_fps": float(capture.get(cv2.CAP_PROP_FPS) or requested_fps),
        "profile_id": profile_id,
    }


def gstreamer_mjpeg_pipeline(
    camera_index: int,
    width: int,
    height: int,
    fps: int,
) -> str:
    return (
        f"v4l2src device=/dev/video{camera_index} io-mode=2 ! "
        f"image/jpeg,width={int(width)},height={int(height)},framerate={int(fps)}/1 ! "
        "jpegdec max-threads=4 ! video/x-raw,format=BGR ! "
        "appsink drop=true max-buffers=1 sync=false"
    )


def _open_gstreamer(camera_index: int, camera_cfg: Any) -> tuple[cv2.VideoCapture, np.ndarray, dict[str, Any]] | None:
    profile = camera_cfg.active_profile()
    for width, height in profile.preferred_resolutions:
        fps_values = (profile.forced_fps,) if profile.forced_fps is not None else profile.preferred_fps
        for fps_value in fps_values:
            fps = max(1, int(round(float(fps_value))))
            pipeline = gstreamer_mjpeg_pipeline(camera_index, width, height, fps)
            previous_log_level = cv2.getLogLevel() if hasattr(cv2, "getLogLevel") else None
            try:
                # OpenCV emits a native warning because live appsinks are not
                # seekable. Position is irrelevant for camera capture, and all
                # actionable open/probe failures are handled below.
                if hasattr(cv2, "setLogLevel"):
                    cv2.setLogLevel(getattr(cv2, "LOG_LEVEL_ERROR", 2))
                capture = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
            finally:
                if previous_log_level is not None:
                    cv2.setLogLevel(previous_log_level)
            if not capture.isOpened():
                capture.release()
                continue
            frame = _probe(capture, attempts=4)
            if frame is None:
                capture.release()
                continue
            apply_v4l2_controls(camera_index, camera_cfg)
            return capture, frame, _capture_info(
                backend="GSTREAMER",
                profile_id=camera_cfg.profile_id,
                capture=capture,
                frame=frame,
                requested_fourcc="MJPG",
                requested_width=int(width),
                requested_height=int(height),
                requested_fps=float(fps),
            )
    return None


def open_linux_camera(
    camera_index: int,
    camera_cfg: Any,
    *,
    native_yuyv: bool = False,
) -> tuple[cv2.VideoCapture, np.ndarray, dict[str, Any]] | None:
    """Open a configured Linux camera and return a validated first frame."""
    require_arducam_superspeed(camera_index)
    profile = camera_cfg.active_profile()
    apply_v4l2_controls(camera_index, camera_cfg)
    if native_yuyv:
        # Keep the existing four-read startup budget, but split it across two
        # capture opens. A transient UVC/USB protocol failure can wedge one
        # stream instance; repeatedly reading that same handle cannot recover
        # it, while a bounded reopen can. This is startup-only and never adds
        # work to the live capture loop.
        for open_attempt in range(1, _NATIVE_YUYV_OPEN_ATTEMPTS + 1):
            capture = cv2.VideoCapture(camera_index, cv2.CAP_V4L2)
            if capture.isOpened():
                capture.set(cv2.CAP_PROP_CONVERT_RGB, 0)
                capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 2)
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
                capture.set(cv2.CAP_PROP_FPS, 30.0)
                apply_v4l2_controls(camera_index, camera_cfg)
                frame = _probe(capture, attempts=_NATIVE_YUYV_PROBES_PER_OPEN)
                if (
                    frame is not None
                    and frame.shape == (1080, 1920, 2)
                    and frame.dtype == np.uint8
                ):
                    info = _capture_info(
                        backend="V4L2",
                        profile_id=camera_cfg.profile_id,
                        capture=capture,
                        frame=frame,
                        requested_fourcc="YUYV",
                        requested_width=1920,
                        requested_height=1080,
                        requested_fps=30.0,
                    )
                    info["pixel_format"] = "YUYV/uint8/HWC2"
                    return capture, frame, info
            capture.release()
            if open_attempt < _NATIVE_YUYV_OPEN_ATTEMPTS:
                logger.warning(
                    "Camera %s raw YUYV probe failed on open %d/%d; reopening",
                    camera_index,
                    open_attempt,
                    _NATIVE_YUYV_OPEN_ATTEMPTS,
                )
                time.sleep(_NATIVE_YUYV_REOPEN_DELAY_SECONDS)
        logger.warning(
            "Camera %s could not negotiate qualified raw 1920x1080 YUYV; using BGR capture",
            camera_index,
        )
    if profile.prefer_mjpeg and profile.gstreamer_mjpeg_decode:
        opened = _open_gstreamer(camera_index, camera_cfg)
        if opened is not None:
            return opened
        logger.warning(
            "Camera %s could not open GStreamer MJPEG decode; using native V4L2",
            camera_index,
        )

    backend_names = [
        name
        for name in profile.preferred_backend_order
        if name in {"V4L2", "DEFAULT"}
    ] or ["V4L2", "DEFAULT"]
    for backend_name in backend_names:
        backend = cv2.CAP_V4L2 if backend_name == "V4L2" else None
        capture = (
            cv2.VideoCapture(camera_index, backend)
            if backend is not None
            else cv2.VideoCapture(camera_index)
        )
        if not capture.isOpened():
            capture.release()
            continue
        if profile.prefer_mjpeg:
            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 2)
        fps_values = (profile.forced_fps,) if profile.forced_fps is not None else profile.preferred_fps
        for width, height in profile.preferred_resolutions:
            for fps_value in fps_values:
                fps = float(fps_value)
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
                capture.set(cv2.CAP_PROP_FPS, fps)
                apply_v4l2_controls(camera_index, camera_cfg)
                frame = _probe(capture, attempts=4)
                if frame is None:
                    continue
                return capture, frame, _capture_info(
                    backend=backend_name,
                    profile_id=camera_cfg.profile_id,
                    capture=capture,
                    frame=frame,
                    requested_fourcc="MJPG" if profile.prefer_mjpeg else None,
                    requested_width=int(width),
                    requested_height=int(height),
                    requested_fps=fps,
                )
        capture.release()
    return None
