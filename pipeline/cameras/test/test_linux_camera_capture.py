from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np

from pipeline.cameras import linux_camera_capture as camera_capture
from pipeline.cameras.linux_camera_capture import gstreamer_mjpeg_pipeline


class _FakeCapture:
    def __init__(self) -> None:
        self.released = False
        self.settings: list[tuple[int, float]] = []

    def isOpened(self) -> bool:
        return True

    def set(self, key: int, value: float) -> bool:
        self.settings.append((int(key), float(value)))
        return True

    def get(self, key: int) -> float:
        if key == cv2.CAP_PROP_FOURCC:
            return float(cv2.VideoWriter_fourcc(*"YUYV"))
        if key == cv2.CAP_PROP_FPS:
            return 30.0
        return 0.0

    def release(self) -> None:
        self.released = True


def test_mjpeg_pipeline_decodes_directly_to_bgr_without_redundant_converter() -> None:
    pipeline = gstreamer_mjpeg_pipeline(3, 1920, 1080, 30)

    assert "image/jpeg,width=1920,height=1080,framerate=30/1" in pipeline
    assert "jpegdec max-threads=4 ! video/x-raw,format=BGR !" in pipeline
    assert "videoconvert" not in pipeline
    assert "appsink drop=true max-buffers=1 sync=false" in pipeline


def test_native_yuyv_reopens_after_failed_probe_without_expanding_read_budget(monkeypatch) -> None:
    captures = [_FakeCapture(), _FakeCapture()]
    created: list[_FakeCapture] = []
    probe_attempts: list[int] = []
    frames = [None, np.full((1080, 1920, 2), 64, dtype=np.uint8)]
    sleeps: list[float] = []

    def video_capture(*_args):
        capture = captures[len(created)]
        created.append(capture)
        return capture

    def probe(_capture, attempts: int = 6):
        probe_attempts.append(int(attempts))
        return frames[len(probe_attempts) - 1]

    monkeypatch.setattr(camera_capture.cv2, "VideoCapture", video_capture)
    monkeypatch.setattr(camera_capture, "_probe", probe)
    monkeypatch.setattr(camera_capture, "apply_v4l2_controls", lambda *_args: None)
    monkeypatch.setattr(camera_capture, "require_arducam_superspeed", lambda *_args: None)
    monkeypatch.setattr(camera_capture.time, "sleep", lambda seconds: sleeps.append(float(seconds)))

    config = SimpleNamespace(
        profile_id="outside",
        active_profile=lambda: SimpleNamespace(),
    )
    opened = camera_capture.open_linux_camera(2, config, native_yuyv=True)

    assert opened is not None
    capture, frame, info = opened
    assert capture is created[1]
    assert frame.shape == (1080, 1920, 2)
    assert info["pixel_format"] == "YUYV/uint8/HWC2"
    assert probe_attempts == [2, 2]
    assert sum(probe_attempts) == 4
    assert created[0].released is True
    assert created[1].released is False
    assert sleeps == [camera_capture._NATIVE_YUYV_REOPEN_DELAY_SECONDS]


def test_native_yuyv_skips_bgr_fallback_when_disallowed(monkeypatch) -> None:
    calls: list[tuple[object, ...]] = []

    class ClosedCapture:
        def isOpened(self) -> bool:
            return False

        def release(self) -> None:
            return None

    def video_capture(*args):
        calls.append(args)
        return ClosedCapture()

    monkeypatch.setattr(camera_capture.cv2, "VideoCapture", video_capture)
    monkeypatch.setattr(camera_capture, "apply_v4l2_controls", lambda *_args: None)
    monkeypatch.setattr(camera_capture, "require_arducam_superspeed", lambda *_args: None)
    monkeypatch.setattr(camera_capture.time, "sleep", lambda _seconds: None)

    config = SimpleNamespace(
        profile_id="outside",
        active_profile=lambda: SimpleNamespace(),
    )
    opened = camera_capture.open_linux_camera(
        2,
        config,
        native_yuyv=True,
        allow_bgr_fallback=False,
    )

    assert opened is None
    # Only the V4L2 native YUYV attempt(s) should run; never the GStreamer BGR fallback pipeline.
    assert all(not isinstance(args[0], str) for args in calls if args)
