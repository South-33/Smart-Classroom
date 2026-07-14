from __future__ import annotations

from types import SimpleNamespace
import time

import numpy as np

from smartcampus.adaptive_exposure import (
    AdaptiveExposureController,
    _weighted_quantile,
    create_adaptive_exposure_controller,
)
from smartcampus.config import AdaptiveExposureConfig, CameraProfile


def _profile(**overrides: object) -> CameraProfile:
    values = {
        "enabled": True,
        "update_interval_seconds": 0.0,
        "subject_hold_seconds": 0.0,
        **overrides,
    }
    config = AdaptiveExposureConfig(**values)
    return CameraProfile(
        uvc_controls={"exposure_time_absolute": 150},
        adaptive_exposure=config,
    )


def _wait_for_write(writes: list[tuple[int, str, int]]) -> None:
    deadline = time.monotonic() + 0.5
    while not writes and time.monotonic() < deadline:
        time.sleep(0.005)


def test_face_region_outranks_bright_scene() -> None:
    frame = np.full((200, 300, 3), 245, dtype=np.uint8)
    frame[40:100, 110:170] = 45
    snapshot = SimpleNamespace(bbox=(80, 25, 200, 195), face_bbox=(110, 40, 170, 100))
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(2, _profile(), setter=lambda *args: writes.append(args))

    telemetry = controller.observe(frame, [snapshot], now=1.0)
    _wait_for_write(writes)
    controller.close()

    assert telemetry["adaptive_exposure_source"] == "face"
    assert telemetry["adaptive_exposure_roi_count"] == 1
    assert writes[0][2] > 150


def test_person_head_region_is_used_before_face_detection() -> None:
    frame = np.full((200, 300, 3), 220, dtype=np.uint8)
    frame[20:90, 110:190] = 55
    snapshot = SimpleNamespace(bbox=(90, 20, 210, 195), face_bbox=None)
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(0, _profile(), setter=lambda *args: writes.append(args))

    telemetry = controller.observe(frame, [snapshot], now=1.0)
    _wait_for_write(writes)
    controller.close()

    assert telemetry["adaptive_exposure_source"] == "person"
    assert writes[0][2] > 150


def test_stale_face_box_falls_back_to_current_person_head() -> None:
    frame = np.full((200, 300, 3), 220, dtype=np.uint8)
    frame[20:90, 110:190] = 55
    snapshot = SimpleNamespace(
        bbox=(90, 20, 210, 195),
        face_bbox=(10, 10, 40, 40),
        sample_age_frames=3,
    )
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(0, _profile(), setter=lambda *args: writes.append(args))

    telemetry = controller.observe(frame, [snapshot], now=1.0)
    _wait_for_write(writes)
    controller.close()

    assert telemetry["adaptive_exposure_source"] == "person"
    assert writes[0][2] > 150


def test_bright_empty_scene_reduces_exposure() -> None:
    frame = np.full((180, 320, 3), 250, dtype=np.uint8)
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(0, _profile(), setter=lambda *args: writes.append(args))

    telemetry = controller.observe(frame, [], now=1.0)
    _wait_for_write(writes)
    controller.close()

    assert telemetry["adaptive_exposure_source"] == "scene"
    assert writes[0][2] < 150


def test_subject_evidence_preempts_recent_scene_metering() -> None:
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(0, _profile(update_interval_seconds=0.5), setter=lambda *args: writes.append(args))
    bright_scene = np.full((240, 320, 3), 240, dtype=np.uint8)
    dark_subject = np.full((240, 320, 3), 35, dtype=np.uint8)
    snapshot = SimpleNamespace(
        bbox=(100, 40, 220, 230),
        face_bbox=(130, 50, 190, 120),
        sample_age_frames=0,
    )

    controller.observe(bright_scene, [], now=1.0)
    scene_telemetry = controller.telemetry()
    subject_telemetry = controller.observe(dark_subject, [snapshot], now=1.05)
    controller.close()

    assert scene_telemetry["adaptive_exposure_source"] == "scene"
    assert subject_telemetry["adaptive_exposure_source"] == "face"
    assert subject_telemetry["adaptive_exposure_measured_luma"] == 35.0


def test_weighted_subject_quantile_favors_darker_useful_subject() -> None:
    assert _weighted_quantile([50.0, 140.0, 180.0], [10.0, 10.0, 10.0], 0.35) == 140.0
    assert _weighted_quantile([50.0, 180.0], [30.0, 10.0], 0.35) == 50.0


def test_fast_profile_corrects_underexposure_in_one_command() -> None:
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        _profile(
            face_target_luma=140,
            filter_speed=1.0,
            min_step_ratio=0.05,
            max_step_ratio=20.0,
        ),
        setter=lambda *args: writes.append(args),
    )
    frame = np.full((200, 300, 3), 50, dtype=np.uint8)
    snapshot = SimpleNamespace(
        bbox=(80, 25, 200, 195),
        face_bbox=(110, 40, 170, 100),
        sample_age_frames=0,
    )

    controller.observe(frame, [snapshot], now=1.0)
    _wait_for_write(writes)
    controller.close()

    assert writes == [(0, "exposure_time_absolute", 400)]


def test_backlit_face_ignores_clipped_background_when_subject_is_dark() -> None:
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        _profile(
            face_target_luma=140,
            filter_speed=1.0,
            min_step_ratio=0.05,
            max_step_ratio=20.0,
            clipped_fraction_limit=0.12,
            clipped_step_ratio=0.82,
            face_meter_percentile=25.0,
        ),
        setter=lambda *args: writes.append(args),
    )
    frame = np.full((200, 300, 3), 250, dtype=np.uint8)
    frame[55:100, 115:165] = 42
    snapshot = SimpleNamespace(
        bbox=(80, 25, 200, 195),
        face_bbox=(110, 40, 170, 110),
        sample_age_frames=0,
    )

    telemetry = controller.observe(frame, [snapshot], now=1.0)
    _wait_for_write(writes)
    controller.close()

    assert telemetry["adaptive_exposure_source"] == "face"
    assert telemetry["adaptive_exposure_measured_luma"] == 42.0
    assert telemetry["adaptive_exposure_clipped_fraction"] > 0.12
    assert writes == [(0, "exposure_time_absolute", 400)]


def test_fast_profile_corrects_scene_overexposure_in_one_command() -> None:
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        _profile(
            scene_target_luma=110,
            filter_speed=1.0,
            min_step_ratio=0.05,
            max_step_ratio=20.0,
        ),
        setter=lambda *args: writes.append(args),
    )

    controller.observe(np.full((200, 300, 3), 250, dtype=np.uint8), [], now=1.0)
    _wait_for_write(writes)
    controller.close()

    assert writes == [(0, "exposure_time_absolute", 66)]


def test_fast_profile_uses_darkest_valid_subject() -> None:
    controller = AdaptiveExposureController(
        0,
        _profile(
            face_target_luma=140,
            filter_speed=1.0,
            min_step_ratio=0.05,
            max_step_ratio=20.0,
            multi_subject_quantile=0.0,
        ),
        setter=lambda *_args: None,
    )
    frame = np.full((200, 300, 3), 220, dtype=np.uint8)
    frame[40:100, 40:100] = 45
    frame[40:100, 200:260] = 150
    snapshots = [
        SimpleNamespace(
            bbox=(20, 20, 120, 195),
            face_bbox=(40, 40, 100, 100),
            sample_age_frames=0,
        ),
        SimpleNamespace(
            bbox=(180, 20, 280, 195),
            face_bbox=(200, 40, 260, 100),
            sample_age_frames=0,
        ),
    ]

    telemetry = controller.observe(frame, snapshots, now=1.0)
    controller.close()

    assert telemetry["adaptive_exposure_roi_count"] == 2
    assert telemetry["adaptive_exposure_measured_luma"] == 45.0
    assert telemetry["adaptive_exposure_requested_exposure"] == 400


def test_configured_camera_exposure_is_controller_start_value() -> None:
    profile = _profile()
    profile.uvc_controls["exposure_time_absolute"] = 173
    controller = AdaptiveExposureController(0, profile, setter=lambda *_args: None)

    assert controller.telemetry()["adaptive_exposure_exposure"] == 173
    controller.close()


def test_profile_availability_controls_runtime_controller_creation() -> None:
    unavailable = _profile()
    assert create_adaptive_exposure_controller(0, unavailable) is None

    available = _profile()
    available.adaptive_exposure.available = True
    available.adaptive_exposure.enabled = False
    controller = create_adaptive_exposure_controller(0, available)

    assert controller is not None
    assert controller.telemetry()["adaptive_exposure_enabled"] is False
    controller.set_enabled(True)
    assert controller.telemetry()["adaptive_exposure_enabled"] is True
    controller.close()
