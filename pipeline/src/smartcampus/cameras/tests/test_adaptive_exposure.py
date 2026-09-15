from __future__ import annotations

from types import SimpleNamespace
import time

import numpy as np

from smartcampus.cameras.adaptive_exposure import (
    AdaptiveExposureController,
    _inside_metering_regions,
    _linear_quantile,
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


def _inside_profile(**overrides: object) -> CameraProfile:
    config = AdaptiveExposureConfig(
        enabled=True,
        control_name="gain",
        initial_exposure=0,
        min_exposure=0,
        max_exposure=100,
        shutter_control_name="exposure_time_absolute",
        min_shutter_exposure=1,
        target_shutter_exposure=100,
        extended_shutter_exposure=150,
        max_shutter_exposure=200,
        person_target_luma=120,
        face_target_luma=120,
        scene_target_luma=105,
        deadband_luma=8,
        update_interval_seconds=0.0,
        multi_subject_quantile=0.35,
        person_meter_percentile=55.0,
        scene_meter_percentile=25.0,
        control_response_offset=63.0,
        post_write_settle_seconds=0.0,
        **overrides,
    )
    return CameraProfile(
        role="inside_cam",
        uvc_controls={"gain": 0, "exposure_time_absolute": 100},
        adaptive_exposure=config,
    )


def _wait_for_write(writes: list[tuple[int, str, int]], count: int = 1) -> None:
    deadline = time.monotonic() + 0.5
    while len(writes) < count and time.monotonic() < deadline:
        time.sleep(0.005)


def _torso_pose(
    left_shoulder: tuple[float, float],
    right_shoulder: tuple[float, float],
    left_hip: tuple[float, float],
    right_hip: tuple[float, float],
) -> tuple[tuple[float, float, float], ...]:
    points = [(0.0, 0.0, 0.0)] * 17
    for index, point in zip(
        (5, 6, 11, 12),
        (left_shoulder, right_shoulder, left_hip, right_hip),
    ):
        points[index] = (point[0], point[1], 0.9)
    return tuple(points)


def _firmware_low_light_profile(
    exposure: int = 150,
    *,
    active: bool = False,
    entry_hold_seconds: float = 0.0,
) -> CameraProfile:
    profile = _profile(
        face_target_luma=140,
        person_target_luma=130,
        scene_target_luma=110,
        filter_speed=1.0,
        min_step_ratio=0.05,
        max_step_ratio=20.0,
        firmware_low_light_available=True,
        firmware_low_light_probe_interval_seconds=0.0,
        firmware_low_light_min_dwell_seconds=0.0,
        firmware_low_light_entry_hold_seconds=entry_hold_seconds,
    )
    profile.uvc_controls.update(
        {
            "exposure_time_absolute": exposure,
            "auto_exposure": 0 if active else 1,
            "backlight_compensation": 1 if active else 0,
        }
    )
    return profile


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
    assert telemetry["adaptive_exposure_control_name"] == "exposure_time_absolute"
    assert telemetry["adaptive_exposure_shutter_control_name"] == "exposure_time_absolute"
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


def test_hot_path_update_does_not_serialize_telemetry() -> None:
    frame = np.full((120, 160, 3), 35, dtype=np.uint8)
    snapshot = SimpleNamespace(bbox=(40, 10, 120, 118), face_bbox=None)
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        _profile(),
        setter=lambda *args: writes.append(args),
    )

    def unexpected_telemetry() -> dict[str, object]:
        raise AssertionError("hot-path update must not serialize telemetry")

    controller.telemetry = unexpected_telemetry  # type: ignore[method-assign]
    controller.update(frame, [snapshot], now=1.0)
    _wait_for_write(writes)
    controller.close()

    assert writes


def test_overexposed_zero_based_gain_reaches_zero_then_shortens_shutter() -> None:
    profile = _profile(
        control_name="gain",
        initial_exposure=2,
        min_exposure=0,
        max_exposure=100,
        shutter_control_name="exposure_time_absolute",
        min_shutter_exposure=20,
        target_shutter_exposure=250,
        max_shutter_exposure=313,
        face_target_luma=105,
        person_target_luma=95,
        scene_target_luma=95,
        filter_speed=1.0,
        min_step_ratio=0.5,
        max_step_ratio=2.0,
        post_write_settle_seconds=0.0,
    )
    profile.uvc_controls = {"gain": 2, "exposure_time_absolute": 250}
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(0, profile, setter=lambda *args: writes.append(args))
    bright = np.full((120, 160, 3), 255, dtype=np.uint8)

    controller.observe(bright, [], now=1.0)
    _wait_for_write(writes, count=1)
    controller.observe(bright, [], now=2.0)
    _wait_for_write(writes, count=2)
    controller.observe(bright, [], now=3.0)
    _wait_for_write(writes, count=3)
    controller.close()

    assert writes[:2] == [(0, "gain", 1), (0, "gain", 0)]
    assert writes[2][1] == "exposure_time_absolute"
    assert writes[2][2] < 250


def test_overexposed_integer_shutter_reaches_physical_minimum() -> None:
    profile = _profile(
        control_name="gain",
        initial_exposure=0,
        min_exposure=0,
        max_exposure=100,
        shutter_control_name="exposure_time_absolute",
        min_shutter_exposure=1,
        target_shutter_exposure=250,
        max_shutter_exposure=313,
        scene_target_luma=95,
        filter_speed=1.0,
        min_step_ratio=0.75,
        max_step_ratio=1.22,
        post_write_settle_seconds=0.0,
    )
    profile.uvc_controls = {"gain": 0, "exposure_time_absolute": 2}
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(0, profile, setter=lambda *args: writes.append(args))

    controller.observe(np.full((120, 160, 3), 255, dtype=np.uint8), [], now=1.0)
    _wait_for_write(writes)
    controller.close()

    assert writes == [(0, "exposure_time_absolute", 1)]


def test_stale_face_box_falls_back_to_current_person_head() -> None:
    frame = np.full((200, 300, 3), 220, dtype=np.uint8)
    frame[20:90, 110:190] = 55
    snapshot = SimpleNamespace(
        bbox=(90, 20, 210, 195),
        face_bbox=(10, 10, 40, 40),
        face_age_frames=3,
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


def test_inside_room_brightens_even_when_windows_are_clipped() -> None:
    frame = np.full((200, 300, 3), 255, dtype=np.uint8)
    # About one third of the metered room is dark enough to put p25 below the
    # target while most of the rest is a fully blown window.
    frame[20:80, 30:270] = 55
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        _profile(
            scene_target_luma=105,
            scene_meter_percentile=25.0,
            clipped_fraction_limit=0.25,
            ignore_scene_clipping=True,
            filter_speed=1.0,
            darken_filter_speed=1.0,
            min_step_ratio=0.25,
            max_step_ratio=4.0,
        ),
        setter=lambda *args: writes.append(args),
    )

    telemetry = controller.observe(frame, [], now=1.0)
    _wait_for_write(writes)
    controller.close()

    assert telemetry["adaptive_exposure_source"] == "scene"
    assert telemetry["adaptive_exposure_clipped_fraction"] > 0.25
    assert telemetry["adaptive_exposure_measured_luma"] < 105
    assert writes[0][2] > 150


def test_subject_hold_mode_keeps_last_subject_setting_when_scene_empties() -> None:
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        _profile(
            metering_mode="subject_hold",
            face_target_luma=100,
            person_target_luma=100,
            filter_speed=1.0,
            min_step_ratio=0.05,
            max_step_ratio=20.0,
            post_write_settle_seconds=0.0,
        ),
        setter=lambda *args: writes.append(args),
    )
    face = np.full((180, 320, 3), 50, dtype=np.uint8)
    snapshot = SimpleNamespace(
        bbox=(100, 20, 220, 175),
        face_bbox=(130, 30, 190, 95),
        face_age_frames=0,
    )

    controller.observe(face, [snapshot], now=1.0)
    _wait_for_write(writes)
    held = controller.observe(np.full_like(face, 240), [], now=2.0)
    controller.close()

    assert writes == [(0, "exposure_time_absolute", 300)]
    assert held["adaptive_exposure_source"] == "subject_hold"
    assert held["adaptive_exposure_exposure"] == 300


def test_scene_metering_excludes_tracked_person_pixels() -> None:
    frame = np.full((200, 300, 3), 100, dtype=np.uint8)
    frame[20:190, 70:230] = 10
    snapshot = SimpleNamespace(
        bbox=(70, 20, 230, 190),
        face_bbox=(120, 30, 180, 90),
        face_age_frames=0,
    )
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        _profile(
            metering_mode="scene",
            scene_target_luma=100,
            deadband_luma=2,
            post_write_settle_seconds=0.0,
        ),
        setter=lambda *args: writes.append(args),
    )

    telemetry = controller.observe(frame, [snapshot], now=1.0)
    controller.close()

    assert telemetry["adaptive_exposure_source"] == "scene"
    assert telemetry["adaptive_exposure_measured_luma"] == 100.0
    assert writes == []


def test_subject_evidence_preempts_recent_scene_metering() -> None:
    clock = [1.0]
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        _profile(update_interval_seconds=0.5, post_write_settle_seconds=0.0),
        setter=lambda *args: writes.append(args),
        clock=lambda: clock[0],
    )
    bright_scene = np.full((240, 320, 3), 240, dtype=np.uint8)
    dark_subject = np.full((240, 320, 3), 35, dtype=np.uint8)
    snapshot = SimpleNamespace(
        bbox=(100, 40, 220, 230),
        face_bbox=(130, 50, 190, 120),
        face_age_frames=0,
    )

    controller.observe(bright_scene, [], now=1.0)
    _wait_for_write(writes)
    scene_telemetry = controller.telemetry()
    clock[0] = 1.05
    subject_telemetry = controller.observe(dark_subject, [snapshot], now=1.05)
    controller.close()

    assert scene_telemetry["adaptive_exposure_source"] == "scene"
    assert subject_telemetry["adaptive_exposure_source"] == "face"
    assert subject_telemetry["adaptive_exposure_measured_luma"] == 35.0


def test_subject_quantile_interpolates_instead_of_switching_winners() -> None:
    assert _linear_quantile([50.0, 180.0], 0.5) == 115.0
    assert _linear_quantile([50.0, 140.0, 180.0], 0.35) == 113.0


def test_fast_profile_corrects_underexposure_in_one_command() -> None:
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        _profile(
            face_target_luma=140,
            person_target_luma=140,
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
        face_age_frames=0,
    )

    controller.observe(frame, [snapshot], now=1.0)
    _wait_for_write(writes)
    controller.close()

    assert writes == [(0, "exposure_time_absolute", 400)]


def test_calibrated_response_power_corrects_gamma_encoded_luma_in_one_command() -> None:
    writes: list[tuple[int, str, int]] = []
    profile = _profile(
        face_target_luma=100,
        person_target_luma=100,
        filter_speed=1.0,
        min_step_ratio=0.05,
        max_step_ratio=20.0,
        exposure_response_power=2.0,
    )
    profile.uvc_controls["exposure_time_absolute"] = 50
    controller = AdaptiveExposureController(0, profile, setter=lambda *args: writes.append(args))
    frame = np.full((200, 300, 3), 50, dtype=np.uint8)
    snapshot = SimpleNamespace(
        bbox=(80, 25, 200, 195),
        face_bbox=(110, 40, 170, 100),
        face_age_frames=0,
    )

    controller.observe(frame, [snapshot], now=1.0)
    _wait_for_write(writes)
    controller.close()

    assert writes == [(0, "exposure_time_absolute", 200)]


def test_calibrated_zero_based_gain_offset_reaches_target_in_one_command() -> None:
    writes: list[tuple[int, str, int]] = []
    profile = _profile(
        control_name="gain",
        initial_exposure=0,
        min_exposure=0,
        max_exposure=100,
        shutter_control_name="exposure_time_absolute",
        min_shutter_exposure=1,
        target_shutter_exposure=80,
        max_shutter_exposure=80,
        face_target_luma=105,
        person_target_luma=105,
        filter_speed=1.0,
        min_step_ratio=0.05,
        max_step_ratio=20.0,
        control_response_offset=63.0,
    )
    profile.uvc_controls = {"gain": 0, "exposure_time_absolute": 80}
    controller = AdaptiveExposureController(0, profile, setter=lambda *args: writes.append(args))
    frame = np.full((200, 300, 3), 62, dtype=np.uint8)
    snapshot = SimpleNamespace(
        bbox=(80, 25, 200, 195),
        face_bbox=(110, 40, 170, 100),
        face_age_frames=0,
    )

    controller.observe(frame, [snapshot], now=1.0)
    _wait_for_write(writes)
    controller.close()

    assert writes == [(0, "gain", 44)]


def test_inside_camera_spends_motion_safe_shutter_then_gain_before_emergency_shutter() -> None:
    writes: list[tuple[int, str, int]] = []
    profile = _profile(
        control_name="gain",
        initial_exposure=0,
        min_exposure=0,
        max_exposure=100,
        shutter_control_name="exposure_time_absolute",
        min_shutter_exposure=1,
        target_shutter_exposure=100,
        max_shutter_exposure=200,
        scene_target_luma=115,
        filter_speed=1.0,
        min_step_ratio=0.05,
        max_step_ratio=20.0,
        control_response_offset=63.0,
        post_write_settle_seconds=0.0,
    )
    profile.uvc_controls = {"gain": 0, "exposure_time_absolute": 80}
    controller = AdaptiveExposureController(
        0, profile, setter=lambda *args: writes.append(args)
    )
    dark = np.full((180, 320, 3), 10, dtype=np.uint8)

    controller.observe(dark, [], now=1.0)
    _wait_for_write(writes)
    assert writes == [(0, "exposure_time_absolute", 100)]

    controller.set_current_control("exposure_time_absolute", 100)
    controller.observe(dark, [], now=2.0)
    _wait_for_write(writes, 2)
    assert writes[1] == (0, "gain", 100)

    controller.set_current_control("gain", 100)
    controller.observe(dark, [], now=3.0)
    _wait_for_write(writes, 3)
    controller.close()

    assert writes[2][1] == "exposure_time_absolute"
    assert 100 < writes[2][2] <= 200


def test_inside_camera_spends_extended_shutter_before_gain() -> None:
    writes: list[tuple[int, str, int]] = []
    profile = _profile(
        control_name="gain",
        initial_exposure=0,
        min_exposure=0,
        max_exposure=100,
        shutter_control_name="exposure_time_absolute",
        min_shutter_exposure=1,
        target_shutter_exposure=100,
        extended_shutter_exposure=150,
        max_shutter_exposure=200,
        scene_target_luma=115,
        filter_speed=1.0,
        min_step_ratio=0.05,
        max_step_ratio=20.0,
        control_response_offset=63.0,
        post_write_settle_seconds=0.0,
    )
    profile.uvc_controls = {"gain": 0, "exposure_time_absolute": 80}
    controller = AdaptiveExposureController(
        0, profile, setter=lambda *args: writes.append(args)
    )
    dark = np.full((180, 320, 3), 10, dtype=np.uint8)

    controller.observe(dark, [], now=1.0)
    _wait_for_write(writes)
    # Shutter climbs straight past the old motion-safe target to the extended
    # bound before any gain is spent.
    assert writes == [(0, "exposure_time_absolute", 150)]

    controller.set_current_control("exposure_time_absolute", 150)
    controller.observe(dark, [], now=2.0)
    _wait_for_write(writes, 2)
    assert writes[1] == (0, "gain", 100)

    controller.set_current_control("gain", 100)
    controller.observe(dark, [], now=3.0)
    _wait_for_write(writes, 3)
    controller.close()

    # Only after gain is exhausted may the shutter enter the emergency range.
    assert writes[2][1] == "exposure_time_absolute"
    assert 150 < writes[2][2] <= 200


def test_inside_bounded_controller_moves_shutter_without_one_shot_gain_jump() -> None:
    writes: list[tuple[int, str, int]] = []
    profile = _profile(
        control_name="gain",
        initial_exposure=0,
        min_exposure=0,
        max_exposure=100,
        shutter_control_name="exposure_time_absolute",
        min_shutter_exposure=1,
        target_shutter_exposure=100,
        extended_shutter_exposure=150,
        max_shutter_exposure=200,
        scene_target_luma=126,
        control_response_offset=63.0,
        ignore_scene_clipping=True,
        filter_speed=1.0,
        darken_filter_speed=1.0,
        min_step_ratio=0.8,
        max_step_ratio=1.25,
        post_write_settle_seconds=0.0,
    )
    profile.uvc_controls = {"gain": 0, "exposure_time_absolute": 100}
    controller = AdaptiveExposureController(
        0,
        profile,
        setter=lambda *args: writes.append(args),
    )

    telemetry = controller.observe(
        np.full((120, 160, 3), 50, dtype=np.uint8),
        [],
        now=1.0,
    )
    _wait_for_write(writes)
    controller.close()

    # A severe dark reading can move only one bounded shutter step. It must
    # not turn one noisy observation into a simultaneous shutter+gain jump.
    assert writes == [(0, "exposure_time_absolute", 125)]
    assert telemetry["adaptive_exposure_requested_exposure"] == 0


def test_inside_bounded_controller_honors_reversal_hold() -> None:
    writes: list[tuple[int, str, int]] = []
    profile = _profile(
        control_name="gain",
        initial_exposure=0,
        min_exposure=0,
        max_exposure=100,
        shutter_control_name="exposure_time_absolute",
        min_shutter_exposure=1,
        target_shutter_exposure=100,
        extended_shutter_exposure=150,
        max_shutter_exposure=200,
        scene_target_luma=120,
        control_response_offset=63.0,
        ignore_scene_clipping=True,
        filter_speed=1.0,
        darken_filter_speed=1.0,
        min_step_ratio=0.8,
        max_step_ratio=1.25,
        direction_hold_seconds=2.0,
        post_write_settle_seconds=0.0,
    )
    profile.uvc_controls = {"gain": 0, "exposure_time_absolute": 100}
    controller = AdaptiveExposureController(
        0,
        profile,
        setter=lambda *args: writes.append(args),
    )

    controller.observe(np.full((120, 160, 3), 60, dtype=np.uint8), [], now=1.0)
    _wait_for_write(writes)
    first_write_count = len(writes)
    first_shutter = controller.telemetry()["adaptive_exposure_shutter_exposure"]
    assert isinstance(first_shutter, int)
    assert first_shutter == 125

    # A single opposite observation inside the direction hold must not send a
    # visible reverse correction. The next fresh observation can reconsider.
    controller.observe(np.full((120, 160, 3), 220, dtype=np.uint8), [], now=2.0)
    time.sleep(0.02)
    controller.close()

    assert len(writes) == first_write_count


def test_dark_face_local_highlights_do_not_force_darker_exposure() -> None:
    writes: list[tuple[int, str, int]] = []
    profile = _profile(
        control_name="gain",
        initial_exposure=0,
        min_exposure=0,
        max_exposure=100,
        shutter_control_name="exposure_time_absolute",
        min_shutter_exposure=1,
        target_shutter_exposure=100,
        extended_shutter_exposure=150,
        max_shutter_exposure=200,
        face_target_luma=130,
        control_response_offset=63.0,
        ignore_scene_clipping=True,
        filter_speed=1.0,
        darken_filter_speed=1.0,
        min_step_ratio=0.8,
        max_step_ratio=1.25,
        post_write_settle_seconds=0.0,
    )
    profile.uvc_controls = {"gain": 0, "exposure_time_absolute": 60}
    controller = AdaptiveExposureController(
        0,
        profile,
        setter=lambda *args: writes.append(args),
    )
    frame = np.full((200, 300, 3), 40, dtype=np.uint8)
    frame[40:100, 110:170] = 65
    frame[65:75, 135:145] = 255
    snapshot = SimpleNamespace(
        bbox=(80, 20, 220, 195),
        face_bbox=(110, 40, 170, 100),
        face_age_frames=0,
    )

    telemetry = controller.observe(frame, [snapshot], now=1.0)
    _wait_for_write(writes)
    controller.close()

    assert telemetry["adaptive_exposure_measured_luma"] < 100
    assert telemetry["adaptive_exposure_clipped_fraction"] > 0.06
    shutter_writes = [value for _, name, value in writes if name == "exposure_time_absolute"]
    assert shutter_writes and shutter_writes[-1] > 60


def test_inside_subject_ignores_blown_window_but_face_clipping_still_wins() -> None:
    writes: list[tuple[int, str, int]] = []
    profile = _profile(
        control_name="gain",
        initial_exposure=40,
        min_exposure=0,
        max_exposure=100,
        shutter_control_name="exposure_time_absolute",
        min_shutter_exposure=1,
        target_shutter_exposure=100,
        extended_shutter_exposure=150,
        max_shutter_exposure=200,
        face_target_luma=130,
        control_response_offset=63.0,
        ignore_scene_clipping=True,
        filter_speed=1.0,
        darken_filter_speed=1.0,
        min_step_ratio=0.8,
        max_step_ratio=1.25,
        post_write_settle_seconds=0.0,
    )
    profile.uvc_controls = {"gain": 40, "exposure_time_absolute": 150}
    controller = AdaptiveExposureController(
        0,
        profile,
        setter=lambda *args: writes.append(args),
    )
    snapshot = SimpleNamespace(
        bbox=(80, 20, 220, 195),
        face_bbox=(110, 40, 170, 100),
        face_age_frames=0,
    )

    dark_face = np.full((200, 300, 3), 255, dtype=np.uint8)
    dark_face[40:100, 110:170] = 70
    telemetry = controller.observe(dark_face, [snapshot], now=1.0)
    _wait_for_write(writes)

    new_gain = telemetry["adaptive_exposure_requested_exposure"]
    assert telemetry["adaptive_exposure_scene_clipped_fraction"] > 0.55
    assert isinstance(new_gain, int)
    assert writes == [(0, "gain", new_gain)]
    assert new_gain > 40

    # After adopting the brighter gain, a genuinely blown current face must
    # still force a real darkening correction.
    controller.set_current_control("gain", new_gain)
    writes.clear()
    blown_face = np.full((200, 300, 3), 255, dtype=np.uint8)
    controller.observe(blown_face, [snapshot], now=2.0)
    _wait_for_write(writes)
    controller.close()

    assert writes
    assert writes[0][1] == "gain"
    assert writes[0][2] < new_gain

def test_post_write_settle_window_ignores_stale_frame() -> None:
    clock = [1.0]
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        _profile(
            scene_target_luma=100,
            filter_speed=1.0,
            min_step_ratio=0.05,
            max_step_ratio=20.0,
            post_write_settle_seconds=0.06,
        ),
        setter=lambda *args: writes.append(args),
        clock=lambda: clock[0],
    )
    dark = np.full((180, 320, 3), 50, dtype=np.uint8)

    controller.observe(dark, [])
    _wait_for_write(writes)
    clock[0] = 1.03
    settling = controller.observe(dark, [])
    clock[0] = 1.07
    settled = controller.observe(dark, [])
    controller.close()

    assert settling["adaptive_exposure_source"] == "settling"
    assert settled["adaptive_exposure_source"] == "scene"


def test_firmware_low_light_waits_for_manual_exposure_ceiling() -> None:
    clock = [1.0]
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        _firmware_low_light_profile(150),
        setter=lambda *args: writes.append(args),
        getter=lambda *_args: 1000,
        clock=lambda: clock[0],
    )
    dark = np.full((180, 320, 3), 10, dtype=np.uint8)

    controller.observe(dark, [], now=1.0)
    _wait_for_write(writes)
    clock[0] = 1.5
    controller.observe(dark, [], now=1.5)
    _wait_for_write(writes, 3)
    controller.close()

    assert writes == [
        (0, "exposure_time_absolute", 400),
        (0, "backlight_compensation", 1),
        (0, "auto_exposure", 0),
    ]


def test_arducam_reaches_emergency_shutter_before_firmware_auto() -> None:
    writes: list[tuple[int, str, int]] = []
    profile = _profile(
        control_name="gain",
        initial_exposure=16000,
        min_exposure=100,
        max_exposure=16000,
        shutter_control_name="exposure_time_absolute",
        min_shutter_exposure=5,
        target_shutter_exposure=80,
        max_shutter_exposure=180,
        metering_mode="scene",
        scene_target_luma=225,
        update_interval_seconds=0.0,
        filter_speed=1.0,
        min_step_ratio=0.75,
        max_step_ratio=1.25,
        firmware_low_light_available=True,
        firmware_low_light_enable_scene_luma=45.0,
        firmware_low_light_min_dwell_seconds=0.0,
        firmware_low_light_entry_hold_seconds=0.0,
        post_write_settle_seconds=0.0,
    )
    profile.uvc_controls = {
        "gain": 16000,
        "exposure_time_absolute": 80,
        "auto_exposure": 1,
        "backlight_compensation": 0,
    }
    controller = AdaptiveExposureController(0, profile, setter=lambda *args: writes.append(args))
    dark = np.full((180, 320, 3), 10, dtype=np.uint8)

    controller.observe(dark, [], now=1.0)
    _wait_for_write(writes)
    assert writes == [(0, "exposure_time_absolute", 100)]

    controller.set_current_control("exposure_time_absolute", 180)
    controller.observe(dark, [], now=2.0)
    _wait_for_write(writes, 3)
    controller.close()

    assert writes == [
        (0, "exposure_time_absolute", 100),
        (0, "backlight_compensation", 1),
        (0, "auto_exposure", 0),
    ]


def test_firmware_low_light_does_not_enter_for_dark_face_in_bright_scene() -> None:
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        _firmware_low_light_profile(400),
        setter=lambda *args: writes.append(args),
        getter=lambda *_args: 1000,
    )
    frame = np.full((200, 300, 3), 220, dtype=np.uint8)
    frame[40:100, 110:170] = 25
    snapshot = SimpleNamespace(
        bbox=(80, 25, 200, 195),
        face_bbox=(110, 40, 170, 100),
        face_age_frames=0,
    )

    telemetry = controller.observe(frame, [snapshot], now=1.0)
    controller.close()

    assert telemetry["adaptive_exposure_measured_luma"] == 25.0
    assert telemetry["adaptive_exposure_scene_luma"] == 220.0
    assert writes == []


def test_firmware_low_light_auto_mode_owns_exposure_until_ambient_recovers() -> None:
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        _firmware_low_light_profile(400, active=True),
        setter=lambda *args: writes.append(args),
        getter=lambda *_args: 50,
    )
    controller._maybe_probe_firmware_exposure()

    telemetry = controller.observe(np.full((180, 320, 3), 20, dtype=np.uint8), [], now=1.0)
    _wait_for_write(writes, 3)
    controller.close()

    assert telemetry["adaptive_exposure_firmware_low_light_active"] is True
    assert telemetry["adaptive_exposure_firmware_exposure"] == 50
    assert writes == [
        (0, "auto_exposure", 1),
        (0, "exposure_time_absolute", 400),
        (0, "backlight_compensation", 0),
    ]


def test_firmware_low_light_exit_restores_separate_manual_shutter() -> None:
    profile = _profile(
        control_name="gain",
        initial_exposure=15_473,
        min_exposure=100,
        max_exposure=16_000,
        shutter_control_name="exposure_time_absolute",
        min_shutter_exposure=5,
        target_shutter_exposure=15,
        max_shutter_exposure=15,
        firmware_low_light_available=True,
    )
    profile.uvc_controls.update(
        {
            "gain": 16_000,
            "exposure_time_absolute": 15,
            "auto_exposure": 0,
            "backlight_compensation": 1,
        }
    )
    controller = AdaptiveExposureController(0, profile)

    assert controller._leave_firmware_low_light_commands() == (
        ("auto_exposure", 1),
        ("exposure_time_absolute", 15),
        ("gain", 16_000),
        ("backlight_compensation", 0),
    )
    controller.close()


def test_dark_scene_can_reach_gain_ceiling_despite_minimum_change_hysteresis() -> None:
    profile = _profile(
        control_name="gain",
        initial_exposure=15_473,
        min_exposure=100,
        max_exposure=16_000,
        shutter_control_name="exposure_time_absolute",
        min_shutter_exposure=5,
        target_shutter_exposure=15,
        max_shutter_exposure=15,
        scene_target_luma=225,
        min_step_ratio=0.75,
        max_step_ratio=1.25,
        firmware_low_light_available=True,
    )
    profile.uvc_controls.update(
        {
            "gain": 15_473,
            "exposure_time_absolute": 15,
            "auto_exposure": 1,
            "backlight_compensation": 0,
        }
    )
    controller = AdaptiveExposureController(0, profile)

    requested = controller._next_exposure(
        measured=2.78,
        target=225.0,
        clipped_fraction=0.0,
        scene_clipped_fraction=0.0,
        source="scene",
        now=1.0,
    )
    controller.close()

    assert requested == 16_000


def test_manual_exposure_above_controller_ceiling_is_corrected() -> None:
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        _firmware_low_light_profile(150),
        setter=lambda *args: writes.append(args),
        getter=lambda *_args: 1000,
    )

    controller.set_current_exposure(1000)
    _wait_for_write(writes)
    controller.close()

    assert writes == [(0, "exposure_time_absolute", 400)]


def test_driver_exposure_bounds_override_profile_fallback() -> None:
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        _firmware_low_light_profile(150),
        setter=lambda *args: writes.append(args),
        getter=lambda *_args: 1000,
        exposure_bounds=(1, 1000),
    )

    controller.set_current_exposure(1000)
    telemetry = controller.telemetry()
    controller.close()

    assert writes == []
    assert telemetry["adaptive_exposure_exposure"] == 1000
    assert telemetry["adaptive_exposure_min_exposure"] == 1
    assert telemetry["adaptive_exposure_max_exposure"] == 1000


def test_dark_scene_enters_low_light_only_at_driver_ceiling() -> None:
    clock = [1.0]
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        _firmware_low_light_profile(400),
        setter=lambda *args: writes.append(args),
        getter=lambda *_args: 1000,
        exposure_bounds=(1, 1000),
        clock=lambda: clock[0],
    )
    frame = np.full((200, 300, 3), 25, dtype=np.uint8)

    controller.observe(frame, [], now=1.0)
    _wait_for_write(writes)
    clock[0] = 1.5
    controller.observe(frame, [], now=1.5)
    _wait_for_write(writes, 3)
    controller.close()

    assert writes == [
        (0, "exposure_time_absolute", 1000),
        (0, "backlight_compensation", 1),
        (0, "auto_exposure", 0),
    ]


def test_firmware_low_light_requires_sustained_dark_scene_at_ceiling() -> None:
    clock = [1.0]
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        _firmware_low_light_profile(400, entry_hold_seconds=0.75),
        setter=lambda *args: writes.append(args),
        getter=lambda *_args: 1000,
        clock=lambda: clock[0],
    )
    dark = np.full((180, 320, 3), 20, dtype=np.uint8)

    controller.observe(dark, [], now=1.0)
    clock[0] = 1.7
    controller.observe(dark, [], now=1.7)
    assert writes == []
    clock[0] = 1.71
    controller.observe(np.full_like(dark, 110), [], now=1.71)
    clock[0] = 2.0
    controller.observe(dark, [], now=2.0)
    clock[0] = 2.76
    controller.observe(dark, [], now=2.76)
    _wait_for_write(writes, 2)
    controller.close()

    assert writes == [
        (0, "backlight_compensation", 1),
        (0, "auto_exposure", 0),
    ]


def test_backlit_face_cannot_white_out_already_clipped_scene() -> None:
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
        face_age_frames=0,
    )

    telemetry = controller.observe(frame, [snapshot], now=1.0)
    controller.close()

    assert telemetry["adaptive_exposure_source"] == "face"
    assert telemetry["adaptive_exposure_measured_luma"] == 42.0
    assert telemetry["adaptive_exposure_scene_clipped_fraction"] > 0.4
    assert telemetry["adaptive_exposure_requested_exposure"] == 150
    assert writes == []


def test_indoor_clip_policy_shortens_shutter_even_when_face_roi_is_dark() -> None:
    profile = _profile(
        control_name="gain",
        initial_exposure=0,
        min_exposure=0,
        max_exposure=100,
        shutter_control_name="exposure_time_absolute",
        min_shutter_exposure=1,
        target_shutter_exposure=150,
        max_shutter_exposure=313,
        face_target_luma=140,
        filter_speed=1.0,
        min_step_ratio=0.05,
        max_step_ratio=20.0,
        subject_scene_clip_soft_limit=0.12,
        subject_scene_clip_hard_limit=0.28,
        subject_scene_clip_step_ratio=0.82,
    )
    profile.uvc_controls = {"gain": 0, "exposure_time_absolute": 150}
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(0, profile, setter=lambda *args: writes.append(args))
    frame = np.full((200, 300, 3), 255, dtype=np.uint8)
    frame[40:100, 110:170] = 45
    snapshot = SimpleNamespace(
        bbox=(80, 25, 200, 195),
        face_bbox=(110, 40, 170, 100),
        face_age_frames=0,
    )

    controller.observe(frame, [snapshot], now=1.0)
    _wait_for_write(writes)
    controller.close()

    assert writes[0][1] == "exposure_time_absolute"
    assert writes[0][2] < 150


def test_face_crop_is_highest_priority_meter() -> None:
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        _profile(
            face_target_luma=115,
            person_meter_percentile=60.0,
            face_meter_percentile=45.0,
        ),
        setter=lambda *args: writes.append(args),
    )
    frame = np.full((200, 300, 3), 120, dtype=np.uint8)
    frame[50:80, 135:165] = 5
    snapshot = SimpleNamespace(
        bbox=(80, 20, 220, 195),
        face_bbox=(130, 45, 170, 90),
        face_age_frames=0,
    )

    telemetry = controller.observe(frame, [snapshot], now=1.0)
    _wait_for_write(writes)
    controller.close()

    assert telemetry["adaptive_exposure_source"] == "face"
    assert telemetry["adaptive_exposure_measured_luma"] == 5.0
    assert writes[0][2] > 150


def test_moderately_dark_face_still_gets_bounded_correction() -> None:
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        _profile(
            face_target_luma=115,
            person_target_luma=115,
            face_meter_percentile=45.0,
            filter_speed=1.0,
            max_step_ratio=2.0,
        ),
        setter=lambda *args: writes.append(args),
    )
    frame = np.full((200, 300, 3), 100, dtype=np.uint8)
    frame[40:120, 100:200] = 60
    snapshot = SimpleNamespace(
        bbox=(80, 20, 220, 195),
        face_bbox=(100, 40, 200, 120),
        face_age_frames=0,
    )

    controller.observe(frame, [snapshot], now=1.0)
    _wait_for_write(writes)
    controller.close()

    assert writes == [(0, "exposure_time_absolute", 288)]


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


def test_zero_based_gain_controller_can_recover_from_zero() -> None:
    writes: list[tuple[int, str, int]] = []
    profile = _profile(
        control_name="gain",
        initial_exposure=0,
        min_exposure=0,
        max_exposure=100,
        scene_target_luma=110,
        filter_speed=1.0,
        max_step_ratio=2.0,
    )
    profile.uvc_controls = {"gain": 0}
    controller = AdaptiveExposureController(0, profile, setter=lambda *args: writes.append(args))

    controller.observe(np.full((200, 300, 3), 20, dtype=np.uint8), [], now=1.0)
    _wait_for_write(writes)
    controller.close()

    assert writes == [(0, "gain", 2)]


def test_fast_profile_uses_darkest_valid_subject() -> None:
    controller = AdaptiveExposureController(
        0,
        _profile(
            face_target_luma=140,
            person_target_luma=140,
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
            face_age_frames=0,
        ),
        SimpleNamespace(
            bbox=(180, 20, 280, 195),
            face_bbox=(200, 40, 260, 100),
            face_age_frames=0,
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


def test_new_dark_face_bypasses_brighten_smoothing() -> None:
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        _profile(
            face_target_luma=100,
            person_target_luma=100,
            scene_target_luma=100,
            filter_speed=0.1,
            min_step_ratio=0.05,
            max_step_ratio=20.0,
            post_write_settle_seconds=0.0,
        ),
        setter=lambda *args: writes.append(args),
    )
    neutral = np.full((180, 320, 3), 100, dtype=np.uint8)
    dark = np.full_like(neutral, 50)
    snapshot = SimpleNamespace(
        bbox=(80, 20, 220, 175),
        face_bbox=(110, 35, 190, 115),
        face_age_frames=0,
    )

    controller.observe(neutral, [], now=1.0)
    controller.observe(dark, [snapshot], now=1.1)
    _wait_for_write(writes)
    controller.close()

    assert writes == [(0, "exposure_time_absolute", 300)]


def test_sub_hardware_step_correction_holds_instead_of_pumping() -> None:
    writes: list[tuple[int, str, int]] = []
    profile = _profile(
        scene_target_luma=100,
        deadband_luma=0,
        filter_speed=0.5,
        min_change_ratio=0.04,
    )
    profile.uvc_controls["exposure_time_absolute"] = 100
    controller = AdaptiveExposureController(
        0,
        profile,
        setter=lambda *args: writes.append(args),
    )

    telemetry = controller.observe(np.full((120, 160, 3), 96, dtype=np.uint8), [], now=1.0)
    controller.close()

    assert telemetry["adaptive_exposure_requested_exposure"] == 100
    assert writes == []


def test_small_face_highlight_does_not_override_dark_face_midtone() -> None:
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        _profile(
            face_target_luma=115,
            filter_speed=1.0,
            min_step_ratio=0.05,
            max_step_ratio=20.0,
        ),
        setter=lambda *args: writes.append(args),
    )
    frame = np.full((200, 300, 3), 45, dtype=np.uint8)
    frame[75:85, 145:155] = 255
    snapshot = SimpleNamespace(
        bbox=(80, 20, 220, 195),
        face_bbox=(100, 40, 200, 120),
        face_age_frames=0,
    )

    telemetry = controller.observe(frame, [snapshot], now=1.0)
    _wait_for_write(writes)
    controller.close()

    assert telemetry["adaptive_exposure_highlight_luma"] == 255.0
    assert telemetry["adaptive_exposure_clipped_fraction"] < 0.20
    assert telemetry["adaptive_exposure_measured_luma"] < 80.0
    assert writes[0][2] > 150


def test_face_tier_outranks_pose_and_generic_people() -> None:
    controller = AdaptiveExposureController(0, _profile(), setter=lambda *_args: None)
    frame = np.full((200, 320, 3), 100, dtype=np.uint8)
    snapshots = [
        SimpleNamespace(
            bbox=(20, 20, 130, 195),
            face_bbox=(45, 35, 105, 100),
            face_age_frames=0,
        ),
        SimpleNamespace(
            bbox=(180, 20, 300, 195),
            face_bbox=None,
            pose_keypoints=((240.0, 60.0, 0.9),),
            face_age_frames=0,
        ),
    ]

    telemetry = controller.observe(frame, snapshots, now=1.0)
    controller.close()

    assert telemetry["adaptive_exposure_source"] == "face"
    assert telemetry["adaptive_exposure_roi_count"] == 1


def test_pose_tier_outranks_generic_person() -> None:
    profile = _profile(
        face_target_luma=120,
        person_target_luma=120,
        multi_subject_quantile=0.35,
        post_write_settle_seconds=0.0,
    )
    frame = np.full((220, 420, 3), 100, dtype=np.uint8)
    frame[20:90, 40:120] = 60
    frame[45:165, 225:375] = 180
    snapshots = [
        SimpleNamespace(
            bbox=(20, 20, 140, 210),
            face_bbox=None,
            pose_keypoints=None,
            face_age_frames=0,
        ),
        SimpleNamespace(
            bbox=(190, 20, 410, 210),
            face_bbox=None,
            pose_keypoints=_torso_pose(
                (250.0, 60.0),
                (350.0, 60.0),
                (270.0, 150.0),
                (330.0, 150.0),
            ),
            face_age_frames=0,
        ),
    ]

    controller = AdaptiveExposureController(0, profile, setter=lambda *_args: None)
    telemetry = controller.observe(frame, snapshots, now=1.0)
    controller.close()

    assert telemetry["adaptive_exposure_source"] == "pose"
    assert telemetry["adaptive_exposure_roi_count"] == 1
    assert float(telemetry["adaptive_exposure_measured_luma"]) > 150.0


def test_generic_person_tier_biases_toward_darker_subject() -> None:
    profile = _profile(
        person_target_luma=120,
        multi_subject_quantile=0.35,
        post_write_settle_seconds=0.0,
    )
    frame = np.full((220, 420, 3), 100, dtype=np.uint8)
    frame[20:90, 40:120] = 60
    frame[20:90, 235:365] = 180
    snapshots = [
        SimpleNamespace(
            bbox=(20, 20, 140, 210),
            face_bbox=None,
            pose_keypoints=None,
            face_age_frames=0,
        ),
        SimpleNamespace(
            bbox=(190, 20, 410, 210),
            face_bbox=None,
            pose_keypoints=None,
            face_age_frames=0,
        ),
    ]

    controller = AdaptiveExposureController(0, profile, setter=lambda *_args: None)
    telemetry = controller.observe(frame, snapshots, now=1.0)
    controller.close()

    assert telemetry["adaptive_exposure_source"] == "person"
    assert telemetry["adaptive_exposure_roi_count"] == 2
    measured = float(telemetry["adaptive_exposure_measured_luma"])
    assert 65.0 < measured < 95.0


def test_cached_face_does_not_outrank_current_person_meter() -> None:
    controller = AdaptiveExposureController(0, _profile(), setter=lambda *_args: None)
    frame = np.full((220, 340, 3), 80, dtype=np.uint8)
    snapshot = SimpleNamespace(
        bbox=(150, 20, 310, 210),
        face_bbox=(180, 35, 260, 105),
        face_age_frames=20,
        pose_direction="FRONT",
    )

    telemetry = controller.observe(frame, [snapshot], now=1.0)
    controller.close()

    assert telemetry["adaptive_exposure_source"] == "person"
    assert telemetry["adaptive_exposure_roi_count"] == 1


def test_write_completion_rejects_prewrite_capture_timestamp() -> None:
    clock = [1.0]
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        _profile(
            scene_target_luma=100,
            filter_speed=1.0,
            min_step_ratio=0.05,
            max_step_ratio=20.0,
            post_write_settle_seconds=0.0,
        ),
        setter=lambda *args: writes.append(args),
        clock=lambda: clock[0],
    )
    dark = np.full((120, 160, 3), 50, dtype=np.uint8)

    controller.observe(dark, [], captured_at=0.9)
    _wait_for_write(writes)
    clock[0] = 2.0
    stale = controller.observe(dark, [], captured_at=0.95)
    fresh = controller.observe(dark, [], captured_at=2.1)
    controller.close()

    assert stale["adaptive_exposure_source"] == "stale_frame"
    assert stale["adaptive_exposure_stale_frames"] == 1
    assert fresh["adaptive_exposure_source"] == "scene"


def test_shutter_increase_keeps_applied_gain() -> None:
    writes: list[tuple[int, str, int]] = []
    profile = _profile(
        control_name="gain",
        initial_exposure=100,
        min_exposure=0,
        max_exposure=100,
        shutter_control_name="exposure_time_absolute",
        min_shutter_exposure=20,
        target_shutter_exposure=150,
        max_shutter_exposure=300,
        scene_target_luma=100,
        filter_speed=1.0,
        min_step_ratio=0.5,
        max_step_ratio=2.0,
    )
    profile.uvc_controls = {"gain": 100, "exposure_time_absolute": 50}
    controller = AdaptiveExposureController(0, profile, setter=lambda *args: writes.append(args))

    controller.observe(np.full((120, 160, 3), 25, dtype=np.uint8), [], now=1.0)
    _wait_for_write(writes)
    controller.close()

    assert writes == [(0, "exposure_time_absolute", 100)]


def test_shutter_reversal_waits_for_sustained_evidence_after_clip_darken() -> None:
    clock = [1.0]
    writes: list[tuple[int, str, int]] = []
    profile = _profile(
        control_name="gain",
        initial_exposure=0,
        min_exposure=0,
        max_exposure=100,
        shutter_control_name="exposure_time_absolute",
        min_shutter_exposure=1,
        target_shutter_exposure=250,
        max_shutter_exposure=313,
        immediate_subject_shutter_restore=False,
        face_target_luma=105,
        min_step_ratio=0.75,
        max_step_ratio=1.22,
        post_write_settle_seconds=0.0,
        direction_hold_seconds=2.5,
    )
    profile.uvc_controls = {"gain": 0, "exposure_time_absolute": 20}
    controller = AdaptiveExposureController(
        0,
        profile,
        setter=lambda *args: writes.append(args),
        clock=lambda: clock[0],
    )
    snapshot = SimpleNamespace(
        bbox=(20, 10, 140, 115),
        face_bbox=(50, 20, 110, 80),
        face_age_frames=0,
    )

    controller.observe(np.full((120, 160, 3), 40, dtype=np.uint8), [snapshot], now=1.0)
    _wait_for_write(writes)
    clock[0] = 2.0
    controller.observe(np.full((120, 160, 3), 255, dtype=np.uint8), [snapshot], now=2.0)
    _wait_for_write(writes, count=2)
    clock[0] = 3.0
    controller.observe(np.full((120, 160, 3), 40, dtype=np.uint8), [snapshot], now=3.0)
    controller.close()

    assert writes == [
        (0, "exposure_time_absolute", 22),
        (0, "exposure_time_absolute", 18),
    ]


def test_shutter_correction_uses_the_configured_response_filter() -> None:
    writes: list[tuple[int, str, int]] = []
    profile = _profile(
        control_name="gain",
        initial_exposure=0,
        min_exposure=0,
        max_exposure=100,
        shutter_control_name="exposure_time_absolute",
        min_shutter_exposure=1,
        target_shutter_exposure=100,
        max_shutter_exposure=200,
        scene_target_luma=100,
        filter_speed=0.4,
        darken_filter_speed=0.4,
        min_step_ratio=0.75,
        max_step_ratio=1.22,
        post_write_settle_seconds=0.0,
    )
    profile.uvc_controls = {"gain": 0, "exposure_time_absolute": 20}
    controller = AdaptiveExposureController(
        0, profile, setter=lambda *args: writes.append(args)
    )

    controller.observe(np.full((120, 160, 3), 40, dtype=np.uint8), [], now=1.0)
    _wait_for_write(writes)
    controller.close()

    # The raw correction is capped at 1.22 (20 -> 25 after ceiling). Applying
    # the configured 0.4 response filter makes the physical step 20 -> 22.
    assert writes == [(0, "exposure_time_absolute", 22)]


def test_settle_window_uses_frame_capture_time_not_delayed_observation_time() -> None:
    clock = [1.0]
    writes: list[tuple[int, str, int]] = []
    profile = _profile(
        scene_target_luma=100,
        filter_speed=1.0,
        min_step_ratio=0.05,
        max_step_ratio=20.0,
        post_write_settle_seconds=0.8,
    )
    controller = AdaptiveExposureController(
        0,
        profile,
        setter=lambda *args: writes.append(args),
        clock=lambda: clock[0],
    )
    dark = np.full((180, 320, 3), 50, dtype=np.uint8)

    controller.observe(dark, [], now=1.0, captured_at=1.0)
    _wait_for_write(writes)
    clock[0] = 2.0
    telemetry = controller.observe(dark, [], now=2.0, captured_at=1.5)
    controller.close()

    assert telemetry["adaptive_exposure_source"] == "settling"
    assert len(writes) == 1


def test_dark_face_restores_cadence_safe_shutter_in_one_write() -> None:
    writes: list[tuple[int, str, int]] = []
    profile = _profile(
        control_name="gain",
        initial_exposure=100,
        min_exposure=0,
        max_exposure=100,
        shutter_control_name="exposure_time_absolute",
        min_shutter_exposure=20,
        target_shutter_exposure=150,
        max_shutter_exposure=150,
        face_target_luma=100,
        filter_speed=1.0,
        min_step_ratio=0.75,
        max_step_ratio=1.22,
    )
    profile.uvc_controls = {"gain": 100, "exposure_time_absolute": 50}
    controller = AdaptiveExposureController(0, profile, setter=lambda *args: writes.append(args))
    snapshot = SimpleNamespace(
        bbox=(30, 10, 130, 115),
        face_bbox=(50, 20, 110, 80),
        face_age_frames=0,
    )

    controller.observe(np.full((120, 160, 3), 25, dtype=np.uint8), [snapshot], now=1.0)
    _wait_for_write(writes)
    controller.close()

    assert writes == [(0, "exposure_time_absolute", 150)]


def test_dark_face_can_restore_shutter_gradually_without_brightness_flash() -> None:
    writes: list[tuple[int, str, int]] = []
    profile = _profile(
        control_name="gain",
        initial_exposure=100,
        min_exposure=100,
        max_exposure=16000,
        shutter_control_name="exposure_time_absolute",
        min_shutter_exposure=5,
        target_shutter_exposure=35,
        max_shutter_exposure=35,
        immediate_subject_shutter_restore=False,
        face_target_luma=100,
        filter_speed=1.0,
        min_step_ratio=0.75,
        max_step_ratio=1.25,
    )
    profile.uvc_controls = {"gain": 100, "exposure_time_absolute": 5}
    controller = AdaptiveExposureController(0, profile, setter=lambda *args: writes.append(args))
    snapshot = SimpleNamespace(
        bbox=(30, 10, 130, 115),
        face_bbox=(50, 20, 110, 80),
        face_age_frames=0,
    )

    controller.observe(np.full((120, 160, 3), 25, dtype=np.uint8), [snapshot], now=1.0)
    _wait_for_write(writes)
    controller.close()

    assert writes == [(0, "exposure_time_absolute", 7)]


def test_genuinely_bright_clipped_face_shortens_shutter_at_minimum_gain() -> None:
    writes: list[tuple[int, str, int]] = []
    profile = _profile(
        control_name="gain",
        initial_exposure=0,
        min_exposure=0,
        max_exposure=100,
        shutter_control_name="exposure_time_absolute",
        min_shutter_exposure=20,
        target_shutter_exposure=150,
        max_shutter_exposure=150,
        face_target_luma=115,
        filter_speed=1.0,
        min_step_ratio=0.5,
        max_step_ratio=2.0,
    )
    profile.uvc_controls = {"gain": 0, "exposure_time_absolute": 150}
    controller = AdaptiveExposureController(0, profile, setter=lambda *args: writes.append(args))
    frame = np.full((120, 160, 3), 180, dtype=np.uint8)
    frame[35:65, 70:100] = 255
    snapshot = SimpleNamespace(
        bbox=(30, 10, 130, 115),
        face_bbox=(50, 20, 110, 80),
        face_age_frames=0,
    )

    controller.observe(frame, [snapshot], now=1.0)
    _wait_for_write(writes)
    controller.close()

    assert writes
    assert writes[0][1] == "exposure_time_absolute"
    assert writes[0][2] < 150


def test_bright_pixels_in_person_box_are_not_treated_as_clipped_face() -> None:
    writes: list[tuple[int, str, int]] = []
    profile = _profile(
        control_name="gain",
        initial_exposure=0,
        min_exposure=0,
        max_exposure=100,
        shutter_control_name="exposure_time_absolute",
        min_shutter_exposure=20,
        target_shutter_exposure=150,
        max_shutter_exposure=150,
        immediate_subject_shutter_restore=False,
        person_target_luma=115,
        filter_speed=1.0,
        min_step_ratio=0.5,
        max_step_ratio=1.25,
    )
    profile.uvc_controls = {"gain": 0, "exposure_time_absolute": 100}
    controller = AdaptiveExposureController(0, profile, setter=lambda *args: writes.append(args))
    frame = np.full((120, 160, 3), 45, dtype=np.uint8)
    frame[15:35, 70:90] = 255
    snapshot = SimpleNamespace(
        bbox=(30, 10, 130, 115),
        face_bbox=None,
        face_age_frames=0,
    )

    telemetry = controller.observe(frame, [snapshot], now=1.0)
    _wait_for_write(writes)
    controller.close()

    assert telemetry["adaptive_exposure_source"] == "person"
    assert telemetry["adaptive_exposure_highlight_luma"] > 200.0
    assert writes == [(0, "exposure_time_absolute", 125)]


def test_stable_face_box_wins_over_pose_nose_sample() -> None:
    frame = np.full((200, 300, 3), 245, dtype=np.uint8)
    frame[40:100, 110:170] = 70
    frame[95:105, 145:155] = 10
    snapshot = SimpleNamespace(
        bbox=(80, 25, 200, 195),
        face_bbox=(110, 40, 170, 100),
        pose_keypoints=((150.0, 100.0, 0.9), (136.0, 86.0, 0.9), (164.0, 86.0, 0.9)),
    )
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(2, _profile(), setter=lambda *args: writes.append(args))

    telemetry = controller.observe(frame, [snapshot], now=1.0)
    _wait_for_write(writes)
    controller.close()

    assert telemetry["adaptive_exposure_source"] == "face"
    assert 60 < telemetry["adaptive_exposure_measured_luma"] < 100


def test_missing_pose_keypoints_falls_back_to_face_box() -> None:
    frame = np.full((200, 300, 3), 245, dtype=np.uint8)
    frame[45:95, 115:165] = 70
    snapshot = SimpleNamespace(bbox=(80, 25, 200, 195), face_bbox=(110, 40, 170, 100))
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(2, _profile(), setter=lambda *args: writes.append(args))

    telemetry = controller.observe(frame, [snapshot], now=1.0)
    _wait_for_write(writes)
    controller.close()

    assert telemetry["adaptive_exposure_source"] == "face"
    assert telemetry["adaptive_exposure_measured_luma"] < 120


def test_pose_priority_reflects_current_frame_only() -> None:
    frame = np.full((200, 300, 3), 120, dtype=np.uint8)
    controller = AdaptiveExposureController(
        0,
        _profile(subject_hold_seconds=2.0, post_write_settle_seconds=0.0),
        setter=lambda *_args: None,
    )
    with_pose = SimpleNamespace(
        track_id=7,
        bbox=(80, 25, 200, 195),
        face_bbox=None,
        pose_keypoints=_torso_pose(
            (115.0, 70.0),
            (165.0, 70.0),
            (125.0, 135.0),
            (155.0, 135.0),
        ),
    )
    without_pose = SimpleNamespace(
        track_id=7,
        bbox=(80, 25, 200, 195),
        face_bbox=None,
        pose_keypoints=None,
    )

    first = controller.observe(frame, [with_pose], now=1.0)
    dropout = controller.observe(frame, [without_pose], now=2.5)
    controller.close()

    assert first["adaptive_exposure_source"] == "pose"
    assert dropout["adaptive_exposure_source"] == "person"


def test_pose_priority_drops_immediately_when_track_disappears() -> None:
    frame = np.full((200, 300, 3), 120, dtype=np.uint8)
    controller = AdaptiveExposureController(
        0,
        _profile(subject_hold_seconds=2.0, post_write_settle_seconds=0.0),
        setter=lambda *_args: None,
    )
    posed = SimpleNamespace(
        track_id=7,
        bbox=(80, 25, 200, 195),
        face_bbox=None,
        pose_keypoints=((150.0, 100.0, 0.9),),
    )
    replacement = SimpleNamespace(
        track_id=8,
        bbox=(80, 25, 200, 195),
        face_bbox=None,
        pose_keypoints=None,
    )

    controller.observe(frame, [posed], now=1.0)
    telemetry = controller.observe(frame, [replacement], now=1.2)
    controller.close()

    assert telemetry["adaptive_exposure_source"] == "person"


def test_shutter_only_move_reports_actual_control_direction() -> None:
    frame = np.full((200, 300, 3), 50, dtype=np.uint8)
    snapshot = SimpleNamespace(bbox=(80, 25, 200, 195), face_bbox=None)
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        _profile(post_write_settle_seconds=0.0),
        setter=lambda *args: writes.append(args),
    )

    telemetry = controller.observe(frame, [snapshot], now=1.0)
    _wait_for_write(writes)
    controller.close()

    assert writes[0][1] == "exposure_time_absolute"
    assert writes[0][2] > 150
    assert telemetry["adaptive_exposure_control_direction"] == "brighter"


def test_pose_only_subject_uses_torso_pose_tier() -> None:
    frame = np.full((200, 300, 3), 245, dtype=np.uint8)
    frame[55:126, 109:192] = 80
    snapshot = SimpleNamespace(
        bbox=(80, 25, 200, 195),
        face_bbox=None,
        pose_keypoints=_torso_pose(
            (120.0, 60.0),
            (180.0, 60.0),
            (130.0, 120.0),
            (170.0, 120.0),
        ),
    )
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(2, _profile(), setter=lambda *args: writes.append(args))

    telemetry = controller.observe(frame, [snapshot], now=1.0)
    _wait_for_write(writes)
    controller.close()

    assert telemetry["adaptive_exposure_source"] == "pose"
    assert 75 < telemetry["adaptive_exposure_measured_luma"] < 90


def test_pose_confidence_does_not_override_stable_face_box() -> None:
    frame = np.full((200, 300, 3), 245, dtype=np.uint8)
    frame[45:95, 115:165] = 70
    frame[95:105, 145:155] = 10
    snapshot = SimpleNamespace(
        bbox=(80, 25, 200, 195),
        face_bbox=(110, 40, 170, 100),
        pose_keypoints=((150.0, 100.0, 0.2), (136.0, 86.0, 0.9), (164.0, 86.0, 0.9)),
    )
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(2, _profile(), setter=lambda *args: writes.append(args))

    telemetry = controller.observe(frame, [snapshot], now=1.0)
    _wait_for_write(writes)
    controller.close()

    assert telemetry["adaptive_exposure_source"] == "face"
    assert telemetry["adaptive_exposure_measured_luma"] > 50


def test_underexposed_scene_with_highlight_bloom_never_inverts_to_darker() -> None:
    frame = np.full((200, 300, 3), 60, dtype=np.uint8)
    frame[60:140, 100:200] = 255  # streetlight-style bloom over central scene
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(3, _profile(), setter=lambda *args: writes.append(args))

    telemetry = controller.observe(frame, [], now=1.0)
    controller.close()

    assert telemetry["adaptive_exposure_source"] == "scene"
    assert telemetry["adaptive_exposure_measured_luma"] < 105.0
    assert telemetry["adaptive_exposure_control_direction"] != "darker"


def test_inside_controller_corrects_each_fresh_frame_directly() -> None:
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        _inside_profile(),
        setter=lambda *args: writes.append(args),
    )
    dark = np.full((120, 160, 3), 50, dtype=np.uint8)

    first = controller.observe(dark, [], now=1.0)
    _wait_for_write(writes)
    controller.close()

    assert first["adaptive_exposure_decision"] == "brighten_shutter"
    assert first["adaptive_exposure_measurement_samples"] == 1
    assert writes == [(0, "exposure_time_absolute", 112)]


def test_inside_controller_uses_only_the_new_postwrite_frame() -> None:
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        _inside_profile(),
        setter=lambda *args: writes.append(args),
    )
    dark = np.full((120, 160, 3), 50, dtype=np.uint8)
    bright = np.full((120, 160, 3), 220, dtype=np.uint8)

    controller.observe(dark, [], now=1.0)
    _wait_for_write(writes)

    # Once the write is settled, the next frame is the whole feedback signal.
    telemetry = controller.observe(bright, [], now=2.0)
    _wait_for_write(writes, count=2)
    controller.close()

    assert len(writes) == 2
    assert telemetry["adaptive_exposure_measurement_samples"] == 1
    assert telemetry["adaptive_exposure_decision"] == "darken_shutter"


def test_inside_controller_bounds_each_shutter_step_to_twelve_percent() -> None:
    controller = AdaptiveExposureController(0, _inside_profile(), setter=lambda *_args: None)

    brighter, _, _ = controller._inside_control_commands(40.0, 120.0, 1)
    darker, _, _ = controller._inside_control_commands(240.0, 120.0, -1)
    controller.close()

    assert brighter == (("exposure_time_absolute", 112),)
    assert darker == (("exposure_time_absolute", 88),)


def test_inside_face_safety_uses_one_bounded_actuator_step() -> None:
    profile = _inside_profile()
    profile.uvc_controls["gain"] = 20
    profile.uvc_controls["exposure_time_absolute"] = 150
    controller = AdaptiveExposureController(0, profile, setter=lambda *_args: None)

    commands, requested, decision = controller._inside_control_commands(
        240.0,
        190.0,
        -1,
        face_safety=True,
    )
    controller.close()

    # The camera's calibrated gain response uses a +63 effective offset, so a
    # 190/240 correction maps 20 -> 2.  The key invariant is that shutter does
    # not move in the same write.
    assert commands == (("gain", 2),)
    assert requested == 2
    assert decision == "darken_face"


def test_inside_face_safety_shutter_drop_is_capped_at_twenty_five_percent() -> None:
    profile = _inside_profile()
    profile.uvc_controls["gain"] = 0
    profile.uvc_controls["exposure_time_absolute"] = 100
    controller = AdaptiveExposureController(0, profile, setter=lambda *_args: None)

    commands, requested, decision = controller._inside_control_commands(
        255.0,
        90.0,
        -1,
        face_safety=True,
    )
    controller.close()

    assert commands == (("exposure_time_absolute", 75),)
    assert requested == 0
    assert decision == "darken_face"


def test_inside_controller_uses_gain_only_after_normal_shutter_range() -> None:
    profile = _inside_profile()
    profile.uvc_controls["exposure_time_absolute"] = 150
    controller = AdaptiveExposureController(0, profile, setter=lambda *_args: None)

    commands, requested, decision = controller._inside_control_commands(60.0, 120.0, 1)
    controller.close()

    assert commands == (("gain", 8),)
    assert requested == 8
    assert decision == "brighten_gain"


def test_inside_stale_projected_face_does_not_own_metering_tier() -> None:
    controller = AdaptiveExposureController(0, _inside_profile(), setter=lambda *_args: None)
    frame = np.full((200, 300, 3), 120, dtype=np.uint8)
    snapshot = SimpleNamespace(
        track_id=7,
        bbox=(80, 25, 200, 195),
        face_bbox=(110, 40, 170, 100),
        face_age_frames=31,
        pose_keypoints=None,
        pose_direction="FRONT",
    )

    source, _regions = _inside_metering_regions(
        frame.shape,
        [snapshot],
        controller.config,
    )
    controller.close()

    assert source == "scene"


def test_inside_projected_metering_face_survives_identity_recheck_gap() -> None:
    config = _inside_profile().adaptive_exposure
    shape = (200, 300, 3)
    snapshot = SimpleNamespace(
        bbox=(50, 10, 250, 195),
        face_bbox=(20, 20, 60, 60),
        metering_face_bbox=(100, 20, 200, 100),
        face_age_frames=240,
        pose_keypoints=None,
        pose_direction="FRONT",
    )

    source, regions = _inside_metering_regions(shape, [snapshot], config)

    assert source == "face"
    assert len(regions) == 1
    assert regions[0].bbox[0] > 100


def test_inside_uses_room_unless_a_fresh_face_exists() -> None:
    config = _inside_profile().adaptive_exposure
    shape = (200, 300, 3)
    person = SimpleNamespace(bbox=(80, 25, 200, 195), face_bbox=None, pose_keypoints=None)
    posed = SimpleNamespace(
        bbox=(80, 25, 200, 195),
        face_bbox=None,
        pose_keypoints=_torso_pose(
            (115.0, 70.0),
            (165.0, 70.0),
            (125.0, 135.0),
            (155.0, 135.0),
        ),
    )
    faced = SimpleNamespace(
        bbox=(80, 25, 200, 195),
        face_bbox=(110, 40, 170, 100),
        pose_keypoints=_torso_pose(
            (115.0, 70.0),
            (165.0, 70.0),
            (125.0, 135.0),
            (155.0, 135.0),
        ),
    )

    assert _inside_metering_regions(shape, [], config)[0] == "scene"
    assert _inside_metering_regions(shape, [person], config)[0] == "scene"
    assert _inside_metering_regions(shape, [posed], config)[0] == "scene"
    assert _inside_metering_regions(shape, [faced], config)[0] == "face"


def test_inside_room_meter_ignores_saturated_window_and_holds_good_room() -> None:
    profile = _inside_profile()
    profile.uvc_controls["exposure_time_absolute"] = 150
    profile.adaptive_exposure.scene_target_luma = 165
    profile.adaptive_exposure.scene_meter_percentile = 40.0
    profile.adaptive_exposure.deadband_luma = 10
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        profile,
        setter=lambda *args: writes.append(args),
    )
    frame = np.full((200, 300, 3), 165, dtype=np.uint8)
    frame[:110] = 255

    telemetry = controller.observe(frame, [], now=1.0)
    controller.close()

    assert telemetry["adaptive_exposure_source"] == "scene"
    assert telemetry["adaptive_exposure_measured_luma"] == 165.0
    assert telemetry["adaptive_exposure_decision"] == "deadband"
    assert writes == []


def test_inside_dark_person_never_owns_room_exposure() -> None:
    profile = _inside_profile()
    profile.uvc_controls["exposure_time_absolute"] = 110
    profile.adaptive_exposure.scene_target_luma = 150
    profile.adaptive_exposure.scene_meter_percentile = 40.0
    profile.adaptive_exposure.deadband_luma = 10
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        profile,
        setter=lambda *args: writes.append(args),
    )
    frame = np.full((200, 300, 3), 150, dtype=np.uint8)
    # This body covers well over 40% of the fixed room ROI. Without masking,
    # the room p40 falls to the clothing value and falsely requests brightening.
    frame[20:195, 70:220] = 20
    snapshot = SimpleNamespace(
        bbox=(70, 20, 220, 195),
        face_bbox=None,
        pose_keypoints=None,
    )

    telemetry = controller.observe(frame, [snapshot], now=1.0)
    controller.close()

    assert telemetry["adaptive_exposure_source"] == "scene"
    assert 145 <= float(telemetry["adaptive_exposure_measured_luma"]) <= 155
    assert telemetry["adaptive_exposure_decision"] == "deadband"
    assert writes == []


def test_inside_room_holds_when_close_person_hides_almost_all_room_pixels() -> None:
    profile = _inside_profile()
    profile.uvc_controls["exposure_time_absolute"] = 70
    profile.adaptive_exposure.scene_target_luma = 115
    profile.adaptive_exposure.scene_meter_percentile = 40.0
    profile.adaptive_exposure.deadband_luma = 10
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        profile,
        setter=lambda *args: writes.append(args),
    )
    frame = np.full((200, 300, 3), 115, dtype=np.uint8)
    frame[15:198, 20:270] = 20
    snapshot = SimpleNamespace(
        bbox=(20, 15, 270, 198),
        face_bbox=None,
        pose_keypoints=None,
    )

    telemetry = controller.observe(frame, [snapshot], now=1.0)
    controller.close()

    assert telemetry["adaptive_exposure_source"] == "scene"
    assert telemetry["adaptive_exposure_scene_luma"] is None
    assert telemetry["adaptive_exposure_measurement_samples"] == 0
    assert telemetry["adaptive_exposure_decision"] == "room_occluded_hold"
    assert writes == []


def test_inside_pose_never_owns_room_exposure() -> None:
    profile = _inside_profile()
    profile.uvc_controls["exposure_time_absolute"] = 110
    profile.adaptive_exposure.scene_target_luma = 150
    profile.adaptive_exposure.scene_meter_percentile = 40.0
    profile.adaptive_exposure.deadband_luma = 10
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        profile,
        setter=lambda *args: writes.append(args),
    )
    frame = np.full((200, 300, 3), 150, dtype=np.uint8)
    frame[55:126, 109:192] = 20
    keypoints = [(0.0, 0.0, 0.0)] * 17
    keypoints[5] = (120.0, 60.0, 0.9)
    keypoints[6] = (180.0, 60.0, 0.9)
    keypoints[11] = (130.0, 120.0, 0.9)
    keypoints[12] = (170.0, 120.0, 0.9)
    snapshot = SimpleNamespace(
        bbox=(80, 20, 220, 190),
        face_bbox=None,
        pose_keypoints=tuple(keypoints),
    )

    telemetry = controller.observe(frame, [snapshot], now=1.0)
    controller.close()

    assert telemetry["adaptive_exposure_source"] == "scene"
    assert 145 <= float(telemetry["adaptive_exposure_measured_luma"]) <= 155
    assert telemetry["adaptive_exposure_decision"] == "deadband"
    assert writes == []


def test_inside_close_face_holds_room_brightening_near_face_limit() -> None:
    profile = _inside_profile()
    profile.uvc_controls["exposure_time_absolute"] = 35
    profile.adaptive_exposure.scene_target_luma = 115
    profile.adaptive_exposure.close_face_target_luma = 100
    profile.adaptive_exposure.close_face_highlight_target_luma = 190
    profile.adaptive_exposure.close_face_height_ratio = 0.10
    profile.adaptive_exposure.face_meter_percentile = 50.0
    profile.adaptive_exposure.deadband_luma = 10
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        profile,
        setter=lambda *args: writes.append(args),
    )
    frame = np.full((200, 300, 3), 50, dtype=np.uint8)
    frame[20:100, 100:200] = 105
    snapshot = SimpleNamespace(
        bbox=(50, 10, 250, 195),
        face_bbox=(100, 20, 200, 100),
        face_age_frames=0,
        pose_keypoints=None,
        pose_direction="FRONT",
    )

    telemetry = controller.observe(frame, [snapshot], now=1.0)
    controller.close()

    assert telemetry["adaptive_exposure_source"] == "face"
    assert telemetry["adaptive_exposure_target_luma"] == 100.0
    assert telemetry["adaptive_exposure_decision"] == "close_face_hold"
    assert writes == []


def test_inside_dark_close_face_does_not_block_room_brightening_with_headroom() -> None:
    profile = _inside_profile()
    profile.uvc_controls["exposure_time_absolute"] = 35
    profile.adaptive_exposure.scene_target_luma = 115
    profile.adaptive_exposure.close_face_target_luma = 100
    profile.adaptive_exposure.close_face_highlight_target_luma = 190
    profile.adaptive_exposure.close_face_height_ratio = 0.10
    profile.adaptive_exposure.face_meter_percentile = 50.0
    profile.adaptive_exposure.deadband_luma = 10
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        profile,
        setter=lambda *args: writes.append(args),
    )
    frame = np.full((200, 300, 3), 50, dtype=np.uint8)
    frame[20:100, 100:200] = 65
    snapshot = SimpleNamespace(
        bbox=(80, 10, 220, 195),
        face_bbox=(100, 20, 200, 100),
        face_age_frames=0,
        pose_keypoints=None,
        pose_direction="FRONT",
    )

    telemetry = controller.observe(frame, [snapshot], now=1.0)
    _wait_for_write(writes)
    controller.close()

    assert telemetry["adaptive_exposure_source"] == "scene"
    assert telemetry["adaptive_exposure_target_luma"] == 115.0
    assert telemetry["adaptive_exposure_decision"] == "brighten_shutter"
    assert writes and writes[0][1] == "exposure_time_absolute"
    assert writes[0][2] > 35


def test_inside_close_face_midtone_caps_room_exposure() -> None:
    profile = _inside_profile()
    profile.uvc_controls["exposure_time_absolute"] = 70
    profile.adaptive_exposure.scene_target_luma = 115
    profile.adaptive_exposure.close_face_target_luma = 90
    profile.adaptive_exposure.close_face_highlight_target_luma = 190
    profile.adaptive_exposure.close_face_height_ratio = 0.10
    profile.adaptive_exposure.face_meter_percentile = 50.0
    profile.adaptive_exposure.deadband_luma = 10
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        profile,
        setter=lambda *args: writes.append(args),
    )
    frame = np.full((200, 300, 3), 115, dtype=np.uint8)
    frame[20:100, 100:200] = 125
    snapshot = SimpleNamespace(
        bbox=(80, 10, 220, 195),
        face_bbox=(100, 20, 200, 100),
        face_age_frames=0,
        pose_keypoints=None,
        pose_direction="FRONT",
    )

    telemetry = controller.observe(frame, [snapshot], now=1.0)
    _wait_for_write(writes)
    controller.close()

    assert telemetry["adaptive_exposure_source"] == "face"
    assert telemetry["adaptive_exposure_measured_luma"] == 125.0
    assert telemetry["adaptive_exposure_target_luma"] == 90.0
    assert telemetry["adaptive_exposure_decision"] == "darken_face"
    assert writes and writes[0][1] == "exposure_time_absolute"
    assert writes[0][2] < 70


def test_inside_dark_face_cannot_brighten_a_good_room() -> None:
    profile = _inside_profile()
    profile.uvc_controls["exposure_time_absolute"] = 110
    profile.adaptive_exposure.scene_target_luma = 150
    profile.adaptive_exposure.face_target_luma = 112
    profile.adaptive_exposure.close_face_target_luma = 100
    profile.adaptive_exposure.close_face_height_ratio = 0.10
    profile.adaptive_exposure.face_meter_percentile = 50.0
    profile.adaptive_exposure.deadband_luma = 10
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        profile,
        setter=lambda *args: writes.append(args),
    )
    frame = np.full((200, 300, 3), 150, dtype=np.uint8)
    frame[40:55, 130:170] = 70
    snapshot = SimpleNamespace(
        bbox=(80, 20, 220, 190),
        face_bbox=(130, 40, 170, 55),
        face_age_frames=0,
        pose_keypoints=None,
        pose_direction="FRONT",
    )

    telemetry = controller.observe(frame, [snapshot], now=1.0)
    controller.close()

    assert telemetry["adaptive_exposure_source"] == "scene"
    assert telemetry["adaptive_exposure_target_luma"] == 150.0
    assert telemetry["adaptive_exposure_decision"] == "deadband"
    assert writes == []


def test_inside_close_face_highlight_darkens_even_when_face_median_is_ok() -> None:
    profile = _inside_profile()
    profile.uvc_controls["exposure_time_absolute"] = 70
    profile.adaptive_exposure.scene_target_luma = 115
    profile.adaptive_exposure.face_target_luma = 105
    profile.adaptive_exposure.close_face_target_luma = 90
    profile.adaptive_exposure.close_face_highlight_target_luma = 200
    profile.adaptive_exposure.close_face_height_ratio = 0.10
    profile.adaptive_exposure.face_meter_percentile = 50.0
    profile.adaptive_exposure.deadband_luma = 10
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        profile,
        setter=lambda *args: writes.append(args),
    )
    frame = np.full((200, 300, 3), 115, dtype=np.uint8)
    # Most of the close face is already around the desired level, but a
    # doorway-lit patch is visibly hot. The p90 highlight brake should make a
    # small darkening move without requiring literal clipping.
    frame[20:100, 100:200] = 95
    frame[35:60, 115:145] = 230
    snapshot = SimpleNamespace(
        bbox=(50, 10, 250, 195),
        face_bbox=(100, 20, 200, 100),
        face_age_frames=0,
        pose_keypoints=None,
        pose_direction="FRONT",
    )

    telemetry = controller.observe(frame, [snapshot], now=1.0)
    _wait_for_write(writes)
    controller.close()

    assert telemetry["adaptive_exposure_source"] == "face"
    assert telemetry["adaptive_exposure_target_luma"] == 200.0
    assert float(telemetry["adaptive_exposure_measured_luma"]) > 200
    assert float(telemetry["adaptive_exposure_highlight_luma"]) > 200
    assert telemetry["adaptive_exposure_decision"] == "darken_face"
    assert writes and writes[0][1] == "exposure_time_absolute"
    assert 55 <= writes[0][2] < 70


def test_inside_close_face_can_reverse_recent_room_brighten_before_full_settle() -> None:
    profile = _inside_profile()
    profile.uvc_controls["exposure_time_absolute"] = 70
    profile.adaptive_exposure.scene_target_luma = 115
    profile.adaptive_exposure.close_face_target_luma = 90
    profile.adaptive_exposure.close_face_highlight_target_luma = 190
    profile.adaptive_exposure.close_face_height_ratio = 0.10
    profile.adaptive_exposure.face_meter_percentile = 50.0
    profile.adaptive_exposure.deadband_luma = 10
    profile.adaptive_exposure.post_write_settle_seconds = 0.45
    writes: list[tuple[int, str, int]] = []
    clock_now = [1.0]
    controller = AdaptiveExposureController(
        0,
        profile,
        setter=lambda *args: writes.append(args),
        clock=lambda: clock_now[0],
    )

    dark_room = np.full((200, 300, 3), 50, dtype=np.uint8)
    first = controller.observe(dark_room, [], now=1.0, captured_at=1.0)
    _wait_for_write(writes)
    assert first["adaptive_exposure_decision"] == "brighten_shutter"

    # Only 50 ms later, pose/face geometry becomes available and shows a hot
    # close face. This is allowed to reverse the brighten instead of waiting
    # the normal 450 ms room-control settle window.
    clock_now[0] = 1.05
    hot_face = np.full((200, 300, 3), 50, dtype=np.uint8)
    hot_face[20:100, 100:200] = 140
    snapshot = SimpleNamespace(
        bbox=(80, 10, 220, 195),
        face_bbox=(100, 20, 200, 100),
        face_age_frames=0,
        pose_keypoints=None,
        pose_direction="FRONT",
    )
    second = controller.observe(hot_face, [snapshot], now=1.05, captured_at=1.05)
    _wait_for_write(writes, count=2)
    controller.close()

    assert second["adaptive_exposure_source"] == "face"
    assert second["adaptive_exposure_decision"] == "darken_face"
    assert len(writes) == 2
    assert writes[1][1] == "exposure_time_absolute"
    assert writes[1][2] < writes[0][2]


def test_inside_normal_distance_face_highlight_does_not_override_room() -> None:
    profile = _inside_profile()
    profile.uvc_controls["exposure_time_absolute"] = 70
    profile.adaptive_exposure.scene_target_luma = 115
    profile.adaptive_exposure.face_target_luma = 105
    profile.adaptive_exposure.close_face_target_luma = 90
    profile.adaptive_exposure.close_face_highlight_target_luma = 200
    profile.adaptive_exposure.close_face_height_ratio = 0.10
    profile.adaptive_exposure.face_meter_percentile = 50.0
    profile.adaptive_exposure.deadband_luma = 10
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        profile,
        setter=lambda *args: writes.append(args),
    )
    frame = np.full((200, 300, 3), 115, dtype=np.uint8)
    frame[40:55, 130:170] = 105
    frame[40:44, 130:170] = 230
    snapshot = SimpleNamespace(
        bbox=(80, 20, 220, 190),
        face_bbox=(130, 40, 170, 55),
        face_age_frames=0,
        pose_keypoints=None,
        pose_direction="FRONT",
    )

    telemetry = controller.observe(frame, [snapshot], now=1.0)
    controller.close()

    assert telemetry["adaptive_exposure_source"] == "scene"
    assert telemetry["adaptive_exposure_target_luma"] == 115.0
    assert telemetry["adaptive_exposure_decision"] == "deadband"
    assert writes == []
