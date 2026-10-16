from __future__ import annotations

from types import SimpleNamespace
import time

import numpy as np
import pytest

from pipeline.cameras import adaptive_exposure as metering
from pipeline.cameras.adaptive_exposure import AdaptiveExposureController
from pipeline.runtime.config import AdaptiveExposureConfig, CameraProfile


def test_linear_quantile_matches_numpy_float32_reference() -> None:
    rng = np.random.default_rng(20261012)
    for count in (2, 3, 6, 20, 31):
        for quantile in (0.0, 0.13, 0.35, 0.5, 0.75, 0.91, 1.0):
            values = rng.normal(size=count).tolist()
            expected = float(
                np.quantile(np.asarray(values, dtype=np.float32), quantile)
            )
            assert metering._linear_quantile(values, quantile) == expected


def test_direct_color_luma_matches_previous_float32_expression() -> None:
    rng = np.random.default_rng(20261012)
    for shape in ((48, 48, 3), (51, 85, 3), (64, 100, 3)):
        sampled = rng.integers(0, 256, shape, dtype=np.uint8)
        pixels = sampled.astype(np.float32)
        expected = (
            pixels[..., 0] * 0.114
            + pixels[..., 1] * 0.587
            + pixels[..., 2] * 0.299
        )
        actual = (
            sampled[..., 0] * metering._LUMA_BLUE
            + sampled[..., 1] * metering._LUMA_GREEN
            + sampled[..., 2] * metering._LUMA_RED
        )
        assert np.array_equal(actual, expected)


def test_dense_metering_pixels_match_original_numpy_grid_indices(monkeypatch) -> None:
    """Test the complete room/background sample, not only index formulas."""
    rng = np.random.default_rng(2410)
    configuration = AdaptiveExposureConfig()

    def reference_index(value: int, origin: int, stride: int, count: int) -> int:
        return int(np.searchsorted(origin + stride * np.arange(count), value))

    for width, height in ((640, 384), (1920, 1080)):
        for _ in range(4):
            frame = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
            people = []
            for _ in range(30):
                x1 = int(rng.integers(-50, width + 50))
                y1 = int(rng.integers(-50, height + 50))
                x2 = x1 + int(rng.integers(1, max(2, width // 3)))
                y2 = y1 + int(rng.integers(1, max(2, height // 3)))
                people.append(SimpleNamespace(bbox=(x1, y1, x2, y2)))
            actual_room = metering._inside_room_sample_stats(frame, configuration, people)
            actual_scene = metering._scene_sample_stats(frame, 37.5, snapshots=people)
            with monkeypatch.context() as patch:
                patch.setattr(metering, "_sample_start_index", reference_index)
                old_room = metering._inside_room_sample_stats(frame, configuration, people)
                old_scene = metering._scene_sample_stats(frame, 37.5, snapshots=people)
            assert actual_room == old_room
            assert actual_scene == old_scene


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


def test_outside_production_profile_freezes_exposure_while_person_is_present() -> None:
    from pathlib import Path

    from pipeline.runtime.config import load_production_config

    profile = load_production_config(
        Path("pipeline/runtime/config.json")
    ).app.camera.profiles["outside"]
    profile.uvc_controls.update(
        {"gain": 1000, "exposure_time_absolute": 120}
    )
    writes: list[tuple[int, str, int]] = []
    frame = np.full((200, 300, 3), 245, dtype=np.uint8)
    frame[20:190, 70:230] = 10
    snapshot = SimpleNamespace(
        bbox=(70, 20, 230, 190),
        face_bbox=(120, 30, 180, 90),
        face_age_frames=0,
    )
    controller = AdaptiveExposureController(
        0,
        profile,
        setter=lambda *args: writes.append(args),
    )

    telemetry = controller.observe(frame, [snapshot], now=1.0)
    controller.close()

    assert telemetry["adaptive_exposure_source"] == "subject_hold"
    assert telemetry["adaptive_exposure_decision"] == "outside_subject_hold"
    # Camera B does not meter at all while a person is present. The current
    # empty-scene baseline stays frozen regardless of silhouette/glow/background.
    assert writes == []


def test_inside_production_profile_spends_gain_before_long_shutter() -> None:
    from pathlib import Path

    from pipeline.runtime.config import load_production_config

    profile = load_production_config(
        Path("pipeline/runtime/config.json")
    ).app.camera.profiles["inside"]

    profile.adaptive_exposure.post_write_settle_seconds = 0
    profile.adaptive_exposure.update_interval_seconds = 0
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(0, profile, setter=lambda *args: writes.append(args))
    dark = np.full((120, 160, 3), 20, dtype=np.uint8)
    preferred_shutter = profile.uvc_controls["exposure_time_absolute"]
    initial_gain = profile.uvc_controls["gain"]
    controller.observe(dark, [], now=1.0)
    _wait_for_write(writes)
    assert writes[0][1] == "gain"
    assert writes[0][2] > initial_gain

    controller.set_current_control("gain", profile.adaptive_exposure.max_exposure)
    controller.observe(dark, [], now=2.0)
    _wait_for_write(writes, 2)
    controller.close()
    assert writes[1][1] == "exposure_time_absolute"
    assert preferred_shutter < writes[1][2] <= profile.adaptive_exposure.max_shutter_exposure


def test_inside_production_profile_brakes_only_near_real_washout() -> None:
    from pathlib import Path

    from pipeline.runtime.config import load_production_config

    profile = load_production_config(
        Path("pipeline/runtime/config.json")
    ).app.camera.profiles["inside"]
    policy = profile.adaptive_exposure
    snapshot = SimpleNamespace(
        bbox=(80, 10, 220, 195),
        face_bbox=(100, 20, 200, 100),
        face_age_frames=0,
        pose_keypoints=None,
        pose_direction="FRONT",
    )

    safe_writes: list[tuple[int, str, int]] = []
    safe_controller = AdaptiveExposureController(
        0,
        profile,
        setter=lambda *args: safe_writes.append(args),
    )
    safe_frame = np.full((200, 300, 3), int(policy.scene_target_luma), dtype=np.uint8)
    safe_frame[20:100, 100:200] = int(policy.close_face_highlight_target_luma - policy.deadband_luma - 5)
    safe = safe_controller.observe(safe_frame, [snapshot], now=1.0)
    safe_controller.close()

    assert safe["adaptive_exposure_decision"] == "deadband"
    assert safe_writes == []

    hot_writes: list[tuple[int, str, int]] = []
    hot_controller = AdaptiveExposureController(
        0,
        profile,
        setter=lambda *args: hot_writes.append(args),
    )
    hot_frame = np.full((200, 300, 3), int(policy.scene_target_luma), dtype=np.uint8)
    hot_frame[20:100, 100:200] = int(policy.close_face_highlight_target_luma + 15)
    hot = hot_controller.observe(hot_frame, [snapshot], now=1.0)
    _wait_for_write(hot_writes)
    hot_controller.close()

    assert hot["adaptive_exposure_source"] == "face"
    assert hot["adaptive_exposure_target_luma"] == policy.close_face_highlight_target_luma
    assert hot["adaptive_exposure_decision"] == "darken_face"
    assert len(hot_writes) == 1
    assert hot_writes[0][1] == "gain"
    assert hot_writes[0][2] < profile.uvc_controls["gain"]


def test_outside_production_profile_waits_after_person_leaves_before_metering() -> None:
    from pathlib import Path

    from pipeline.runtime.config import load_production_config

    profile = load_production_config(
        Path("pipeline/runtime/config.json")
    ).app.camera.profiles["outside"]
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        profile,
        setter=lambda *args: writes.append(args),
    )
    person = SimpleNamespace(bbox=(20, 10, 140, 115))

    first = controller.observe(
        np.full((120, 160, 3), 120, dtype=np.uint8), [person], now=1.0
    )
    grace = controller.observe(
        np.full((120, 160, 3), 120, dtype=np.uint8), [], now=2.5
    )
    resumed = controller.observe(
        np.full((120, 160, 3), 120, dtype=np.uint8), [], now=3.1
    )
    _wait_for_write(writes)
    controller.close()

    assert first["adaptive_exposure_source"] == "subject_hold"
    assert grace["adaptive_exposure_source"] == "subject_hold"
    assert resumed["adaptive_exposure_source"] == "scene"
    assert writes and writes[0][1] == "exposure_time_absolute"


def test_outside_production_profile_spends_small_shutter_range_before_more_gain() -> None:
    from pathlib import Path

    from pipeline.runtime.config import load_production_config

    profile = load_production_config(
        Path("pipeline/runtime/config.json")
    ).app.camera.profiles["outside"]
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        profile,
        setter=lambda *args: writes.append(args),
    )

    controller.observe(np.full((120, 160, 3), 120, dtype=np.uint8), [], now=1.0)
    _wait_for_write(writes)
    controller.close()

    assert writes
    assert writes[0][1] == "exposure_time_absolute"
    assert 30 < writes[0][2] <= 80


def test_outside_production_low_light_exits_to_manual_start() -> None:
    from pathlib import Path

    from pipeline.runtime.config import load_production_config

    profile = load_production_config(
        Path("pipeline/runtime/config.json")
    ).app.camera.profiles["outside"]
    profile.uvc_controls.update(
        {
            "gain": 16_000,
            "exposure_time_absolute": 180,
            "auto_exposure": 0,
            "backlight_compensation": 1,
        }
    )
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        profile,
        setter=lambda *args: writes.append(args),
    )

    controller.observe(np.full((120, 160, 3), 220, dtype=np.uint8), [], now=10.0)
    _wait_for_write(writes, 4)
    controller.close()

    assert writes == [
        (0, "auto_exposure", 1),
        (0, "exposure_time_absolute", 80),
        (0, "gain", 100),
        (0, "backlight_compensation", 0),
    ]


def test_outside_production_enters_low_light_only_from_clear_background() -> None:
    from pathlib import Path

    from pipeline.runtime.config import load_production_config

    profile = load_production_config(
        Path("pipeline/runtime/config.json")
    ).app.camera.profiles["outside"]
    profile.uvc_controls.update(
        {
            "gain": 16_000,
            "exposure_time_absolute": 180,
            "auto_exposure": 1,
            "backlight_compensation": 0,
        }
    )
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        profile,
        setter=lambda *args: writes.append(args),
    )
    dark = np.full((120, 160, 3), 20, dtype=np.uint8)
    person = SimpleNamespace(bbox=(20, 10, 140, 115))

    held = controller.observe(dark, [person], now=1.0)
    first_clear = controller.observe(dark, [], now=3.1)
    controller.observe(dark, [], now=4.7)
    _wait_for_write(writes, 2)
    controller.close()

    assert held["adaptive_exposure_source"] == "subject_hold"
    assert first_clear["adaptive_exposure_source"] == "scene"
    assert writes == [
        (0, "backlight_compensation", 1),
        (0, "auto_exposure", 0),
    ]


def test_outside_production_profile_can_slowly_relearn_bright_empty_background() -> None:
    from pathlib import Path

    from pipeline.runtime.config import load_production_config

    profile = load_production_config(
        Path("pipeline/runtime/config.json")
    ).app.camera.profiles["outside"]
    profile.uvc_controls.update(
        {"gain": 1000, "exposure_time_absolute": 120}
    )
    writes: list[tuple[int, str, int]] = []
    controller = AdaptiveExposureController(
        0,
        profile,
        setter=lambda *args: writes.append(args),
    )

    controller.observe(np.full((120, 160, 3), 255, dtype=np.uint8), [], now=1.0)
    _wait_for_write(writes)
    controller.close()

    assert writes
    assert writes[0][1] == "gain"
    assert 100 <= writes[0][2] < 1000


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


def test_firmware_low_light_owns_dark_scene_then_restores_manual_controls() -> None:
    writes: list[tuple[int, str, int]] = []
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
    controller = AdaptiveExposureController(
        0,
        profile,
        setter=lambda *args: writes.append(args),
    )

    dark = controller.observe(np.full((180, 320, 3), 20, dtype=np.uint8), [], now=1.0)
    assert dark["adaptive_exposure_firmware_low_light_active"] is True
    assert writes == []

    controller.observe(np.full((180, 320, 3), 220, dtype=np.uint8), [], now=2.0)
    _wait_for_write(writes, 4)
    controller.close()

    assert writes == [
        (0, "auto_exposure", 1),
        (0, "exposure_time_absolute", 15),
        (0, "gain", 16_000),
        (0, "backlight_compensation", 0),
    ]


def test_firmware_shutter_readback_is_separate_from_manual_ceiling() -> None:
    profile = _profile(
        control_name="gain",
        min_exposure=100,
        max_exposure=16_000,
        max_shutter_exposure=180,
        firmware_low_light_available=True,
    )
    profile.uvc_controls = {
        "gain": 16_000, "exposure_time_absolute": 180,
        "auto_exposure": 0, "backlight_compensation": 1,
    }
    controls = {"gain": 800, "exposure_time_absolute": 330}
    controller = AdaptiveExposureController(
        0, profile, setter=lambda *_args: None,
        getter=lambda _index, name: controls[name],
    )
    try:
        controller._maybe_probe_firmware_exposure()
        telemetry = controller.telemetry()
        assert telemetry["adaptive_exposure_shutter_exposure"] == 180
        assert telemetry["adaptive_exposure_max_shutter_exposure"] == 180
        assert telemetry["adaptive_exposure_firmware_exposure"] == 800
        assert telemetry["adaptive_exposure_firmware_shutter_exposure"] == 330

        controller.set_current_control("auto_exposure", 1)
        assert controller.telemetry()["adaptive_exposure_firmware_shutter_exposure"] is None
    finally:
        controller.close()


def test_dark_scene_can_reach_gain_ceiling_despite_minimum_change_hysteresis() -> None:
    writes: list[tuple[int, str, int]] = []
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
    controller = AdaptiveExposureController(
        0,
        profile,
        setter=lambda *args: writes.append(args),
    )
    telemetry = controller.observe(np.full((180, 320, 3), 3, dtype=np.uint8), [], now=1.0)
    _wait_for_write(writes)
    controller.close()

    assert telemetry["adaptive_exposure_requested_exposure"] == 16_000
    assert writes == [(0, "gain", 16_000)]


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
            darken_filter_speed=1.0,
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


def test_scene_darkening_can_be_slower_than_brightening() -> None:
    writes: list[tuple[int, str, int]] = []
    profile = _profile(
        control_name="gain",
        initial_exposure=100,
        min_exposure=1,
        max_exposure=1000,
        shutter_control_name=None,
        scene_target_luma=100,
        filter_speed=0.25,
        darken_filter_speed=0.08,
        min_step_ratio=0.50,
        max_step_ratio=2.00,
        min_change_ratio=0.0,
        post_write_settle_seconds=0.0,
    )
    controller = AdaptiveExposureController(
        0,
        profile,
        setter=lambda *args: writes.append(args),
    )

    controller.observe(np.full((120, 160, 3), 200, dtype=np.uint8), [], now=1.0)
    _wait_for_write(writes)
    controller.close()

    # Raw target ratio is 0.5. With 0.08 darkening damping the gain only
    # moves 100 -> 96, rather than applying the 0.25 brighten damping (88).
    assert writes == [(0, "gain", 96)]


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


def test_inside_uses_only_current_or_projected_face_evidence() -> None:
    frame = np.full((200, 300, 3), 115, dtype=np.uint8)
    frame[20:100, 100:200] = 230

    stale_raw_face = SimpleNamespace(
        bbox=(50, 10, 250, 195),
        face_bbox=(100, 20, 200, 100),
        face_age_frames=30,
        pose_keypoints=None,
        pose_direction="FRONT",
    )
    stale_controller = AdaptiveExposureController(
        0,
        _inside_profile(),
        setter=lambda *_args: None,
    )
    stale = stale_controller.observe(frame, [stale_raw_face], now=1.0)
    stale_controller.close()

    projected_face = SimpleNamespace(
        bbox=(50, 10, 250, 195),
        face_bbox=(20, 20, 60, 60),
        metering_face_bbox=(100, 20, 200, 100),
        face_age_frames=240,
        pose_keypoints=None,
        pose_direction="FRONT",
    )
    projected_controller = AdaptiveExposureController(
        0,
        _inside_profile(),
        setter=lambda *_args: None,
    )
    projected = projected_controller.observe(frame, [projected_face], now=1.0)
    projected_controller.close()

    assert stale["adaptive_exposure_source"] == "scene"
    assert projected["adaptive_exposure_source"] == "face"
    assert projected["adaptive_exposure_decision"] == "darken_face"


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


def test_inside_close_face_holds_room_brightening_near_highlight_limit() -> None:
    profile = _inside_profile()
    profile.uvc_controls["exposure_time_absolute"] = 35
    profile.adaptive_exposure.scene_target_luma = 115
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
    frame[20:100, 100:200] = 185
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
    assert telemetry["adaptive_exposure_target_luma"] == 190.0
    assert telemetry["adaptive_exposure_decision"] == "close_face_hold"
    assert writes == []


def test_inside_dark_close_face_does_not_block_room_brightening_with_headroom(
    monkeypatch,
) -> None:
    profile = _inside_profile()
    profile.uvc_controls["exposure_time_absolute"] = 35
    profile.adaptive_exposure.scene_target_luma = 115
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
    face_sample_calls = 0
    original_region_samples = metering._region_samples_stats

    def count_region_samples(*args, **kwargs):
        nonlocal face_sample_calls
        face_sample_calls += 1
        return original_region_samples(*args, **kwargs)

    monkeypatch.setattr(metering, "_region_samples_stats", count_region_samples)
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
    assert face_sample_calls == 0
    assert writes and writes[0][1] == "exposure_time_absolute"
    assert writes[0][2] > 35


def test_inside_close_face_safe_highlights_do_not_darken_good_room() -> None:
    profile = _inside_profile()
    profile.uvc_controls["exposure_time_absolute"] = 70
    profile.adaptive_exposure.scene_target_luma = 115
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

    assert telemetry["adaptive_exposure_source"] == "scene"
    assert telemetry["adaptive_exposure_target_luma"] == 115.0
    assert telemetry["adaptive_exposure_decision"] == "deadband"
    assert writes == []


def test_inside_safe_close_face_headroom_matches_exact_metering(monkeypatch) -> None:
    """The headroom proof may skip work, never change the exposure decision."""
    rng = np.random.default_rng(20261014)
    snapshots = [
        SimpleNamespace(
            bbox=(20 + 42 * index, 8, 82 + 42 * index, 190),
            face_bbox=(30 + 42 * index, 24, 68 + 42 * index, 72),
            face_age_frames=0,
            pose_keypoints=None,
            pose_direction="FRONT",
        )
        for index in range(6)
    ]

    for _ in range(8):
        # Every channel is strictly below 180, the configured 190 highlight
        # limit minus its 10-luma deadband. The exact Gaussian p90 therefore
        # cannot reach the hold/darken threshold.
        frame = rng.integers(35, 180, (200, 300, 3), dtype=np.uint8)
        profile = _inside_profile()
        profile.uvc_controls["exposure_time_absolute"] = 70
        profile.adaptive_exposure.scene_target_luma = 115
        profile.adaptive_exposure.close_face_highlight_target_luma = 190
        profile.adaptive_exposure.close_face_height_ratio = 0.10
        profile.adaptive_exposure.deadband_luma = 10

        reference_writes: list[tuple[int, str, int]] = []
        with monkeypatch.context() as patch:
            patch.setattr(
                metering,
                "_regions_luma_upper_bound_below",
                lambda *_args, **_kwargs: None,
            )
            reference = AdaptiveExposureController(
                0,
                profile,
                setter=lambda *args: reference_writes.append(args),
            )
            reference_telemetry = reference.observe(frame, snapshots, now=1.0)
            if reference_telemetry["adaptive_exposure_control_direction"] != "hold":
                _wait_for_write(reference_writes)
            reference.close()

        candidate_writes: list[tuple[int, str, int]] = []
        candidate = AdaptiveExposureController(
            0,
            profile,
            setter=lambda *args: candidate_writes.append(args),
        )
        candidate_telemetry = candidate.observe(frame, snapshots, now=1.0)
        if candidate_telemetry["adaptive_exposure_control_direction"] != "hold":
            _wait_for_write(candidate_writes)
        candidate.close()

        for key in (
            "adaptive_exposure_source",
            "adaptive_exposure_raw_measured_luma",
            "adaptive_exposure_measured_luma",
            "adaptive_exposure_target_luma",
            "adaptive_exposure_decision",
            "adaptive_exposure_requested_exposure",
            "adaptive_exposure_shutter_exposure",
            "adaptive_exposure_measurement_samples",
            "adaptive_exposure_roi_count",
            "adaptive_exposure_clipped_fraction",
            "adaptive_exposure_highlight_luma",
            "adaptive_exposure_scene_luma",
            "adaptive_exposure_scene_clipped_fraction",
            "adaptive_exposure_control_direction",
        ):
            assert candidate_telemetry[key] == reference_telemetry[key]
        assert candidate_writes == reference_writes


def test_inside_dark_face_cannot_brighten_a_good_room() -> None:
    profile = _inside_profile()
    profile.uvc_controls["exposure_time_absolute"] = 110
    profile.adaptive_exposure.scene_target_luma = 150
    profile.adaptive_exposure.face_target_luma = 112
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


def test_inside_close_face_highlight_darkens_even_when_face_median_is_ok(
    monkeypatch,
) -> None:
    profile = _inside_profile()
    profile.uvc_controls["exposure_time_absolute"] = 70
    profile.adaptive_exposure.scene_target_luma = 115
    profile.adaptive_exposure.face_target_luma = 105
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
    face_sample_calls = 0
    original_region_samples = metering._region_samples_stats

    def count_region_samples(*args, **kwargs):
        nonlocal face_sample_calls
        face_sample_calls += 1
        return original_region_samples(*args, **kwargs)

    monkeypatch.setattr(metering, "_region_samples_stats", count_region_samples)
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
    assert face_sample_calls == 1
    assert writes and writes[0][1] == "exposure_time_absolute"
    assert 55 <= writes[0][2] < 70


def test_inside_close_face_can_reverse_recent_room_brighten_before_full_settle() -> None:
    profile = _inside_profile()
    profile.uvc_controls["exposure_time_absolute"] = 70
    profile.adaptive_exposure.scene_target_luma = 115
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
    hot_face[20:100, 100:200] = 220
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


def test_inside_normal_distance_face_highlight_does_not_override_room(monkeypatch) -> None:
    profile = _inside_profile()
    profile.uvc_controls["exposure_time_absolute"] = 70
    profile.adaptive_exposure.scene_target_luma = 115
    profile.adaptive_exposure.face_target_luma = 105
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
    face_sample_calls = 0
    original_region_samples = metering._region_samples_stats

    def count_region_samples(*args, **kwargs):
        nonlocal face_sample_calls
        face_sample_calls += 1
        return original_region_samples(*args, **kwargs)

    monkeypatch.setattr(metering, "_region_samples_stats", count_region_samples)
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
    assert telemetry["adaptive_exposure_roi_count"] == 1
    assert face_sample_calls == 0
    assert writes == []

@pytest.mark.parametrize(
    ("low_light", "firmware_gain", "firmware_shutter", "expected_controls"),
    [
        (False, 800, 330, (123, 45)),
        (True, 800, 330, (800, 330)),
        (True, None, None, (None, None)),
        (True, 800, None, (800, None)),
    ],
)
def test_recording_telemetry_uses_active_controls(
    low_light, firmware_gain, firmware_shutter, expected_controls,
) -> None:
    from pipeline.cameras.adaptive_exposure import ExposureTelemetry

    # A manual ceiling must not masquerade as an automatic shutter readback.
    state = ExposureTelemetry(
        exposure=123, shutter_exposure=45, firmware_low_light_active=low_light,
        firmware_exposure=firmware_gain, firmware_shutter_exposure=firmware_shutter,
        measured_luma=67.25, scene_clipped_fraction=0.125,
    )
    from threading import Lock
    controller = object.__new__(AdaptiveExposureController)
    controller._lock = Lock()
    controller._telemetry = state
    assert controller.recording_telemetry() == {
        "gain": expected_controls[0],
        "shutter": expected_controls[1],
        "firmware_low_light": low_light,
        "metered_luma": 67.25,
        "clipped_fraction": 0.125,
    }
