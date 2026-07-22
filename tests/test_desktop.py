from __future__ import annotations

import time
import threading
from pathlib import Path

from PySide6.QtWidgets import QApplication, QBoxLayout
import numpy as np

from smartcampus.preview_ipc import PreviewStreamWriter, write_status

from smartcampus.desktop import (
    _FullscreenStageWindow,
    _default_camera_indices,
    _fullscreen_layout_direction,
    _PreviewFreshnessMonitor,
    fit_frame_to_size,
    format_enrollment_session_summary,
    format_metric_value,
    format_work_split_parts,
    parse_args,
    resolve_desktop_config_path,
)
import smartcampus.desktop as desktop_module
from smartcampus.desktop import DesktopWindow


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_fullscreen_layout_auto_follows_display_shape() -> None:
    assert _fullscreen_layout_direction("auto", width=1920, height=1080, feed_count=2) == "horizontal"
    assert _fullscreen_layout_direction("auto", width=1080, height=1920, feed_count=2) == "vertical"


def test_fullscreen_layout_honors_explicit_mode_and_single_feed() -> None:
    assert _fullscreen_layout_direction("vertical", width=1920, height=1080, feed_count=2) == "vertical"
    assert _fullscreen_layout_direction("horizontal", width=1080, height=1920, feed_count=2) == "horizontal"
    assert _fullscreen_layout_direction("vertical", width=1080, height=1920, feed_count=1) == "horizontal"


def test_fullscreen_window_switches_between_side_and_stack() -> None:
    _app()
    window = _FullscreenStageWindow(["A", "B"], layout_mode="horizontal")

    assert window.stage_layout.direction() == QBoxLayout.Direction.LeftToRight
    window.setLayoutMode("vertical")
    assert window.stage_layout.direction() == QBoxLayout.Direction.TopToBottom
    assert window.mode_buttons["vertical"].isChecked()

    window.close()


def test_external_engine_mode_reads_ipc_without_enumerating_cameras(tmp_path) -> None:
    _app()
    runtime = _FakeDesktopRuntime()
    runtime.runtime_cameras = lambda: (_ for _ in ()).throw(AssertionError("must not enumerate cameras"))
    camera_a = {
        "index": 2,
        "name": "16MP USB Camera",
        "profile_id": "jetson_16mp_usb",
        "doorway_role": "inside_cam",
    }
    camera_b = {
        "index": 0,
        "name": "Arducam B0497",
        "profile_id": "jetson_arducam_b0497",
        "doorway_role": "outside_cam",
    }
    with PreviewStreamWriter("A", ipc_dir=tmp_path, max_width=32, max_height=24) as writer:
        writer.publish(np.full((24, 32, 3), 80, dtype=np.uint8), frame_index=7)
        write_status(
            {
                "state": "running",
                "pid": 99,
                "jobs": {
                    "A": {
                        "job_id": "external-a",
                        "camera": camera_a,
                        "status": "running",
                        "error": None,
                        "metrics": {"current_processed_fps": 12.5, "source_width": 2320, "source_height": 1744},
                        "tracks": [],
                        "confirmed_inside_labels": ["Student One"],
                    },
                    "B": {
                        "job_id": "external-b",
                        "camera": camera_b,
                        "status": "running",
                        "error": None,
                        "metrics": {"current_processed_fps": 20.0, "source_width": 1920, "source_height": 1080},
                        "tracks": [],
                        "confirmed_inside_labels": [],
                    },
                },
            },
            ipc_dir=tmp_path,
        )
        window = DesktopWindow(runtime, external_engine_mode=True, ipc_dir=tmp_path)
        window._tick_external_engine()

        assert window.status_chip.text() == "RUNNING x2"
        assert window.run_toggle_button.isEnabled() is True
        assert window.external_preview_sequences["A"] > 0
        assert {camera["index"] for camera in window.current_camera_devices} == {0, 2}
        assert "Student One" in window.inside_occupancy_summary.text()
        window.close()


class _FakeDesktopRuntime:
    def __init__(self) -> None:
        self.created_jobs: list[tuple[int, dict]] = []
        self.created_job_pairs: list[tuple[dict[str, int], dict]] = []
        self.jobs_by_id: dict[str, dict] = {}
        self.config_path = None
        self.stage_frame_index = 0
        self.identity_profiles_payload = {"profiles": []}
        self.camera_controls_payload = {"controls": []}

    def get_model_presets(self):
        return {
            "presets": [
                {
                    "id": "yolo26s-bytetrack-adaface-efficient",
                    "label": "Efficient",
                    "description": "Test preset",
                    "available": True,
                    "reason": None,
                    "config": {
                        "model": {
                            "preset_id": "yolo26s-bytetrack-adaface-efficient",
                            "face_backend": "adaface",
                            "person_confidence": 0.3,
                        },
                        "camera": {},
                        "face": {
                            "hold_threshold": 0.42,
                            "match_threshold": 0.62,
                            "match_margin": 0.08,
                            "min_face_size": 50,
                            "face_check_interval": 2,
                        },
                        "doorway": {},
                    },
                }
            ]
        }

    def system_resources(self):
        return {
            "memory_total_bytes": 8 * 1024**3,
            "memory_available_bytes": 4 * 1024**3,
            "process_rss_bytes": 512 * 1024**2,
            "memory_pressure": "normal",
        }

    def list_stress_presets(self):
        return {"stress_presets": []}

    def load_app_config(self):
        return {
            "model": {"preset_id": None},
            "camera": {},
            "face": {},
            "doorway": {},
        }

    def runtime_cameras(self):
        return {"cameras": []}

    def camera_controls(self, camera_index: int):
        return {
            "camera_index": camera_index,
            "camera_name": f"Camera {camera_index}",
            "profile_id": "default",
            **self.camera_controls_payload,
        }

    def get_active_enrollment(self, _backend_id):
        return {"embedding_backend": "adaface", "identities": [], "labels": [], "count": 0}

    def get_identity_profiles(self, _backend_id):
        return self.identity_profiles_payload

    def list_benchmark_events(self):
        return {"events": []}

    def list_benchmark_suites(self):
        return {"suites": []}

    def stop_camera_preview(self, camera_index=None):
        return None

    def preview_camera(self, camera_index: int):
        frame = np.full((12, 16, 3), 40 + camera_index, dtype=np.uint8)
        return {
            "frame": frame,
            "width": 16,
            "height": 12,
            "fps": 30.0,
            "backend": "DSHOW",
            "fourcc": "MJPG",
            "requested_width": 16,
            "requested_height": 12,
            "requested_fps": 30.0,
            "requested_backend": "DSHOW",
            "requested_fourcc": "MJPG",
            "profile_id": "default",
            "exposure": 0.0,
            "auto_exposure": 1.0,
        }

    def create_camera_job(self, camera_index: int, config: dict):
        self.created_jobs.append((camera_index, config))
        payload = {"job_id": f"job-{camera_index}", "status": "running", "metrics": {}, "tracks": [], "events": []}
        self.jobs_by_id[payload["job_id"]] = payload
        return payload

    def create_camera_job_pair(self, camera_indices: dict[str, int], config: dict):
        self.created_job_pairs.append((camera_indices, config))
        jobs = {
            slot_id: {"job_id": f"job-{camera_index}", "status": "running", "metrics": {}, "tracks": [], "events": []}
            for slot_id, camera_index in camera_indices.items()
        }
        self.jobs_by_id.update({payload["job_id"]: payload for payload in jobs.values()})
        return {
            "jobs": jobs
        }

    def get_job(self, job_id: str):
        return self.jobs_by_id[job_id]

    def get_latest_stage_frame(self, job_id: str):
        frame_value = 50 if job_id.endswith("0") else 80
        return {
            "frame_index": self.stage_frame_index,
            "frame": np.full((12, 16, 3), frame_value, dtype=np.uint8),
        }


def test_format_enrollment_session_summary_includes_instruction_and_rejection() -> None:
    summary = format_enrollment_session_summary(
        {
            "status": "collecting",
            "accepted_count": 0,
            "target_count": 8,
            "instruction": "Look forward",
            "latest_rejection_reason": "No usable face embedding yet",
        },
        "fallback",
    )

    assert summary == "collecting | 0/8 | Look forward | No usable face embedding yet"


def test_format_enrollment_session_summary_uses_fallback_when_session_missing() -> None:
    assert format_enrollment_session_summary(None, "Waiting for face evidence") == "Waiting for face evidence"


def test_format_metric_value_formats_numbers_and_missing_values() -> None:
    assert format_metric_value(16.222) == "16.22"
    assert format_metric_value(38.84, decimals=1, suffix=" ms") == "38.8 ms"
    assert format_metric_value(None) == "--"


def test_format_work_split_parts_use_fixed_short_segments() -> None:
    assert format_work_split_parts(33.8, None, 2.6, 1.2) == ("det 33.8", "face --", "post 2.6", "other 1.2")


def test_camera_controls_auto_select_the_only_camera() -> None:
    _app()
    window = DesktopWindow(_FakeDesktopRuntime())

    window._populate_camera_control_devices([{"name": "Arducam", "index": 4}])

    assert window.camera_control_combo is not None
    assert window.camera_control_combo.currentData() == 4
    window.close()


def test_camera_control_poll_updates_existing_editor_without_rebuilding() -> None:
    _app()
    runtime = _FakeDesktopRuntime()
    runtime.camera_controls_payload = {
        "controls": [
            {
                "name": "exposure_time_absolute",
                "label": "Exposure Time Absolute",
                "type": "integer",
                "value": 66,
                "minimum": 1,
                "maximum": 1000,
                "step": 1,
                "default": 150,
            }
        ]
    }
    window = DesktopWindow(runtime)
    window._populate_camera_control_devices([{"name": "Arducam", "index": 4}])
    editor = window.camera_control_editors["exposure_time_absolute"]

    runtime.camera_controls_payload["controls"][0]["value"] = 320
    window._apply_polled_camera_control_values(runtime.camera_controls(4))

    assert window.camera_control_editors["exposure_time_absolute"] is editor
    assert editor.value() == 320
    window.close()


def test_fit_frame_to_size_downscales_without_upscaling() -> None:
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    downscaled = fit_frame_to_size(frame, 960, 540)
    unchanged = fit_frame_to_size(frame, 4000, 3000)

    assert downscaled.shape == (540, 960, 3)
    assert unchanged is frame


def test_resolve_desktop_config_path_prefers_explicit_config(tmp_path: Path) -> None:
    explicit = tmp_path / "custom.json"

    assert resolve_desktop_config_path(explicit) == explicit


def test_desktop_terminal_flag_is_consumed_before_qt_arguments() -> None:
    args, qt_args = parse_args(["--terminal", "--platform", "offscreen"])

    assert args.terminal is True
    assert qt_args == ["--platform", "offscreen"]


def test_resolve_desktop_config_path_uses_env_override(monkeypatch, tmp_path: Path) -> None:
    env_config = tmp_path / "env.json"
    monkeypatch.setenv(desktop_module.SMARTCAMPUS_CONFIG_ENV, str(env_config))
    monkeypatch.setattr(desktop_module, "_looks_like_jetson", lambda: False)

    assert resolve_desktop_config_path() == env_config


def test_resolve_desktop_config_path_uses_jetson_runtime_config(monkeypatch, tmp_path: Path) -> None:
    jetson_config = tmp_path / "jetson_runtime_config.json"
    jetson_config.write_text("{}", encoding="utf-8")
    monkeypatch.delenv(desktop_module.SMARTCAMPUS_CONFIG_ENV, raising=False)
    monkeypatch.setattr(desktop_module, "_looks_like_jetson", lambda: True)
    monkeypatch.setattr(desktop_module, "JETSON_RUNTIME_CONFIG", jetson_config)

    assert resolve_desktop_config_path() == jetson_config


def test_resolve_desktop_config_path_falls_back_to_repo_config(monkeypatch, tmp_path: Path) -> None:
    root = tmp_path / "repo"
    monkeypatch.delenv(desktop_module.SMARTCAMPUS_CONFIG_ENV, raising=False)
    monkeypatch.setattr(desktop_module, "_looks_like_jetson", lambda: False)
    monkeypatch.setattr(desktop_module, "ROOT_DIR", root)

    assert resolve_desktop_config_path() == root / "config.json"


def test_preview_freshness_monitor_tracks_unique_frames() -> None:
    monitor = _PreviewFreshnessMonitor()
    frame_a = np.zeros((32, 32, 3), dtype=np.uint8)
    frame_b = np.zeros((32, 32, 3), dtype=np.uint8)
    frame_b[0, 0, 1] = 255

    first = monitor.update(frame_a, 0.0)
    second = monitor.update(frame_b, 100.0)

    assert first["unique_fps"] is None
    assert second["current_unique_fps"] == 10.0
    assert second["unique_fps"] == 10.0
    assert second["repeated_frames"] == 0
    assert second["is_repeated"] is False


def test_preview_freshness_monitor_uses_rolling_current_fps() -> None:
    monitor = _PreviewFreshnessMonitor()

    result = None
    timestamp_ms = 0.0
    for index in range(61):
        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        frame[0, 0, 1] = index + 1
        result = monitor.update(frame, timestamp_ms)
        timestamp_ms += 1000.0 / 30.0

    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    frame[0, 0, 1] = 200
    result = monitor.update(frame, timestamp_ms + 1.0)

    assert result is not None
    assert 29.0 <= result["current_delivered_fps"] <= 31.0
    assert 29.0 <= result["current_unique_fps"] <= 31.0


def test_preview_freshness_monitor_marks_repeated_frame_sequences() -> None:
    monitor = _PreviewFreshnessMonitor()
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    first = monitor.update(frame, 0.0, frame_sequence=7)
    second = monitor.update(frame, 16.0, frame_sequence=7)

    assert first["is_repeated"] is False
    assert second["is_repeated"] is True
    assert second["repeated_frames"] == 1


def test_desktop_camera_slots_default_to_first_two_devices() -> None:
    _app()
    window = DesktopWindow(_FakeDesktopRuntime())
    window._populate_camera_list(
        [
            {"index": 0, "name": "Integrated Camera"},
            {"index": 1, "name": "16MP USB Camera"},
            {"index": 2, "name": "OBS Virtual Camera"},
        ]
    )

    assert window.camera_slot_combos["A"].currentData() == 0
    assert window.camera_slot_combos["B"].currentData() == 1
    assert window.stage_cards["A"].isHidden() is False
    assert window.stage_cards["B"].isHidden() is False

    window.close()


def test_desktop_refresh_starts_preview_for_default_camera() -> None:
    _app()
    runtime = _FakeDesktopRuntime()
    runtime.runtime_cameras = lambda: {  # type: ignore[method-assign]
        "cameras": [
            {"index": 0, "name": "Integrated Camera"},
            {"index": 1, "name": "16MP USB Camera"},
        ]
    }
    window = DesktopWindow(runtime)
    synced: list[dict[str, dict]] = []
    window._sync_preview_workers = lambda selected_cameras=None: synced.append(selected_cameras or {})  # type: ignore[method-assign]
    window._tick_camera_preview = lambda: None  # type: ignore[method-assign]

    window._refresh_cameras()

    assert window.camera_slot_combos["A"].currentData() == 0
    assert window.preview_active is True
    assert synced[-1]["A"]["index"] == 0

    window.close()


def test_desktop_auto_display_interval_caps_total_render_work() -> None:
    _app()
    window = DesktopWindow(_FakeDesktopRuntime())
    window._populate_camera_list(
        [
            {"index": 0, "name": "Integrated Camera"},
            {"index": 1, "name": "16MP USB Camera"},
        ]
    )

    assert window._display_interval_seconds(stream_count=1) == 1.0 / 30.0
    assert window._display_interval_seconds(stream_count=2) == 1.0 / 15.0
    assert window.preview_timer.interval() == 16

    window.close()


def test_preview_single_stream_auto_enforces_render_cap() -> None:
    _app()
    window = DesktopWindow(_FakeDesktopRuntime())
    last_render = time.perf_counter()
    render_times = {"A": last_render}

    assert window._should_render_slot("A", render_times, stream_count=1, now=last_render + 0.001) is False
    assert window._should_render_slot("A", render_times, stream_count=1, now=last_render + 0.034) is True

    window.close()


def test_default_camera_indices_prioritize_doorway_roles_over_virtual_devices() -> None:
    cameras = [
        {"index": 0, "name": "NVIDIA Broadcast Virtual Camera", "profile_id": "default"},
        {"index": 3, "name": "16MP USB Camera", "profile_id": "elp", "doorway_role": "inside_cam"},
        {"index": 5, "name": "Arducam B0497", "profile_id": "arducam", "doorway_role": "outside_cam"},
    ]

    assert _default_camera_indices(cameras) == {"A": 3, "B": 5}


def test_default_camera_indices_prioritize_named_arducam_for_slot_b() -> None:
    cameras = [
        {"index": 0, "name": "Other Outside Camera", "profile_id": "outside", "doorway_role": "outside_cam"},
        {"index": 2, "name": "Arducam B0497", "profile_id": "arducam", "doorway_role": "outside_cam"},
        {"index": 4, "name": "16MP USB Camera", "profile_id": "elp", "doorway_role": "inside_cam"},
    ]

    assert _default_camera_indices(cameras) == {"A": 4, "B": 2}


def test_camera_refresh_reasserts_arducam_as_slot_b_after_remembered_swap() -> None:
    _app()
    window = DesktopWindow(_FakeDesktopRuntime())
    cameras = [
        {"index": 0, "name": "16MP USB Camera", "profile_id": "elp", "doorway_role": "inside_cam"},
        {"index": 2, "name": "Arducam B0497", "profile_id": "arducam", "doorway_role": "outside_cam"},
    ]
    window._populate_camera_list(cameras)
    window.camera_slot_combos["A"].setCurrentIndex(window.camera_slot_combos["A"].findData(0))
    window.camera_slot_combos["B"].setCurrentIndex(window.camera_slot_combos["B"].findData(2))

    window._populate_camera_list(cameras)

    assert window.camera_slot_combos["A"].currentData() == 0
    assert window.camera_slot_combos["B"].currentData() == 2
    window.close()


def test_rotate_button_rotates_both_display_feeds_without_changing_source_frames() -> None:
    _app()
    window = DesktopWindow(_FakeDesktopRuntime())
    source = np.zeros((2, 3, 3), dtype=np.uint8)
    source[0, 0] = (1, 2, 3)
    original = source.copy()

    window._rotate_all_feeds_clockwise()
    rotated = window._rotate_frame_for_display(source)

    assert rotated.shape == (3, 2, 3)
    assert tuple(rotated[0, 1]) == (1, 2, 3)
    assert np.array_equal(source, original)
    window.close()


def test_preview_duplicate_camera_selection_uses_one_worker() -> None:
    _app()
    window = DesktopWindow(_FakeDesktopRuntime())
    started: list[tuple[str, int]] = []

    class FakeThread:
        def __init__(self, *, target, args, daemon) -> None:
            self.target = target
            self.args = args
            self.daemon = daemon

        def start(self) -> None:
            started.append((self.args[0], self.args[1]))

        def join(self, timeout=None) -> None:
            return None

    original_thread = threading.Thread
    threading.Thread = FakeThread  # type: ignore[assignment]
    try:
        window._sync_preview_workers(
            {
                "A": {"index": 1, "name": "Arducam"},
                "B": {"index": 1, "name": "Arducam"},
            }
        )
    finally:
        threading.Thread = original_thread  # type: ignore[assignment]

    assert started == [("A", 1)]
    assert sorted(window.preview_workers_by_slot) == ["A"]
    assert window.preview_slots_by_camera_index == {1: ("A", "B")}

    window.close()


def test_capped_multi_preview_does_not_mark_frame_seen_when_render_gate_skips() -> None:
    _app()
    window = DesktopWindow(_FakeDesktopRuntime())
    window._sync_preview_workers = lambda selected_cameras=None: None  # type: ignore[method-assign]
    window._selected_camera = lambda slot_id: {"index": 0 if slot_id == "A" else 1, "name": f"Camera {slot_id}"}  # type: ignore[method-assign]
    window._selected_cameras_for_run = lambda: {  # type: ignore[method-assign]
        "A": {"index": 0, "name": "Camera A"},
        "B": {"index": 1, "name": "Camera B"},
    }
    rendered: list[str] = []
    window._set_stage_from_frame = lambda frame, *, slot_id="A": rendered.append(slot_id)  # type: ignore[method-assign]
    window.preview_active = True
    window.display_fps_cap = 30
    window.preview_payloads_by_slot["A"] = {
        "frame": np.zeros((32, 32, 3), dtype=np.uint8),
        "width": 32,
        "height": 32,
        "fps": 60.0,
        "current_unique_fps": 60.0,
        "unique_fps": 60.0,
        "_preview_sequence": 1,
    }
    window.preview_last_render_time_by_slot["A"] = time.perf_counter()

    window._tick_camera_preview()

    assert rendered == []
    assert window.preview_last_seen_sequence_by_slot["A"] is None

    window.preview_last_render_time_by_slot["A"] = time.perf_counter() - 1.0
    window._tick_camera_preview()

    assert rendered == ["A"]
    assert window.preview_last_seen_sequence_by_slot["A"] == 1

    window.close()


def test_desktop_start_run_creates_two_camera_jobs_and_focuses_all_streams() -> None:
    _app()
    runtime = _FakeDesktopRuntime()
    window = DesktopWindow(runtime)
    window._populate_camera_list(
        [
            {"index": 0, "name": "Integrated Camera"},
            {"index": 1, "name": "16MP USB Camera"},
        ]
    )
    window.camera_slot_combos["B"].setCurrentIndex(window.camera_slot_combos["B"].findData(1))
    window._start_run()

    assert runtime.created_jobs == []
    assert runtime.created_job_pairs == [({"A": 0, "B": 1}, window._build_run_config())]
    assert window.active_camera_job_ids == {"A": "job-0", "B": "job-1"}
    assert window.focused_stream_slot == window.ALL_STREAMS_FOCUS
    assert window.current_job_id is None

    window.close()


def test_desktop_promotes_camera_focus_to_all_when_second_stream_appears() -> None:
    _app()
    runtime = _FakeDesktopRuntime()
    runtime.cameras_payload = {
        "cameras": [
            {"index": 0, "name": "Cam A"},
            {"index": 1, "name": "Cam B"},
        ]
    }
    window = DesktopWindow(runtime)
    window._populate_camera_list(runtime.cameras_payload["cameras"])
    window.focused_stream_slot = "A"
    window.stream_focus_combo.setCurrentIndex(window.stream_focus_combo.findData("A"))
    window._last_focusable_stream_count = 1

    window.camera_slot_combos["B"].setCurrentIndex(window.camera_slot_combos["B"].findData(1))
    window._sync_camera_ui_state()

    assert window.focused_stream_slot == window.ALL_STREAMS_FOCUS
    assert window.stream_focus_combo.currentData() == window.ALL_STREAMS_FOCUS

    window.close()


def test_desktop_refresh_keeps_queued_camera_jobs_active() -> None:
    _app()
    runtime = _FakeDesktopRuntime()
    runtime.jobs_by_id = {
        "job-0": {"job_id": "job-0", "status": "queued", "metrics": {}, "tracks": [], "events": []},
        "job-1": {"job_id": "job-1", "status": "queued", "metrics": {}, "tracks": [], "events": []},
    }
    window = DesktopWindow(runtime)
    window.active_camera_job_ids = {"A": "job-0", "B": "job-1"}
    window.focused_stream_slot = window.ALL_STREAMS_FOCUS

    window._refresh_camera_job_group()

    assert window.active_camera_job_ids == {"A": "job-0", "B": "job-1"}
    assert window.current_job_id is None
    assert window.run_toggle_button.text() != "▶  INITIATE"

    window.close()


def test_desktop_metrics_show_face_gate_counters() -> None:
    _app()
    window = DesktopWindow(_FakeDesktopRuntime())

    window._update_metrics(
        {
            "face_detect_runs": 2,
            "face_detect_region_runs": 3,
            "quality_runs": 2,
            "antispoof_runs": 2,
            "embed_runs": 0,
            "match_runs": 0,
            "cadence_skip_tracks": 1,
        }
    )

    assert window.metric_face_gate.text() == "Detect 2 | Quality 2 | PAD 2 | SCRFD 3\nEmbed 0 | Match 0 | Quality Skip 0 | Total Skip 1"

    window.close()


def test_desktop_metrics_keep_face_gate_visible_when_counters_are_zero() -> None:
    _app()
    window = DesktopWindow(_FakeDesktopRuntime())

    window._update_metrics({})

    assert window.metric_face_gate.text() == "Detect 0 | Quality 0 | PAD 0 | SCRFD 0\nEmbed 0 | Match 0 | Quality Skip 0 | Total Skip 0"
    assert window.metric_face_gate.wordWrap() is True
    assert window.metric_face_gate.minimumHeight() >= 42

    window.close()


def test_desktop_metrics_show_camera_denoise_in_work_split() -> None:
    _app()
    window = DesktopWindow(_FakeDesktopRuntime())

    window._update_metrics(
        {
            "current_camera_denoise_ms": 10.25,
            "average_camera_denoise_ms": 9.75,
        }
    )

    assert window.metric_worksplit_current_labels["Denoise"].text() == "10.2 ms"
    assert window.metric_worksplit_average_labels["Denoise"].text() == "9.8 ms"

    window.close()


def test_desktop_metrics_show_dual_batch_adaptive_wait_and_cross_stream_faceid() -> None:
    _app()
    window = DesktopWindow(_FakeDesktopRuntime())

    window._update_metrics(
        {
            "repeat_ratio": 0.0,
            "dual_batch_size": 2,
            "dual_batch_wait_ms": 25.0,
            "dual_adaptive_batch_wait_ms": 8.0,
            "cross_stream_faceid_batch": True,
            "cross_stream_faceid_candidates": 4,
            "current_capture_unique_fps": 29.8,
            "current_ai_input_unique_fps": 14.9,
        }
    )

    assert window.metric_pacing.text() == "intake 50% | skip 50% | dup 0.0%\nYOLO Batch: 2x (paired) | cap 25ms | wait 8ms\nFace ID Batch: Active (4 candidates) | ai 29.8 | cam 29.8"

    window.close()


def test_desktop_all_stream_metrics_sum_camera_and_ai_input() -> None:
    _app()
    window = DesktopWindow(_FakeDesktopRuntime())
    window.active_camera_job_ids = {"A": "job-a", "B": "job-b"}
    window.camera_job_payloads = {
        "A": {
            "job_id": "job-a",
            "status": "running",
            "metrics": {
                "current_capture_unique_fps": 60.0,
                "current_ai_input_unique_fps": 37.0,
                "current_ai_input_fps": 37.0,
                "current_reported_source_fps": 60.0,
                "current_processed_fps": 46.0,
                "current_processing_ms": 21.7,
                "dual_batch_size": 2,
                "dual_batch_wait_ms": 12.5,
                "dual_adaptive_batch_wait_ms": 0.0,
                "repeat_ratio": 0.0,
            },
            "tracks": [{"track_id": 1, "face_bbox": (1, 1, 2, 2)}],
            "events": [],
        },
        "B": {
            "job_id": "job-b",
            "status": "running",
            "metrics": {
                "current_capture_unique_fps": 60.0,
                "current_ai_input_unique_fps": 37.5,
                "current_ai_input_fps": 37.5,
                "current_reported_source_fps": 60.0,
                "current_processed_fps": 46.5,
                "current_processing_ms": 21.5,
                "dual_batch_size": 2,
                "dual_batch_wait_ms": 12.5,
                "dual_adaptive_batch_wait_ms": 0.0,
                "repeat_ratio": 0.0,
            },
            "tracks": [{"track_id": 2}],
            "events": [],
        },
    }

    window.focused_stream_slot = window.ALL_STREAMS_FOCUS
    window.stream_focus_combo.setCurrentIndex(window.stream_focus_combo.findData(window.ALL_STREAMS_FOCUS))
    window._sync_focused_stream()

    assert window.metric_unique_fps_current.text() == "74.50"
    assert window.metric_reported_fps_current.text() == "120.00"
    assert window.metric_track_count.text() == "1 face / 2 tracks"
    assert "intake 62%" in window.metric_pacing.text()
    assert "ai 74.5" in window.metric_pacing.text()
    assert "cam 120.0" in window.metric_pacing.text()
    assert "All streams" in window.camera_hint.text()

    window.close()


def test_desktop_all_preview_metrics_sum_recent_and_average_values() -> None:
    _app()
    window = DesktopWindow(_FakeDesktopRuntime())
    window.preview_active = True
    window.preview_metrics_by_slot = {
        "A": {
            "current_source_fps": 59.8,
            "source_fps": 60.1,
            "current_unique_fps": 60.0,
            "unique_fps": 60.0,
            "current_reported_source_fps": 60.0,
            "reported_source_fps": 60.0,
        },
        "B": {
            "current_source_fps": 59.9,
            "source_fps": 60.2,
            "current_unique_fps": 60.0,
            "unique_fps": 60.0,
            "current_reported_source_fps": 60.0,
            "reported_source_fps": 60.0,
        },
    }

    window.focused_stream_slot = window.ALL_STREAMS_FOCUS
    window.stream_focus_combo.setCurrentIndex(window.stream_focus_combo.findData(window.ALL_STREAMS_FOCUS))
    window._sync_focused_stream()

    assert window.metric_source_fps_current.text() == "119.70"
    assert window.metric_source_fps_average.text() == "120.30"
    assert window.metric_unique_fps_current.text() == "120.00"
    assert window.metric_unique_fps_average.text() == "120.00"
    assert window.metric_reported_fps_current.text() == "120.00"
    assert window.metric_reported_fps_average.text() == "120.00"
    assert "All streams" in window.camera_hint.text()

    window.close()


def test_desktop_metrics_keep_dual_batch_fields_visible_when_missing() -> None:
    _app()
    window = DesktopWindow(_FakeDesktopRuntime())

    window._update_metrics({})

    assert window.metric_pacing.text() == "intake 100%\nYOLO Batch: 1x (single) | cap -- | wait --\nFace ID Batch: 1x (single) | ai --"

    window.close()


def test_enrollment_tab_refreshes_identity_profiles_when_selected() -> None:
    _app()
    runtime = _FakeDesktopRuntime()
    window = DesktopWindow(runtime)

    runtime.identity_profiles_payload = {
        "profiles": [
            {
                "kind": "enrollment",
                "id": "South",
                "label": "South",
                "embedding_count": 27,
                "rating": {"score_10": 7.2, "status": "developing", "needs": ["better_front"]},
            }
        ]
    }
    window.tabs.setCurrentIndex(1)

    assert window.identity_table.rowCount() == 1
    assert window.identity_table.item(0, 1).text() == "South"
    assert window.identity_table.item(0, 3).text() == "7.2"
    assert window.identity_table.item(0, 5).text() == "better_front"

    window.close()


def test_enrollment_tab_poll_refresh_picks_up_new_profiles() -> None:
    _app()
    runtime = _FakeDesktopRuntime()
    window = DesktopWindow(runtime)
    window.tabs.setCurrentIndex(1)

    runtime.identity_profiles_payload = {
        "profiles": [
            {
                "kind": "guest",
                "id": "guest-0001",
                "label": "Guest-0001",
                "embedding_count": 3,
                "rating": {"score_10": 5.5, "status": "thin", "needs": ["more_samples"]},
                "possible_matches": [
                    {
                        "label": "South",
                        "status": "possible_same_person",
                        "evidence_score": 0.56,
                        "best_similarity": 0.58,
                        "centroid_similarity": 0.54,
                        "needs": ["more_guest_samples_before_merge"],
                    }
                ],
            }
        ]
    }
    window._last_identity_profile_refresh = 0.0
    window._refresh_active_enrollment_if_due()

    assert window.identity_table.rowCount() == 1
    assert window.identity_table.item(0, 0).text() == "guest"
    assert window.identity_table.item(0, 1).text() == "Guest-0001"
    assert window.identity_table.item(0, 5).text() == "more_samples"
    window.identity_table.selectRow(0)
    window._sync_identity_selection()
    assert "possible identity: South" in window.identity_rating_details.toPlainText()

    window.close()


def test_enrollment_tab_routes_cloud_backed_rename_and_clear_through_puller() -> None:
    _app()
    runtime = _FakeDesktopRuntime()
    runtime.identity_profiles_payload = {
        "profiles": [
            {
                "kind": "enrollment",
                "id": "OldName",
                "label": "OldName",
                "embedding_count": 8,
                "rating": {},
            }
        ]
    }

    class FakePuller:
        worker_token = "secret-token"

        def __init__(self) -> None:
            self.calls = []

        def status_text(self):
            return "ready"

        def stop(self):
            return None

        def rename_identity(self, backend, old_label, new_label):
            self.calls.append(("rename", backend, old_label, new_label))

        def clear_backend(self, backend):
            self.calls.append(("clear", backend))

    puller = FakePuller()
    window = DesktopWindow(runtime, hosted_enrollment_puller=puller)
    window.tabs.setCurrentIndex(1)
    window.identity_table.selectRow(0)
    window.identity_name.setText("NewName")

    window._rename_identity()
    window._clear_enrollment_store()

    assert puller.calls == [
        ("rename", "adaface-scrfd-ir101-ms1mv2", "OldName", "NewName"),
        ("clear", "adaface-scrfd-ir101-ms1mv2"),
    ]
    window.close()


def test_desktop_metrics_trend_is_text_stats_without_sparkline() -> None:
    _app()
    window = DesktopWindow(_FakeDesktopRuntime())

    window._update_metrics({"current_ai_input_unique_fps": 22.7, "current_processing_ms": 38.2})
    window._update_metrics({"current_ai_input_unique_fps": 29.4, "current_processing_ms": 31.8})

    trend_text = window.metric_trend.text()
    assert "fresh now" in trend_text
    assert "avg" in trend_text
    assert "min" in trend_text
    assert "max" in trend_text
    assert "[" not in trend_text
    assert "]" not in trend_text

    window.close()


def test_desktop_track_table_uses_compact_columns() -> None:
    _app()
    window = DesktopWindow(_FakeDesktopRuntime())

    window._update_tracks(
        [
            {
                "track_id": 385,
                "label": "South",
                "decision_status": "accepted",
                "decision_label": "South",
                "candidate_label": "South",
                "candidate_score": 0.75,
                "decision_score": None,
                "sample_state": "stale",
                "face_hits": 3,
                "face_checks": 3,
                "face_rejection_reason": "",
                "decision_reason": "Accepted after repeated match",
            }
        ]
    )

    assert window.track_table.columnCount() == 6
    assert window.track_table.horizontalHeaderItem(4).text() == "Face"
    assert window.track_table.item(0, 4).text() == "stale 3/3"

    window.close()


def test_live_stage_only_repaints_on_new_frame_index() -> None:
    _app()
    runtime = _FakeDesktopRuntime()
    window = DesktopWindow(runtime)
    window.active_camera_job_ids = {"A": "job-0"}
    window.camera_job_payloads = {"A": {"status": "running"}}

    paints: list[str] = []
    window._set_stage_from_frame = lambda frame, *, slot_id="A": paints.append(slot_id)  # type: ignore[method-assign]

    runtime.stage_frame_index = 7
    window._tick_live_stage()
    window._tick_live_stage()
    runtime.stage_frame_index = 8
    window._tick_live_stage()
    window.live_last_render_time_by_slot["A"] = None
    window._tick_live_stage()

    assert paints == ["A", "A"]

    window.close()
