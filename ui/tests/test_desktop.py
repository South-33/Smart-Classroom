from __future__ import annotations

import os
import re
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from ui.desktop.app import DesktopWindow, _live_exposure_control_values


def test_live_exposure_readback_maps_controller_values_to_camera_controls() -> None:
    assert _live_exposure_control_values(
        {
            "adaptive_exposure_enabled": True,
            "adaptive_exposure_control_name": "gain",
            "adaptive_exposure_exposure": 7,
            "adaptive_exposure_shutter_control_name": "exposure_time_absolute",
            "adaptive_exposure_shutter_exposure": 42,
        }
    ) == {"gain": 7, "exposure_time_absolute": 42}


def test_live_exposure_readback_ignores_unavailable_values() -> None:
    assert _live_exposure_control_values(
        {
            "adaptive_exposure_enabled": True,
            "adaptive_exposure_control_name": "gain",
            "adaptive_exposure_exposure": None,
            "adaptive_exposure_shutter_control_name": None,
        }
    ) == {}


def test_live_exposure_readback_does_not_replace_manual_controls() -> None:
    assert _live_exposure_control_values(
        {
            "adaptive_exposure_enabled": False,
            "adaptive_exposure_control_name": "gain",
            "adaptive_exposure_exposure": 7,
        }
    ) == {}


def test_preview_overlay_toggle_sends_render_only_control(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    window = DesktopWindow(ipc_dir=tmp_path / "ipc")
    calls: list[tuple[str, dict[str, object]]] = []
    try:
        window._control = lambda action, params, *_args, **_kwargs: calls.append((action, params))
        assert window.preview_overlay_checks["pose"].isChecked() is False
        window.preview_overlay_checks["pose"].setChecked(True)
        assert calls == [("preview.overlay.set", {"name": "pose", "enabled": True})]
        calls.clear()
        window.preview_overlay_checks["pose"].setEnabled(True)
        window.preview_overlay_checks["pose"].setChecked(False)
        assert calls == [("preview.overlay.set", {"name": "pose", "enabled": False})]
    finally:
        window.close()
        app.processEvents()


def test_preview_overlay_controls_live_in_tab_toolbar(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    window = DesktopWindow(ipc_dir=tmp_path / "ipc")
    try:
        window.resize(1600, 900)
        window.show()
        app.processEvents()
        corner = window.tabs.cornerWidget(Qt.TopRightCorner)
        assert corner is not None
        assert all(corner.isAncestorOf(checkbox) for checkbox in window.preview_overlay_checks.values())
        assert window.tabs.tabBar().width() >= window.tabs.tabBar().sizeHint().width()
    finally:
        window.close()
        app.processEvents()


def test_preview_overlay_pending_state_ignores_stale_status(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    window = DesktopWindow(ipc_dir=tmp_path / "ipc")
    try:
        checkbox = window.preview_overlay_checks["pose"]
        window.preview_overlay_pending["pose"] = False
        checkbox.setChecked(False)
        checkbox.setEnabled(False)

        window._sync_preview_overlays(
            {"health": {"preview_overlays": {"boxes": True, "pose": True, "labels": True}}}
        )
        assert checkbox.isChecked() is False
        assert checkbox.isEnabled() is False
        assert window.preview_overlay_pending["pose"] is False

        window._sync_preview_overlays(
            {"health": {"preview_overlays": {"boxes": True, "pose": False, "labels": True}}}
        )
        assert checkbox.isChecked() is False
        assert checkbox.isEnabled() is True
        assert window.preview_overlay_pending["pose"] is None
    finally:
        window.close()
        app.processEvents()


def test_room_tab_renders_verified_devices_and_automation_policy(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    window = DesktopWindow(ipc_dir=tmp_path / "ipc")
    try:
        window._render_room_status(
            {
                "lights": {"front": True, "back": False},
                "ac": {
                    "power": True,
                    "temperature": 24,
                    "mode": "cool",
                    "fan": "high",
                },
                "automation": {
                    "state": "empty countdown",
                    "empty_seconds_remaining": 125,
                    "inside": {"total": 0, "named": [], "anonymous": 0},
                    "policy": {
                        "enabled": True,
                        "empty_minutes": 15,
                        "access_mode": "open",
                    },
                },
            }
        )

        assert set(window.room_light_checks) == {"front", "back"}
        assert window.room_light_checks["front"].isChecked() is True
        assert window.room_light_checks["back"].isChecked() is False
        assert window.room_light_checks["front"].text() == "Front lights · ON"
        assert window.room_light_checks["front"].width() <= 180
        assert window.room_ac_power.isChecked() is True
        assert window.room_ac_power.text() == "AC power · ON"
        assert window.room_ac_power.width() <= 180
        assert window.room_automation_enabled.text() == "Automation on"
        assert window.room_ac_temperature.value() == 24
        assert window.room_ac_fan.currentData() == "high"
        assert window.room_automation_enabled.isChecked() is True
        assert window.room_empty_minutes.minimum() == 0
        assert window.room_access_mode.findData("open") >= 0
        assert window.room_access_mode.findData("recognized_only") >= 0
        assert window.room_access_mode.findData("hosted_guests") >= 0
        assert window.room_access_mode.count() == 3
        assert "anyone inside is permitted" in window.room_automation_summary.text()
        assert "save the room setup" in window.room_automation_summary.text()
        assert "2:05" in window.room_status_label.text()
    finally:
        window.close()
        app.processEvents()


def test_room_automation_explains_quick_test_and_hosted_guests(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    window = DesktopWindow(ipc_dir=tmp_path / "ipc")
    try:
        window.room_syncing = True
        window.room_automation_enabled.setChecked(True)
        window.room_empty_minutes.setValue(0)
        window._select_combo_data(window.room_access_mode, "hosted_guests")
        window.room_syncing = False
        window._update_access_hint()

        assert window.room_empty_minutes.specialValueText() == "Quick test · 3 sec"
        assert "After 3 seconds without permitted occupancy" in window.room_automation_summary.text()
        assert "recognized host permits the occupied session" in window.room_automation_summary.text()
        assert "unknown guests remain permitted" in window.room_access_hint.text()
        assert "until everyone" in window.room_access_hint.text()
        assert "first automatic shutdown" in window.room_access_hint.text()
    finally:
        window.close()
        app.processEvents()


def test_room_edits_survive_stale_cloud_refresh_until_applied(tmp_path: Path) -> None:
    class FakeRemote:
        def __init__(self) -> None:
            self.commands = []

        def send_room_control(self, payload):
            self.commands.append(payload)
            return {"accepted": True, "ac": payload}

    app = QApplication.instance() or QApplication([])
    window = DesktopWindow(ipc_dir=tmp_path / "ipc")
    remote = FakeRemote()
    try:
        window.remote = remote
        base = {
            "lights": {"front": False, "back": False},
            "ac": {"power": True, "temperature": 23, "mode": "cool", "fan": "medium"},
            "automation": {"state": "disabled", "policy": {}},
        }
        window._render_room_status(base)
        window.room_temperature_up.setEnabled(True)
        window.room_ac_apply.setEnabled(True)
        window.room_temperature_up.click()
        assert window.room_ac_temperature.value() == 24
        assert window.room_ac_dirty is True

        window._render_room_status(base)
        assert window.room_ac_temperature.value() == 24
        assert "unsaved AC" in window.room_status_label.text()

        window._submit = lambda _label, operation, callback=None, *_args: (
            callback(operation()) if callback is not None else operation()
        )
        window._apply_room_ac()
        assert remote.commands[0]["temperature"] == 24
        assert window.room_ac_dirty is False
    finally:
        window.close()
        app.processEvents()


def test_identity_checkbox_sends_one_non_destructive_toggle(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    window = DesktopWindow(ipc_dir=tmp_path / "ipc")
    calls: list[tuple[str, dict[str, object]]] = []
    try:
        window._update_enrollment(
            {
                "state": "running",
                "identity_count": 2,
                "enabled_identity_count": 1,
                "identity_states": [
                    {"label": "alice", "enabled": True, "embedding_count": 11},
                    {"label": "bob", "enabled": False, "embedding_count": 11},
                ],
            }
        )
        window._control = lambda action, params, *_args, **_kwargs: calls.append((action, params))

        window.identity_list.item(0).setCheckState(Qt.Unchecked)

        assert calls == [("identity.set_enabled", {"label": "alice", "enabled": False})]
        assert window.identity_list.count() == 2
    finally:
        window.close()
        app.processEvents()


def test_health_dashboard_exposes_honest_cycle_and_recording_accounting(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    window = DesktopWindow(ipc_dir=tmp_path / "ipc")

    def metric(current: float, p50: float | None = None, p95: float | None = None):
        return {
            "current_2s": current,
            "p50_30s": current if p50 is None else p50,
            "p95_30s": current if p95 is None else p95,
        }

    capture_stages = {
        "read_ms": metric(33.0),
        "normalize_ms": metric(0.2),
        "shared_publish_ms": metric(0.8),
        "detector_prepare_ms": metric(1.1),
    }
    stream = {
        "processed": {"current_2s": 30.0},
        "capture_health": {"capture_stages": capture_stages},
        "stages": {
            "face_candidate_ms": metric(0.1),
            "quality_ms": metric(0.2),
            "matching_ms": metric(0.1),
            "anti_spoof_live_score": metric(0.97),
            "anti_spoof_spoof_score": metric(0.02),
        },
        "face_path": {"pose_attempts": 10, "pose_accepted": 8},
    }
    stages = {
        "batch_cycle_ms": metric(33.3, 33.2, 33.8),
        "batch_wait_ms": metric(20.1),
        "batch_total_ms": metric(13.2, 13.0, 16.0),
        "batch_manifest_ms": metric(0.1),
        "batch_model_ms": metric(9.2),
        "batch_model_residual_ms": metric(0.2),
        "batch_exposure_ms": metric(0.5),
        "batch_preview_submit_ms": metric(0.1),
        "batch_recording_hotpath_ms": metric(2.1),
        "batch_other_ms": metric(1.1),
            "passage_ms": metric(0.1),
            "yolo_ms": metric(8.4),
            "yolo_call_ms": metric(8.4),
            "yolo_preprocess_ms": metric(0.9),
            "yolo_inference_ms": metric(6.6),
            "yolo_postprocess_ms": metric(0.9),
            "pose_decode_ms": metric(0.0),
            "pose_preprocess_ms": metric(0.0),
            "pose_inference_ms": metric(0.0),
            "pose_postprocess_ms": metric(0.0),
        "pose_fresh_count": metric(0.0),
        "pose_cached_count": metric(0.0),
        "tracking_ms": metric(0.4),
        "tracker_active_count": metric(0.2),
        "tracker_lost_count": metric(0.1),
        "recognition_prepare_ms": metric(0.1),
        "inline_adaface_ms": metric(0.0),
        "recognition_resolve_ms": metric(0.1),
        "detection_count": metric(0.3),
        "recording_prepare_ms": metric(1.0),
        "recording_publish_ms": metric(0.3),
        "preview_ms": metric(0.5),
        "status_ms": metric(0.2),
        "deferred_adaface_ms": metric(0.0),
        "deferred_matching_ms": metric(0.0),
        "anti_spoof_ms": metric(1.4),
        "anti_spoof_batch_size": metric(1.5),
        "enrollment_ms": metric(0.0),
    }
    try:
        status = {
                "pid": 123,
                "state": "running",
                "streams": {"A": stream, "B": stream},
                "health": {
                    "global_stages": stages,
                    "human_pose_backend": "yolo_pose_grid",
                    "batching_ratio": 1.0,
                    "target_pair_fps": 30.0,
                    "uptime_seconds": 60.0,
                    "system_uptime_seconds": 7200.0,
                    "recording_source_max_size": [960, 540],
                    "recording_source_fps": 30.0,
                    "anti_spoof": {
                        "enabled": True,
                        "mode": "enforce",
                        "runtime": "tensorrt-fp16/10.3",
                        "live_threshold": 0.95,
                        "spoof_threshold": 0.995,
                        "confirm_spoof_hits": 2,
                        "pending": 1,
                        "track_states": {
                            "untested": 3,
                            "live": 2,
                            "suspicious": 1,
                            "spoof": 0,
                            "ambiguous": 0,
                            "unavailable": 0,
                        },
                        "status_counts": {
                            "live": 12,
                            "suspicious": 2,
                            "spoof": 0,
                            "ambiguous": 7,
                        },
                        "auxiliary_display_detections": 2,
                        "display_overlap_tracks": 1,
                        "max_display_overlap": 0.72,
                    },
                },
                "enrollment": {
                    "identity_count": 1,
                    "enabled_identity_count": 1,
                },
                "recorder": {
                    "mode": "background",
                    "effective_fps": 2.0,
                    "writer_drops": 0,
                    "source_age_seconds": 0.03,
                },
            }
        window._update_health(status)
        window._update_trace(status)

        cycle_value, cycle_detail = window.metrics["throughput"]
        assert "33.3 ms wall" in cycle_value.text()
        assert "#f59e0b" not in cycle_value.text()
        assert "#ef4444" not in cycle_value.text()
        assert "20.1" in cycle_detail.text()
        assert "13.2" in cycle_detail.text()
        assert "33.3" in cycle_detail.text()
        assert "up " in cycle_detail.text()
        assert "0h 01m" in cycle_detail.text()

        jetson_value, jetson_detail = window.metrics["jetson_uptime"]
        assert "RUNNING" in jetson_value.text()
        assert "up " in jetson_detail.text()
        assert "2h 00m" in jetson_detail.text()

        _hot_value, hot_detail = window.metrics["stage_batch_total"]
        assert "manifest" in hot_detail.text()
        assert "recording" in hot_detail.text()
        assert "other" in hot_detail.text()

        model_value, model_detail = window.metrics["stage_model"]
        assert "9.2 ms" in model_value.text()
        assert "raw detections/batch" in model_value.text()
        assert "YOLO26n-pose grid" in model_detail.text()
        assert "0.9" in model_detail.text()
        assert "6.6" in model_detail.text()
        assert "TRT" in model_detail.text()
        assert "0.2 active/0.1 lost" in model_detail.text()
        assert "other" in model_detail.text()

        recording_value, recording_detail = window.metrics["stage_recording"]
        assert "960×540" in recording_value.text()
        assert "BACKGROUND 2.0 FPS" in recording_value.text()
        assert "drops" in recording_detail.text()

        _background_value, background_detail = window.metrics["stage_background"]
        assert "off hot path" in background_detail.text()

        recognition_value, recognition_detail = window.metrics["stage_recognition"]
        assert "PAD" not in recognition_value.text()
        assert "faces passed" in recognition_value.text()
        assert "face attempts" in recognition_detail.text()

        pad_value, pad_detail = window.metrics["stage_pad"]
        pad_detail_plain = re.sub(r"<[^>]+>", "", pad_detail.text())
        assert "2</span> live" in pad_value.text()
        assert "1</b> check" in pad_value.text()
        assert "0</span> fake" in pad_value.text()
        assert "amb/untested/unavailable 0/3/0" in pad_detail_plain
        assert "L/C/F/A 12/2/0/7" in pad_detail_plain
        assert "A L 0.970 / F 0.020" in pad_detail_plain
        assert "B L 0.970 / F 0.020" in pad_detail_plain
        assert "tensorrt-fp16/10.3" in pad_detail_plain
        assert "F≥0.995 × 2 hits" in pad_detail_plain

        pad_current, pad_p50, pad_p95 = window.trace_values["anti_spoof"]
        assert "1.40 ms" in pad_current.text()
        assert "1.40 ms" in pad_p50.text()
        assert "1.40 ms" in pad_p95.text()
        a_live_current, _a_live_p50, _a_live_p95 = window.trace_values["a_pad_live"]
        assert "0.97 score" in a_live_current.text()
    finally:
        window.close()
        app.processEvents()
