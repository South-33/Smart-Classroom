from __future__ import annotations

import json
from pathlib import Path
import sys

from jetson.deploy.prepare_yolo_engine import _current, parse_args
from smartcampus.config import load_config_payload


ROOT = Path(__file__).resolve().parents[2]


def test_engine_builder_only_builds_artifacts(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["jetson_prepare_yolo_engine.py"])
    args = parse_args()

    assert args.task == "detect"
    assert args.batch == 2
    assert args.imgsz == 640
    assert not hasattr(args, "write_config")
    assert not hasattr(args, "config_output")


def test_engine_without_matching_manifest_is_rebuilt(tmp_path: Path) -> None:
    engine = tmp_path / "pose.engine"
    engine.write_bytes(b"engine")
    expected = {"task": "pose", "imgsz": 640, "batch": 1, "dynamic": False}

    assert _current(engine, expected) is False

    engine.with_suffix(".engine.json").write_text(
        json.dumps(expected),
        encoding="utf-8",
    )
    assert _current(engine, expected) is True


def test_tracked_config_owns_the_live_jetson_camera_policy() -> None:
    payload = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    camera = payload["camera"]

    assert camera["device_profiles"] == {
        "16MP USB Camera": "inside",
        "Arducam B0497": "outside",
    }

    inside = camera["profiles"]["inside"]
    assert inside["preferred_backend_order"] == ["V4L2", "DEFAULT"]
    assert inside["forced_fps"] == 30
    assert inside["gstreamer_mjpeg_decode"] is True
    assert inside["uvc_controls"]["exposure_time_absolute"] == 70
    assert inside["uvc_controls"]["gain"] == 0
    inside_ae = inside["adaptive_exposure"]
    assert inside_ae["target_shutter_exposure"] == 70
    assert inside_ae["max_shutter_exposure"] == 200
    assert inside_ae["scene_target_luma"] == 115
    assert inside_ae["person_target_luma"] == 125
    assert inside_ae["face_target_luma"] == 105
    assert inside_ae["close_face_target_luma"] == 90
    assert inside_ae["close_face_highlight_target_luma"] == 190
    assert inside_ae["close_face_height_ratio"] == 0.10
    assert inside_ae["deadband_luma"] == 10
    assert inside_ae["room_meter_region"] == [0.05, 0.55, 0.90, 0.95]
    assert inside_ae["post_write_settle_seconds"] == 0.45

    outside = camera["profiles"]["outside"]
    assert outside["preferred_backend_order"] == ["V4L2", "DEFAULT"]
    assert outside["preferred_fps"] == [30, 60, 90, 15]
    assert outside["forced_fps"] == 30
    assert outside["uvc_controls"]["exposure_time_absolute"] == 80
    assert outside["uvc_controls"]["gain"] == 300
    assert outside["adaptive_exposure"]["max_shutter_exposure"] == 180
    assert outside["adaptive_exposure"]["scene_target_luma"] == 233
    assert outside["adaptive_exposure"]["exposure_response_power"] == 1.639372


def test_tracked_config_declares_optional_jetson_runtime_artifacts() -> None:
    payload = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    model = payload["model"]
    effective = load_config_payload(payload).model

    assert model["yolo_model"] == "pipeline/src/smartcampus/person/models/yolo26n.pt"
    assert model["yolo_engine_path"] == "yolo26n.engine"
    assert model["topdown_pose_model"] == "pipeline/src/smartcampus/person/models/yolo26n-pose.pt"
    assert model["topdown_pose_engine_path"] == "yolo26n-pose.engine"
    assert model["adaface_model_path"] == "pipeline/src/smartcampus/face/models/adaface_ir101_webface12m.pt"
    assert model["adaface_engine_path"] == "adaface_ir101_webface12m_fp16.engine"
    assert effective.topdown_pose_backend == "yolo_pose_frame"
    assert effective.topdown_pose_input == (640, 384)
