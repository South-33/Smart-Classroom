from __future__ import annotations

import json
from pathlib import Path
import sys

from jetson.deploy.prepare_yolo_engine import parse_args


ROOT = Path(__file__).resolve().parents[2]


def test_engine_builder_only_builds_artifacts(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["jetson_prepare_yolo_engine.py"])
    args = parse_args()

    assert args.task == "detect"
    assert args.batch == 2
    assert args.imgsz == 800
    assert not hasattr(args, "write_config")
    assert not hasattr(args, "config_output")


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
    assert inside["uvc_controls"]["gain"] == 0
    assert inside["adaptive_exposure"]["target_shutter_exposure"] == 100
    assert inside["adaptive_exposure"]["max_shutter_exposure"] == 200
    assert inside["adaptive_exposure"]["post_write_settle_seconds"] == 1.2

    outside = camera["profiles"]["outside"]
    assert outside["preferred_backend_order"] == ["V4L2", "DEFAULT"]
    assert outside["preferred_fps"] == [30, 60, 90, 15]
    assert outside["forced_fps"] == 30
    assert outside["uvc_controls"]["exposure_time_absolute"] == 80
    assert outside["uvc_controls"]["gain"] == 300
    assert outside["adaptive_exposure"]["max_shutter_exposure"] == 180
    assert outside["adaptive_exposure"]["exposure_response_power"] == 1.639372


def test_tracked_config_declares_optional_jetson_runtime_artifacts() -> None:
    model = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))["model"]

    assert model["yolo_model"] == "pipeline/src/smartcampus/person/models/yolo26n.pt"
    assert model["yolo_engine_path"] == "yolo26n.engine"
    assert model["adaface_model_path"] == "pipeline/src/smartcampus/face/models/adaface_ir101_webface12m.pt"
    assert model["adaface_engine_path"] == "adaface_ir101_webface12m_fp16.engine"
