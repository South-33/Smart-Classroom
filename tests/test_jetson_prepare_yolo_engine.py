from __future__ import annotations

import json
from pathlib import Path
import sys

from jetson.tools import jetson_prepare_yolo_engine
from jetson.tools.jetson_prepare_yolo_engine import parse_args, write_runtime_config


def test_engine_builder_defaults_to_canonical_topdown_pipeline(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["jetson_prepare_yolo_engine.py"])
    args = parse_args()
    assert args.task == "detect"
    assert args.detector_max_side == 640
    assert args.face_det_size == 320


def test_runtime_config_clamps_saved_controls_to_current_safety_bounds(
    tmp_path: Path,
) -> None:
    root = Path(__file__).resolve().parents[1]
    base_config = root / "config.json"
    output = tmp_path / "jetson.json"
    write_runtime_config(
        base_config_path=base_config,
        output_config_path=output,
        engine_path=tmp_path / "yolo.engine",
        yolo_task="detect",
        face_det_size=320,
    )

    existing = json.loads(output.read_text(encoding="utf-8"))
    outside = existing["camera"]["profiles"]["jetson_arducam_b0497_1080p60_yuyv"]
    outside["uvc_controls"]["exposure_time_absolute"] = 10_000
    outside["uvc_controls"]["gain"] = 20_000
    outside["uvc_controls"]["auto_exposure"] = 0
    outside["uvc_controls"]["backlight_compensation"] = 1
    output.write_text(json.dumps(existing), encoding="utf-8")

    write_runtime_config(
        base_config_path=base_config,
        output_config_path=output,
        engine_path=tmp_path / "yolo.engine",
        yolo_task="detect",
        face_det_size=320,
    )

    generated = json.loads(output.read_text(encoding="utf-8"))
    assert generated["model"]["detector_max_side"] == 640
    assert Path(generated["model"]["tracker"]).name == "fasttrack_live.yaml"
    assert Path(generated["model"]["topdown_pose_model"]).name == "rtmpose-t-body7-256x192.onnx"
    assert generated["model"]["topdown_detect_every"] == 2
    assert generated["model"]["topdown_pose_schedule"] == "skip"
    assert generated["model"]["topdown_pose_cache_frames"] == 2
    assert generated["model"]["topdown_adaptive_confirm"] is True
    controls = generated["camera"]["profiles"][
        "jetson_arducam_b0497_1080p60_yuyv"
    ]["uvc_controls"]
    assert controls["exposure_time_absolute"] == 180
    assert controls["gain"] == 16_000
    assert controls["auto_exposure"] == 1
    assert controls["backlight_compensation"] == 0

    profiles = generated["camera"]["profiles"]
    inside_adaptive = profiles["jetson_16mp_usb_720p25_mjpg"]["adaptive_exposure"]
    assert inside_adaptive["target_shutter_exposure"] == 100
    assert inside_adaptive["max_shutter_exposure"] == 200
    assert inside_adaptive["initial_exposure"] == 0
    assert inside_adaptive["min_exposure"] == 0
    assert inside_adaptive["metering_mode"] == "subject_priority"
    assert inside_adaptive["scene_target_luma"] == 115
    assert inside_adaptive["scene_meter_percentile"] == 25.0
    assert inside_adaptive["clipped_fraction_limit"] == 0.25
    assert inside_adaptive["subject_hold_seconds"] == 2.0
    assert inside_adaptive["darken_filter_speed"] == 0.40
    assert inside_adaptive["post_write_settle_seconds"] == 1.20
    assert inside_adaptive["control_response_offset"] == 63.0
    assert profiles["jetson_16mp_usb_720p25_mjpg"]["uvc_controls"]["gain"] == 0

    outside_adaptive = profiles["jetson_arducam_b0497_1080p60_yuyv"]["adaptive_exposure"]
    assert outside_adaptive["target_shutter_exposure"] == 80
    assert outside_adaptive["max_shutter_exposure"] == 180
    assert outside_adaptive["exposure_response_power"] == 1.639372


def test_runtime_config_enables_only_a_complete_adaface_engine(
    tmp_path: Path,
    monkeypatch,
) -> None:
    engine = tmp_path / "adaface.engine"
    monkeypatch.setattr(
        jetson_prepare_yolo_engine,
        "DEFAULT_ADAFACE_ENGINE_PATH",
        engine,
    )
    output = tmp_path / "jetson.json"
    arguments = {
        "base_config_path": Path(__file__).resolve().parents[1] / "config.json",
        "output_config_path": output,
        "engine_path": tmp_path / "yolo.engine",
        "yolo_task": "detect",
        "face_det_size": 320,
    }

    write_runtime_config(**arguments)
    assert json.loads(output.read_text(encoding="utf-8"))["model"]["adaface_engine_path"] is None

    engine.write_bytes(b"engine")
    engine.with_suffix(".engine.json").write_text("{}", encoding="utf-8")
    write_runtime_config(**arguments)
    assert json.loads(output.read_text(encoding="utf-8"))["model"]["adaface_engine_path"] == str(
        engine.resolve()
    )
