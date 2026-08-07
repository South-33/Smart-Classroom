from __future__ import annotations

import json
from pathlib import Path
import sys

from jetson.tools.jetson_prepare_yolo_engine import parse_args, write_runtime_config


def test_engine_builder_defaults_to_canonical_pose_pipeline(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["jetson_prepare_yolo_engine.py"])
    args = parse_args()
    assert args.task == "pose"
    assert args.detector_max_side == 608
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
        yolo_task="pose",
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
        yolo_task="pose",
        face_det_size=320,
    )

    generated = json.loads(output.read_text(encoding="utf-8"))
    assert generated["model"]["detector_max_side"] == 608
    controls = generated["camera"]["profiles"][
        "jetson_arducam_b0497_1080p60_yuyv"
    ]["uvc_controls"]
    assert controls["exposure_time_absolute"] == 180
    assert controls["gain"] == 16_000
    assert controls["auto_exposure"] == 1
    assert controls["backlight_compensation"] == 0
