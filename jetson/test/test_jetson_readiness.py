from __future__ import annotations

import json
from pathlib import Path

from jetson.services.check_readiness import _missing_model_files, _yolo_engine_file_info


def test_missing_model_files_reports_only_absent_required_models() -> None:
    models = {
        "canonical_yolo_detect": {"exists": True},
        "canonical_yolo_detect_engine": {"exists": True, "profile_ok": True},
        "canonical_yolo_pose": {"exists": True},
        "canonical_yolo_pose_engine": {"exists": True},
        "adaface_ir101_webface12m": {"exists": False},
    }

    assert _missing_model_files(models) == ["adaface_ir101_webface12m"]
    assert _missing_model_files({name: {"exists": True} for name in models}) == []


def test_yolo_engine_readiness_requires_b2_detector_and_b4_pose_profiles(tmp_path: Path) -> None:
    engine = tmp_path / "yolo26n-pose.engine"
    engine.write_bytes(b"engine")
    manifest = engine.with_suffix(".engine.json")

    missing = _yolo_engine_file_info(engine, task="pose")
    assert missing["profile_ok"] is False

    manifest.write_text(
        json.dumps({"task": "pose", "imgsz": 640, "batch": 1, "dynamic": False}),
        encoding="utf-8",
    )
    wrong = _yolo_engine_file_info(engine, task="pose")
    assert wrong["profile_ok"] is False

    manifest.write_text(
        json.dumps({"task": "pose", "imgsz": 640, "batch": 4, "dynamic": True}),
        encoding="utf-8",
    )
    ready = _yolo_engine_file_info(engine, task="pose")
    assert ready["profile_ok"] is True

    detector = tmp_path / "yolo26n.engine"
    detector.write_bytes(b"engine")
    detector.with_suffix(".engine.json").write_text(
        json.dumps({"task": "detect", "imgsz": 800, "batch": 2, "dynamic": True, "nms": False}),
        encoding="utf-8",
    )
    assert _yolo_engine_file_info(detector, task="detect")["profile_ok"] is False
    detector.with_suffix(".engine.json").write_text(
        json.dumps({"task": "detect", "imgsz": 640, "batch": 2, "dynamic": True, "nms": False}),
        encoding="utf-8",
    )
    assert _yolo_engine_file_info(detector, task="detect")["profile_ok"] is True
