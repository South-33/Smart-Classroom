from __future__ import annotations

import json
from pathlib import Path

from jetson.services.check_readiness import _missing_model_files, _pose_engine_file_info


def test_missing_model_files_reports_only_absent_required_models() -> None:
    models = {
        "canonical_yolo_detect": {"exists": True},
        "canonical_yolo_pose": {"exists": True},
        "canonical_yolo_pose_engine": {"exists": True},
        "adaface_ir101_webface12m": {"exists": False},
    }

    assert _missing_model_files(models) == ["adaface_ir101_webface12m"]
    assert _missing_model_files({name: {"exists": True} for name in models}) == []


def test_pose_engine_readiness_requires_dynamic_b2_manifest(tmp_path: Path) -> None:
    engine = tmp_path / "yolo26n-pose.engine"
    engine.write_bytes(b"engine")
    manifest = engine.with_suffix(".engine.json")

    missing = _pose_engine_file_info(engine)
    assert missing["profile_ok"] is False

    manifest.write_text(
        json.dumps({"task": "pose", "imgsz": 640, "batch": 1, "dynamic": False}),
        encoding="utf-8",
    )
    wrong = _pose_engine_file_info(engine)
    assert wrong["profile_ok"] is False

    manifest.write_text(
        json.dumps({"task": "pose", "imgsz": 640, "batch": 2, "dynamic": True}),
        encoding="utf-8",
    )
    ready = _pose_engine_file_info(engine)
    assert ready["profile_ok"] is True
