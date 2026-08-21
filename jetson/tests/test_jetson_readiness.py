from __future__ import annotations

from jetson.services.check_readiness import _missing_model_files


def test_missing_model_files_reports_only_absent_required_models() -> None:
    models = {
        "canonical_yolo_detect": {"exists": True},
        "canonical_yolo_pose": {"exists": True},
        "canonical_yolo_pose_engine": {"exists": True},
        "adaface_ir101_webface12m": {"exists": False},
    }

    assert _missing_model_files(models) == ["adaface_ir101_webface12m"]
    assert _missing_model_files({name: {"exists": True} for name in models}) == []
