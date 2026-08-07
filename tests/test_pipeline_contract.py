from __future__ import annotations

import json
from pathlib import Path

from smartcampus.pipeline_contract import (
    CANONICAL_DETECTOR_MAX_SIDE,
    CANONICAL_FACE_DET_SIZE,
    CANONICAL_YOLO_TASK,
    canonical_pipeline_issues,
    check_config_payload,
    detector_model_matches_contract,
)


def test_contract_accepts_portable_and_jetson_artifacts() -> None:
    assert detector_model_matches_contract("pipeline/models/person/yolo26n-pose.pt")
    assert detector_model_matches_contract("/home/jetson/SmartCampus2/yolo26n-pose.engine")
    assert not detector_model_matches_contract("pipeline/models/person/yolo26n.pt")
    assert not detector_model_matches_contract("pipeline/models/person/yolo26s.pt")


def test_repo_portable_config_matches_canonical_pipeline() -> None:
    root = Path(__file__).resolve().parents[1]
    payload = json.loads((root / "config.json").read_text(encoding="utf-8"))
    result = check_config_payload(payload)
    assert result["canonical"] is True
    assert result["issues"] == []


def test_detect_only_pipeline_is_reported_as_noncanonical() -> None:
    issues = canonical_pipeline_issues(
        yolo_model="pipeline/models/person/yolo26n.pt",
        yolo_task="detect",
        detector_max_side=800,
        face_det_size=(640, 640),
        face_path_mode="scrfd",
    )
    assert len(issues) == 4
    assert any("model" in issue for issue in issues)
    assert any(CANONICAL_YOLO_TASK in issue for issue in issues)
    assert any(str(CANONICAL_DETECTOR_MAX_SIDE) in issue for issue in issues)
    assert any(str(list(CANONICAL_FACE_DET_SIZE)) in issue for issue in issues)
