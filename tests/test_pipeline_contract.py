from __future__ import annotations

import json
from pathlib import Path

from smartcampus.pipeline_contract import (
    CANONICAL_ADAFACE_MODEL_SOURCE,
    CANONICAL_DETECTOR_MAX_SIDE,
    CANONICAL_FACE_PATH_MODE,
    CANONICAL_FACE_DET_SIZE,
    CANONICAL_YOLO_TASK,
    adaface_model_matches_contract,
    canonical_pipeline_issues,
    check_config_payload,
    detector_model_matches_contract,
)


def test_contract_accepts_portable_and_jetson_artifacts() -> None:
    assert detector_model_matches_contract("pipeline/models/person/yolo26n-pose.pt")
    assert detector_model_matches_contract("/home/jetson/SmartCampus/yolo26n-pose.engine")
    assert not detector_model_matches_contract("pipeline/models/person/yolo26n.pt")
    assert not detector_model_matches_contract("pipeline/models/person/yolo26s.pt")
    assert adaface_model_matches_contract(CANONICAL_ADAFACE_MODEL_SOURCE)
    assert adaface_model_matches_contract(
        "/home/jetson/SmartCampus/pipeline/models/face/adaface_ir101_webface12m.pt"
    )
    assert not adaface_model_matches_contract("pipeline/models/face/adaface_ir101_ms1mv2.pt")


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
        adaface_model_path=CANONICAL_ADAFACE_MODEL_SOURCE,
        face_det_size=(640, 640),
        face_path_mode=CANONICAL_FACE_PATH_MODE,
    )
    assert len(issues) == 4
    assert any("model" in issue for issue in issues)
    assert any(CANONICAL_YOLO_TASK in issue for issue in issues)
    assert any(str(CANONICAL_DETECTOR_MAX_SIDE) in issue for issue in issues)
    assert any(str(list(CANONICAL_FACE_DET_SIZE)) in issue for issue in issues)


def test_wrong_adaface_checkpoint_is_reported_as_noncanonical() -> None:
    issues = canonical_pipeline_issues(
        yolo_model="pipeline/models/person/yolo26n-pose.pt",
        yolo_task=CANONICAL_YOLO_TASK,
        detector_max_side=CANONICAL_DETECTOR_MAX_SIDE,
        adaface_model_path="pipeline/models/face/adaface_ir101_ms1mv2.pt",
        face_det_size=CANONICAL_FACE_DET_SIZE,
        face_path_mode=CANONICAL_FACE_PATH_MODE,
    )
    assert issues == ["AdaFace model must be 'adaface_ir101_webface12m.pt'"]
