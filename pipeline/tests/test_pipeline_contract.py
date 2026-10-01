from __future__ import annotations

import json
from pathlib import Path

import yaml

from smartcampus.pipeline_contract import (
    CANONICAL_ADAFACE_MODEL_SOURCE,
    CANONICAL_DETECTOR_MAX_SIDE,
    CANONICAL_FACE_DET_SIZE,
    CANONICAL_FACE_PATH_MODE,
    CANONICAL_TOPDOWN_ADAPTIVE_CONFIRM,
    CANONICAL_TOPDOWN_DETECT_EVERY,
    CANONICAL_TOPDOWN_POSE_BACKEND,
    CANONICAL_TOPDOWN_POSE_CACHE_FRAMES,
    CANONICAL_TOPDOWN_POSE_ENGINE,
    CANONICAL_TOPDOWN_POSE_INPUT,
    CANONICAL_TOPDOWN_POSE_MODEL_NAME,
    CANONICAL_TOPDOWN_POSE_SCHEDULE,
    CANONICAL_TRACKER_CONFIG,
    CANONICAL_YOLO_TASK,
    adaface_model_matches_contract,
    anti_spoof_engine_matches_contract,
    anti_spoof_model_matches_contract,
    canonical_anti_spoof_issues,
    canonical_pipeline_issues,
    check_config_payload,
    detector_model_matches_contract,
    topdown_pose_engine_matches_contract,
    topdown_pose_model_matches_contract,
    tracker_config_matches_contract,
)


def _canonical_kwargs() -> dict[str, object]:
    return {
        "yolo_model": "pipeline/src/smartcampus/person/models/yolo26n.pt",
        "yolo_task": CANONICAL_YOLO_TASK,
        "detector_max_side": CANONICAL_DETECTOR_MAX_SIDE,
        "tracker": CANONICAL_TRACKER_CONFIG,
        "topdown_pose_backend": CANONICAL_TOPDOWN_POSE_BACKEND,
        "topdown_pose_model": f"pipeline/src/smartcampus/person/models/{CANONICAL_TOPDOWN_POSE_MODEL_NAME}",
        "topdown_pose_engine_path": CANONICAL_TOPDOWN_POSE_ENGINE,
        "topdown_pose_input": CANONICAL_TOPDOWN_POSE_INPUT,
        "topdown_detect_every": CANONICAL_TOPDOWN_DETECT_EVERY,
        "topdown_pose_schedule": CANONICAL_TOPDOWN_POSE_SCHEDULE,
        "topdown_pose_cache_frames": CANONICAL_TOPDOWN_POSE_CACHE_FRAMES,
        "topdown_adaptive_confirm": CANONICAL_TOPDOWN_ADAPTIVE_CONFIRM,
        "adaface_model_path": CANONICAL_ADAFACE_MODEL_SOURCE,
        "face_det_size": CANONICAL_FACE_DET_SIZE,
        "face_path_mode": CANONICAL_FACE_PATH_MODE,
    }


def test_contract_accepts_portable_and_jetson_artifacts() -> None:
    assert detector_model_matches_contract("pipeline/src/smartcampus/person/models/yolo26n.pt")
    assert detector_model_matches_contract("/home/jetson/SmartCampus/yolo26n.engine")
    assert not detector_model_matches_contract(
        "pipeline/src/smartcampus/person/models/yolo26n-pose.pt"
    )
    assert tracker_config_matches_contract("pipeline/src/smartcampus/person/sfsort.yaml")
    assert tracker_config_matches_contract("/home/jetson/SmartCampus/pipeline/src/smartcampus/person/sfsort.yaml")
    assert not tracker_config_matches_contract("pipeline/src/smartcampus/person/fasttrack.yaml")
    assert not tracker_config_matches_contract(
        "pipeline/src/smartcampus/person/archive/tracker_configs/bytetrack.yaml"
    )
    assert topdown_pose_model_matches_contract(
        f"/home/jetson/SmartCampus/pipeline/src/smartcampus/person/models/{CANONICAL_TOPDOWN_POSE_MODEL_NAME}"
    )
    assert not topdown_pose_model_matches_contract("rtmpose-t-body7-256x192.onnx")
    assert topdown_pose_engine_matches_contract("/home/jetson/SmartCampus/yolo26n-pose.engine")
    assert not topdown_pose_engine_matches_contract("/home/jetson/SmartCampus/yolo26n-pose-416.engine")
    assert adaface_model_matches_contract(CANONICAL_ADAFACE_MODEL_SOURCE)
    assert not adaface_model_matches_contract(
        "pipeline/src/smartcampus/face/models/adaface_ir101_ms1mv2.pt"
    )
    assert anti_spoof_model_matches_contract(
        "pipeline/src/smartcampus/face/models/minifasnetv2.onnx"
    )
    assert anti_spoof_engine_matches_contract(
        "/home/jetson/SmartCampus2/minifasnetv2_fp16.engine"
    )


def test_repo_config_is_valid_shadow_passage() -> None:
    root = Path(__file__).resolve().parents[2]
    payload = json.loads((root / "config.json").read_text(encoding="utf-8"))
    result = check_config_payload(payload)

    assert payload["passage"]["mode"] == "scene_crossing"
    assert payload["passage"]["shadow"] is True
    assert result["canonical"] is True
    assert result["issues"] == []
    assert result["effective"]["detector_max_side"] == CANONICAL_DETECTOR_MAX_SIDE
    assert result["effective"]["topdown_pose_input"] == CANONICAL_TOPDOWN_POSE_INPUT


def test_contract_accepts_retirement_residual_shadow() -> None:
    root = Path(__file__).resolve().parents[2]
    payload = json.loads((root / "config.json").read_text(encoding="utf-8"))
    payload["passage"] = {
        "enabled": True,
        "mode": "retirement_residual",
        "model_path": "models/passage-parent.pt",
        "retirement_start_model_path": "models/passage-short-start.pt",
        "candidate_id": "retirement-residual-h512-h025",
        "shadow": True,
    }

    result = check_config_payload(payload)
    assert result["canonical"] is True
    assert result["issues"] == []


def test_contract_accepts_scene_crossing_shadow() -> None:
    root = Path(__file__).resolve().parents[2]
    payload = json.loads((root / "config.json").read_text(encoding="utf-8"))
    payload["passage"] = {
        "enabled": True,
        "mode": "scene_crossing",
        "model_path": "models/scene-crossing.pt",
        "candidate_id": "scene-crossing-v46",
        "shadow": True,
    }

    result = check_config_payload(payload)
    assert result["canonical"] is True
    assert result["issues"] == []


def test_contract_rejects_retirement_residual_without_short_start_model() -> None:
    root = Path(__file__).resolve().parents[2]
    payload = json.loads((root / "config.json").read_text(encoding="utf-8"))
    payload["passage"] = {
        "enabled": True,
        "mode": "retirement_residual",
        "model_path": "models/passage-parent.pt",
        "retirement_start_model_path": "",
        "candidate_id": "retirement-residual-h512-h025",
        "shadow": False,
    }

    result = check_config_payload(payload)
    assert result["canonical"] is False
    assert result["issues"] == [
        "passage.retirement_start_model_path is required for retirement_residual"
    ]


def test_contract_requires_valid_passage() -> None:
    root = Path(__file__).resolve().parents[2]

    passage_payload = json.loads((root / "config.json").read_text(encoding="utf-8"))
    passage_payload["passage"]["enabled"] = False
    passage_result = check_config_payload(passage_payload)
    assert passage_result["canonical"] is False
    assert any("passage.enabled" in issue for issue in passage_result["issues"])

    wrong_mode_payload = json.loads((root / "config.json").read_text(encoding="utf-8"))
    wrong_mode_payload["passage"]["mode"] = "shadow"
    wrong_mode_result = check_config_payload(wrong_mode_payload)
    assert wrong_mode_result["canonical"] is False
    assert any("passage.mode" in issue for issue in wrong_mode_result["issues"])

def test_sfsort_production_settings_are_locked() -> None:
    root = Path(__file__).resolve().parents[2]
    payload = yaml.safe_load((root / CANONICAL_TRACKER_CONFIG).read_text(encoding="utf-8"))

    assert payload == {
        "tracker_type": "sfsort",
        "track_high_thresh": 0.30,
        "track_low_thresh": 0.05,
        "new_track_thresh": 0.30,
        "match_th_first": 0.67,
        "match_th_second": 0.30,
        "track_first_margin": 0.005,
        "dynamic_tuning": False,
        "marginal_timeout": 45,
        "central_timeout": 45,
        "frame_width": 1920,
        "frame_height": 1080,
        "horizontal_margin": None,
        "vertical_margin": None,
    }


def test_old_pose_pipeline_is_reported_as_noncanonical() -> None:
    kwargs = _canonical_kwargs()
    kwargs.update(
        yolo_model="pipeline/src/smartcampus/person/models/yolo26n-pose.pt",
        yolo_task="pose",
        tracker="pipeline/src/smartcampus/person/archive/tracker_configs/bytetrack.yaml",
        topdown_pose_backend="rtmpose",
        topdown_pose_model=None,
        topdown_pose_engine_path=None,
    )

    issues = canonical_pipeline_issues(**kwargs)

    assert any("detector model" in issue for issue in issues)
    assert any("yolo task" in issue for issue in issues)
    assert any("tracker" in issue for issue in issues)
    assert any("topdown_pose_backend" in issue for issue in issues)
    assert any("topdown pose model" in issue for issue in issues)
    assert any("topdown pose engine" in issue for issue in issues)


def test_topdown_schedule_regression_is_reported_as_noncanonical() -> None:
    kwargs = _canonical_kwargs()
    kwargs.update(
        topdown_detect_every=3,
        topdown_pose_schedule="skip",
        topdown_pose_cache_frames=0,
        topdown_adaptive_confirm=False,
    )

    issues = canonical_pipeline_issues(**kwargs)

    assert any("topdown_detect_every" in issue for issue in issues)
    assert any("topdown_pose_schedule" in issue for issue in issues)
    assert any("topdown_pose_cache_frames" in issue for issue in issues)
    assert any("topdown_adaptive_confirm" in issue for issue in issues)


def test_wrong_adaface_checkpoint_is_reported_as_noncanonical() -> None:
    kwargs = _canonical_kwargs()
    kwargs["adaface_model_path"] = (
        "pipeline/src/smartcampus/face/models/adaface_ir101_ms1mv2.pt"
    )

    issues = canonical_pipeline_issues(**kwargs)

    assert issues == ["AdaFace model must be 'adaface_ir101_webface12m.pt'"]


def test_pad_mode_matches_contract() -> None:
    valid_issues = canonical_anti_spoof_issues(
        {
            "enabled": True,
            "mode": "enforce",
            "model": "minifas_v2",
            "model_path": "pipeline/src/smartcampus/face/models/minifasnetv2.onnx",
            "runtime": "tensorrt",
            "engine_path": "minifasnetv2_fp16.engine",
            "crop_scale": 2.7,
            "input_size": [80, 80],
            "max_batch_size": 6,
            "live_threshold": 0.95,
            "spoof_threshold": 0.995,
            "confirm_spoof_hits": 2,
            "retry_ms": 150.0,
        }
    )
    assert valid_issues == []

    invalid_issues = canonical_anti_spoof_issues(
        {
            "enabled": True,
            "mode": "shadow",
            "model": "minifas_v2",
            "model_path": "pipeline/src/smartcampus/face/models/minifasnetv2.onnx",
            "runtime": "tensorrt",
            "engine_path": "minifasnetv2_fp16.engine",
            "crop_scale": 2.7,
            "input_size": [80, 80],
            "max_batch_size": 6,
            "live_threshold": 0.95,
            "spoof_threshold": 0.995,
            "confirm_spoof_hits": 2,
            "retry_ms": 150.0,
        }
    )
    assert any("mode" in issue for issue in invalid_issues)
