from __future__ import annotations

import json
from pathlib import Path

import pytest

from smartcampus.config import (
    default_app_config,
    default_config_payload,
    load_config,
    load_config_payload,
)


def test_empty_payload_uses_production_defaults() -> None:
    config = load_config_payload({})

    assert config == default_app_config()
    assert config.model.yolo_model == "pipeline/models/person/yolo26n.pt"
    assert config.model.yolo_task == "detect"
    assert config.model.tracker == "pipeline/config/fasttrack_live.yaml"
    assert config.model.detector_max_side == 640
    assert config.model.topdown_pose_model == "pipeline/models/person/rtmpose-t-body7-256x192.onnx"
    assert config.model.topdown_pose_input == (192, 256)
    assert config.model.topdown_detect_every == 2
    assert config.model.topdown_pose_schedule == "skip"
    assert config.model.topdown_pose_cache_frames == 2
    assert config.model.topdown_adaptive_confirm is True
    assert config.model.face_det_size == (320, 320)
    assert config.model.face_backend == "adaface"
    assert config.face.max_face_checks_per_track is None
    assert config.face.face_check_interval == 3
    assert config.face.face_check_backoff_after == 3
    assert config.face.face_check_max_interval == 24
    assert not hasattr(config, "doorway")
    assert not hasattr(config, "guest_memory")
    assert not hasattr(config, "liveness")


def test_default_payload_round_trips() -> None:
    assert load_config_payload(default_config_payload()) == default_app_config()


def test_pose_is_an_explicit_supported_yolo_task() -> None:
    config = load_config_payload(
        {"model": {"yolo_model": "yolo26n-pose.engine", "yolo_task": "pose"}}
    )

    assert config.model.yolo_task == "pose"
    assert config.model.topdown_pose_model is None


def test_topdown_pose_is_an_explicit_detect_task_opt_in() -> None:
    config = load_config_payload(
        {
            "model": {
                "yolo_model": "yolo26n-detect.engine",
                "yolo_task": "detect",
                "tracker": "pipeline/config/fasttrack_live.yaml",
                "topdown_pose_model": "rtmpose-t.onnx",
                "topdown_pose_input": [192, 256],
                "topdown_detect_every": 2,
                "topdown_pose_schedule": "skip",
                "topdown_pose_cache_frames": 2,
                "topdown_adaptive_confirm": True,
            }
        }
    )

    assert config.model.topdown_pose_model == "rtmpose-t.onnx"
    assert config.model.topdown_pose_input == (192, 256)
    assert config.model.topdown_detect_every == 2
    assert config.model.topdown_pose_schedule == "skip"
    assert config.model.topdown_pose_cache_frames == 2
    assert config.model.topdown_adaptive_confirm is True


def test_load_config_resolves_model_paths_but_preserves_ultralytics_aliases(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "production.json"
    config_path.write_text(
        json.dumps(
            {
                "model": {
                    "yolo_model": "yolo26n.engine",
                    "tracker": "configs/tracker.yaml",
                    "topdown_pose_model": "models/pose/rtmpose-t.onnx",
                    "yolo_task": "detect",
                    "adaface_model_path": "models/face/adaface.pt",
                    "adaface_engine_path": "models/face/adaface.engine",
                }
            }
        ),
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert config.model.yolo_model == "yolo26n.engine"
    assert config.model.tracker == "configs/tracker.yaml"
    assert config.model.topdown_pose_model == "models/pose/rtmpose-t.onnx"
    assert config.model.adaface_model_path == str(
        (tmp_path / "models" / "face" / "adaface.pt").resolve()
    )
    assert config.model.adaface_engine_path == str(
        (tmp_path / "models" / "face" / "adaface.engine").resolve()
    )


def test_camera_profile_selects_device_specific_capture_and_exposure() -> None:
    config = load_config_payload(
        {
            "camera": {
                "profiles": {
                    "elp": {
                        "role": "inside_cam",
                        "preferred_backend_order": ["GSTREAMER"],
                        "preferred_resolutions": [[2320, 1744]],
                        "preferred_fps": [30],
                        "prefer_mjpeg": True,
                        "gstreamer_mjpeg_decode": True,
                        "fps": 29.9,
                        "forced_fps": 30,
                        "exposure": 250,
                        "uvc_controls": {"saturation": 100},
                        "adaptive_exposure": {
                            "available": True,
                            "enabled": True,
                            "initial_exposure": 250,
                            "min_exposure": 1,
                            "max_exposure": 313,
                        },
                    }
                },
                "device_profiles": {"16MP USB Camera": "elp"},
            }
        }
    )

    profile = config.camera.active_profile("16MP USB Camera: 16MP USB Camera")

    assert profile.role == "inside_cam"
    assert profile.preferred_resolutions == ((2320, 1744),)
    assert profile.preferred_fps == (30.0,)
    assert profile.fps == 29.9
    assert isinstance(profile.fps, float)
    assert profile.forced_fps == 30.0
    assert profile.exposure == 250.0
    assert profile.uvc_controls["saturation"] == 100
    assert profile.adaptive_exposure.max_exposure == 313


def test_profile_inherits_root_capture_values_when_unspecified() -> None:
    config = load_config_payload(
        {
            "camera": {
                "preferred_fps": [25],
                "uvc_controls": {"gain": 7},
                "profiles": {"camera": {"role": "inside_cam"}},
                "device_profiles": {"Camera": "camera"},
            }
        }
    )

    profile = config.camera.active_profile("Camera")

    assert profile.preferred_fps == (25.0,)
    assert profile.uvc_controls == {"gain": 7}


def test_unknown_device_profile_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown profile"):
        load_config_payload(
            {
                "camera": {
                    "device_profiles": {"Camera": "missing"},
                }
            }
        )


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"model": {"face_backend": "opencv_sface"}}, "face_backend"),
        ({"model": {"yolo_task": "segment"}}, "yolo_task"),
        ({"model": {"detector_iou": 0}}, "detector_iou"),
        ({"model": {"detector_max_side": 16}}, "detector_max_side"),
        ({"model": {"topdown_pose_input": [16, 256]}}, "topdown_pose_input"),
        ({"model": {"topdown_detect_every": 0}}, "topdown_detect_every"),
        ({"model": {"topdown_pose_schedule": "sometimes"}}, "topdown_pose_schedule"),
        ({"model": {"topdown_pose_cache_frames": -1}}, "topdown_pose_cache_frames"),
        (
            {"model": {"yolo_task": "pose", "topdown_pose_model": "rtmpose-t.onnx"}},
            "requires model.yolo_task='detect'",
        ),
        ({"face": {"face_check_interval": 0}}, "face_check_interval"),
        ({"face": {"face_check_backoff_after": 0}}, "face_check_backoff_after"),
        (
            {
                "face": {
                    "face_check_interval": 5,
                    "face_check_max_interval": 4,
                }
            },
            "face_check_max_interval",
        ),
        (
            {
                "face": {
                    "enrollment_pose": {
                        "pose_stability_frames": 0,
                    }
                }
            },
            "enrollment_pose",
        ),
        (
            {
                "camera": {
                    "adaptive_exposure": {
                        "initial_exposure": 500,
                        "min_exposure": 1,
                        "max_exposure": 313,
                    }
                }
            },
            "initial exposure",
        ),
    ],
)
def test_invalid_production_values_are_rejected(
    payload: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        load_config_payload(payload)


def test_zero_based_gain_exposure_is_valid() -> None:
    config = load_config_payload(
        {
            "camera": {
                "adaptive_exposure": {
                    "initial_exposure": 0,
                    "min_exposure": 0,
                    "max_exposure": 100,
                }
            }
        }
    )

    assert config.camera.adaptive_exposure.min_exposure == 0
