from __future__ import annotations

import json
from pathlib import Path

import pytest

from smartcampus.config import default_app_config, default_config_payload, load_config, load_config_payload


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_config_defaults_to_unlimited_face_checks() -> None:
    config = load_config_payload(None)

    assert config.model.preset_id == "yolo26s-bytetrack-adaface-efficient"
    assert config.model.yolo_model == "yolo26s.pt"
    assert config.model.face_backend == "adaface"
    assert config.model.detector_max_side == 800
    assert config.model.track_bbox_smoothing_beta == 0.45
    assert config.face.max_face_checks_per_track is None
    assert config.face.enrollment_pose.enabled is True
    assert config.face_quality.enabled is True
    assert config.face_quality.min_face_box_px == 42
    assert config.face_quality.min_inter_eye_distance_px == 24.0
    assert config.face_quality.max_nose_offset_ratio == 0.58
    assert config.face_quality.blur_laplacian_reject_below == 3.0
    assert config.face_quality.blur_laplacian_good_above == 45.0
    assert config.face_quality.min_quality_score_for_face_id == 0.6
    assert config.liveness.antispoof_enabled is False
    assert config.liveness.antispoof_providers == ("CPUExecutionProvider",)
    assert config.liveness.antispoof_blocks_identity is False
    assert config.camera.preferred_backend_order == ("MSMF", "DEFAULT", "DSHOW")
    assert config.camera.prefer_mjpeg is False
    assert config.camera.exposure is None
    assert config.camera.backlight_compensation is None
    assert config.camera.flip_vertical is False
    assert config.camera.flip_horizontal is False
    assert config.camera.low_light_denoise_enabled is False
    assert config.camera.low_light_denoise_processing_size == (320, 180)
    assert config.camera.low_light_denoise_use_gpu is False
    assert config.camera.adaptive_exposure.enabled is False
    assert config.camera.adaptive_exposure.available is False
    assert config.camera.adaptive_exposure.initial_exposure == 150


def test_load_config_anchors_resource_paths_to_config_file(tmp_path: Path) -> None:
    config_dir = tmp_path / "deployment"
    config_dir.mkdir()
    (config_dir / "configs").mkdir()
    (config_dir / "configs" / "tracker.yaml").write_text("tracker_type: bytetrack\n", encoding="utf-8")
    config_path = config_dir / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "model": {
                    "yolo_model": "models/person.pt",
                    "tracker": "configs/tracker.yaml",
                    "adaface_model_path": "models/adaface.onnx",
                },
                "doorway": {
                    "entry_classifier_model_path": "models/entry.onnx",
                    "entry_scene_path": "configs/doorway.json",
                },
                "liveness": {"antispoof_model_path": "models/pad.onnx"},
            }
        ),
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert config.model.yolo_model == str((config_dir / "models" / "person.pt").resolve())
    assert config.model.tracker == str((config_dir / "configs" / "tracker.yaml").resolve())
    assert config.model.adaface_model_path == str((config_dir / "models" / "adaface.onnx").resolve())
    assert config.doorway.entry_classifier_model_path == str((config_dir / "models" / "entry.onnx").resolve())
    assert config.doorway.entry_scene_path == str((config_dir / "configs" / "doorway.json").resolve())
    assert config.liveness.antispoof_model_path == str((config_dir / "models" / "pad.onnx").resolve())


def test_load_config_preserves_ultralytics_tracker_alias(tmp_path: Path) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"model": {"tracker": "bytetrack.yaml"}}), encoding="utf-8")

    config = load_config(config_path)

    assert config.model.tracker == "bytetrack.yaml"


def test_empty_payload_uses_same_defaults_as_none() -> None:
    none_config = load_config_payload(None)
    empty_config = load_config_payload({})

    assert empty_config.model == none_config.model
    assert empty_config.doorway == none_config.doorway
    assert empty_config.face == none_config.face
    assert empty_config.face_quality == none_config.face_quality
    assert empty_config.camera == none_config.camera
    assert empty_config.liveness == none_config.liveness


def test_default_config_payload_matches_default_app_config() -> None:
    defaults = default_app_config()
    round_tripped = load_config_payload(default_config_payload())

    assert round_tripped == defaults


def test_entry_shadow_config_round_trips() -> None:
    config = load_config_payload(
        {
            "doorway": {
                "entry_shadow_enabled": True,
                "entry_classifier_model_path": "output/entry.joblib",
                "entry_scene_path": "scene.json",
                "entry_classifier_interval_frames": 7,
                "entry_probability_threshold": 0.55,
                "entry_min_visible_tail_ratio": 0.3,
                "entry_provisional_settlement_ms": 12_000,
            }
        }
    )

    assert config.doorway.entry_shadow_enabled is True
    assert config.doorway.entry_classifier_model_path == "output/entry.joblib"
    assert config.doorway.entry_scene_path == "scene.json"
    assert config.doorway.entry_classifier_interval_frames == 7
    assert config.doorway.entry_probability_threshold == 0.55
    assert config.doorway.entry_min_visible_tail_ratio == 0.3
    assert config.doorway.entry_provisional_settlement_ms == 12_000


def test_config_example_keeps_runtime_defaults_aligned() -> None:
    payload = json.loads((PROJECT_ROOT / "config.example.json").read_text(encoding="utf-8"))
    example = load_config_payload(payload)
    defaults = default_app_config()

    assert example.model == defaults.model
    assert example.doorway == defaults.doorway
    assert example.face == defaults.face
    assert example.face_quality == defaults.face_quality
    assert example.guest_memory == defaults.guest_memory
    assert example.liveness == defaults.liveness


def test_config_example_keeps_documented_camera_profiles() -> None:
    payload = json.loads((PROJECT_ROOT / "config.example.json").read_text(encoding="utf-8"))
    example = load_config_payload(payload)

    assert example.camera.resolved_profile_id("Arducam B0497") == "arducam_b0497_1080p60"
    assert example.camera.active_profile("Arducam B0497").fps == 30.0
    assert example.camera.active_profile("Arducam B0497").low_light_denoise_enabled is False
    assert example.camera.active_profile("Arducam B0497").low_light_denoise_iir_alpha == 0.15
    assert example.camera.active_profile("Arducam B0497").low_light_denoise_trigger_on == 3.5
    assert example.camera.active_profile("Arducam B0497").low_light_denoise_processing_size == (160, 90)
    assert example.camera.active_profile("Arducam B0497").low_light_denoise_use_gpu is False
    assert example.camera.active_profile("Arducam B0497").uvc_controls == {
        "auto_exposure": 1,
        "exposure_time_absolute": 100,
        "gain": 100,
        "backlight_compensation": 0,
        "power_line_frequency": 1,
    }
    assert example.camera.active_profile("Arducam B0497").adaptive_exposure.control_name == "gain"
    assert example.camera.active_profile("Arducam B0497").adaptive_exposure.enabled is True
    assert example.camera.resolved_profile_id("16MP USB Camera") == "webcam_2k_4_3"
    assert example.camera.active_profile("16MP USB Camera").prefer_mjpeg is True
    assert example.camera.active_profile("16MP USB Camera").exposure == -6.0
    assert example.camera.active_profile("16MP USB Camera").uvc_controls == {
        "auto_exposure": 1,
        "exposure_time_absolute": 150,
        "exposure_dynamic_framerate": 0,
        "saturation": 100,
        "gain": 100,
        "backlight_compensation": 0,
        "power_line_frequency": 1,
    }
    assert example.camera.active_profile("16MP USB Camera").adaptive_exposure.control_name == "gain"
    assert example.camera.active_profile("16MP USB Camera").adaptive_exposure.enabled is True
    assert example.camera.active_profile("16MP USB Camera").adaptive_exposure.min_exposure == 0
    assert example.camera.active_profile("16MP USB Camera").adaptive_exposure.max_exposure == 100


def test_liveness_defer_config_round_trips() -> None:
    config = load_config_payload(
        {
            "liveness": {
                "antispoof_defer_enabled": False,
                "antispoof_defer_threshold": 0.22,
            }
        }
    )

    assert config.liveness.antispoof_defer_enabled is False
    assert config.liveness.antispoof_defer_threshold == 0.22


def test_adaptive_exposure_accepts_zero_gain_minimum() -> None:
    config = load_config_payload(
        {
            "camera": {
                "adaptive_exposure": {
                    "min_exposure": 0,
                    "max_exposure": 100,
                    "initial_exposure": 0,
                }
            }
        }
    )

    assert config.camera.adaptive_exposure.min_exposure == 0
    assert config.camera.adaptive_exposure.initial_exposure == 0


def test_liveness_antispoof_blocking_config_round_trips() -> None:
    config = load_config_payload({"liveness": {"antispoof_blocks_identity": True}})

    assert config.liveness.antispoof_blocks_identity is True


def test_liveness_antispoof_enable_config_round_trips() -> None:
    config = load_config_payload({"liveness": {"antispoof_enabled": True}})

    assert config.liveness.antispoof_enabled is True


def test_face_quality_config_round_trips() -> None:
    config = load_config_payload(
        {
            "face_quality": {
                "enabled": False,
                "min_face_box_px": 64,
                "min_inter_eye_distance_px": 22,
                "max_nose_offset_ratio": 0.44,
                "min_quality_score_for_face_id": 0.61,
            }
        }
    )

    assert config.face_quality.enabled is False
    assert config.face_quality.min_face_box_px == 64
    assert config.face_quality.min_inter_eye_distance_px == 22
    assert config.face_quality.max_nose_offset_ratio == 0.44
    assert config.face_quality.min_quality_score_for_face_id == 0.61


def test_camera_profile_can_override_capture_preferences() -> None:
    config = load_config_payload(
        {
            "camera": {
                "profile_id": "webcam_2k_4_3",
                "fps": 20,
                "exposure": -4,
                "flip_vertical": False,
                "flip_horizontal": False,
                "preferred_resolutions": [[1920, 1080]],
                "profiles": {
                    "webcam_2k_4_3": {
                        "doorway_role": "inside_cam",
                        "preferred_backend_order": ["DSHOW", "MSMF"],
                        "preferred_resolutions": [[2048, 1536], [1600, 1200]],
                        "preferred_fps": [30, 15],
                        "prefer_mjpeg": True,
                        "fps": 25,
                        "exposure": -6,
                        "backlight_compensation": 1,
                        "uvc_controls": {
                            "auto_exposure": 1,
                            "exposure_time_absolute": "313",
                            "saturation": 128,
                            "gain": 100,
                            "ignored": None,
                        },
                        "adaptive_exposure": {
                            "immediate_subject_shutter_restore": False,
                        },
                        "flip_vertical": True,
                        "flip_horizontal": True,
                        "low_light_denoise_enabled": True,
                        "low_light_denoise_trigger_on": 2.4,
                        "low_light_denoise_processing_size": [480, 270],
                        "low_light_denoise_use_gpu": True,
                    }
                },
            }
        }
    )

    active_profile = config.camera.active_profile()

    assert config.camera.profile_id == "webcam_2k_4_3"
    assert active_profile.preferred_backend_order == ("DSHOW", "MSMF")
    assert active_profile.preferred_resolutions == ((2048, 1536), (1600, 1200))
    assert active_profile.preferred_fps == (30.0, 15.0)
    assert active_profile.fps == 25.0
    assert active_profile.exposure == -6.0
    assert active_profile.backlight_compensation == 1.0
    assert active_profile.uvc_controls == {
        "auto_exposure": 1,
        "exposure_time_absolute": 313,
        "saturation": 128,
        "gain": 100,
    }
    assert active_profile.adaptive_exposure.immediate_subject_shutter_restore is False
    assert active_profile.flip_vertical is True
    assert active_profile.flip_horizontal is True
    assert active_profile.low_light_denoise_enabled is True
    assert active_profile.low_light_denoise_trigger_on == 2.4
    assert active_profile.low_light_denoise_processing_size == (480, 270)
    assert active_profile.low_light_denoise_use_gpu is True
    assert config.camera.preferred_resolutions == ((1920, 1080),)


def test_camera_profile_inherits_root_camera_controls_when_unspecified() -> None:
    config = load_config_payload(
        {
            "camera": {
                "profile_id": "webcam_2k_4_3",
                "fps": 24,
                "exposure": -7,
                "uvc_controls": {"saturation": 128},
                "flip_vertical": False,
                "flip_horizontal": True,
                "low_light_denoise_enabled": True,
                "profiles": {
                    "webcam_2k_4_3": {
                        "preferred_backend_order": ["DSHOW"],
                        "preferred_resolutions": [[1600, 1200]],
                        "preferred_fps": [20],
                        "prefer_mjpeg": True,
                    }
                },
            }
        }
    )

    active_profile = config.camera.active_profile()

    assert active_profile.fps == 24.0
    assert active_profile.exposure == -7.0
    assert active_profile.backlight_compensation is None
    assert active_profile.uvc_controls == {"saturation": 128}
    assert active_profile.flip_vertical is False
    assert active_profile.flip_horizontal is True
    assert active_profile.low_light_denoise_enabled is True


def test_camera_device_profiles_can_override_profile_by_name() -> None:
    config = load_config_payload(
        {
            "camera": {
                "profile_id": "default",
                "flip_vertical": False,
                "flip_horizontal": False,
                "device_profiles": {
                    "Integrated Camera": "integrated_camera_mirrored",
                    "16MP USB Camera": "webcam_2k_4_3",
                },
                "profiles": {
                    "integrated_camera_mirrored": {
                        "preferred_backend_order": ["DSHOW"],
                        "preferred_resolutions": [[1280, 720]],
                        "preferred_fps": [30],
                        "flip_horizontal": True,
                    },
                    "webcam_2k_4_3": {
                        "doorway_role": "inside_cam",
                        "preferred_backend_order": ["DSHOW"],
                        "preferred_resolutions": [[2048, 1536]],
                        "preferred_fps": [30],
                        "prefer_mjpeg": True,
                        "fps": 30,
                        "exposure": -5,
                        "backlight_compensation": 1,
                        "flip_vertical": True,
                        "low_light_denoise_enabled": True,
                    }
                },
            }
        }
    )

    default_profile = config.camera.active_profile("Integrated Camera")
    usb_profile = config.camera.active_profile("ELP 16MP USB Camera")

    assert config.camera.resolved_profile_id("Integrated Camera") == "integrated_camera_mirrored"
    assert config.camera.resolved_profile_id("ELP 16MP USB Camera") == "webcam_2k_4_3"
    assert default_profile.flip_vertical is False
    assert default_profile.flip_horizontal is True
    assert usb_profile.preferred_resolutions == ((2048, 1536),)
    assert usb_profile.exposure == -5.0
    assert usb_profile.backlight_compensation == 1.0
    assert usb_profile.flip_vertical is True
    assert usb_profile.flip_horizontal is False
    assert usb_profile.doorway_role == "inside_cam"


def test_camera_device_profiles_can_select_arducam_b0497_profile() -> None:
    config = load_config_payload(
        {
            "camera": {
                "device_profiles": {
                    "Arducam B0497": "arducam_b0497_1080p60",
                },
                "profiles": {
                    "arducam_b0497_1080p60": {
                        "doorway_role": "outside_cam",
                        "preferred_backend_order": ["DSHOW", "MSMF", "DEFAULT"],
                        "preferred_resolutions": [[1920, 1080], [1280, 720], [3840, 2160]],
                        "preferred_fps": [60, 90, 15],
                        "prefer_mjpeg": False,
                        "fps": 60,
                        "backlight_compensation": 1,
                        "flip_vertical": True,
                        "low_light_denoise_enabled": True,
                    }
                },
            }
        }
    )

    profile = config.camera.active_profile("Arducam B0497 (USB3 8.3MP)")

    assert config.camera.resolved_profile_id("Arducam B0497 (USB3 8.3MP)") == "arducam_b0497_1080p60"
    assert profile.preferred_backend_order == ("DSHOW", "MSMF", "DEFAULT")
    assert profile.preferred_resolutions == ((1920, 1080), (1280, 720), (3840, 2160))
    assert profile.preferred_fps == (60.0, 90.0, 15.0)
    assert profile.prefer_mjpeg is False
    assert profile.fps == 60.0
    assert profile.backlight_compensation == 1.0
    assert profile.doorway_role == "outside_cam"
    assert profile.flip_vertical is True
    assert profile.low_light_denoise_enabled is True


def test_config_rejects_unknown_camera_device_profile_target() -> None:
    with pytest.raises(ValueError):
        load_config_payload(
            {
                "camera": {
                    "device_profiles": {
                        "Integrated Camera": "missing",
                    }
                }
            }
        )


def test_config_rejects_unknown_camera_profile_id() -> None:
    with pytest.raises(ValueError):
        load_config_payload({"camera": {"profile_id": "missing"}})


def test_config_rejects_invalid_doorway_boundaries() -> None:
    with pytest.raises(ValueError):
        load_config_payload(
            {
                "doorway": {
                    "axis": "x",
                    "outside_max": 0.7,
                    "inside_min": 0.6,
                    "stable_frames": 3
                }
            }
        )


def test_config_rejects_invalid_pose_thresholds() -> None:
    with pytest.raises(ValueError):
        load_config_payload(
            {
                "face": {
                    "enrollment_pose": {
                        "enabled": True,
                        "frontal_yaw_max_deg": -1
                    }
                }
            }
        )


def test_config_accepts_adaface_backend() -> None:
    config = load_config_payload(
        {
            "model": {
                "face_backend": "adaface",
                "adaface_model_path": "data/models/adaface_ir101_ms1mv2.pt"
            }
        }
    )

    assert config.model.face_backend == "adaface"
    assert config.model.adaface_model_path == "data/models/adaface_ir101_ms1mv2.pt"


def test_config_accepts_explicit_detector_max_side() -> None:
    config = load_config_payload(
        {
            "model": {
                "detector_max_side": 960,
            }
        }
    )

    assert config.model.detector_max_side == 960


def test_config_accepts_explicit_detector_iou() -> None:
    config = load_config_payload(
        {
            "model": {
                "detector_iou": 0.45,
            }
        }
    )

    assert config.model.detector_iou == 0.45


def test_config_rejects_invalid_detector_iou() -> None:
    with pytest.raises(ValueError, match="model.detector_iou"):
        load_config_payload(
            {
                "model": {
                    "detector_iou": 0.0,
                }
            }
        )


def test_config_rejects_tiny_detector_max_side() -> None:
    with pytest.raises(ValueError):
        load_config_payload(
            {
                "model": {
                    "detector_max_side": 16,
                }
            }
        )


def test_config_rejects_invalid_track_bbox_smoothing_beta() -> None:
    with pytest.raises(ValueError):
        load_config_payload({"model": {"track_bbox_smoothing_beta": 0.0}})


def test_config_accepts_scene_clip_darken_ratio() -> None:
    config = load_config_payload(
        {
            "camera": {
                "adaptive_exposure": {
                    "min_step_ratio": 0.75,
                    "max_step_ratio": 1.22,
                    "subject_scene_clip_step_ratio": 0.82,
                }
            }
        }
    )

    assert config.camera.adaptive_exposure.subject_scene_clip_step_ratio == 0.82


def test_config_rejects_invalid_liveness_defer_threshold() -> None:
    with pytest.raises(ValueError):
        load_config_payload(
            {
                "liveness": {
                    "antispoof_threshold": 0.55,
                    "antispoof_defer_threshold": 0.70,
                }
            }
        )
