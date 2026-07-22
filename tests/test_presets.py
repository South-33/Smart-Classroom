from __future__ import annotations

from smartcampus.presets import get_model_preset, list_model_presets


def test_preset_catalog_exposes_expected_presets() -> None:
    presets = list_model_presets()
    preset_ids = [preset["id"] for preset in presets]

    assert "yolo26n-pose-bytetrack-adaface" in preset_ids
    assert "yolo26s-bytetrack-adaface-efficient" in preset_ids
    pose_preset = get_model_preset("yolo26n-pose-bytetrack-adaface")
    assert pose_preset is not None
    assert pose_preset.config["model"]["yolo_model"] == "yolo26n-pose.pt"


def test_get_model_preset_returns_full_config() -> None:
    preset = get_model_preset("yolo26s-bytetrack-insightface")

    assert preset is not None
    assert preset.config["model"]["face_backend"] == "insightface"
    assert preset.config["model"]["yolo_model"] == "yolo26s.pt"
    assert preset.config["face"]["enrollment_pose"]["enabled"] is True


def test_adaface_efficient_preset_declares_backend_specific_model_path() -> None:
    preset = get_model_preset("yolo26s-bytetrack-adaface-efficient")

    assert preset is not None
    assert preset.config["model"]["face_backend"] == "adaface"
    assert preset.config["model"]["adaface_model_path"].endswith("adaface_ir101_ms1mv2.pt")
    assert preset.config["model"]["yolo_model"] == "yolo26s.pt"
    assert preset.config["face"]["min_det_score"] == 0.3
    assert preset.config["face"]["min_blur_score"] == 3.0
    assert preset.config["face"]["face_check_interval"] == 3


def test_full_cadence_adaface_preset_keeps_every_frame_checks() -> None:
    preset = get_model_preset("yolo26s-bytetrack-adaface")

    assert preset is not None
    assert preset.config["model"]["face_backend"] == "adaface"
    assert preset.config["model"]["yolo_model"] == "yolo26s.pt"
    assert preset.config["face"]["face_check_interval"] == 1


def test_adaface_plus_preset_relaxes_face_gates() -> None:
    preset = get_model_preset("yolo26s-bytetrack-adaface-plus")

    assert preset is not None
    assert preset.config["model"]["face_backend"] == "adaface"
    assert preset.config["model"]["yolo_model"] == "yolo26s.pt"
    assert preset.config["face"]["min_face_size"] == 32
    assert preset.config["face"]["min_det_score"] == 0.0
    assert preset.config["face"]["min_blur_score"] == 0.0
    assert preset.config["face"]["face_check_interval"] == 1


def test_removed_legacy_yolo11_presets_are_not_addressable() -> None:
    assert get_model_preset("yolo-bytetrack-adaface") is None
    assert get_model_preset("yolo-bytetrack-adaface-plus") is None
    assert get_model_preset("yolo-bytetrack-insightface") is None
    assert get_model_preset("yolo11s-bytetrack-adaface") is None
