from __future__ import annotations

from smartcampus.presets import get_model_preset, list_model_presets


def test_preset_catalog_exposes_expected_presets() -> None:
    presets = list_model_presets()
    preset_ids = {preset["id"] for preset in presets}

    assert "yolo-bytetrack-insightface" in preset_ids
    assert "yolo-botsort-insightface" in preset_ids
    assert "yolo-bytetrack-opencv-sface" in preset_ids


def test_get_model_preset_returns_full_config() -> None:
    preset = get_model_preset("yolo-bytetrack-insightface")

    assert preset is not None
    assert preset.config["model"]["face_backend"] == "insightface"
    assert preset.config["face"]["enrollment_pose"]["enabled"] is True
