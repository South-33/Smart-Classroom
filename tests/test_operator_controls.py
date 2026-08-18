from __future__ import annotations

from smartcampus.edge.operator import _live_exposure_control_values


def test_live_exposure_readback_maps_controller_values_to_camera_controls() -> None:
    assert _live_exposure_control_values(
        {
            "adaptive_exposure_enabled": True,
            "adaptive_exposure_control_name": "gain",
            "adaptive_exposure_exposure": 7,
            "adaptive_exposure_shutter_control_name": "exposure_time_absolute",
            "adaptive_exposure_shutter_exposure": 42,
        }
    ) == {"gain": 7, "exposure_time_absolute": 42}


def test_live_exposure_readback_ignores_unavailable_values() -> None:
    assert _live_exposure_control_values(
        {
            "adaptive_exposure_enabled": True,
            "adaptive_exposure_control_name": "gain",
            "adaptive_exposure_exposure": None,
            "adaptive_exposure_shutter_control_name": None,
        }
    ) == {}


def test_live_exposure_readback_does_not_replace_manual_controls() -> None:
    assert _live_exposure_control_values(
        {
            "adaptive_exposure_enabled": False,
            "adaptive_exposure_control_name": "gain",
            "adaptive_exposure_exposure": 7,
        }
    ) == {}
