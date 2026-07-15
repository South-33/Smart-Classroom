from __future__ import annotations

import pytest

from smartcampus.camera_controls import (
    CameraControlError,
    _normalize_value,
    camera_control_bounds,
    parse_v4l2_controls,
)


V4L2_OUTPUT = """
User Controls

 brightness 0x00980900 (int)    : min=-64 max=64 step=1 default=0 value=-3
 white_balance_automatic 0x0098090c (bool)   : default=1 value=1
 power_line_frequency 0x00980918 (menu)   : min=0 max=2 default=0 value=2 (60 Hz)
                                0: Disabled
                                1: 50 Hz
                                2: 60 Hz
 white_balance_temperature 0x0098091a (int) : min=2300 max=6500 step=1 default=4500 value=4500 flags=inactive
"""


def test_parse_v4l2_controls_preserves_ranges_menus_and_flags() -> None:
    controls = {item["name"]: item for item in parse_v4l2_controls(V4L2_OUTPUT)}

    assert controls["brightness"]["minimum"] == -64
    assert controls["brightness"]["value"] == -3
    assert controls["white_balance_automatic"]["type"] == "bool"
    assert controls["power_line_frequency"]["options"] == [
        {"value": 0, "label": "Disabled"},
        {"value": 1, "label": "50 Hz"},
        {"value": 2, "label": "60 Hz"},
    ]
    assert controls["white_balance_temperature"]["inactive"] is True


def test_normalize_camera_control_rejects_out_of_range_and_unknown_menu_values() -> None:
    integer = {"name": "gain", "type": "int", "minimum": 100, "maximum": 20000, "options": []}
    menu = {
        "name": "auto_exposure",
        "type": "menu",
        "minimum": 0,
        "maximum": 3,
        "options": [{"value": 0}, {"value": 1}],
    }

    assert _normalize_value(integer, 500) == "500"
    assert _normalize_value({"name": "auto", "type": "bool", "options": []}, True) == "1"
    with pytest.raises(CameraControlError):
        _normalize_value(integer, 50)
    with pytest.raises(CameraControlError):
        _normalize_value(menu, 2)


def test_camera_control_bounds_returns_driver_range(monkeypatch) -> None:
    monkeypatch.setattr(
        "smartcampus.camera_controls.list_camera_controls",
        lambda _index: [
            {
                "name": "exposure_time_absolute",
                "minimum": 1,
                "maximum": 1000,
            }
        ],
    )

    assert camera_control_bounds(0, "exposure_time_absolute") == (1, 1000)
