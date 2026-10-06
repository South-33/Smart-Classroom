from __future__ import annotations

import pytest

import pipeline.production.cameras.camera_controls as camera_controls_module
from pipeline.production.cameras.camera_controls import (
    CameraControlError,
    _normalize_value,
    camera_control_bounds,
    linux_camera_usb_speed_mbps,
    parse_v4l2_controls,
    require_arducam_superspeed,
)
from pipeline.production.cameras.windows_camera_controls import _PropertySpec, _property_state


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
        "pipeline.production.cameras.camera_controls.list_camera_controls",
        lambda _index: [
            {
                "name": "exposure_time_absolute",
                "minimum": 1,
                "maximum": 1000,
            }
        ],
    )

    assert camera_control_bounds(0, "exposure_time_absolute") == (1, 1000)


def test_arducam_superspeed_guard_accepts_5000_mbps_link(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(camera_controls_module.sys, "platform", "linux")
    node = tmp_path / "video0"
    device = node / "device"
    device.mkdir(parents=True)
    (node / "name").write_text("Arducam B0497 (USB3 8.3MP)", encoding="utf-8")
    (device / "speed").write_text("5000\n", encoding="utf-8")

    assert linux_camera_usb_speed_mbps(0, sysfs_root=tmp_path) == 5000
    require_arducam_superspeed(0, sysfs_root=tmp_path)


def test_arducam_superspeed_guard_rejects_usb2_link(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(camera_controls_module.sys, "platform", "linux")
    node = tmp_path / "video0"
    device = node / "device"
    device.mkdir(parents=True)
    (node / "name").write_text("Arducam B0497 (USB3 8.3MP)", encoding="utf-8")
    (device / "speed").write_text("480\n", encoding="utf-8")

    with pytest.raises(CameraControlError, match="must use a SuperSpeed USB port"):
        require_arducam_superspeed(0, sysfs_root=tmp_path)


def test_windows_camera_control_listing_uses_directshow_adapter(monkeypatch) -> None:
    expected = [{"name": "brightness", "value": 128}]
    monkeypatch.setattr(camera_controls_module.sys, "platform", "win32")
    monkeypatch.setattr(
        "pipeline.production.cameras.windows_camera_controls.list_windows_camera_controls",
        lambda index: expected if index == 3 else [],
    )

    assert camera_controls_module.list_camera_controls(3) == expected


def test_directshow_property_state_accepts_comtypes_out_tuple_contract() -> None:
    class FakeInterface:
        def GetRange(self, property_id: int):
            assert property_id == 4
            return (-12, -3, 1, -6, 3)

        def Get(self, property_id: int):
            assert property_id == 4
            return (-5, 1)

    state = _property_state(FakeInterface(), _PropertySpec("exposure", "Exposure", 4, "camera"))

    assert state == {
        "minimum": -12,
        "maximum": -3,
        "step": 1,
        "default": -6,
        "caps": 3,
        "value": -5,
        "flags": 1,
    }
