from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import sys
from typing import Any


class WindowsCameraControlError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class _PropertySpec:
    name: str
    label: str
    property_id: int
    interface: str
    auto_name: str | None = None
    auto_label: str | None = None


_VIDEO_PROC_AMP_PROPERTIES = (
    _PropertySpec("brightness", "Brightness", 0, "video"),
    _PropertySpec("contrast", "Contrast", 1, "video"),
    _PropertySpec("hue", "Hue", 2, "video"),
    _PropertySpec("saturation", "Saturation", 3, "video"),
    _PropertySpec("sharpness", "Sharpness", 4, "video"),
    _PropertySpec("gamma", "Gamma", 5, "video"),
    _PropertySpec("color_enable", "Color Enable", 6, "video"),
    _PropertySpec(
        "white_balance_temperature",
        "White Balance Temperature",
        7,
        "video",
        "white_balance_automatic",
        "White Balance Automatic",
    ),
    _PropertySpec("backlight_compensation", "Backlight Compensation", 8, "video"),
    _PropertySpec("gain", "Gain", 9, "video"),
)

_CAMERA_CONTROL_PROPERTIES = (
    _PropertySpec("pan", "Pan", 0, "camera"),
    _PropertySpec("tilt", "Tilt", 1, "camera"),
    _PropertySpec("roll", "Roll", 2, "camera"),
    _PropertySpec("zoom", "Zoom", 3, "camera"),
    _PropertySpec("exposure", "Exposure", 4, "camera", "auto_exposure", "Auto Exposure"),
    _PropertySpec("iris", "Iris", 5, "camera", "iris_automatic", "Iris Automatic"),
    _PropertySpec("focus", "Focus", 6, "camera", "focus_automatic", "Focus Automatic"),
)

_PROPERTIES = _VIDEO_PROC_AMP_PROPERTIES + _CAMERA_CONTROL_PROPERTIES
_PROPERTY_BY_NAME = {spec.name: spec for spec in _PROPERTIES}
_AUTO_PROPERTY_BY_NAME = {spec.auto_name: spec for spec in _PROPERTIES if spec.auto_name}
_ALIASES = {
    "exposure_absolute": "exposure",
    "exposure_time_absolute": "exposure",
    "focus_absolute": "focus",
}

_FLAGS_AUTO = 0x1
_FLAGS_MANUAL = 0x2


@lru_cache(maxsize=1)
def _interface_types() -> tuple[type, type]:
    from ctypes import HRESULT, POINTER, c_long
    from comtypes import COMMETHOD, GUID, IUnknown

    class IAMVideoProcAmp(IUnknown):
        _case_insensitive_ = True
        _iid_ = GUID("{C6E13360-30AC-11D0-A18C-00A0C9118956}")
        _idlflags_ = []

    class IAMCameraControl(IUnknown):
        _case_insensitive_ = True
        _iid_ = GUID("{C6E13370-30AC-11D0-A18C-00A0C9118956}")
        _idlflags_ = []

    methods = [
        COMMETHOD(
            [],
            HRESULT,
            "GetRange",
            (["in"], c_long, "Property"),
            (["out"], POINTER(c_long), "pMin"),
            (["out"], POINTER(c_long), "pMax"),
            (["out"], POINTER(c_long), "pSteppingDelta"),
            (["out"], POINTER(c_long), "pDefault"),
            (["out"], POINTER(c_long), "pCapsFlags"),
        ),
        COMMETHOD(
            [],
            HRESULT,
            "Set",
            (["in"], c_long, "Property"),
            (["in"], c_long, "lValue"),
            (["in"], c_long, "Flags"),
        ),
        COMMETHOD(
            [],
            HRESULT,
            "Get",
            (["in"], c_long, "Property"),
            (["out"], POINTER(c_long), "lValue"),
            (["out"], POINTER(c_long), "Flags"),
        ),
    ]
    IAMVideoProcAmp._methods_ = methods
    IAMCameraControl._methods_ = methods
    return IAMVideoProcAmp, IAMCameraControl


def _open_interfaces(camera_index: int) -> tuple[Any, dict[str, Any], Any]:
    if sys.platform != "win32":
        raise WindowsCameraControlError("DirectShow camera controls are only available on Windows")
    try:
        import comtypes
        from pygrabber.dshow_graph import SystemDeviceEnum
        from pygrabber.dshow_ids import DeviceCategories
    except Exception as exc:
        raise WindowsCameraControlError(f"DirectShow camera controls are unavailable: {exc}") from exc

    comtypes.CoInitialize()
    try:
        source_filter, _name = SystemDeviceEnum().get_filter_by_index(
            DeviceCategories.VideoInputDevice,
            int(camera_index),
        )
        video_type, camera_type = _interface_types()
        interfaces: dict[str, Any] = {}
        for key, interface_type in (("video", video_type), ("camera", camera_type)):
            try:
                interfaces[key] = source_filter.QueryInterface(interface_type)
            except Exception:
                continue
        return source_filter, interfaces, comtypes
    except Exception:
        comtypes.CoUninitialize()
        raise


def _close_interfaces(comtypes_module: Any) -> None:
    comtypes_module.CoUninitialize()


def _property_state(interface: Any, spec: _PropertySpec) -> dict[str, int]:
    minimum, maximum, step, default, caps = interface.GetRange(spec.property_id)
    value, flags = interface.Get(spec.property_id)
    return {
        "minimum": int(minimum),
        "maximum": int(maximum),
        "step": max(1, int(step)),
        "default": int(default),
        "caps": int(caps),
        "value": int(value),
        "flags": int(flags),
    }


def list_windows_camera_controls(camera_index: int) -> list[dict[str, Any]]:
    try:
        _source_filter, interfaces, comtypes_module = _open_interfaces(camera_index)
    except Exception as exc:
        if isinstance(exc, WindowsCameraControlError):
            raise
        raise WindowsCameraControlError(f"Unable to query camera {camera_index} controls: {exc}") from exc

    controls: list[dict[str, Any]] = []
    try:
        for spec in _PROPERTIES:
            interface = interfaces.get(spec.interface)
            if interface is None:
                continue
            try:
                state = _property_state(interface, spec)
            except Exception:
                continue
            controls.append(
                {
                    "name": spec.name,
                    "label": spec.label,
                    "type": "bool" if state["minimum"] == 0 and state["maximum"] == 1 else "integer",
                    "minimum": state["minimum"],
                    "maximum": state["maximum"],
                    "step": state["step"],
                    "default": state["default"],
                    "value": state["value"],
                    "options": [],
                    "flags": [],
                    "inactive": False,
                    "read_only": False,
                    "source": "driver",
                }
            )
            if spec.auto_name and state["caps"] & _FLAGS_AUTO:
                controls.append(
                    {
                        "name": spec.auto_name,
                        "label": spec.auto_label,
                        "type": "bool",
                        "minimum": 0,
                        "maximum": 1,
                        "step": 1,
                        "default": int(bool(state["caps"] & _FLAGS_AUTO)),
                        "value": int(bool(state["flags"] & _FLAGS_AUTO)),
                        "options": [],
                        "flags": [],
                        "inactive": False,
                        "read_only": False,
                        "source": "driver",
                    }
                )
    finally:
        _close_interfaces(comtypes_module)
    return controls


def read_windows_camera_control(camera_index: int, name: str) -> int:
    normalized_name = _ALIASES.get(str(name), str(name))
    spec = _PROPERTY_BY_NAME.get(normalized_name) or _AUTO_PROPERTY_BY_NAME.get(normalized_name)
    if spec is None:
        raise WindowsCameraControlError(f"Unknown DirectShow camera control '{name}'")
    _source_filter, interfaces, comtypes_module = _open_interfaces(camera_index)
    try:
        interface = interfaces.get(spec.interface)
        if interface is None:
            raise WindowsCameraControlError(f"Camera {camera_index} does not expose '{name}'")
        state = _property_state(interface, spec)
        if normalized_name in _AUTO_PROPERTY_BY_NAME:
            return int(bool(state["flags"] & _FLAGS_AUTO))
        return state["value"]
    finally:
        _close_interfaces(comtypes_module)


def write_windows_camera_control(camera_index: int, name: str, value: int | float | bool | str) -> None:
    normalized_name = _ALIASES.get(str(name), str(name))
    spec = _PROPERTY_BY_NAME.get(normalized_name) or _AUTO_PROPERTY_BY_NAME.get(normalized_name)
    if spec is None:
        raise WindowsCameraControlError(f"Unknown DirectShow camera control '{name}'")
    _source_filter, interfaces, comtypes_module = _open_interfaces(camera_index)
    try:
        interface = interfaces.get(spec.interface)
        if interface is None:
            raise WindowsCameraControlError(f"Camera {camera_index} does not expose '{name}'")
        state = _property_state(interface, spec)
        if normalized_name in _AUTO_PROPERTY_BY_NAME:
            if normalized_name == "auto_exposure":
                is_auto = (int(value) in {0, 3})
            else:
                is_auto = bool(int(value))
            flags = _FLAGS_AUTO if is_auto else _FLAGS_MANUAL
            next_value = state["value"]
        else:
            flags = _FLAGS_MANUAL if state["caps"] & _FLAGS_MANUAL else state["flags"]
            next_value = int(round(float(value)))
        interface.Set(spec.property_id, next_value, flags)
    except WindowsCameraControlError:
        raise
    except Exception as exc:
        raise WindowsCameraControlError(f"Unable to set camera control '{name}': {exc}") from exc
    finally:
        _close_interfaces(comtypes_module)


def apply_windows_camera_controls(
    camera_index: int,
    controls: dict[str, int | float | bool],
    *,
    exposure: float | None,
) -> None:
    if exposure is not None and not any(
        _ALIASES.get(str(name), str(name)) == "exposure" for name in controls
    ):
        try:
            write_windows_camera_control(camera_index, "exposure", exposure)
        except WindowsCameraControlError:
            pass
    ordered = sorted(controls.items(), key=lambda item: str(item[0]) in _AUTO_PROPERTY_BY_NAME)
    for name, value in ordered:
        normalized_name = _ALIASES.get(str(name), str(name))
        if normalized_name not in _PROPERTY_BY_NAME and normalized_name not in _AUTO_PROPERTY_BY_NAME:
            continue
        try:
            write_windows_camera_control(camera_index, normalized_name, value)
        except WindowsCameraControlError:
            continue
