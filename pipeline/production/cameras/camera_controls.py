from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


_CONTROL_RE = re.compile(
    r"^\s*([A-Za-z0-9_]+)\s+0x[0-9A-Fa-f]+\s+\(([^)]+)\)\s*:\s*(.*)$"
)
_MENU_RE = re.compile(r"^\s*(\d+)\s*:\s*(.+?)\s*$")
_ATTRIBUTE_RE = re.compile(r"\b(min|max|step|default|value)=(-?\d+(?:\.\d+)?)")
_CONTROL_VALUE_RE = re.compile(r"^\s*[A-Za-z0-9_]+\s*:\s*(-?\d+(?:\.\d+)?)")


class CameraControlError(RuntimeError):
    pass


ARDUCAM_B0497_NAME = "arducam b0497"
USB_SUPERSPEED_MIN_MBPS = 5_000


def linux_camera_usb_speed_mbps(
    camera_index: int,
    *,
    sysfs_root: Path = Path("/sys/class/video4linux"),
) -> int | None:
    if not sys.platform.startswith("linux"):
        return None
    device_path = sysfs_root / f"video{int(camera_index)}" / "device"
    try:
        resolved = device_path.resolve(strict=True)
    except OSError:
        return None
    for candidate in (resolved, *resolved.parents):
        try:
            return int(round(float((candidate / "speed").read_text(encoding="utf-8").strip())))
        except (OSError, ValueError):
            continue
    return None


def require_arducam_superspeed(
    camera_index: int,
    *,
    sysfs_root: Path = Path("/sys/class/video4linux"),
) -> None:
    if not sys.platform.startswith("linux"):
        return
    name_path = sysfs_root / f"video{int(camera_index)}" / "name"
    try:
        camera_name = name_path.read_text(encoding="utf-8").strip()
    except OSError:
        return
    if ARDUCAM_B0497_NAME not in camera_name.casefold():
        return
    speed_mbps = linux_camera_usb_speed_mbps(camera_index, sysfs_root=sysfs_root)
    if speed_mbps is not None and speed_mbps >= USB_SUPERSPEED_MIN_MBPS:
        return
    negotiated = "unknown" if speed_mbps is None else f"{speed_mbps} Mb/s"
    raise CameraControlError(
        f"{camera_name} must use a SuperSpeed USB port (5000 Mb/s or faster); "
        f"the current link is {negotiated}. Move the Arducam to the Jetson's "
        "SuperSpeed port and reconnect it before starting SmartCampus."
    )


def parse_v4l2_controls(output: str) -> list[dict[str, Any]]:
    controls: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for line in output.splitlines():
        match = _CONTROL_RE.match(line)
        if match:
            name, control_type, details = match.groups()
            attrs = {key: _number(value) for key, value in _ATTRIBUTE_RE.findall(details)}
            flags_match = re.search(r"\bflags=([^\s]+(?:,\s*[^\s]+)*)", details)
            flags = [] if flags_match is None else [part.strip() for part in flags_match.group(1).split(",")]
            current = {
                "name": name,
                "label": name.replace("_", " ").title(),
                "type": control_type.strip().lower(),
                "minimum": attrs.get("min"),
                "maximum": attrs.get("max"),
                "step": attrs.get("step", 1),
                "default": attrs.get("default"),
                "value": attrs.get("value"),
                "options": [],
                "flags": flags,
                "inactive": "inactive" in flags,
                "read_only": "read-only" in flags,
                "source": "driver",
            }
            controls.append(current)
            continue
        menu_match = _MENU_RE.match(line)
        if current is not None and current["type"] in {"menu", "integer_menu"} and menu_match:
            current["options"].append({"value": int(menu_match.group(1)), "label": menu_match.group(2)})
    return controls


def resolve_v4l2_device_node(camera_index: int) -> str:
    if not sys.platform.startswith("linux"):
        return f"/dev/video{int(camera_index)}"
    sysfs_root = Path("/sys/class/video4linux")
    primary_nodes: list[str] = []
    for path in sorted(sysfs_root.glob("video*"), key=lambda p: int(p.name.replace("video", "") or 0)):
        index_file = path / "index"
        try:
            if index_file.exists() and int(index_file.read_text(encoding="utf-8").strip()) == 0:
                primary_nodes.append(f"/dev/{path.name}")
        except (OSError, ValueError):
            continue
    if 0 <= camera_index < len(primary_nodes):
        return primary_nodes[camera_index]
    return f"/dev/video{int(camera_index)}"


def list_camera_controls(camera_index: int) -> list[dict[str, Any]]:
    if sys.platform == "win32":
        from pipeline.production.cameras.windows_camera_controls import list_windows_camera_controls

        return list_windows_camera_controls(camera_index)
    if not sys.platform.startswith("linux"):
        return []
    executable = shutil.which("v4l2-ctl")
    if executable is None:
        raise CameraControlError("v4l2-ctl is not installed")
    device_path = resolve_v4l2_device_node(camera_index)
    result = subprocess.run(
        [executable, "-d", device_path, "--list-ctrls-menus"],
        check=False,
        capture_output=True,
        text=True,
        timeout=3.0,
    )
    if result.returncode != 0:
        raise CameraControlError(result.stderr.strip() or f"Unable to query camera {camera_index} controls")
    return parse_v4l2_controls(result.stdout)


def read_camera_control(camera_index: int, name: str) -> int | float:
    """Read one known V4L2 control without enumerating the full control surface."""
    if sys.platform == "win32":
        from pipeline.production.cameras.windows_camera_controls import read_windows_camera_control

        return read_windows_camera_control(camera_index, name)
    executable = shutil.which("v4l2-ctl")
    if executable is None:
        raise CameraControlError("v4l2-ctl is not installed")
    device_path = resolve_v4l2_device_node(camera_index)
    result = subprocess.run(
        [executable, "-d", device_path, "--get-ctrl", str(name)],
        check=False,
        capture_output=True,
        text=True,
        timeout=3.0,
    )
    if result.returncode != 0:
        raise CameraControlError(result.stderr.strip() or f"Unable to read camera control '{name}'")
    match = _CONTROL_VALUE_RE.match(result.stdout)
    if match is None:
        raise CameraControlError(f"Unable to parse camera control '{name}': {result.stdout.strip()}")
    return _number(match.group(1))


def camera_control_bounds(camera_index: int, name: str) -> tuple[int, int] | None:
    control = next(
        (item for item in list_camera_controls(camera_index) if item["name"] == str(name)),
        None,
    )
    if control is None or control.get("minimum") is None or control.get("maximum") is None:
        return None
    minimum = int(control["minimum"])
    maximum = int(control["maximum"])
    return (minimum, maximum) if minimum <= maximum else None


def set_camera_control(camera_index: int, name: str, value: int | float | bool) -> None:
    controls = {item["name"]: item for item in list_camera_controls(camera_index)}
    control = controls.get(str(name))
    if control is None:
        raise CameraControlError(f"Camera {camera_index} does not expose control '{name}'")
    if control["read_only"]:
        raise CameraControlError(f"Camera control '{name}' is read-only")
    normalized = _normalize_value(control, value)
    write_camera_control(camera_index, name, normalized)


def write_camera_control(camera_index: int, name: str, value: int | float | bool | str) -> None:
    """Write a known control without repeating device discovery.

    Callers that accept operator input must use set_camera_control(). Runtime
    controllers use this path only after their bounds came from trusted config.
    """
    if sys.platform == "win32":
        from pipeline.production.cameras.windows_camera_controls import write_windows_camera_control

        write_windows_camera_control(camera_index, name, value)
        return
    executable = shutil.which("v4l2-ctl")
    if executable is None:
        raise CameraControlError("v4l2-ctl is not installed")
    device_path = resolve_v4l2_device_node(camera_index)
    ctrl_args = (
        f"auto_exposure=1,exposure_time_absolute={value}"
        if name == "exposure_time_absolute"
        else f"{name}={value}"
    )
    result = subprocess.run(
        [executable, "-d", device_path, "--set-ctrl", ctrl_args],
        check=False,
        capture_output=True,
        text=True,
        timeout=3.0,
    )
    if result.returncode != 0:
        raise CameraControlError(result.stderr.strip() or f"Unable to set camera control '{name}'")


def _normalize_value(control: dict[str, Any], value: int | float | bool) -> str:
    if control["type"] == "bool":
        return "1" if bool(value) else "0"
    number = int(round(float(value)))
    minimum = control.get("minimum")
    maximum = control.get("maximum")
    if minimum is not None and number < int(minimum):
        raise CameraControlError(f"{control['name']} must be >= {int(minimum)}")
    if maximum is not None and number > int(maximum):
        raise CameraControlError(f"{control['name']} must be <= {int(maximum)}")
    options = {int(item["value"]) for item in control.get("options") or []}
    if options and number not in options:
        raise CameraControlError(f"{control['name']} does not support value {number}")
    return str(number)


def _number(value: str) -> int | float:
    number = float(value)
    return int(number) if number.is_integer() else number
