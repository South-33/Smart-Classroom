from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Iterable

from pipeline.production.cameras.camera_selection import default_camera_indices
from pipeline.production.config import CameraConfig


@dataclass(frozen=True, slots=True)
class CameraDevice:
    index: int
    name: str
    profile_id: str
    role: str

    def payload(self) -> dict[str, str | int]:
        return {
            "index": self.index,
            "name": self.name,
            "profile_id": self.profile_id,
            "role": self.role,
        }


def discover_linux_cameras(
    camera_config: CameraConfig,
    *,
    sysfs_root: Path = Path("/sys/class/video4linux"),
) -> list[CameraDevice]:
    """Enumerate primary V4L2 capture nodes without opening every camera."""
    if not sys.platform.startswith("linux") and sysfs_root == Path("/sys/class/video4linux"):
        return []
    devices: list[CameraDevice] = []
    for node in sorted(
        sysfs_root.glob("video*"),
        key=lambda path: int(path.name.removeprefix("video") or 0),
    ):
        try:
            if int((node / "index").read_text(encoding="utf-8").strip()) != 0:
                continue
            index = int(node.name.removeprefix("video"))
            name = (node / "name").read_text(encoding="utf-8").strip()
        except (OSError, ValueError):
            continue
        profile_id = camera_config.resolved_profile_id(name)
        profile = camera_config.resolved_for_device(name).active_profile(name)
        role = profile.role or camera_config.camera_role
        devices.append(
            CameraDevice(
                index=index,
                name=name or f"Camera {index}",
                profile_id=profile_id,
                role=role,
            )
        )
    return devices


def select_two_cameras(
    devices: Iterable[CameraDevice],
    *,
    camera_a: int | None = None,
    camera_b: int | None = None,
) -> dict[str, CameraDevice]:
    available = list(devices)
    by_index = {device.index: device for device in available}
    selected = default_camera_indices(
        [
            {
                "index": device.index,
                "name": device.name,
                "profile_id": device.profile_id,
                "role": device.role,
            }
            for device in available
        ]
    )
    if camera_a is not None:
        selected["A"] = int(camera_a)
    if camera_b is not None:
        selected["B"] = int(camera_b)
    indices = {slot: selected.get(slot) for slot in ("A", "B")}
    if any(index is None for index in indices.values()):
        discovered = ", ".join(f"{item.index}:{item.name}" for item in available) or "none"
        raise RuntimeError(f"Two cameras are required; discovered {discovered}")
    if indices["A"] == indices["B"]:
        raise RuntimeError(f"Camera A and B resolve to the same device: {indices}")
    missing = [index for index in indices.values() if index not in by_index]
    if missing:
        raise RuntimeError(f"Requested camera device(s) were not discovered: {missing}")
    return {
        slot: by_index[int(index)]
        for slot, index in indices.items()
    }
