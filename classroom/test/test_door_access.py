from __future__ import annotations

import json

import pytest

from classroom.door import (
    DoorAccess,
    JetsonGpioDoorActuator,
    LogicalDoorActuator,
    _validated_policy,
)


def pose(eye_distance: float = 20.0):
    points = [[0.0, 0.0, 0.0] for _ in range(17)]
    points[1] = [50.0, 20.0, 0.9]
    points[2] = [50.0 + eye_distance, 20.0, 0.9]
    return points


def track(
    *,
    label: str | None = None,
    eye_distance: float = 20.0,
    box_height: float = 200.0,
    eyes_visible: bool = True,
):
    keypoints = pose(eye_distance)
    if not eyes_visible:
        keypoints[1][2] = 0.1
        keypoints[2][2] = 0.1
    return {
        "bbox": [10.0, 10.0, 110.0, 10.0 + box_height],
        "pose_keypoints": keypoints,
        "is_known": label is not None,
        "decision_status": "accepted" if label else "unknown",
        "decision_label": label,
    }


def status(*, inside=(), outside=(), identities=(), presence_available=True):
    return {
        "state": "running",
        "presence": {
            "available": presence_available,
            "source": "inside_tracks",
            "total": len(inside) if presence_available else 0,
            "named": [],
            "anonymous": len(inside) if presence_available else 0,
        },
        "streams": {
            "A": {"camera": {"role": "inside_cam"}, "tracks": list(inside)},
            "B": {"camera": {"role": "outside_cam"}, "tracks": list(outside)},
        },
        "enrollment": {"identity_states": list(identities)},
    }


def identity(label: str, role: str, *, enabled: bool = True):
    return {"label": label, "role": role, "enabled": enabled}


def identity_roles(label: str, roles: list[str], *, enabled: bool = True):
    return {"label": label, "roles": roles, "enabled": enabled}


def controller(tmp_path, current, **policy):
    actuator = LogicalDoorActuator()
    door = DoorAccess(
        actuator,
        status_reader=lambda: current["value"],
        config_path=tmp_path / "door.json",
    )
    door.update_policy({"enabled": True, "allowed_roles": ["student"], **policy})
    return door, actuator


def test_current_inside_presence_unlocks_without_identity(tmp_path) -> None:
    current = {"value": status(inside=[track()])}
    door, actuator = controller(tmp_path, current)

    door.tick(now=0)

    assert actuator.unlocked is True
    assert door.snapshot(now=0)["reason"] == "inside presence"


def test_inside_pose_does_not_replace_unavailable_presence(tmp_path) -> None:
    current = {"value": status(inside=[track()], presence_available=False)}
    door, actuator = controller(tmp_path, current)

    door.tick(now=0)

    assert actuator.unlocked is False


def test_allowed_outside_identity_must_be_frontmost(tmp_path) -> None:
    current = {
        "value": status(
            outside=[track(label="Alice", eye_distance=20), track(eye_distance=30)],
            identities=[identity("Alice", "student")],
        )
    }
    door, actuator = controller(tmp_path, current)

    door.tick(now=0)
    assert actuator.unlocked is False

    current["value"] = status(
        outside=[track(label="Alice", eye_distance=35), track(eye_distance=20)],
        identities=[identity("Alice", "student")],
    )
    door.tick(now=1)

    assert actuator.unlocked is True
    assert door.snapshot(now=1)["reason"] == "authorized student outside"


def test_comparison_falls_back_to_box_height_for_everyone(tmp_path) -> None:
    current = {
        "value": status(
            outside=[
                track(label="Alice", box_height=250, eyes_visible=False),
                track(box_height=200),
            ],
            identities=[identity("Alice", "student")],
        )
    }
    door, actuator = controller(tmp_path, current)

    door.tick(now=0)

    assert actuator.unlocked is True


def test_disabled_or_disallowed_identity_cannot_unlock(tmp_path) -> None:
    current = {
        "value": status(
            outside=[track(label="Alice")],
            identities=[identity("Alice", "teacher")],
        )
    }
    door, actuator = controller(tmp_path, current)

    door.tick(now=0)
    assert actuator.unlocked is False

    current["value"] = status(
        outside=[track(label="Alice")],
        identities=[identity("Alice", "student", enabled=False)],
    )
    door.tick(now=1)
    assert actuator.unlocked is False


def test_multi_role_identity_matches_any_allowed_role(tmp_path) -> None:
    current = {
        "value": status(
            outside=[track(label="Alice")],
            identities=[identity_roles("Alice", ["student", "admin"])],
        )
    }
    door, actuator = controller(tmp_path, current, allowed_roles=["admin"])

    door.tick(now=0)

    assert actuator.unlocked is True
    assert door.snapshot(now=0)["reason"] == "authorized admin outside"


def test_relock_timer_refreshes_and_expires(tmp_path) -> None:
    current = {"value": status(inside=[track()])}
    door, actuator = controller(tmp_path, current, relock_seconds=30)

    door.tick(now=0)
    door.tick(now=20)
    current["value"] = status()
    door.tick(now=49)
    assert actuator.unlocked is True
    assert door.snapshot(now=49)["relock_seconds_remaining"] == 1

    door.tick(now=50)
    assert actuator.unlocked is False


def test_stale_status_does_not_extend_unlock(tmp_path) -> None:
    current = {"value": status(inside=[track()])}
    door, actuator = controller(tmp_path, current, relock_seconds=10)
    door.tick(now=0)

    current["value"] = None
    door.tick(now=10)

    assert actuator.unlocked is False
    assert door.snapshot(now=10)["reason"] == "camera unavailable"


def test_policy_is_validated_and_persisted(tmp_path) -> None:
    current = {"value": status()}
    controller(
        tmp_path,
        current,
        allowed_roles=["teacher", "admin", "teacher"],
        relock_seconds=100,
    )

    saved = json.loads((tmp_path / "door.json").read_text(encoding="utf-8"))
    assert saved["allowed_roles"] == ["teacher", "admin"]
    assert saved["relock_seconds"] == 100

    with pytest.raises(ValueError, match="guest"):
        _validated_policy({"allowed_roles": ["guest"]})


def test_manual_lock_and_unlock_hold_when_auto_off_and_relock_when_auto_on(tmp_path) -> None:
    current = {"value": status()}
    door, actuator = controller(tmp_path, current, enabled=False)

    snap = door.set_manual_state(True, now=0)
    assert actuator.unlocked is True
    assert snap["unlocked"] is True
    assert snap["reason"] == "manual unlock"

    door.tick(now=10)
    assert actuator.unlocked is True

    snap = door.set_manual_state(False, now=11)
    assert actuator.unlocked is False
    assert snap["reason"] == "manual lock"

    door.update_policy({"enabled": True, "allowed_roles": ["student"], "relock_seconds": 1})
    snap = door.set_manual_state(True, now=20)
    assert actuator.unlocked is True
    assert snap["relock_seconds_remaining"] == 1

    door.tick(now=21)
    assert actuator.unlocked is False


def test_auto_enabled_with_no_roles_stays_unlocked_for_everyone(tmp_path) -> None:
    current = {"value": status()}
    door, actuator = controller(tmp_path, current, enabled=True, allowed_roles=[])

    assert actuator.unlocked is True
    assert door.snapshot(now=0)["reason"] == "open for everyone"

    door.tick(now=60)
    assert actuator.unlocked is True
    assert door.snapshot(now=60)["reason"] == "open for everyone"


def test_jetson_gpio_actuator_drives_board_pin_and_cleans_up() -> None:
    class FakeGpio:
        BOARD = 10
        OUT = 0
        HIGH = 1
        LOW = 0

        def __init__(self) -> None:
            self.calls: list[tuple] = []

        def setwarnings(self, flag: bool) -> None:
            self.calls.append(("setwarnings", flag))

        def setmode(self, mode: int) -> None:
            self.calls.append(("setmode", mode))

        def setup(self, pin: int, direction: int, *, initial: int) -> None:
            self.calls.append(("setup", pin, direction, initial))

        def output(self, pin: int, level: int) -> None:
            self.calls.append(("output", pin, level))

        def cleanup(self, pin: int) -> None:
            self.calls.append(("cleanup", pin))

    gpio = FakeGpio()
    actuator = JetsonGpioDoorActuator(pin=7, active_high=True, gpio_module=gpio)
    actuator.set_unlocked(True)
    actuator.set_unlocked(False)
    actuator.close()

    assert actuator.configured is True
    assert ("setup", 7, FakeGpio.OUT, FakeGpio.LOW) in gpio.calls
    assert ("output", 7, FakeGpio.HIGH) in gpio.calls
    assert gpio.calls[-2:] == [("output", 7, FakeGpio.LOW), ("cleanup", 7)]
