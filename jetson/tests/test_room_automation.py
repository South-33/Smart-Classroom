from __future__ import annotations

from jetson.services.room_automation import RoomAutomation


class FakeController:
    def __init__(self) -> None:
        self.actions = []

    def control(self, payload):
        self.actions.append(payload)
        return {"accepted": True}

    def status(self):
        return {
            "lights": {"front": True, "back": False},
            "ac": {
                "power": True,
                "temperature": 22,
                "mode": "cool",
                "fan": "medium",
            },
        }


def status(
    *,
    occupied: bool,
    known_inside: bool = False,
    event_id: str = "",
    direction: str = "entry",
    identity_label: str = "",
):
    track = {
        "track_id": 1,
        "is_known": known_inside,
        "label": "Alice" if known_inside else "Unknown",
    }
    return {
        "state": "running",
        "streams": {
            "A": {
                "camera": {"role": "inside_cam"},
                "frame_index": 10,
                "tracks": ([track] if occupied else []),
            }
        },
        "passage": {
            "last_event": (
                {
                    "event_id": event_id,
                    "direction": direction,
                    "identity_label": identity_label or None,
                }
                if event_id
                else None
            )
        },
    }


def test_empty_room_shutdown_runs_once_after_configured_timeout(tmp_path) -> None:
    current = status(occupied=False)
    controller = FakeController()
    automation = RoomAutomation(
        controller,
        status_reader=lambda: current,
        config_path=tmp_path / "policy.json",
    )
    automation.update_policy({"enabled": True, "empty_minutes": 1})

    automation.tick(now=0)
    automation.tick(now=61)
    automation.tick(now=120)

    assert controller.actions == [
        {"target": "light", "load": "front", "state": False},
        {"target": "light", "load": "back", "state": False},
        {
            "target": "ac",
            "power": False,
            "temperature": 22,
            "mode": "cool",
            "fan": "medium",
        },
    ]


def test_zero_minute_timeout_keeps_three_second_detection_debounce(tmp_path) -> None:
    current = status(occupied=False)
    controller = FakeController()
    automation = RoomAutomation(
        controller,
        status_reader=lambda: current,
        config_path=tmp_path / "policy.json",
    )
    automation.update_policy({"enabled": True, "empty_minutes": 0})

    automation.tick(now=0)
    automation.tick(now=2.9)
    assert controller.actions == []
    automation.tick(now=3)

    assert controller.actions == [
        {"target": "light", "load": "front", "state": False},
        {"target": "light", "load": "back", "state": False},
        {
            "target": "ac",
            "power": False,
            "temperature": 22,
            "mode": "cool",
            "fan": "medium",
        },
    ]


def test_presence_arrival_can_turn_on_lights_and_ac(tmp_path) -> None:
    current = status(occupied=False)
    controller = FakeController()
    automation = RoomAutomation(
        controller,
        status_reader=lambda: current,
        config_path=tmp_path / "policy.json",
    )
    automation.update_policy(
        {
            "enabled": True,
            "arrival_trigger": "presence",
            "arrival_action": "lights_ac",
        }
    )
    automation.tick(now=0)
    automation.tick(now=11)
    current = status(occupied=True)
    automation.tick(now=12)

    assert controller.actions == [
        {"target": "light", "load": "front", "state": True},
        {"target": "light", "load": "back", "state": True},
        {"target": "ac", "power": True},
    ]


def test_camera_outage_pauses_instead_of_declaring_room_empty(tmp_path) -> None:
    controller = FakeController()
    automation = RoomAutomation(
        controller,
        status_reader=lambda: None,
        config_path=tmp_path / "policy.json",
    )
    automation.update_policy({"enabled": True, "empty_minutes": 1})

    automation.tick(now=0)
    automation.tick(now=600)

    assert controller.actions == []
    assert "paused" in automation.snapshot()["state"]


def test_confirmed_entry_triggers_before_inside_presence_arrives(tmp_path) -> None:
    current = status(occupied=False)
    controller = FakeController()
    automation = RoomAutomation(
        controller,
        status_reader=lambda: current,
        config_path=tmp_path / "policy.json",
    )
    automation.update_policy(
        {"enabled": True, "arrival_trigger": "entry", "arrival_action": "lights"}
    )
    automation.tick(now=0)
    current = status(occupied=False, event_id="entry-1")
    automation.tick(now=1)

    assert controller.actions == [
        {"target": "light", "load": "front", "state": True},
        {"target": "light", "load": "back", "state": True},
    ]


def test_known_trigger_accepts_inside_recognition_or_identified_entry(tmp_path) -> None:
    current = status(occupied=True, known_inside=False)
    controller = FakeController()
    automation = RoomAutomation(
        controller,
        status_reader=lambda: current,
        config_path=tmp_path / "policy.json",
    )
    automation.update_policy(
        {"enabled": True, "arrival_trigger": "known", "arrival_action": "lights"}
    )
    automation.tick(now=0)
    current = status(occupied=True, known_inside=True)
    automation.tick(now=1)
    assert len(controller.actions) == 2

    controller.actions.clear()
    current = status(occupied=False, event_id="entry-2")
    automation.tick(now=20)
    assert controller.actions == []
    current = status(
        occupied=False,
        event_id="entry-2",
        identity_label="Alice",
    )
    automation.tick(now=20.5)
    assert controller.actions == [
        {"target": "light", "load": "front", "state": True},
        {"target": "light", "load": "back", "state": True},
    ]


def test_restore_arrival_replays_exact_setup_saved_before_shutdown(tmp_path) -> None:
    current = status(occupied=False)
    controller = FakeController()
    automation = RoomAutomation(
        controller,
        status_reader=lambda: current,
        config_path=tmp_path / "policy.json",
    )
    automation.update_policy(
        {
            "enabled": True,
            "empty_minutes": 1,
            "arrival_trigger": "presence",
            "arrival_action": "restore",
        }
    )
    automation.tick(now=0)
    automation.tick(now=61)
    assert automation.snapshot()["has_saved_room_state"] is True
    controller.actions.clear()

    automation = RoomAutomation(
        controller,
        status_reader=lambda: current,
        config_path=tmp_path / "policy.json",
    )
    assert automation.snapshot()["has_saved_room_state"] is True
    automation.tick(now=70)
    automation.tick(now=81)
    current = status(occupied=True)
    automation.tick(now=82)

    assert controller.actions == [
        {"target": "light", "load": "front", "state": True},
        {"target": "light", "load": "back", "state": False},
        {
            "target": "ac",
            "power": True,
            "temperature": 22,
            "mode": "cool",
            "fan": "medium",
        },
    ]
    assert automation.snapshot()["last_action"] == "last room setup restored"
