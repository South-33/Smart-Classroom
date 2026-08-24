from __future__ import annotations

from jetson.services.room_automation import RoomAutomation, _validated_policy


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
    event_status: str = "confirmed",
    ledger_total: int = 0,
    ledger_named: tuple[str, ...] = (),
    later_events: tuple[dict, ...] = (),
):
    track = {
        "track_id": 1,
        "is_known": known_inside,
        "label": "Alice" if known_inside else "Unknown",
    }
    events = []
    if event_id:
        events.append(
            {
                "event_id": event_id,
                "direction": direction,
                "status": event_status,
                "identity_label": identity_label or None,
            }
        )
    events.extend(later_events)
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
            "enabled": True,
            "shadow_only": False,
            "events": events,
            "occupancy": {
                "total": ledger_total,
                "named": list(ledger_named),
            },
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


def test_passage_ledger_keeps_room_occupied_after_tracks_go_offscreen(tmp_path) -> None:
    current = status(occupied=True, ledger_total=1)
    controller = FakeController()
    automation = RoomAutomation(
        controller,
        status_reader=lambda: current,
        config_path=tmp_path / "policy.json",
    )
    automation.update_policy({"enabled": True, "empty_minutes": 0})
    automation.tick(now=0)

    current = status(occupied=False, ledger_total=1)
    automation.tick(now=100)

    assert controller.actions == []
    assert automation.snapshot()["state"] == "occupied"


def test_named_ledger_occupant_triggers_known_arrival_without_live_label(tmp_path) -> None:
    current = status(occupied=False)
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

    current = status(
        occupied=False,
        event_id="entry-1",
        identity_label="Alice",
        ledger_total=1,
        ledger_named=("Alice",),
    )
    automation.tick(now=1)

    assert controller.actions == [
        {"target": "light", "load": "front", "state": True},
        {"target": "light", "load": "back", "state": True},
    ]
    controller.actions.clear()
    current = status(
        occupied=False,
        ledger_total=1,
        ledger_named=("Alice",),
    )
    automation.tick(now=100)
    assert controller.actions == []
    assert automation.snapshot()["state"] == "occupied"


def test_anyone_rule_accepts_confirmed_entry_even_if_newer_event_expired(tmp_path) -> None:
    current = status(occupied=False)
    controller = FakeController()
    automation = RoomAutomation(
        controller,
        status_reader=lambda: current,
        config_path=tmp_path / "policy.json",
    )
    automation.update_policy(
        {"enabled": True, "arrival_trigger": "presence", "arrival_action": "lights"}
    )
    automation.tick(now=0)

    current = status(
        occupied=False,
        event_id="entry-confirmed",
        ledger_total=1,
        later_events=(
            {
                "event_id": "entry-expired",
                "direction": "entry",
                "status": "expired",
                "identity_label": None,
            },
        ),
    )
    automation.tick(now=1)

    assert controller.actions == [
        {"target": "light", "load": "front", "state": True},
        {"target": "light", "load": "back", "state": True},
    ]


def test_expired_entry_does_not_trigger_arrival(tmp_path) -> None:
    current = status(occupied=False)
    controller = FakeController()
    automation = RoomAutomation(
        controller,
        status_reader=lambda: current,
        config_path=tmp_path / "policy.json",
    )
    automation.update_policy(
        {"enabled": True, "arrival_trigger": "presence", "arrival_action": "lights"}
    )
    automation.tick(now=0)
    current = status(
        occupied=False,
        event_id="entry-expired",
        event_status="expired",
    )
    automation.tick(now=1)
    assert controller.actions == []


def test_legacy_entry_only_policy_migrates_to_combined_anyone_rule() -> None:
    assert _validated_policy({"arrival_trigger": "entry"}).arrival_trigger == "presence"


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
