from __future__ import annotations

from jetson.services.room_automation import RoomAutomation, _validated_policy


class FakeController:
    def __init__(self) -> None:
        self.actions: list[dict] = []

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
    live_total: int = 0,
    live_known: tuple[str, ...] = (),
    ledger_total: int = 0,
    ledger_named: tuple[str, ...] = (),
):
    tracks = [
        {
            "track_id": index + 1,
            "is_known": index < len(live_known),
            "label": live_known[index] if index < len(live_known) else f"Unknown-{index}",
        }
        for index in range(live_total)
    ]
    return {
        "state": "running",
        "streams": {
            "A": {
                "camera": {"role": "inside_cam"},
                "frame_index": 10,
                "tracks": tracks,
            }
        },
        "passage": {
            "enabled": True,
            "shadow_only": False,
            "events": [],
            "occupancy": {
                "total": ledger_total,
                "named": list(ledger_named),
            },
        },
    }


def automation(tmp_path, controller, current, **policy):
    room = RoomAutomation(
        controller,
        status_reader=lambda: current["value"],
        config_path=tmp_path / "policy.json",
    )
    room.update_policy({"enabled": True, **policy})
    return room


def shutdown_actions() -> list[dict]:
    return [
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


def restore_actions() -> list[dict]:
    return [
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


def test_inactive_room_shuts_down_once_after_timeout(tmp_path) -> None:
    current = {"value": status()}
    controller = FakeController()
    room = automation(tmp_path, controller, current, empty_minutes=1)

    room.tick(now=0)
    room.tick(now=61)
    room.tick(now=120)

    assert controller.actions == shutdown_actions()
    assert room.snapshot()["has_saved_room_state"] is True


def test_zero_minute_quick_test_requires_three_continuous_seconds(tmp_path) -> None:
    current = {"value": status()}
    controller = FakeController()
    room = automation(tmp_path, controller, current, empty_minutes=0)

    room.tick(now=0)
    room.tick(now=2.9)
    assert controller.actions == []
    room.tick(now=3)

    assert controller.actions == shutdown_actions()


def test_camera_outage_pauses_instead_of_declaring_room_inactive(tmp_path) -> None:
    current = {"value": None}
    controller = FakeController()
    room = automation(tmp_path, controller, current, empty_minutes=0)

    room.tick(now=0)
    room.tick(now=600)

    assert controller.actions == []
    assert "paused" in room.snapshot()["state"]


def test_open_mode_restores_saved_setup_for_any_inside_presence(tmp_path) -> None:
    current = {"value": status()}
    controller = FakeController()
    room = automation(
        tmp_path,
        controller,
        current,
        empty_minutes=0,
        access_mode="open",
    )
    room.tick(now=0)
    room.tick(now=3)
    controller.actions.clear()

    current["value"] = status(live_total=1)
    room.tick(now=4)

    assert controller.actions == restore_actions()
    assert room.snapshot()["eligible"] is True


def test_arrival_can_be_configured_to_do_nothing(tmp_path) -> None:
    current = {"value": status()}
    controller = FakeController()
    room = automation(
        tmp_path,
        controller,
        current,
        empty_minutes=0,
        access_mode="open",
        arrival_action="nothing",
    )
    room.tick(now=0)
    room.tick(now=3)
    controller.actions.clear()

    current["value"] = status(live_total=1)
    room.tick(now=4)

    assert controller.actions == []
    assert room.snapshot()["eligible"] is True


def test_arrival_can_apply_a_fixed_setup(tmp_path) -> None:
    current = {"value": status()}
    controller = FakeController()
    room = automation(
        tmp_path,
        controller,
        current,
        empty_minutes=0,
        access_mode="open",
        arrival_action="preset",
        arrival_setup={
            "front_light": False,
            "back_light": True,
            "ac_power": True,
            "ac_temperature": 24,
            "ac_mode": "cool",
            "ac_fan": "high",
        },
    )
    room.tick(now=0)
    room.tick(now=3)
    controller.actions.clear()

    current["value"] = status(live_total=1)
    room.tick(now=4)

    assert controller.actions == [
        {"target": "light", "load": "front", "state": False},
        {"target": "light", "load": "back", "state": True},
        {
            "target": "ac",
            "power": True,
            "temperature": 24,
            "mode": "cool",
            "fan": "high",
        },
    ]
    assert room.snapshot()["last_action"] == "arrival setup applied"


def test_known_passage_roster_keeps_room_active_after_tracks_go_offscreen(tmp_path) -> None:
    current = {
        "value": status(
            live_total=1,
            live_known=("Alice",),
            ledger_total=1,
            ledger_named=("Alice",),
        )
    }
    controller = FakeController()
    room = automation(
        tmp_path,
        controller,
        current,
        empty_minutes=0,
        access_mode="open",
    )
    room.tick(now=0)

    current["value"] = status(ledger_total=1, ledger_named=("Alice",))
    room.tick(now=100)

    assert controller.actions == []
    assert room.snapshot()["state"] == "access active"
    assert room.snapshot()["inside"] == {"total": 1, "named": ["Alice"], "anonymous": 0}


def test_stale_anonymous_ledger_does_not_keep_room_active(tmp_path) -> None:
    current = {"value": status(ledger_total=1)}
    controller = FakeController()
    room = automation(
        tmp_path,
        controller,
        current,
        empty_minutes=0,
        access_mode="open",
    )

    room.tick(now=0)
    room.tick(now=3)

    assert controller.actions == shutdown_actions()
    assert room.snapshot()["inside"] == {"total": 0, "named": [], "anonymous": 0}


def test_recognized_only_ignores_unknowns_and_survives_known_track_loss(tmp_path) -> None:
    current = {"value": status(live_total=1)}
    controller = FakeController()
    room = automation(
        tmp_path,
        controller,
        current,
        empty_minutes=0,
        access_mode="recognized_only",
    )
    room.tick(now=0)
    room.tick(now=3)
    assert controller.actions == shutdown_actions()
    controller.actions.clear()

    current["value"] = status(
        live_total=2,
        live_known=("Alice",),
        ledger_total=2,
        ledger_named=("Alice",),
    )
    room.tick(now=4)
    assert controller.actions == restore_actions()
    controller.actions.clear()

    # Alice is no longer a current camera label, but her durable ledger entry
    # keeps strict recognized access active until exit/outside evidence clears it.
    current["value"] = status(live_total=1, ledger_total=2, ledger_named=("Alice",))
    room.tick(now=100)
    assert controller.actions == []
    assert room.snapshot()["eligible"] is True

    # Once Alice is cleared, an unknown person alone does not keep power active.
    current["value"] = status(live_total=1, ledger_total=1)
    room.tick(now=101)
    room.tick(now=104)
    assert controller.actions == shutdown_actions()


def test_hosted_guests_remain_allowed_until_the_occupied_session_ends(tmp_path) -> None:
    current = {"value": status(live_total=1, ledger_total=1)}
    controller = FakeController()
    room = automation(
        tmp_path,
        controller,
        current,
        empty_minutes=0,
        access_mode="hosted_guests",
    )
    room.tick(now=0)
    room.tick(now=3)
    assert controller.actions == shutdown_actions()
    controller.actions.clear()

    # A recognized host starts the session and restores the saved room setup.
    current["value"] = status(
        live_total=2,
        live_known=("Alice",),
        ledger_total=2,
        ledger_named=("Alice",),
    )
    room.tick(now=4)
    assert controller.actions == restore_actions()
    controller.actions.clear()

    # Alice leaves, but her guest remains entitled for this occupied session.
    current["value"] = status(live_total=1, ledger_total=1)
    room.tick(now=20)
    assert controller.actions == []
    assert room.snapshot()["hosted_session_active"] is True
    assert room.snapshot()["eligible"] is True

    # The guest leaves: the session ends and normal shutdown applies.
    current["value"] = status()
    room.tick(now=21)
    room.tick(now=24)
    assert controller.actions == shutdown_actions()
    controller.actions.clear()

    # A later unknown entrant does not inherit the previous hosted session.
    current["value"] = status(live_total=1, ledger_total=1)
    room.tick(now=25)
    assert controller.actions == []
    assert room.snapshot()["eligible"] is False


def test_hosted_guest_session_survives_remote_service_restart(tmp_path) -> None:
    current = {
        "value": status(
            live_total=2,
            live_known=("Alice",),
            ledger_total=2,
            ledger_named=("Alice",),
        )
    }
    controller = FakeController()
    room = automation(
        tmp_path,
        controller,
        current,
        empty_minutes=0,
        access_mode="hosted_guests",
    )
    room.tick(now=0)
    current["value"] = status(live_total=1, ledger_total=1)
    room.tick(now=1)
    assert room.snapshot()["hosted_session_active"] is True

    restarted = RoomAutomation(
        controller,
        status_reader=lambda: current["value"],
        config_path=tmp_path / "policy.json",
    )
    restarted.tick(now=2)

    assert restarted.snapshot()["hosted_session_active"] is True
    assert restarted.snapshot()["eligible"] is True
    assert controller.actions == []


def test_old_arrival_policies_migrate_to_access_modes() -> None:
    assert _validated_policy({"arrival_trigger": "presence"}).access_mode == "open"
    assert _validated_policy({"arrival_trigger": "entry"}).access_mode == "open"
    assert (
        _validated_policy({"arrival_trigger": "known"}).access_mode
        == "recognized_only"
    )
    assert _validated_policy({}).arrival_action == "restore"
