from __future__ import annotations

import json

from classroom.automation import RoomAutomation, _validated_policy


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

    def light_status(self):
        state = self.status()
        return {"online": True, "lights": dict(state["lights"])}


def status(
    *,
    live_total: int = 0,
    live_known: tuple[str, ...] = (),
    detector_usable: bool = True,
):
    tracks = [
        {
            "track_id": index + 1,
            "is_known": index < len(live_known),
            "label": live_known[index] if index < len(live_known) else f"Unknown-{index}",
        }
        for index in range(live_total)
    ]
    presence = {
        "available": bool(detector_usable),
        "source": "inside_tracks",
        "total": live_total if detector_usable else 0,
        "named": list(live_known) if detector_usable else [],
        "anonymous": max(0, live_total - len(live_known)) if detector_usable else 0,
    }
    return {
        "state": "running",
        "presence": presence,
        "streams": {
            "A": {
                "camera": {"role": "inside_cam"},
                "frame_index": 10,
                "tracks": tracks,
                "detector_signal": {"enabled": True, "usable": detector_usable},
            }
        },
    }


def test_room_automation_pauses_for_every_unavailable_presence_source(tmp_path) -> None:
    missing_projection = status(live_total=1, live_known=("Alice",))
    missing_projection.pop("presence")
    cases = {
        "missing_projection": missing_projection,
        "dark_inside_camera": status(detector_usable=False),
        "camera_outage": None,
    }

    for name, unavailable_status in cases.items():
        case_root = tmp_path / name
        current = {"value": unavailable_status}
        controller = FakeController()
        room = automation(case_root, controller, current, empty_minutes=0)

        room.tick(now=0)
        room.tick(now=600)

        snapshot = room.snapshot()
        assert controller.actions == [], name
        assert snapshot["inside"] is None, name
        assert snapshot["state"] == "presence unavailable - automation paused", name


def automation(tmp_path, controller, current, **policy):
    if "empty_minutes" in policy and "ac_empty_minutes" not in policy:
        policy["ac_empty_minutes"] = policy["empty_minutes"]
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
        {"target": "ac", "power": False},
    ]


def restore_actions() -> list[dict]:
    return [
        {"target": "light", "load": "front", "state": True},
        {"target": "light", "load": "back", "state": False},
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
    assert room.snapshot()["state"] == "access inactive — room switched off"


def test_lights_and_ac_use_separate_empty_room_deadlines(tmp_path) -> None:
    current = {"value": status()}
    controller = FakeController()
    room = automation(
        tmp_path,
        controller,
        current,
        empty_minutes=5,
        ac_empty_minutes=15,
    )

    room.tick(now=0)
    room.tick(now=301)

    assert controller.actions == shutdown_actions()[:2]
    assert room.snapshot()["state"] == "access inactive — lights off, AC countdown"

    room.tick(now=901)

    assert controller.actions == shutdown_actions()
    assert room.snapshot()["state"] == "access inactive — room switched off"


def test_return_after_lights_off_cancels_ac_shutdown_and_restores_lights(tmp_path) -> None:
    current = {"value": status()}
    controller = FakeController()
    room = automation(
        tmp_path,
        controller,
        current,
        empty_minutes=5,
        ac_empty_minutes=15,
        access_mode="open",
    )

    room.tick(now=0)
    room.tick(now=301)
    controller.actions.clear()

    current["value"] = status(live_total=1)
    room.tick(now=302)
    room.tick(now=901)

    assert controller.actions == restore_actions()
    assert room.snapshot()["state"] == "access active"


def test_zero_minute_quick_test_requires_three_continuous_seconds(tmp_path) -> None:
    current = {"value": status()}
    controller = FakeController()
    room = automation(tmp_path, controller, current, empty_minutes=0)

    room.tick(now=0)
    room.tick(now=2.9)
    assert controller.actions == []
    room.tick(now=3)

    assert controller.actions == shutdown_actions()


def test_open_mode_applies_each_arrival_action_without_changing_eligibility(tmp_path) -> None:
    preset = {
        "front_light": False,
        "back_light": True,
        "ac_power": True,
        "ac_temperature": 24,
        "ac_mode": "cool",
        "ac_fan": "high",
    }
    cases = {
        "restore": ({}, restore_actions()),
        "nothing": ({"arrival_action": "nothing"}, []),
        "preset": (
            {"arrival_action": "preset", "arrival_setup": preset},
            [
                {"target": "light", "load": "front", "state": False},
                {"target": "light", "load": "back", "state": True},
                {
                    "target": "ac",
                    "power": True,
                    "temperature": 24,
                    "mode": "cool",
                    "fan": "high",
                },
            ],
        ),
    }

    for name, (policy, expected_actions) in cases.items():
        current = {"value": status()}
        controller = FakeController()
        room = automation(
            tmp_path / name,
            controller,
            current,
            empty_minutes=0,
            access_mode="open",
            **policy,
        )
        room.tick(now=0)
        room.tick(now=3)
        controller.actions.clear()

        current["value"] = status(live_total=1)
        room.tick(now=4)

        assert controller.actions == expected_actions, name
        assert room.snapshot()["eligible"] is True, name


def test_live_known_presence_cannot_keep_a_physically_empty_room_active(tmp_path) -> None:
    current = {
        "value": status(live_total=1, live_known=("Alice",))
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

    current["value"] = status()
    room.tick(now=1)
    room.tick(now=4)

    assert controller.actions == shutdown_actions()
    assert room.snapshot()["state"] == "access inactive — room switched off"
    assert room.snapshot()["eligible"] is False
    assert room.snapshot()["inside"] == {"total": 0, "named": [], "anonymous": 0}


def test_recognized_only_requires_a_current_recognized_track(tmp_path) -> None:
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

    current["value"] = status(live_total=2, live_known=("Alice",))
    room.tick(now=4)
    assert controller.actions == restore_actions()
    controller.actions.clear()

    current["value"] = status(live_total=1)
    room.tick(now=100)
    assert controller.actions == []
    assert room.snapshot()["eligible"] is False
    assert room.snapshot()["inside"] == {"total": 1, "named": [], "anonymous": 1}
    room.tick(now=103)
    assert controller.actions == shutdown_actions()

    controller.actions.clear()
    room.tick(now=104)
    assert controller.actions == []
    assert room.snapshot()["eligible"] is False


def test_hosted_guests_remain_allowed_until_the_occupied_session_ends(tmp_path) -> None:
    current = {"value": status(live_total=1)}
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

    current["value"] = status(live_total=2, live_known=("Alice",))
    room.tick(now=4)
    assert controller.actions == restore_actions()
    controller.actions.clear()

    current["value"] = status(live_total=1)
    room.tick(now=20)
    assert controller.actions == []
    assert room.snapshot()["hosted_session_active"] is True
    assert room.snapshot()["eligible"] is True

    current["value"] = status()
    room.tick(now=21)
    room.tick(now=24)
    assert controller.actions == shutdown_actions()
    controller.actions.clear()

    current["value"] = status(live_total=1)
    room.tick(now=25)
    assert controller.actions == []
    assert room.snapshot()["eligible"] is False


def test_hosted_guest_session_survives_remote_service_restart(tmp_path) -> None:
    current = {
        "value": status(live_total=2, live_known=("Alice",))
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
    current["value"] = status(live_total=1)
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
    assert _validated_policy({"empty_minutes": 5}).ac_empty_minutes == 15


class OfflineLightController(FakeController):
    def __init__(self) -> None:
        super().__init__()
        self.light_online = False

    def light_status(self):
        return {
            "online": self.light_online,
            "lights": {"front": False, "back": False},
        }

    def control_many(self, payloads):
        results = []
        for payload in payloads:
            self.actions.append(payload)
            if payload["target"] == "light" and not self.light_online:
                results.append(
                    {
                        "accepted": False,
                        "target": "light",
                        "load": payload["load"],
                        "error": "gateway offline",
                    }
                )
            else:
                row = {"accepted": True, "target": payload["target"]}
                if payload["target"] == "light":
                    row["load"] = payload["load"]
                results.append(row)
        return results


def test_restore_snapshot_contains_only_confirmed_lights(tmp_path) -> None:
    current = {"value": status()}
    controller = FakeController()
    room = automation(tmp_path, controller, current, empty_minutes=0)

    room.tick(now=0)
    room.tick(now=3)

    saved = (tmp_path / "room-last-state.json").read_text(encoding="utf-8")
    assert '"front": true' in saved
    assert '"back": false' in saved
    assert '"ac"' not in saved


def test_occupied_startup_converges_to_saved_light_restore(tmp_path) -> None:
    (tmp_path / "room-last-state.json").write_text(
        '{"lights":{"front":true,"back":false}}',
        encoding="utf-8",
    )
    current = {"value": status(live_total=1)}
    controller = FakeController()
    room = automation(tmp_path, controller, current, empty_minutes=1)

    room.tick(now=0)

    assert controller.actions == restore_actions()
    assert room.snapshot()["last_action"] == "last light setup restored"


def test_offline_gateway_preserves_saved_lights_and_retries_without_replaying_ac(tmp_path) -> None:
    (tmp_path / "room-last-state.json").write_text(
        '{"lights":{"front":true,"back":false}}',
        encoding="utf-8",
    )
    current = {"value": status()}
    controller = OfflineLightController()
    room = automation(tmp_path, controller, current, empty_minutes=0)

    room.tick(now=0)
    room.tick(now=3)
    first_actions = list(controller.actions)
    assert {"target": "ac", "power": False} in first_actions
    assert json.loads((tmp_path / "room-last-state.json").read_text(encoding="utf-8"))["lights"] == {"front": True, "back": False}

    controller.actions.clear()
    controller.light_online = True
    room.tick(now=8)

    assert controller.actions == [
        {"target": "light", "load": "front", "state": False},
        {"target": "light", "load": "back", "state": False},
    ]


def test_editing_enabled_policy_does_not_replay_arrival_action(tmp_path) -> None:
    (tmp_path / "room-last-state.json").write_text(
        '{"lights":{"front":true,"back":false}}',
        encoding="utf-8",
    )
    current = {"value": status(live_total=1)}
    controller = FakeController()
    room = automation(tmp_path, controller, current, empty_minutes=1, access_mode="open")

    room.tick(now=0)
    assert controller.actions == restore_actions()
    controller.actions.clear()

    room.update_policy({"empty_minutes": 5})
    room.tick(now=1)

    assert controller.actions == []
    assert room.snapshot()["eligible"] is True




def test_restore_uses_last_manual_light_state_before_shutdown(tmp_path) -> None:
    (tmp_path / "room-last-state.json").write_text(
        '{"lights":{"front":true,"back":false}}',
        encoding="utf-8",
    )
    current = {"value": status(live_total=1)}
    controller = FakeController()
    room = automation(tmp_path, controller, current, empty_minutes=0, access_mode="open")

    room.tick(now=0)
    controller.actions.clear()

    room.control_manual({"target": "light", "load": "front", "state": False})
    saved = json.loads((tmp_path / "room-last-state.json").read_text(encoding="utf-8"))
    assert saved["lights"] == {"front": False, "back": False}

    controller.actions.clear()
    current["value"] = status()
    room.tick(now=1)
    room.tick(now=4)
    assert controller.actions == shutdown_actions()

    controller.actions.clear()
    current["value"] = status(live_total=1)
    room.tick(now=5)

    assert controller.actions == [
        {"target": "light", "load": "front", "state": False},
        {"target": "light", "load": "back", "state": False},
    ]

def test_manual_light_control_cancels_matching_automation_retry(tmp_path) -> None:
    (tmp_path / "room-last-state.json").write_text(
        '{"lights":{"front":true,"back":false}}',
        encoding="utf-8",
    )
    current = {"value": status(live_total=1)}
    controller = OfflineLightController()
    room = automation(tmp_path, controller, current, empty_minutes=1, access_mode="open")

    room.tick(now=0)
    assert room.snapshot()["error"]

    controller.light_online = True
    controller.actions.clear()
    result = room.control_manual({"target": "light", "load": "front", "state": False})
    assert result["accepted"] is True
    controller.actions.clear()

    room.tick(now=5)

    assert controller.actions == [
        {"target": "light", "load": "back", "state": False},
    ]


def test_manual_command_is_linearized_after_inflight_automation(tmp_path) -> None:
    import threading

    class BlockingController(FakeController):
        def __init__(self) -> None:
            super().__init__()
            self.started = threading.Event()
            self.release = threading.Event()

        def control(self, payload):
            self.actions.append(payload)
            if payload.get("target") == "light" and payload.get("state") is True:
                self.started.set()
                self.release.wait(timeout=2)
            return {"accepted": True}

    (tmp_path / "room-last-state.json").write_text(
        '{"lights":{"front":true,"back":false}}',
        encoding="utf-8",
    )
    current = {"value": status(live_total=1)}
    controller = BlockingController()
    room = automation(tmp_path, controller, current, empty_minutes=1, access_mode="open")

    automatic = threading.Thread(target=lambda: room.tick(now=0))
    automatic.start()
    assert controller.started.wait(timeout=1)

    manual_done = threading.Event()
    manual = threading.Thread(
        target=lambda: (
            room.control_manual({"target": "light", "load": "front", "state": False}),
            manual_done.set(),
        )
    )
    manual.start()
    assert not manual_done.wait(timeout=0.05)

    controller.release.set()
    automatic.join(timeout=2)
    manual.join(timeout=2)

    assert manual_done.is_set()
    assert controller.actions[-1] == {"target": "light", "load": "front", "state": False}


def test_editing_policy_after_shutdown_preserves_restore_snapshot(tmp_path) -> None:
    current = {"value": status()}
    controller = FakeController()
    room = automation(tmp_path, controller, current, empty_minutes=0, access_mode="open")

    room.tick(now=0)
    room.tick(now=3)
    assert controller.actions == shutdown_actions()
    saved_before = (tmp_path / "room-last-state.json").read_text(encoding="utf-8")
    controller.actions.clear()

    room.update_policy({"arrival_action": "nothing"})
    room.tick(now=4)

    assert controller.actions == []
    assert (tmp_path / "room-last-state.json").read_text(encoding="utf-8") == saved_before
    assert room.snapshot()["state"] == "access inactive — room switched off"


def test_outage_retries_use_capped_exponential_backoff_and_reset_on_recovery(tmp_path) -> None:
    (tmp_path / "room-last-state.json").write_text(
        '{"lights":{"front":true,"back":false}}',
        encoding="utf-8",
    )
    current = {"value": status(live_total=1)}
    controller = OfflineLightController()
    room = automation(tmp_path, controller, current, empty_minutes=1, access_mode="open")

    # Initial attempt fails at t=0 -> next retry at t=5 (5s)
    room.tick(now=0)
    assert len(controller.actions) == 2
    controller.actions.clear()

    # Retry 1 fails at t=5 -> next retry at t=15 (+10s)
    room.tick(now=5)
    assert len(controller.actions) == 2
    controller.actions.clear()

    # At t=10 (5s later), backoff must prevent hammering Tuya.
    room.tick(now=10)
    assert controller.actions == []

    # Retry 2 at t=15 succeeds when gateway recovers -> clears backoff.
    controller.light_online = True
    room.tick(now=15)
    assert len(controller.actions) == 2
    assert room.snapshot()["error"] == ""
