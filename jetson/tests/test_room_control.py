from __future__ import annotations

import pytest

from jetson.services.room_control import RoomController


class FakeTuyaClient:
    def __init__(self) -> None:
        self.authenticated = 0
        self.ac = {"power": 1, "mode": 0, "temp": 23, "wind": 2}
        self.relays = {"switch_1": False, "switch_2": True}
        self.commands: list[tuple[str, dict | None]] = []

    def ensure_authenticated(self) -> None:
        self.authenticated += 1

    def request(self, method: str, path: str, body: dict | None = None):
        self.commands.append((path, body))
        if path.endswith("/ac/status"):
            return dict(self.ac)
        if path.endswith("/status"):
            return [{"code": code, "value": value} for code, value in self.relays.items()]
        if "/scenes/command" in path:
            self.ac = dict(body or {})
            return True
        if path.endswith("/commands"):
            command = (body or {})["commands"][0]
            self.relays[command["code"]] = command["value"]
            return True
        raise AssertionError(path)


def controller() -> tuple[RoomController, FakeTuyaClient]:
    client = FakeTuyaClient()
    return (
        RoomController(client, infrared_id="ir", remote_id="ac", panel_id="panel"),
        client,
    )


def test_status_exposes_only_confirmed_light_loads_and_named_ac_state() -> None:
    room, _client = controller()

    status = room.status()

    assert status["available"] is True
    assert status["lights"] == {"front": False, "back": True}
    assert status["ac"] == {
        "power": True,
        "mode": "cool",
        "temperature": 23,
        "fan": "medium",
    }


def test_light_control_rejects_unmapped_channels() -> None:
    room, client = controller()

    result = room.control({"target": "light", "load": "front", "state": True})

    assert result["accepted"] is True
    assert client.relays["switch_1"] is True
    with pytest.raises(ValueError, match="front.*back"):
        room.control({"target": "light", "load": "switch_3", "state": True})


def test_ac_control_merges_and_validates_complete_ir_state() -> None:
    room, client = controller()

    result = room.control(
        {
            "target": "ac",
            "power": True,
            "mode": "dry",
            "temperature": 25,
            "fan": "low",
        }
    )

    assert result["ac"] == {
        "power": True,
        "mode": "dry",
        "temperature": 25,
        "fan": "low",
    }
    assert client.ac == {"power": 1, "mode": 4, "temp": 25, "wind": 1}
    with pytest.raises(ValueError, match="16 to 30"):
        room.control({"target": "ac", "temperature": 31})
