from __future__ import annotations

import pytest

from classroom.control import RoomController
from classroom.tuya.ac import TuyaError


class FakeTuyaClient:
    def __init__(self) -> None:
        self.authenticated = 0
        self.ir_online = True
        self.fail_ac = False
        self.fail_lights = False
        self.ac = {"power": 1, "mode": 0, "temp": 23, "wind": 2}
        self.relays = {"switch_1": False, "switch_2": True}
        self.commands: list[tuple[str, dict | None]] = []

    def ensure_authenticated(self) -> None:
        self.authenticated += 1

    def request(self, method: str, path: str, body: dict | None = None, **_kwargs):
        self.commands.append((path, body))
        if path.endswith("/ac/status"):
            if self.fail_ac:
                raise TuyaError("IR cloud path unavailable")
            return dict(self.ac)
        if path == "/v1.0/devices/ir":
            if self.fail_ac:
                raise TuyaError("IR cloud path unavailable")
            return {"online": self.ir_online}
        if path == "/v1.0/devices/panel":
            if self.fail_lights:
                raise TuyaError("light cloud path unavailable")
            return {
                "online": True,
                "status": [
                    {"code": code, "value": value}
                    for code, value in self.relays.items()
                ],
            }
        if "/scenes/command" in path:
            self.ac = dict(body or {})
            return True
        if path.endswith("/commands"):
            for command in (body or {})["commands"]:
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
    assert status["ac_online"] is True
    assert status["lights_online"] is True
    assert status["lights"] == {"front": False, "back": True}
    assert status["ac"] == {
        "power": True,
        "mode": "cool",
        "temperature": 23,
        "fan": "medium",
    }


def test_status_exposes_offline_ir_without_losing_virtual_ac_state() -> None:
    room, client = controller()
    client.ir_online = False

    status = room.status()

    assert status["available"] is True
    assert status["ac_online"] is False
    assert status["ac"] == {
        "power": True,
        "mode": "cool",
        "temperature": 23,
        "fan": "medium",
    }
    assert status["lights_online"] is True


def test_status_keeps_ac_when_independent_light_status_fails() -> None:
    room, client = controller()
    client.fail_lights = True

    status = room.status()

    assert status["available"] is True
    assert status["ac_online"] is True
    assert status["ac"]["temperature"] == 23
    assert status["lights"] == {}
    assert status["lights_online"] is False
    assert status["lights_error"] == "light cloud path unavailable"
    assert "ac_error" not in status


def test_status_keeps_lights_when_independent_ac_status_fails() -> None:
    room, client = controller()
    client.fail_ac = True

    status = room.status()

    assert status["available"] is True
    assert status["ac_online"] is None
    assert status["ac"] == {}
    assert status["ac_error"] == "IR cloud path unavailable"
    assert status["lights"] == {"front": False, "back": True}
    assert status["lights_online"] is True
    assert "lights_error" not in status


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
    assert not any(path.endswith("/ac/status") for path, _body in client.commands)
    with pytest.raises(ValueError, match="16 to 30"):
        room.control({"target": "ac", "temperature": 31})


def test_room_batch_sends_both_lights_together_and_complete_ac_without_readback() -> None:
    room, client = controller()

    room.control_many(
        [
            {"target": "light", "load": "front", "state": True},
            {"target": "light", "load": "back", "state": False},
            {
                "target": "ac",
                "power": True,
                "temperature": 24,
                "mode": "cool",
                "fan": "high",
            },
        ]
    )

    panel_calls = [body for path, body in client.commands if path.endswith("/commands")]
    assert panel_calls == [
        {
            "commands": [
                {"code": "switch_1", "value": True},
                {"code": "switch_2", "value": False},
            ]
        },
        {
            "commands": [
                {"code": "switch_1", "value": True},
                {"code": "switch_2", "value": False},
            ]
        }
    ]
    assert not any(path.endswith("/ac/status") for path, _body in client.commands)


def test_room_batch_keeps_ac_independent_when_light_gateway_fails(monkeypatch) -> None:
    room, client = controller()

    def offline(*_args, **_kwargs):
        raise TuyaError("Classroom light gateway is offline")

    monkeypatch.setattr("classroom.control.set_relays", offline)
    results = room.control_many(
        [
            {"target": "light", "load": "front", "state": False},
            {"target": "light", "load": "back", "state": False},
            {"target": "ac", "power": False},
        ]
    )

    assert client.ac == {"power": 0, "mode": 0, "temp": 23, "wind": 0}
    assert not any(path.endswith("/ac/status") for path, _body in client.commands)
    assert [row["accepted"] for row in results] == [True, False, False]
    assert results[1]["error"] == "Classroom light gateway is offline"


def test_light_status_reads_gateway_without_ac_virtual_state() -> None:
    room, client = controller()

    snapshot = room.light_status()

    assert snapshot == {
        "online": True,
        "lights": {"front": False, "back": True},
    }
    assert not any(path.endswith("/ac/status") for path, _body in client.commands)


def test_slow_ac_status_does_not_block_manual_light_control() -> None:
    import threading

    class SlowAcClient(FakeTuyaClient):
        def __init__(self) -> None:
            super().__init__()
            self.ac_started = threading.Event()
            self.release_ac = threading.Event()

        def request(self, method: str, path: str, body: dict | None = None, **kwargs):
            if path.endswith("/ac/status"):
                self.commands.append((path, body))
                self.ac_started.set()
                self.release_ac.wait(timeout=2)
                return dict(self.ac)
            return super().request(method, path, body, **kwargs)

    client = SlowAcClient()
    room = RoomController(client, infrared_id="ir", remote_id="ac", panel_id="panel")
    status_thread = threading.Thread(target=room.status)
    status_thread.start()
    assert client.ac_started.wait(timeout=1)

    light_result: list[dict] = []
    light_thread = threading.Thread(
        target=lambda: light_result.append(
            room.control({"target": "light", "load": "front", "state": True})
        )
    )
    light_thread.start()
    light_thread.join(timeout=0.3)

    try:
        assert not light_thread.is_alive()
        assert light_result[0]["accepted"] is True
        assert client.relays["switch_1"] is True
    finally:
        client.release_ac.set()
        status_thread.join(timeout=2)
        light_thread.join(timeout=2)
