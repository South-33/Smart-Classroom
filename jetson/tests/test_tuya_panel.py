import pytest

from jetson.services.tuya_ac import TuyaError
from jetson.services.tuya_panel import get_relay_snapshot, load_code, relay_code, set_relays


@pytest.mark.parametrize(
    ("channel", "expected"),
    [(1, "switch_1"), (2, "switch_2"), (3, "switch_3"), (4, "switch_4")],
)
def test_relay_code(channel: int, expected: str) -> None:
    assert relay_code(channel) == expected


@pytest.mark.parametrize("channel", [0, 5])
def test_relay_code_rejects_out_of_range_channel(channel: int) -> None:
    with pytest.raises(ValueError):
        relay_code(channel)


@pytest.mark.parametrize(
    ("load", "expected"), [("front", "switch_1"), ("back", "switch_2")]
)
def test_load_code_uses_physically_confirmed_mapping(load: str, expected: str) -> None:
    assert load_code(load) == expected


def test_load_code_rejects_unmapped_load() -> None:
    with pytest.raises(ValueError):
        load_code("ac")


def test_set_relays_requires_tuya_command_confirmation() -> None:
    class Client:
        def request(self, _method, path, _body=None, **_kwargs):
            if "/iot-03/" in path:
                return False
            return False

    with pytest.raises(TuyaError, match="did not confirm"):
        set_relays(Client(), "panel", {"front": True})


def test_set_relays_surfaces_offline_gateway() -> None:
    class Client:
        def request(self, _method, path, _body=None, **_kwargs):
            if "/iot-03/" in path:
                return False
            raise TuyaError("Tuya API error 2001: device is offline")

    with pytest.raises(TuyaError, match="GW006 power/network"):
        set_relays(Client(), "panel", {"front": True})


def test_set_relays_falls_back_to_standard_device_command() -> None:
    calls: list[str] = []

    class Client:
        def request(self, _method, path, _body=None, **_kwargs):
            calls.append(path)
            return "/iot-03/" not in path

    set_relays(Client(), "panel", {"front": True})
    assert calls == [
        "/v1.0/iot-03/devices/panel/commands",
        "/v1.0/devices/panel/commands",
    ]


def test_relay_snapshot_includes_device_online_state() -> None:
    class Client:
        def request(self, _method, path, _body=None, **_kwargs):
            assert path == "/v1.0/devices/panel"
            return {
                "online": False,
                "status": [
                    {"code": "switch_1", "value": True},
                    {"code": "switch_2", "value": False},
                    {"code": "other", "value": True},
                ],
            }

    relays, online = get_relay_snapshot(Client(), "panel")
    assert relays == {"switch_1": True, "switch_2": False}
    assert online is False
