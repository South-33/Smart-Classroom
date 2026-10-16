from __future__ import annotations

import json
import subprocess
import time

import pytest

from ui.dashboard.terminal.power import DisplayPower


def test_saved_power_survives_a_new_terminal_owner(tmp_path, monkeypatch):
    state = {"on": True}

    def xset(*args):
        if "force" in args:
            state["on"] = args[-1] == "on"
        return f"DPMS is Enabled\n  Monitor is {'On' if state['on'] else 'Off'}\n"

    monkeypatch.setattr(DisplayPower, "_xset", staticmethod(xset))
    path = tmp_path / "settings" / "display.json"
    power = DisplayPower(path)
    assert power.set_power(False) == {"requested_on": False, "on": False}
    state["on"] = True  # A new X11 session starts awake.
    DisplayPower(path).restore()
    assert state["on"] is False
    assert DisplayPower(path).snapshot() == {"requested_on": False, "on": False}
    assert power.set_power(True) == {"requested_on": True, "on": True}
    assert json.loads(path.read_text()) == {"on": True}
    assert list(path.parent.iterdir()) == [path]


def test_display_read_does_not_change_power_or_create_settings(tmp_path, monkeypatch):
    calls = []

    def xset(*args):
        calls.append(args)
        return "DPMS is Enabled\n Monitor is Off\n"

    monkeypatch.setattr(DisplayPower, "_xset", staticmethod(xset))
    path = tmp_path / "display.json"
    assert DisplayPower(path).snapshot() == {"requested_on": True, "on": False}
    assert calls == [("q",)]
    assert not path.exists()


@pytest.mark.parametrize("on", ["false", 0, None])
def test_invalid_power_request_does_not_touch_display(tmp_path, monkeypatch, on):
    def unexpected(*args):
        pytest.fail("Invalid request touched X11")

    monkeypatch.setattr(DisplayPower, "_xset", staticmethod(unexpected))
    with pytest.raises(ValueError, match="boolean"):
        DisplayPower(tmp_path / "display.json").set_power(on)


def test_failed_power_command_keeps_saved_choice(tmp_path, monkeypatch):
    path = tmp_path / "display.json"
    path.write_text('{"on": false}')

    def xset(*args):
        if args == ("q",):
            return "DPMS is Enabled\n Monitor is Off\n"
        raise RuntimeError("Cannot open display")

    monkeypatch.setattr(DisplayPower, "_xset", staticmethod(xset))
    with pytest.raises(RuntimeError, match="Cannot open display"):
        DisplayPower(path).set_power(True)
    assert json.loads(path.read_text()) == {"on": False}


def test_unavailable_power_management_is_not_reported_as_off(tmp_path, monkeypatch):
    monkeypatch.setattr(DisplayPower, "_xset", staticmethod(lambda *args: "DPMS extension not supported"))
    path = tmp_path / "display.json"
    with pytest.raises(RuntimeError, match="support"):
        DisplayPower(path).set_power(False)
    assert not path.exists()


def test_corrupt_saved_choice_does_not_wake_the_screen(tmp_path, monkeypatch):
    path = tmp_path / "display.json"
    path.write_text('{"on": "false"}')

    def unexpected(*args):
        pytest.fail("Corrupt saved choice changed the screen")

    monkeypatch.setattr(DisplayPower, "_xset", staticmethod(unexpected))
    with pytest.raises(ValueError, match="invalid"):
        DisplayPower(path).restore()


def test_x11_command_has_session_environment_and_bounded_timeout(monkeypatch):
    monkeypatch.setenv("DISPLAY", ":7")
    monkeypatch.setenv("XAUTHORITY", "/test/Xauthority")

    def run(command, **kwargs):
        assert command == ["xset", "q"]
        assert kwargs["env"]["DISPLAY"] == ":7"
        assert kwargs["env"]["XAUTHORITY"] == "/test/Xauthority"
        assert kwargs["timeout"] == 3
        raise subprocess.TimeoutExpired(command, 3)

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(RuntimeError, match="unavailable"):
        DisplayPower._xset("q")


def test_sleep_refresh_is_bounded_and_recovers_when_display_wakes(tmp_path, monkeypatch):
    now = [100.0]
    state = {"on": False}
    calls = []
    power = DisplayPower(tmp_path / "display.json")
    monkeypatch.setattr(time, "monotonic", lambda: now[0])

    def snapshot():
        calls.append(now[0])
        return state

    monkeypatch.setattr(power, "snapshot", snapshot)
    asleep = power.refresh_interval_ms(33)
    assert asleep > 33
    for _ in range(30):
        assert power.refresh_interval_ms(33) == asleep
    assert len(calls) == 1  # A paint tick must not launch another X11 probe.
    assert power.refresh_interval_ms(1000) == 1000  # Preserve a slower selection.
    state["on"] = True
    now[0] += 1.1
    assert power.refresh_interval_ms(33) == 33
    assert len(calls) == 2


@pytest.mark.parametrize("failure", [None, RuntimeError("X11 unavailable")])
def test_unknown_power_never_slows_a_possibly_visible_screen(tmp_path, monkeypatch, failure):
    power = DisplayPower(tmp_path / "display.json")

    def snapshot():
        if failure:
            raise failure
        return {"on": None}

    monkeypatch.setattr(power, "snapshot", snapshot)
    assert power.refresh_interval_ms(33) == 33


def test_a_slow_failed_probe_does_not_start_another_probe_on_the_next_tick(tmp_path, monkeypatch):
    now = [100.0]
    calls = []
    power = DisplayPower(tmp_path / "display.json")
    monkeypatch.setattr(time, "monotonic", lambda: now[0])

    def unavailable():
        calls.append(now[0])
        now[0] += 3.0
        raise RuntimeError("X11 timed out")

    monkeypatch.setattr(power, "snapshot", unavailable)
    assert power.refresh_interval_ms(33) == 33
    now[0] += .1
    assert power.refresh_interval_ms(33) == 33
    assert len(calls) == 1
