from __future__ import annotations

import json
from datetime import datetime, timezone
import subprocess
import time

import pytest

from ui.dashboard.terminal.power import DisplayPower, LCD_IDLE_SECONDS


def display_state(mode, on):
    return {"mode": mode, "requested_on": None if mode in ("auto", "daytime") else mode == "on",
            "on": on, "idle_seconds": LCD_IDLE_SECONDS,
            "schedule": {"start": "07:00", "end": "19:00", "timezone": "Asia/Phnom_Penh"}}


def test_saved_power_survives_a_new_terminal_owner(tmp_path, monkeypatch):
    state = {"on": True}

    def xset(*args):
        if "force" in args:
            state["on"] = args[-1] == "on"
        return f"DPMS is Enabled\n  Monitor is {'On' if state['on'] else 'Off'}\n"

    monkeypatch.setattr(DisplayPower, "_xset", staticmethod(xset))
    path = tmp_path / "settings" / "display.json"
    power = DisplayPower(path)
    assert power.set_power(False) == display_state("off", False)
    state["on"] = True  # A new X11 session starts awake.
    DisplayPower(path).restore()
    assert state["on"] is False
    assert DisplayPower(path).snapshot() == display_state("off", False)
    assert power.set_power(True) == display_state("on", True)
    assert json.loads(path.read_text()) == {"mode": "on"}
    assert list(path.parent.iterdir()) == [path]


def test_display_read_does_not_change_power_or_create_settings(tmp_path, monkeypatch):
    calls = []

    def xset(*args):
        calls.append(args)
        return "DPMS is Enabled\n Monitor is Off\n"

    monkeypatch.setattr(DisplayPower, "_xset", staticmethod(xset))
    path = tmp_path / "display.json"
    assert DisplayPower(path).snapshot() == display_state("auto", False)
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


def activity_status(now, last_person=0):
    return {"state": "running", "streams": {
        "first": {"camera": {"role": "inside_cam"},
                  "captured_at_ns": int(now * 1e9), "last_person_detected_at_ns": int(now * 1e9)},
        "second": {"camera": {"role": "outside_cam"}, "detector_signal": {"usable": True},
                   "captured_at_ns": int(now * 1e9), "last_person_detected_at_ns": int(last_person * 1e9)},
    }}


def test_auto_sleeps_then_wakes_for_brief_outside_detection_without_repeated_work(tmp_path, monkeypatch):
    now = [100.0]
    changes = []
    power = DisplayPower(tmp_path / "display.json")
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    monkeypatch.setattr(power, "_apply", changes.append)

    power.follow_activity(activity_status(now[0]))
    assert changes == [True]
    now[0] = 104.9
    power.follow_activity(activity_status(now[0]))
    assert changes == [True]  # Inside people do not extend the hold.
    now[0] = 105.0
    power.follow_activity(activity_status(now[0]))
    assert changes == [True, False]

    # The box has gone before this poll; its source timestamp still wakes us.
    now[0] = 106.0
    power.follow_activity(activity_status(now[0], last_person=105.8))
    assert changes == [True, False, True]
    now[0] = 110.5
    power.follow_activity(activity_status(now[0], last_person=110.4))
    now[0] = 115.0
    power.follow_activity(activity_status(now[0], last_person=110.4))
    assert changes == [True, False, True]
    now[0] = 115.4
    power.follow_activity(activity_status(now[0], last_person=110.4))
    assert changes == [True, False, True, False]
    assert not power.path.exists()  # Automatic transitions never write settings.


@pytest.mark.parametrize("fault", ["offline", "missing", "stale", "unusable", "future", "old_contract"])
def test_auto_keeps_camera_failures_visible_and_recovers(tmp_path, monkeypatch, fault):
    now = [100.0]
    changes = []
    power = DisplayPower(tmp_path / "display.json")
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    monkeypatch.setattr(power, "_apply", changes.append)
    power.follow_activity(activity_status(now[0]))
    now[0] = 106.0
    power.follow_activity(activity_status(now[0]))
    assert changes == [True, False]
    status = activity_status(now[0])
    outside = status["streams"]["second"]
    if fault == "offline":
        status = None
    elif fault == "missing":
        status["streams"].pop("second")
    elif fault == "stale":
        outside["captured_at_ns"] = int(100e9)
    elif fault == "unusable":
        outside["detector_signal"]["usable"] = False
    elif fault == "future":
        outside["last_person_detected_at_ns"] = int(200e9)
    else:
        outside.pop("last_person_detected_at_ns")
    power.follow_activity(status)
    assert changes == [True, False, True]
    now[0] = 110.9
    power.follow_activity(activity_status(now[0]))
    assert changes == [True, False, True]
    now[0] = 111.0
    power.follow_activity(activity_status(now[0]))
    assert changes == [True, False, True, False]


def test_auto_respects_saved_manual_overrides_and_can_resume(tmp_path, monkeypatch):
    now = [100.0]
    changes = []
    path = tmp_path / "display.json"
    power = DisplayPower(path)
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    monkeypatch.setattr(power, "_apply", changes.append)
    path.write_text('{"on": false}')  # Existing operator choice remains readable.
    power.follow_activity(activity_status(now[0], last_person=now[0]))
    assert changes == [False]
    path.write_text('{"mode": "on"}')
    power.follow_activity(activity_status(now[0]))
    now[0] += 100
    power.follow_activity(activity_status(now[0]))
    assert changes == [False, True]
    path.write_text('{"mode": "auto"}')
    power.follow_activity(activity_status(now[0]))
    now[0] += 5
    power.follow_activity(activity_status(now[0]))
    assert changes == [False, True, False]


@pytest.mark.parametrize("mode", ["auto", "daytime"])
def test_selecting_automatic_power_does_not_wake_an_idle_screen_after_hours(tmp_path, monkeypatch, mode):
    changes = []
    power = DisplayPower(tmp_path / "display.json")
    monkeypatch.setattr(power, "_xset", lambda *args: changes.append(args) or 'DPMS is Enabled\n Monitor is Off\n')
    monkeypatch.setattr(time, "monotonic", lambda: 100.0)
    monkeypatch.setattr(time, "time", lambda: datetime(2026, 10, 19, 12, tzinfo=timezone.utc).timestamp())
    power._refresh_on = False
    for _ in range(2):
        assert power.set_mode(mode) == display_state(mode, False)
        power.follow_activity(activity_status(100.0))
    assert all(args == ("q",) for args in changes)


@pytest.mark.parametrize("utc_time, expected", [
    ("2026-10-18T23:59:59+00:00", "auto"),
    ("2026-10-19T00:00:00+00:00", "on"),
    ("2026-10-19T11:59:59+00:00", "on"),
    ("2026-10-19T12:00:00+00:00", "auto"),
    ("2026-10-19T16:59:59+00:00", "auto"),
])
def test_daytime_window_uses_campus_time_and_exact_boundaries(monkeypatch, utc_time, expected):
    monkeypatch.setattr(time, "time", lambda: datetime.fromisoformat(utc_time).timestamp())
    assert DisplayPower._effective_mode("daytime") == expected
    assert DisplayPower._effective_mode("auto") == "auto"
    assert DisplayPower._effective_mode("on") == "on"
    assert DisplayPower._effective_mode("off") == "off"


def test_daytime_stays_awake_without_people_then_resumes_activity_after_hours(tmp_path, monkeypatch):
    now = [100.0]
    wall = [datetime(2026, 10, 19, 0, tzinfo=timezone.utc).timestamp()]
    path = tmp_path / "display.json"
    path.write_text('{"mode": "daytime"}')
    original = path.read_bytes()
    power = DisplayPower(path)
    changes = []
    power._refresh_on = False
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    monkeypatch.setattr(time, "time", lambda: wall[0])
    monkeypatch.setattr(power, "_apply", changes.append)

    power.follow_activity(activity_status(now[0]))
    now[0] += 60
    power.follow_activity(activity_status(now[0]))
    assert changes == [True]

    wall[0] = datetime(2026, 10, 19, 12, tzinfo=timezone.utc).timestamp()
    power.follow_activity(activity_status(now[0]))
    now[0] += LCD_IDLE_SECONDS
    power.follow_activity(activity_status(now[0]))
    assert changes == [True, False]
    now[0] += .2
    power.follow_activity(activity_status(now[0], last_person=now[0]-.1))
    assert changes == [True, False, True]
    assert path.read_bytes() == original  # Clock/activity transitions never persist settings.


def test_daytime_choice_survives_restart_and_manual_off_can_override_it(tmp_path, monkeypatch):
    state = {"on": False}
    monkeypatch.setattr(time, "time", lambda: datetime(2026, 10, 19, 0, tzinfo=timezone.utc).timestamp())

    def xset(*args):
        if "force" in args:
            state["on"] = args[-1] == "on"
        return f"DPMS is Enabled\n Monitor is {'On' if state['on'] else 'Off'}\n"

    monkeypatch.setattr(DisplayPower, "_xset", staticmethod(xset))
    path = tmp_path / "display.json"
    assert DisplayPower(path).set_mode("daytime") == display_state("daytime", True)
    state["on"] = False
    DisplayPower(path).restore()
    assert state["on"] is True
    power = DisplayPower(path)
    power.set_mode("off")
    power.follow_activity(activity_status(time.monotonic(), last_person=time.monotonic()))
    assert state["on"] is False
