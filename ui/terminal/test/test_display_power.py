from __future__ import annotations

import json
from datetime import datetime, timezone
import subprocess
import time

import pytest

from ui.terminal.power import DisplayPower, LCD_IDLE_SECONDS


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
    assert power.set_mode("off") == display_state("off", False)
    state["on"] = True  # A new X11 session starts awake.
    DisplayPower(path).restore()
    assert state["on"] is False
    assert DisplayPower(path).snapshot() == display_state("off", False)
    assert power.set_mode("on") == display_state("on", True)
    assert json.loads(path.read_text()) == {"mode": "on"}
    assert list(path.parent.iterdir()) == [path]


def test_wake_forces_on_then_disables_dpms(tmp_path, monkeypatch):
    calls = []
    power = DisplayPower(tmp_path / "display.json")
    monkeypatch.setattr(power, "_xset", lambda *args: calls.append(args) or "")

    power._apply(True)

    assert calls[0][-2:] == ("force", "on")
    assert calls[1] == ("-dpms",)


def test_disabled_dpms_without_monitor_line_is_awake(tmp_path, monkeypatch):
    monkeypatch.setattr(
        DisplayPower,
        "_xset",
        staticmethod(lambda *args: "DPMS is Disabled\n"),
    )

    assert DisplayPower(tmp_path / "display.json").snapshot() == display_state("daytime", True)


def test_display_read_does_not_change_power_or_create_settings(tmp_path, monkeypatch):
    calls = []

    def xset(*args):
        calls.append(args)
        return "DPMS is Enabled\n Monitor is Off\n"

    monkeypatch.setattr(DisplayPower, "_xset", staticmethod(xset))
    path = tmp_path / "display.json"
    assert DisplayPower(path).snapshot() == display_state("daytime", False)
    assert calls == [("q",)]
    assert not path.exists()


def test_failed_power_command_keeps_saved_choice(tmp_path, monkeypatch):
    path = tmp_path / "display.json"
    path.write_text('{"on": false}')

    def xset(*args):
        if args == ("q",):
            return "DPMS is Enabled\n Monitor is Off\n"
        raise RuntimeError("Cannot open display")

    monkeypatch.setattr(DisplayPower, "_xset", staticmethod(xset))
    with pytest.raises(RuntimeError, match="Cannot open display"):
        DisplayPower(path).set_mode("on")
    assert json.loads(path.read_text()) == {"on": False}


def test_unavailable_power_management_is_not_reported_as_off(tmp_path, monkeypatch):
    monkeypatch.setattr(DisplayPower, "_xset", staticmethod(lambda *args: "DPMS extension not supported"))
    path = tmp_path / "display.json"
    with pytest.raises(RuntimeError, match="support"):
        DisplayPower(path).set_mode("off")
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

    def x11_state():
        calls.append(now[0])
        return state["on"], True

    monkeypatch.setattr(power, "_x11_state", x11_state)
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

    def x11_state():
        if failure:
            raise failure
        return None, True

    monkeypatch.setattr(power, "_x11_state", x11_state)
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

    monkeypatch.setattr(power, "_x11_state", unavailable)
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


def _after_hours(monkeypatch):
    monkeypatch.setattr(time, "time", lambda: datetime(2026, 10, 19, 12, tzinfo=timezone.utc).timestamp())


def test_auto_wakes_only_for_outside_detection_and_holds_briefly(tmp_path, monkeypatch):
    now = [100.0]
    changes = []
    path = tmp_path / "display.json"
    path.write_text('{"mode": "auto"}')
    original = path.read_bytes()
    power = DisplayPower(path)
    _after_hours(monkeypatch)
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    monkeypatch.setattr(power, "_apply", changes.append)

    power.follow_activity(activity_status(now[0]))
    assert changes == [False]

    now[0] = 106.0
    power.follow_activity(activity_status(now[0], last_person=105.8))
    assert changes == [False, True]
    now[0] = 110.5
    power.follow_activity(activity_status(now[0], last_person=105.8))
    assert changes == [False, True]
    now[0] = 110.8
    power.follow_activity(activity_status(now[0], last_person=105.8))
    assert changes == [False, True, False]
    assert path.read_bytes() == original


@pytest.mark.parametrize("fault", ["offline", "missing", "stale", "unusable", "future", "old_contract"])
def test_auto_camera_faults_never_wake_the_screen(tmp_path, monkeypatch, fault):
    now = [100.0]
    changes = []
    path = tmp_path / "display.json"
    path.write_text('{"mode": "auto"}')
    power = DisplayPower(path)
    _after_hours(monkeypatch)
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    monkeypatch.setattr(power, "_apply", changes.append)
    power._refresh_on = False

    status = activity_status(now[0])
    outside = status["streams"]["second"]
    if fault == "offline":
        status = None
    elif fault == "missing":
        status["streams"].pop("second")
    elif fault == "stale":
        outside["captured_at_ns"] = int(90e9)
    elif fault == "unusable":
        outside["detector_signal"]["usable"] = False
    elif fault == "future":
        outside["last_person_detected_at_ns"] = int(200e9)
    else:
        outside.pop("last_person_detected_at_ns")
    power.follow_activity(status)
    assert changes == []


def test_daytime_repairs_dpms_drift_without_extra_polling(tmp_path, monkeypatch):
    path = tmp_path / "display.json"
    path.write_text('{"mode": "daytime"}')
    power = DisplayPower(path)
    power._refresh_on = True
    power._refresh_dpms_enabled = True
    changes = []
    monkeypatch.setattr(
        time,
        "time",
        lambda: datetime(2026, 10, 19, 0, tzinfo=timezone.utc).timestamp(),
    )
    monkeypatch.setattr(power, "_apply", changes.append)

    power.follow_activity(None)

    assert changes == [True]
    assert power._refresh_dpms_enabled is False


def test_manual_modes_override_daytime_activity(tmp_path, monkeypatch):
    now = [100.0]
    changes = []
    path = tmp_path / "display.json"
    power = DisplayPower(path)
    _after_hours(monkeypatch)
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    monkeypatch.setattr(power, "_apply", changes.append)

    path.write_text('{"mode": "off"}')
    power.follow_activity(activity_status(now[0], last_person=now[0]))
    path.write_text('{"mode": "on"}')
    power.follow_activity(activity_status(now[0]))
    assert changes == [False, True]


def test_auto_choice_is_a_first_class_saved_mode(tmp_path):
    path = tmp_path / "display.json"
    path.write_text('{"mode": "auto"}')
    assert DisplayPower(path)._requested_mode() == "auto"


def test_selecting_daytime_after_hours_forces_screen_off(tmp_path, monkeypatch):
    changes = []
    power = DisplayPower(tmp_path / "display.json")
    monkeypatch.setattr(power, "_xset", lambda *args: changes.append(args) or 'DPMS is Enabled\n Monitor is Off\n')
    monkeypatch.setattr(time, "monotonic", lambda: 100.0)
    _after_hours(monkeypatch)
    assert power.set_mode("daytime") == display_state("daytime", False)
    assert any(args[-2:] == ("force", "off") for args in changes)


def test_selecting_auto_does_not_wake_without_outside_activity(tmp_path, monkeypatch):
    changes = []
    power = DisplayPower(tmp_path / "display.json")
    monkeypatch.setattr(power, "_xset", lambda *args: changes.append(args) or 'DPMS is Enabled\n Monitor is Off\n')
    monkeypatch.setattr(time, "monotonic", lambda: 100.0)
    assert power.set_mode("auto") == display_state("auto", False)
    assert any(args[-2:] == ("force", "off") for args in changes)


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

    power.follow_activity(None)
    now[0] += 60
    power.follow_activity(None)
    assert changes == [True]

    wall[0] = datetime(2026, 10, 19, 12, tzinfo=timezone.utc).timestamp()
    power.follow_activity(activity_status(now[0]))
    assert changes == [True, False]
    now[0] += .2
    power.follow_activity(activity_status(now[0], last_person=now[0]-.1))
    assert changes == [True, False, True]
    assert path.read_bytes() == original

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
