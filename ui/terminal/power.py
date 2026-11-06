"""Physical screen power; shared by the dashboard and terminal startup."""
from __future__ import annotations

import json
from datetime import datetime
import logging
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import time
from typing import Any

from pipeline.runtime.site_time import SITE_TIME_ZONE, SITE_TIME_ZONE_NAME


REMOTE_DISPLAY_PREVIEW_FPS = 4.0
LCD_IDLE_SECONDS = 5.0
LCD_DAYTIME_START_HOUR = 7
LCD_DAYTIME_END_HOUR = 19
logger = logging.getLogger(__name__)


class DisplayPower:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or Path("~/.config/smartcampus/display.json").expanduser()
        self._lock = threading.Lock()
        self._refresh_checked_at: float | None = None
        self._refresh_on: bool | None = None
        self._refresh_dpms_enabled: bool | None = None
        self._refresh_error: str | None = None
        self._awake_until: float | None = None

    def refresh_interval_ms(self, normal_interval_ms: int) -> int:
        """Match remote LCD cadence while asleep; retain full speed if unknown."""
        now = time.monotonic()
        if self._refresh_checked_at is None or now - self._refresh_checked_at >= 1.0:
            try:
                self._refresh_on, self._refresh_dpms_enabled = self._x11_state()
                self._refresh_error = None
            except (OSError, ValueError, RuntimeError) as exc:
                error = str(exc)
                if error != self._refresh_error:
                    logger.warning("Cannot read screen power; keeping normal refresh: %s", error)
                self._refresh_error = error
                self._refresh_on = None
                self._refresh_dpms_enabled = None
            self._refresh_checked_at = time.monotonic()
        return (
            max(normal_interval_ms, round(1000.0 / REMOTE_DISPLAY_PREVIEW_FPS))
            if self._refresh_on is False else normal_interval_ms
        )

    def _requested_mode(self) -> str:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return "daytime"
        if isinstance(payload, dict):
            if payload.get("mode") in ("auto", "daytime", "on", "off"):
                return payload["mode"]
            if "mode" not in payload and type(payload.get("on")) is bool:
                return "on" if payload["on"] else "off"
        raise ValueError("Saved screen power setting is invalid")

    @staticmethod
    def _effective_mode(mode: str) -> str:
        if mode != "daytime":
            return mode
        hour = datetime.fromtimestamp(time.time(), SITE_TIME_ZONE).hour
        return "on" if LCD_DAYTIME_START_HOUR <= hour < LCD_DAYTIME_END_HOUR else "auto"

    def follow_activity(self, status: dict[str, Any] | None) -> None:
        """Apply manual power or the selected outside-activity policy."""
        with self._lock:
            mode = self._effective_mode(self._requested_mode())
            if mode != "auto":
                self._awake_until = None
                on = mode == "on"
            else:
                now = time.monotonic()
                outside = next((stream for stream in (status or {}).get("streams", {}).values()
                                if "outside" in str(stream.get("camera", {}).get("role", "")).casefold()), None)
                captured_at = (outside or {}).get("captured_at_ns")
                last_person = (outside or {}).get("last_person_detected_at_ns")
                usable = (
                    (status or {}).get("state") == "running"
                    and (outside or {}).get("detector_signal", {}).get("usable") is True
                    and type(captured_at) is int and 0 <= now - captured_at / 1e9 <= 2.0
                    and type(last_person) is int and 0 <= last_person <= captured_at
                )
                if usable and last_person:
                    detected_until = last_person / 1e9 + LCD_IDLE_SECONDS
                    self._awake_until = max(self._awake_until or 0.0, detected_until)
                on = self._awake_until is not None and now < self._awake_until
                if not on:
                    self._awake_until = None
            desired_dpms_enabled = not on
            dpms_drifted = (
                self._refresh_dpms_enabled is not None
                and self._refresh_dpms_enabled != desired_dpms_enabled
            )
            if self._refresh_on is not on or dpms_drifted:
                self._set_power(on)

    @staticmethod
    def _xset(*args: str) -> str:
        env = dict(os.environ)
        env.setdefault("DISPLAY", ":0")
        if hasattr(os, "getuid"):
            env.setdefault("XAUTHORITY", f"/run/user/{os.getuid()}/gdm/Xauthority")
        try:
            result = subprocess.run(
                ["xset", *args], env=env, capture_output=True, text=True, timeout=3,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(f"Screen control unavailable: {exc}") from exc
        if result.returncode:
            raise RuntimeError(result.stderr.strip() or "X11 screen control failed")
        return result.stdout

    def _x11_state(self) -> tuple[bool | None, bool]:
        output = self._xset("q")
        dpms = re.search(r"DPMS is (Enabled|Disabled)", output)
        if dpms is None:
            raise RuntimeError("This display does not report power-management support")
        dpms_enabled = dpms.group(1) == "Enabled"
        monitor = re.search(r"Monitor is (On|Off|Standby|Suspend)\b", output)
        # Xorg omits the Monitor line when DPMS is disabled. In that state X11
        # cannot put the panel to sleep, so treat it as awake.
        on = monitor.group(1) == "On" if monitor else (True if not dpms_enabled else None)
        return on, dpms_enabled

    def _snapshot(self) -> dict[str, Any]:
        on, _dpms_enabled = self._x11_state()
        mode = self._requested_mode()
        return {
            "mode": mode,
            "requested_on": None if mode in ("auto", "daytime") else mode == "on",
            "on": on,
            "idle_seconds": LCD_IDLE_SECONDS,
            "schedule": {
                "start": f"{LCD_DAYTIME_START_HOUR:02}:00",
                "end": f"{LCD_DAYTIME_END_HOUR:02}:00",
                "timezone": SITE_TIME_ZONE_NAME,
            },
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot()

    def _apply(self, on: bool) -> None:
        # The terminal owns all screen power timing. Enable DPMS only long
        # enough to issue an explicit state change; while awake, disable it so
        # X11 cannot independently put the panel back to sleep.
        self._xset(
            "s", "off", "+dpms", "dpms", "0", "0", "0",
            "dpms", "force", "on" if on else "off",
        )
        if on:
            self._xset("-dpms")

    def _set_power(self, on: bool) -> None:
        self._apply(on)
        self._refresh_on = on
        self._refresh_dpms_enabled = not on
        self._refresh_checked_at = time.monotonic()

    def restore(self) -> None:
        with self._lock:
            on = self._effective_mode(self._requested_mode()) == "on"
            self._set_power(on)

    def set_mode(self, mode: str) -> dict[str, Any]:
        if mode not in ("auto", "daytime", "on", "off"):
            raise ValueError("mode must be auto, daytime, on or off")
        with self._lock:
            self._snapshot()  # Do not save an unsupported display command as success.
            effective_mode = self._effective_mode(mode)
            self._awake_until = None
            self._set_power(effective_mode == "on")
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary: str | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=self.path.parent, delete=False,
                ) as file:
                    temporary = file.name
                    json.dump({"mode": mode}, file)
                    file.write("\n")
                os.replace(temporary, self.path)
            finally:
                if temporary is not None:
                    Path(temporary).unlink(missing_ok=True)
            return self._snapshot()
