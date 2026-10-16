"""Physical screen power; shared by the dashboard and terminal startup."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import time
from typing import Any


LCD_FPS = 4.0
logger = logging.getLogger(__name__)


class DisplayPower:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or Path("~/.config/smartcampus/display.json").expanduser()
        self._lock = threading.Lock()
        self._refresh_checked_at: float | None = None
        self._refresh_on: bool | None = None
        self._refresh_error: str | None = None

    def refresh_interval_ms(self, normal_interval_ms: int) -> int:
        """Match remote LCD cadence while asleep; retain full speed if unknown."""
        now = time.monotonic()
        if self._refresh_checked_at is None or now - self._refresh_checked_at >= 1.0:
            try:
                self._refresh_on = self.snapshot()["on"]
                self._refresh_error = None
            except (OSError, ValueError, RuntimeError) as exc:
                error = str(exc)
                if error != self._refresh_error:
                    logger.warning("Cannot read screen power; keeping normal refresh: %s", error)
                self._refresh_error = error
                self._refresh_on = None
            self._refresh_checked_at = time.monotonic()
        return (
            max(normal_interval_ms, round(1000.0 / LCD_FPS))
            if self._refresh_on is False else normal_interval_ms
        )

    def _requested_on(self) -> bool:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return True
        if not isinstance(payload, dict) or type(payload.get("on")) is not bool:
            raise ValueError("Saved screen power setting is invalid")
        return payload["on"]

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

    def _snapshot(self) -> dict[str, Any]:
        output = self._xset("q")
        if not re.search(r"DPMS is (Enabled|Disabled)", output):
            raise RuntimeError("This display does not report power-management support")
        match = re.search(r"Monitor is (On|Off|Standby|Suspend)\b", output)
        return {
            "requested_on": self._requested_on(),
            "on": match.group(1) == "On" if match else None,
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot()

    def _apply(self, on: bool) -> None:
        # Keep automatic idle timers disabled. Only an explicit power choice
        # changes this appliance's screen; preview reads never wake it.
        self._xset("s", "off", "+dpms", "dpms", "0", "0", "0",
                   "dpms", "force", "on" if on else "off")

    def restore(self) -> None:
        with self._lock:
            self._apply(self._requested_on())

    def set_power(self, on: bool) -> dict[str, Any]:
        if type(on) is not bool:
            raise ValueError("on must be a boolean")
        with self._lock:
            self._snapshot()  # Do not save an unsupported display command as success.
            self._apply(on)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary: str | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=self.path.parent, delete=False,
                ) as file:
                    temporary = file.name
                    json.dump({"on": on}, file)
                    file.write("\n")
                os.replace(temporary, self.path)
            finally:
                if temporary is not None:
                    Path(temporary).unlink(missing_ok=True)
            return self._snapshot()
