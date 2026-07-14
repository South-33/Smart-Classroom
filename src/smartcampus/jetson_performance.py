from __future__ import annotations

import logging
import os
from pathlib import Path
import platform
import subprocess


logger = logging.getLogger(__name__)

DEFAULT_HELPER = Path("/usr/local/sbin/smartcampus-jetson-performance")
HELPER_ENV = "SMARTCAMPUS_JETSON_PERFORMANCE_HELPER"


def is_jetson() -> bool:
    machine = platform.machine().lower()
    if machine not in {"aarch64", "arm64"}:
        return False
    return Path("/etc/nv_tegra_release").exists() or Path("/proc/device-tree/model").exists()


class JetsonPerformanceLease:
    """Acquire the reversible Jetson inference clock profile for this process."""

    def __init__(self, helper: Path | None = None, *, timeout_seconds: float = 4.0) -> None:
        configured = os.environ.get(HELPER_ENV, "").strip()
        self.helper = helper or (Path(configured) if configured else DEFAULT_HELPER)
        self.timeout_seconds = max(0.5, float(timeout_seconds))
        self.owner_pid = os.getpid()
        self.acquired = False

    def acquire(self) -> bool:
        if self.acquired:
            return True
        if not is_jetson() or not self.helper.is_file():
            return False
        completed = self._run("activate")
        if completed is None or completed.returncode != 0:
            detail = "helper unavailable" if completed is None else (completed.stderr.strip() or completed.stdout.strip())
            logger.warning("Jetson performance profile was not activated: %s", detail)
            return False
        self.acquired = True
        logger.info("Jetson GPU+EMC inference profile active for pid %s", self.owner_pid)
        return True

    def release(self) -> bool:
        if not self.acquired:
            return False
        completed = self._run("restore")
        if completed is None or completed.returncode != 0:
            detail = "helper unavailable" if completed is None else (completed.stderr.strip() or completed.stdout.strip())
            logger.warning("Jetson performance profile was not restored: %s", detail)
            return False
        self.acquired = False
        logger.info("Jetson GPU+EMC inference profile released for pid %s", self.owner_pid)
        return True

    def _run(self, action: str) -> subprocess.CompletedProcess[str] | None:
        try:
            return subprocess.run(
                [
                    "sudo",
                    "-n",
                    str(self.helper),
                    action,
                    "--owner-pid",
                    str(self.owner_pid),
                ],
                capture_output=True,
                check=False,
                text=True,
                timeout=self.timeout_seconds,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            logger.warning("Jetson performance helper failed: %s", exc)
            return None
