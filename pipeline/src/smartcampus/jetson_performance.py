from __future__ import annotations

from contextlib import contextmanager
import logging
import os
from pathlib import Path
import platform
import subprocess
import threading
import time
from typing import Iterator


logger = logging.getLogger(__name__)

DEFAULT_HELPER = Path("/usr/local/sbin/smartcampus-jetson-performance")
HELPER_ENV = "SMARTCAMPUS_JETSON_PERFORMANCE_HELPER"
ENABLE_ENV = "SMARTCAMPUS_JETSON_PERFORMANCE"
_TRUE_VALUES = {"1", "true", "yes", "on"}
HOLD_ENV = "SMARTCAMPUS_JETSON_PERFORMANCE_HOLD"
DEFAULT_OC_COUNTER_ROOT = Path("/sys/class/hwmon")


def is_jetson() -> bool:
    machine = platform.machine().lower()
    if machine not in {"aarch64", "arm64"}:
        return False
    return Path("/etc/nv_tegra_release").exists() or Path("/proc/device-tree/model").exists()


class JetsonPerformanceLease:
    """Optionally acquire the reversible Jetson inference clock profile."""

    def __init__(
        self,
        helper: Path | None = None,
        *,
        timeout_seconds: float = 4.0,
        enabled: bool | None = None,
        monitor_interval_seconds: float = 2.0,
        activity_poll_seconds: float = 0.25,
        activity_hold_seconds: float = 5.0,
        overcurrent_paths: tuple[Path, ...] | None = None,
    ) -> None:
        configured = os.environ.get(HELPER_ENV, "").strip()
        self.helper = helper or (Path(configured) if configured else DEFAULT_HELPER)
        self.timeout_seconds = max(0.5, float(timeout_seconds))
        self.enabled = (
            os.environ.get(ENABLE_ENV, "").strip().casefold() in _TRUE_VALUES
            if enabled is None
            else bool(enabled)
        )
        self.owner_pid = os.getpid()
        self.acquired = False
        self.monitor_interval_seconds = max(0.1, float(monitor_interval_seconds))
        self.activity_poll_seconds = max(0.05, float(activity_poll_seconds))
        self.activity_hold_seconds = max(0.5, float(activity_hold_seconds))
        self._overcurrent_paths = overcurrent_paths
        self._overcurrent_baseline: int | None = None
        self._monitor_stop = threading.Event()
        self._monitor_thread: threading.Thread | None = None
        self._activity_event = threading.Event()
        self._activity_thread: threading.Thread | None = None
        self._last_person_activity: float | None = None
        self._boosted = False
        self._boost_failed = False
        self._lock = threading.RLock()

    def acquire(self) -> bool:
        with self._lock:
            if self.acquired:
                return True
            if not self.enabled:
                if is_jetson():
                    logger.info(
                        "Jetson clock lease disabled; using the configured nvpmodel, DVFS, and nvfancontrol"
                    )
                return False
            if not is_jetson() or not self.helper.is_file():
                return False
            self._overcurrent_baseline = self._read_overcurrent_count()
            completed = self._run("activate")
            if completed is None or completed.returncode != 0:
                detail = (
                    "helper unavailable"
                    if completed is None
                    else (completed.stderr.strip() or completed.stdout.strip())
                )
                logger.warning("Jetson performance profile was not activated: %s", detail)
                return False
            self.acquired = True
            self._boosted = False
            self._monitor_stop.clear()
            self._start_monitor()
            self._start_activity_controller()
        logger.info("Jetson 816 MHz GPU+EMC inference profile active for pid %s", self.owner_pid)
        return True

    def release(self) -> bool:
        self._monitor_stop.set()
        self._activity_event.set()
        for thread in (self._monitor_thread, self._activity_thread):
            if thread is not None and thread.is_alive() and thread is not threading.current_thread():
                thread.join(timeout=1.0)
        with self._lock:
            if not self.acquired:
                return False
            completed = self._run("restore")
            if completed is None or completed.returncode != 0:
                detail = (
                    "helper unavailable"
                    if completed is None
                    else (completed.stderr.strip() or completed.stdout.strip())
                )
                logger.warning("Jetson performance profile was not restored: %s", detail)
                return False
            self.acquired = False
            self._boosted = False
        logger.info("Jetson GPU+EMC inference profile released for pid %s", self.owner_pid)
        return True

    @property
    def boosted(self) -> bool:
        with self._lock:
            return self._boosted

    def notify_person_activity(self, active: bool) -> None:
        """Request a short asynchronous clock boost after a person is detected."""
        if not active:
            return
        with self._lock:
            if not self.acquired or self._boost_failed:
                return
            self._last_person_activity = time.monotonic()
        self._activity_event.set()

    def _start_activity_controller(self) -> None:
        self._last_person_activity = None
        self._boosted = False
        self._boost_failed = False
        self._activity_event.clear()
        self._activity_thread = threading.Thread(
            target=self._control_activity_boost,
            daemon=True,
            name="JetsonActivityBoost",
        )
        self._activity_thread.start()

    def _control_activity_boost(self) -> None:
        while not self._monitor_stop.is_set():
            self._activity_event.wait(self.activity_poll_seconds)
            self._activity_event.clear()
            now = time.monotonic()
            with self._lock:
                if not self.acquired or self._boost_failed:
                    return
                last_activity = self._last_person_activity
                current_boosted = self._boosted

            should_boost = (
                os.environ.get(HOLD_ENV, "").strip() in _TRUE_VALUES
                or (
                    last_activity is not None
                    and (now - last_activity) <= self.activity_hold_seconds
                )
            )
            if should_boost == current_boosted:
                continue

            action = "boost" if should_boost else "balance"
            completed = self._run(action)

            with self._lock:
                if not self.acquired or self._boost_failed:
                    return
                if completed is None or completed.returncode != 0:
                    detail = (
                        "helper unavailable"
                        if completed is None
                        else (completed.stderr.strip() or completed.stdout.strip())
                    )
                    self._boost_failed = True
                    logger.warning(
                        "Jetson activity %s failed; keeping the last safe clock state: %s",
                        action,
                        detail,
                    )
                    return
                self._boosted = should_boost
                logger.info(
                    "Jetson person-activity GPU profile %s",
                    "boosted" if should_boost else "balanced",
                )

    def _start_monitor(self) -> None:
        if self._overcurrent_baseline is None:
            return
        self._monitor_thread = threading.Thread(
            target=self._monitor_overcurrent,
            daemon=True,
            name="JetsonOvercurrentMonitor",
        )
        self._monitor_thread.start()

    def _monitor_overcurrent(self) -> None:
        while not self._monitor_stop.wait(self.monitor_interval_seconds):
            current = self._read_overcurrent_count()
            baseline = self._overcurrent_baseline
            if current is None or baseline is None or current <= baseline:
                continue
            logger.error(
                "Jetson OC3 event count increased from %s to %s; releasing the balanced clock lease",
                baseline,
                current,
            )
            with self._lock:
                if not self.acquired:
                    return
                completed = self._run("restore")
                if completed is not None and completed.returncode == 0:
                    self.acquired = False
                    self._boosted = False
                    self._activity_event.set()
                    logger.warning(
                        "Jetson clock lease downgraded to normal 25W DVFS after over-current"
                    )
                else:
                    detail = (
                        "helper unavailable"
                        if completed is None
                        else (completed.stderr.strip() or completed.stdout.strip())
                    )
                    logger.error("Jetson over-current clock restore failed: %s", detail)
            return

    def _read_overcurrent_count(self) -> int | None:
        paths = self._overcurrent_paths
        if paths is None:
            paths = tuple(DEFAULT_OC_COUNTER_ROOT.glob("hwmon*/oc3_event_cnt"))
        values: list[int] = []
        for path in paths:
            try:
                values.append(int(path.read_text(encoding="utf-8").strip()))
            except (OSError, ValueError):
                continue
        return sum(values) if values else None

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


@contextmanager
def benchmark_performance_lease(
    *,
    enabled: bool,
    require_boost: bool = True,
    boost_timeout_seconds: float = 5.0,
) -> Iterator[tuple[JetsonPerformanceLease, bool]]:
    """Hold the fixed benchmark clock profile and always restore prior state."""

    previous_hold = os.environ.get(HOLD_ENV)
    lease = JetsonPerformanceLease(enabled=enabled)
    acquired = False
    try:
        if enabled and is_jetson():
            os.environ[HOLD_ENV] = "1"
            acquired = lease.acquire()
            if not acquired:
                raise RuntimeError("unable to acquire Jetson performance lease")
            if require_boost:
                deadline = time.monotonic() + max(0.0, float(boost_timeout_seconds))
                while not lease.boosted and time.monotonic() < deadline:
                    time.sleep(0.05)
                if not lease.boosted:
                    raise RuntimeError("Jetson performance lease did not reach boosted state")
        yield lease, acquired
    finally:
        lease.release()
        if previous_hold is None:
            os.environ.pop(HOLD_ENV, None)
        else:
            os.environ[HOLD_ENV] = previous_hold
