from __future__ import annotations

import logging
import os
from pathlib import Path
import platform
import subprocess
import threading
import time

from pipeline.production.system_resources import jetson_power_snapshot, jetson_thermal_snapshot


logger = logging.getLogger(__name__)

DEFAULT_HELPER = Path("/usr/local/sbin/smartcampus-jetson-performance")
HELPER_ENV = "SMARTCAMPUS_JETSON_PERFORMANCE_HELPER"
ENABLE_ENV = "SMARTCAMPUS_JETSON_PERFORMANCE"
GPU_PROFILE_ENV = "SMARTCAMPUS_JETSON_GPU_PROFILE"
CPU_MAX_ENV = "SMARTCAMPUS_JETSON_CPU_MAX_KHZ"
_TRUE_VALUES = {"1", "true", "yes", "on"}
DEFAULT_OC_COUNTER_ROOT = Path("/sys/class/hwmon")
MAX_BOARD_POWER_W = 25.0
MAX_TEMPERATURE_C = 70.0
OC3_RECOVERY_SECONDS = 30.0
OC3_MAX_RECOVERY_SECONDS = 300.0
GPU_PROFILE_MHZ = {
    # Qualified 25W Super configuration; the helper checks available clocks.
    "balanced": 612,
    "boosted": 816,
    "turbo": 918,
    "maxn-gpu": 1020,
}
GPU_PROFILE_RANGES = {
    "adaptive": (816, 918, None),
    "adaptive-wmark": (816, 918, "tegra_wmark"),
    "adaptive-ondemand": (816, 918, "simple_ondemand"),
}
CPU_MAX_FREQUENCIES_KHZ = {
    1_344_000,
    1_420_800,
    1_497_600,
    1_574_400,
    1_651_200,
    1_728_000,
}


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
        initial_gpu_profile: str | None = None,
        cpu_max_khz: int | None = None,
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
        configured_profile = os.environ.get(GPU_PROFILE_ENV, "").strip().lower()
        profile = str(initial_gpu_profile or configured_profile or "boosted").strip().lower()
        if profile not in {*GPU_PROFILE_MHZ, *GPU_PROFILE_RANGES}:
            raise ValueError(
                "initial_gpu_profile is not a supported fixed/adaptive GPU profile"
            )
        self.initial_gpu_profile = profile
        configured_cpu_max = os.environ.get(CPU_MAX_ENV, "").strip()
        selected_cpu_max = cpu_max_khz
        if selected_cpu_max is None and configured_cpu_max:
            try:
                selected_cpu_max = int(configured_cpu_max)
            except ValueError as error:
                raise ValueError(f"{CPU_MAX_ENV} must be an integer frequency in kHz") from error
        if selected_cpu_max is not None and int(selected_cpu_max) not in CPU_MAX_FREQUENCIES_KHZ:
            supported = ", ".join(str(value) for value in sorted(CPU_MAX_FREQUENCIES_KHZ))
            raise ValueError(f"CPU max must be one of these supported frequencies in kHz: {supported}")
        self.cpu_max_khz = None if selected_cpu_max is None else int(selected_cpu_max)
        self._overcurrent_paths = overcurrent_paths
        self._overcurrent_baseline: int | None = None
        self._monitor_stop = threading.Event()
        self._monitor_thread: threading.Thread | None = None
        self._boosted = False
        self._oc3_fallback_active = False
        self._oc3_balanced_fallback_active = False
        self._oc3_retry_seconds = OC3_RECOVERY_SECONDS / 2.0
        self._oc3_retry_at = 0.0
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
            self._oc3_fallback_active = False
            self._oc3_balanced_fallback_active = False
            self._oc3_retry_seconds = OC3_RECOVERY_SECONDS / 2.0
            self._oc3_retry_at = 0.0
            if self.initial_gpu_profile == "boosted":
                boosted = self._run("boost")
                if boosted is None or boosted.returncode != 0:
                    detail = (
                        "helper unavailable"
                        if boosted is None
                        else (boosted.stderr.strip() or boosted.stdout.strip())
                    )
                    logger.warning("Jetson boosted GPU profile was not activated: %s", detail)
                    self._run("restore")
                    self.acquired = False
                    return False
                self._boosted = True
            elif self.initial_gpu_profile == "balanced":
                # activate() already selects the platform-derived balanced floor.
                self._boosted = False
            elif self.initial_gpu_profile in GPU_PROFILE_MHZ:
                boosted = self._run_gpu_set(GPU_PROFILE_MHZ[self.initial_gpu_profile])
                if boosted is None or boosted.returncode != 0:
                    detail = (
                        "helper unavailable"
                        if boosted is None
                        else (boosted.stderr.strip() or boosted.stdout.strip())
                    )
                    logger.warning("Jetson %s MHz GPU profile was not activated: %s", GPU_PROFILE_MHZ[self.initial_gpu_profile], detail)
                    self._restore_all()
                    self.acquired = False
                    return False
                self._boosted = True
            elif self.initial_gpu_profile in GPU_PROFILE_RANGES:
                minimum_mhz, maximum_mhz, governor = GPU_PROFILE_RANGES[self.initial_gpu_profile]
                ranged = self._run_gpu_range(minimum_mhz, maximum_mhz, governor=governor)
                if ranged is None or ranged.returncode != 0:
                    detail = (
                        "helper unavailable"
                        if ranged is None
                        else (ranged.stderr.strip() or ranged.stdout.strip())
                    )
                    logger.warning(
                        "Jetson %s %s-%s MHz GPU range was not activated: %s",
                        self.initial_gpu_profile,
                        minimum_mhz,
                        maximum_mhz,
                        detail,
                    )
                    self._restore_all()
                    self.acquired = False
                    return False
                self._boosted = True
            if self.cpu_max_khz is not None:
                cpu_set = self._run_cpu_set(self.cpu_max_khz)
                if cpu_set is None or cpu_set.returncode != 0:
                    detail = (
                        "helper unavailable"
                        if cpu_set is None
                        else (cpu_set.stderr.strip() or cpu_set.stdout.strip())
                    )
                    logger.warning("Jetson CPU max %s kHz was not activated: %s", self.cpu_max_khz, detail)
                    self._restore_all()
                    self.acquired = False
                    self._boosted = False
                    return False
            violation = self._safety_violation()
            if violation is not None:
                _kind, detail = violation
                logger.error("Jetson performance safety limit exceeded during activation: %s", detail)
                self._restore_all()
                self.acquired = False
                self._boosted = False
                return False
            self._monitor_stop.clear()
            self._start_monitor()
        gpu_label = (
            str(GPU_PROFILE_MHZ[self.initial_gpu_profile])
            if self.initial_gpu_profile in GPU_PROFILE_MHZ
            else "-".join(
                str(value) for value in GPU_PROFILE_RANGES[self.initial_gpu_profile][:2]
            )
        )
        cpu_label = (
            f"{self.cpu_max_khz / 1000.0:.1f} MHz"
            if self.cpu_max_khz is not None
            else "platform-max"
        )
        logger.info(
            "Jetson %s CPU max + %s MHz GPU + locked EMC inference profile active for pid %s",
            cpu_label, gpu_label, self.owner_pid,
        )
        return True

    def release(self) -> bool:
        self._monitor_stop.set()
        thread = self._monitor_thread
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
            self._oc3_fallback_active = False
            self._oc3_balanced_fallback_active = False
        logger.info("Jetson CPU/GPU/EMC inference profile released for pid %s", self.owner_pid)
        return True

    @property
    def boosted(self) -> bool:
        with self._lock:
            return self._boosted

    @property
    def oc3_fallback_mhz(self) -> int | None:
        with self._lock:
            if self._oc3_balanced_fallback_active:
                return GPU_PROFILE_MHZ["balanced"]
            if self._oc3_fallback_active:
                return GPU_PROFILE_MHZ["boosted"]
            return None

    def notify_person_activity(self, active: bool) -> None:
        """Compatibility hook; clock recovery depends on hardware readings."""
        del active

    def _start_monitor(self) -> None:
        self._monitor_thread = threading.Thread(
            target=self._monitor_safety,
            daemon=True,
            name="JetsonPerformanceSafety",
        )
        self._monitor_thread.start()

    def _monitor_safety(self) -> None:
        while not self._monitor_stop.wait(self.monitor_interval_seconds):
            violation = self._safety_violation()
            if violation is None:
                with self._lock:
                    if not self.acquired:
                        return
                    self._recover_gpu_after_oc3()
                continue
            kind, detail = violation
            logger.error("Jetson performance safety limit exceeded: %s", detail)
            with self._lock:
                if not self.acquired:
                    return
                if kind == "oc3":
                    self._oc3_retry_seconds = min(
                        OC3_MAX_RECOVERY_SECONDS, self._oc3_retry_seconds * 2.0
                    )
                    self._oc3_retry_at = time.monotonic() + self._oc3_retry_seconds
                if (
                    kind == "oc3"
                    and self.initial_gpu_profile in {"turbo", *GPU_PROFILE_RANGES}
                    and not self._oc3_fallback_active
                ):
                    completed = self._run("boost")
                    if completed is not None and completed.returncode == 0:
                        self._overcurrent_baseline = self._read_overcurrent_count()
                        self._boosted = True
                        self._oc3_fallback_active = True
                        logger.warning(
                            "Jetson GPU fell back to the boosted profile after OC3; "
                            "CPU/EMC lease remains active"
                        )
                        continue
                    fallback_detail = (
                        "helper unavailable"
                        if completed is None
                        else (completed.stderr.strip() or completed.stdout.strip())
                    )
                    logger.error("Jetson boosted-profile OC3 fallback failed: %s", fallback_detail)
                if (
                    kind == "oc3"
                    and self.initial_gpu_profile in {"boosted", "turbo", *GPU_PROFILE_RANGES}
                    and (self.initial_gpu_profile == "boosted" or self._oc3_fallback_active)
                    and not self._oc3_balanced_fallback_active
                ):
                    completed = self._run_gpu_set(GPU_PROFILE_MHZ["balanced"])
                    if completed is not None and completed.returncode == 0:
                        self._overcurrent_baseline = self._read_overcurrent_count()
                        self._boosted = False
                        # Keep the generic fallback flag set so cooldown can
                        # recover from balanced.  For an initially boosted
                        # profile this represents the only fallback step; for
                        # turbo/adaptive it remains the second step.
                        self._oc3_fallback_active = True
                        self._oc3_balanced_fallback_active = True
                        logger.warning(
                            "Jetson GPU fell back to the balanced profile after a second OC3; "
                            "CPU/EMC lease remains active"
                        )
                        continue
                    fallback_detail = (
                        "helper unavailable"
                        if completed is None
                        else (completed.stderr.strip() or completed.stdout.strip())
                    )
                    logger.error("Jetson balanced-profile OC3 fallback failed: %s", fallback_detail)
                completed = self._restore_all()
                if completed is not None and completed.returncode == 0:
                    self.acquired = False
                    self._boosted = False
                    self._oc3_fallback_active = False
                    self._oc3_balanced_fallback_active = False
                    logger.warning(
                        "Jetson performance lease restored the pre-lease clock state after a safety limit"
                    )
                else:
                    detail = (
                        "helper unavailable"
                        if completed is None
                        else (completed.stderr.strip() or completed.stdout.strip())
                    )
                    logger.error("Jetson safety clock restore failed: %s", detail)
            return

    def _recover_gpu_after_oc3(self) -> None:
        if not self._oc3_fallback_active or time.monotonic() < self._oc3_retry_at:
            return
        power = jetson_power_snapshot().get("board_power_w")
        thermal = jetson_thermal_snapshot()
        temperatures = [
            float(value)
            for value in (thermal.get("cpu_temp_c"), thermal.get("gpu_temp_c"))
            if isinstance(value, (int, float))
        ]
        # Leave margin before increasing clocks. Missing readings cannot justify
        # recovery; hardware throttling remains enabled throughout.
        if (
            self._read_overcurrent_count() != self._overcurrent_baseline
            or self._overcurrent_baseline is None
            or not isinstance(power, (int, float))
            or float(power) > MAX_BOARD_POWER_W - 2.0
            or not temperatures
            or max(temperatures) > MAX_TEMPERATURE_C - 5.0
        ):
            self._oc3_retry_at = time.monotonic() + self._oc3_retry_seconds
            return
        if self._oc3_balanced_fallback_active:
            completed = self._run("boost")
        elif self.initial_gpu_profile in GPU_PROFILE_RANGES:
            minimum, maximum, governor = GPU_PROFILE_RANGES[self.initial_gpu_profile]
            completed = self._run_gpu_range(minimum, maximum, governor=governor)
        else:
            completed = self._run_gpu_set(GPU_PROFILE_MHZ[self.initial_gpu_profile])
        self._oc3_retry_at = time.monotonic() + self._oc3_retry_seconds
        if completed is None or completed.returncode != 0:
            logger.warning("Jetson GPU recovery failed; keeping the lower clock selection")
            return
        if self._oc3_balanced_fallback_active:
            self._oc3_balanced_fallback_active = False
            self._boosted = True
            if self.initial_gpu_profile == "boosted":
                self._oc3_fallback_active = False
            logger.info("Jetson GPU recovered to the boosted profile after OC3 cooldown")
        else:
            self._oc3_fallback_active = False
            logger.info("Jetson GPU recovered to the requested profile after OC3 cooldown")

    def _safety_violation(self) -> tuple[str, str] | None:
        current = self._read_overcurrent_count()
        baseline = self._overcurrent_baseline
        power = jetson_power_snapshot().get("board_power_w")
        thermal = jetson_thermal_snapshot()
        temperatures = [
            float(value)
            for value in (thermal.get("cpu_temp_c"), thermal.get("gpu_temp_c"))
            if isinstance(value, (int, float))
        ]
        if current is not None and baseline is not None and current > baseline:
            context: list[str] = []
            if isinstance(power, (int, float)):
                context.append(f"sampled board {float(power):.3f} W")
            if temperatures:
                context.append(f"sampled max temp {max(temperatures):.1f} C")
            suffix = "" if not context else "; " + ", ".join(context)
            return "oc3", f"OC3 event count increased from {baseline} to {current}{suffix}"
        if isinstance(power, (int, float)) and float(power) > MAX_BOARD_POWER_W:
            return "power", f"board input power reached {float(power):.3f} W"
        if temperatures and max(temperatures) >= MAX_TEMPERATURE_C:
            return "thermal", f"device temperature reached {max(temperatures):.1f} C"
        return None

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

    def _restore_all(self) -> subprocess.CompletedProcess[str] | None:
        try:
            return subprocess.run(
                ["sudo", "-n", str(self.helper), "restore", "--all"],
                capture_output=True,
                check=False,
                text=True,
                timeout=self.timeout_seconds,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            logger.warning("Jetson performance helper failed: %s", exc)
            return None

    def _run_gpu_set(self, frequency_mhz: int) -> subprocess.CompletedProcess[str] | None:
        try:
            return subprocess.run(
                [
                    "sudo", "-n", str(self.helper), "gpu-set",
                    "--owner-pid", str(self.owner_pid), "--mhz", str(int(frequency_mhz)),
                ],
                capture_output=True,
                check=False,
                text=True,
                timeout=self.timeout_seconds,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            logger.warning("Jetson performance helper failed: %s", exc)
            return None

    def _run_cpu_set(self, frequency_khz: int) -> subprocess.CompletedProcess[str] | None:
        try:
            return subprocess.run(
                [
                    "sudo", "-n", str(self.helper), "cpu-set",
                    "--owner-pid", str(self.owner_pid), "--max-khz", str(int(frequency_khz)),
                ],
                capture_output=True,
                check=False,
                text=True,
                timeout=self.timeout_seconds,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            logger.warning("Jetson performance helper failed: %s", exc)
            return None

    def _run_gpu_range(
        self,
        minimum_mhz: int,
        maximum_mhz: int,
        *,
        governor: str | None = None,
    ) -> subprocess.CompletedProcess[str] | None:
        try:
            command = [
                "sudo", "-n", str(self.helper), "gpu-range",
                "--owner-pid", str(self.owner_pid),
                "--min-mhz", str(int(minimum_mhz)),
                "--max-mhz", str(int(maximum_mhz)),
            ]
            if governor is not None:
                command.extend(("--governor", governor))
            return subprocess.run(
                command,
                capture_output=True,
                check=False,
                text=True,
                timeout=self.timeout_seconds,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            logger.warning("Jetson performance helper failed: %s", exc)
            return None
