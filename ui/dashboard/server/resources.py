from __future__ import annotations

import os
from pathlib import Path
import threading
import time
from typing import Any


MIB = 1024 * 1024
SMARTCAMPUS_UNITS = {
    "engine": "smartcampus-engine.service",
    "terminal": "smartcampus-terminal.service",
    "recorder": "smartcampus-recorder.service",
    "media": "smartcampus-media.service",
    "remote": "smartcampus-remote.service",
    "shared": "smartcampus-shared.service",
    "telemetry": "smartcampus-telemetry.service",
}


def _read_int(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _cpu_times(path: Path = Path("/proc/stat")) -> dict[str, tuple[int, int]]:
    values: dict[str, tuple[int, int]] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return values
    for line in lines:
        fields = line.split()
        if not fields or not fields[0].startswith("cpu"):
            continue
        name = fields[0]
        if name != "cpu" and not name[3:].isdigit():
            continue
        try:
            ticks = [int(value) for value in fields[1:]]
        except ValueError:
            continue
        if len(ticks) < 4:
            continue
        idle = ticks[3] + (ticks[4] if len(ticks) > 4 else 0)
        values[name] = (sum(ticks), idle)
    return values


def _usage_percent(
    before: tuple[int, int] | None,
    after: tuple[int, int],
) -> float | None:
    if before is None:
        return None
    total_delta = after[0] - before[0]
    idle_delta = after[1] - before[1]
    if total_delta <= 0:
        return None
    busy_delta = max(0, total_delta - max(0, idle_delta))
    return round(min(100.0, max(0.0, busy_delta * 100.0 / total_delta)), 1)


def _cgroup_cpu_usage_usec(path: Path) -> int | None:
    try:
        lines = (path / "cpu.stat").read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        fields = line.split()
        if len(fields) == 2 and fields[0] == "usage_usec":
            try:
                return int(fields[1])
            except ValueError:
                return None
    return None


class HostResourceSampler:
    """Cheap delta sampler for dashboard-only Linux resource telemetry.

    The sampler reads procfs/sysfs/cgroup counters only. It intentionally avoids
    tegrastats, systemctl, psutil, or subprocesses so the monitoring UI cannot
    become meaningful competition for the production engine.
    """

    def __init__(self, *, uid: int | None = None) -> None:
        self.uid = os.getuid() if uid is None and hasattr(os, "getuid") else int(uid or 0)
        self._lock = threading.Lock()
        self._previous_cpu: dict[str, tuple[int, int]] = {}
        self._previous_service_usec: dict[str, int] = {}
        self._previous_ns: int | None = None
        self._latest: dict[str, Any] | None = None

    def snapshot(self) -> dict[str, Any]:
        """Return the shared read-only host sample; refresh at most once per second."""
        with self._lock:
            now_ns = time.monotonic_ns()
            if (self._latest is not None and self._previous_ns is not None
                    and 0 <= now_ns - self._previous_ns < 1_000_000_000):
                return self._latest
            current_cpu = _cpu_times()
            previous_cpu = self._previous_cpu
            self._previous_cpu = current_cpu

            cores: list[dict[str, Any]] = []
            for name in sorted(
                (key for key in current_cpu if key != "cpu"),
                key=lambda value: int(value[3:]),
            ):
                core_id = int(name[3:])
                frequency_khz = _read_int(
                    Path(f"/sys/devices/system/cpu/cpu{core_id}/cpufreq/scaling_cur_freq")
                )
                cores.append(
                    {
                        "id": core_id,
                        "util_percent": _usage_percent(previous_cpu.get(name), current_cpu[name]),
                        "frequency_mhz": (
                            None if frequency_khz is None else round(frequency_khz / 1000.0, 1)
                        ),
                    }
                )

            gpu_load_raw = None
            for path in (
                Path("/sys/devices/platform/bus@0/17000000.gpu/load"),
                Path("/sys/devices/platform/17000000.gpu/load"),
            ):
                gpu_load_raw = _read_int(path)
                if gpu_load_raw is not None:
                    break
            gpu_clock_hz = None
            for path in (
                Path("/sys/devices/platform/17000000.gpu/devfreq/17000000.gpu/cur_freq"),
                Path("/sys/class/devfreq/17000000.gpu/cur_freq"),
            ):
                gpu_clock_hz = _read_int(path)
                if gpu_clock_hz is not None:
                    break

            elapsed_usec = (
                None
                if self._previous_ns is None
                else max(1.0, (now_ns - self._previous_ns) / 1000.0)
            )
            services: dict[str, dict[str, Any]] = {}
            for short_name, unit in SMARTCAMPUS_UNITS.items():
                cgroup = Path(
                    f"/sys/fs/cgroup/user.slice/user-{self.uid}.slice/"
                    f"user@{self.uid}.service/app.slice/{unit}"
                )
                current_usec = _cgroup_cpu_usage_usec(cgroup)
                previous_usec = self._previous_service_usec.get(short_name)
                cpu_percent = None
                if (
                    elapsed_usec is not None
                    and current_usec is not None
                    and previous_usec is not None
                    and current_usec >= previous_usec
                ):
                    cpu_percent = round((current_usec - previous_usec) * 100.0 / elapsed_usec, 1)
                if current_usec is not None:
                    self._previous_service_usec[short_name] = current_usec
                else:
                    self._previous_service_usec.pop(short_name, None)
                memory_bytes = _read_int(cgroup / "memory.current")
                tasks = _read_int(cgroup / "pids.current")
                services[short_name] = {
                    "cpu_percent": cpu_percent,
                    "memory_mib": (
                        None if memory_bytes is None else round(memory_bytes / MIB, 1)
                    ),
                    "tasks": tasks,
                    "active": (
                        tasks > 0 if tasks is not None
                        else None if cgroup.exists() else False
                    ),
                }

            self._previous_ns = now_ns
            try:
                load1, load5, load15 = os.getloadavg()
            except (AttributeError, OSError):
                load1 = load5 = load15 = None

            self._latest = {
                "cpu": {
                    "overall_percent": (
                        None
                        if "cpu" not in current_cpu
                        else _usage_percent(previous_cpu.get("cpu"), current_cpu["cpu"])
                    ),
                    "cores": cores,
                    "load1": None if load1 is None else round(load1, 2),
                    "load5": None if load5 is None else round(load5, 2),
                    "load15": None if load15 is None else round(load15, 2),
                },
                "gpu": {
                    "util_percent": (
                        None
                        if gpu_load_raw is None
                        else round(min(100.0, max(0.0, gpu_load_raw / 10.0)), 1)
                    ),
                    "clock_mhz": (
                        None if gpu_clock_hz is None else round(gpu_clock_hz / 1_000_000.0, 1)
                    ),
                },
                "services": services,
                "sampled_at_monotonic_ns": now_ns,
            }
            return self._latest
