from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path
import sys


MIB = 1024 * 1024


def _pressure_level(
    total_bytes: int,
    available_bytes: int,
    *,
    warning_bytes: int = 1024 * MIB,
    critical_bytes: int = 512 * MIB,
) -> str:
    if total_bytes <= 0:
        return "unknown"
    available_ratio = available_bytes / total_bytes
    if available_bytes < critical_bytes or available_ratio < 0.08:
        return "critical"
    if available_bytes < warning_bytes or available_ratio < 0.15:
        return "warning"
    return "normal"


def _linux_memory_snapshot(
    meminfo_path: Path = Path("/proc/meminfo"),
    status_path: Path = Path("/proc/self/status"),
    *,
    warning_bytes: int = 1024 * MIB,
    critical_bytes: int = 512 * MIB,
) -> dict[str, int | float | str | None]:
    values: dict[str, int] = {}
    for line in meminfo_path.read_text(encoding="utf-8").splitlines():
        name, _separator, raw_value = line.partition(":")
        fields = raw_value.strip().split()
        if fields:
            values[name] = int(fields[0]) * 1024

    total_bytes = values.get("MemTotal", 0)
    available_bytes = values.get("MemAvailable", values.get("MemFree", 0))
    swap_total_bytes = values.get("SwapTotal", 0)
    swap_free_bytes = values.get("SwapFree", 0)

    process_rss_bytes = None
    rss_anon_bytes = None
    rss_file_bytes = None
    rss_shmem_bytes = None
    vm_swap_bytes = None
    if status_path.exists():
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                process_rss_bytes = int(line.split()[1]) * 1024
            elif line.startswith("RssAnon:"):
                rss_anon_bytes = int(line.split()[1]) * 1024
            elif line.startswith("RssFile:"):
                rss_file_bytes = int(line.split()[1]) * 1024
            elif line.startswith("RssShmem:"):
                rss_shmem_bytes = int(line.split()[1]) * 1024
            elif line.startswith("VmSwap:"):
                vm_swap_bytes = int(line.split()[1]) * 1024

    pytorch_cuda_allocated_bytes = None
    pytorch_cuda_reserved_bytes = None
    pytorch_cuda_peak_allocated_bytes = None
    pytorch_cuda_peak_reserved_bytes = None
    torch = sys.modules.get("torch")
    try:
        if torch is not None and torch.cuda.is_available():
            # Keep nested allocator stats; memory_stats() uses a recursive closure that creates cyclic garbage.
            cuda_stats = torch.cuda.memory_stats_as_nested_dict()
            allocated = cuda_stats.get("allocated_bytes", {}).get("all", {})
            reserved = cuda_stats.get("reserved_bytes", {}).get("all", {})
            pytorch_cuda_allocated_bytes = allocated.get("current", 0)
            pytorch_cuda_reserved_bytes = reserved.get("current", 0)
            pytorch_cuda_peak_allocated_bytes = allocated.get("peak", 0)
            pytorch_cuda_peak_reserved_bytes = reserved.get("peak", 0)
    except Exception:
        pass

    payload = _memory_payload(
        total_bytes,
        available_bytes,
        swap_total_bytes,
        swap_free_bytes,
        process_rss_bytes,
        warning_bytes=warning_bytes,
        critical_bytes=critical_bytes,
    )
    payload["process_rss_anon_bytes"] = rss_anon_bytes
    payload["process_rss_file_bytes"] = rss_file_bytes
    payload["process_rss_shmem_bytes"] = rss_shmem_bytes
    payload["process_vm_swap_bytes"] = vm_swap_bytes
    payload["pytorch_cuda_allocated_bytes"] = pytorch_cuda_allocated_bytes
    payload["pytorch_cuda_reserved_bytes"] = pytorch_cuda_reserved_bytes
    payload["pytorch_cuda_peak_allocated_bytes"] = pytorch_cuda_peak_allocated_bytes
    payload["pytorch_cuda_peak_reserved_bytes"] = pytorch_cuda_peak_reserved_bytes
    return payload


def _windows_memory_snapshot(
    *,
    warning_bytes: int = 1024 * MIB,
    critical_bytes: int = 512 * MIB,
) -> dict[str, int | float | str | None]:
    class MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("length", ctypes.c_ulong),
            ("memory_load", ctypes.c_ulong),
            ("total_physical", ctypes.c_ulonglong),
            ("available_physical", ctypes.c_ulonglong),
            ("total_page_file", ctypes.c_ulonglong),
            ("available_page_file", ctypes.c_ulonglong),
            ("total_virtual", ctypes.c_ulonglong),
            ("available_virtual", ctypes.c_ulonglong),
            ("available_extended_virtual", ctypes.c_ulonglong),
        ]

    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("GlobalMemoryStatusEx failed")
    return _memory_payload(
        int(status.total_physical),
        int(status.available_physical),
        int(status.total_page_file),
        int(status.available_page_file),
        None,
        warning_bytes=warning_bytes,
        critical_bytes=critical_bytes,
    )


def _memory_payload(
    total_bytes: int,
    available_bytes: int,
    swap_total_bytes: int,
    swap_free_bytes: int,
    process_rss_bytes: int | None,
    *,
    warning_bytes: int = 1024 * MIB,
    critical_bytes: int = 512 * MIB,
) -> dict[str, int | float | str | None]:
    used_bytes = max(0, total_bytes - available_bytes)
    swap_used_bytes = max(0, swap_total_bytes - swap_free_bytes)
    return {
        "memory_total_bytes": total_bytes,
        "memory_available_bytes": available_bytes,
        "memory_used_bytes": used_bytes,
        "memory_available_ratio": (
            round(available_bytes / total_bytes, 4)
            if total_bytes > 0
            else None
        ),
        "swap_total_bytes": swap_total_bytes,
        "swap_used_bytes": swap_used_bytes,
        "process_rss_bytes": process_rss_bytes,
        "memory_pressure": _pressure_level(
            total_bytes,
            available_bytes,
            warning_bytes=warning_bytes,
            critical_bytes=critical_bytes,
        ),
    }


def system_memory_snapshot(
    *,
    warning_mib: int = 1024,
    critical_mib: int = 512,
) -> dict[str, int | float | str | None]:
    warning_bytes = int(warning_mib) * MIB
    critical_bytes = int(critical_mib) * MIB
    try:
        if Path("/proc/meminfo").exists():
            return _linux_memory_snapshot(
                warning_bytes=warning_bytes,
                critical_bytes=critical_bytes,
            )
        return _windows_memory_snapshot(
            warning_bytes=warning_bytes,
            critical_bytes=critical_bytes,
        )
    except Exception as exc:
        return {
            "memory_pressure": "unknown",
            "memory_error": f"{type(exc).__name__}: {exc}",
        }


@lru_cache(maxsize=8)
def _discover_thermal_zones(thermal_dir: Path) -> tuple[Path | None, Path | None]:
    cpu_path: Path | None = None
    gpu_path: Path | None = None
    if not thermal_dir.exists():
        return cpu_path, gpu_path
    for zone in thermal_dir.glob("thermal_zone*"):
        try:
            zone_type = (zone / "type").read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if zone_type == "cpu-thermal":
            cpu_path = zone / "temp"
        elif zone_type == "gpu-thermal":
            gpu_path = zone / "temp"
    return cpu_path, gpu_path


@lru_cache(maxsize=8)
def _discover_oc3_paths(hwmon_dir: Path) -> tuple[Path, ...]:
    if not hwmon_dir.exists():
        return ()
    return tuple(hwmon_dir.glob("hwmon*/oc3_event_cnt"))


@lru_cache(maxsize=8)
def _discover_cpufreq_paths(cpufreq_root: Path) -> tuple[tuple[Path, ...], tuple[Path, ...]]:
    if not cpufreq_root.exists():
        return (), ()
    return (
        tuple(cpufreq_root.glob("policy*/scaling_cur_freq")),
        tuple(cpufreq_root.glob("policy*/scaling_max_freq")),
    )


@lru_cache(maxsize=8)
def _discover_ina3221_rails(
    hwmon_root: Path,
) -> tuple[str | None, tuple[tuple[str, Path, Path], ...]]:
    if not hwmon_root.exists():
        return None, ()
    for device in hwmon_root.glob("hwmon*"):
        try:
            if (device / "name").read_text(encoding="utf-8").strip().casefold() != "ina3221":
                continue
        except OSError:
            continue
        rails: list[tuple[str, Path, Path]] = []
        for label_path in sorted(device.glob("in*_label")):
            channel_text = label_path.stem.removeprefix("in").removesuffix("_label")
            if not channel_text.isdigit():
                continue
            channel = int(channel_text)
            current_path = device / f"curr{channel}_input"
            voltage_path = device / f"in{channel}_input"
            if not (current_path.exists() and voltage_path.exists()):
                continue
            try:
                label = label_path.read_text(encoding="utf-8").strip()
            except OSError:
                continue
            if label:
                rails.append((label, current_path, voltage_path))
        if rails:
            return str(device), tuple(rails)
    return None, ()


@lru_cache(maxsize=2)
def _discover_first_existing_glob(patterns: tuple[str, ...]) -> Path | None:
    for pattern in patterns:
        for path in Path("/").glob(pattern.removeprefix("/")):
            try:
                int(path.read_text(encoding="utf-8").strip())
                return path
            except (OSError, ValueError):
                continue
    return None


def jetson_thermal_snapshot() -> dict[str, float | int | None]:
    """Read Jetson CPU/GPU thermal sensors and OC3 over-current counters."""
    cpu_temp: float | None = None
    gpu_temp: float | None = None
    oc3_count: int | None = None

    thermal_dir = Path("/sys/devices/virtual/thermal")
    cpu_path, gpu_path = _discover_thermal_zones(thermal_dir)
    if cpu_path is not None:
        try:
            cpu_temp = round(int(cpu_path.read_text(encoding="utf-8").strip()) / 1000.0, 1)
        except (OSError, ValueError):
            cpu_temp = None
    if gpu_path is not None:
        try:
            gpu_temp = round(int(gpu_path.read_text(encoding="utf-8").strip()) / 1000.0, 1)
        except (OSError, ValueError):
            gpu_temp = None

    hwmon_dir = Path("/sys/class/hwmon")
    oc_paths = _discover_oc3_paths(hwmon_dir)
    if oc_paths:
        oc_values: list[int] = []
        for oc_file in oc_paths:
            try:
                oc_values.append(int(oc_file.read_text(encoding="utf-8").strip()))
            except (OSError, ValueError):
                continue
        if oc_values:
            oc3_count = sum(oc_values)

    return {
        "cpu_temp_c": cpu_temp,
        "gpu_temp_c": gpu_temp,
        "oc3_count": oc3_count,
    }


def jetson_clock_snapshot(
    cpufreq_root: Path = Path("/sys/devices/system/cpu/cpufreq"),
) -> dict[str, int | None]:
    """Read active Jetson CPU/GPU/EMC rates without invoking tegrastats."""
    gpu_hz = _first_int(
        (
            Path("/sys/devices/platform/17000000.gpu/devfreq/17000000.gpu/cur_freq"),
            Path("/sys/class/devfreq/17000000.gpu/cur_freq"),
        )
    )
    emc_path = _discover_first_existing_glob(
        (
            "/sys/kernel/debug/bpmp/debug/clk/emc/rate",
            "/sys/class/devfreq/*memory-controller*/cur_freq",
        )
    )
    emc_hz = _first_int((emc_path,)) if emc_path is not None else None
    cur_paths, max_paths = _discover_cpufreq_paths(cpufreq_root)
    cpu_current = _path_int_values(cur_paths)
    cpu_maximum = _path_int_values(max_paths)
    return {
        "cpu_clock_khz": max(cpu_current) if cpu_current else None,
        "cpu_max_khz": max(cpu_maximum) if cpu_maximum else None,
        "gpu_clock_hz": gpu_hz,
        "emc_clock_hz": emc_hz,
    }


def jetson_power_snapshot(
    hwmon_root: Path = Path("/sys/class/hwmon"),
) -> dict[str, object]:
    """Read INA3221 rails; legacy board_power_w means module VDD_IN power.

    This is not adapter/whole-carrier power or an electrical spike waveform.
    """

    sensor, rail_paths = _discover_ina3221_rails(hwmon_root)
    if sensor is None or not rail_paths:
        return {}
    rails: dict[str, dict[str, float | int]] = {}
    for label, current_path, voltage_path in rail_paths:
        try:
            current_ma = int(current_path.read_text(encoding="utf-8").strip())
            voltage_mv = int(voltage_path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            continue
        rails[label] = {
            "voltage_mv": voltage_mv,
            "current_ma": current_ma,
            "power_w": round(voltage_mv * current_ma / 1_000_000.0, 4),
        }
    if rails:
        return {
            "sensor": sensor,
            "rails": rails,
            "board_power_w": (rails.get("VDD_IN") or {}).get("power_w"),
        }
    return {}


def _first_int(paths: tuple[Path, ...]) -> int | None:
    for path in paths:
        try:
            return int(path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            continue
    return None


def _path_int_values(paths) -> list[int]:
    values: list[int] = []
    for path in paths:
        try:
            values.append(int(path.read_text(encoding="utf-8").strip()))
        except (OSError, ValueError):
            continue
    return values


def system_uptime_seconds(
    uptime_path: Path = Path("/proc/uptime"),
) -> float | None:
    """Read host OS/system uptime in seconds."""
    try:
        if uptime_path.exists():
            fields = uptime_path.read_text(encoding="utf-8").strip().split()
            if fields:
                return round(float(fields[0]), 3)
    except Exception:
        pass
    if sys.platform == "win32":
        try:
            return round(ctypes.windll.kernel32.GetTickCount64() / 1000.0, 3)
        except Exception:
            pass
    return None


