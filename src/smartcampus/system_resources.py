from __future__ import annotations

import ctypes
from pathlib import Path


MIB = 1024 * 1024


def _pressure_level(total_bytes: int, available_bytes: int) -> str:
    if total_bytes <= 0:
        return "unknown"
    available_ratio = available_bytes / total_bytes
    if available_bytes < 512 * MIB or available_ratio < 0.08:
        return "critical"
    if available_bytes < 1024 * MIB or available_ratio < 0.15:
        return "warning"
    return "normal"


def _linux_memory_snapshot(
    meminfo_path: Path = Path("/proc/meminfo"),
    status_path: Path = Path("/proc/self/status"),
) -> dict[str, int | float | str | None]:
    values: dict[str, int] = {}
    for line in meminfo_path.read_text(encoding="utf-8").splitlines():
        name, _separator, raw_value = line.partition(":")
        fields = raw_value.strip().split()
        if fields:
            values[name] = int(fields[0]) * 1024

    process_rss_bytes = None
    if status_path.exists():
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                process_rss_bytes = int(line.split()[1]) * 1024
                break

    total_bytes = values.get("MemTotal", 0)
    available_bytes = values.get("MemAvailable", values.get("MemFree", 0))
    swap_total_bytes = values.get("SwapTotal", 0)
    swap_free_bytes = values.get("SwapFree", 0)

    # Detailed process RSS breakdown from /proc/self/status or /proc/self/smaps_rollup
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

    # PyTorch CUDA memory telemetry
    pytorch_cuda_allocated_bytes = None
    pytorch_cuda_reserved_bytes = None
    try:
        import torch
        if torch.cuda.is_available():
            pytorch_cuda_allocated_bytes = torch.cuda.memory_allocated()
            pytorch_cuda_reserved_bytes = torch.cuda.memory_reserved()
    except Exception:
        pass

    payload = _memory_payload(
        total_bytes,
        available_bytes,
        swap_total_bytes,
        swap_free_bytes,
        process_rss_bytes,
    )
    payload["process_rss_anon_bytes"] = rss_anon_bytes
    payload["process_rss_file_bytes"] = rss_file_bytes
    payload["process_rss_shmem_bytes"] = rss_shmem_bytes
    payload["process_vm_swap_bytes"] = vm_swap_bytes
    payload["pytorch_cuda_allocated_bytes"] = pytorch_cuda_allocated_bytes
    payload["pytorch_cuda_reserved_bytes"] = pytorch_cuda_reserved_bytes
    return payload


def _windows_memory_snapshot() -> dict[str, int | float | str | None]:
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
    )


def _memory_payload(
    total_bytes: int,
    available_bytes: int,
    swap_total_bytes: int,
    swap_free_bytes: int,
    process_rss_bytes: int | None,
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
        "memory_pressure": _pressure_level(total_bytes, available_bytes),
    }


def system_memory_snapshot() -> dict[str, int | float | str | None]:
    try:
        if Path("/proc/meminfo").exists():
            return _linux_memory_snapshot()
        return _windows_memory_snapshot()
    except Exception as exc:
        return {
            "memory_pressure": "unknown",
            "memory_error": f"{type(exc).__name__}: {exc}",
        }


def jetson_thermal_snapshot() -> dict[str, float | int | None]:
    """Read Jetson CPU/GPU thermal sensors and OC3 over-current counters."""
    cpu_temp: float | None = None
    gpu_temp: float | None = None
    oc3_count: int | None = None

    thermal_dir = Path("/sys/devices/virtual/thermal")
    if thermal_dir.exists():
        for zone in thermal_dir.glob("thermal_zone*"):
            try:
                zone_type = (zone / "type").read_text(encoding="utf-8").strip()
                raw_temp = int((zone / "temp").read_text(encoding="utf-8").strip())
                temp_c = round(raw_temp / 1000.0, 1)
                if zone_type == "cpu-thermal":
                    cpu_temp = temp_c
                elif zone_type == "gpu-thermal":
                    gpu_temp = temp_c
            except Exception:
                continue

    hwmon_dir = Path("/sys/class/hwmon")
    if hwmon_dir.exists():
        oc_values: list[int] = []
        for oc_file in hwmon_dir.glob("hwmon*/oc3_event_cnt"):
            try:
                oc_values.append(int(oc_file.read_text(encoding="utf-8").strip()))
            except Exception:
                continue
        if oc_values:
            oc3_count = sum(oc_values)

    return {
        "cpu_temp_c": cpu_temp,
        "gpu_temp_c": gpu_temp,
        "oc3_count": oc3_count,
    }


def trim_native_heap_probe() -> dict[str, float | bool]:
    """Diagnostic helper to test glibc malloc_trim(0) retention.

    Measures RSS before and after gc.collect() + malloc_trim(0).
    Returns before/after RSS in MiB and bytes released.
    """
    import gc
    import sys

    before_snap = system_memory_snapshot()
    rss_before_mb = (before_snap.get("process_rss_bytes") or 0) / MIB
    gc.collect()
    trimmed = False
    if sys.platform.startswith("linux"):
        try:
            _libc = ctypes.CDLL("libc.so.6", use_errno=True)
            _libc.malloc_trim.argtypes = [ctypes.c_size_t]
            _libc.malloc_trim.restype = ctypes.c_int
            trimmed = bool(_libc.malloc_trim(0))
        except Exception:
            pass
    after_snap = system_memory_snapshot()
    rss_after_mb = (after_snap.get("process_rss_bytes") or 0) / MIB
    released_mb = max(0.0, rss_before_mb - rss_after_mb)
    return {
        "rss_before_mb": round(rss_before_mb, 2),
        "rss_after_mb": round(rss_after_mb, 2),
        "released_mb": round(released_mb, 2),
        "trimmed": trimmed,
    }


def defragment_runtime_memory(only_if_pressure: bool = True) -> None:
    """Trigger Python garbage collection and PyTorch CUDA cache defragmentation.

    If only_if_pressure is True, empty_cache() is only invoked when system memory
    pressure is elevated ('warning' or 'critical') to avoid unnecessary GPU syncs.
    """
    import gc
    gc.collect()
    try:
        if not only_if_pressure:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            mem = system_memory_snapshot()
            if mem.get("memory_pressure") in ("warning", "critical"):
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    except Exception:
        pass

