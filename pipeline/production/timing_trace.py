from __future__ import annotations

import ctypes
import os
import threading
import time
from typing import Any

try:
    import resource
except ImportError:  # pragma: no cover - Windows
    resource = None  # type: ignore[assignment]


_sched_getcpu = None
if os.name == "posix":
    try:
        _sched_getcpu = ctypes.CDLL(None).sched_getcpu
        _sched_getcpu.argtypes = []
        _sched_getcpu.restype = ctypes.c_int
    except (AttributeError, OSError):
        _sched_getcpu = None


def _current_cpu() -> int | None:
    if _sched_getcpu is None:
        return None
    value = int(_sched_getcpu())
    return value if value >= 0 else None


def stage_marker(*, scheduler_detail: bool = False) -> dict[str, Any]:
    """Capture a cheap stage boundary marker on the calling thread.

    The three clocks are portable and always collected. Linux forensic runs can
    additionally record the native thread, current CPU, context switches, and
    faults without reading /proc on the measured thread.
    """

    marker: dict[str, Any] = {
        "wall_ns": time.perf_counter_ns(),
        "process_cpu_ns": time.process_time_ns(),
        "thread_cpu_ns": time.thread_time_ns(),
    }
    if not scheduler_detail:
        return marker

    marker["native_thread_id"] = threading.get_native_id()
    marker["cpu_core"] = _current_cpu()
    if resource is not None and hasattr(resource, "RUSAGE_THREAD"):
        usage = resource.getrusage(resource.RUSAGE_THREAD)
        marker.update(
            {
                "voluntary_context_switches": int(usage.ru_nvcsw),
                "involuntary_context_switches": int(usage.ru_nivcsw),
                "minor_faults": int(usage.ru_minflt),
                "major_faults": int(usage.ru_majflt),
            }
        )
    return marker
