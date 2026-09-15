"""Measure the production inference path on recorded dual-camera clips.

The live camera and enrollment services remain stopped while this runs. The
test uses the production ``UltralyticsBatchedByteTracker``,
``RecognitionPipeline``, and shared ``AdaFaceEmbedder`` in the same order as
``ProductionEngine``; only the camera-reader and display stages are omitted.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import replace
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import json
import os
import platform
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Iterator
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
PIPELINE_ROOT = ROOT / "pipeline"
SRC = PIPELINE_ROOT / "src"
for path in (ROOT, PIPELINE_ROOT, SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from smartcampus.runtime_env import configure_inference_process_environment  # noqa: E402

configure_inference_process_environment()

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from smartcampus.continuity import ContinuityOwner, ContinuityStream  # noqa: E402
from smartcampus.runtime.backends import create_face_embedder, create_person_tracker  # noqa: E402
from smartcampus.face.anti_spoof import MiniFasRunner  # noqa: E402
from smartcampus.face.scene_scanner import (  # noqa: E402
    FaceSceneTrack,
    LatestFaceSceneScanner,
    associate_faces_to_tracks,
)
from smartcampus.face.yunet import (  # noqa: E402
    DEFAULT_YUNET_MODEL_PATH,
    YuNetFaceDetector,
)
from smartcampus.face.pose_face_crop import (  # noqa: E402
    PoseFaceCalibration,
    PoseKeypointFaceEmbedder,
    ThreePointScrfdFaceEmbedder,
)
from smartcampus.person.rtmpose_topdown import (  # noqa: E402
    INSIDE_POSE_BOTTOM_EDGE_RATIO,
)
from smartcampus.person.ultralytics_tracker import prepare_detector_frame  # noqa: E402
from smartcampus.config import (  # noqa: E402
    available_runtime_artifact,
    load_config,
    preferred_runtime_artifact,
)
from smartcampus.runtime.inference_batch import (  # noqa: E402
    DEFERRED_ANTI_SPOOF_BATCH_SIZE,
    DEFERRED_FACE_SEARCH_BATCH_SIZE,
    DEFERRED_RECOGNITION_BATCH_SIZE,
    PRODUCTION_BATCH_EXECUTION_CONTRACT,
    RecognitionWorkScheduler,
    build_model_batch_contract,
    build_model_batch_input_manifest,
    pop_pending_anti_spoof_batch,
    pop_pending_face_search_batch,
    pop_pending_recognition_batch,
    process_model_batch,
    sha256_file,
    validate_model_batch_contract,
)
from smartcampus.runtime_provenance import (  # noqa: E402
    ArtifactSpec,
    build_runtime_provenance,
)
from smartcampus.config import load_production_config  # noqa: E402
from smartcampus.runtime.recognition import FaceSearchRequest, RecognitionPipeline  # noqa: E402
from smartcampus.timing_trace import stage_marker  # noqa: E402
from smartcampus.face.identity import EnrollmentRegistry, EnrollmentStore  # noqa: E402
from smartcampus.jetson_performance import (  # noqa: E402
    DEFAULT_HELPER,
    HELPER_ENV,
    JetsonPerformanceLease,
    is_jetson,
)
from smartcampus.system_resources import (  # noqa: E402
    jetson_clock_snapshot,
    jetson_power_snapshot,
    jetson_thermal_snapshot,
    system_memory_snapshot,
)
from pipeline.validation.continuity_rescue_replay_evidence import (  # noqa: E402
    ContinuityRescueReplayEvidence,
)


_JOURNAL_FAILURE_MARKERS = (
    "out of memory",
    "nvmap",
    "cuda error",
    "cublas_status_alloc_failed",
    "cudacachingallocator",
    "nvmapmemalloc",
    "fatal engine",
    "segmentation fault",
    "assertion",
    "traceback",
    "thermal thrott",
    "over.current",
    "usb.*reset",
    "uvc",
)


def _read_cpu_counters() -> dict[str, tuple[int, ...]]:
    """Read Linux per-CPU counters without adding a dependency on psutil."""
    path = Path("/proc/stat")
    if not path.exists():
        return {}
    counters: dict[str, tuple[int, ...]] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return {}
    for line in lines:
        fields = line.split()
        if not fields or fields[0] != "cpu":
            continue
        for field in fields[1:]:
            if not field.isdigit():
                break
        else:
            counters[fields[0]] = tuple(int(field) for field in fields[1:])
            continue
        break
    for line in lines:
        fields = line.split()
        if not fields or not fields[0].startswith("cpu") or fields[0] == "cpu":
            continue
        if not fields[0][3:].isdigit() or not all(field.isdigit() for field in fields[1:]):
            continue
        counters[fields[0]] = tuple(int(field) for field in fields[1:])
    return counters


def _cpu_utilization(
    previous: dict[str, tuple[int, ...]],
    current: dict[str, tuple[int, ...]],
) -> dict[str, float]:
    utilization: dict[str, float] = {}
    for name, values in current.items():
        old = previous.get(name)
        if old is None or len(values) < 5 or len(old) < 5:
            continue
        total_delta = sum(values) - sum(old)
        idle_delta = (values[3] + values[4]) - (old[3] + old[4])
        if total_delta <= 0:
            continue
        utilization[name] = round(
            max(0.0, min(100.0, (total_delta - idle_delta) * 100.0 / total_delta)),
            2,
        )
    return utilization


def _read_cpu_frequencies() -> dict[str, int]:
    frequencies: dict[str, int] = {}
    root = Path("/sys/devices/system/cpu")
    if not root.exists():
        return frequencies
    for path in root.glob("cpu[0-9]*/cpufreq/scaling_cur_freq"):
        try:
            frequencies[path.parents[1].name] = int(path.read_text(encoding="utf-8").strip()) * 1000
        except (OSError, ValueError):
            continue
    return frequencies


def _read_gpu_utilization() -> float | None:
    for path in (
        Path("/sys/devices/platform/17000000.gpu/devfreq/17000000.gpu/load"),
        Path("/sys/devices/platform/bus@0/17000000.gpu/load"),
        Path("/sys/class/devfreq/17000000.gpu/load"),
    ):
        try:
            value = float(path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            continue
        # Jetson devfreq load is commonly reported on a 0..1000 scale.
        if value > 100.0:
            value /= 10.0
        return round(max(0.0, min(100.0, value)), 2)
    return None


def _read_jetson_power(hwmon_root: Path = Path("/sys/class/hwmon")) -> dict[str, object]:
    return jetson_power_snapshot(hwmon_root)


def _cuda_allocator_snapshot() -> dict[str, int] | None:
    """Read selected PyTorch CUDA allocator counters without synchronizing kernels."""

    torch = sys.modules.get("torch")
    try:
        if torch is None or not torch.cuda.is_available():
            return None
        stats = torch.cuda.memory_stats()
    except Exception:
        return None
    keys = (
        "allocated_bytes.all.current",
        "active_bytes.all.current",
        "reserved_bytes.all.current",
        "inactive_split_bytes.all.current",
        "allocated_bytes.all.peak",
        "reserved_bytes.all.peak",
        "num_alloc_retries",
        "num_ooms",
    )
    return {
        key: int(stats[key])
        for key in keys
        if isinstance(stats.get(key), (int, float))
    }


def _read_process_io() -> dict[str, int] | None:
    path = Path("/proc/self/io")
    if not path.exists():
        return None
    values: dict[str, int] = {}
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            name, separator, raw = line.partition(":")
            if separator and raw.strip().isdigit():
                values[name.strip()] = int(raw.strip())
    except OSError:
        return None
    return values or None


def _read_process_cpu_ticks() -> int | None:
    path = Path("/proc/self/stat")
    if not path.exists():
        return None
    try:
        fields = path.read_text(encoding="utf-8").split()
        return int(fields[13]) + int(fields[14])
    except (OSError, IndexError, ValueError):
        return None


def _read_pressure_stall() -> dict[str, object]:
    """Read Linux PSI counters for CPU, memory, and I/O pressure."""

    output: dict[str, object] = {}
    root = Path("/proc/pressure")
    for resource in ("cpu", "memory", "io"):
        path = root / resource
        if not path.exists():
            continue
        resource_values: dict[str, object] = {}
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            fields = line.split()
            if not fields:
                continue
            metrics: dict[str, float | int] = {}
            for field in fields[1:]:
                name, separator, raw = field.partition("=")
                if not separator:
                    continue
                try:
                    metrics[name] = int(raw) if name == "total" else float(raw)
                except ValueError:
                    continue
            resource_values[fields[0]] = metrics
        output[resource] = resource_values
    return output


def _read_process_smaps_rollup() -> dict[str, int]:
    """Read proportional/private/shared process memory from Linux smaps_rollup."""

    path = Path("/proc/self/smaps_rollup")
    if not path.exists():
        return {}
    wanted = {
        "Rss",
        "Pss",
        "Pss_Anon",
        "Pss_File",
        "Pss_Shmem",
        "Shared_Clean",
        "Shared_Dirty",
        "Private_Clean",
        "Private_Dirty",
        "Swap",
        "Locked",
    }
    result: dict[str, int] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return result
    for line in lines:
        name, separator, raw = line.partition(":")
        if not separator or name not in wanted:
            continue
        fields = raw.strip().split()
        if fields and fields[0].isdigit():
            result[f"{name.lower()}_bytes"] = int(fields[0]) * 1024
    return result


def _read_vm_counters() -> dict[str, int]:
    """Read selected VM/fault/swap counters for memory-pressure correlation."""

    path = Path("/proc/vmstat")
    wanted = {
        "pgfault",
        "pgmajfault",
        "pswpin",
        "pswpout",
        "oom_kill",
        "compact_stall",
        "allocstall_dma",
        "allocstall_dma32",
        "allocstall_normal",
        "allocstall_movable",
    }
    result: dict[str, int] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return result
    for line in lines:
        fields = line.split()
        if len(fields) == 2 and fields[0] in wanted and fields[1].isdigit():
            result[fields[0]] = int(fields[1])
    return result


def _read_process_scheduler() -> dict[str, int | None]:
    """Read process scheduling/fault counters useful for tick-level correlation."""

    result: dict[str, int | None] = {
        "threads": None,
        "voluntary_context_switches": None,
        "nonvoluntary_context_switches": None,
        "minor_faults": None,
        "major_faults": None,
    }
    status_path = Path("/proc/self/status")
    try:
        for line in status_path.read_text(encoding="utf-8").splitlines():
            name, separator, raw = line.partition(":")
            if not separator:
                continue
            key = {
                "Threads": "threads",
                "voluntary_ctxt_switches": "voluntary_context_switches",
                "nonvoluntary_ctxt_switches": "nonvoluntary_context_switches",
            }.get(name)
            if key is not None:
                try:
                    result[key] = int(raw.strip().split()[0])
                except (IndexError, ValueError):
                    pass
    except OSError:
        pass
    stat_path = Path("/proc/self/stat")
    try:
        fields = stat_path.read_text(encoding="utf-8").split()
        result["minor_faults"] = int(fields[9])
        result["major_faults"] = int(fields[11])
    except (OSError, IndexError, ValueError):
        pass
    return result


def _read_system_scheduler() -> dict[str, int]:
    """Read system-wide scheduler counters from /proc/stat."""

    result: dict[str, int] = {}
    try:
        lines = Path("/proc/stat").read_text(encoding="utf-8").splitlines()
    except OSError:
        return result
    wanted = {"ctxt", "processes", "procs_running", "procs_blocked"}
    for line in lines:
        fields = line.split()
        if len(fields) >= 2 and fields[0] in wanted and fields[1].isdigit():
            result[fields[0]] = int(fields[1])
    return result


def _summary_values(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"min": None, "p50": None, "p95": None, "max": None, "mean": None}
    ordered = sorted(values)

    def percentile(fraction: float) -> float:
        index = round((len(ordered) - 1) * fraction)
        return round(ordered[max(0, min(len(ordered) - 1, index))], 3)

    return {
        "min": round(min(values), 3),
        "p50": percentile(0.50),
        "p95": percentile(0.95),
        "max": round(max(values), 3),
        "mean": round(statistics.fmean(values), 3),
    }


def _file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def _command_text(command: list[str], *, timeout: float = 3.0) -> str | None:
    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    value = result.stdout.strip()
    return value or None


class _TegraStatsCapture:
    """Keep optional raw tegrastats lines out of the inference loop."""

    def __init__(self, *, enabled: bool, max_lines: int = 2_000) -> None:
        self.enabled = enabled
        self.lines: deque[dict[str, object]] = deque(maxlen=max_lines)
        self._process: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if not self.enabled or shutil.which("tegrastats") is None:
            return
        try:
            self._process = subprocess.Popen(
                ["tegrastats", "--interval", "1000"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
        except OSError:
            self._process = None
            return
        self._thread = threading.Thread(target=self._read, name="profiler-tegrastats", daemon=True)
        self._thread.start()

    def _read(self) -> None:
        process = self._process
        if process is None or process.stdout is None:
            return
        for line in process.stdout:
            value = line.strip()
            if value:
                self.lines.append({"wall_time": time.time(), "line": value})

    def stop(self) -> dict[str, object]:
        process = self._process
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3.0)
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        return {
            "requested": self.enabled,
            "available": process is not None,
            "line_count": len(self.lines),
            "lines": list(self.lines),
        }


class _HostTelemetrySampler:
    """Sample host state asynchronously so instrumentation is not synchronous work."""

    def __init__(self, *, interval_seconds: float, max_samples: int = 10_000) -> None:
        self.interval_seconds = max(0.0, float(interval_seconds))
        self.samples: deque[dict[str, object]] = deque(maxlen=max_samples)
        self.started_at = 0.0
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._previous_cpu: dict[str, tuple[int, ...]] = {}
        self._previous_process_ticks: int | None = None
        self._previous_sample_at: float | None = None
        self._sample_count = 0
        self._slow_sample_every = (
            max(1, int(round(1.0 / self.interval_seconds)))
            if self.interval_seconds > 0.0
            else 1
        )

    def start(self) -> None:
        if self.interval_seconds <= 0.0:
            return
        self.started_at = time.perf_counter()
        self._sample()
        self._thread = threading.Thread(target=self._run, name="pipeline-profiler-telemetry", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        deadline = time.perf_counter()
        while not self._stop_event.is_set():
            deadline += self.interval_seconds
            if self._stop_event.wait(max(0.0, deadline - time.perf_counter())):
                break
            self._sample()
            if time.perf_counter() - deadline > max(0.25, self.interval_seconds * 4.0):
                deadline = time.perf_counter()

    def _sample(self) -> None:
        now = time.perf_counter()
        current_cpu = _read_cpu_counters()
        process_ticks = _read_process_cpu_ticks()
        process_cpu_pct = None
        if (
            process_ticks is not None
            and self._previous_process_ticks is not None
            and self._previous_sample_at is not None
        ):
            try:
                hz = float(os.sysconf("SC_CLK_TCK"))
            except (AttributeError, OSError, ValueError):
                hz = 100.0
            elapsed = max(0.001, now - self._previous_sample_at)
            process_cpu_pct = round(
                max(0.0, (process_ticks - self._previous_process_ticks) / hz / elapsed * 100.0),
                2,
            )
        try:
            load_average = os.getloadavg()
        except (AttributeError, OSError):
            load_average = None
        heavy_sample = self._sample_count % self._slow_sample_every == 0
        sample = {
            "sample_index": self._sample_count,
            "heavy_sample": heavy_sample,
            "sample_perf_counter_ns": time.perf_counter_ns(),
            "wall_time": time.time(),
            "elapsed_s": round(now - self.started_at, 6),
            "memory": system_memory_snapshot(),
            "thermal": jetson_thermal_snapshot(),
            "clocks": jetson_clock_snapshot(),
            "gpu_utilization_pct": _read_gpu_utilization(),
            "power": _read_jetson_power(),
            "cuda_allocator": _cuda_allocator_snapshot(),
            "cpu": {
                "utilization_pct_by_core": _cpu_utilization(self._previous_cpu, current_cpu),
                "frequency_hz_by_core": _read_cpu_frequencies(),
                "load_average": None if load_average is None else [round(value, 3) for value in load_average],
                "process_cpu_pct": process_cpu_pct,
            },
            "pressure": _read_pressure_stall(),
            "process_smaps_rollup": (
                _read_process_smaps_rollup() if heavy_sample else None
            ),
            "process_scheduler": _read_process_scheduler(),
            "system_scheduler": _read_system_scheduler(),
            "vm_counters": _read_vm_counters(),
            "process_io": _read_process_io(),
        }
        self.samples.append(sample)
        self._sample_count += 1
        self._previous_cpu = current_cpu
        self._previous_process_ticks = process_ticks
        self._previous_sample_at = now

    def stop(self) -> list[dict[str, object]]:
        if self._thread is None:
            return []
        self._stop_event.set()
        self._thread.join(timeout=max(3.0, self.interval_seconds + 1.0))
        self._sample()
        return list(self.samples)


class _GcPauseTrace:
    """Attribute GC pauses without changing collection policy or retaining objects."""

    def __init__(self) -> None:
        self.elapsed_ns = 0
        self._started_ns = 0

    def callback(self, phase: str, _info: dict[str, object]) -> None:
        if phase == "start":
            self._started_ns = time.perf_counter_ns()
        elif phase == "stop":
            self.elapsed_ns += time.perf_counter_ns() - self._started_ns


def _timeline_trace(
    markers: dict[str, dict[str, object]] | None,
    *,
    origin_wall_ns: int | None = None,
) -> dict[str, object] | None:
    """Convert stage boundary clocks into offsets and CPU-vs-wall segments."""

    if not markers:
        return None
    ordered = [
        (name, value)
        for name, value in markers.items()
        if isinstance(value, dict)
        and isinstance(value.get("wall_ns"), int)
        and isinstance(value.get("process_cpu_ns"), int)
        and isinstance(value.get("thread_cpu_ns"), int)
    ]
    if not ordered:
        return None
    base_wall_ns = int(origin_wall_ns if origin_wall_ns is not None else ordered[0][1]["wall_ns"])
    base_process_ns = int(ordered[0][1]["process_cpu_ns"])
    base_thread_ns = int(ordered[0][1]["thread_cpu_ns"])
    normalized = {
        name: {
            "wall_offset_ms": round((int(value["wall_ns"]) - base_wall_ns) / 1_000_000.0, 6),
            "process_cpu_offset_ms": round(
                (int(value["process_cpu_ns"]) - base_process_ns) / 1_000_000.0,
                6,
            ),
            "thread_cpu_offset_ms": round(
                (int(value["thread_cpu_ns"]) - base_thread_ns) / 1_000_000.0,
                6,
            ),
            "native_thread_id": value.get("native_thread_id"),
            "cpu_core": value.get("cpu_core"),
        }
        for name, value in ordered
    }
    segments: list[dict[str, object]] = []
    for (start_name, start), (end_name, end) in zip(ordered, ordered[1:]):
        wall_ms = (int(end["wall_ns"]) - int(start["wall_ns"])) / 1_000_000.0
        process_cpu_ms = (
            int(end["process_cpu_ns"]) - int(start["process_cpu_ns"])
        ) / 1_000_000.0
        thread_cpu_ms = (
            int(end["thread_cpu_ns"]) - int(start["thread_cpu_ns"])
        ) / 1_000_000.0
        def counter_delta(key: str) -> int | None:
            start_value = start.get(key)
            end_value = end.get(key)
            if isinstance(start_value, int) and isinstance(end_value, int):
                return end_value - start_value
            return None

        start_core = start.get("cpu_core")
        end_core = end.get("cpu_core")
        start_thread = start.get("native_thread_id")
        end_thread = end.get("native_thread_id")
        same_thread = (
            start_thread == end_thread
            if isinstance(start_thread, int) and isinstance(end_thread, int)
            else None
        )
        segments.append(
            {
                "from": start_name,
                "to": end_name,
                "wall_ms": round(wall_ms, 6),
                "process_cpu_ms": round(process_cpu_ms, 6),
                "thread_cpu_ms": round(thread_cpu_ms, 6),
                "process_cpu_per_wall": (
                    None if wall_ms <= 0.0 else round(process_cpu_ms / wall_ms, 4)
                ),
                "thread_cpu_per_wall": (
                    None if wall_ms <= 0.0 else round(thread_cpu_ms / wall_ms, 4)
                ),
                "native_thread_id": start_thread if same_thread else None,
                "cpu_core_start": start_core,
                "cpu_core_end": end_core,
                "cpu_migrated": (
                    start_core != end_core
                    if isinstance(start_core, int) and isinstance(end_core, int)
                    else None
                ),
                "voluntary_context_switches": counter_delta("voluntary_context_switches"),
                "involuntary_context_switches": counter_delta("involuntary_context_switches"),
                "minor_faults": counter_delta("minor_faults"),
                "major_faults": counter_delta("major_faults"),
                "gc_pause_ms": (
                    None if counter_delta("gc_elapsed_ns") is None
                    else round(counter_delta("gc_elapsed_ns") / 1_000_000.0, 6)
                ),
            }
        )
    return {
        "markers": normalized,
        "segments": segments,
    }


def _telemetry_summary(samples: list[dict[str, object]]) -> dict[str, object]:
    def series(path: tuple[str, ...]) -> list[float]:
        values: list[float] = []
        for sample in samples:
            value: object = sample
            for key in path:
                if not isinstance(value, dict):
                    value = None
                    break
                value = value.get(key)
            if isinstance(value, (int, float)):
                values.append(float(value))
        return values

    result: dict[str, object] = {
        "sample_count": len(samples),
        "memory_available_mib": _summary_values([value / (1024**2) for value in series(("memory", "memory_available_bytes"))]),
        "process_rss_mib": _summary_values([value / (1024**2) for value in series(("memory", "process_rss_bytes"))]),
        "process_smaps_rss_mib": _summary_values([value / (1024**2) for value in series(("process_smaps_rollup", "rss_bytes"))]),
        "process_pss_mib": _summary_values([value / (1024**2) for value in series(("process_smaps_rollup", "pss_bytes"))]),
        "process_private_dirty_mib": _summary_values([value / (1024**2) for value in series(("process_smaps_rollup", "private_dirty_bytes"))]),
        "process_shared_dirty_mib": _summary_values([value / (1024**2) for value in series(("process_smaps_rollup", "shared_dirty_bytes"))]),
        "process_rss_anon_mib": _summary_values([value / (1024**2) for value in series(("memory", "process_rss_anon_bytes"))]),
        "process_rss_file_mib": _summary_values([value / (1024**2) for value in series(("memory", "process_rss_file_bytes"))]),
        "process_rss_shmem_mib": _summary_values([value / (1024**2) for value in series(("memory", "process_rss_shmem_bytes"))]),
        "process_swap_mib": _summary_values([value / (1024**2) for value in series(("memory", "process_vm_swap_bytes"))]),
        "system_swap_used_mib": _summary_values([value / (1024**2) for value in series(("memory", "swap_used_bytes"))]),
        "cuda_allocated_mib": _summary_values([value / (1024**2) for value in series(("memory", "pytorch_cuda_allocated_bytes"))]),
        "cuda_reserved_mib": _summary_values([value / (1024**2) for value in series(("memory", "pytorch_cuda_reserved_bytes"))]),
        "cuda_peak_reserved_mib": _summary_values([value / (1024**2) for value in series(("memory", "pytorch_cuda_peak_reserved_bytes"))]),
        "cuda_inactive_split_mib": _summary_values([value / (1024**2) for value in series(("cuda_allocator", "inactive_split_bytes.all.current"))]),
        "gpu_utilization_pct": _summary_values(series(("gpu_utilization_pct",))),
        "board_power_w": _summary_values(series(("power", "board_power_w"))),
        "gpu_temp_c": _summary_values(series(("thermal", "gpu_temp_c"))),
        "cpu_temp_c": _summary_values(series(("thermal", "cpu_temp_c"))),
        "gpu_clock_hz": _summary_values([value / 1_000_000 for value in series(("clocks", "gpu_clock_hz"))]),
        "emc_clock_hz": _summary_values([value / 1_000_000 for value in series(("clocks", "emc_clock_hz"))]),
        "process_cpu_pct": _summary_values(series(("cpu", "process_cpu_pct"))),
    }
    per_core: dict[str, list[float]] = {}
    for sample in samples:
        cpu = sample.get("cpu")
        if not isinstance(cpu, dict):
            continue
        values = cpu.get("utilization_pct_by_core")
        if not isinstance(values, dict):
            continue
        for name, value in values.items():
            if isinstance(value, (int, float)):
                per_core.setdefault(str(name), []).append(float(value))
    result["cpu_utilization_pct_by_core"] = {
        name: _summary_values(values) for name, values in sorted(per_core.items())
    }
    oc3_values = [
        int(value)
        for sample in samples
        for value in [
            (sample.get("thermal") or {}).get("oc3_count")
            if isinstance(sample.get("thermal"), dict)
            else None
        ]
        if isinstance(value, int)
    ]
    result["oc3_start"] = oc3_values[0] if oc3_values else None
    result["oc3_end"] = oc3_values[-1] if oc3_values else None
    return result


def _journal_evidence(started_wall_time: float, ended_wall_time: float) -> dict[str, object]:
    if shutil.which("journalctl") is None:
        return {"available": False, "query_succeeded": False, "error": "journalctl unavailable"}
    try:
        result = subprocess.run(
            [
                "journalctl",
                "--since",
                f"@{started_wall_time:.3f}",
                "--until",
                f"@{ended_wall_time:.3f}",
                "--no-pager",
                "-o",
                "short-iso",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=10.0,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"available": True, "query_succeeded": False, "error": f"{type(exc).__name__}: {exc}"}
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    failures = [
        line
        for line in lines
        if any(marker in line.casefold() for marker in _JOURNAL_FAILURE_MARKERS)
    ][-100:]
    return {
        "available": True,
        "query_succeeded": result.returncode == 0,
        "line_count": len(lines),
        "failure_lines": failures,
        "stderr": result.stderr.strip() or None,
    }


def _runtime_metadata(
    args: argparse.Namespace,
    config: Any,
    source_embedder: Any,
    production_config: Any | None = None,
    anti_spoof_policy: Any | None = None,
) -> dict[str, object]:
    model_config = config.model
    model_path = Path(str(model_config.adaface_model_path))
    shared_execution_module = SRC / "smartcampus" / "runtime" / "inference_batch.py"
    has_full_runtime_contract = bool(
        production_config is not None
        and anti_spoof_policy is not None
        and getattr(args, "registry", None) is not None
    )
    yolo_model = getattr(model_config, "yolo_model", None)
    detector_runtime = (
        Path(
            preferred_runtime_artifact(
                yolo_model,
                getattr(model_config, "yolo_engine_path", None),
            )
        )
        if yolo_model is not None
        else None
    )
    topdown_pose_model = getattr(model_config, "topdown_pose_model", None)
    pose_runtime = (
        None
        if topdown_pose_model is None
        else Path(
            preferred_runtime_artifact(
                topdown_pose_model,
                getattr(model_config, "topdown_pose_engine_path", None),
            )
        )
    )
    adaface_runner = getattr(source_embedder, "_tensorrt_runner", None)
    adaface_engine = getattr(adaface_runner, "engine_path", None)
    if adaface_engine is None:
        adaface_engine = available_runtime_artifact(
            getattr(model_config, "adaface_engine_path", None)
        )

    recognition_policy = getattr(production_config, "recognition", None)
    anti_spoof_enabled = bool(getattr(anti_spoof_policy, "enabled", False))
    anti_spoof_runtime = str(getattr(anti_spoof_policy, "runtime", ""))
    anti_spoof_engine_required = bool(
        anti_spoof_enabled and anti_spoof_runtime == "tensorrt"
    )
    yunet_model = (
        Path(getattr(args, "yunet_model"))
        if getattr(args, "face_path", None) == "scene"
        else None
    )

    artifact_specs = [
        ArtifactSpec("config", args.config),
        ArtifactSpec(
            "registry",
            getattr(args, "registry", None),
            required=has_full_runtime_contract,
        ),
        ArtifactSpec(
            "tracker_config",
            getattr(model_config, "tracker", None),
            required=has_full_runtime_contract,
        ),
        ArtifactSpec(
            "detector_runtime",
            detector_runtime,
            required=has_full_runtime_contract,
        ),
        ArtifactSpec("pose_runtime", pose_runtime, required=pose_runtime is not None),
        ArtifactSpec("yunet_model", yunet_model, required=yunet_model is not None),
        ArtifactSpec("adaface_model", getattr(source_embedder, "model_path", model_path)),
        ArtifactSpec("adaface_engine", adaface_engine, required=adaface_engine is not None),
        ArtifactSpec(
            "pose_calibration",
            getattr(recognition_policy, "pose_calibration_path", None),
            required=False,
        ),
        ArtifactSpec(
            "anti_spoof_model",
            getattr(anti_spoof_policy, "model_path", None) if anti_spoof_enabled else None,
            required=anti_spoof_enabled,
        ),
        ArtifactSpec(
            "anti_spoof_engine",
            getattr(anti_spoof_policy, "engine_path", None)
            if anti_spoof_engine_required
            else None,
            required=anti_spoof_engine_required,
        ),
    ]
    for name, path, required in (
        ("detector_runtime_manifest", detector_runtime, False),
        ("pose_runtime_manifest", pose_runtime, False),
        ("adaface_engine_manifest", adaface_engine, adaface_engine is not None),
        (
            "anti_spoof_engine_manifest",
            getattr(anti_spoof_policy, "engine_path", None)
            if anti_spoof_engine_required
            else None,
            anti_spoof_engine_required,
        ),
    ):
        manifest_path = None
        if path is not None and Path(path).suffix.lower() == ".engine":
            engine_path = Path(path)
            manifest_path = engine_path.with_suffix(engine_path.suffix + ".json")
        artifact_specs.append(ArtifactSpec(name, manifest_path, required=bool(required)))

    runtime_provenance = build_runtime_provenance(
        source_root=SRC / "smartcampus",
        repo_root=ROOT,
        extra_source_files=(Path(__file__).resolve(),),
        artifacts=artifact_specs,
    )
    package_versions = {}
    for name in ("numpy", "opencv-python", "ultralytics", "torch", "onnxruntime-gpu"):
        version = _package_version(name)
        if version is not None:
            package_versions[name] = version
    return {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "pid": os.getpid(),
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "pipeline_execution_contract": PRODUCTION_BATCH_EXECUTION_CONTRACT,
        "git_commit": _command_text(["git", "rev-parse", "HEAD"]),
        "git_dirty": bool(_command_text(["git", "status", "--porcelain"])),
        "arguments": {key: str(value) for key, value in vars(args).items()},
        "config_sha256": _file_sha256(Path(args.config)),
        "config_path": str(args.config),
        "adaface_model_path": str(model_path),
        "adaface_model_sha256": _file_sha256(model_path),
        "face_detector_resident": getattr(source_embedder, "detector", None) is not None,
        "yunet_model_path": None if yunet_model is None else str(yunet_model),
        "yunet_model_sha256": None if yunet_model is None else _file_sha256(yunet_model),
        "benchmark_source_sha256": _file_sha256(Path(__file__).resolve()),
        "production_adapter_source_sha256": _file_sha256(
            SRC / "smartcampus" / "runtime" / "engine.py"
        ),
        "shared_execution_module_sha256": _file_sha256(shared_execution_module),
        "runtime_provenance": runtime_provenance,
        "embedding_backend": source_embedder.backend_id,
        "package_versions": package_versions,
    }


_GPU_PROFILE_CLOCK_MHZ = {
    "balanced": 612,
    "boosted": 816,
    "turbo": 918,
    "maxn-gpu": 1020,
}
_GPU_PROFILE_RANGES_MHZ = {
    "adaptive": (816, 918),
    "adaptive-wmark": (816, 918),
    "adaptive-ondemand": (816, 918),
}
_EMC_LOCK_PATH = Path("/sys/kernel/debug/bpmp/debug/clk/emc/mrq_rate_locked")
_CPUFREQ_ROOT = Path("/sys/devices/system/cpu/cpufreq")


def _performance_helper_values() -> dict[str, object]:
    """Read the active privileged profile without weakening debugfs permissions."""
    if not is_jetson():
        return {}
    configured = os.environ.get(HELPER_ENV, "").strip()
    helper = Path(configured) if configured else DEFAULT_HELPER
    try:
        completed = subprocess.run(
            ["sudo", "-n", str(helper), "status"],
            capture_output=True,
            check=False,
            text=True,
            timeout=4.0,
        )
        payload = json.loads(completed.stdout) if completed.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError):
        return {}
    values = payload.get("values") if isinstance(payload, dict) else None
    return values if isinstance(values, dict) else {}


def _read_gpu_profile_snapshot() -> dict[str, object]:
    clocks = jetson_clock_snapshot()
    helper_values = _performance_helper_values()
    raw_gpu_hz = clocks.get("gpu_clock_hz")
    raw_emc_hz = clocks.get("emc_clock_hz")
    if not isinstance(raw_gpu_hz, (int, float)):
        try:
            raw_gpu_hz = int(str(helper_values.get("gpu_min")))
        except (TypeError, ValueError):
            raw_gpu_hz = None
    if not isinstance(raw_emc_hz, (int, float)):
        try:
            raw_emc_hz = int(str(helper_values.get("emc_rate")))
        except (TypeError, ValueError):
            raw_emc_hz = None
    gpu_clock_mhz = (
        round(float(raw_gpu_hz) / 1_000_000.0)
        if isinstance(raw_gpu_hz, (int, float))
        else None
    )
    def helper_mhz(name: str) -> int | None:
        try:
            return round(int(str(helper_values.get(name))) / 1_000_000.0)
        except (TypeError, ValueError):
            return None

    gpu_min_mhz = helper_mhz("gpu_min")
    gpu_max_mhz = helper_mhz("gpu_max")
    emc_clock_mhz = (
        round(float(raw_emc_hz) / 1_000_000.0)
        if isinstance(raw_emc_hz, (int, float))
        else None
    )
    cpu_governors: dict[str, str] = {}
    cpu_max_mhz: dict[str, float] = {}
    cpu_current_mhz: dict[str, float] = {}
    for path in sorted(_CPUFREQ_ROOT.glob("policy*/scaling_governor")):
        try:
            cpu_governors[str(path)] = path.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        policy = path.parent
        for filename, target in (
            ("scaling_max_freq", cpu_max_mhz),
            ("scaling_cur_freq", cpu_current_mhz),
        ):
            frequency_path = policy / filename
            try:
                raw_khz = int(frequency_path.read_text(encoding="utf-8").strip())
            except (OSError, ValueError):
                continue
            target[str(policy)] = round(raw_khz / 1000.0, 3)
    helper_emc_lock = helper_values.get("emc_lock")
    if helper_emc_lock is not None:
        emc_locked: bool | None = str(helper_emc_lock).strip() == "1"
    else:
        try:
            emc_locked = _EMC_LOCK_PATH.read_text(encoding="utf-8").strip() == "1"
        except OSError:
            emc_locked = None
    helper_governors = helper_values.get("cpu_governors")
    if not cpu_governors and isinstance(helper_governors, dict):
        cpu_governors = {
            str(path): str(governor)
            for path, governor in helper_governors.items()
        }
    return {
        "gpu_clock_mhz": gpu_clock_mhz,
        "gpu_min_mhz": gpu_min_mhz,
        "gpu_max_mhz": gpu_max_mhz,
        "emc_clock_mhz": emc_clock_mhz,
        "emc_locked": emc_locked,
        "cpu_governors": cpu_governors,
        "cpu_max_mhz": cpu_max_mhz,
        "cpu_current_mhz": cpu_current_mhz,
    }


def _gpu_profile_reached(snapshot: dict[str, object], profile: str) -> bool:
    actual = snapshot.get("gpu_clock_mhz")
    if not isinstance(actual, (int, float)):
        return False
    if profile in _GPU_PROFILE_RANGES_MHZ:
        minimum_mhz, maximum_mhz = _GPU_PROFILE_RANGES_MHZ[profile]
        return (
            minimum_mhz <= float(actual) <= maximum_mhz
            and snapshot.get("gpu_min_mhz") == minimum_mhz
            and snapshot.get("gpu_max_mhz") == maximum_mhz
        )
    requested_clock_mhz = _GPU_PROFILE_CLOCK_MHZ[profile]
    return (
        float(actual) == float(requested_clock_mhz)
        and snapshot.get("gpu_min_mhz") == requested_clock_mhz
        and snapshot.get("gpu_max_mhz") == requested_clock_mhz
    )


def _record_gpu_profile_snapshot(
    state: dict[str, object],
    *,
    phase: str,
    snapshot: dict[str, object],
) -> bool:
    recorded = {
        "gpu_clock_mhz": snapshot.get("gpu_clock_mhz"),
        "gpu_min_mhz": snapshot.get("gpu_min_mhz"),
        "gpu_max_mhz": snapshot.get("gpu_max_mhz"),
        "emc_clock_mhz": snapshot.get("emc_clock_mhz"),
        "emc_locked": snapshot.get("emc_locked"),
        "cpu_governors": snapshot.get("cpu_governors", {}),
        "cpu_max_mhz": snapshot.get("cpu_max_mhz", {}),
        "cpu_current_mhz": snapshot.get("cpu_current_mhz", {}),
    }
    state[phase] = recorded
    reached = _gpu_profile_reached(recorded, str(state.get("requested_profile")))
    if phase == "timed_start":
        state.update(
            {
                "actual_profile": (
                    state.get("requested_profile") if reached else None
                ),
                "actual_clock_mhz": recorded["gpu_clock_mhz"],
                "clock_mhz_at_timed_start": recorded["gpu_clock_mhz"],
                "emc_clock_mhz": recorded["emc_clock_mhz"],
                "emc_locked": recorded["emc_locked"],
                "cpu_governors": recorded["cpu_governors"],
                "cpu_max_mhz": recorded["cpu_max_mhz"],
                "cpu_current_mhz_at_timed_start": recorded["cpu_current_mhz"],
                "reached_before_timed": reached,
                "emc_clock_mhz_at_timed_start": recorded["emc_clock_mhz"],
                "emc_locked_at_timed_start": recorded["emc_locked"],
                "cpu_governors_at_timed_start": recorded["cpu_governors"],
                "cpu_max_mhz_at_timed_start": recorded["cpu_max_mhz"],
            }
        )
    elif phase == "timed_end":
        state.update(
            {
                "clock_mhz_at_timed_end": recorded["gpu_clock_mhz"],
                "emc_clock_mhz_at_timed_end": recorded["emc_clock_mhz"],
                "emc_locked_at_timed_end": recorded["emc_locked"],
                "cpu_governors_at_timed_end": recorded["cpu_governors"],
                "cpu_max_mhz_at_timed_end": recorded["cpu_max_mhz"],
                "cpu_current_mhz_at_timed_end": recorded["cpu_current_mhz"],
                "reached_at_timed_end": reached,
            }
        )
    return reached


def _gpu_timed_interval_verified(state: dict[str, object]) -> bool:
    start = state.get("timed_start")
    end = state.get("timed_end")
    if not isinstance(start, dict) or not isinstance(end, dict):
        return False
    profile = state.get("requested_profile")
    if not isinstance(profile, str):
        return False
    if not _gpu_profile_reached(start, profile):
        return False
    if not _gpu_profile_reached(end, profile):
        return False
    if start.get("emc_locked") is not True or end.get("emc_locked") is not True:
        return False
    if not isinstance(start.get("emc_clock_mhz"), (int, float)):
        return False
    if not isinstance(end.get("emc_clock_mhz"), (int, float)):
        return False
    cpu_governors = start.get("cpu_governors")
    if not isinstance(cpu_governors, dict) or not cpu_governors:
        return False
    cpu_max_mhz = start.get("cpu_max_mhz")
    if not isinstance(cpu_max_mhz, dict) or not cpu_max_mhz:
        return False
    return (
        start.get("emc_clock_mhz") == end.get("emc_clock_mhz")
        and cpu_governors == end.get("cpu_governors")
        and cpu_max_mhz == end.get("cpu_max_mhz")
    )


def _wait_for_gpu_profile(
    performance_lease: JetsonPerformanceLease,
    *,
    profile: str,
    acquired: bool,
) -> dict[str, object]:
    requested_clock_mhz = _GPU_PROFILE_CLOCK_MHZ.get(profile)
    requested_range_mhz = _GPU_PROFILE_RANGES_MHZ.get(profile)
    state: dict[str, object] = {
        "requested_profile": profile,
        "requested_clock_mhz": requested_clock_mhz,
        "requested_range_mhz": requested_range_mhz,
        "actual_profile": None,
        "actual_clock_mhz": None,
        "clock_mhz_after_lease": None,
        "clock_mhz_at_timed_start": None,
        "clock_mhz_at_timed_end": None,
        "reached_before_timed": False,
        "reached_at_timed_end": False,
        "timed_interval_verified": False,
        "timed_start": None,
        "timed_end": None,
        "emc_clock_mhz": None,
        "emc_locked": None,
        "cpu_governors": {},
        "cpu_max_mhz": {},
        "verification": "unavailable",
    }
    if not is_jetson():
        state["reason"] = "GPU profile verification requires a Jetson target"
        return state
    if not acquired:
        state["reason"] = "Jetson performance lease was not acquired"
        return state
    deadline = time.monotonic() + 5.0
    last_snapshot: dict[str, object] = {}
    while time.monotonic() < deadline:
        last_snapshot = _read_gpu_profile_snapshot()
        if _gpu_profile_reached(last_snapshot, profile):
            state.update(
                {
                    "actual_profile": profile,
                    "actual_clock_mhz": last_snapshot.get("gpu_clock_mhz"),
                    "clock_mhz_after_lease": last_snapshot.get("gpu_clock_mhz"),
                    "emc_clock_mhz": last_snapshot.get("emc_clock_mhz"),
                    "emc_locked": last_snapshot.get("emc_locked"),
                    "cpu_governors": last_snapshot.get("cpu_governors", {}),
                    "cpu_max_mhz": last_snapshot.get("cpu_max_mhz", {}),
                    "verification": "reached",
                    "after_lease": last_snapshot,
                }
            )
            return state
        time.sleep(0.1)
    state.update(
        {
            "actual_clock_mhz": last_snapshot.get("gpu_clock_mhz"),
            "clock_mhz_after_lease": last_snapshot.get("gpu_clock_mhz"),
            "emc_clock_mhz": last_snapshot.get("emc_clock_mhz"),
            "emc_locked": last_snapshot.get("emc_locked"),
            "cpu_governors": last_snapshot.get("cpu_governors", {}),
            "cpu_max_mhz": last_snapshot.get("cpu_max_mhz", {}),
            "after_lease": last_snapshot,
            "reason": "requested GPU clock was not observed",
        }
    )
    return state


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


class _ReservoirSamples:
    """Bounded deterministic reservoir for long-running benchmark metrics."""

    def __init__(self, capacity: int, *, seed: int) -> None:
        self.capacity = max(1, capacity)
        self.values: list[float] = []
        self.seen = 0
        self._random = random.Random(seed)

    def append(self, value: float) -> None:
        self.seen += 1
        if len(self.values) < self.capacity:
            self.values.append(value)
            return
        index = self._random.randrange(self.seen)
        if index < self.capacity:
            self.values[index] = value

    def __iter__(self) -> Iterator[float]:
        return iter(self.values)

    def __len__(self) -> int:
        return len(self.values)


def _percentile(values: _ReservoirSamples, percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = round((len(ordered) - 1) * percentile / 100.0)
    return float(ordered[max(0, min(len(ordered) - 1, index))])


def _summary(values: _ReservoirSamples) -> dict[str, float | int | None]:
    return {
        "count": values.seen,
        "p50_ms": _percentile(values, 50.0),
        "p90_ms": _percentile(values, 90.0),
        "p95_ms": _percentile(values, 95.0),
        "p99_ms": _percentile(values, 99.0),
        "max_ms": max(values) if values else None,
        "mean_ms": statistics.fmean(values) if values else None,
    }


def _value_summary(values: _ReservoirSamples) -> dict[str, float | int | None]:
    """Summarize dimensionless values without misleading ``*_ms`` field names."""
    return {
        "count": values.seen,
        "p50": _percentile(values, 50.0),
        "p90": _percentile(values, 90.0),
        "p95": _percentile(values, 95.0),
        "p99": _percentile(values, 99.0),
        "max": max(values) if values else None,
        "mean": statistics.fmean(values) if values else None,
    }


def _read_sampled(capture: cv2.VideoCapture, sample_every: int, *, loop: bool):
    def advance() -> bool:
        if capture.grab():
            return True
        if not loop or not capture.set(cv2.CAP_PROP_POS_FRAMES, 0):
            return False
        return capture.grab()

    for _ in range(max(0, sample_every - 1)):
        if not advance():
            return False, None
    ok, frame = capture.read()
    if ok:
        return True, frame
    if not loop or not capture.set(cv2.CAP_PROP_POS_FRAMES, 0):
        return False, None
    return capture.read()


def _duration_normalized_follower_index(
    master_index: int,
    master_frames: int,
    follower_frames: int,
) -> int:
    if master_frames <= 1 or follower_frames <= 1:
        return 0
    return round(
        master_index * (follower_frames - 1) / max(1, master_frames - 1)
    )


def _read_indexed_frame(capture: cv2.VideoCapture, target_index: int):
    """Read a monotonically increasing target frame without random seeking."""
    current = int(capture.get(cv2.CAP_PROP_POS_FRAMES))
    if current < 0:
        current = 0
    if target_index < current:
        if not capture.set(cv2.CAP_PROP_POS_FRAMES, target_index):
            return False, None
        current = target_index
    while current < target_index:
        if not capture.grab():
            return False, None
        current += 1
    return capture.read()


def _video_metadata(path: Path, capture: cv2.VideoCapture) -> dict[str, object]:
    frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    fps = capture.get(cv2.CAP_PROP_FPS)
    width = capture.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
    return {
        "path": str(path),
        "sha256": _file_sha256(path),
        "bytes": path.stat().st_size if path.is_file() else None,
        "width": None if width <= 0 else int(round(width)),
        "height": None if height <= 0 else int(round(height)),
        "native_fps": None if fps <= 0 else round(float(fps), 3),
        "native_frame_count": None if frame_count <= 0 else int(round(frame_count)),
        "duration_seconds": (
            None
            if frame_count <= 0 or fps <= 0
            else round(float(frame_count / fps), 3)
        ),
    }


def _serialize_tracker_track(track: Any) -> dict[str, object]:
    """Keep pair-log tracker evidence independent from face-ID diagnostics.

    Passage feature replay consumes SFSORT association certainty directly from
    ``PersonTrack``.  Persist those fields beside the ordinary box/pose fields
    so a profiler pair log is a complete tracker-boundary artifact and does not
    need ``--target-label`` merely to recover association metadata later.
    """

    return {
        "track_id": int(track.track_id),
        "bbox": [int(value) for value in track.bbox],
        "confidence": round(float(track.confidence), 5),
        "pose_direction": getattr(track, "pose_direction", None),
        "pose_keypoints": getattr(track, "pose_keypoints", None),
        "association_stage": getattr(track, "association_stage", None),
        "association_cost": getattr(track, "association_cost", None),
        "association_margin": getattr(track, "association_margin", None),
        "association_reciprocal": getattr(track, "association_reciprocal", None),
    }


def _assert_engine_stopped() -> None:
    """Prevent a second CUDA/model owner from exhausting Jetson memory."""
    if not Path("/run/systemd/system").exists():
        return
    try:
        result = subprocess.run(
            ["systemctl", "--user", "is-active", "--quiet", "smartcampus-engine.service"],
            check=False,
            timeout=3.0,
        )
    except (OSError, subprocess.TimeoutExpired):
        return
    if result.returncode == 0:
        raise RuntimeError(
            "smartcampus-engine.service is active. Stop it before running this "
            "offline benchmark so two CUDA/model owners do not compete for Jetson memory."
        )


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark the deployed detector and face-recognition pipeline on two clips."
    )
    parser.add_argument("video_a", type=Path)
    parser.add_argument("video_b", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument(
        "--detector-model",
        type=Path,
        help="Optional detector override for an intentional replay comparison.",
    )
    parser.add_argument(
        "--detector-task",
        choices=("detect", "pose"),
        help="Optional detector task override paired with --detector-model.",
    )
    parser.add_argument(
        "--tracker-config",
        type=Path,
        help=(
            "Optional tracker YAML override for a controlled comparison. The "
            "detector and recognition path remain unchanged."
        ),
    )
    parser.add_argument(
        "--passage-ground-truth",
        type=Path,
        help=(
            "Optional labelled passage JSON. When supplied, replay also runs the "
            "production passage/occupancy logic and scores confirmed events."
        ),
    )
    parser.add_argument(
        "--passage",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Override production passage execution. By default replay follows passage.enabled "
            "from the supplied production config; --passage is accepted only when that config "
            "also enables passage, while --no-passage always disables it."
        ),
    )
    parser.add_argument(
        "--passage-successor-model",
        type=Path,
        help=(
            "Optional feature-only PassageNet checkpoint to run as a replay shadow. "
            "It consumes the shared continuity/SceneFeatureStream path and never changes "
            "the production V32 passage decision."
        ),
    )
    parser.add_argument(
        "--topdown-pose-model",
        type=Path,
        help=(
            "Optional RTMPose ONNX model layered on the canonical detect/tracker adapter. "
            "When set, --detector-task must resolve to detect."
        ),
    )
    parser.add_argument(
        "--topdown-pose-input",
        nargs=2,
        type=int,
        metavar=("WIDTH", "HEIGHT"),
        default=None,
        help="Optional top-down pose input override; defaults to the loaded production config.",
    )
    parser.add_argument(
        "--topdown-detect-every",
        type=int,
        choices=tuple(range(1, 7)),
        default=None,
        help="Optional detector cadence override; defaults to the loaded production config.",
    )
    parser.add_argument(
        "--topdown-pose-schedule",
        choices=("all", "skip"),
        default=None,
        help="Optional RTMPose schedule override; defaults to the loaded production config.",
    )
    parser.add_argument(
        "--topdown-pose-cache-frames",
        type=int,
        default=None,
        help="Optional pose-cache override; defaults to the loaded production config.",
    )
    parser.add_argument(
        "--topdown-adaptive-confirm",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Optional adaptive-confirm override; defaults to the loaded production config.",
    )
    parser.add_argument(
        "--target-label",
        help="Expected identity label for positive face-ID accounting (for example, Phanith).",
    )
    parser.add_argument(
        "--max-identity-observations",
        type=int,
        default=100_000,
        help="Bound the optional per-snapshot identity timeline retained in the report.",
    )
    parser.add_argument("--sample-fps", type=float, default=30.0)
    parser.add_argument(
        "--pair-alignment",
        choices=("sequential", "duration-normalized"),
        default="sequential",
        help=(
            "How to pair the two recorded streams. duration-normalized keeps video A "
            "as the master timeline and maps video B by normalized frame position; "
            "use this for legacy doorway captures without sync.json."
        ),
    )
    parser.add_argument("--warmup-pairs", type=int, default=15)
    parser.add_argument("--max-pairs", type=int, default=180)
    parser.add_argument(
        "--max-retained-samples",
        type=int,
        default=20_000,
        help="Bound each timing reservoir so long soaks do not grow with pair count.",
    )
    parser.add_argument("--loop", action="store_true", help="Loop each clip until --max-pairs is reached.")
    parser.add_argument(
        "--face-path",
        choices=("production", "scrfd", "three-point-scrfd", "pose", "hybrid", "scene"),
        default="production",
        help=(
            "Face candidate path: production derives the deployed path from the "
            "production config; otherwise choose SCRFD, three-point "
            "alignment control; pose-keypoint crop; pose with SCRFD fallback; "
            "or one latest-only YuNet scene scan over current face-eligible people."
        ),
    )
    parser.add_argument(
        "--face-scan-hz",
        type=float,
        default=10.0,
        help="Scene-path scan cadence per camera. Work remains latest-only and no-wait.",
    )
    parser.add_argument(
        "--face-scan-max-edge",
        type=int,
        default=320,
        help="Maximum YuNet detector input edge for the dynamic scene crop.",
    )
    parser.add_argument(
        "--yunet-model",
        type=Path,
        default=DEFAULT_YUNET_MODEL_PATH,
        help="YuNet ONNX artifact used by --face-path scene.",
    )
    parser.add_argument(
        "--deferred-face-search",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Queue SCRFD track crops and run face detection as a bounded ancillary batch "
            "instead of synchronously inside process_model_batch. Valid only with "
            "--face-path scrfd."
        ),
    )
    parser.add_argument(
        "--topdown-pose",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Validation-only switch for the shared top-down pose stage. Use "
            "--no-topdown-pose to measure a genuinely pose-free detector/tracker/face path "
            "without changing production config.json."
        ),
    )
    parser.add_argument(
        "--gpu-profile",
        choices=(
            "balanced", "boosted", "adaptive", "adaptive-wmark", "adaptive-ondemand", "turbo",
            "maxn-gpu",
        ),
        default="turbo",
        help=(
            "Requested Jetson GPU clock profile: balanced targets 612 MHz, boosted "
            "targets 816 MHz; adaptive variants scale inside 816-918 MHz; turbo locks "
            "918 MHz; maxn-gpu locks the "
            "MAXN_SUPER-only 1020 MHz point. "
            "Experimental profiles remain guarded by OC3/power/thermal rollback."
        ),
    )
    parser.add_argument(
        "--cpu-max-khz",
        type=int,
        default=1_497_600,
        help="Benchmark CPU maximum-frequency ceiling while the reversible lease is active.",
    )
    parser.add_argument(
        "--pose-min-confidence",
        type=float,
        default=0.45,
        help="Minimum confidence for pose nose and eye keypoints in pose/hybrid paths.",
    )
    parser.add_argument(
        "--pose-min-eye-span-ratio",
        type=float,
        default=0.025,
        help="Minimum inter-eye span as a fraction of the tracked person width.",
    )
    parser.add_argument(
        "--pose-max-nose-offset-ratio",
        type=float,
        default=None,
        help="Optional frontal gate; rejected pose candidates can fall back to SCRFD.",
    )
    parser.add_argument(
        "--pose-max-calibration-disagreement-ratio",
        type=float,
        default=None,
        help="Optional direct-vs-calibrated landmark disagreement gate.",
    )
    parser.add_argument(
        "--calibration-json",
        type=Path,
        help="Optional held-out diagnostic pose-to-five-point calibration JSON.",
    )
    parser.add_argument(
        "--deferred-recognition-batch-size",
        type=int,
        default=DEFERRED_RECOGNITION_BATCH_SIZE,
        help=(
            "Deferred pose-face AdaFace batch size used after each production-order model batch. "
            "The default matches the live engine B2 scheduler; use 0 only to disable the simulated live drain."
        ),
    )
    parser.add_argument(
        "--anti-spoof",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Validation-only PAD override. By default replay follows anti_spoof.enabled "
            "from the production config without modifying config.json."
        ),
    )
    parser.add_argument(
        "--anti-spoof-mode",
        choices=("shadow", "enforce"),
        default=None,
        help="Validation-only PAD policy override; defaults to production config.",
    )
    parser.add_argument(
        "--anti-spoof-runtime",
        choices=("cpu", "tensorrt"),
        default=None,
        help="Validation-only MiniFAS runtime override for CPU/GPU comparison.",
    )
    parser.add_argument(
        "--anti-spoof-max-batch-size",
        type=int,
        choices=(1, 2, 3, 4),
        default=None,
        help=(
            "Validation-only PAD batch cap. The live scheduler still runs at most one "
            "ancillary call per opportunity and never waits to fill the selected batch."
        ),
    )
    parser.add_argument(
        "--max-face-attempts-per-batch",
        type=int,
        default=0,
        help=(
            "Benchmark-only bound on direct face candidate attempts across both "
            "streams; zero leaves the experimental replay path unbounded."
        ),
    )
    parser.add_argument(
        "--scene-name",
        default="unlabelled",
        help="Human-readable workload label stored in the report (for example easy-empty or hard-entry).",
    )
    parser.add_argument(
        "--scene-class",
        choices=("easy", "hard", "mixed", "unlabelled"),
        default="unlabelled",
        help="Workload class used when comparing reports; this does not change pipeline behavior.",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Enable the opt-in host telemetry sampler and write a bounded per-pair JSONL trace.",
    )
    parser.add_argument(
        "--telemetry-interval",
        type=float,
        default=0.0,
        help=(
            "Asynchronous resource-correlation interval in seconds; zero disables telemetry. "
            "Per-cycle stage wall/process/thread CPU clocks are recorded separately in the pair trace."
        ),
    )
    parser.add_argument(
        "--max-telemetry-samples",
        type=int,
        default=10_000,
        help="Bound retained host telemetry samples for long profile runs.",
    )
    parser.add_argument(
        "--pair-log",
        type=Path,
        help="Optional JSONL path for bounded per-pair stage/resource records.",
    )
    parser.add_argument(
        "--max-recorded-pairs",
        type=int,
        default=50_000,
        help="Bound the number of per-pair records written to --pair-log.",
    )
    parser.add_argument(
        "--pair-log-flush-every",
        type=int,
        default=32,
        help="Flush the diagnostic pair log after this many records; the run-end record always flushes.",
    )
    parser.add_argument(
        "--tegrastats",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Capture raw one-second tegrastats lines when the Jetson command is available.",
    )
    parser.add_argument(
        "--performance-lease",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Use the reversible production Jetson clock lease during replay; "
            "disable only for an intentional DVFS comparison."
        ),
    )
    parser.add_argument(
        "--require-gpu-profile",
        action="store_true",
        help="Fail closed unless the requested GPU profile is verified for sensitivity evidence.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "output" / "validation" / "production_replay.json",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Save the full JSON report but print only a compact experiment summary.",
    )
    args = parser.parse_args()
    if args.profile:
        if args.telemetry_interval <= 0.0:
            args.telemetry_interval = 0.05
        if args.pair_log is None:
            args.pair_log = args.output.with_suffix(".pairs.jsonl")
    if args.telemetry_interval < 0.0:
        parser.error("--telemetry-interval cannot be negative")
    if args.pair_alignment == "duration-normalized" and args.loop:
        parser.error("--pair-alignment duration-normalized does not support --loop")
    if args.pair_alignment == "duration-normalized" and args.sample_fps > 0.0:
        parser.error(
            "--pair-alignment duration-normalized currently requires --sample-fps 0 "
            "so every master frame is evaluated."
        )
    if args.deferred_recognition_batch_size < 0:
        parser.error("--deferred-recognition-batch-size cannot be negative")
    if args.topdown_pose_cache_frames is not None and args.topdown_pose_cache_frames < 0:
        parser.error("--topdown-pose-cache-frames cannot be negative")
    if args.topdown_pose is False and args.topdown_pose_model is not None:
        parser.error("--no-topdown-pose cannot be combined with --topdown-pose-model")
    if args.topdown_pose_model is not None and args.detector_task not in {None, "detect"}:
        parser.error("--topdown-pose-model requires --detector-task detect")
    if args.deferred_face_search and args.face_path != "scrfd":
        parser.error("--deferred-face-search requires --face-path scrfd")
    if args.passage_successor_model is not None and not args.passage_successor_model.is_file():
        parser.error(f"--passage-successor-model not found: {args.passage_successor_model}")
    if args.face_scan_hz <= 0.0:
        parser.error("--face-scan-hz must be positive")
    if args.face_scan_max_edge <= 0:
        parser.error("--face-scan-max-edge must be positive")
    if (
        args.max_telemetry_samples <= 0
        or args.max_recorded_pairs < 0
        or args.pair_log_flush_every <= 0
    ):
        parser.error(
            "telemetry and pair-log bounds must be positive, with max recorded pairs non-negative"
        )
    return args


def run(args: argparse.Namespace) -> dict[str, object]:
    """Run the replay under the same reversible clock lease as production."""

    _assert_engine_stopped()
    performance_lease = JetsonPerformanceLease(
        enabled=bool(args.performance_lease),
        initial_gpu_profile=args.gpu_profile,
        cpu_max_khz=args.cpu_max_khz,
    )
    verification_required = bool(args.performance_lease) or bool(
        getattr(args, "require_gpu_profile", False)
    )
    performance_lease_acquired = performance_lease.acquire()
    try:
        args.performance_lease_acquired = bool(performance_lease_acquired)
        args.gpu_profile_state = _wait_for_gpu_profile(
            performance_lease,
            profile=args.gpu_profile,
            acquired=performance_lease_acquired,
        )
        args.gpu_profile_verification_required = verification_required
        args.gpu_profile_state["verification_required"] = verification_required
        if (
            is_jetson()
            and verification_required
            and args.gpu_profile_state.get("verification") != "reached"
        ):
            raise RuntimeError(
                "requested GPU profile was not reached before timed inference: "
                f"{args.gpu_profile_state}"
            )
        return _run_pipeline(args)
    finally:
        performance_lease.release()


def _resolve_face_path(
    requested_face_path: str,
    production_config: Any,
) -> str:
    if requested_face_path != "production":
        return requested_face_path
    return str(production_config.recognition.face_path_mode)


def _resolve_passage_enabled(
    requested: bool | None,
    production_config: Any,
) -> bool:
    """Resolve replay passage execution without silently overriding production config."""

    configured = bool(production_config.passage.enabled)
    if requested is None:
        return configured
    if requested is False:
        return False
    if not configured:
        raise RuntimeError(
            "--passage requested but the supplied production config has passage.enabled=false; "
            "use an explicit passage-enabled test config for historical/final-stage passage work"
        )
    return True


def _load_passage_successor(path: Path | None) -> Any | None:
    if path is None:
        return None
    from smartcampus.passage.model import load_passage_model

    return load_passage_model(path)


def _new_passage_successor_runtime(loaded: Any | None) -> Any | None:
    if loaded is None:
        return None
    from smartcampus.passage.model import PassageModelRuntime

    return PassageModelRuntime(loaded)


def _new_passage_feature_stream(
    *,
    passage_enabled: bool,
    successor_loaded: Any | None,
) -> Any | None:
    if not passage_enabled and successor_loaded is None:
        return None
    from smartcampus.passage.features import SceneFeatureStream

    if successor_loaded is None:
        return SceneFeatureStream()
    return SceneFeatureStream(
        sample_hz=successor_loaded.config.sample_hz,
        history_ms=successor_loaded.config.history_ms,
        config=successor_loaded.config.scene_features,
    )


def _observe_passage_feature(
    stream: Any | None,
    continuity_update: Any,
    *,
    timestamp_ms: float,
) -> Any | None:
    if stream is None:
        return None
    from smartcampus.passage.features import scene_frame_from_continuity

    return stream.observe(
        scene_frame_from_continuity(continuity_update, timestamp_ms=float(timestamp_ms))
    )


def _new_passage_replay(production_config: Any) -> tuple[Any | None, Any | None]:
    """Construct the frozen passage runtime only after passage is explicitly enabled."""

    policy = production_config.passage
    if not policy.enabled:
        return None, None
    from smartcampus.passage.logic import HandoffZone
    from smartcampus.passage.v30_runtime import V30PassageRuntime

    runtime = V30PassageRuntime(
        zones={
            role: HandoffZone(*values)
            for role, values in policy.handoff_zones.items()
        },
        shadow_only=policy.shadow_only,
        run_id="production-replay",
    )
    return runtime, runtime.reconciler


def _new_body_reid_model(production_config: Any) -> Any | None:
    """Construct the optional learned body-ReID model only when configured."""

    policy = production_config.body_reid
    if not policy.enabled:
        return None
    if not policy.engine_path or not policy.model_path:
        raise RuntimeError("enabled production body ReID requires model and engine artifacts")
    from smartcampus.person.personvit_tensorrt import TensorRTPersonViT

    return TensorRTPersonViT(
        policy.engine_path,
        policy.model_path,
    )


def _new_body_reid_queue(
    production_config: Any,
    *,
    passage_enabled: bool = False,
) -> Any | None:
    """Mirror the live bounded latest-only body-ReID scheduler.

    Frozen V32 temporarily remains the sole PersonViT scheduler when passage is
    enabled. It publishes the exact embeddings it already needs into the shared
    continuity owner, so starting this queue as well would duplicate inference.
    """

    policy = production_config.body_reid
    if not policy.enabled or passage_enabled:
        return None
    from smartcampus.person.body_reid import BodyReidQueue

    return BodyReidQueue(
        refresh_ms=policy.refresh_ms,
        max_request_age_ms=policy.max_request_age_ms,
        max_pending=policy.max_pending,
    )


def _service_replay_body_reid(
    queue: Any | None,
    model: Any | None,
    continuity: ContinuityOwner | None,
    *,
    now_ms: float,
    max_batch_size: int,
    allow: bool = True,
) -> dict[str, object]:
    """Run one live-parity body-ReID slack unit without waiting to fill a batch."""

    pending_before = 0 if queue is None else queue.pending_count
    result: dict[str, object] = {
        "batch_size": 0,
        "elapsed_ms": 0.0,
        "pending_before": pending_before,
        "pending_after": pending_before,
        "published": 0,
        "skipped_for_higher_priority_work": bool(not allow and pending_before),
    }
    if not allow or queue is None or model is None or continuity is None:
        return result
    requests = queue.pop_batch(now_ms=float(now_ms), max_batch_size=int(max_batch_size))
    if not requests:
        result["pending_after"] = queue.pending_count
        return result
    started = time.perf_counter()
    vectors = model.embed_crops([request.crop for request in requests])
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    if len(vectors) != len(requests):
        raise RuntimeError("PersonViT did not return one embedding per body ReID request")
    published = 0
    for request, vector in zip(requests, vectors, strict=True):
        published += int(
            continuity.record_body_embedding(
                request.continuity_id,
                timestamp_ms=request.timestamp_ms,
                embedding=vector,
            )
        )
        queue.mark_completed(request)
    result.update(
        {
            "batch_size": len(requests),
            "elapsed_ms": elapsed_ms,
            "pending_after": queue.pending_count,
            "published": published,
        }
    )
    return result


def _resolve_replay_passage_identity(
    runtime: Any | None,
    *,
    stream_index: int,
    track_id: int,
    label: str,
    timestamp_ms: float,
    confidence: float | None,
) -> None:
    if runtime is None:
        return
    slot_id = "A" if stream_index == 0 else "B"
    passage_track_id = track_id
    stable_id = runtime.stable_id_for_raw(slot_id, track_id)
    if stable_id is not None:
        passage_track_id = stable_id
    runtime.resolve_identity(slot_id, track_id, label, timestamp_ms=timestamp_ms)
    passage = runtime.reconciler
    bounded_confidence = 0.0 if confidence is None else float(confidence)
    if stream_index == 0:
        passage.ensure_inside_identity(
            label,
            timestamp_ms=timestamp_ms,
            confidence=bounded_confidence,
            arrival_slot_id=slot_id,
            arrival_track_id=passage_track_id,
        )
    else:
        passage.ensure_outside_identity(label)


def _run_passage_cycle(
    runtime: Any,
    personvit: Any,
    streams: list[Any],
    *,
    continuity: ContinuityOwner | None,
) -> Any:
    from smartcampus.passage.runtime_cycle import service_passage_cycle

    return service_passage_cycle(runtime, personvit, streams, continuity=continuity)


def _service_replay_passage(
    runtime: Any | None,
    personvit: Any | None,
    *,
    snapshots_by_stream: list[list[Any]],
    frames: list[Any],
    batch_timestamps_ms: list[float],
    continuity: ContinuityOwner | None = None,
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, float | int]]:
    if runtime is None or personvit is None:
        return [], [], {
            "elapsed_ms": 0.0,
            "personvit_ms": 0.0,
            "personvit_batch_size": 0,
            "personvit_eligible_count": 0,
        }
    from smartcampus.passage.runtime_cycle import PassageCycleStream

    streams = [
        PassageCycleStream(
            slot_id="A" if stream_index == 0 else "B",
            camera_role="inside" if stream_index == 0 else "outside",
            frame=frames[stream_index],
            snapshots=tuple(snapshots),
            captured_at=float(batch_timestamps_ms[stream_index]) / 1000.0,
        )
        for stream_index, snapshots in enumerate(snapshots_by_stream)
    ]
    result = _run_passage_cycle(runtime, personvit, streams, continuity=continuity)
    for stream_index, snapshots in enumerate(snapshots_by_stream):
        for snapshot in snapshots:
            if (
                snapshot.is_known
                and snapshot.decision_status == "accepted"
                and snapshot.decision_label
            ):
                _resolve_replay_passage_identity(
                    runtime,
                    stream_index=stream_index,
                    track_id=int(snapshot.track_id),
                    label=str(snapshot.decision_label),
                    timestamp_ms=float(snapshot.timestamp_ms),
                    confidence=(
                        snapshot.decision_score
                        if snapshot.decision_score is not None
                        else snapshot.confidence
                    ),
                )
    return (
        [],
        [event.payload() for event in result.emitted],
        {
            "elapsed_ms": float(result.elapsed_ms),
            "personvit_ms": float(result.personvit_ms),
            "personvit_batch_size": int(result.personvit_batch_size),
            "personvit_eligible_count": int(result.personvit_eligible_count),
        },
    )


def _score_passage_events(
    actual: list[dict[str, object]],
    ground_truth: dict[str, Any] | None,
) -> dict[str, object] | None:
    if ground_truth is None:
        return None
    expected = list(ground_truth.get("events") or [])
    unmatched_actual = set(range(len(actual)))
    matches: list[dict[str, object]] = []
    misses: list[dict[str, object]] = []
    for event in expected:
        start_ms = float(event["start_seconds"]) * 1000.0
        end_ms = float(event["end_seconds"]) * 1000.0
        candidates = [
            index
            for index in unmatched_actual
            if actual[index].get("direction") == event.get("direction")
            and start_ms <= float(actual[index]["timestamp_ms"]) <= end_ms
        ]
        if not candidates:
            misses.append(event)
            continue
        midpoint = (start_ms + end_ms) * 0.5
        selected = min(
            candidates,
            key=lambda index: abs(float(actual[index]["timestamp_ms"]) - midpoint),
        )
        unmatched_actual.remove(selected)
        matches.append({"expected": event, "actual": actual[selected]})
    false_events = [actual[index] for index in sorted(unmatched_actual)]
    precision = len(matches) / max(1, len(matches) + len(false_events))
    recall = len(matches) / max(1, len(expected))
    return {
        "expected_events": len(expected),
        "matched_events": len(matches),
        "missed_events": misses,
        "false_events": false_events,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(2 * precision * recall / max(1e-9, precision + recall), 4),
        "matches": matches,
    }


def _fragmentation_evidence_candidates(
    evidence_timeline: list[dict[str, object]],
    *,
    window_ms: float = 2_000.0,
) -> list[dict[str, object]]:
    """Find nearby same-state evidence produced by different local track IDs."""
    candidates: list[dict[str, object]] = []
    ordered = sorted(
        evidence_timeline,
        key=lambda item: float(item.get("timestamp_ms") or 0.0),
    )
    for index, current in enumerate(ordered):
        current_time = float(current.get("timestamp_ms") or 0.0)
        for previous in reversed(ordered[:index]):
            delta_ms = current_time - float(previous.get("timestamp_ms") or 0.0)
            if delta_ms > window_ms:
                break
            if (
                previous.get("slot_id") == current.get("slot_id")
                and previous.get("state") == current.get("state")
                and previous.get("track_id") != current.get("track_id")
            ):
                candidates.append(
                    {
                        "delta_ms": round(delta_ms, 3),
                        "previous": previous,
                        "current": current,
                    }
                )
    return candidates


def _run_pipeline(args: argparse.Namespace) -> dict[str, object]:
    _assert_engine_stopped()
    started_wall_time = time.time()
    config = load_config(args.config)
    production_config = load_production_config(args.config)
    passage_enabled = _resolve_passage_enabled(args.passage, production_config)
    args.effective_passage_enabled = passage_enabled
    if (
        args.passage_ground_truth is not None
        and not passage_enabled
        and args.passage_successor_model is None
    ):
        raise ValueError(
            "--passage-ground-truth requires an enabled production passage config "
            "or --passage-successor-model"
        )
    if args.detector_model is not None:
        config.model.yolo_model = str(args.detector_model.expanduser().resolve())
    if args.detector_task is not None:
        config.model.yolo_task = args.detector_task
    if args.tracker_config is not None:
        config.model.tracker = str(args.tracker_config.expanduser().resolve())
    if args.detector_task == "pose":
        config.model.topdown_pose_model = None
    if args.face_path == "scene":
        # The scene candidate is intentionally a pose-free architecture probe.
        # Do not pay for body pose while measuring whether YuNet can replace it.
        config.model.topdown_pose_model = None
    if args.topdown_pose is False:
        config.model.topdown_pose_model = None
    elif args.topdown_pose_model is not None:
        config.model.topdown_pose_model = str(args.topdown_pose_model.expanduser().resolve())
    if args.topdown_pose_input is not None:
        config.model.topdown_pose_input = tuple(int(value) for value in args.topdown_pose_input)
    if args.topdown_detect_every is not None:
        config.model.topdown_detect_every = int(args.topdown_detect_every)
    if args.topdown_pose_schedule is not None:
        config.model.topdown_pose_schedule = str(args.topdown_pose_schedule)
    if args.topdown_pose_cache_frames is not None:
        config.model.topdown_pose_cache_frames = int(args.topdown_pose_cache_frames)
    if args.topdown_adaptive_confirm is not None:
        config.model.topdown_adaptive_confirm = bool(args.topdown_adaptive_confirm)
    topdown_pose_model = (
        None
        if config.model.topdown_pose_model is None
        else Path(config.model.topdown_pose_model).expanduser().resolve()
    )
    args.requested_face_path = args.face_path
    if args.face_path == "production":
        args.face_path = _resolve_face_path(args.face_path, production_config)
        if args.face_path in {"pose", "hybrid"}:
            if (
                args.calibration_json is None
                and production_config.recognition.pose_calibration_path is not None
            ):
                args.calibration_json = Path(
                    production_config.recognition.pose_calibration_path
                )
            args.pose_min_confidence = production_config.recognition.pose_min_keypoint_confidence
            args.pose_min_eye_span_ratio = production_config.recognition.pose_min_eye_span_ratio
            args.pose_max_nose_offset_ratio = production_config.recognition.pose_max_nose_offset_ratio
            args.pose_max_calibration_disagreement_ratio = (
                production_config.recognition.pose_max_calibration_disagreement_ratio
            )
    anti_spoof_policy = production_config.anti_spoof
    if args.anti_spoof is not None:
        anti_spoof_policy = replace(anti_spoof_policy, enabled=bool(args.anti_spoof))
    if args.anti_spoof_mode is not None:
        anti_spoof_policy = replace(anti_spoof_policy, mode=str(args.anti_spoof_mode))
    if args.anti_spoof_runtime is not None:
        anti_spoof_policy = replace(
            anti_spoof_policy,
            runtime=str(args.anti_spoof_runtime),
        )
    if args.anti_spoof_max_batch_size is not None:
        anti_spoof_policy = replace(
            anti_spoof_policy,
            max_batch_size=int(args.anti_spoof_max_batch_size),
        )
    if anti_spoof_policy.enabled and not (
        args.face_path in {"pose", "scene"}
        or (args.face_path == "scrfd" and args.deferred_face_search)
    ):
        raise ValueError(
            "anti-spoof replay requires a deferred face path: production pose, scene, "
            "or --face-path scrfd --deferred-face-search"
        )
    captures = [cv2.VideoCapture(str(path)) for path in (args.video_a, args.video_b)]
    if not all(capture.isOpened() for capture in captures):
        for capture in captures:
            capture.release()
        raise RuntimeError(f"Unable to open both clips: {args.video_a}, {args.video_b}")

    native_fps = [float(capture.get(cv2.CAP_PROP_FPS) or 30.0) for capture in captures]
    if args.sample_fps <= 0.0:
        # Zero means native-rate replay, never "one frame per second".
        sample_every = [1, 1]
        effective_sample_fps = min(native_fps) if native_fps else 30.0
    else:
        sample_every = [max(1, round(fps / args.sample_fps)) for fps in native_fps]
        effective_sample_fps = args.sample_fps
    input_video_metadata = [
        _video_metadata(path, capture)
        for path, capture in zip((args.video_a, args.video_b), captures, strict=True)
    ]
    normalized_master_frames = int(
        input_video_metadata[0].get("native_frame_count") or 0
    )
    normalized_follower_frames = int(
        input_video_metadata[1].get("native_frame_count") or 0
    )
    tracker_frame_rates = (
        native_fps
        if args.sample_fps <= 0.0
        else [effective_sample_fps, effective_sample_fps]
    )
    tracker = create_person_tracker(
        config,
        frame_rates=tracker_frame_rates,
        # Canonical replay contract: video A is the inside camera and video B
        # is outside, matching the live A/B assignment.
        inside_stream_indices={0},
    )
    tracker.set_forensic_trace(args.pair_log is not None)
    source_embedder = create_face_embedder(
        config,
        with_detector=args.face_path != "scene",
    )
    source_embedder.set_forensic_trace(args.pair_log is not None)
    anti_spoof_runner: MiniFasRunner | None = None
    if anti_spoof_policy.enabled:
        assert anti_spoof_policy.model_path is not None
        anti_spoof_runner = MiniFasRunner(
            anti_spoof_policy.model_path,
            runtime=anti_spoof_policy.runtime,
            engine_path=anti_spoof_policy.engine_path,
        )
    calibration = (
        PoseFaceCalibration.from_json(
            args.calibration_json,
            min_keypoint_confidence=float(args.pose_min_confidence),
            min_eye_span_ratio=float(args.pose_min_eye_span_ratio),
            max_nose_offset_ratio=args.pose_max_nose_offset_ratio,
            max_calibration_disagreement_ratio=args.pose_max_calibration_disagreement_ratio,
        )
        if args.calibration_json is not None
        else PoseFaceCalibration(
            min_keypoint_confidence=float(args.pose_min_confidence),
            min_eye_span_ratio=float(args.pose_min_eye_span_ratio),
            max_nose_offset_ratio=args.pose_max_nose_offset_ratio,
            max_calibration_disagreement_ratio=args.pose_max_calibration_disagreement_ratio,
        )
    )
    scene_detector = None
    scene_scanners: list[LatestFaceSceneScanner] = []
    if args.face_path == "scene":
        scene_detector = YuNetFaceDetector(
            args.yunet_model,
            max_input_edge=int(args.face_scan_max_edge),
        )
        scene_scanners = [
            LatestFaceSceneScanner(scene_detector, scan_hz=float(args.face_scan_hz))
            for _stream_index in range(2)
        ]
        pipeline_embedders = [source_embedder, source_embedder]
    elif args.face_path == "scrfd":
        pipeline_embedders = [source_embedder, source_embedder]
    elif args.face_path == "three-point-scrfd":
        three_point_embedder = ThreePointScrfdFaceEmbedder(source_embedder, calibration)
        pipeline_embedders = [three_point_embedder, three_point_embedder]
    else:
        pipeline_embedders = [
            PoseKeypointFaceEmbedder(
                source_embedder,
                mode=args.face_path,
                calibration=calibration,
                stream_index=stream_index,
            )
            for stream_index in range(2)
        ]
    registry = EnrollmentRegistry.load(args.registry)
    if not registry.stores:
        legacy_store = EnrollmentStore.load(args.registry)
        if legacy_store.embedding_backend is not None:
            registry = EnrollmentRegistry({legacy_store.embedding_backend: legacy_store})
    store = registry.get_store(source_embedder.backend_id)
    if args.target_label is not None and not store.has_label(args.target_label):
        available = ", ".join(store.labels()) or "none"
        raise RuntimeError(
            f"Target identity '{args.target_label}' is not present in the compatible "
            f"enrollment backend '{source_embedder.backend_id}'. Available: {available}"
        )
    pipelines = [
        RecognitionPipeline(
            config,
            store,
            pipeline_embedders[index],
            anti_spoof_policy=anti_spoof_policy,
            defer_face_search=bool(args.deferred_face_search),
            face_acquisition_enabled=args.face_path != "scene",
        )
        for index in range(2)
    ]
    recognition_scheduler = (
        RecognitionWorkScheduler(args.max_face_attempts_per_batch)
        if args.max_face_attempts_per_batch > 0
        else None
    )
    passage_runtime, passage = (
        _new_passage_replay(production_config)
        if passage_enabled
        else (None, None)
    )
    body_reid_model = _new_body_reid_model(production_config)
    body_reid_queue = _new_body_reid_queue(
        production_config,
        passage_enabled=passage_enabled,
    )
    # Frozen V32 and the shared continuity service share one learned body model
    # only when both features are explicitly enabled. Disabled upstream replay
    # does not import or initialize either optional model stack.
    passage_personvit = body_reid_model if passage_enabled else None
    passage_successor_loaded = _load_passage_successor(args.passage_successor_model)
    passage_successor_runtime = _new_passage_successor_runtime(passage_successor_loaded)
    numeric_passage_enabled = passage_enabled or passage_successor_loaded is not None
    continuity_enabled = body_reid_queue is not None or numeric_passage_enabled
    continuity = (
        ContinuityOwner(
            run_id="production-replay",
            recent_pose_halo_ms=production_config.engine.recent_pose_halo_ms,
        )
        if continuity_enabled
        else None
    )
    passage_feature_stream = _new_passage_feature_stream(
        passage_enabled=passage_enabled,
        successor_loaded=passage_successor_loaded,
    )
    passage_ground_truth = (
        None
        if args.passage_ground_truth is None
        else json.loads(args.passage_ground_truth.read_text(encoding="utf-8"))
    )

    sample_capacity = max(1, args.max_retained_samples)
    metric_seed = 0

    def samples() -> _ReservoirSamples:
        nonlocal metric_seed
        metric_seed += 1
        return _ReservoirSamples(sample_capacity, seed=metric_seed)

    cycle_times = samples()
    core_cycle_times = samples()
    production_passage_times = samples()
    production_passage_personvit_times = samples()
    production_passage_personvit_batch_sizes = samples()
    body_reid_prepare_times = samples()
    body_reid_times = samples()
    body_reid_batch_sizes = samples()
    continuity_times = samples()
    passage_feature_times = samples()
    passage_successor_times = samples()
    baseline_mandatory_cycle_times = samples()
    scene_face_publish_times = samples()
    scene_face_scan_times = samples()
    scene_face_track_counts = samples()
    scene_face_crop_long_edges = samples()
    scene_face_crop_area_ratios = samples()
    scene_face_detector_scales = samples()
    deferred_face_search_times = samples()
    deferred_face_search_batch_sizes = samples()
    deferred_embed_times = samples()
    deferred_match_times = samples()
    synchronous_embed_times = samples()
    synchronous_match_times = samples()
    deferred_batch_sizes = samples()
    anti_spoof_times = samples()
    anti_spoof_batch_sizes = samples()
    anti_spoof_live_scores = [samples(), samples()]
    anti_spoof_spoof_scores = [samples(), samples()]
    cadence_overrun_times = samples()
    tracker_times = samples()
    prepare_times = samples()
    scrfd_times = samples()
    quality_times = samples()
    embed_times = samples()
    match_times = samples()
    predict_breakdowns = {name: samples() for name in ("preprocess", "inference", "postprocess")}
    pose_decode_times = samples()
    tracking_times = samples()
    candidates_by_stream = [0, 0]
    checks_by_stream = [0, 0]
    active_streams = [0, 0]
    track_observations = [0, 0]
    read_frames_by_stream = [0, 0]
    unique_track_ids = [set(), set()]
    target_candidate_frames = [0, 0]
    target_accepted_frames = [0, 0]
    target_candidate_track_ids = [set(), set()]
    target_accepted_track_ids = [set(), set()]
    target_first_acceptances: list[dict[str, object]] = []
    accepted_label_frames: dict[str, int] = {}
    candidate_label_frames: dict[str, int] = {}
    scene_face_scan_start_index = 0
    deferred_face_search_start_index = 0
    deferred_recognition_start_index = 0
    deferred_anti_spoof_start_index = 0
    cadence_overrun_count = 0
    scene_face_scan_pairs = 0
    scene_face_multi_track_scans = 0
    scene_face_detections = 0
    scene_face_assigned = 0
    scene_face_accepted = 0
    deferred_face_search_pairs = 0
    deferred_recognition_pairs = 0
    anti_spoof_pairs = 0
    body_reid_pairs = 0
    body_reid_images = 0
    body_reid_published = 0
    peak_pending_body_reid = 0
    anti_spoof_checks_by_stream = [0, 0]
    anti_spoof_status_counts = {
        "live": 0,
        "suspicious": 0,
        "spoof": 0,
        "ambiguous": 0,
    }
    peak_pending_anti_spoof = 0
    peak_pending_face_search = 0
    peak_pending_faces = 0
    identity_timeline: list[dict[str, object]] = []
    continuity_rescue_evidence = ContinuityRescueReplayEvidence()
    passage_evidence_timeline: list[dict[str, object]] = []
    passage_emitted_timeline: list[dict[str, object]] = []
    passage_successor_timeline: list[dict[str, object]] = []
    occupancy_timeline: list[dict[str, object]] = []
    timed_pairs = 0
    warmup_pairs = 0
    pair_index = 0
    full_pair_times = samples()
    read_times_by_stream = [samples(), samples()]
    telemetry_sampler = _HostTelemetrySampler(
        interval_seconds=float(args.telemetry_interval),
        max_samples=max(1, int(args.max_telemetry_samples)),
    )
    tegrastats_capture = _TegraStatsCapture(enabled=bool(args.tegrastats))
    pair_log_handle = None
    recorded_pairs = 0
    telemetry_samples: list[dict[str, object]] = []
    tegrastats_report: dict[str, object] = {}
    run_error: str | None = None
    completed_normally = False
    runtime_metadata = _runtime_metadata(
        args,
        config,
        source_embedder,
        production_config,
        anti_spoof_policy,
    )
    runtime_metadata["input_videos"] = input_video_metadata
    runtime_metadata["performance_lease"] = {
        "requested": bool(args.performance_lease),
        "acquired": bool(getattr(args, "performance_lease_acquired", False)),
        "gpu_profile": args.gpu_profile,
        "note": "Replay uses the same reversible Jetson clock lease as production when enabled.",
    }
    model_batch_contract = build_model_batch_contract(
        adapter_name="offline-replay",
        stream_order=("A", "B"),
        stream_indices=(0, 1),
        frame_rates=tracker_frame_rates,
        face_path_mode=args.face_path,
        config_sha256=runtime_metadata.get("config_sha256")
        if isinstance(runtime_metadata.get("config_sha256"), str)
        else sha256_file(args.config),
        adapter_source_sha256=runtime_metadata.get("benchmark_source_sha256")
        if isinstance(runtime_metadata.get("benchmark_source_sha256"), str)
        else sha256_file(Path(__file__)),
        shared_module_sha256=runtime_metadata.get("shared_execution_module_sha256")
        if isinstance(runtime_metadata.get("shared_execution_module_sha256"), str)
        else None,
        warmup_policy=(
            "discard the first warmup pairs, then reset tracker and recognition state once"
        ),
        reset_policy="fresh subprocess per run; one explicit reset after warmup",
        synchronization_policy=(
            "decoded A+B pair calls process_model_batch synchronously, then at most one "
            "ancillary GPU batch is serviced inside remaining source cadence: face/PAD work "
            "before shared body ReID; stale body requests are dropped and no optional batch "
            "waits across ticks just to fill"
        ),
    )
    validate_model_batch_contract(
        model_batch_contract,
        expected_adapter="offline-replay",
        expected_stream_order=("A", "B"),
    )
    runtime_metadata["model_batch_contract"] = model_batch_contract
    if args.pair_log is not None:
        args.pair_log.parent.mkdir(parents=True, exist_ok=True)
        pair_log_handle = args.pair_log.open("w", encoding="utf-8")
        pair_log_handle.write(
            json.dumps(
                {
                    "record_type": "metadata",
                    "schema_version": 1,
                    "scene_name": args.scene_name,
                    "scene_class": args.scene_class,
                    "face_path": args.face_path,
                    "run_metadata": runtime_metadata,
                },
                sort_keys=True,
            )
            + "\n"
        )
        pair_log_handle.flush()
    telemetry_sampler.start()
    tegrastats_capture.start()

    def reset_policies() -> None:
        nonlocal pipelines, scene_face_scan_start_index, deferred_face_search_start_index
        nonlocal deferred_recognition_start_index, deferred_anti_spoof_start_index
        nonlocal scene_scanners
        nonlocal passage_runtime, passage, continuity, passage_feature_stream
        nonlocal passage_successor_runtime, body_reid_queue
        tracker.reset()
        if recognition_scheduler is not None:
            recognition_scheduler.reset()
        for pipeline_embedder in pipeline_embedders:
            if isinstance(pipeline_embedder, PoseKeypointFaceEmbedder):
                pipeline_embedder.reset_path_metrics()
        pipelines = [
            RecognitionPipeline(
                config,
                store,
                pipeline_embedders[index],
                anti_spoof_policy=anti_spoof_policy,
                defer_face_search=bool(args.deferred_face_search),
                face_acquisition_enabled=args.face_path != "scene",
            )
            for index in range(2)
        ]
        if scene_detector is not None:
            scene_scanners = [
                LatestFaceSceneScanner(scene_detector, scan_hz=float(args.face_scan_hz))
                for _stream_index in range(2)
            ]
        scene_face_scan_start_index = 0
        deferred_face_search_start_index = 0
        deferred_recognition_start_index = 0
        deferred_anti_spoof_start_index = 0
        passage_runtime, passage = (
            _new_passage_replay(production_config)
            if passage_enabled
            else (None, None)
        )
        body_reid_queue = _new_body_reid_queue(
            production_config,
            passage_enabled=passage_enabled,
        )
        continuity = (
            ContinuityOwner(
                run_id="production-replay",
                recent_pose_halo_ms=production_config.engine.recent_pose_halo_ms,
            )
            if continuity_enabled
            else None
        )
        passage_successor_runtime = _new_passage_successor_runtime(
            passage_successor_loaded
        )
        passage_feature_stream = _new_passage_feature_stream(
            passage_enabled=passage_enabled,
            successor_loaded=passage_successor_loaded,
        )

    def publish_scene_face_requests(
        frames: list[np.ndarray],
        processed_batch: Any,
        frame_indices: list[int],
        timestamps_ms: list[float],
    ) -> dict[str, object]:
        result: dict[str, object] = {
            "enabled": bool(scene_scanners),
            "published_by_stream": [False, False],
            "eligible_tracks_by_stream": [0, 0],
            "publish_ms": 0.0,
            "pending_by_stream": [0, 0],
        }
        if not scene_scanners:
            return result
        started = time.perf_counter()
        published: list[bool] = []
        eligible_counts: list[int] = []
        for index, scanner in enumerate(scene_scanners):
            tracked_result = processed_batch.tracked[index]
            eligible = [
                FaceSceneTrack(track.track_id, track.bbox)
                for track in tracked_result.person_tracks
                if pipelines[index].needs_face_acquisition(track.track_id)
            ]
            eligible_counts.append(len(eligible))
            published.append(
                scanner.publish(
                    frames[index],
                    eligible,
                    frame_index=int(frame_indices[index]),
                    timestamp_ms=float(timestamps_ms[index]),
                    auxiliary_detections=getattr(tracked_result, "auxiliary_detections", ()),
                )
            )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        result.update(
            {
                "published_by_stream": published,
                "eligible_tracks_by_stream": eligible_counts,
                "publish_ms": elapsed_ms,
                "pending_by_stream": [scanner.pending_count for scanner in scene_scanners],
            }
        )
        return result

    def service_scene_face_scan(
        processed_batch: Any,
        *,
        allow: bool = True,
    ) -> dict[str, object]:
        nonlocal scene_face_scan_start_index
        pending_before = [scanner.pending_count for scanner in scene_scanners]
        result: dict[str, object] = {
            "active": False,
            "stream": None,
            "detector_ms": 0.0,
            "detections": 0,
            "assigned": 0,
            "accepted": 0,
            "eligible_track_count": 0,
            "crop_long_edge": 0,
            "crop_area_ratio": 0.0,
            "detector_scale": 0.0,
            "pending_before_by_stream": pending_before,
            "pending_after_by_stream": pending_before,
            "skipped_for_ready_pair": bool(not allow and any(pending_before)),
        }
        if not allow or not scene_scanners or not any(pending_before):
            return result
        count = len(scene_scanners)
        for offset in range(count):
            index = (scene_face_scan_start_index + offset) % count
            if not scene_scanners[index].pending_count:
                continue
            started = time.perf_counter()
            scanned = scene_scanners[index].scan_latest()
            detector_ms = (time.perf_counter() - started) * 1000.0
            scene_face_scan_start_index = (index + 1) % count
            if scanned is None:
                continue
            request, detections = scanned
            crop_height, crop_width = request.crop.shape[:2]
            source_height, source_width = request.source_shape[:2]
            crop_long_edge = max(crop_width, crop_height)
            detector_scale = min(
                1.0,
                float(args.face_scan_max_edge) / float(max(1, crop_long_edge)),
            )
            crop_area_ratio = (
                float(crop_width * crop_height)
                / float(max(1, source_width * source_height))
            )
            assigned = associate_faces_to_tracks(request, detections)
            current_tracks = {
                track.track_id: track
                for track in processed_batch.tracked[index].person_tracks
            }
            accepted = 0
            for track_id, detection in assigned.items():
                track = current_tracks.get(track_id)
                state = pipelines[index].states.get(track_id)
                if (
                    track is None
                    or state is None
                    or not pipelines[index].needs_face_acquisition(track_id)
                ):
                    continue
                materialized, rejection = source_embedder.materialize_detection(
                    request.crop,
                    detection,
                )
                search_request = FaceSearchRequest(
                    track=track,
                    evidence=state,
                    crop=request.crop,
                    offset=request.offset,
                    frame_shape=request.source_shape,
                    frame_index=request.frame_index,
                    timestamp_ms=request.timestamp_ms,
                    auxiliary_detections=request.auxiliary_detections,
                    score=float(detection.score),
                    selected_path="yunet",
                )
                accepted += int(
                    pipelines[index].resolve_face_search(
                        search_request,
                        materialized,
                        rejection,
                    )
                )
            result.update(
                {
                    "active": True,
                    "stream": index,
                    "detector_ms": detector_ms,
                    "detections": len(detections),
                    "assigned": len(assigned),
                    "accepted": accepted,
                    "eligible_track_count": len(request.tracks),
                    "crop_long_edge": crop_long_edge,
                    "crop_area_ratio": crop_area_ratio,
                    "detector_scale": detector_scale,
                    "pending_after_by_stream": [
                        scanner.pending_count for scanner in scene_scanners
                    ],
                }
            )
            return result
        return result

    def service_deferred_face_search(*, allow: bool = True) -> dict[str, object]:
        nonlocal deferred_face_search_start_index
        pending_before = [pipeline.pending_face_search_count() for pipeline in pipelines]
        result: dict[str, object] = {
            "batch_size": 0,
            "batch_count_by_stream": [0 for _pipeline in pipelines],
            "scrfd_ms": 0.0,
            "accepted_searches": 0,
            "pending_before_by_stream": pending_before,
            "pending_after_by_stream": pending_before,
            "skipped_for_ready_pair": bool(not allow and any(pending_before)),
        }
        if not allow or not args.deferred_face_search or not any(pending_before):
            return result
        batch_limit = min(
            DEFERRED_FACE_SEARCH_BATCH_SIZE,
            max(1, int(getattr(source_embedder, "max_detection_batch_size", 1) or 1)),
        )
        popped, deferred_face_search_start_index = pop_pending_face_search_batch(
            pipelines,
            batch_size=batch_limit,
            start_index=deferred_face_search_start_index,
        )
        if not popped:
            result["pending_after_by_stream"] = [
                pipeline.pending_face_search_count() for pipeline in pipelines
            ]
            return result
        started = time.perf_counter()
        detections = source_embedder.detect_best_batch(
            [request.crop for _index, request in popped]
        )
        scrfd_ms = (time.perf_counter() - started) * 1000.0
        if len(detections) != len(popped):
            raise RuntimeError("deferred SCRFD did not return one result per search request")
        batch_count_by_stream = [0 for _pipeline in pipelines]
        accepted_searches = 0
        for (pipeline_index, request), (detection, rejection) in zip(
            popped,
            detections,
            strict=True,
        ):
            accepted_searches += int(
                pipelines[pipeline_index].resolve_face_search(
                    request,
                    detection,
                    rejection,
                )
            )
            batch_count_by_stream[pipeline_index] += 1
        result.update(
            {
                "batch_size": len(popped),
                "batch_count_by_stream": batch_count_by_stream,
                "scrfd_ms": scrfd_ms,
                "accepted_searches": accepted_searches,
                "pending_after_by_stream": [
                    pipeline.pending_face_search_count() for pipeline in pipelines
                ],
            }
        )
        return result

    def service_deferred_anti_spoof(*, allow: bool = True) -> dict[str, object]:
        nonlocal deferred_anti_spoof_start_index
        pending_before = [pipeline.pending_anti_spoof_count() for pipeline in pipelines]
        result: dict[str, object] = {
            "batch_size": 0,
            "batch_count_by_stream": [0 for _pipeline in pipelines],
            "anti_spoof_ms": 0.0,
            "pending_before_by_stream": pending_before,
            "pending_after_by_stream": pending_before,
            "skipped_for_ready_pair": bool(not allow and any(pending_before)),
            "statuses": [],
            "samples": [],
        }
        if (
            not allow
            or anti_spoof_runner is None
            or not any(pending_before)
        ):
            return result
        popped, deferred_anti_spoof_start_index = pop_pending_anti_spoof_batch(
            pipelines,
            batch_size=min(
                anti_spoof_policy.max_batch_size,
                DEFERRED_ANTI_SPOOF_BATCH_SIZE,
            ),
            start_index=deferred_anti_spoof_start_index,
        )
        if not popped:
            result["pending_after_by_stream"] = [
                pipeline.pending_anti_spoof_count() for pipeline in pipelines
            ]
            return result
        started = time.perf_counter()
        pad_results = anti_spoof_runner.predict_batch(
            [candidate.crop for _index, candidate in popped]
        )
        anti_spoof_ms = (time.perf_counter() - started) * 1000.0
        if len(pad_results) != len(popped):
            raise RuntimeError("deferred MiniFAS did not return one result per PAD candidate")
        batch_count_by_stream = [0 for _pipeline in pipelines]
        statuses: list[str] = []
        score_samples: list[dict[str, object]] = []
        for (pipeline_index, candidate), pad_result in zip(
            popped,
            pad_results,
            strict=True,
        ):
            status = pipelines[pipeline_index].resolve_anti_spoof(candidate, pad_result)
            statuses.append(status)
            anti_spoof_live_scores[pipeline_index].append(pad_result.live_score)
            anti_spoof_spoof_scores[pipeline_index].append(pad_result.spoof_score)
            score_samples.append(
                {
                    "stream": pipeline_index,
                    "track_id": int(candidate.track.track_id),
                    "frame_index": int(candidate.pending.frame_index),
                    "timestamp_ms": float(candidate.pending.timestamp_ms),
                    "status": status,
                    "live_score": float(pad_result.live_score),
                    "spoof_score": float(pad_result.spoof_score),
                    "predicted_class": int(pad_result.predicted_class),
                    "display_overlap": float(candidate.evidence.pad_device_overlap),
                    "display_class": candidate.evidence.pad_device_class,
                }
            )
            batch_count_by_stream[pipeline_index] += 1
        result.update(
            {
                "batch_size": len(popped),
                "batch_count_by_stream": batch_count_by_stream,
                "anti_spoof_ms": anti_spoof_ms,
                "pending_after_by_stream": [
                    pipeline.pending_anti_spoof_count() for pipeline in pipelines
                ],
                "statuses": statuses,
                "samples": score_samples,
            }
        )
        return result

    def service_deferred_recognition(
        *,
        allow: bool = True,
        skipped_for_anti_spoof: bool = False,
    ) -> dict[str, object]:
        nonlocal deferred_recognition_start_index
        pending_before = [pipeline.pending_face_count() for pipeline in pipelines]
        result: dict[str, object] = {
            "batch_size": 0,
            "batch_count_by_stream": [0 for _pipeline in pipelines],
            "adaface_ms": 0.0,
            "matching_ms": 0.0,
            "pending_before_by_stream": pending_before,
            "pending_after_by_stream": pending_before,
            "skipped_for_ready_pair": bool(
                not allow and any(pending_before) and not skipped_for_anti_spoof
            ),
            "skipped_for_anti_spoof": bool(
                skipped_for_anti_spoof and any(pending_before)
            ),
            "timeline": None,
            "model_timeline": None,
        }
        if not allow or args.deferred_recognition_batch_size <= 0 or not any(pending_before):
            return result
        popped, deferred_recognition_start_index = pop_pending_recognition_batch(
            pipelines,
            batch_size=args.deferred_recognition_batch_size,
            start_index=deferred_recognition_start_index,
        )
        if not popped:
            result["pending_after_by_stream"] = [
                pipeline.pending_face_count() for pipeline in pipelines
            ]
            return result
        timeline: dict[str, dict[str, object]] = {
            "deferred_start": stage_marker(scheduler_detail=True)
        }
        source_embedder.last_model_timeline = None
        embed_started = time.perf_counter()
        observations = source_embedder.embed_detections_batch(
            [candidate.detection for _index, candidate in popped]
        )
        adaface_ms = (time.perf_counter() - embed_started) * 1000.0
        timeline["adaface_end"] = stage_marker(scheduler_detail=True)
        if len(observations) != len(popped):
            raise RuntimeError("deferred AdaFace did not return one observation per pending face")
        matching_started = time.perf_counter()
        for (pipeline_index, candidate), observation in zip(popped, observations, strict=True):
            pipelines[pipeline_index].resolve_candidate(candidate, observation)
            state = candidate.evidence
            if state.locked_label is not None:
                _resolve_replay_passage_identity(
                    passage_runtime,
                    stream_index=pipeline_index,
                    track_id=int(candidate.track.track_id),
                    label=str(state.locked_label),
                    timestamp_ms=float(
                        candidate.timestamp_ms
                        if candidate.timestamp_ms is not None
                        else 0.0
                    ),
                    confidence=state.locked_score or state.last_match_score,
                )
        matching_ms = (time.perf_counter() - matching_started) * 1000.0
        timeline["matching_end"] = stage_marker(scheduler_detail=True)
        batch_count_by_stream = [0 for _pipeline in pipelines]
        for pipeline_index, _candidate in popped:
            batch_count_by_stream[pipeline_index] += 1
        result.update(
            {
                "batch_size": len(popped),
                "batch_count_by_stream": batch_count_by_stream,
                "adaface_ms": adaface_ms,
                "matching_ms": matching_ms,
                "pending_after_by_stream": [
                    pipeline.pending_face_count() for pipeline in pipelines
                ],
                "timeline": timeline,
                "model_timeline": getattr(source_embedder, "last_model_timeline", None),
            }
        )
        return result

    max_embedding_batch_size = source_embedder.max_embedding_batch_size
    if (
        max_embedding_batch_size is not None
        and args.deferred_recognition_batch_size > max_embedding_batch_size
    ):
        raise ValueError(
            "deferred recognition batch size exceeds the active AdaFace runtime limit: "
            f"{args.deferred_recognition_batch_size} > {max_embedding_batch_size}"
        )

    gc_trace = _GcPauseTrace()
    if pair_log_handle is not None:
        gc.callbacks.append(gc_trace.callback)
    try:
        while pair_index < max(1, args.max_pairs):
            frames = []
            read_ms: list[float] = []
            capture_positions: list[dict[str, float | int | None]] = []
            pair_timeline: dict[str, dict[str, object]] = {}

            def mark_pair(name: str) -> None:
                pair_timeline[name] = stage_marker(scheduler_detail=True)
                if pair_log_handle is not None:
                    pair_timeline[name]["gc_elapsed_ns"] = gc_trace.elapsed_ns

            mark_pair("pair_start")
            pair_started = pair_timeline["pair_start"]["wall_ns"] / 1_000_000_000.0
            normalized_targets: list[int] | None = None
            if args.pair_alignment == "duration-normalized":
                master_index = pair_index
                if master_index >= normalized_master_frames:
                    break
                normalized_targets = [
                    master_index,
                    _duration_normalized_follower_index(
                        master_index,
                        normalized_master_frames,
                        normalized_follower_frames,
                    ),
                ]
            for stream_index, (capture, every) in enumerate(
                zip(captures, sample_every, strict=True)
            ):
                read_started = time.perf_counter()
                if normalized_targets is None:
                    ok, frame = _read_sampled(capture, every, loop=args.loop)
                else:
                    ok, frame = _read_indexed_frame(
                        capture,
                        normalized_targets[stream_index],
                    )
                read_ms.append((time.perf_counter() - read_started) * 1000.0)
                if not ok:
                    frames = []
                    break
                frames.append(frame)
                read_frames_by_stream[len(frames) - 1] += 1
                capture_positions.append(
                    {
                        "frame": (
                            None
                            if capture.get(cv2.CAP_PROP_POS_FRAMES) < 0
                            else int(capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1
                        ),
                        "time_ms": (
                            None
                            if capture.get(cv2.CAP_PROP_POS_MSEC) < 0
                            else round(float(capture.get(cv2.CAP_PROP_POS_MSEC)), 3)
                        ),
                    }
                )
            if len(frames) != 2:
                break
            mark_pair("decode_end")
            pair_index += 1

            if pair_index == max(0, args.warmup_pairs) + 1:
                gpu_profile_state = getattr(args, "gpu_profile_state", {})
                if isinstance(gpu_profile_state, dict):
                    reached = _record_gpu_profile_snapshot(
                        gpu_profile_state,
                        phase="timed_start",
                        snapshot=_read_gpu_profile_snapshot(),
                    )
                    gpu_profile_state["verification"] = (
                        "reached"
                        if reached
                        and bool(
                            getattr(args, "gpu_profile_verification_required", False)
                        )
                        else "diagnostic_observed"
                        if reached
                        else "not_reached"
                    )
                    if (
                        is_jetson()
                        and bool(getattr(args, "gpu_profile_verification_required", False))
                        and not reached
                    ):
                        raise RuntimeError(
                            "requested GPU profile was lost before timed inference: "
                            f"{gpu_profile_state}"
                        )

            batch_frame_indices = [
                int(position["frame"])
                if isinstance(position.get("frame"), (int, float))
                and float(position["frame"]) >= 0.0
                else pair_index
                for position in capture_positions
            ]
            if args.pair_alignment == "duration-normalized":
                master_timestamp_ms = (
                    float(capture_positions[0]["time_ms"])
                    if isinstance(capture_positions[0].get("time_ms"), (int, float))
                    and float(capture_positions[0]["time_ms"]) >= 0.0
                    else batch_frame_indices[0] * 1000.0 / max(1.0, native_fps[0])
                )
                batch_timestamps_ms = [master_timestamp_ms, master_timestamp_ms]
            else:
                batch_timestamps_ms = [
                    float(position["time_ms"])
                    if isinstance(position.get("time_ms"), (int, float))
                    and float(position["time_ms"]) >= 0.0
                    else pair_index * 1000.0 / max(1.0, tracker_frame_rates[index])
                    for index, position in enumerate(capture_positions)
                ]
            batch_input_manifest = (
                build_model_batch_input_manifest(
                    frames=frames,
                    stream_indices=[0, 1],
                    stream_order=("A", "B"),
                    frame_indices=batch_frame_indices,
                    timestamps_ms=batch_timestamps_ms,
                    frame_rates=tracker_frame_rates,
                )
                if pair_log_handle is not None
                else None
            )

            detector_frames = [
                prepare_detector_frame(frame, config.model.detector_max_side)
                for frame in frames
            ]
            mark_pair("detector_prepare_end")

            cycle_started = time.perf_counter()
            processed = process_model_batch(
                tracker,
                frames,
                [0, 1],
                pipelines,
                source_embedder,
                batch_frame_indices,
                batch_timestamps_ms,
                detector_frames=detector_frames,
                recognition_scheduler=recognition_scheduler,
                trace_timeline=pair_log_handle is not None,
            )
            continuity_ms = 0.0
            body_reid_prepare_ms = 0.0
            body_reid_added = 0
            passage_feature_ms = 0.0
            passage_successor_ms = 0.0
            passage_feature_count = 0
            passage_feature_sampled = False
            passage_successor_event = None
            if continuity is not None:
                continuity_started = time.perf_counter()
                continuity_update = continuity.observe(
                    (
                        ContinuityStream(
                            slot_id="A",
                            camera_role="inside",
                            frame_index=batch_frame_indices[0],
                            timestamp_ms=batch_timestamps_ms[0],
                            frame_size=(frames[0].shape[1], frames[0].shape[0]),
                            tracks=tuple(processed.tracked[0].person_tracks),
                        ),
                        ContinuityStream(
                            slot_id="B",
                            camera_role="outside",
                            frame_index=batch_frame_indices[1],
                            timestamp_ms=batch_timestamps_ms[1],
                            frame_size=(frames[1].shape[1], frames[1].shape[0]),
                            tracks=tuple(processed.tracked[1].person_tracks),
                        ),
                    )
                )
                continuity_ms = (time.perf_counter() - continuity_started) * 1000.0
                if body_reid_queue is not None and body_reid_model is not None:
                    body_reid_prepare_started = time.perf_counter()
                    body_reid_added = body_reid_queue.observe(
                        continuity_update,
                        frames_by_slot={"A": frames[0], "B": frames[1]},
                        cropper=body_reid_model.crop,
                        max_new_requests=production_config.body_reid.max_batch_size,
                    )
                    body_reid_prepare_ms = (
                        time.perf_counter() - body_reid_prepare_started
                    ) * 1000.0
                if passage_feature_stream is not None:
                    passage_feature_started = time.perf_counter()
                    sample = _observe_passage_feature(
                        passage_feature_stream,
                        continuity_update,
                        timestamp_ms=max(batch_timestamps_ms, default=0.0),
                    )
                    passage_feature_sampled = sample is not None
                    passage_feature_count = (
                        0 if sample is None else len(sample.values)
                    )
                    passage_feature_ms = (
                        time.perf_counter() - passage_feature_started
                    ) * 1000.0
                    if sample is not None and passage_successor_runtime is not None:
                        successor_started = time.perf_counter()
                        passage_successor_event = passage_successor_runtime.observe(sample)
                        passage_successor_ms = (
                            time.perf_counter() - successor_started
                        ) * 1000.0
            scene_publish = publish_scene_face_requests(
                frames,
                processed,
                batch_frame_indices,
                batch_timestamps_ms,
            )
            mark_pair("pipeline_end")
            core_cycle_ms = (time.perf_counter() - cycle_started) * 1000.0
            tracked = processed.tracked
            prepared = processed.prepared
            snapshots_by_stream = processed.snapshots
            tracker_ms = processed.tracker_ms
            prepare_ms = processed.prepare_ms
            embed_ms = processed.adaface_ms
            resolve_match_ms = processed.matching_ms
            passage_evidence, passage_emitted, passage_cycle = _service_replay_passage(
                passage_runtime,
                passage_personvit,
                snapshots_by_stream=snapshots_by_stream,
                frames=frames,
                batch_timestamps_ms=batch_timestamps_ms,
                continuity=continuity,
            )
            mark_pair("production_passage_end")
            baseline_mandatory_cycle_ms = (time.perf_counter() - cycle_started) * 1000.0
            cadence_budget_ms = 1000.0 / max(1.0, effective_sample_fps)
            ancillary_allowed = baseline_mandatory_cycle_ms < cadence_budget_ms
            if args.face_path == "scene":
                face_search = service_deferred_face_search(allow=False)
                anti_spoof = service_deferred_anti_spoof(allow=ancillary_allowed)
                mark_pair("deferred_anti_spoof_end")
                deferred = service_deferred_recognition(
                    allow=(ancillary_allowed and int(anti_spoof["batch_size"]) == 0),
                    skipped_for_anti_spoof=int(anti_spoof["batch_size"]) > 0,
                )
                mark_pair("deferred_recognition_end")
                scene_scan = service_scene_face_scan(
                    processed,
                    allow=(
                        ancillary_allowed
                        and int(anti_spoof["batch_size"]) == 0
                        and int(deferred["batch_size"]) == 0
                    ),
                )
                mark_pair("scene_face_scan_end")
                mark_pair("deferred_face_search_end")
            else:
                scene_scan = service_scene_face_scan(processed, allow=False)
                face_search = service_deferred_face_search(allow=ancillary_allowed)
                mark_pair("deferred_face_search_end")
                anti_spoof = service_deferred_anti_spoof(
                    allow=(ancillary_allowed and int(face_search["batch_size"]) == 0)
                )
                mark_pair("deferred_anti_spoof_end")
                deferred = service_deferred_recognition(
                    allow=(
                        ancillary_allowed
                        and int(face_search["batch_size"]) == 0
                        and int(anti_spoof["batch_size"]) == 0
                    ),
                    skipped_for_anti_spoof=int(anti_spoof["batch_size"]) > 0,
                )
                mark_pair("deferred_recognition_end")
            body_reid_allowed = (
                ancillary_allowed
                and int(face_search["batch_size"]) == 0
                and int(anti_spoof["batch_size"]) == 0
                and int(deferred["batch_size"]) == 0
                and not bool(scene_scan["active"])
            )
            body_reid_cycle = _service_replay_body_reid(
                body_reid_queue,
                body_reid_model,
                continuity,
                now_ms=max(batch_timestamps_ms, default=0.0),
                max_batch_size=production_config.body_reid.max_batch_size,
                allow=body_reid_allowed,
            )
            mark_pair("body_reid_end")
            production_cycle_ms = (time.perf_counter() - cycle_started) * 1000.0
            cadence_overrun_ms = max(0.0, production_cycle_ms - cadence_budget_ms)

            full_pair_ms = (time.perf_counter() - pair_started) * 1000.0

            if pair_index <= max(0, args.warmup_pairs):
                warmup_pairs += 1
                if pair_index == max(0, args.warmup_pairs):
                    reset_policies()
                continue

            timed_pairs += 1
            continuity_rescue_evidence.observe(snapshots_by_stream)
            if passage_successor_event is not None:
                passage_successor_timeline.append(
                    {
                        "pair_index": pair_index,
                        "transfer": passage_successor_event.transfer,
                        "direction": passage_successor_event.direction,
                        "timestamp_ms": passage_successor_event.timestamp_ms,
                    }
                )
            passage_evidence_timeline.extend(
                {"pair_index": pair_index, **item} for item in passage_evidence
            )
            passage_emitted_timeline.extend(
                {"pair_index": pair_index, **item} for item in passage_emitted
            )
            if passage is not None:
                occupancy_timeline.append(
                    {
                        "pair_index": pair_index,
                        "timestamp_ms": max(batch_timestamps_ms, default=0.0),
                        "occupancy": passage.snapshot()["occupancy"],
                    }
                )
            if cadence_overrun_ms > 0.0:
                cadence_overrun_count += 1
            if bool(scene_scan["active"]):
                scene_face_scan_pairs += 1
                if int(scene_scan["eligible_track_count"]) > 1:
                    scene_face_multi_track_scans += 1
            scene_face_detections += int(scene_scan["detections"])
            scene_face_assigned += int(scene_scan["assigned"])
            scene_face_accepted += int(scene_scan["accepted"])
            if int(face_search["batch_size"]) > 0:
                deferred_face_search_pairs += 1
            if int(deferred["batch_size"]) > 0:
                deferred_recognition_pairs += 1
            if int(anti_spoof["batch_size"]) > 0:
                anti_spoof_pairs += 1
            if int(body_reid_cycle["batch_size"]) > 0:
                body_reid_pairs += 1
                body_reid_images += int(body_reid_cycle["batch_size"])
                body_reid_published += int(body_reid_cycle["published"])
            peak_pending_body_reid = max(
                peak_pending_body_reid,
                int(body_reid_cycle["pending_before"]),
                int(body_reid_cycle["pending_after"]),
            )
            for index, value in enumerate(anti_spoof["batch_count_by_stream"]):
                anti_spoof_checks_by_stream[index] += int(value)
            for status in anti_spoof["statuses"]:
                anti_spoof_status_counts[str(status)] = (
                    anti_spoof_status_counts.get(str(status), 0) + 1
                )
            peak_pending_anti_spoof = max(
                peak_pending_anti_spoof,
                sum(int(value) for value in anti_spoof["pending_before_by_stream"]),
            )
            peak_pending_face_search = max(
                peak_pending_face_search,
                sum(int(value) for value in face_search["pending_before_by_stream"]),
            )
            peak_pending_faces = max(
                peak_pending_faces,
                sum(int(value) for value in deferred["pending_before_by_stream"]),
            )
            cycle_times.append(production_cycle_ms)
            core_cycle_times.append(core_cycle_ms)
            production_passage_times.append(float(passage_cycle["elapsed_ms"]))
            production_passage_personvit_times.append(float(passage_cycle["personvit_ms"]))
            production_passage_personvit_batch_sizes.append(float(passage_cycle["personvit_batch_size"]))
            if body_reid_queue is not None:
                body_reid_prepare_times.append(body_reid_prepare_ms)
            if int(body_reid_cycle["batch_size"]) > 0:
                body_reid_times.append(float(body_reid_cycle["elapsed_ms"]))
                body_reid_batch_sizes.append(float(body_reid_cycle["batch_size"]))
            continuity_times.append(continuity_ms)
            passage_feature_times.append(passage_feature_ms)
            if passage_successor_runtime is not None and passage_feature_sampled:
                passage_successor_times.append(passage_successor_ms)
            baseline_mandatory_cycle_times.append(baseline_mandatory_cycle_ms)
            scene_face_publish_times.append(float(scene_publish["publish_ms"]))
            scene_face_scan_times.append(float(scene_scan["detector_ms"]))
            if bool(scene_scan["active"]):
                scene_face_track_counts.append(float(scene_scan["eligible_track_count"]))
                scene_face_crop_long_edges.append(float(scene_scan["crop_long_edge"]))
                scene_face_crop_area_ratios.append(float(scene_scan["crop_area_ratio"]))
                scene_face_detector_scales.append(float(scene_scan["detector_scale"]))
            deferred_face_search_times.append(float(face_search["scrfd_ms"]))
            deferred_face_search_batch_sizes.append(float(face_search["batch_size"]))
            deferred_embed_times.append(float(deferred["adaface_ms"]))
            deferred_match_times.append(float(deferred["matching_ms"]))
            deferred_batch_sizes.append(float(deferred["batch_size"]))
            anti_spoof_times.append(float(anti_spoof["anti_spoof_ms"]))
            anti_spoof_batch_sizes.append(float(anti_spoof["batch_size"]))
            cadence_overrun_times.append(cadence_overrun_ms)
            tracker_times.append(tracker_ms)
            prepare_times.append(prepare_ms)
            scrfd_times.append(sum(item.scrfd_ms for item in prepared))
            quality_times.append(sum(item.quality_ms for item in prepared))
            synchronous_embed_times.append(embed_ms)
            synchronous_match_times.append(resolve_match_ms)
            embed_times.append(embed_ms + float(deferred["adaface_ms"]))
            match_times.append(resolve_match_ms + float(deferred["matching_ms"]))
            for name, value in tracker.last_predict_breakdown_ms.items():
                predict_breakdowns[name].append(float(value))
            pose_decode_times.append(float(tracker.last_pose_decode_ms))
            tracking_times.append(float(tracker.last_tracking_ms))
            for index, result in enumerate(tracked):
                if result.person_tracks:
                    active_streams[index] += 1
                track_observations[index] += len(result.person_tracks)
                unique_track_ids[index].update(track.track_id for track in result.person_tracks)
            for index, snapshots in enumerate(snapshots_by_stream):
                for snapshot in snapshots:
                    if (
                        args.target_label is not None
                        and len(identity_timeline) < max(0, args.max_identity_observations)
                    ):
                        identity_timeline.append(
                            {
                                "stream": index,
                                "pair_index": pair_index,
                                "track_id": int(snapshot.track_id),
                                "frame_index": int(snapshot.frame_index),
                                "timestamp_ms": float(snapshot.timestamp_ms),
                                "bbox": [int(value) for value in snapshot.bbox],
                                "candidate_label": snapshot.candidate_label,
                                "candidate_score": snapshot.candidate_score,
                                "second_candidate_label": snapshot.second_candidate_label,
                                "second_candidate_score": snapshot.second_candidate_score,
                                "candidate_margin": snapshot.candidate_margin,
                                "decision_label": snapshot.decision_label,
                                "decision_status": snapshot.decision_status,
                                "decision_score": snapshot.decision_score,
                                "decision_reason": snapshot.decision_reason,
                                "is_known": snapshot.is_known,
                                "passage_identity_label": snapshot.passage_identity_label,
                                "passage_identity_status": snapshot.passage_identity_status,
                                "passage_identity_confidence": snapshot.passage_identity_confidence,
                                "passage_identity_event_id": snapshot.passage_identity_event_id,
                                "appearance_identity_label": snapshot.appearance_identity_label,
                                "appearance_identity_status": snapshot.appearance_identity_status,
                                "appearance_identity_confidence": snapshot.appearance_identity_confidence,
                                "appearance_identity_source_track_id": (
                                    snapshot.appearance_identity_source_track_id
                                ),
                                "association_stage": snapshot.association_stage,
                                "association_cost": snapshot.association_cost,
                                "association_margin": snapshot.association_margin,
                                "association_reciprocal": snapshot.association_reciprocal,
                                "association_ambiguous": snapshot.association_ambiguous,
                                "face_checks": snapshot.face_checks,
                                "face_quality_score": snapshot.face_quality_score,
                                "face_rejection_reason": snapshot.face_rejection_reason,
                                "pad_status": snapshot.pad_status,
                                "pad_checks": snapshot.pad_checks,
                                "pad_live_score": snapshot.pad_live_score,
                                "pad_spoof_score": snapshot.pad_spoof_score,
                                "pad_device_overlap": snapshot.pad_device_overlap,
                                "pad_device_class": snapshot.pad_device_class,
                            }
                        )
                    if snapshot.candidate_label is not None:
                        candidate_label_frames[snapshot.candidate_label] = (
                            candidate_label_frames.get(snapshot.candidate_label, 0) + 1
                        )
                    if snapshot.is_known and snapshot.decision_label is not None:
                        accepted_label_frames[snapshot.decision_label] = (
                            accepted_label_frames.get(snapshot.decision_label, 0) + 1
                        )
                    if args.target_label is None:
                        continue
                    if snapshot.candidate_label == args.target_label:
                        target_candidate_frames[index] += 1
                        target_candidate_track_ids[index].add(snapshot.track_id)
                    if (
                        snapshot.is_known
                        and snapshot.decision_status == "accepted"
                        and snapshot.decision_label == args.target_label
                    ):
                        target_accepted_frames[index] += 1
                        if snapshot.track_id not in target_accepted_track_ids[index]:
                            target_first_acceptances.append(
                                {
                                    "stream": index,
                                    "track_id": int(snapshot.track_id),
                                    "pair_index": pair_index,
                                    "frame_index": int(snapshot.frame_index),
                                    "score": snapshot.decision_score,
                                }
                            )
                        target_accepted_track_ids[index].add(snapshot.track_id)
            for index, item in enumerate(prepared):
                deferred_count = int(deferred["batch_count_by_stream"][index])
                checks_by_stream[index] += (
                    sum(candidate.evidence.face_checks > 0 for candidate in item.candidates)
                    + deferred_count
                )
                candidates_by_stream[index] += len(item.candidates) + deferred_count
            pipeline_ms = core_cycle_ms
            if pair_index > max(0, args.warmup_pairs):
                full_pair_times.append(full_pair_ms)
                for index, value in enumerate(read_ms):
                    read_times_by_stream[index].append(value)

            def snapshot_counts(snapshots: list[Any]) -> dict[str, object]:
                return {
                    "count": len(snapshots),
                    "accepted": sum(snapshot.decision_status == "accepted" for snapshot in snapshots),
                    "known": sum(bool(snapshot.is_known) for snapshot in snapshots),
                    "face_quality_scores": [
                        snapshot.face_quality_score
                        for snapshot in snapshots
                        if snapshot.face_quality_score is not None
                    ],
                    "decision_scores": [
                        snapshot.decision_score
                        for snapshot in snapshots
                        if snapshot.decision_score is not None
                    ],
                    "candidate_labels": {
                        label: sum(snapshot.candidate_label == label for snapshot in snapshots)
                        for label in sorted(
                            {
                                snapshot.candidate_label
                                for snapshot in snapshots
                                if snapshot.candidate_label is not None
                            }
                        )
                    },
                }

            pair_record = {
                "record_type": "pair",
                "schema_version": 1,
                "scene_name": args.scene_name,
                "scene_class": args.scene_class,
                "phase": "warmup" if pair_index <= max(0, args.warmup_pairs) else "timed",
                "pair_index": pair_index,
                "capture_positions": capture_positions,
                "read_ms_by_stream": [round(value, 3) for value in read_ms],
                "pipeline_ms": round(pipeline_ms, 3),
                "production_passage_ms": round(float(passage_cycle["elapsed_ms"]), 3),
                "production_passage_personvit_ms": round(float(passage_cycle["personvit_ms"]), 3),
                "production_passage_personvit_batch_size": int(passage_cycle["personvit_batch_size"]),
                "body_reid_prepare_ms": round(body_reid_prepare_ms, 3),
                "body_reid_added": int(body_reid_added),
                "body_reid_ms": round(float(body_reid_cycle["elapsed_ms"]), 3),
                "body_reid_batch_size": int(body_reid_cycle["batch_size"]),
                "body_reid_pending_before": int(body_reid_cycle["pending_before"]),
                "body_reid_pending_after": int(body_reid_cycle["pending_after"]),
                "body_reid_published": int(body_reid_cycle["published"]),
                "continuity_ms": round(continuity_ms, 3),
                "passage_feature_ms": round(passage_feature_ms, 3),
                "passage_successor_ms": round(passage_successor_ms, 3),
                "passage_feature_count": passage_feature_count,
                "passage_feature_sampled": passage_feature_sampled,
                "passage_successor_event": (
                    None
                    if passage_successor_event is None
                    else {
                        "transfer": passage_successor_event.transfer,
                        "direction": passage_successor_event.direction,
                        "timestamp_ms": round(passage_successor_event.timestamp_ms, 3),
                    }
                ),
                "baseline_mandatory_cycle_ms": round(baseline_mandatory_cycle_ms, 3),
                "production_cycle_ms": round(production_cycle_ms, 3),
                "cadence_budget_ms": round(cadence_budget_ms, 3),
                "cadence_overrun_ms": round(cadence_overrun_ms, 3),
                "full_pair_ms": round(full_pair_ms, 3),
                "recognition_prepare_ms": round(prepare_ms, 3),
                "scene_face_publish": {
                    "enabled": bool(scene_publish["enabled"]),
                    "published_by_stream": scene_publish["published_by_stream"],
                    "eligible_tracks_by_stream": scene_publish["eligible_tracks_by_stream"],
                    "publish_ms": round(float(scene_publish["publish_ms"]), 3),
                    "pending_by_stream": scene_publish["pending_by_stream"],
                },
                "scene_face_scan": {
                    "active": bool(scene_scan["active"]),
                    "stream": scene_scan["stream"],
                    "detector_ms": round(float(scene_scan["detector_ms"]), 3),
                    "detections": int(scene_scan["detections"]),
                    "assigned": int(scene_scan["assigned"]),
                    "quality_accepted": int(scene_scan["accepted"]),
                    "pending_before_by_stream": scene_scan["pending_before_by_stream"],
                    "pending_after_by_stream": scene_scan["pending_after_by_stream"],
                },
                "stage_sum_ms": round(
                    tracker_ms
                    + prepare_ms
                    + embed_ms
                    + resolve_match_ms
                    + continuity_ms
                    + passage_feature_ms
                    + passage_successor_ms,
                    3,
                ),
                "unattributed_pipeline_ms": round(
                    max(
                        0.0,
                        pipeline_ms
                        - tracker_ms
                        - prepare_ms
                        - embed_ms
                        - resolve_match_ms
                        - continuity_ms
                        - passage_feature_ms
                        - passage_successor_ms,
                    ),
                    3,
                ),
                "batch_size": len(frames),
                "tracker_call_ms": round(tracker_ms, 3),
                "predict_breakdown_ms": {
                    name: round(float(value), 3)
                    for name, value in tracker.last_predict_breakdown_ms.items()
                },
                "pose_decode_ms": round(float(tracker.last_pose_decode_ms), 3),
                "topdown_pose_breakdown_ms": {
                    "preprocess": round(float(getattr(tracker, "last_topdown_pose_preprocess_ms", 0.0)), 3),
                    "inference": round(float(getattr(tracker, "last_topdown_pose_inference_ms", 0.0)), 3),
                    "postprocess": round(float(getattr(tracker, "last_topdown_pose_postprocess_ms", 0.0)), 3),
                },
                "topdown_pose_instances": {
                    "fresh": int(getattr(tracker, "last_topdown_pose_fresh_instances", 0)),
                    "cached": int(getattr(tracker, "last_topdown_pose_cached_instances", 0)),
                    "total": int(getattr(tracker, "last_topdown_pose_instances", 0)),
                },
                "tracking_ms": round(float(tracker.last_tracking_ms), 3),
                "tracking_ms_by_stream": [
                    round(float(value), 3) for value in tracker.last_tracking_ms_by_stream
                ],
                "adaface_embed_ms": round(embed_ms + float(deferred["adaface_ms"]), 3),
                "matching_ms": round(resolve_match_ms + float(deferred["matching_ms"]), 3),
                "synchronous_adaface_embed_ms": round(embed_ms, 3),
                "deferred_face_search": {
                    "enabled": bool(args.deferred_face_search),
                    "batch_size": int(face_search["batch_size"]),
                    "batch_count_by_stream": face_search["batch_count_by_stream"],
                    "scrfd_ms": round(float(face_search["scrfd_ms"]), 3),
                    "accepted_searches": int(face_search["accepted_searches"]),
                    "skipped_for_ready_pair": bool(face_search["skipped_for_ready_pair"]),
                    "pending_before_by_stream": face_search["pending_before_by_stream"],
                    "pending_after_by_stream": face_search["pending_after_by_stream"],
                },
                "anti_spoof": {
                    "enabled": bool(anti_spoof_policy.enabled),
                    "mode": anti_spoof_policy.mode,
                    "runtime": anti_spoof_policy.runtime,
                    "batch_size": int(anti_spoof["batch_size"]),
                    "batch_count_by_stream": anti_spoof["batch_count_by_stream"],
                    "anti_spoof_ms": round(float(anti_spoof["anti_spoof_ms"]), 3),
                    "statuses": anti_spoof["statuses"],
                    "samples": anti_spoof["samples"],
                    "skipped_for_ready_pair": bool(anti_spoof["skipped_for_ready_pair"]),
                    "pending_before_by_stream": anti_spoof["pending_before_by_stream"],
                    "pending_after_by_stream": anti_spoof["pending_after_by_stream"],
                },
                "deferred_recognition": {
                    "batch_size": int(deferred["batch_size"]),
                    "batch_count_by_stream": deferred["batch_count_by_stream"],
                    "skipped_for_ready_pair": bool(deferred["skipped_for_ready_pair"]),
                    "skipped_for_anti_spoof": bool(deferred["skipped_for_anti_spoof"]),
                    "adaface_ms": round(float(deferred["adaface_ms"]), 3),
                    "matching_ms": round(float(deferred["matching_ms"]), 3),
                    "pending_before_by_stream": deferred["pending_before_by_stream"],
                    "pending_after_by_stream": deferred["pending_after_by_stream"],
                },
                "synchronous_face_batch_size": sum(len(item.candidates) for item in prepared),
                "face_batch_size": (
                    sum(len(item.candidates) for item in prepared) + int(deferred["batch_size"])
                ),
                "face_path": args.face_path,
                "model_batch_input": batch_input_manifest,
                "streams": [
                    {
                        "stream": index,
                        "detection_count": (
                            tracker.last_detection_counts[index]
                            if index < len(tracker.last_detection_counts)
                            else None
                        ),
                        "track_count": len(result.person_tracks),
                        "anti_spoof_auxiliary_detections": [
                            {
                                "bbox": [int(value) for value in auxiliary.bbox],
                                "confidence": round(float(auxiliary.confidence), 5),
                                "class_id": int(auxiliary.class_id),
                                "class_name": str(auxiliary.class_name),
                            }
                            for auxiliary in getattr(result, "auxiliary_detections", ())
                        ],
                        "pad_tracks": [
                            {
                                "track_id": int(snapshot.track_id),
                                "status": snapshot.pad_status,
                                "checks": int(snapshot.pad_checks),
                                "live_score": snapshot.pad_live_score,
                                "spoof_score": snapshot.pad_spoof_score,
                                "display_overlap": snapshot.pad_device_overlap,
                                "display_class": snapshot.pad_device_class,
                            }
                            for snapshot in snapshots_by_stream[index]
                        ],
                        "tracks": [
                            _serialize_tracker_track(track)
                            for track in result.person_tracks
                        ],
                        "tracker_state": (
                            list(tracker.last_tracker_state_counts[index])
                            if index < len(tracker.last_tracker_state_counts)
                            else None
                        ),
                        "candidate_count": len(item.candidates),
                        "deferred_candidate_count": int(
                            deferred["batch_count_by_stream"][index]
                        ),
                        "anti_spoof_candidate_count": int(
                            anti_spoof["batch_count_by_stream"][index]
                        ),
                        "pending_anti_spoof_before": int(
                            anti_spoof["pending_before_by_stream"][index]
                        ),
                        "pending_anti_spoof_after": int(
                            anti_spoof["pending_after_by_stream"][index]
                        ),
                        "pending_face_count_before_deferred": int(
                            deferred["pending_before_by_stream"][index]
                        ),
                        "pending_face_count_after_deferred": int(
                            deferred["pending_after_by_stream"][index]
                        ),
                        "track_count_without_candidate": max(0, len(item.tracks) - len(item.candidates)),
                        "face_checks": sum(
                            candidate.evidence.face_checks > 0 for candidate in item.candidates
                        ),
                        "scrfd_ms": round(float(item.scrfd_ms), 3),
                        "quality_ms": round(float(item.quality_ms), 3),
                        "matching_ms": round(float(item.match_ms), 3),
                        "face_path_metrics": {
                            name: round(float(value), 3)
                            for name, value in item.face_path_metrics.items()
                        },
                        "face_path_counts": {
                            "pose_candidates": int(item.face_path_metrics.get("pose_candidates", 0.0)),
                            "scrfd_fallbacks": int(item.face_path_metrics.get("scrfd_fallbacks", 0.0)),
                            "quality_pass_candidates": len(item.candidates),
                        },
                        "identity": snapshot_counts(snapshots_by_stream[index]),
                    }
                    for index, (result, item) in enumerate(zip(tracked, prepared, strict=True))
                ],
                "telemetry_sample_count": len(telemetry_sampler.samples),
                "latest_telemetry_elapsed_s": (
                    None
                    if not telemetry_sampler.samples
                    else telemetry_sampler.samples[-1].get("elapsed_s")
                ),
                "forensic_trace": {
                    "pair": _timeline_trace(pair_timeline),
                    "model_batch": _timeline_trace(
                        processed.timeline,
                        origin_wall_ns=pair_timeline["pair_start"]["wall_ns"],
                    ),
                    "detector": _timeline_trace(
                        getattr(tracker, "last_predict_timeline", None),
                        origin_wall_ns=pair_timeline["pair_start"]["wall_ns"],
                    ),
                    "pose": _timeline_trace(
                        getattr(tracker, "last_pose_timeline", None),
                        origin_wall_ns=pair_timeline["pair_start"]["wall_ns"],
                    ),
                    "pose_preprocess_workers": [
                        trace
                        for markers in getattr(
                            tracker,
                            "last_pose_preprocess_worker_timelines",
                            (),
                        )
                        if (
                            trace := _timeline_trace(
                                markers,
                                origin_wall_ns=pair_timeline["pair_start"]["wall_ns"],
                            )
                        )
                    ],
                    "deferred_recognition": _timeline_trace(
                        deferred.get("timeline") if isinstance(deferred, dict) else None,
                        origin_wall_ns=pair_timeline["pair_start"]["wall_ns"],
                    ),
                    "adaface_owner": _timeline_trace(
                        deferred.get("model_timeline") if isinstance(deferred, dict) else None,
                        origin_wall_ns=pair_timeline["pair_start"]["wall_ns"],
                    ),
                    "nearest_telemetry_sample_index": (
                        None
                        if not telemetry_sampler.samples
                        else telemetry_sampler.samples[-1].get("sample_index")
                    ),
                },
            }
            if pair_log_handle is not None and recorded_pairs < max(0, args.max_recorded_pairs):
                pair_log_handle.write(json.dumps(pair_record, sort_keys=True) + "\n")
                recorded_pairs += 1
                if recorded_pairs % args.pair_log_flush_every == 0:
                    pair_log_handle.flush()
        gpu_profile_state = getattr(args, "gpu_profile_state", {})
        if isinstance(gpu_profile_state, dict):
            _record_gpu_profile_snapshot(
                gpu_profile_state,
                phase="timed_end",
                snapshot=_read_gpu_profile_snapshot(),
            )
            gpu_profile_state["timed_interval_verified"] = bool(
                getattr(args, "gpu_profile_verification_required", False)
            ) and _gpu_timed_interval_verified(gpu_profile_state)
            if (
                is_jetson()
                and bool(getattr(args, "gpu_profile_verification_required", False))
                and timed_pairs > 0
                and not gpu_profile_state["timed_interval_verified"]
            ):
                raise RuntimeError(
                    "requested GPU profile did not remain verified through timed inference: "
                    f"{gpu_profile_state}"
                )
        completed_normally = True
    except Exception as exc:
        run_error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if gc_trace.callback in gc.callbacks:
            gc.callbacks.remove(gc_trace.callback)
        gpu_profile_state = getattr(args, "gpu_profile_state", {})
        if (
            isinstance(gpu_profile_state, dict)
            and gpu_profile_state.get("timed_end") is None
        ):
            _record_gpu_profile_snapshot(
                gpu_profile_state,
                phase="timed_end",
                snapshot=_read_gpu_profile_snapshot(),
            )
            gpu_profile_state["timed_interval_verified"] = bool(
                getattr(args, "gpu_profile_verification_required", False)
            ) and _gpu_timed_interval_verified(gpu_profile_state)
        for capture in captures:
            capture.release()
        if anti_spoof_runner is not None:
            anti_spoof_runner.close()
        if body_reid_model is not None:
            body_reid_model.close()
        source_embedder.close()
        tracker.reset()
        tracker_close = getattr(tracker, "close", None)
        if callable(tracker_close):
            tracker_close()
        telemetry_samples = telemetry_sampler.stop()
        tegrastats_report = tegrastats_capture.stop()
        if pair_log_handle is not None:
            for sample in telemetry_samples:
                pair_log_handle.write(
                    json.dumps(
                        {
                            "record_type": "telemetry",
                            "schema_version": 1,
                            "sample": sample,
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
            pair_log_handle.write(
                json.dumps(
                    {
                        "record_type": "run_end",
                        "schema_version": 1,
                        "completed_normally": completed_normally,
                        "error": run_error,
                        "telemetry_sample_count": len(telemetry_samples),
                        "tegrastats": tegrastats_report,
                    },
                    sort_keys=True,
                )
                + "\n"
            )
            pair_log_handle.flush()
            pair_log_handle.close()
    ended_wall_time = time.time()
    journal_report = _journal_evidence(started_wall_time, ended_wall_time)
    runtime_metadata["ended_at_utc"] = datetime.now(timezone.utc).isoformat()

    confirmed_passage_events = (
        []
        if passage is None
        else [event.payload() for event in passage.events if event.status == "confirmed"]
    )
    fragmentation_candidates = _fragmentation_evidence_candidates(
        passage_evidence_timeline
    )

    result = {
        "config": str(args.config),
        "registry": str(args.registry),
        "embedding_backend": source_embedder.backend_id,
        "completed_normally": completed_normally,
        "gpu_profile": getattr(args, "gpu_profile_state", {}),
        "detector_model": str(config.model.yolo_model),
        "detector_task": str(config.model.yolo_task),
        "tracker_config": str(config.model.tracker),
        "topdown_pose": (
            None
            if topdown_pose_model is None
            else {
                "model": str(topdown_pose_model),
                "input": list(config.model.topdown_pose_input),
                "detect_every": config.model.topdown_detect_every,
                "schedule": config.model.topdown_pose_schedule,
                "cache_frames": config.model.topdown_pose_cache_frames,
                "adaptive_confirm": config.model.topdown_adaptive_confirm,
                "pose_gate_floor_ratio_by_stream": [
                    INSIDE_POSE_BOTTOM_EDGE_RATIO,
                    None,
                ],
            }
        ),
        "pipeline_execution_contract": PRODUCTION_BATCH_EXECUTION_CONTRACT,
        "model_batch_contract": model_batch_contract,
        "target_label": args.target_label,
        "videos": [str(args.video_a), str(args.video_b)],
        "face_path": args.face_path,
        "continuity_rescue_evidence": continuity_rescue_evidence.payload(),
        "body_reid": {
            "enabled": bool(production_config.body_reid.enabled and body_reid_model is not None),
            "model": production_config.body_reid.model,
            "runtime_name": (
                None
                if body_reid_model is None
                else getattr(body_reid_model, "runtime_name", None)
            ),
            "refresh_ms": production_config.body_reid.refresh_ms,
            "max_request_age_ms": production_config.body_reid.max_request_age_ms,
            "max_batch_size": production_config.body_reid.max_batch_size,
            "max_pending": production_config.body_reid.max_pending,
            "active_pair_count": body_reid_pairs,
            "active_pair_ratio": body_reid_pairs / max(1, timed_pairs),
            "embedded_images": body_reid_images,
            "published_embeddings": body_reid_published,
            "peak_pending": peak_pending_body_reid,
            "execution_owner": (
                "v32_passage"
                if passage_runtime is not None and body_reid_model is passage_personvit
                else "shared_slack_queue"
                if body_reid_queue is not None
                else None
            ),
            "queue": None if body_reid_queue is None else body_reid_queue.snapshot(),
            "prepare_ms": _summary(body_reid_prepare_times),
            "inference_ms": _summary(body_reid_times),
            "batch_size": _summary(body_reid_batch_sizes),
            "shared_model_with_production_passage": bool(
                passage_runtime is not None and body_reid_model is passage_personvit
            ),
        },
        "anti_spoof": {
            "enabled": bool(anti_spoof_policy.enabled),
            "mode": anti_spoof_policy.mode,
            "runtime": anti_spoof_policy.runtime,
            "runtime_name": (
                None
                if anti_spoof_runner is None
                else getattr(anti_spoof_runner, "runtime_name", None)
            ),
            "max_batch_size": anti_spoof_policy.max_batch_size,
            "live_threshold": anti_spoof_policy.live_threshold,
            "spoof_threshold": anti_spoof_policy.spoof_threshold,
            "confirm_spoof_hits": anti_spoof_policy.confirm_spoof_hits,
            "retry_ms": anti_spoof_policy.retry_ms,
            "active_pair_count": anti_spoof_pairs,
            "active_pair_ratio": anti_spoof_pairs / max(1, timed_pairs),
            "checks_by_stream": anti_spoof_checks_by_stream,
            "check_count": sum(anti_spoof_checks_by_stream),
            "status_counts": anti_spoof_status_counts,
            "live_score_by_stream": [
                _value_summary(anti_spoof_live_scores[index]) for index in range(2)
            ],
            "spoof_score_by_stream": [
                _value_summary(anti_spoof_spoof_scores[index]) for index in range(2)
            ],
            "batch_size": _summary(anti_spoof_batch_sizes),
            "anti_spoof_ms": _summary(anti_spoof_times),
            "peak_pending": peak_pending_anti_spoof,
        },
        "workload": {
            "scene_name": args.scene_name,
            "scene_class": args.scene_class,
            "loop": bool(args.loop),
            "requested_sample_fps": args.sample_fps,
            "effective_sample_fps": effective_sample_fps,
            "warmup_pairs_requested": args.warmup_pairs,
            "max_pairs_requested": args.max_pairs,
            "deferred_recognition_batch_size": args.deferred_recognition_batch_size,
            "anti_spoof_enabled": bool(anti_spoof_policy.enabled),
            "pair_alignment": args.pair_alignment,
        },
        "run_metadata": runtime_metadata,
        "pose_calibration": {
            "min_keypoint_confidence": float(args.pose_min_confidence),
            "min_eye_span_ratio": float(args.pose_min_eye_span_ratio),
            "max_nose_offset_ratio": args.pose_max_nose_offset_ratio,
            "max_calibration_disagreement_ratio": args.pose_max_calibration_disagreement_ratio,
            "calibration_json": None
            if args.calibration_json is None
            else str(args.calibration_json),
        },
        "native_fps": native_fps,
        "sample_every": sample_every,
        "requested_sample_fps": args.sample_fps,
        "effective_sample_fps": effective_sample_fps,
        "tracker_frame_rates": tracker_frame_rates,
        "input_videos": input_video_metadata,
        "pair_alignment": {
            "strategy": args.pair_alignment,
            "master_stream": "A",
            "master_frames": normalized_master_frames,
            "follower_frames": normalized_follower_frames,
            "shared_master_timestamps": args.pair_alignment == "duration-normalized",
        },
        "frame_accounting": {
            "read_frames_by_stream": read_frames_by_stream,
            "processed_pairs": warmup_pairs + timed_pairs,
            "warmup_pairs": warmup_pairs,
            "timed_pairs": timed_pairs,
            "sample_every_by_stream": sample_every,
            "source_frames_skipped_by_sampling": [
                max(0, (read_frames_by_stream[index] * sample_every[index]) - read_frames_by_stream[index])
                for index in range(2)
            ],
            "note": "For native-rate runs sample_every is one and no source frames are intentionally skipped; EOF asymmetry is reflected by per-stream read counts.",
        },
        "warmup_pairs": warmup_pairs,
        "timed_pairs": timed_pairs,
        "timing_sample_capacity": sample_capacity,
        "timing_sample_counts": {
            "cycle": len(cycle_times),
            "core_cycle": len(core_cycle_times),
            "production_passage": len(production_passage_times),
            "production_passage_personvit": len(production_passage_personvit_times),
            "production_passage_personvit_batch_size": len(production_passage_personvit_batch_sizes),
            "body_reid_prepare": len(body_reid_prepare_times),
            "body_reid": len(body_reid_times),
            "body_reid_batch_size": len(body_reid_batch_sizes),
            "continuity": len(continuity_times),
            "passage_feature": len(passage_feature_times),
            "passage_successor": len(passage_successor_times),
            "baseline_mandatory_cycle": len(baseline_mandatory_cycle_times),
            "scene_face_publish": len(scene_face_publish_times),
            "scene_face_scan": len(scene_face_scan_times),
            "deferred_face_search": len(deferred_face_search_times),
            "deferred_face_search_batch_size": len(deferred_face_search_batch_sizes),
            "deferred_adaface": len(deferred_embed_times),
            "deferred_matching": len(deferred_match_times),
            "deferred_batch_size": len(deferred_batch_sizes),
            "anti_spoof": len(anti_spoof_times),
            "anti_spoof_batch_size": len(anti_spoof_batch_sizes),
            "cadence_overrun": len(cadence_overrun_times),
            "full_pair": len(full_pair_times),
            "read_stream_a": len(read_times_by_stream[0]),
            "read_stream_b": len(read_times_by_stream[1]),
            "tracker": len(tracker_times),
            "prepare": len(prepare_times),
            "scrfd": len(scrfd_times),
            "quality": len(quality_times),
            "adaface_embed": len(embed_times),
            "matching": len(match_times),
            "pose_decode": len(pose_decode_times),
            "tracking": len(tracking_times),
            **{name: len(values) for name, values in predict_breakdowns.items()},
        },
        "cycle_ms": _summary(cycle_times),
        "core_cycle_ms": _summary(core_cycle_times),
        "production_passage": {
            "runtime_mode": None if passage_runtime is None else passage_runtime.mode,
            "runtime_profile_sha256": (
                None if passage_runtime is None else passage_runtime.profile_sha256
            ),
            "cycle_ms": _summary(production_passage_times),
            "personvit_ms": _summary(production_passage_personvit_times),
            "personvit_batch_size": _summary(production_passage_personvit_batch_sizes),
        },
        "continuity_ms": _summary(continuity_times),
        "passage_feature_ms": _summary(passage_feature_times),
        "passage_successor": {
            "enabled": passage_successor_loaded is not None,
            "shadow_only": True,
            "model_path": (
                None
                if args.passage_successor_model is None
                else str(args.passage_successor_model)
            ),
            "model_sha256": (
                None
                if args.passage_successor_model is None
                else _file_sha256(args.passage_successor_model)
            ),
            "metadata_sha256": (
                None
                if args.passage_successor_model is None
                else _file_sha256(Path(f"{args.passage_successor_model}.json"))
            ),
            "architecture": (
                None
                if passage_successor_loaded is None
                else passage_successor_loaded.metadata.get("architecture")
            ),
            "feature_schema": (
                None
                if passage_successor_loaded is None
                else passage_successor_loaded.metadata.get("feature_schema")
            ),
            "sample_hz": (
                None
                if passage_successor_loaded is None
                else passage_successor_loaded.config.sample_hz
            ),
            "model_ms_on_sampled_ticks": _summary(passage_successor_times),
            "events": passage_successor_timeline,
            "ground_truth": (
                None
                if args.passage_ground_truth is None
                else str(args.passage_ground_truth)
            ),
            "score": _score_passage_events(
                passage_successor_timeline,
                passage_ground_truth,
            ),
        },
        "baseline_mandatory_cycle_ms": _summary(baseline_mandatory_cycle_times),
        "scene_face_scan": {
            "enabled": args.face_path == "scene",
            "configured_hz_per_camera": float(args.face_scan_hz),
            "max_input_edge": int(args.face_scan_max_edge),
            "active_pair_count": scene_face_scan_pairs,
            "active_pair_ratio": scene_face_scan_pairs / max(1, timed_pairs),
            "multi_track_scan_count": scene_face_multi_track_scans,
            "publish_ms": _summary(scene_face_publish_times),
            "detector_ms": _summary(scene_face_scan_times),
            "eligible_tracks_per_scan": _value_summary(scene_face_track_counts),
            "crop_long_edge_px": _value_summary(scene_face_crop_long_edges),
            "crop_area_ratio": _value_summary(scene_face_crop_area_ratios),
            "detector_scale": _value_summary(scene_face_detector_scales),
            "detections": scene_face_detections,
            "unambiguous_assignments": scene_face_assigned,
            "quality_accepted": scene_face_accepted,
            "replaced_requests": sum(scanner.replaced_requests for scanner in scene_scanners),
        },
        "deferred_face_search": {
            "enabled": bool(args.deferred_face_search),
            "configured_batch_size": DEFERRED_FACE_SEARCH_BATCH_SIZE,
            "active_pair_count": deferred_face_search_pairs,
            "active_pair_ratio": deferred_face_search_pairs / max(1, timed_pairs),
            "batch_size": _summary(deferred_face_search_batch_sizes),
            "scrfd_ms": _summary(deferred_face_search_times),
            "peak_pending_searches": peak_pending_face_search,
        },
        "deferred_recognition": {
            "configured_batch_size": args.deferred_recognition_batch_size,
            "active_pair_count": deferred_recognition_pairs,
            "active_pair_ratio": deferred_recognition_pairs / max(1, timed_pairs),
            "batch_size": _summary(deferred_batch_sizes),
            "adaface_ms": _summary(deferred_embed_times),
            "matching_ms": _summary(deferred_match_times),
            "peak_pending_faces": peak_pending_faces,
        },
        "cadence": {
            "budget_ms": 1000.0 / max(1.0, effective_sample_fps),
            "overrun_ms": _summary(cadence_overrun_times),
            "overrun_pairs": cadence_overrun_count,
            "overrun_ratio": cadence_overrun_count / max(1, timed_pairs),
        },
        "full_pair_ms_including_replay_read": _summary(full_pair_times),
        "replay_read_ms_by_stream": [
            _summary(read_times_by_stream[index]) for index in range(2)
        ],
        "tracker_call_ms": _summary(tracker_times),
        "predict_breakdown_ms": {name: _summary(values) for name, values in predict_breakdowns.items()},
        "pose_decode_ms": _summary(pose_decode_times),
        "tracking_ms": _summary(tracking_times),
        "recognition_prepare_ms": _summary(prepare_times),
        "scrfd_ms": _summary(scrfd_times),
        "timing_semantics": {
            "cycle_ms": (
                "Production-order compute cycle: shared camera model batch plus production V32 passage, "
                "then at most one ancillary service opportunity. Scene mode finishes pending PAD/AdaFace "
                "before a new CPU face scan; the SCRFD control keeps its existing detector-first order. "
                "Compare this with cadence.budget_ms."
            ),
            "core_cycle_ms": (
                "A/B tracker and recognition-preparation cycle plus any required latest scene-crop copy, "
                "before production V32 passage work."
            ),
            "baseline_mandatory_cycle_ms": (
                "A/B core plus the production V32 passage cycle, including scheduled PersonViT when due. "
                "For scene mode this also includes the bounded crop copy needed before releasing source frames."
            ),
            "cadence_overrun_ms": "Production compute cycle minus the source cadence budget.",
            "adaface_embed_ms": "Total synchronous plus deferred AdaFace time for the cycle.",
            "scrfd_ms": (
                "Synchronous face-candidate preparation time inside process_model_batch. "
                "Deferred SCRFD is reported separately under deferred_face_search."
            ),
        },
        "quality_ms": _summary(quality_times),
        "adaface_embed_ms": _summary(embed_times),
        "synchronous_adaface_embed_ms": _summary(synchronous_embed_times),
        "deferred_adaface_embed_ms": _summary(deferred_embed_times),
        "matching_ms": _summary(match_times),
        "synchronous_matching_ms": _summary(synchronous_match_times),
        "deferred_matching_ms": _summary(deferred_match_times),
        "pipeline_pairs_per_second": 1000.0 / statistics.fmean(cycle_times) if cycle_times else None,
        "replay_pairs_per_second_including_read": (
            1000.0 / statistics.fmean(full_pair_times) if full_pair_times else None
        ),
        "active_stream_ratio": [value / max(1, timed_pairs) for value in active_streams],
        "track_observations": track_observations,
        "unique_track_ids": [len(values) for values in unique_track_ids],
        "face_candidates_by_stream": [value / max(1, timed_pairs) for value in candidates_by_stream],
        "face_checks_by_stream": [value / max(1, timed_pairs) for value in checks_by_stream],
        "face_candidate_count_by_stream": candidates_by_stream,
        "face_check_count_by_stream": checks_by_stream,
        "enrollment_count": store.identity_count(),
        "enrollment_labels": store.labels(),
        "identity_outcomes": {
            "candidate_label_frame_counts": dict(sorted(candidate_label_frames.items())),
            "accepted_label_frame_counts": dict(sorted(accepted_label_frames.items())),
            "target_candidate_frames_by_stream": target_candidate_frames,
            "target_accepted_frames_by_stream": target_accepted_frames,
            "target_candidate_track_counts_by_stream": [
                len(track_ids) for track_ids in target_candidate_track_ids
            ],
            "target_accepted_track_counts_by_stream": [
                len(track_ids) for track_ids in target_accepted_track_ids
            ],
            "target_first_acceptances": target_first_acceptances,
            "timeline_count": len(identity_timeline),
            "identity_timeline": identity_timeline,
        },
        "passage": {
            "enabled": passage is not None,
            "ground_truth": (
                None
                if args.passage_ground_truth is None
                else str(args.passage_ground_truth)
            ),
            "confirmed_events": confirmed_passage_events,
            "score": _score_passage_events(
                confirmed_passage_events,
                passage_ground_truth,
            ),
            "final_snapshot": None if passage_runtime is None else passage_runtime.snapshot(),
            "occupancy_timeline": occupancy_timeline,
            "evidence_timeline": passage_evidence_timeline,
            "emitted_timeline": passage_emitted_timeline,
            "fragmentation_evidence_candidates": fragmentation_candidates,
            "fragmentation_evidence_candidate_count": len(fragmentation_candidates),
            "keying_note": (
                "Replay uses the same production V32/V30PassageRuntime and shared PersonViT cycle "
                "mechanics as the live engine. Internal motion evidence is intentionally not re-created "
                "by a second legacy adapter."
            ),
        },
        "profile": {
            "enabled": bool(
                args.telemetry_interval > 0.0
                or args.pair_log is not None
                or args.tegrastats
            ),
            "schema_version": 1,
            "telemetry_interval_seconds": args.telemetry_interval,
            "telemetry_sample_count": len(telemetry_samples),
            "telemetry_summary": _telemetry_summary(telemetry_samples),
            "telemetry_storage": (
                "pair_trace_jsonl" if args.pair_log is not None else "summary_only"
            ),
            "tegrastats": tegrastats_report,
            "pair_trace": {
                "path": None if args.pair_log is None else str(args.pair_log),
                "schema_version": 1,
                "recorded_pairs": recorded_pairs,
                "max_recorded_pairs": args.max_recorded_pairs,
                "flush_every": args.pair_log_flush_every,
                "includes_warmup": False,
            },
            "journal": journal_report,
        },
        "limitations": [
            "Replay read timing is a file-decode signal, not physical camera DMA or capture-reader timing.",
            "Offline replay has no live latest-frame queue, preview serialization, exposure controller, attendance persistence, or status publication; those remain live-soak measurements. Passage reconciliation and occupancy use the production logic in production order. Deferred AdaFace uses the live round-robin batch selection and reports cadence overruns, but it cannot reproduce exact camera-arrival jitter.",
            "Host telemetry is sampled asynchronously and is useful for correlation, not exact per-stage GPU utilization attribution.",
            "Target identity accounting assumes the requested label is the subject visible in the replay; it does not infer identity ground truth from the video.",
        ],
    }
    pose_embedders = [
        embedder
        for embedder in pipeline_embedders
        if isinstance(embedder, PoseKeypointFaceEmbedder)
    ]
    if pose_embedders:
        fallback_reasons: dict[str, int] = {}
        for embedder in pose_embedders:
            for reason, count in embedder.fallback_reasons.items():
                fallback_reasons[reason] = fallback_reasons.get(reason, 0) + int(count)
        result["pose_path_counts"] = {
            "attempts": sum(embedder.pose_attempts for embedder in pose_embedders),
            "accepted": sum(embedder.pose_accepted for embedder in pose_embedders),
            "rejected": sum(embedder.pose_rejected for embedder in pose_embedders),
            "scrfd_fallbacks": sum(embedder.scrfd_fallbacks for embedder in pose_embedders),
            "fallback_reasons": fallback_reasons,
        }
        result["pose_path_timing_ms"] = [
            {
                "stream": embedder.stream_index,
                "pose_candidate_mean": (
                    embedder.pose_detection_ms / embedder.pose_detection_samples
                    if embedder.pose_detection_samples
                    else None
                ),
                "scrfd_fallback_mean": (
                    embedder.scrfd_fallback_ms / embedder.scrfd_fallback_samples
                    if embedder.scrfd_fallback_samples
                    else None
                ),
            }
            for embedder in pose_embedders
        ]
    return result


def _compact_replay_summary(result: dict[str, object], output: Path) -> dict[str, object]:
    """Small stdout surface for iterative experiments; full evidence stays on disk."""

    identity = result.get("identity_outcomes")
    identity = identity if isinstance(identity, dict) else {}
    scene_scan = result.get("scene_face_scan")
    scene_scan = scene_scan if isinstance(scene_scan, dict) else {}
    cycle = result.get("cycle_ms")
    cycle = cycle if isinstance(cycle, dict) else {}
    return {
        "completed_normally": bool(result.get("completed_normally")),
        "face_path": result.get("face_path"),
        "timed_pairs": result.get("timed_pairs"),
        "pipeline_pairs_per_second": result.get("pipeline_pairs_per_second"),
        "cycle_p95_ms": cycle.get("p95_ms"),
        "candidate_label_frame_counts": identity.get("candidate_label_frame_counts", {}),
        "accepted_label_frame_counts": identity.get("accepted_label_frame_counts", {}),
        "target_first_acceptances": identity.get("target_first_acceptances", []),
        "scene_face_scan": {
            key: scene_scan.get(key)
            for key in (
                "active_pair_count",
                "multi_track_scan_count",
                "detections",
                "unambiguous_assignments",
                "quality_accepted",
                "replaced_requests",
                "eligible_tracks_per_scan",
                "crop_long_edge_px",
                "crop_area_ratio",
                "detector_scale",
            )
            if key in scene_scan
        },
        "output": str(output),
    }


def main() -> None:
    args = _arguments()
    try:
        result = run(args)
    except Exception as exc:
        failure = {
            "schema_version": 1,
            "run_state": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "output": str(args.output),
            "pair_log": None if args.pair_log is None else str(args.pair_log),
            "scene_name": args.scene_name,
            "scene_class": args.scene_class,
            "face_path": args.face_path,
            "gpu_profile": getattr(args, "gpu_profile_state", {
                "requested_profile": args.gpu_profile,
                "requested_clock_mhz": _GPU_PROFILE_CLOCK_MHZ.get(args.gpu_profile),
                "requested_range_mhz": _GPU_PROFILE_RANGES_MHZ.get(args.gpu_profile),
                "verification": "not_started",
            }),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(failure, indent=2), encoding="utf-8")
        print(json.dumps(failure, indent=2))
        print(f"\nSaved failed run report {args.output}")
        raise
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    printable = _compact_replay_summary(result, args.output) if args.summary_only else result
    print(json.dumps(printable, indent=2))
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
