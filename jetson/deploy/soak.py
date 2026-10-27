from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import replace
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "."
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pipeline.preview.ipc import default_ipc_dir, read_status  # noqa: E402


SERVICES = {
    "telemetry": "smartcampus-telemetry.service",
    "engine": "smartcampus-engine.service",
    "recorder": "smartcampus-recorder.service",
    "media": "smartcampus-media.service",
    "remote": "smartcampus-remote.service",
    "shared": "smartcampus-shared.service",
    "terminal": "smartcampus-terminal.service",
}


def _process_cpu_snapshot() -> dict[int, tuple[str, int, int, int]]:
    """Read process CPU ticks, start time and PPID; no command lines or user data."""
    result = {}
    with os.scandir("/proc") as entries:
        for entry in entries:
            if not entry.name.isdecimal():
                continue
            descriptor = None
            try:
                # proc stat is one short record. Avoid constructing a buffered
                # Python file object for every PID; the benchmark reads hundreds
                # of these once per second solely for interval CPU attribution.
                descriptor = os.open(
                    entry.path + "/stat",
                    os.O_RDONLY | getattr(os, "O_CLOEXEC", 0),
                )
                value = os.read(descriptor, 4096)
                end = value.rindex(b")")
                fields = value[end + 2:].split()
                result[int(entry.name)] = (
                    value[value.index(b"(") + 1:end].decode(errors="replace"),
                    int(fields[11]) + int(fields[12]),
                    int(fields[19]),
                    int(fields[1]),
                )
            except (OSError, ValueError, IndexError):
                continue
            finally:
                if descriptor is not None:
                    try:
                        os.close(descriptor)
                    except OSError:
                        pass
    return result


def _process_cpu_delta(before, after, elapsed_seconds: float) -> list[dict[str, object]]:
    ticks = os.sysconf("SC_CLK_TCK")
    rows = []
    for pid, (name, cpu_ticks, start_ticks, ppid) in after.items():
        previous = before.get(pid)
        if previous is None or previous[2] != start_ticks:
            continue
        percent = 100.0 * (cpu_ticks - previous[1]) / ticks / max(0.001, elapsed_seconds)
        parent = after.get(ppid)
        rows.append({
            "pid": pid,
            "ppid": ppid,
            "start_ticks": previous[2],
            "process": name,
            "parent_process": None if parent is None else parent[0],
            "cpu_percent_one_core": round(percent, 2),
        })
    return sorted(rows, key=lambda row: row["cpu_percent_one_core"], reverse=True)[:20]


@contextmanager
def _recording_stress(ipc_dir: Path, fps: float):
    """Add a bounded IPC recording client; temporary videos are removed on exit."""
    if fps <= 0:
        yield None
        return
    from pipeline.recording.ipc import RecordingStreamReader, request_recording_pair
    from pipeline.recording.writer import DualPreviewRecorder

    stop = threading.Event()
    report = {"target_fps": fps, "submitted_pairs": 0, "source_misses": 0, "error": None}

    def record(root: Path) -> None:
        os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 19)
        recorder = DualPreviewRecorder(root=root, fps=fps, source="soak-stress")
        readers = [RecordingStreamReader(slot, ipc_dir=ipc_dir) for slot in ("A", "B")]
        try:
            recorder.start()
            next_pair = time.monotonic()
            while not stop.is_set():
                request_recording_pair(ipc_dir)
                items = [reader.read() for reader in readers]
                if all(item is not None and item.age_seconds < 1.0 for item in items):
                    # Keep this temporary compute test out of identity/event evidence.
                    if recorder.submit(*(replace(item, metadata={}) for item in items)):
                        report["submitted_pairs"] += 1
                else:
                    report["source_misses"] += 1
                next_pair += 1.0 / fps
                stop.wait(max(0.0, next_pair - time.monotonic()))
                next_pair = max(next_pair, time.monotonic())
        except Exception as exc:
            report["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            try:
                recorder.stop()
            except Exception as exc:
                report["error"] = f"{type(exc).__name__}: {exc}"
            report["written_pairs"] = recorder.written_pairs
            report["dropped_pairs"] = recorder.dropped_pairs
            report["error"] = report["error"] or recorder.error
            for reader in readers:
                reader.close()

    with tempfile.TemporaryDirectory(prefix="smartcampus-soak-recording-") as directory:
        worker = threading.Thread(target=record, args=(Path(directory),), name="soak-recording-client")
        worker.start()
        try:
            yield report
        finally:
            stop.set()
            worker.join(timeout=10.0)
            if worker.is_alive():
                raise RuntimeError("Soak recording client did not stop")


def _service_snapshot(unit: str) -> tuple[int, int | None, int | None]:
    result = subprocess.run(
        [
            "systemctl",
            "--user",
            "show",
            "--property=MainPID",
            "--property=NRestarts",
            "--property=MemoryCurrent",
            unit,
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    values = {
        name: value
        for line in result.stdout.splitlines()
        if "=" in line
        for name, value in [line.split("=", 1)]
    }

    def number(name: str, *, default: int | None) -> int | None:
        try:
            value = int(values.get(name, ""))
        except ValueError:
            return default
        return value if value >= 0 else default

    return (
        int(number("MainPID", default=0) or 0),
        number("NRestarts", default=None),
        number("MemoryCurrent", default=None),
    )


def _available_memory_bytes() -> int | None:
    try:
        lines = Path("/proc/meminfo").read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    return None


def _summary(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {
        "min": round(min(values), 3),
        "median": round(statistics.median(values), 3),
        "max": round(max(values), 3),
        "last": round(values[-1], 3),
    }


def _boolean_expectation_gate(samples: list[bool], expectation: str) -> bool:
    if expectation == "ignore":
        return True
    if not samples:
        return False
    if expectation == "enabled":
        return all(samples)
    if expectation == "disabled":
        return not any(samples)
    raise ValueError(f"unsupported boolean expectation: {expectation}")


def _passage_worker_gate(
    *,
    required: bool,
    enabled_samples: list[bool],
    worker_sample_count: int,
    worker_states: list[str],
    worker_errors: list[str],
    dropped_batches: list[int],
    queue_depths: list[int],
    queue_capacities: list[int],
    submitted_batches: list[int],
    processed_batches: list[int],
) -> bool:
    """Require lossless, progressing evidence from the enabled Passage worker."""

    if not required:
        return True
    if not enabled_samples or not all(enabled_samples):
        return False
    if worker_sample_count != len(enabled_samples):
        return False
    if not worker_states or set(worker_states) != {"running"}:
        return False
    if worker_errors:
        return False
    if not dropped_batches or max(dropped_batches) != min(dropped_batches):
        return False
    if (
        not queue_depths
        or len(queue_depths) != len(queue_capacities)
        or any(capacity < 1 or depth >= capacity for depth, capacity in zip(queue_depths, queue_capacities, strict=True))
    ):
        return False
    if len(submitted_batches) < 2 or len(processed_batches) < 2:
        return False
    return (
        submitted_batches[-1] > submitted_batches[0]
        and processed_batches[-1] > processed_batches[0]
    )


def _window_values(
    samples: list[tuple[float, float]],
    *,
    start: float,
    end: float,
) -> list[float]:
    return [value for elapsed, value in samples if start <= elapsed <= end]


def _comparison_windows(
    duration_seconds: float,
    startup_grace_seconds: float,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return independent early/late windows for both quick and long soaks."""

    duration = max(0.001, float(duration_seconds))
    stable_start = min(
        1800.0,
        max(float(startup_grace_seconds), duration * 0.10),
        duration * 0.40,
    )
    remaining = max(0.001, duration - stable_start)
    window = min(1800.0, max(1.0, duration * 0.20), remaining / 2.0)
    return (
        (stable_start, stable_start + window),
        (duration - window, duration),
    )


def _counter_summary(values: list[int]) -> dict[str, int | bool | None]:
    return {
        "start": None if not values else values[0],
        "end": None if not values else values[-1],
        "minimum": None if not values else min(values),
        "maximum": None if not values else max(values),
        "changed": len(values) < 2 or min(values) != max(values),
    }


def _journal_failures(started_wall_time: float) -> tuple[list[str], str | None]:
    result = subprocess.run(
        [
            "journalctl",
            f"_SYSTEMD_USER_UNIT={SERVICES['engine']}",
            "--since",
            f"@{started_wall_time:.3f}",
            "--no-pager",
            "-o",
            "cat",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    markers = (
        "out of memory",
        "nvmap",
        "cpu inference fallback",
        "cuda error",
        "fatal engine",
        "production engine failed",
        "cublas_status_alloc_failed",
        "cudacachingallocator",
        "nvmapmemalloc",
    )
    failures = [
        line.strip()
        for line in result.stdout.splitlines()
        if any(marker in line.casefold() for marker in markers)
    ][-50:]
    error = None if result.returncode == 0 else result.stderr.strip() or f"exit {result.returncode}"
    return failures, error


def run_soak(
    *,
    duration_seconds: float,
    interval_seconds: float,
    ipc_dir: Path,
    startup_grace_seconds: float = 20.0,
    expect_passage: str = "disabled",
) -> dict[str, Any]:
    if expect_passage not in {"disabled", "enabled", "ignore"}:
        raise ValueError("expect_passage must be one of: disabled, enabled, ignore")
    started = time.monotonic()
    started_wall_time = time.time()
    process_cpu_before = _process_cpu_snapshot()
    deadline = started + duration_seconds
    service_pids: dict[str, list[int]] = {name: [] for name in SERVICES}
    service_restarts: dict[str, list[int]] = {name: [] for name in SERVICES}
    service_memory: dict[str, list[float]] = {name: [] for name in SERVICES}
    available_memory: list[float] = []
    fps_by_slot: dict[str, list[float]] = {"A": [], "B": []}
    combined_samples: list[tuple[float, float]] = []
    pair_rate_samples: list[tuple[float, float]] = []
    target_pair_rates: list[float] = []
    rss_samples: list[tuple[float, float]] = []
    detector_p50_samples: list[tuple[float, float]] = []
    scene_load_samples: dict[str, list[float]] = {
        metric: []
        for metric in ("detection_count", "tracker_active_count", "pose_fresh_count")
    }
    passage_enabled_samples: list[bool] = []
    passage_wall_samples: dict[str, list[float]] = {
        key: [] for key in ("p50_30s", "p95_30s")
    }
    passage_modes: list[str] = []
    passage_worker_sample_count = 0
    passage_worker_states: list[str] = []
    passage_worker_errors: list[str] = []
    passage_worker_dropped_batches: list[int] = []
    passage_worker_queue_depths: list[int] = []
    passage_worker_queue_capacities: list[int] = []
    passage_worker_submitted_batches: list[int] = []
    passage_worker_processed_batches: list[int] = []
    passage_worker_timing_samples: dict[str, dict[str, list[float]]] = {
        metric: {key: [] for key in ("p50_30s", "p95_30s")}
        for metric in ("compute_ms", "lag_ms")
    }
    preparation_samples: dict[str, dict[str, list[float]]] = {
        slot_id: {key: [] for key in ("p50_30s", "p95_30s")}
        for slot_id in ("A", "B")
    }
    batch_wall_samples: dict[str, list[float]] = {
        key: [] for key in ("p50_30s", "p95_30s")
    }
    inference_input_samples = {slot_id: {"usable": 0, "suppressed": 0} for slot_id in ("A", "B")}
    temperatures: list[float] = []
    board_power_w: list[float] = []
    oc3_samples: list[int] = []
    batching_ratios: list[float] = []
    camera_restart_samples: dict[str, list[int]] = {"A": [], "B": []}
    camera_reconnect_samples: dict[str, list[int]] = {"A": [], "B": []}
    camera_connection_states: dict[str, list[str]] = {"A": [], "B": []}
    ring_no_free_slot_samples: dict[str, list[int]] = {"A": [], "B": []}
    adaface_runtimes: list[str] = []
    yolo_runtimes: list[str] = []
    memory_pressure_states: list[str] = []
    frame_indices = {"A": -1, "B": -1}
    unchanged_runs = {"A": 0, "B": 0}
    max_unchanged_runs = {"A": 0, "B": 0}
    missing_or_stale_status_samples = 0
    failed_status_samples = 0
    missing_or_stale_after_grace = 0
    failed_status_after_grace = 0
    sample_count = 0
    next_progress = started

    while time.monotonic() < deadline:
        sample_count += 1
        for name, unit in SERVICES.items():
            pid, restart_count, memory_bytes = _service_snapshot(unit)
            service_pids[name].append(pid)
            if restart_count is not None:
                service_restarts[name].append(restart_count)
            if memory_bytes is not None:
                service_memory[name].append(float(memory_bytes))
        available = _available_memory_bytes()
        if available is not None:
            available_memory.append(float(available))

        elapsed = time.monotonic() - started
        within_startup_grace = elapsed < startup_grace_seconds
        status = read_status(ipc_dir=ipc_dir, max_age_seconds=3.0)
        if status is None:
            missing_or_stale_status_samples += 1
            if not within_startup_grace:
                missing_or_stale_after_grace += 1
        else:
            if status.get("state") != "running":
                failed_status_samples += 1
                if not within_startup_grace:
                    failed_status_after_grace += 1
            streams = status.get("streams") or {}
            current_fps: dict[str, float] = {}
            for slot_id in ("A", "B"):
                stream = streams.get(slot_id) or {}
                metrics = stream.get("processed") or {}
                fps = metrics.get("current_2s")
                if isinstance(fps, (int, float)):
                    fps_by_slot[slot_id].append(float(fps))
                    current_fps[slot_id] = float(fps)
                current_index = int(stream.get("preview_frame_index", -1))
                if current_index >= 0 and current_index == frame_indices[slot_id]:
                    unchanged_runs[slot_id] += 1
                else:
                    unchanged_runs[slot_id] = 0
                max_unchanged_runs[slot_id] = max(max_unchanged_runs[slot_id], unchanged_runs[slot_id])
                frame_indices[slot_id] = current_index
                restarts = int((stream.get("capture_health") or {}).get("reader_restarts") or 0)
                camera_restart_samples[slot_id].append(restarts)
                reconnects = int(
                    (stream.get("capture_health") or {}).get("camera_reconnects") or 0
                )
                camera_reconnect_samples[slot_id].append(reconnects)
                connection_state = (stream.get("capture_health") or {}).get(
                    "camera_connection_state"
                )
                if isinstance(connection_state, str):
                    camera_connection_states[slot_id].append(connection_state)
                ring_no_free_slots = int(
                    (stream.get("capture_health") or {}).get("ring_no_free_slots") or 0
                )
                ring_no_free_slot_samples[slot_id].append(ring_no_free_slots)
                preparation = ((stream.get("capture_health") or {}).get("capture_stages") or {}).get(
                    "detector_prepare_ms", {}
                )
                if not within_startup_grace:
                    signal = stream.get("detector_signal") or {}
                    usable = not signal.get("enabled", False) or signal.get("usable", True)
                    inference_input_samples[slot_id]["usable" if usable else "suppressed"] += 1
                    for key, values in preparation_samples[slot_id].items():
                        value = preparation.get(key)
                        if isinstance(value, (int, float)):
                            values.append(float(value))
            health = status.get("health") or {}
            batching_ratio = health.get("batching_ratio")
            if isinstance(batching_ratio, (int, float)):
                batching_ratios.append(float(batching_ratio))
            elapsed = time.monotonic() - started
            batch_rate = health.get("batch_rate") or {}
            pair_rate = batch_rate.get("current_30s")
            if not isinstance(pair_rate, (int, float)):
                pair_rate = batch_rate.get("current_2s")
            if isinstance(pair_rate, (int, float)):
                pair_rate_samples.append((elapsed, float(pair_rate)))
            target_pair_rate = health.get("target_pair_fps")
            if isinstance(target_pair_rate, (int, float)):
                target_pair_rates.append(float(target_pair_rate))
            adaface_runtime = health.get("adaface_runtime")
            if isinstance(adaface_runtime, str):
                adaface_runtimes.append(adaface_runtime)
            yolo_runtime = health.get("yolo_runtime")
            if isinstance(yolo_runtime, str):
                yolo_runtimes.append(yolo_runtime)
            memory_pressure = health.get("memory_pressure")
            if isinstance(memory_pressure, str):
                memory_pressure_states.append(memory_pressure)
            if not within_startup_grace:
                passage = status.get("passage") or {}
                passage_enabled_samples.append(passage.get("enabled") is True)
                passage_mode = str(passage.get("mode") or "").strip().lower()
                if passage_mode:
                    passage_modes.append(passage_mode)
                if passage.get("enabled") is True:
                    worker = passage.get("worker")
                    if isinstance(worker, dict):
                        passage_worker_sample_count += 1
                        state = worker.get("state")
                        if isinstance(state, str):
                            passage_worker_states.append(state)
                        error = worker.get("error")
                        if error not in (None, ""):
                            passage_worker_errors.append(str(error))
                        for field, values in (
                            ("dropped_batches", passage_worker_dropped_batches),
                            ("queue_depth", passage_worker_queue_depths),
                            ("queue_capacity", passage_worker_queue_capacities),
                            ("submitted_batches", passage_worker_submitted_batches),
                            ("processed_batches", passage_worker_processed_batches),
                        ):
                            value = worker.get(field)
                            if isinstance(value, (int, float)):
                                values.append(int(value))
                        for metric, samples in passage_worker_timing_samples.items():
                            metric_payload = worker.get(metric) or {}
                            if not isinstance(metric_payload, dict):
                                continue
                            for key, values in samples.items():
                                value = metric_payload.get(key)
                                if isinstance(value, (int, float)):
                                    values.append(float(value))
            if len(current_fps) == 2:
                combined_samples.append((elapsed, sum(current_fps.values())))
            rss = health.get("process_rss_bytes")
            if isinstance(rss, (int, float)):
                rss_samples.append((elapsed, float(rss)))
            stages = health.get("global_stages") or {}
            if not within_startup_grace:
                for key, values in batch_wall_samples.items():
                    value = (stages.get("batch_total_ms") or {}).get(key)
                    if isinstance(value, (int, float)):
                        values.append(float(value))
                for metric, values in scene_load_samples.items():
                    value = (stages.get(metric) or {}).get("p50_30s")
                    if isinstance(value, (int, float)):
                        values.append(float(value))
                for key, values in passage_wall_samples.items():
                    value = (stages.get("passage_ms") or {}).get(key)
                    if isinstance(value, (int, float)):
                        values.append(float(value))
            detector = (stages.get("yolo_ms") or {}).get("p50_30s")
            if isinstance(detector, (int, float)):
                detector_p50_samples.append((elapsed, float(detector)))
            for key in ("cpu_temp_c", "gpu_temp_c"):
                value = health.get(key)
                if isinstance(value, (int, float)):
                    temperatures.append(float(value))
            power = health.get("board_power_w")
            if isinstance(power, (int, float)):
                board_power_w.append(float(power))
            oc3 = health.get("oc3_count")
            if isinstance(oc3, int):
                oc3_samples.append(oc3)

        now = time.monotonic()
        if now >= next_progress:
            combined = sum(values[-1] for values in fps_by_slot.values() if values)
            free_gib = 0.0 if not available_memory else available_memory[-1] / (1024**3)
            print(f"[{now - started:6.1f}s] combined={combined:5.1f} FPS available={free_gib:4.2f} GiB", flush=True)
            next_progress = now + 15.0
        time.sleep(min(interval_seconds, max(0.0, deadline - time.monotonic())))

    pid_changes = {
        name: len({pid for pid in values if pid > 0}) - 1
        for name, values in service_pids.items()
    }
    service_memory_summary: dict[str, Any] = {}
    for name, values in service_memory.items():
        summary = _summary([value / (1024**2) for value in values])
        service_memory_summary[name] = summary
        if summary is not None:
            summary["growth_mib"] = round((values[-1] - values[0]) / (1024**2), 3)
    initial_window, final_window = _comparison_windows(
        duration_seconds,
        startup_grace_seconds,
    )
    initial_fps = _window_values(
        combined_samples,
        start=initial_window[0],
        end=initial_window[1],
    )
    final_fps = _window_values(
        combined_samples,
        start=final_window[0],
        end=final_window[1],
    )
    initial_detector = _window_values(
        detector_p50_samples,
        start=initial_window[0],
        end=initial_window[1],
    )
    final_detector = _window_values(
        detector_p50_samples,
        start=final_window[0],
        end=final_window[1],
    )
    final_pair_rates = _window_values(
        pair_rate_samples,
        start=final_window[0],
        end=final_window[1],
    )
    stable_rss = _window_values(
        rss_samples,
        start=initial_window[0],
        end=duration_seconds,
    )
    initial_fps_median = statistics.median(initial_fps) if initial_fps else None
    final_fps_median = statistics.median(final_fps) if final_fps else None
    initial_detector_median = statistics.median(initial_detector) if initial_detector else None
    final_detector_median = statistics.median(final_detector) if final_detector else None
    rss_growth_mib = (
        None
        if len(stable_rss) < 2
        else (stable_rss[-1] - stable_rss[0]) / (1024**2)
    )
    failures, journal_error = _journal_failures(started_wall_time)
    stable_service_pids = {
        name: len({pid for pid in values if pid > 0}) == 1 and all(pid > 0 for pid in values)
        for name, values in service_pids.items()
    }
    unchanged_service_restarts = {
        name: len(values) >= 2 and min(values) == max(values)
        for name, values in service_restarts.items()
    }
    camera_restart_counters = {
        slot_id: _counter_summary(values)
        for slot_id, values in camera_restart_samples.items()
    }
    camera_reconnect_counters = {
        slot_id: _counter_summary(values)
        for slot_id, values in camera_reconnect_samples.items()
    }
    ring_counters = {
        slot_id: _counter_summary(values)
        for slot_id, values in ring_no_free_slot_samples.items()
    }
    allowed_missing_status = max(1, round(sample_count * 0.01))
    initial_and_final_fps_available = bool(initial_fps and final_fps)
    initial_and_final_detector_available = bool(initial_detector and final_detector)
    pair_rate_target = (
        None if not target_pair_rates else statistics.median(target_pair_rates) * 0.95
    )
    pair_rate_values = [value for _elapsed, value in pair_rate_samples]
    available_memory_mib = [value / (1024**2) for value in available_memory]
    service_memory_growth_limits_mib = {
        "telemetry": 32.0,
        "engine": 256.0,
        "recorder": 64.0,
        "remote": 96.0,
        "portal": 64.0,
        "terminal": 128.0,
    }
    service_memory_growth_ok = all(
        isinstance(service_memory_summary.get(name), dict)
        and isinstance(service_memory_summary[name].get("growth_mib"), (int, float))
        and float(service_memory_summary[name]["growth_mib"]) <= limit
        for name, limit in service_memory_growth_limits_mib.items()
    )
    passage_worker_required = expect_passage == "enabled" or any(passage_enabled_samples)
    passage_worker_timing_observed = all(
        passage_worker_timing_samples[metric][key]
        for metric in ("compute_ms", "lag_ms")
        for key in ("p50_30s", "p95_30s")
    )
    passage_worker_healthy = _passage_worker_gate(
        required=passage_worker_required,
        enabled_samples=passage_enabled_samples,
        worker_sample_count=passage_worker_sample_count,
        worker_states=passage_worker_states,
        worker_errors=passage_worker_errors,
        dropped_batches=passage_worker_dropped_batches,
        queue_depths=passage_worker_queue_depths,
        queue_capacities=passage_worker_queue_capacities,
        submitted_batches=passage_worker_submitted_batches,
        processed_batches=passage_worker_processed_batches,
    )
    gates = {
        "all_service_pids_stable": bool(stable_service_pids)
        and all(stable_service_pids.values()),
        "no_service_restart_increment": bool(unchanged_service_restarts)
        and all(unchanged_service_restarts.values()),
        "status_healthy": (
            missing_or_stale_after_grace <= allowed_missing_status
            and failed_status_after_grace == 0
        ),
        "both_cameras_progressing": (
            all(fps_by_slot.values())
            and all(value < 3 for value in max_unchanged_runs.values())
        ),
        "no_camera_reader_restart_increment": all(
            item["changed"] is False for item in camera_restart_counters.values()
        ),
        "no_camera_reconnect_increment": all(
            item["changed"] is False for item in camera_reconnect_counters.values()
        ),
        "both_cameras_remained_connected": all(
            bool(values) and set(values) == {"connected"}
            for values in camera_connection_states.values()
        ),
        "no_ring_exhaustion_increment": all(
            item["changed"] is False for item in ring_counters.values()
        ),
        "journal_query_succeeded": journal_error is None,
        "no_runtime_failure_log": journal_error is None and not failures,
        "no_oc3_increment": len(oc3_samples) >= 2 and oc3_samples[-1] == oc3_samples[0],
        "rss_growth_within_256_mib": (
            rss_growth_mib is not None and rss_growth_mib <= 256.0
        ),
        "all_service_memory_growth_bounded": service_memory_growth_ok,
        "detector_call_p50_within_15_percent": (
            initial_and_final_detector_available
            and final_detector_median <= initial_detector_median * 1.15
        ),
        "normalized_fps_at_least_90_percent": (
            initial_and_final_fps_available
            and final_fps_median >= initial_fps_median * 0.90
        ),
        "pair_rate_at_least_95_percent_of_target": (
            pair_rate_target is not None
            and bool(pair_rate_values)
            and bool(final_pair_rates)
            and statistics.median(pair_rate_values) >= pair_rate_target
            and statistics.median(final_pair_rates) >= pair_rate_target
        ),
        "paired_batching_at_least_99_percent": (
            bool(batching_ratios) and statistics.median(batching_ratios) >= 0.99
        ),
        "temperature_below_70c": bool(temperatures) and max(temperatures) < 70.0,
        "board_power_at_most_25w": bool(board_power_w) and max(board_power_w) <= 25.0,
        "available_memory_at_least_512_mib": bool(available_memory_mib)
        and min(available_memory_mib) >= 512.0,
        "memory_pressure_normal": bool(memory_pressure_states)
        and set(memory_pressure_states) == {"normal"},
        "adaface_tensorrt_active": bool(adaface_runtimes)
        and all(value.startswith("tensorrt-fp16/") for value in adaface_runtimes),
        "yolo_tensorrt_active": bool(yolo_runtimes)
        and set(yolo_runtimes) == {"tensorrt"},
        "passage_state_matches_expectation": _boolean_expectation_gate(
            passage_enabled_samples,
            expect_passage,
        ),
        "passage_timing_observed_when_required": (
            expect_passage != "enabled"
            or (
                passage_worker_timing_observed
            )
        ),
        "passage_worker_healthy_when_required": passage_worker_healthy,
    }
    return {
        "duration_seconds": round(time.monotonic() - started, 3),
        "startup_grace_seconds": round(startup_grace_seconds, 3),
        "sample_count": sample_count,
        "missing_or_stale_status_samples": missing_or_stale_status_samples,
        "non_running_status_samples": failed_status_samples,
        "missing_or_stale_status_samples_after_grace": missing_or_stale_after_grace,
        "non_running_status_samples_after_grace": failed_status_after_grace,
        "service_pid_changes": pid_changes,
        "service_pid_stable": stable_service_pids,
        "service_restart_counters": {
            name: _counter_summary(values)
            for name, values in service_restarts.items()
        },
        "camera_reader_restart_counters": camera_restart_counters,
        "camera_reconnect_counters": camera_reconnect_counters,
        "camera_connection_states": {
            slot_id: sorted(set(values))
            for slot_id, values in camera_connection_states.items()
        },
        "ring_no_free_slot_counters": ring_counters,
        "optional_features": {
            "passage_enabled_observed": any(passage_enabled_samples),
            "passage_expectation": expect_passage,
            "passage_modes_observed": sorted(set(passage_modes)),
            "passage_worker_required": passage_worker_required,
        },
        "fps": {slot_id: _summary(values) for slot_id, values in fps_by_slot.items()},
        "combined_fps": _summary([value for _elapsed, value in combined_samples]),
        "pair_rate": _summary(pair_rate_values),
        "process_cpu_over_soak": {
            "note": "Interval CPU use, 100% equals one core. Processes must exist at both endpoints; capture children are separate rows.",
            "top_processes": _process_cpu_delta(process_cpu_before, _process_cpu_snapshot(), time.monotonic() - started),
            "service_pids": {name: values[-1] if values else None for name, values in service_pids.items()},
        },
        "timing_windows_after_grace": {
            "note": "Summaries of rolling 30-second percentiles, not pooled frame percentiles.",
            "inference_input_samples": inference_input_samples,
            "scene_load_p50_30s": {
                metric: _summary(values)
                for metric, values in scene_load_samples.items()
            },
            "camera_prepare_ms": {
                slot_id: {key: _summary(values) for key, values in metrics.items()}
                for slot_id, metrics in preparation_samples.items()
            },
            "batch_total_ms": {key: _summary(values) for key, values in batch_wall_samples.items()},
            "passage_ms": {key: _summary(values) for key, values in passage_wall_samples.items()},
            "passage_worker": {
                "sample_count": passage_worker_sample_count,
                "states": sorted(set(passage_worker_states)),
                "errors": passage_worker_errors[-10:],
                "dropped_batches": _counter_summary(passage_worker_dropped_batches),
                "queue_depth": _summary([float(value) for value in passage_worker_queue_depths]),
                "queue_capacity": _summary(
                    [float(value) for value in passage_worker_queue_capacities]
                ),
                "submitted_batches": _counter_summary(passage_worker_submitted_batches),
                "processed_batches": _counter_summary(passage_worker_processed_batches),
                "compute_ms": {
                    key: _summary(values)
                    for key, values in passage_worker_timing_samples["compute_ms"].items()
                },
                "lag_ms": {
                    key: _summary(values)
                    for key, values in passage_worker_timing_samples["lag_ms"].items()
                },
            },
        },
        "target_pair_fps": None
        if not target_pair_rates
        else round(statistics.median(target_pair_rates), 3),
        "max_unchanged_preview_samples": max_unchanged_runs,
        "service_memory_mib": service_memory_summary,
        "service_memory_growth_limits_mib": service_memory_growth_limits_mib,
        "available_memory_mib": _summary([value / (1024**2) for value in available_memory]),
        "stable_comparison": {
            "initial_window_seconds": [round(value, 3) for value in initial_window],
            "final_window_seconds": [round(value, 3) for value in final_window],
            "initial_combined_fps_median": (
                None if initial_fps_median is None else round(initial_fps_median, 3)
            ),
            "final_combined_fps_median": (
                None if final_fps_median is None else round(final_fps_median, 3)
            ),
            "final_pair_rate_median": (
                None
                if not final_pair_rates
                else round(statistics.median(final_pair_rates), 3)
            ),
            "detector_timing_metric": "yolo_ms",
            "initial_detector_call_p50_ms": (
                None if initial_detector_median is None else round(initial_detector_median, 3)
            ),
            "final_detector_call_p50_ms": (
                None if final_detector_median is None else round(final_detector_median, 3)
            ),
            "rss_growth_after_stabilization_mib": (
                None if rss_growth_mib is None else round(rss_growth_mib, 3)
            ),
            "max_temperature_c": None if not temperatures else round(max(temperatures), 1),
            "max_board_power_w": None if not board_power_w else round(max(board_power_w), 3),
            "oc3_start": None if not oc3_samples else oc3_samples[0],
            "oc3_end": None if not oc3_samples else oc3_samples[-1],
        },
        "runtime_failure_logs": failures,
        "journal_query_error": journal_error,
        "gates": gates,
        "passed": all(gates.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Soak the detached Jetson engine and both display clients")
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument("--duration", type=float, help="Duration in seconds")
    duration.add_argument("--duration-hours", type=float, help="Duration in hours")
    parser.add_argument("--interval", "--interval-seconds", type=float, default=1.0)
    parser.add_argument(
        "--startup-grace-seconds",
        type=float,
        default=20.0,
        help="Exclude expected engine initialization status from health gates.",
    )
    parser.add_argument("--ipc-dir", type=Path, default=default_ipc_dir())
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--expect-passage",
        choices=("disabled", "enabled", "ignore"),
        default="disabled",
        help=(
            "Expected live Passage state after startup grace. Use 'enabled' when Passage "
            "is part of the runtime under test, when evaluating Passage."
        ),
    )
    parser.add_argument("--recording-stress-fps", type=float, default=0.0, help="Add a low-priority temporary IPC recording client, up to 15 FPS, while normal recording remains active.")
    args = parser.parse_args()
    duration_seconds = (
        120.0
        if args.duration is None and args.duration_hours is None
        else (
            float(args.duration)
            if args.duration is not None
            else float(args.duration_hours) * 3600.0
        )
    )
    if duration_seconds <= 0 or args.interval <= 0 or args.startup_grace_seconds < 0:
        raise SystemExit(
            "Duration and interval must be positive; startup grace cannot be negative"
        )
    if not 0 <= args.recording_stress_fps <= 15:
        raise SystemExit("Recording stress must be between 0 and 15 FPS")
    with _recording_stress(args.ipc_dir, args.recording_stress_fps) as recording:
        result = run_soak(
            duration_seconds=duration_seconds,
            interval_seconds=args.interval,
            ipc_dir=args.ipc_dir,
            startup_grace_seconds=args.startup_grace_seconds,
            expect_passage=args.expect_passage,
        )
    if recording is not None:
        result["extra_recording_stress"] = recording
        result["gates"]["extra_recording_healthy"] = bool(
            not recording["error"] and recording.get("written_pairs", 0) > 0
            and recording.get("dropped_pairs", 0) == 0
            and recording.get("written_pairs", 0) >= duration_seconds * args.recording_stress_fps * 0.90
        )
        result["passed"] = all(result["gates"].values())
    document = json.dumps(result, indent=2)
    print(document)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(document + "\n", encoding="utf-8")
    if not result["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
