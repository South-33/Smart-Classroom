from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "pipeline" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcampus.preview_ipc import default_ipc_dir, read_status  # noqa: E402


SERVICES = {
    "telemetry": "smartcampus-telemetry.service",
    "engine": "smartcampus-engine.service",
    "kiosk": "smartcampus-kiosk.service",
    "operator_display": "smartcampus-operator-display.service",
    "operator": "smartcampus-operator.service",
}


def _service_pid(unit: str) -> int:
    result = subprocess.run(
        ["systemctl", "--user", "show", "--property=MainPID", "--value", unit],
        check=False,
        capture_output=True,
        text=True,
    )
    try:
        return int(result.stdout.strip())
    except ValueError:
        return 0


def _service_memory_bytes(unit: str) -> int | None:
    result = subprocess.run(
        ["systemctl", "--user", "show", "--property=MemoryCurrent", "--value", unit],
        check=False,
        capture_output=True,
        text=True,
    )
    try:
        value = int(result.stdout.strip())
    except ValueError:
        return None
    return value if value >= 0 else None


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


def _window_values(
    samples: list[tuple[float, float]],
    *,
    start: float,
    end: float,
) -> list[float]:
    return [value for elapsed, value in samples if start <= elapsed <= end]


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
) -> dict[str, Any]:
    started = time.monotonic()
    started_wall_time = time.time()
    deadline = started + duration_seconds
    service_pids: dict[str, list[int]] = {name: [] for name in SERVICES}
    service_memory: dict[str, list[float]] = {name: [] for name in SERVICES}
    available_memory: list[float] = []
    fps_by_slot: dict[str, list[float]] = {"A": [], "B": []}
    combined_samples: list[tuple[float, float]] = []
    rss_samples: list[tuple[float, float]] = []
    detector_p50_samples: list[tuple[float, float]] = []
    temperatures: list[float] = []
    oc3_samples: list[int] = []
    batching_ratios: list[float] = []
    max_camera_restarts = {"A": 0, "B": 0}
    max_ring_no_free_slots = {"A": 0, "B": 0}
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
            pid = _service_pid(unit)
            service_pids[name].append(pid)
            value = _service_memory_bytes(unit)
            if value is not None:
                service_memory[name].append(float(value))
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
                max_camera_restarts[slot_id] = max(max_camera_restarts[slot_id], restarts)
                ring_no_free_slots = int(
                    (stream.get("capture_health") or {}).get("ring_no_free_slots") or 0
                )
                max_ring_no_free_slots[slot_id] = max(
                    max_ring_no_free_slots[slot_id],
                    ring_no_free_slots,
                )
            health = status.get("health") or {}
            batching_ratio = health.get("batching_ratio")
            if isinstance(batching_ratio, (int, float)):
                batching_ratios.append(float(batching_ratio))
            elapsed = time.monotonic() - started
            if len(current_fps) == 2:
                combined_samples.append((elapsed, sum(current_fps.values())))
            rss = health.get("process_rss_bytes")
            if isinstance(rss, (int, float)):
                rss_samples.append((elapsed, float(rss)))
            detector = (
                ((health.get("global_stages") or {}).get("yolo_ms") or {}).get("p50_30s")
            )
            if isinstance(detector, (int, float)):
                detector_p50_samples.append((elapsed, float(detector)))
            for key in ("cpu_temp_c", "gpu_temp_c"):
                value = health.get(key)
                if isinstance(value, (int, float)):
                    temperatures.append(float(value))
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
    stable_start = min(1800.0, max(60.0, duration_seconds * 0.10))
    comparison_window = min(1800.0, max(60.0, duration_seconds * 0.20))
    initial_fps = _window_values(
        combined_samples,
        start=stable_start,
        end=min(duration_seconds, stable_start + comparison_window),
    )
    final_fps = _window_values(
        combined_samples,
        start=max(stable_start, duration_seconds - comparison_window),
        end=duration_seconds,
    )
    initial_detector = _window_values(
        detector_p50_samples,
        start=stable_start,
        end=min(duration_seconds, stable_start + comparison_window),
    )
    final_detector = _window_values(
        detector_p50_samples,
        start=max(stable_start, duration_seconds - comparison_window),
        end=duration_seconds,
    )
    stable_rss = _window_values(
        rss_samples,
        start=stable_start,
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
    observed_engine_pids = {pid for pid in service_pids["engine"] if pid > 0}
    allowed_missing_status = max(1, round(sample_count * 0.01))
    initial_and_final_fps_available = bool(initial_fps and final_fps)
    initial_and_final_detector_available = bool(initial_detector and final_detector)
    gates = {
        "engine_pid_stable": (
            len(observed_engine_pids) == 1
            and all(pid > 0 for pid in service_pids["engine"])
        ),
        "status_healthy": (
            missing_or_stale_after_grace <= allowed_missing_status
            and failed_status_after_grace == 0
        ),
        "both_cameras_progressing": (
            all(fps_by_slot.values())
            and all(value < 3 for value in max_unchanged_runs.values())
        ),
        "no_camera_reader_restart": not any(max_camera_restarts.values()),
        "no_ring_exhaustion": not any(max_ring_no_free_slots.values()),
        "journal_query_succeeded": journal_error is None,
        "no_runtime_failure_log": journal_error is None and not failures,
        "no_oc3_increment": len(oc3_samples) >= 2 and oc3_samples[-1] == oc3_samples[0],
        "rss_growth_within_256_mib": (
            rss_growth_mib is not None and rss_growth_mib <= 256.0
        ),
        "detector_p50_within_15_percent": (
            initial_and_final_detector_available
            and final_detector_median <= initial_detector_median * 1.15
        ),
        "normalized_fps_at_least_90_percent": (
            initial_and_final_fps_available
            and final_fps_median >= initial_fps_median * 0.90
        ),
        "combined_fps_at_least_40": (
            initial_and_final_fps_available
            and statistics.median([value for _elapsed, value in combined_samples]) >= 40.0
            and final_fps_median >= 40.0
        ),
        "paired_batching_at_least_99_percent": (
            bool(batching_ratios) and statistics.median(batching_ratios) >= 0.99
        ),
        "temperature_below_70c": bool(temperatures) and max(temperatures) < 70.0,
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
        "camera_reader_restarts": max_camera_restarts,
        "ring_no_free_slots": max_ring_no_free_slots,
        "fps": {slot_id: _summary(values) for slot_id, values in fps_by_slot.items()},
        "combined_fps": _summary([value for _elapsed, value in combined_samples]),
        "max_unchanged_preview_samples": max_unchanged_runs,
        "service_memory_mib": service_memory_summary,
        "available_memory_mib": _summary([value / (1024**2) for value in available_memory]),
        "stable_comparison": {
            "initial_combined_fps_median": (
                None if initial_fps_median is None else round(initial_fps_median, 3)
            ),
            "final_combined_fps_median": (
                None if final_fps_median is None else round(final_fps_median, 3)
            ),
            "initial_detector_p50_ms": (
                None if initial_detector_median is None else round(initial_detector_median, 3)
            ),
            "final_detector_p50_ms": (
                None if final_detector_median is None else round(final_detector_median, 3)
            ),
            "rss_growth_after_stabilization_mib": (
                None if rss_growth_mib is None else round(rss_growth_mib, 3)
            ),
            "max_temperature_c": None if not temperatures else round(max(temperatures), 1),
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
    result = run_soak(
        duration_seconds=duration_seconds,
        interval_seconds=args.interval,
        ipc_dir=args.ipc_dir,
        startup_grace_seconds=args.startup_grace_seconds,
    )
    document = json.dumps(result, indent=2)
    print(document)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(document + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
