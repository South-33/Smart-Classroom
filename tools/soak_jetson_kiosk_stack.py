from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcampus.preview_ipc import default_ipc_dir, read_status  # noqa: E402


SERVICES = {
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


def run_soak(*, duration_seconds: float, interval_seconds: float, ipc_dir: Path) -> dict[str, Any]:
    started = time.monotonic()
    deadline = started + duration_seconds
    service_pids: dict[str, list[int]] = {name: [] for name in SERVICES}
    service_memory: dict[str, list[float]] = {name: [] for name in SERVICES}
    available_memory: list[float] = []
    fps_by_slot: dict[str, list[float]] = {"A": [], "B": []}
    frame_indices = {"A": -1, "B": -1}
    unchanged_runs = {"A": 0, "B": 0}
    max_unchanged_runs = {"A": 0, "B": 0}
    missing_or_stale_status_samples = 0
    failed_status_samples = 0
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

        status = read_status(ipc_dir=ipc_dir, max_age_seconds=3.0)
        if status is None:
            missing_or_stale_status_samples += 1
        else:
            if status.get("state") != "running":
                failed_status_samples += 1
            jobs = status.get("jobs") or {}
            for slot_id in ("A", "B"):
                job = jobs.get(slot_id) or {}
                metrics = job.get("metrics") or {}
                fps = metrics.get("current_processed_fps", metrics.get("processed_fps"))
                if isinstance(fps, (int, float)):
                    fps_by_slot[slot_id].append(float(fps))
                current_index = int(job.get("preview_frame_index", -1))
                if current_index >= 0 and current_index == frame_indices[slot_id]:
                    unchanged_runs[slot_id] += 1
                else:
                    unchanged_runs[slot_id] = 0
                max_unchanged_runs[slot_id] = max(max_unchanged_runs[slot_id], unchanged_runs[slot_id])
                frame_indices[slot_id] = current_index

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
    return {
        "duration_seconds": round(time.monotonic() - started, 3),
        "sample_count": sample_count,
        "missing_or_stale_status_samples": missing_or_stale_status_samples,
        "non_running_status_samples": failed_status_samples,
        "service_pid_changes": pid_changes,
        "fps": {slot_id: _summary(values) for slot_id, values in fps_by_slot.items()},
        "combined_fps": _summary(
            [a + b for a, b in zip(fps_by_slot["A"], fps_by_slot["B"], strict=False)]
        ),
        "max_unchanged_preview_samples": max_unchanged_runs,
        "service_memory_mib": service_memory_summary,
        "available_memory_mib": _summary([value / (1024**2) for value in available_memory]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Soak the detached Jetson engine and both display clients")
    parser.add_argument("--duration", type=float, default=120.0)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--ipc-dir", type=Path, default=default_ipc_dir())
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.duration <= 0 or args.interval <= 0:
        raise SystemExit("Duration and interval must be positive")
    result = run_soak(
        duration_seconds=args.duration,
        interval_seconds=args.interval,
        ipc_dir=args.ipc_dir,
    )
    document = json.dumps(result, indent=2)
    print(document)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(document + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
