"""Require the complete accelerated production stack to be healthy."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
from pathlib import Path
import sys
import time
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "pipeline" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcampus.runtime.preview_ipc import default_ipc_dir, read_status  # noqa: E402
from smartcampus.runtime.recorder_status import (  # noqa: E402
    default_recorder_status_path,
    read_recorder_status,
)


REQUIRED_SLOTS = ("A", "B")
ACTIVE_RECORDER_MODES = {"background", "event"}
THROUGHPUT_FRACTION = 0.90
MAX_BOARD_POWER_W = 25.0
MAX_TEMPERATURE_C = 70.0


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _rate(stream: Mapping[str, Any], source: str) -> float | None:
    if source == "capture":
        capture_health = _mapping(stream.get("capture_health"))
        metrics = _mapping(capture_health.get("capture"))
    else:
        metrics = _mapping(stream.get("processed"))
    value = metrics.get("current_2s")
    return float(value) if isinstance(value, (int, float)) else None


def evaluate_runtime(
    status: Mapping[str, Any] | None,
    recorder: Mapping[str, Any] | None,
) -> dict[str, Any]:
    failures: list[str] = []
    status = _mapping(status)
    health = _mapping(status.get("health"))
    streams = _mapping(status.get("streams"))

    if not status:
        failures.append("engine status is unavailable or stale")
    elif status.get("state") != "running":
        failures.append(f"engine state is {status.get('state')!r}, not 'running'")

    runtimes = {
        "YOLO": health.get("yolo_runtime"),
        "top-down pose": health.get("topdown_pose_runtime"),
        "AdaFace": health.get("adaface_runtime"),
    }
    if runtimes["YOLO"] != "tensorrt":
        failures.append(f"YOLO runtime is {runtimes['YOLO']!r}, not TensorRT")
    if runtimes["top-down pose"] != "tensorrt":
        failures.append(
            f"top-down pose runtime is {runtimes['top-down pose']!r}, not TensorRT"
        )
    if not str(runtimes["AdaFace"] or "").startswith("tensorrt-fp16/"):
        failures.append(f"AdaFace runtime is {runtimes['AdaFace']!r}, not TensorRT FP16")

    anti_spoof = _mapping(health.get("anti_spoof"))
    if anti_spoof.get("enabled"):
        if str(anti_spoof.get("mode") or "").strip().lower() != "enforce":
            failures.append(
                f"anti-spoof mode is {anti_spoof.get('mode')!r}, not enforced"
            )
        if not str(anti_spoof.get("runtime") or "").startswith("tensorrt-fp16/"):
            failures.append(
                f"anti-spoof runtime is {anti_spoof.get('runtime')!r}, not TensorRT FP16"
            )

    target_rate = health.get("target_pair_fps")
    minimum_rate = (
        float(target_rate) * THROUGHPUT_FRACTION
        if isinstance(target_rate, (int, float)) and target_rate > 0
        else None
    )
    stream_report: dict[str, Any] = {}
    for slot_id in REQUIRED_SLOTS:
        stream = _mapping(streams.get(slot_id))
        capture_rate = _rate(stream, "capture")
        processed_rate = _rate(stream, "processed")
        stream_report[slot_id] = {
            "camera": _mapping(stream.get("camera")).get("name"),
            "frame_index": stream.get("frame_index"),
            "capture_fps": capture_rate,
            "processed_fps": processed_rate,
        }
        if not stream:
            failures.append(f"camera slot {slot_id} is missing")
            continue
        if not isinstance(stream.get("frame_index"), int) or stream.get("frame_index", -1) < 0:
            failures.append(f"camera slot {slot_id} has no current frame")
        if minimum_rate is None:
            failures.append("target pair rate is unavailable")
            minimum_rate = 1.0
        if capture_rate is None or capture_rate < minimum_rate:
            failures.append(
                f"camera slot {slot_id} capture rate {capture_rate!r} is below {minimum_rate:.2f} FPS"
            )
        if processed_rate is None or processed_rate < minimum_rate:
            failures.append(
                f"camera slot {slot_id} processed rate {processed_rate!r} is below {minimum_rate:.2f} FPS"
            )

    recording_source_error = health.get("recording_source_error")
    if recording_source_error:
        failures.append(f"recording source publisher failed: {recording_source_error}")

    board_power_w = health.get("board_power_w")
    if isinstance(board_power_w, (int, float)) and board_power_w > MAX_BOARD_POWER_W:
        failures.append(f"board power {board_power_w:.3f} W exceeds {MAX_BOARD_POWER_W:.1f} W")
    temperatures = [
        float(value)
        for value in (health.get("cpu_temp_c"), health.get("gpu_temp_c"))
        if isinstance(value, (int, float))
    ]
    if temperatures and max(temperatures) >= MAX_TEMPERATURE_C:
        failures.append(
            f"temperature {max(temperatures):.1f} C reaches the {MAX_TEMPERATURE_C:.1f} C limit"
        )

    recorder = _mapping(recorder)
    if not recorder:
        failures.append("recorder status is unavailable or stale")
    else:
        mode = str(recorder.get("mode") or "")
        if mode not in ACTIVE_RECORDER_MODES:
            failures.append(f"recorder mode is {mode!r}, not active")
        if recorder.get("health_allowed") is not True:
            failures.append(
                f"recorder health gate is closed: {recorder.get('health_reasons')!r}"
            )
        source_age = recorder.get("source_age_seconds")
        if not isinstance(source_age, (int, float)) or source_age > 3.0:
            failures.append(f"recorder source age is {source_age!r}, expected at most 3 seconds")
        if recorder.get("last_error"):
            failures.append(f"recorder error: {recorder.get('last_error')}")

    return {
        "status": "failed" if failures else "ok",
        "failures": failures,
        "engine": {
            "state": status.get("state"),
            "age_seconds": status.get("age_seconds"),
            "runtimes": runtimes,
            "target_pair_fps": target_rate,
            "minimum_accepted_fps": minimum_rate,
            "board_power_w": board_power_w,
            "cpu_temp_c": health.get("cpu_temp_c"),
            "gpu_temp_c": health.get("gpu_temp_c"),
            "streams": stream_report,
        },
        "recorder": {
            "mode": recorder.get("mode"),
            "age_seconds": recorder.get("age_seconds"),
            "source_age_seconds": recorder.get("source_age_seconds"),
            "effective_fps": recorder.get("effective_fps"),
            "writer_drops": recorder.get("writer_drops"),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Require accelerated inference, fresh cameras, and the recorder."
    )
    parser.add_argument("--ipc-dir", type=Path, default=default_ipc_dir())
    parser.add_argument(
        "--recorder-status",
        type=Path,
        default=default_recorder_status_path(),
    )
    parser.add_argument("--wait-seconds", type=float, default=0.0)
    parser.add_argument("--json", action="store_true")
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print one success line; failures always retain their actionable details.",
    )
    return parser.parse_args()


def _success_summary(report: Mapping[str, Any]) -> str:
    engine = _mapping(report.get("engine"))
    streams = _mapping(engine.get("streams"))
    recorder = _mapping(report.get("recorder"))
    rates: list[str] = []
    for slot in REQUIRED_SLOTS:
        rate = _mapping(streams.get(slot)).get("processed_fps")
        rates.append(
            f"{slot} {float(rate):.1f} FPS"
            if isinstance(rate, (int, float))
            else f"{slot} ? FPS"
        )
    temperatures = [
        value
        for value in (engine.get("cpu_temp_c"), engine.get("gpu_temp_c"))
        if isinstance(value, (int, float))
    ]
    temperature = "n/a" if not temperatures else f"{max(temperatures):.1f} C"
    board_power = engine.get("board_power_w")
    power = (
        f"{float(board_power):.2f} W"
        if isinstance(board_power, (int, float))
        else "power n/a"
    )
    recorder_fps = recorder.get("effective_fps")
    recorder_rate = (
        f"{float(recorder_fps):g} FPS"
        if isinstance(recorder_fps, (int, float))
        else "? FPS"
    )
    return (
        "Production runtime: PASS "
        f"(TensorRT detector/pose/face; {', '.join(rates)}; "
        f"recorder {recorder.get('mode')} {recorder_rate}; {power}; {temperature})"
    )


def main() -> int:
    args = parse_args()
    deadline = time.monotonic() + max(0.0, args.wait_seconds)
    report: dict[str, Any]
    while True:
        report = evaluate_runtime(
            read_status(ipc_dir=args.ipc_dir, max_age_seconds=5.0),
            read_recorder_status(path=args.recorder_status, max_age_seconds=10.0),
        )
        if report["status"] == "ok" or time.monotonic() >= deadline:
            break
        time.sleep(1.0)

    if args.summary and report["status"] == "ok":
        print(_success_summary(report))
    elif args.json or report["status"] == "ok":
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print("Production runtime check failed:", file=sys.stderr)
        for failure in report["failures"]:
            print(f"- {failure}", file=sys.stderr)
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
