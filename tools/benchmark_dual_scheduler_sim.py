from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import statistics
import sys
from typing import Any

import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcampus.jobs import (  # noqa: E402
    DUAL_CAMERA_BATCH_WAIT_MAX_SECONDS,
    DUAL_CAMERA_BATCH_WAIT_MIN_SECONDS,
    _CameraReadState,
    dual_camera_adaptive_batch_wait_seconds,
    dual_camera_batch_wait_seconds,
)


DEFAULT_RESULTS_PATH = ROOT_DIR / "output" / "dual_scheduler_sim.json"


@dataclass(slots=True)
class SimConfig:
    seconds: float
    seeds: int
    min_fps: float
    max_fps: float
    camera_a_fps: float | None
    camera_b_fps: float | None
    jitter_ms: float
    single_detect_ms: float
    batch_detect_ms: float
    fixed_wait_ms: float | None


@dataclass(slots=True)
class FrameEvent:
    stream: int
    index: int
    timestamp_ms: float
    period_seconds: float


def _frame_events(config: SimConfig, seed: int) -> list[FrameEvent]:
    rng = random.Random(seed)
    events: list[FrameEvent] = []
    for stream in range(2):
        timestamp_ms = 0.0
        index = 0
        fixed_fps = config.camera_a_fps if stream == 0 else config.camera_b_fps
        while timestamp_ms < config.seconds * 1000.0:
            fps = float(fixed_fps) if fixed_fps is not None else rng.uniform(config.min_fps, config.max_fps)
            period_ms = 1000.0 / fps
            jitter_ms = rng.uniform(-config.jitter_ms, config.jitter_ms) if config.jitter_ms else 0.0
            timestamp_ms += max(1.0, period_ms + jitter_ms)
            events.append(FrameEvent(stream=stream, index=index, timestamp_ms=timestamp_ms, period_seconds=period_ms / 1000.0))
            index += 1
    events.sort(key=lambda event: event.timestamp_ms)
    return events


def _summary(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"avg": None, "p50": None, "p95": None, "max": None}
    return {
        "avg": round(float(statistics.fmean(values)), 3),
        "p50": round(float(statistics.median(values)), 3),
        "p95": round(float(np.percentile(values, 95)), 3),
        "max": round(max(values), 3),
    }


def _collect_arrivals(
    events: list[FrameEvent],
    cursor: int,
    now_ms: float,
    states: dict[str, _CameraReadState],
) -> int:
    while cursor < len(events) and events[cursor].timestamp_ms <= now_ms:
        event = events[cursor]
        slot_id = "A" if event.stream == 0 else "B"
        states[slot_id] = _CameraReadState(
            frame=np.zeros((1, 1, 3), dtype=np.uint8),
            timestamp_ms=event.timestamp_ms,
            frame_index=event.index,
            period_seconds=event.period_seconds,
        )
        cursor += 1
    return cursor


def _ready_slots(states: dict[str, _CameraReadState], last_processed: dict[str, int]) -> list[str]:
    return [
        slot_id
        for slot_id in ("A", "B")
        if states[slot_id].frame is not None and states[slot_id].frame_index > last_processed[slot_id]
    ]


def _run_strategy(config: SimConfig, events: list[FrameEvent], strategy: str) -> dict[str, Any]:
    states = {"A": _CameraReadState(), "B": _CameraReadState()}
    last_processed = {"A": -1, "B": -1}
    cursor = 0
    now_ms = 0.0
    batches: list[int] = []
    latencies_ms: list[float] = []
    stream_counts = {"A": 0, "B": 0}
    nominal_wait = config.fixed_wait_ms / 1000.0 if config.fixed_wait_ms is not None else dual_camera_batch_wait_seconds((config.min_fps, config.max_fps))

    while now_ms < config.seconds * 1000.0 or any(_ready_slots(states, last_processed)):
        if cursor < len(events) and not _ready_slots(states, last_processed):
            now_ms = max(now_ms, events[cursor].timestamp_ms)
        cursor = _collect_arrivals(events, cursor, now_ms, states)
        ready = _ready_slots(states, last_processed)
        if not ready:
            if cursor >= len(events):
                break
            continue

        if strategy == "lockstep":
            if len(ready) == 1 and cursor < len(events):
                missing = "B" if ready[0] == "A" else "A"
                while cursor < len(events) and events[cursor].timestamp_ms <= config.seconds * 1000.0:
                    now_ms = max(now_ms, events[cursor].timestamp_ms)
                    cursor = _collect_arrivals(events, cursor, now_ms, states)
                    ready = _ready_slots(states, last_processed)
                    if missing in ready:
                        break
            ready = _ready_slots(states, last_processed)
        elif len(ready) == 1:
            if strategy == "no_wait":
                wait_seconds = 0.0
            elif strategy == "fixed":
                wait_seconds = nominal_wait
            elif strategy == "adaptive":
                wait_seconds = dual_camera_adaptive_batch_wait_seconds(ready, states, nominal_wait, now_ms=now_ms)
            else:
                raise ValueError(f"Unknown strategy: {strategy}")
            if wait_seconds > 0.0:
                wait_until_ms = min(now_ms + wait_seconds * 1000.0, config.seconds * 1000.0)
                if cursor < len(events):
                    wait_until_ms = min(wait_until_ms, events[cursor].timestamp_ms)
                now_ms = max(now_ms, wait_until_ms)
                cursor = _collect_arrivals(events, cursor, now_ms, states)
                ready = _ready_slots(states, last_processed)

        if not ready:
            continue
        detect_ms = config.batch_detect_ms if len(ready) == 2 else config.single_detect_ms
        finish_ms = now_ms + detect_ms
        for slot_id in ready:
            last_processed[slot_id] = states[slot_id].frame_index
            stream_counts[slot_id] += 1
            latencies_ms.append(finish_ms - states[slot_id].timestamp_ms)
        batches.append(len(ready))
        now_ms = finish_ms

    elapsed_seconds = max(now_ms / 1000.0, 0.001)
    return {
        "strategy": strategy,
        "processed": dict(stream_counts),
        "processed_fps": {slot_id: round(count / elapsed_seconds, 2) for slot_id, count in stream_counts.items()},
        "avg_batch_size": round(float(statistics.fmean(batches)), 3) if batches else None,
        "single_batches": sum(1 for size in batches if size == 1),
        "two_batches": sum(1 for size in batches if size == 2),
        "two_batch_ratio": round(sum(1 for size in batches if size == 2) / len(batches), 3) if batches else None,
        "latency_ms": _summary(latencies_ms),
    }


def run(config: SimConfig) -> dict[str, Any]:
    strategies = ("no_wait", "fixed", "adaptive", "lockstep")
    aggregate: dict[str, list[dict[str, Any]]] = {strategy: [] for strategy in strategies}
    for seed in range(config.seeds):
        events = _frame_events(config, seed)
        for strategy in strategies:
            aggregate[strategy].append(_run_strategy(config, events, strategy))

    results: list[dict[str, Any]] = []
    for strategy, runs in aggregate.items():
        results.append(
            {
                "strategy": strategy,
                "avg_batch_size": round(float(statistics.fmean(run["avg_batch_size"] for run in runs if run["avg_batch_size"] is not None)), 3),
                "two_batch_ratio": round(float(statistics.fmean(run["two_batch_ratio"] for run in runs if run["two_batch_ratio"] is not None)), 3),
                "processed_fps": {
                    slot_id: round(float(statistics.fmean(run["processed_fps"][slot_id] for run in runs)), 2)
                    for slot_id in ("A", "B")
                },
                "latency_ms": {
                    key: round(float(statistics.fmean(run["latency_ms"][key] for run in runs if run["latency_ms"][key] is not None)), 3)
                    for key in ("avg", "p50", "p95", "max")
                },
            }
        )
    return {
        "config": asdict(config),
        "scheduler_bounds_ms": {
            "min": DUAL_CAMERA_BATCH_WAIT_MIN_SECONDS * 1000.0,
            "max": DUAL_CAMERA_BATCH_WAIT_MAX_SECONDS * 1000.0,
        },
        "results": results,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simulate dual-camera YOLO microbatch scheduling under random camera FPS.")
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--seeds", type=int, default=200)
    parser.add_argument("--min-fps", type=float, default=20.0)
    parser.add_argument("--max-fps", type=float, default=40.0)
    parser.add_argument("--camera-a-fps", type=float, default=None, help="Fixed FPS for stream A. Overrides random min/max FPS for A.")
    parser.add_argument("--camera-b-fps", type=float, default=None, help="Fixed FPS for stream B. Overrides random min/max FPS for B.")
    parser.add_argument("--jitter-ms", type=float, default=5.0)
    parser.add_argument("--single-detect-ms", type=float, default=22.0)
    parser.add_argument("--batch-detect-ms", type=float, default=30.0)
    parser.add_argument("--fixed-wait-ms", type=float, default=None)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = SimConfig(
        seconds=args.seconds,
        seeds=args.seeds,
        min_fps=args.min_fps,
        max_fps=args.max_fps,
        camera_a_fps=args.camera_a_fps,
        camera_b_fps=args.camera_b_fps,
        jitter_ms=args.jitter_ms,
        single_detect_ms=args.single_detect_ms,
        batch_detect_ms=args.batch_detect_ms,
        fixed_wait_ms=args.fixed_wait_ms,
    )
    result = run(config)
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
