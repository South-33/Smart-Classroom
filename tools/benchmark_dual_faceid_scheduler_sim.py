from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import statistics
import sys
from typing import Any

import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcampus.jobs import dual_camera_batch_wait_seconds  # noqa: E402


DEFAULT_RESULTS_PATH = ROOT_DIR / "output" / "dual_faceid_scheduler_sim.json"


@dataclass(slots=True)
class SimConfig:
    seconds: float
    camera_a_fps: float
    camera_b_fps: float
    batch_wait_ms: float | None
    yolo_single_ms: float
    yolo_batch_ms: float
    face_prep_ms: float
    adaface_single_ms: float
    adaface_batch_ms: float
    render_ms: float


@dataclass(slots=True)
class FrameState:
    index: int = -1
    timestamp_ms: float = 0.0


@dataclass(slots=True)
class Worker:
    slot: int
    finish_ms: float
    frame_index: int
    detect_ms: float
    face_ms: float
    render_ms: float


def _summary(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"avg": None, "p50": None, "p95": None, "max": None}
    return {
        "avg": round(float(statistics.fmean(values)), 3),
        "p50": round(float(statistics.median(values)), 3),
        "p95": round(float(np.percentile(values, 95)), 3),
        "max": round(float(max(values)), 3),
    }


def _next_arrival_ms(period_ms: float, next_index: int) -> float:
    return next_index * period_ms


def _ready_slots(
    states: list[FrameState],
    last_processed: list[int],
    busy_until: list[float],
    now_ms: float,
) -> list[int]:
    return [
        slot
        for slot in range(2)
        if states[slot].index > last_processed[slot] and busy_until[slot] <= now_ms
    ]


def _collect_arrivals(
    *,
    now_ms: float,
    periods_ms: list[float],
    next_indices: list[int],
    states: list[FrameState],
    duration_ms: float,
) -> None:
    for slot in range(2):
        while _next_arrival_ms(periods_ms[slot], next_indices[slot]) <= now_ms and _next_arrival_ms(
            periods_ms[slot],
            next_indices[slot],
        ) <= duration_ms:
            states[slot] = FrameState(
                index=next_indices[slot],
                timestamp_ms=_next_arrival_ms(periods_ms[slot], next_indices[slot]),
            )
            next_indices[slot] += 1


def _finish_workers(
    *,
    workers: list[Worker],
    now_ms: float,
    busy_until: list[float],
    processed: list[int],
    latencies: list[float],
    face_times: list[float],
    render_times: list[float],
    states_by_frame: dict[tuple[int, int], float],
) -> list[Worker]:
    active: list[Worker] = []
    for worker in workers:
        if worker.finish_ms > now_ms:
            active.append(worker)
            continue
        busy_until[worker.slot] = 0.0
        processed[worker.slot] += 1
        timestamp_ms = states_by_frame[(worker.slot, worker.frame_index)]
        latencies.append(worker.finish_ms - timestamp_ms)
        face_times.append(worker.face_ms)
        render_times.append(worker.render_ms)
    return active


def run_strategy(config: SimConfig, strategy: str) -> dict[str, Any]:
    """Run one scheduling strategy.

    Strategies:
    - split_downstream: current no-cross-stream face-ID path. Scheduler only runs YOLO;
      each slot runs face prep + single AdaFace + render in its worker.
    - shared_on_scheduler: current cross-stream face-ID shape. Scheduler runs YOLO,
      then face prep for all ready slots and one shared AdaFace call before workers render.
    - shared_worker_barrier: candidate shape. Scheduler starts per-slot face-prep workers
      immediately; if both preps finish, shared AdaFace runs once before render. This is
      idealized but shows the upper bound if the scheduler is kept free.
    """
    duration_ms = config.seconds * 1000.0
    periods_ms = [1000.0 / config.camera_a_fps, 1000.0 / config.camera_b_fps]
    batch_wait_ms = (
        config.batch_wait_ms
        if config.batch_wait_ms is not None
        else dual_camera_batch_wait_seconds((config.camera_a_fps, config.camera_b_fps)) * 1000.0
    )
    next_indices = [0, 0]
    states = [FrameState(), FrameState()]
    states_by_frame: dict[tuple[int, int], float] = {}
    last_processed = [-1, -1]
    busy_until = [0.0, 0.0]
    workers: list[Worker] = []
    now_ms = 0.0
    yolo_times: list[float] = []
    face_times: list[float] = []
    render_times: list[float] = []
    latencies: list[float] = []
    batch_sizes: list[int] = []
    processed = [0, 0]
    scheduler_blocked_ms = 0.0

    while now_ms <= duration_ms or workers:
        workers = _finish_workers(
            workers=workers,
            now_ms=now_ms,
            busy_until=busy_until,
            processed=processed,
            latencies=latencies,
            face_times=face_times,
            render_times=render_times,
            states_by_frame=states_by_frame,
        )
        _collect_arrivals(
            now_ms=now_ms,
            periods_ms=periods_ms,
            next_indices=next_indices,
            states=states,
            duration_ms=duration_ms,
        )
        ready = _ready_slots(states, last_processed, busy_until, now_ms)
        if len(ready) == 1 and now_ms <= duration_ms:
            wait_until = min(now_ms + batch_wait_ms, duration_ms)
            next_other_arrival = min(
                (
                    _next_arrival_ms(periods_ms[slot], next_indices[slot])
                    for slot in range(2)
                    if slot not in ready
                ),
                default=wait_until,
            )
            wait_until = min(wait_until, next_other_arrival)
            if wait_until > now_ms:
                now_ms = wait_until
                _collect_arrivals(
                    now_ms=now_ms,
                    periods_ms=periods_ms,
                    next_indices=next_indices,
                    states=states,
                    duration_ms=duration_ms,
                )
                workers = _finish_workers(
                    workers=workers,
                    now_ms=now_ms,
                    busy_until=busy_until,
                    processed=processed,
                    latencies=latencies,
                    face_times=face_times,
                    render_times=render_times,
                    states_by_frame=states_by_frame,
                )
                ready = _ready_slots(states, last_processed, busy_until, now_ms)

        if not ready:
            next_times = [
                _next_arrival_ms(periods_ms[slot], next_indices[slot])
                for slot in range(2)
                if _next_arrival_ms(periods_ms[slot], next_indices[slot]) <= duration_ms
            ]
            next_worker = min((worker.finish_ms for worker in workers), default=None)
            candidates = next_times + ([] if next_worker is None else [next_worker])
            if not candidates:
                break
            now_ms = max(now_ms, min(candidates))
            continue

        batch_size = len(ready)
        yolo_ms = config.yolo_batch_ms if batch_size == 2 else config.yolo_single_ms
        detect_finish_ms = now_ms + yolo_ms
        yolo_times.append(yolo_ms)
        batch_sizes.append(batch_size)
        for slot in ready:
            last_processed[slot] = states[slot].index
            busy_until[slot] = float("inf")
            states_by_frame[(slot, states[slot].index)] = states[slot].timestamp_ms

        if strategy == "split_downstream":
            for slot in ready:
                face_ms = config.face_prep_ms + config.adaface_single_ms
                finish_ms = detect_finish_ms + face_ms + config.render_ms
                workers.append(
                    Worker(
                        slot=slot,
                        finish_ms=finish_ms,
                        frame_index=states[slot].index,
                        detect_ms=yolo_ms,
                        face_ms=face_ms,
                        render_ms=config.render_ms,
                    )
                )
            now_ms = detect_finish_ms
            continue

        if strategy == "shared_on_scheduler":
            face_ms = (config.face_prep_ms * batch_size) + (
                config.adaface_batch_ms if batch_size == 2 else config.adaface_single_ms
            )
            scheduler_blocked_ms += face_ms
            workers_start_ms = detect_finish_ms + face_ms
            for slot in ready:
                workers.append(
                    Worker(
                        slot=slot,
                        finish_ms=workers_start_ms + config.render_ms,
                        frame_index=states[slot].index,
                        detect_ms=yolo_ms,
                        face_ms=face_ms,
                        render_ms=config.render_ms,
                    )
                )
            now_ms = workers_start_ms
            continue

        if strategy == "shared_worker_barrier":
            face_ms = config.face_prep_ms + (config.adaface_batch_ms if batch_size == 2 else config.adaface_single_ms)
            finish_ms = detect_finish_ms + face_ms + config.render_ms
            for slot in ready:
                workers.append(
                    Worker(
                        slot=slot,
                        finish_ms=finish_ms,
                        frame_index=states[slot].index,
                        detect_ms=yolo_ms,
                        face_ms=face_ms,
                        render_ms=config.render_ms,
                    )
                )
            now_ms = detect_finish_ms
            continue

        raise ValueError(f"Unknown strategy: {strategy}")

    elapsed_seconds = max(config.seconds, 0.001)
    return {
        "strategy": strategy,
        "processed": {"A": processed[0], "B": processed[1]},
        "processed_fps": {"A": round(processed[0] / elapsed_seconds, 3), "B": round(processed[1] / elapsed_seconds, 3)},
        "avg_batch_size": round(float(statistics.fmean(batch_sizes)), 3) if batch_sizes else None,
        "two_batch_ratio": round(sum(1 for size in batch_sizes if size == 2) / len(batch_sizes), 3) if batch_sizes else None,
        "single_batches": sum(1 for size in batch_sizes if size == 1),
        "two_batches": sum(1 for size in batch_sizes if size == 2),
        "scheduler_blocked_face_ms": round(scheduler_blocked_ms, 3),
        "yolo_ms": _summary(yolo_times),
        "face_ms": _summary(face_times),
        "render_ms": _summary(render_times),
        "latency_ms": _summary(latencies),
    }


def run(config: SimConfig) -> dict[str, Any]:
    strategies = ("split_downstream", "shared_on_scheduler", "shared_worker_barrier")
    return {
        "config": asdict(config),
        "batch_wait_ms": config.batch_wait_ms
        if config.batch_wait_ms is not None
        else round(dual_camera_batch_wait_seconds((config.camera_a_fps, config.camera_b_fps)) * 1000.0, 3),
        "results": [run_strategy(config, strategy) for strategy in strategies],
    }


def sweep(config: SimConfig, face_prep_values_ms: list[float], adaface_batch_values_ms: list[float]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for face_prep_ms in face_prep_values_ms:
        for adaface_batch_ms in adaface_batch_values_ms:
            variant = SimConfig(
                seconds=config.seconds,
                camera_a_fps=config.camera_a_fps,
                camera_b_fps=config.camera_b_fps,
                batch_wait_ms=config.batch_wait_ms,
                yolo_single_ms=config.yolo_single_ms,
                yolo_batch_ms=config.yolo_batch_ms,
                face_prep_ms=face_prep_ms,
                adaface_single_ms=config.adaface_single_ms,
                adaface_batch_ms=adaface_batch_ms,
                render_ms=config.render_ms,
            )
            result = run(variant)
            by_strategy = {row["strategy"]: row for row in result["results"]}
            split_fps = by_strategy["split_downstream"]["processed_fps"]["A"]
            current_fps = by_strategy["shared_on_scheduler"]["processed_fps"]["A"]
            worker_fps = by_strategy["shared_worker_barrier"]["processed_fps"]["A"]
            rows.append(
                {
                    "face_prep_ms": face_prep_ms,
                    "adaface_batch_ms": adaface_batch_ms,
                    "split_fps": split_fps,
                    "shared_on_scheduler_fps": current_fps,
                    "shared_worker_barrier_fps": worker_fps,
                    "current_vs_split_percent": round(((current_fps - split_fps) / split_fps) * 100.0, 2)
                    if split_fps
                    else None,
                    "worker_vs_split_percent": round(((worker_fps - split_fps) / split_fps) * 100.0, 2)
                    if split_fps
                    else None,
                    "scheduler_blocked_face_ms": by_strategy["shared_on_scheduler"]["scheduler_blocked_face_ms"],
                }
            )
    return {
        "config": asdict(config),
        "sweep": {
            "face_prep_values_ms": face_prep_values_ms,
            "adaface_batch_values_ms": adaface_batch_values_ms,
        },
        "rows": rows,
    }


def _parse_float_list(text: str) -> list[float]:
    values = [float(chunk.strip()) for chunk in text.split(",") if chunk.strip()]
    if not values:
        raise ValueError("At least one numeric value is required")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simulate whether cross-stream AdaFace batching blocks the dual-camera YOLO scheduler."
    )
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--camera-a-fps", type=float, default=30.0)
    parser.add_argument("--camera-b-fps", type=float, default=30.0)
    parser.add_argument("--batch-wait-ms", type=float, default=None)
    parser.add_argument("--yolo-single-ms", type=float, default=22.0)
    parser.add_argument("--yolo-batch-ms", type=float, default=30.0)
    parser.add_argument("--face-prep-ms", type=float, default=12.0)
    parser.add_argument("--adaface-single-ms", type=float, default=25.0)
    parser.add_argument("--adaface-batch-ms", type=float, default=26.0)
    parser.add_argument("--render-ms", type=float, default=4.0)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--sweep-face-prep-ms", default="0,5,10,15,20,25,30")
    parser.add_argument("--sweep-adaface-batch-ms", default="12,18,24,30")
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = SimConfig(
        seconds=args.seconds,
        camera_a_fps=args.camera_a_fps,
        camera_b_fps=args.camera_b_fps,
        batch_wait_ms=args.batch_wait_ms,
        yolo_single_ms=args.yolo_single_ms,
        yolo_batch_ms=args.yolo_batch_ms,
        face_prep_ms=args.face_prep_ms,
        adaface_single_ms=args.adaface_single_ms,
        adaface_batch_ms=args.adaface_batch_ms,
        render_ms=args.render_ms,
    )
    if args.sweep:
        result = sweep(
            config,
            face_prep_values_ms=_parse_float_list(args.sweep_face_prep_ms),
            adaface_batch_values_ms=_parse_float_list(args.sweep_adaface_batch_ms),
        )
    else:
        result = run(config)
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
