from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import statistics
import sys
import threading
import time
from typing import Any

import cv2
import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcampus.backends.ultralytics_batched import UltralyticsBatchedByteTracker  # noqa: E402


DEFAULT_RESULTS_PATH = ROOT_DIR / "output" / "synthetic_camera_benchmark.json"
MICROBATCH_WAIT_SECONDS = 0.012


@dataclass(slots=True)
class SyntheticCameraSpec:
    name: str
    width: int
    height: int
    fps: float
    jitter_ms: float = 0.0
    stall_every: int = 0
    stall_ms: float = 0.0


@dataclass(slots=True)
class ReadState:
    frame: np.ndarray | None = None
    frame_index: int = -1
    timestamp: float = 0.0
    ended: bool = False
    error: str | None = None


def _synchronize_cuda() -> None:
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _make_frame(spec: SyntheticCameraSpec, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    frame = np.zeros((spec.height, spec.width, 3), dtype=np.uint8)
    gradient = np.linspace(20, 85, spec.width, dtype=np.uint8)
    frame[:, :, 0] = gradient
    frame[:, :, 1] = np.clip(gradient.astype(np.int16) + 10, 0, 255).astype(np.uint8)
    frame[:, :, 2] = np.clip(gradient.astype(np.int16) + 20, 0, 255).astype(np.uint8)
    noise = rng.normal(0, 3, frame.shape).astype(np.int16)
    frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    person_width = max(90, spec.width // 9)
    person_height = max(260, spec.height // 2)
    center_x = spec.width // 2
    y2 = int(spec.height * 0.86)
    x1 = center_x - person_width // 2
    x2 = center_x + person_width // 2
    y1 = y2 - person_height
    cv2.rectangle(frame, (x1, y1), (x2, y2), (35, 35, 38), thickness=-1)
    cv2.circle(frame, (center_x, max(35, y1 - person_width // 3)), person_width // 3, (48, 42, 38), thickness=-1)
    cv2.rectangle(frame, (spec.width // 16, spec.height // 8), (spec.width // 3, spec.height // 5), (170, 170, 160), 2)
    return frame


class SyntheticTimedCamera:
    def __init__(self, spec: SyntheticCameraSpec, *, seed: int) -> None:
        self.spec = spec
        self._frame = _make_frame(spec, seed)
        self._period = 1.0 / max(spec.fps, 0.001)
        self._next_time = time.perf_counter()
        self._reads = 0
        self._rng = random.Random(seed)

    def read(self) -> tuple[bool, np.ndarray]:
        self._reads += 1
        sleep_until = self._next_time
        self._next_time += self._period
        jitter = self._rng.uniform(-self.spec.jitter_ms, self.spec.jitter_ms) / 1000.0 if self.spec.jitter_ms else 0.0
        stall = 0.0
        if self.spec.stall_every > 0 and self._reads % self.spec.stall_every == 0:
            stall = self.spec.stall_ms / 1000.0
        delay = max(0.0, sleep_until + jitter + stall - time.perf_counter())
        if delay:
            time.sleep(delay)
        return True, self._frame.copy()


def _new_tracker(args: argparse.Namespace) -> UltralyticsBatchedByteTracker:
    return UltralyticsBatchedByteTracker(
        model_name=args.model,
        tracker_name=args.tracker,
        confidence=args.confidence,
        detector_max_side=args.detector_max_side,
        detector_iou=args.detector_iou,
        stream_count=2,
        frame_rate=int(round(max(args.cam_a_fps, args.cam_b_fps))),
    )


def _summary(times_ms: list[float]) -> dict[str, float | None]:
    if not times_ms:
        return {"avg_ms": None, "p50_ms": None, "p95_ms": None}
    return {
        "avg_ms": round(float(statistics.fmean(times_ms)), 2),
        "p50_ms": round(float(statistics.median(times_ms)), 2),
        "p95_ms": round(float(np.percentile(times_ms, 95)), 2),
    }


def _warmup(detector: UltralyticsBatchedByteTracker, specs: tuple[SyntheticCameraSpec, SyntheticCameraSpec], warmup: int) -> None:
    if warmup <= 0:
        return
    frames = [_make_frame(specs[0], 101), _make_frame(specs[1], 202)]
    for _ in range(warmup):
        detector.track_frames(frames, stream_indices=[0, 1])
    _synchronize_cuda()


def run_lockstep(args: argparse.Namespace, specs: tuple[SyntheticCameraSpec, SyntheticCameraSpec]) -> dict[str, Any]:
    detector = _new_tracker(args)
    _warmup(detector, specs, args.warmup)
    cameras = [SyntheticTimedCamera(specs[0], seed=11), SyntheticTimedCamera(specs[1], seed=22)]
    detector_times: list[float] = []
    stream_counts = [0, 0]
    started = time.perf_counter()
    deadline = started + args.seconds

    while time.perf_counter() < deadline:
        frames = []
        for camera in cameras:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Synthetic camera read failed")
            frames.append(frame)
        _synchronize_cuda()
        detect_started = time.perf_counter()
        detector.track_frames(frames, stream_indices=[0, 1])
        _synchronize_cuda()
        detector_times.append((time.perf_counter() - detect_started) * 1000.0)
        stream_counts[0] += 1
        stream_counts[1] += 1

    elapsed = time.perf_counter() - started
    return {
        "strategy": "lockstep_batch",
        "elapsed_seconds": round(elapsed, 3),
        "stream_fps": {
            "a": round(stream_counts[0] / elapsed, 2),
            "b": round(stream_counts[1] / elapsed, 2),
        },
        "detector": _summary(detector_times),
        "avg_batch_size": 2.0,
    }


def run_async_microbatch(args: argparse.Namespace, specs: tuple[SyntheticCameraSpec, SyntheticCameraSpec]) -> dict[str, Any]:
    detector = _new_tracker(args)
    _warmup(detector, specs, args.warmup)
    cameras = [SyntheticTimedCamera(specs[0], seed=33), SyntheticTimedCamera(specs[1], seed=44)]
    states = [ReadState(), ReadState()]
    condition = threading.Condition()
    stop = threading.Event()
    detector_times: list[float] = []
    batch_sizes: list[int] = []
    stream_counts = [0, 0]
    last_processed = [-1, -1]
    started = time.perf_counter()
    deadline = started + args.seconds

    def reader(stream_index: int) -> None:
        frame_index = 0
        try:
            while not stop.is_set() and time.perf_counter() < deadline:
                ok, frame = cameras[stream_index].read()
                if not ok:
                    raise RuntimeError("Synthetic camera read failed")
                with condition:
                    states[stream_index] = ReadState(frame=frame, frame_index=frame_index, timestamp=time.perf_counter())
                    condition.notify_all()
                frame_index += 1
        except Exception as exc:
            with condition:
                states[stream_index].error = str(exc)
                states[stream_index].ended = True
                condition.notify_all()
            return
        with condition:
            states[stream_index].ended = True
            condition.notify_all()

    readers = [threading.Thread(target=reader, args=(index,), daemon=True) for index in range(2)]
    for thread in readers:
        thread.start()

    while time.perf_counter() < deadline:
        with condition:
            condition.wait_for(
                lambda: (
                    any(states[index].frame_index > last_processed[index] for index in range(2))
                    or any(state.error for state in states)
                    or all(state.ended for state in states)
                ),
                timeout=0.25,
            )
            if any(state.error for state in states):
                raise RuntimeError("; ".join(str(state.error) for state in states if state.error))
            ready = [index for index in range(2) if states[index].frame is not None and states[index].frame_index > last_processed[index]]
            if len(ready) == 1:
                condition.wait(timeout=args.microbatch_wait_ms / 1000.0)
                ready = [index for index in range(2) if states[index].frame is not None and states[index].frame_index > last_processed[index]]
            snapshots = {index: states[index] for index in ready}
        if not ready:
            if all(state.ended for state in states):
                break
            continue

        frames = [np.asarray(snapshots[index].frame).copy() for index in ready]
        _synchronize_cuda()
        detect_started = time.perf_counter()
        detector.track_frames(frames, stream_indices=ready)
        _synchronize_cuda()
        detector_times.append((time.perf_counter() - detect_started) * 1000.0)
        batch_sizes.append(len(ready))
        for index in ready:
            last_processed[index] = snapshots[index].frame_index
            stream_counts[index] += 1

    stop.set()
    with condition:
        condition.notify_all()
    for thread in readers:
        thread.join(timeout=1.0)

    elapsed = time.perf_counter() - started
    return {
        "strategy": "async_microbatch",
        "elapsed_seconds": round(elapsed, 3),
        "stream_fps": {
            "a": round(stream_counts[0] / elapsed, 2),
            "b": round(stream_counts[1] / elapsed, 2),
        },
        "detector": _summary(detector_times),
        "avg_batch_size": round(float(statistics.fmean(batch_sizes)), 2) if batch_sizes else None,
        "single_frame_batches": int(sum(1 for size in batch_sizes if size == 1)),
        "two_frame_batches": int(sum(1 for size in batch_sizes if size == 2)),
    }


def run_async_microbatch_with_downstream(
    args: argparse.Namespace,
    specs: tuple[SyntheticCameraSpec, SyntheticCameraSpec],
    *,
    wait_for_pair: bool,
) -> dict[str, Any]:
    """Simulate the live scheduler, including per-stream work after shared detection."""
    detector = _new_tracker(args)
    _warmup(detector, specs, args.warmup)
    cameras = [SyntheticTimedCamera(specs[0], seed=55), SyntheticTimedCamera(specs[1], seed=66)]
    states = [ReadState(), ReadState()]
    condition = threading.Condition()
    stop = threading.Event()
    detector_times: list[float] = []
    batch_sizes: list[int] = []
    stream_counts = [0, 0]
    last_processed = [-1, -1]
    slot_busy = [False, False]
    downstream_workers: list[threading.Thread] = []
    errors: list[str] = []
    downstream_delays = [args.cam_a_downstream_ms / 1000.0, args.cam_b_downstream_ms / 1000.0]
    started = time.perf_counter()
    deadline = started + args.seconds

    def reader(stream_index: int) -> None:
        frame_index = 0
        try:
            while not stop.is_set() and time.perf_counter() < deadline:
                ok, frame = cameras[stream_index].read()
                if not ok:
                    raise RuntimeError("Synthetic camera read failed")
                with condition:
                    states[stream_index] = ReadState(frame=frame, frame_index=frame_index, timestamp=time.perf_counter())
                    condition.notify_all()
                frame_index += 1
        except Exception as exc:
            with condition:
                errors.append(str(exc))
                states[stream_index].ended = True
                condition.notify_all()
            return
        with condition:
            states[stream_index].ended = True
            condition.notify_all()

    def downstream(stream_index: int) -> None:
        try:
            delay = downstream_delays[stream_index]
            if delay > 0:
                time.sleep(delay)
            stream_counts[stream_index] += 1
        except Exception as exc:
            with condition:
                errors.append(str(exc))
                condition.notify_all()
        finally:
            with condition:
                slot_busy[stream_index] = False
                condition.notify_all()

    readers = [threading.Thread(target=reader, args=(index,), daemon=True) for index in range(2)]
    for thread in readers:
        thread.start()

    while time.perf_counter() < deadline:
        downstream_workers = [worker for worker in downstream_workers if worker.is_alive()]
        with condition:
            condition.wait_for(
                lambda: (
                    any(states[index].frame_index > last_processed[index] and not slot_busy[index] for index in range(2))
                    or bool(errors)
                    or all(state.ended for state in states)
                ),
                timeout=0.25,
            )
            if errors:
                raise RuntimeError("; ".join(errors))
            ready = [
                index
                for index in range(2)
                if states[index].frame is not None
                and states[index].frame_index > last_processed[index]
                and not slot_busy[index]
            ]
            if not ready and all(state.ended for state in states):
                if any(slot_busy):
                    condition.wait(timeout=0.05)
                    continue
                break
            if wait_for_pair and len(ready) == 1:
                condition.wait(timeout=args.microbatch_wait_ms / 1000.0)
                ready = [
                    index
                    for index in range(2)
                    if states[index].frame is not None
                    and states[index].frame_index > last_processed[index]
                    and not slot_busy[index]
                ]
            snapshots = {index: states[index] for index in ready}
            for index in ready:
                slot_busy[index] = True
                last_processed[index] = snapshots[index].frame_index
        if not ready:
            continue

        frames = [np.asarray(snapshots[index].frame).copy() for index in ready]
        _synchronize_cuda()
        detect_started = time.perf_counter()
        detector.track_frames(frames, stream_indices=ready)
        _synchronize_cuda()
        detector_times.append((time.perf_counter() - detect_started) * 1000.0)
        batch_sizes.append(len(ready))
        workers = [threading.Thread(target=downstream, args=(index,), daemon=True) for index in ready]
        downstream_workers.extend(workers)
        for worker in workers:
            worker.start()

    stop.set()
    with condition:
        condition.notify_all()
    for thread in readers:
        thread.join(timeout=1.0)
    for worker in downstream_workers:
        worker.join(timeout=1.0)

    elapsed = time.perf_counter() - started
    strategy = "async_microbatch_wait_per_slot_downstream" if wait_for_pair else "freshness_first_per_slot_downstream"
    return {
        "strategy": strategy,
        "elapsed_seconds": round(elapsed, 3),
        "stream_fps": {
            "a": round(stream_counts[0] / elapsed, 2),
            "b": round(stream_counts[1] / elapsed, 2),
        },
        "detector": _summary(detector_times),
        "avg_batch_size": round(float(statistics.fmean(batch_sizes)), 2) if batch_sizes else None,
        "single_frame_batches": int(sum(1 for size in batch_sizes if size == 1)),
        "two_frame_batches": int(sum(1 for size in batch_sizes if size == 2)),
        "downstream_ms": {
            "a": args.cam_a_downstream_ms,
            "b": args.cam_b_downstream_ms,
        },
    }


def _improvement(new: float, old: float) -> float | None:
    if old <= 0:
        return None
    return round(((new - old) / old) * 100.0, 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark paired-camera scheduling with synthetic camera sources.")
    parser.add_argument("--model", default="yolo26s.pt")
    parser.add_argument("--tracker", default="bytetrack.yaml")
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--detector-iou", type=float, default=0.7)
    parser.add_argument("--detector-max-side", type=int, default=640)
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--microbatch-wait-ms", type=float, default=MICROBATCH_WAIT_SECONDS * 1000.0)
    parser.add_argument("--cam-a-name", default="ELP IMX298 synthetic")
    parser.add_argument("--cam-a-width", type=int, default=2320)
    parser.add_argument("--cam-a-height", type=int, default=1744)
    parser.add_argument("--cam-a-fps", type=float, default=30.0)
    parser.add_argument("--cam-a-jitter-ms", type=float, default=2.0)
    parser.add_argument("--cam-a-stall-every", type=int, default=45)
    parser.add_argument("--cam-a-stall-ms", type=float, default=18.0)
    parser.add_argument("--cam-b-name", default="Incoming $160 cam synthetic")
    parser.add_argument("--cam-b-width", type=int, default=3840)
    parser.add_argument("--cam-b-height", type=int, default=2160)
    parser.add_argument("--cam-b-fps", type=float, default=30.0)
    parser.add_argument("--cam-b-jitter-ms", type=float, default=4.0)
    parser.add_argument("--cam-b-stall-every", type=int, default=37)
    parser.add_argument("--cam-b-stall-ms", type=float, default=28.0)
    parser.add_argument("--cam-a-downstream-ms", type=float, default=0.0)
    parser.add_argument("--cam-b-downstream-ms", type=float, default=0.0)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    specs = (
        SyntheticCameraSpec(
            name=args.cam_a_name,
            width=args.cam_a_width,
            height=args.cam_a_height,
            fps=args.cam_a_fps,
            jitter_ms=args.cam_a_jitter_ms,
            stall_every=args.cam_a_stall_every,
            stall_ms=args.cam_a_stall_ms,
        ),
        SyntheticCameraSpec(
            name=args.cam_b_name,
            width=args.cam_b_width,
            height=args.cam_b_height,
            fps=args.cam_b_fps,
            jitter_ms=args.cam_b_jitter_ms,
            stall_every=args.cam_b_stall_every,
            stall_ms=args.cam_b_stall_ms,
        ),
    )
    lockstep = run_lockstep(args, specs)
    async_result = run_async_microbatch(args, specs)
    downstream_wait_result = run_async_microbatch_with_downstream(args, specs, wait_for_pair=True)
    freshness_first_result = run_async_microbatch_with_downstream(args, specs, wait_for_pair=False)
    result = {
        "specs": [asdict(spec) for spec in specs],
        "model": args.model,
        "detector_iou": args.detector_iou,
        "detector_max_side": args.detector_max_side,
        "microbatch_wait_ms": args.microbatch_wait_ms,
        "results": [lockstep, async_result, downstream_wait_result, freshness_first_result],
        "improvement_percent": {
            "stream_a_fps": _improvement(async_result["stream_fps"]["a"], lockstep["stream_fps"]["a"]),
            "stream_b_fps": _improvement(async_result["stream_fps"]["b"], lockstep["stream_fps"]["b"]),
            "stream_a_fps_with_wait_downstream": _improvement(downstream_wait_result["stream_fps"]["a"], lockstep["stream_fps"]["a"]),
            "stream_b_fps_with_wait_downstream": _improvement(downstream_wait_result["stream_fps"]["b"], lockstep["stream_fps"]["b"]),
            "stream_a_fps_freshness_first": _improvement(freshness_first_result["stream_fps"]["a"], lockstep["stream_fps"]["a"]),
            "stream_b_fps_freshness_first": _improvement(freshness_first_result["stream_fps"]["b"], lockstep["stream_fps"]["b"]),
        },
    }
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
