"""Equivalent-workload benchmark for the detached dual-camera runtime."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcampus.camera_selection import default_camera_indices  # noqa: E402
from smartcampus.jetson_performance import JetsonPerformanceLease  # noqa: E402
from smartcampus.logging_config import configure_application_logging, preload_onnxruntime  # noqa: E402
from smartcampus.runtime import SmartCampusRuntime  # noqa: E402


TERMINAL_STATUSES = {"completed", "failed", "stopped"}


def _median(values: list[float]) -> float | None:
    return None if not values else round(statistics.median(values), 3)


def _resolve_cameras(
    runtime: SmartCampusRuntime,
    *,
    camera_a: int | None,
    camera_b: int | None,
) -> tuple[dict[str, int], dict[int, dict[str, Any]]]:
    cameras = runtime.runtime_cameras(max_index=8)["cameras"]
    by_index = {int(camera["index"]): camera for camera in cameras}
    selected = default_camera_indices(cameras)
    if camera_a is not None:
        selected["A"] = camera_a
    if camera_b is not None:
        selected["B"] = camera_b
    if selected.get("A") is None or selected.get("B") is None:
        raise RuntimeError(f"Two cameras are required; discovered {sorted(by_index)}")
    indices = {slot_id: int(selected[slot_id]) for slot_id in ("A", "B")}
    if len(set(indices.values())) != 2 or any(index not in by_index for index in indices.values()):
        raise RuntimeError(f"Invalid dual-camera selection: {indices}; discovered {sorted(by_index)}")
    return indices, by_index


def run_benchmark(
    *,
    config_path: Path,
    camera_a: int | None,
    camera_b: int | None,
    warmup_seconds: float,
    duration_seconds: float,
    poll_seconds: float,
    render_overlays: bool,
) -> dict[str, Any]:
    config_payload = json.loads(config_path.read_text(encoding="utf-8"))
    preload_onnxruntime()
    lease = JetsonPerformanceLease(enabled=True)
    lease.acquire()
    with tempfile.TemporaryDirectory(prefix="smartcampus-dual-benchmark-") as temp_dir:
        temp_root = Path(temp_dir)
        runtime = SmartCampusRuntime(
            jobs_dir=temp_root / "jobs",
            benchmarks_dir=temp_root / "benchmarks",
            runtime_dir=temp_root / "runtime",
            config_path=config_path,
        )
        job_ids: dict[str, str] = {}
        try:
            camera_indices, cameras = _resolve_cameras(
                runtime,
                camera_a=camera_a,
                camera_b=camera_b,
            )
            pair = runtime.create_camera_job_pair(
                camera_indices,
                config_payload,
                render_overlays=render_overlays,
            )
            job_ids = {
                slot_id: str(payload["job_id"])
                for slot_id, payload in (pair.get("jobs") or {}).items()
            }
            startup_deadline = time.monotonic() + 45.0
            while True:
                payloads = {
                    slot_id: runtime.get_live_job_snapshot(job_id)
                    for slot_id, job_id in job_ids.items()
                }
                failed = [payload for payload in payloads.values() if payload.get("status") == "failed"]
                if failed:
                    raise RuntimeError(failed[0].get("error") or "Dual-camera startup failed")
                if all(int((payload.get("metrics") or {}).get("processed_frames") or 0) > 0 for payload in payloads.values()):
                    break
                if time.monotonic() >= startup_deadline:
                    raise TimeoutError("Dual-camera pipeline produced no processed frames within 45 seconds")
                time.sleep(poll_seconds)

            warmup_deadline = time.monotonic() + warmup_seconds
            while time.monotonic() < warmup_deadline:
                payloads = {
                    slot_id: runtime.get_live_job_snapshot(job_id)
                    for slot_id, job_id in job_ids.items()
                }
                if any(payload.get("status") in TERMINAL_STATUSES for payload in payloads.values()):
                    raise RuntimeError("Dual-camera pipeline stopped during warmup")
                time.sleep(min(poll_seconds, max(0.01, warmup_deadline - time.monotonic())))

            baseline = {
                slot_id: int((runtime.get_live_job_snapshot(job_id).get("metrics") or {}).get("processed_frames") or 0)
                for slot_id, job_id in job_ids.items()
            }
            samples: dict[str, list[dict[str, Any]]] = {"A": [], "B": []}
            measured_started = time.monotonic()
            measured_deadline = measured_started + duration_seconds
            while time.monotonic() < measured_deadline:
                for slot_id, job_id in job_ids.items():
                    payload = runtime.get_live_job_snapshot(job_id)
                    if payload.get("status") in TERMINAL_STATUSES:
                        raise RuntimeError(payload.get("error") or f"Camera {slot_id} stopped during measurement")
                    samples[slot_id].append(dict(payload.get("metrics") or {}))
                time.sleep(min(poll_seconds, max(0.01, measured_deadline - time.monotonic())))
            measured_seconds = time.monotonic() - measured_started
            final = {
                slot_id: runtime.get_live_job_snapshot(job_id)
                for slot_id, job_id in job_ids.items()
            }

            slots: dict[str, Any] = {}
            total_frames = 0
            for slot_id in ("A", "B"):
                metrics = final[slot_id].get("metrics") or {}
                processed = max(0, int(metrics.get("processed_frames") or 0) - baseline[slot_id])
                total_frames += processed
                slots[slot_id] = {
                    "camera_index": camera_indices[slot_id],
                    "camera_name": cameras[camera_indices[slot_id]]["name"],
                    "processed_frames": processed,
                    "observed_fps": round(processed / measured_seconds, 3),
                    "median_reported_fps": _median([
                        float(sample["current_processed_fps"])
                        for sample in samples[slot_id]
                        if isinstance(sample.get("current_processed_fps"), (int, float))
                    ]),
                    "median_processing_ms": _median([
                        float(sample["current_processing_ms"])
                        for sample in samples[slot_id]
                        if isinstance(sample.get("current_processing_ms"), (int, float))
                    ]),
                    "median_detect_ms": _median([
                        float(sample["current_detect_ms"])
                        for sample in samples[slot_id]
                        if isinstance(sample.get("current_detect_ms"), (int, float))
                    ]),
                    "median_render_ms": _median([
                        float(sample["current_render_ms"])
                        for sample in samples[slot_id]
                        if isinstance(sample.get("current_render_ms"), (int, float))
                    ]),
                }
            return {
                "config_path": str(config_path),
                "render_overlays": render_overlays,
                "warmup_seconds": warmup_seconds,
                "measured_seconds": round(measured_seconds, 3),
                "combined_processed_frames": total_frames,
                "combined_observed_fps": round(total_frames / measured_seconds, 3),
                "slots": slots,
            }
        finally:
            for job_id in job_ids.values():
                try:
                    runtime.stop_job(job_id)
                except KeyError:
                    pass
            runtime.shutdown()
            lease.release()


def main() -> None:
    configure_application_logging()
    parser = argparse.ArgumentParser(description="Benchmark the paired camera pipeline with an equivalent workload")
    parser.add_argument("--config", type=Path, default=ROOT_DIR / ".codex" / "jetson_runtime_config.json")
    parser.add_argument("--camera-a", type=int)
    parser.add_argument("--camera-b", type=int)
    parser.add_argument("--warmup", type=float, default=15.0)
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--poll", type=float, default=0.5)
    parser.add_argument("--render-overlays", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run_benchmark(
        config_path=args.config.expanduser().resolve(),
        camera_a=args.camera_a,
        camera_b=args.camera_b,
        warmup_seconds=args.warmup,
        duration_seconds=args.duration,
        poll_seconds=args.poll,
        render_overlays=args.render_overlays,
    )
    document = json.dumps(result, indent=2)
    print(document)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(document + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
