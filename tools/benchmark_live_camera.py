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

from smartcampus.runtime import SmartCampusRuntime  # noqa: E402


DEFAULT_OUTPUT_PATH = ROOT_DIR / "output" / "live_camera_benchmark.json"
SUMMARY_FIELDS = (
    "current_capture_unique_fps",
    "current_ai_input_unique_fps",
    "current_processed_fps",
    "current_processing_ms",
    "current_detect_ms",
    "current_camera_denoise_ms",
    "current_face_ms",
    "current_render_ms",
    "current_other_ms",
)


def _numeric(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def summarize_samples(
    samples: list[dict[str, Any]],
    *,
    processed_frames_delta: int,
    measured_seconds: float,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "sample_count": len(samples),
        "measured_seconds": round(float(measured_seconds), 3),
        "processed_frames": int(processed_frames_delta),
        "observed_processed_fps": (
            round(float(processed_frames_delta) / measured_seconds, 3)
            if measured_seconds > 0
            else None
        ),
    }
    for field in SUMMARY_FIELDS:
        values = [value for sample in samples if (value := _numeric(sample.get(field))) is not None]
        summary[field] = round(statistics.median(values), 3) if values else None
    if samples:
        final = samples[-1]
        for field in (
            "capture_repeat_ratio",
            "camera_denoise_active",
            "camera_denoise_metric",
            "source_width",
            "source_height",
            "source_backend",
            "source_fourcc",
            "requested_fps",
            "camera_profile_id",
            "visible_tracks",
            "visible_faces",
        ):
            summary[field] = final.get(field)
    return summary


def run_benchmark(
    *,
    config_path: Path,
    camera_index: int,
    warmup_seconds: float,
    duration_seconds: float,
    poll_seconds: float,
    startup_timeout_seconds: float,
) -> dict[str, Any]:
    config_payload = json.loads(config_path.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="smartcampus-live-camera-") as temp_dir:
        temp_root = Path(temp_dir)
        runtime = SmartCampusRuntime(
            jobs_dir=temp_root / "jobs",
            benchmarks_dir=temp_root / "benchmarks",
            runtime_dir=temp_root / "runtime",
            config_path=config_path,
        )
        job_id = runtime.create_camera_job(camera_index, config_payload)["job_id"]
        samples: list[dict[str, Any]] = []
        baseline_frames = 0
        measured_started = 0.0
        measured_finished = 0.0
        final_payload: dict[str, Any] = {}
        startup_started = time.monotonic()
        startup_seconds = 0.0
        try:
            startup_deadline = startup_started + startup_timeout_seconds
            while True:
                payload = runtime.get_job(job_id)
                if payload["status"] == "failed":
                    raise RuntimeError(payload.get("error") or "Live camera job failed during startup")
                metrics = dict(payload.get("metrics") or {})
                if int(metrics.get("processed_frames") or 0) > 0:
                    startup_seconds = time.monotonic() - startup_started
                    break
                if time.monotonic() >= startup_deadline:
                    raise TimeoutError(
                        f"Live camera produced no processed frame within {startup_timeout_seconds:g}s"
                    )
                time.sleep(poll_seconds)

            warmup_deadline = time.monotonic() + warmup_seconds
            while time.monotonic() < warmup_deadline:
                payload = runtime.get_job(job_id)
                if payload["status"] == "failed":
                    raise RuntimeError(payload.get("error") or "Live camera job failed during warmup")
                time.sleep(min(poll_seconds, max(0.01, warmup_deadline - time.monotonic())))

            baseline_payload = runtime.get_job(job_id)
            baseline_metrics = dict(baseline_payload.get("metrics") or {})
            baseline_frames = int(baseline_metrics.get("processed_frames") or 0)
            measured_started = time.monotonic()
            measured_deadline = measured_started + duration_seconds
            while time.monotonic() < measured_deadline:
                payload = runtime.get_job(job_id)
                if payload["status"] == "failed":
                    raise RuntimeError(payload.get("error") or "Live camera job failed")
                samples.append(dict(payload.get("metrics") or {}))
                time.sleep(min(poll_seconds, max(0.01, measured_deadline - time.monotonic())))
            measured_finished = time.monotonic()
            final_payload = runtime.get_job(job_id)
        finally:
            try:
                runtime.stop_job(job_id)
            except Exception:
                pass

        measured_seconds = max(0.0, measured_finished - measured_started)
        final_metrics = dict(final_payload.get("metrics") or {})
        processed_delta = max(0, int(final_metrics.get("processed_frames") or 0) - baseline_frames)
        return {
            "camera_index": int(camera_index),
            "config_path": str(config_path),
            "startup_seconds": round(startup_seconds, 3),
            "status": final_payload.get("status"),
            "error": final_payload.get("error"),
            "summary": summarize_samples(
                samples,
                processed_frames_delta=processed_delta,
                measured_seconds=measured_seconds,
            ),
            "final_metrics": final_metrics,
        }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark the real SmartCampus live-camera path, including denoise and downstream work."
    )
    parser.add_argument("--config", type=Path, help="Defaults to the same effective config as the desktop app.")
    parser.add_argument("--camera", type=int, required=True, help="Linux /dev/videoN index or Windows camera index.")
    parser.add_argument("--warmup-seconds", type=float, default=8.0)
    parser.add_argument("--duration-seconds", type=float, default=30.0)
    parser.add_argument("--poll-seconds", type=float, default=0.5)
    parser.add_argument("--startup-timeout-seconds", type=float, default=120.0)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()
    if (
        args.warmup_seconds < 0
        or args.duration_seconds <= 0
        or args.poll_seconds <= 0
        or args.startup_timeout_seconds <= 0
    ):
        parser.error("warmup must be >= 0 and duration/poll/startup-timeout must be > 0")

    if args.config is None:
        from smartcampus.desktop import resolve_desktop_config_path

        config_path = resolve_desktop_config_path()
    else:
        config_path = args.config.resolve()
    result = run_benchmark(
        config_path=config_path,
        camera_index=args.camera,
        warmup_seconds=args.warmup_seconds,
        duration_seconds=args.duration_seconds,
        poll_seconds=args.poll_seconds,
        startup_timeout_seconds=args.startup_timeout_seconds,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
