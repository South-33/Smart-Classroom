from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcampus.config import load_config_payload  # noqa: E402
from smartcampus.pipeline import DoorwayPipeline  # noqa: E402
from smartcampus.runtime import SmartCampusRuntime  # noqa: E402


DEFAULT_RESULTS_PATH = ROOT_DIR / "output" / "full_pipeline_benchmark.json"
DEFAULT_VIDEOS = (
    ROOT_DIR / "Liveness test" / "phone_indoor_fullbody_walk.MOV",
    ROOT_DIR / "Liveness test" / "phone_backlit_close_walk.MOV",
)


def _load_config_payload(config_path: Path) -> dict[str, Any]:
    return json.loads(config_path.read_text(encoding="utf-8"))


def _default_videos() -> list[Path]:
    videos = [path for path in DEFAULT_VIDEOS if path.exists()]
    if videos:
        return videos

    fallbacks = sorted(
        (
            path
            for path in (ROOT_DIR / "Liveness test").glob("*")
            if path.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"}
        ),
        key=lambda path: path.stat().st_size,
        reverse=True,
    )
    if fallbacks:
        return fallbacks
    job_fallbacks = sorted(
        (
            path
            for path in ROOT_DIR.glob("data/jobs/*/input/*")
            if path.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"}
        ),
        key=lambda path: path.stat().st_size,
        reverse=True,
    )
    if job_fallbacks:
        return [job_fallbacks[0]]
    raise FileNotFoundError("No local benchmark videos were found.")


def _format_float(value: float | None, decimals: int = 2) -> str:
    if value is None:
        return "--"
    return f"{value:.{decimals}f}"


def _percentile(samples: list[float], percentile: float) -> float | None:
    if not samples:
        return None
    if len(samples) == 1:
        return samples[0]
    ordered = sorted(samples)
    index = max(0, min(len(ordered) - 1, round((percentile / 100.0) * (len(ordered) - 1))))
    return ordered[index]


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be >= 1")
    return parsed


def run_case(
    *,
    video_path: Path,
    config_payload: dict[str, Any],
    persist_video: bool,
    max_frames: int | None,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="smartcampus-full-bench-") as temp_dir:
        temp_root = Path(temp_dir)
        runtime = SmartCampusRuntime(
            jobs_dir=temp_root / "jobs",
            benchmarks_dir=temp_root / "benchmarks",
            runtime_dir=temp_root / "runtime",
            config_path=None,
        )
        config = runtime.app_config_from_payload(config_payload)
        store = runtime.store_for_config(config)
        pipeline = DoorwayPipeline(config, store)

        processing_samples_ms: list[float] = []
        detect_samples_ms: list[float] = []
        face_samples_ms: list[float] = []
        render_samples_ms: list[float] = []
        other_samples_ms: list[float] = []
        gate_counter_totals: dict[str, int] = {}
        tracked_counts: list[int] = []
        usable_counts: list[int] = []
        event_count = 0
        first_event_frame: int | None = None
        first_event_timestamp_ms: float | None = None
        frame_count = 0
        output_video = temp_root / "annotated.mp4" if persist_video else None

        def should_stop() -> bool:
            return max_frames is not None and frame_count >= max_frames

        def on_frame_processed(rendered, snapshots, events, frame_index, timestamp_ms) -> None:
            nonlocal event_count, first_event_frame, first_event_timestamp_ms
            event_count += len(events)
            if events and first_event_frame is None:
                first_event_frame = frame_index
                first_event_timestamp_ms = float(timestamp_ms)
            tracked_counts.append(len(snapshots))
            usable_counts.append(sum(1 for snapshot in snapshots if bool(snapshot.registerable)))

        def on_frame_timing(frame_index: int, timestamp_ms: float, processing_ms: float, payload: dict[str, Any] | None) -> None:
            nonlocal frame_count
            frame_count = frame_index + 1
            processing_samples_ms.append(float(processing_ms))
            if not payload:
                return
            detect_ms = payload.get("detect_ms")
            face_ms = payload.get("face_ms")
            render_ms = payload.get("render_ms")
            known_parts = []
            if detect_ms is not None:
                detect_samples_ms.append(float(detect_ms))
                known_parts.append(float(detect_ms))
            if face_ms is not None:
                face_samples_ms.append(float(face_ms))
                known_parts.append(float(face_ms))
            if render_ms is not None:
                render_samples_ms.append(float(render_ms))
                known_parts.append(float(render_ms))
            for key, value in payload.items():
                if not (
                    key.endswith("_runs")
                    or key.endswith("_skips")
                    or key.startswith("quality_skip_")
                    or key in {"tracked_persons", "face_checks_scheduled"}
                ):
                    continue
                try:
                    gate_counter_totals[key] = gate_counter_totals.get(key, 0) + int(value)
                except (TypeError, ValueError):
                    continue
            if known_parts:
                other_samples_ms.append(max(0.0, float(processing_ms) - sum(known_parts)))

        started = time.monotonic()
        pipeline.process_source(
            source=str(video_path),
            output_video=str(output_video) if output_video is not None else None,
            events_path=None,
            display=False,
            should_stop=should_stop,
            on_frame_processed=on_frame_processed,
            on_frame_timing=on_frame_timing,
        )
        wall_seconds = time.monotonic() - started

    if not processing_samples_ms:
        raise RuntimeError(f"{video_path.name} produced no timed frames.")

    average_ms = statistics.fmean(processing_samples_ms)
    return {
        "video": video_path.name,
        "source_path": str(video_path),
        "persist_video": persist_video,
        "max_frames": max_frames,
        "frame_count": frame_count,
        "wall_seconds": round(wall_seconds, 3),
        "pipeline_fps": (1000.0 / average_ms) if average_ms > 0 else None,
        "average_ms": average_ms,
        "p50_ms": _percentile(processing_samples_ms, 50.0),
        "p95_ms": _percentile(processing_samples_ms, 95.0),
        "detect_ms": statistics.fmean(detect_samples_ms) if detect_samples_ms else None,
        "face_ms": statistics.fmean(face_samples_ms) if face_samples_ms else None,
        "render_ms": statistics.fmean(render_samples_ms) if render_samples_ms else None,
        "other_ms": statistics.fmean(other_samples_ms) if other_samples_ms else None,
        "event_count": event_count,
        "first_event_frame": first_event_frame,
        "first_event_timestamp_ms": first_event_timestamp_ms,
        "face_gate_totals": gate_counter_totals,
        "average_tracks": statistics.fmean(tracked_counts) if tracked_counts else 0.0,
        "average_usable_tracks": statistics.fmean(usable_counts) if usable_counts else 0.0,
    }


def print_summary(results: list[dict[str, Any]]) -> None:
    header = (
        f"{'Video':24} {'Mode':>10} {'FPS':>8} {'Avg ms':>9} "
        f"{'Detect':>8} {'Face':>8} {'Other':>8} {'Events':>7}"
    )
    print(header)
    print("-" * len(header))
    for row in results:
        print(
            f"{row['video'][:24]:24} "
            f"{('export' if row['persist_video'] else 'live-like'):>10} "
            f"{_format_float(row['pipeline_fps']):>8} "
            f"{_format_float(row['average_ms']):>9} "
            f"{_format_float(row['detect_ms']):>8} "
            f"{_format_float(row['face_ms']):>8} "
            f"{_format_float(row['other_ms']):>8} "
            f"{row['event_count']:>7}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark the full SmartCampus pipeline on local videos either in a live-like mode "
            "(no output video) or in export mode (annotated mp4 write enabled)."
        )
    )
    parser.add_argument("--config", type=Path, default=ROOT_DIR / "config.json")
    parser.add_argument("--video", type=Path, action="append", help="Video to benchmark. Can be passed multiple times.")
    parser.add_argument("--persist-video", action="store_true", help="Also benchmark the encoded-video export path.")
    parser.add_argument("--max-frames", type=_positive_int, help="Stop each case after this many processed frames.")
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULTS_PATH)
    args = parser.parse_args()

    config_payload = _load_config_payload(args.config)
    videos = args.video or _default_videos()
    results: list[dict[str, Any]] = []
    modes = (False, True) if args.persist_video else (False,)

    for video_path in videos:
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")
        for persist_video in modes:
            mode_label = "export" if persist_video else "live-like"
            print(f"Running {video_path.name} | {mode_label} ...")
            results.append(
                run_case(
                    video_path=video_path,
                    config_payload=config_payload,
                    persist_video=persist_video,
                    max_frames=args.max_frames,
                )
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print()
    print_summary(results)
    print()
    print(f"Saved results to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
