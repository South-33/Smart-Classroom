from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
import time
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcampus.runtime import SmartCampusRuntime  # noqa: E402


DEFAULT_CAPS = (512, 640, 768, 960, 1280)
DEFAULT_RESULTS_PATH = ROOT_DIR / "output" / "detector_max_side_tuning.json"
DEFAULT_VIDEOS = (
    ROOT_DIR / "Liveness test" / "phone_indoor_fullbody_walk.MOV",
    ROOT_DIR / "Liveness test" / "phone_backlit_close_walk.MOV",
)


def _load_config_payload(config_path: Path) -> dict:
    return json.loads(config_path.read_text(encoding="utf-8"))


def _default_videos() -> list[Path]:
    videos = [path for path in DEFAULT_VIDEOS if path.exists()]
    if videos:
        return videos

    fallbacks = sorted(
        (
            path
            for path in ROOT_DIR.glob("data/jobs/*/input/*")
            if path.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"}
        ),
        key=lambda path: path.stat().st_size,
        reverse=True,
    )
    if fallbacks:
        return [fallbacks[0]]
    raise FileNotFoundError("No local benchmark videos were found.")


def _format_float(value: float | None, decimals: int = 2) -> str:
    if value is None:
        return "--"
    return f"{value:.{decimals}f}"


def _pick_track_summary(job_payload: dict) -> tuple[int, int]:
    tracks = job_payload.get("tracks") or []
    track_count = len(tracks)
    usable_samples = max((int(track.get("usable_sample_count") or 0) for track in tracks), default=0)
    return track_count, usable_samples


def run_case(video_path: Path, cap: int, config_payload: dict) -> dict:
    case_payload = copy.deepcopy(config_payload)
    case_payload.setdefault("model", {})
    case_payload["model"]["detector_max_side"] = cap

    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="smartcampus-detcap-") as temp_dir:
        temp_root = Path(temp_dir)
        runtime = SmartCampusRuntime(
            jobs_dir=temp_root / "jobs",
            benchmarks_dir=temp_root / "benchmarks",
            runtime_dir=temp_root / "runtime",
            config_path=None,
        )
        job = runtime.create_video_job(video_path=video_path, config_payload=case_payload)
        job_id = str(job["job_id"])

        while True:
            payload = runtime.get_job(job_id)
            status = str(payload.get("status"))
            if status in {"completed", "failed", "stopped"}:
                break
            time.sleep(0.2)

    ended = time.monotonic()
    if status != "completed":
        raise RuntimeError(f"{video_path.name} cap {cap} ended with status '{status}'")

    metrics = payload.get("metrics") or {}
    analysis = payload.get("analysis") or {}
    track_count, usable_samples = _pick_track_summary(payload)
    return {
        "video": video_path.name,
        "source_path": str(video_path),
        "detector_max_side": cap,
        "wall_seconds": round(ended - started, 3),
        "frame_count": int(payload.get("frame_count") or 0),
        "source_width": metrics.get("source_width"),
        "source_height": metrics.get("source_height"),
        "reported_source_fps": metrics.get("reported_source_fps"),
        "delivered_fps_avg": metrics.get("source_fps"),
        "unique_fps_avg": metrics.get("unique_fps"),
        "pipeline_fps_avg": metrics.get("processed_fps"),
        "latency_ms_avg": metrics.get("average_processing_ms"),
        "detect_ms_avg": metrics.get("average_detect_ms"),
        "face_ms_avg": metrics.get("average_face_ms"),
        "draw_ms_avg": metrics.get("average_render_ms"),
        "other_ms_avg": metrics.get("average_other_ms"),
        "repeat_ratio": metrics.get("repeat_ratio"),
        "max_repeat_run": metrics.get("max_repeat_run"),
        "event_count": analysis.get("event_count"),
        "track_count": track_count,
        "max_usable_samples": usable_samples,
    }


def print_summary(results: list[dict]) -> None:
    header = (
        f"{'Video':24} {'Cap':>5} {'Pipe FPS':>9} {'Detect ms':>10} "
        f"{'Face ms':>8} {'Lat ms':>8} {'Events':>7} {'Tracks':>7}"
    )
    print(header)
    print("-" * len(header))
    for row in results:
        print(
            f"{row['video'][:24]:24} "
            f"{row['detector_max_side']:>5} "
            f"{_format_float(row['pipeline_fps_avg']):>9} "
            f"{_format_float(row['detect_ms_avg']):>10} "
            f"{_format_float(row['face_ms_avg']):>8} "
            f"{_format_float(row['latency_ms_avg']):>8} "
            f"{str(row['event_count'] if row['event_count'] is not None else '--'):>7} "
            f"{row['track_count']:>7}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Sweep detector_max_side on local videos through the real SmartCampus video-job path.")
    parser.add_argument("--config", type=Path, default=ROOT_DIR / "config.json")
    parser.add_argument("--video", type=Path, action="append", help="Video to benchmark. Can be passed multiple times.")
    parser.add_argument("--caps", type=int, nargs="+", default=list(DEFAULT_CAPS))
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULTS_PATH)
    args = parser.parse_args()

    videos = args.video or _default_videos()
    config_payload = _load_config_payload(args.config)

    results: list[dict] = []
    for video_path in videos:
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")
        for cap in args.caps:
            print(f"Running {video_path.name} with detector_max_side={cap}...")
            results.append(run_case(video_path, cap, config_payload))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print()
    print_summary(results)
    print()
    print(f"Saved results to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
