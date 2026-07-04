from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_VIDEO_DIR = ROOT_DIR / "Liveness test"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "output" / "concurrent_video_stress"
VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi"}


def _default_videos() -> list[Path]:
    videos = sorted(
        (path for path in DEFAULT_VIDEO_DIR.glob("*") if path.suffix.lower() in VIDEO_SUFFIXES),
        key=lambda path: path.stat().st_size,
        reverse=True,
    )
    if not videos:
        raise FileNotFoundError(f"No video fixtures found under {DEFAULT_VIDEO_DIR}")
    return videos


def _worker_command(args: argparse.Namespace, video: Path, output: Path) -> list[str]:
    if args.benchmark == "yolo":
        return [
            sys.executable,
            str(ROOT_DIR / "tools" / "benchmark_yolo_only.py"),
            "--video",
            str(video),
            "--model",
            args.model,
            "--mode",
            args.mode,
            "--warmup-frames",
            str(args.warmup_frames),
            "--max-frames",
            str(args.max_frames),
            "--output",
            str(output),
        ]
    if args.benchmark == "full-pipeline":
        return [
            sys.executable,
            str(ROOT_DIR / "tools" / "benchmark_full_pipeline.py"),
            "--video",
            str(video),
            "--max-frames",
            str(args.max_frames),
            "--output",
            str(output),
        ]
    raise ValueError(f"Unsupported benchmark: {args.benchmark}")


def _read_worker_rows(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, dict)]
    if isinstance(payload, dict):
        return [payload]
    return []


def _tail_text(path: Path, max_lines: int) -> str:
    if max_lines <= 0 or not path.exists():
        return ""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(lines[-max_lines:])


def _summarize(args: argparse.Namespace, worker_results: list[dict[str, Any]], wall_seconds: float) -> dict[str, Any]:
    successful = [row for row in worker_results if row["returncode"] == 0 and row.get("rows")]
    failed = [row for row in worker_results if row["returncode"] != 0]
    total_frames = 0
    worker_fps_values: list[float] = []
    for worker in successful:
        rows = worker.get("rows") or []
        if not rows:
            continue
        # Each worker is launched with one video and one mode/model combination.
        row = rows[0]
        total_frames += int(row.get("frame_count") or 0)
        fps = row.get("pipeline_fps")
        if fps is not None:
            worker_fps_values.append(float(fps))
    return {
        "benchmark": args.benchmark,
        "mode": args.mode if args.benchmark == "yolo" else "live-like",
        "model": args.model if args.benchmark == "yolo" else None,
        "concurrency": args.concurrency,
        "max_frames_per_worker": args.max_frames,
        "wall_seconds": round(wall_seconds, 3),
        "successful_workers": len(successful),
        "failed_workers": len(failed),
        "total_frames": total_frames,
        "aggregate_wall_fps": round(total_frames / wall_seconds, 3) if wall_seconds > 0 else None,
        "sum_worker_fps": round(sum(worker_fps_values), 3) if worker_fps_values else None,
        "workers": worker_results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch many video benchmark workers concurrently.")
    parser.add_argument("--benchmark", choices=("yolo", "full-pipeline"), default="yolo")
    parser.add_argument("--video", type=Path, action="append")
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--max-frames", type=int, default=60)
    parser.add_argument("--warmup-frames", type=int, default=5)
    parser.add_argument("--model", default="yolo26s.pt")
    parser.add_argument("--mode", choices=("predict", "track"), default="track")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--failure-tail-lines", type=int, default=40)
    args = parser.parse_args()

    if args.concurrency < 1:
        raise SystemExit("--concurrency must be >= 1")
    videos = args.video or _default_videos()
    selected = [videos[index % len(videos)] for index in range(args.concurrency)]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_id = time.strftime("%Y%m%d-%H%M%S")
    worker_specs: list[dict[str, Any]] = []
    processes: list[subprocess.Popen[str]] = []
    started = time.perf_counter()
    for index, video in enumerate(selected):
        worker_output = args.output_dir / f"{run_id}-worker-{index:02d}.json"
        log_output = args.output_dir / f"{run_id}-worker-{index:02d}.log"
        command = _worker_command(args, video, worker_output)
        log_handle = log_output.open("w", encoding="utf-8")
        process = subprocess.Popen(
            command,
            cwd=ROOT_DIR,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
        processes.append(process)
        worker_specs.append(
            {
                "index": index,
                "video": str(video),
                "output": str(worker_output),
                "log": str(log_output),
                "command": command,
                "_log_handle": log_handle,
            }
        )

    worker_results: list[dict[str, Any]] = []
    for process, spec in zip(processes, worker_specs, strict=True):
        returncode = process.wait()
        spec["_log_handle"].close()
        output_path = Path(spec["output"])
        log_path = Path(spec["log"])
        rows = _read_worker_rows(output_path) if output_path.exists() else []
        worker_results.append(
            {
                "index": spec["index"],
                "video": spec["video"],
                "returncode": returncode,
                "output": spec["output"],
                "log": spec["log"],
                "failure_log_tail": _tail_text(log_path, args.failure_tail_lines) if returncode else "",
                "rows": rows,
            }
        )

    wall_seconds = time.perf_counter() - started
    summary = _summarize(args, worker_results, wall_seconds)
    output = args.output or (args.output_dir / f"{run_id}-summary.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved results to {output}")
    return 1 if summary["failed_workers"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
