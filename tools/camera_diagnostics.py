from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
import sys
import time
import statistics

import cv2

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from smartcampus.runtime import SmartCampusRuntime


def _timestamp() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _log(message: str) -> None:
    print(f"[{_timestamp()}] {message}")


def _summary(values: list[float]) -> str:
    if not values:
        return "--"
    ordered = sorted(values)
    p95_index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * 0.95)))
    return (
        f"avg={statistics.fmean(values):.2f}ms "
        f"p50={statistics.median(values):.2f}ms "
        f"p95={ordered[p95_index]:.2f}ms "
        f"max={max(values):.2f}ms"
    )


def _summary_payload(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"avg_ms": None, "p50_ms": None, "p95_ms": None, "max_ms": None}
    ordered = sorted(values)
    p95_index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * 0.95)))
    return {
        "avg_ms": round(statistics.fmean(values), 3),
        "p50_ms": round(statistics.median(values), 3),
        "p95_ms": round(ordered[p95_index], 3),
        "max_ms": round(max(values), 3),
    }


def _rate_from_ms(values: list[float]) -> float | None:
    if not values:
        return None
    mean_ms = statistics.fmean(values)
    if mean_ms <= 0:
        return None
    return 1000.0 / mean_ms


def _delivered_fps_from_timestamps(frame_timestamps: list[float]) -> float | None:
    if len(frame_timestamps) < 2:
        return None
    elapsed_capture_ms = frame_timestamps[-1] - frame_timestamps[0]
    if elapsed_capture_ms <= 0:
        return None
    return (len(frame_timestamps) - 1) * 1000.0 / elapsed_capture_ms


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Desktop camera diagnostics harness")
    parser.add_argument(
        "--max-index",
        type=int,
        default=4,
        help="Maximum number of camera slots to enumerate",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional config JSON path to use for camera negotiation.",
    )
    parser.add_argument(
        "--camera",
        type=int,
        nargs="*",
        default=None,
        help="Specific camera indices to probe after enumeration",
    )
    parser.add_argument(
        "--preview-frames",
        type=int,
        default=3,
        help="Number of preview frames to pull per selected camera",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=None,
        help="Optional directory to save decoded preview JPEGs",
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        default=None,
        help="Optional path to write machine-readable camera diagnostics JSON.",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=1,
        help="Log every N preview frames; use 0 to print only the summary",
    )
    parser.add_argument(
        "--warmup-frames",
        type=int,
        default=5,
        help="Discard this many initial preview frames from timing summaries",
    )
    parser.add_argument(
        "--fail-on-error",
        action="store_true",
        help="Return a nonzero exit code if any selected camera preview probe fails.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    runtime = SmartCampusRuntime() if args.config is None else SmartCampusRuntime(config_path=args.config)

    _log("Enumerating camera list via runtime_cameras()")
    refresh_started = time.perf_counter()
    cameras = runtime.runtime_cameras(max_index=args.max_index)["cameras"]
    refresh_elapsed = time.perf_counter() - refresh_started
    _log(f"Found {len(cameras)} camera candidate(s) in {refresh_elapsed:.2f}s")
    for camera in cameras:
        _log(
            "camera "
            f"index={camera['index']} "
            f"name={camera['name']} "
            f"hint={camera.get('system_name_hint')!r} "
            f"profile={camera.get('profile_id')!r}"
        )

    selected_indices = args.camera
    if selected_indices is None:
        selected_indices = [int(camera["index"]) for camera in cameras]

    if args.save_dir is not None:
        args.save_dir.mkdir(parents=True, exist_ok=True)

    failed_indices: list[int] = []
    probe_results: list[dict] = []
    for camera_index in selected_indices:
        _log(f"Preview probe start index={camera_index}")
        elapsed_ms: list[float] = []
        read_ms: list[float] = []
        normalize_ms: list[float] = []
        frame_timestamps: list[float] = []
        frame_sequences: list[int] = []
        saved_paths: list[str] = []
        error: str | None = None
        try:
            first_summary_started: float | None = None
            last_summary_finished: float | None = None
            for frame_number in range(args.preview_frames):
                started = time.perf_counter()
                payload = runtime.preview_camera(camera_index)
                finished = time.perf_counter()
                elapsed = finished - started
                include_in_summary = frame_number >= max(0, int(args.warmup_frames))
                if include_in_summary:
                    if first_summary_started is None:
                        first_summary_started = started
                    last_summary_finished = finished
                    elapsed_ms.append(elapsed * 1000.0)
                    if payload.get("read_ms") is not None:
                        read_ms.append(float(payload["read_ms"]))
                    if payload.get("normalize_ms") is not None:
                        normalize_ms.append(float(payload["normalize_ms"]))
                    if payload.get("frame_timestamp_ms") is not None:
                        frame_timestamps.append(float(payload["frame_timestamp_ms"]))
                    if payload.get("frame_sequence") is not None:
                        frame_sequences.append(int(payload["frame_sequence"]))
                if args.log_every > 0 and ((frame_number + 1) == 1 or (frame_number + 1) % args.log_every == 0):
                    _log(
                        f"preview index={camera_index} frame={frame_number + 1}/{args.preview_frames} "
                        f"elapsed={elapsed:.2f}s "
                        f"read={payload.get('read_ms')}ms "
                        f"norm={payload.get('normalize_ms')}ms "
                        f"seq={payload.get('frame_sequence')} "
                        f"ts={payload.get('frame_timestamp_ms')} "
                        f"size={payload['width']}x{payload['height']} "
                        f"backend={payload.get('backend')} "
                        f"fourcc={payload.get('fourcc')} "
                        f"req={payload.get('requested_width')}x{payload.get('requested_height')}@{payload.get('requested_fps')} "
                        f"exposure={payload.get('exposure')} "
                        f"auto_exposure={payload.get('auto_exposure')}"
                    )
                if args.save_dir is not None:
                    frame = payload["frame"]
                    output_path = args.save_dir / f"camera_{camera_index}_frame_{frame_number + 1}.jpg"
                    if not cv2.imwrite(str(output_path), frame):
                        raise RuntimeError(f"Unable to save preview frame to {output_path}")
                    saved_paths.append(str(output_path))
                    _log(f"saved {output_path}")
            delivered_fps = _delivered_fps_from_timestamps(frame_timestamps)
            loop_fps = _rate_from_ms(elapsed_ms)
            wall_fps = None
            if first_summary_started is not None and last_summary_finished is not None:
                wall_elapsed = last_summary_finished - first_summary_started
                if wall_elapsed > 0.0:
                    wall_fps = len(elapsed_ms) / wall_elapsed
            _log(
                f"preview index={camera_index} summary "
                f"elapsed {_summary(elapsed_ms)} | read {_summary(read_ms)} | "
                f"normalize {_summary(normalize_ms)} | delivered_fps="
                f"{'--' if delivered_fps is None else f'{delivered_fps:.2f}'} | "
                f"loop_fps={'--' if loop_fps is None else f'{loop_fps:.2f}'} | "
                f"wall_fps={'--' if wall_fps is None else f'{wall_fps:.2f}'} | "
                f"timestamps={len(frame_timestamps)}/{len(elapsed_ms)} "
                f"sequences={len(frame_sequences)}/{len(elapsed_ms)}"
            )
        except Exception as exc:  # noqa: BLE001
            failed_indices.append(camera_index)
            error = repr(exc)
            _log(f"preview index={camera_index} ERROR {exc!r}")
        finally:
            runtime.stop_camera_preview()
            _log(f"Preview probe stop index={camera_index}")
            delivered_fps = _delivered_fps_from_timestamps(frame_timestamps)
            loop_fps = _rate_from_ms(elapsed_ms)
            wall_fps = None
            if "first_summary_started" in locals() and "last_summary_finished" in locals():
                if first_summary_started is not None and last_summary_finished is not None:
                    wall_elapsed = last_summary_finished - first_summary_started
                    if wall_elapsed > 0.0:
                        wall_fps = len(elapsed_ms) / wall_elapsed
            probe_results.append(
                {
                    "camera_index": camera_index,
                    "ok": error is None,
                    "error": error,
                    "elapsed": _summary_payload(elapsed_ms),
                    "read": _summary_payload(read_ms),
                    "normalize": _summary_payload(normalize_ms),
                    "delivered_fps": None if delivered_fps is None else round(delivered_fps, 3),
                    "loop_fps": None if loop_fps is None else round(loop_fps, 3),
                    "wall_fps": None if wall_fps is None else round(wall_fps, 3),
                    "timed_frames": len(elapsed_ms),
                    "timestamp_count": len(frame_timestamps),
                    "sequence_count": len(frame_sequences),
                    "saved_paths": saved_paths,
                }
            )

    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(
            json.dumps(
                {
                    "cameras": cameras,
                    "selected_indices": selected_indices,
                    "probe_results": probe_results,
                    "failed_indices": failed_indices,
                    "refresh_seconds": round(refresh_elapsed, 3),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        _log(f"Saved JSON diagnostics to {args.json_output}")

    if args.fail_on_error and not selected_indices:
        _log("No camera candidates were available to probe")
        return 1
    if failed_indices and args.fail_on_error:
        _log(f"Preview probe failed for camera indices: {failed_indices}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
