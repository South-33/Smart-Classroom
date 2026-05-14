from __future__ import annotations

import argparse
import gc
import json
from dataclasses import asdict
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from smartcampus.backends.ultralytics_tracker import UltralyticsTrackerBackend  # noqa: E402
from smartcampus.config import default_app_config  # noqa: E402
from smartcampus.passage_counter import DoorPassageCounter, PassageCounterConfig  # noqa: E402
from smartcampus.types import DoorEvent, PersonTrack  # noqa: E402


DEFAULT_VIDEO = PROJECT_ROOT / "Liveness test" / "phone_backlit_close_walk.MOV"
DEFAULT_SUITE = (
    ("phone_backlit_close_walk", PROJECT_ROOT / "Liveness test" / "phone_backlit_close_walk.MOV", "entry"),
    ("phone_backlit_close_walk_no_entry", PROJECT_ROOT / "Liveness test" / "phone_backlit_close_walk_no_entry.mp4", "none"),
    ("chair_2026_04_23_13_55_56", PROJECT_ROOT / "Liveness test" / "2026-04-23 13-55-56.mkv", "none"),
    ("chair_2026_04_25_07_36_50", PROJECT_ROOT / "Liveness test" / "2026-04-25 07-36-50.mkv", "none"),
    ("chair_2026_04_25_07_37_02", PROJECT_ROOT / "Liveness test" / "2026-04-25 07-37-02.mkv", "none"),
    ("chair_2026_04_25_07_37_24", PROJECT_ROOT / "Liveness test" / "2026-04-25 07-37-24.mkv", "none"),
    ("chair_2026_04_25_07_37_35", PROJECT_ROOT / "Liveness test" / "2026-04-25 07-37-35.mkv", "none"),
)


def read_video(path: Path) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError(f"Video has no readable frames: {path}")
    return frames, fps


def variant_frames(frames: list[np.ndarray], variant: str) -> list[np.ndarray]:
    output = frames
    if "reverse" in variant:
        output = list(reversed(output))
    if "mirror" in variant:
        output = [cv2.flip(frame, 1) for frame in output]
    return output


def expected_direction_for_variant(base_expected: str, variant: str) -> str:
    if base_expected == "none":
        return "none"
    if "reverse" in variant:
        return "exit" if base_expected == "entry" else "entry"
    return base_expected


def expected_predictions(expected: str) -> list[str]:
    return [] if expected == "none" else [expected]


def draw_track(frame: np.ndarray, track: PersonTrack, color: tuple[int, int, int], label: str) -> None:
    x1, y1, x2, y2 = track.bbox
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(
        frame,
        label,
        (x1, max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
        cv2.LINE_AA,
    )


def draw_counter_state(frame: np.ndarray, counter: DoorPassageCounter, events: list[DoorEvent], variant: str) -> None:
    lines = [
        f"variant: {variant}",
        f"events: {len(events)}",
    ]
    if events:
        event = events[-1]
        lines.append(f"last: {event.direction} track {event.track_id}")
    for index, line in enumerate(lines):
        y = 28 + (index * 24)
        cv2.putText(frame, line, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (35, 240, 160), 2, cv2.LINE_AA)

    # Show the current tracked path summaries without turning this into a UI.
    y = frame.shape[0] - 24
    for track_id, state in list(counter.states.items())[-4:]:
        if not state.samples:
            continue
        first = state.samples[0]
        last = state.samples[-1]
        growth = last.area_fraction / max(first.area_fraction, 1e-6)
        text = f"id {track_id}: n={len(state.samples)} area {first.area_fraction:.3f}->{last.area_fraction:.3f} x{growth:.1f}"
        cv2.putText(frame, text, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 220, 255), 1, cv2.LINE_AA)
        y -= 20


def make_writer(path: Path, fps: float, frame_shape: tuple[int, int, int]):
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frame_shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(str(path), fourcc, fps, (width, height))


def track_frames(
    frames: list[np.ndarray],
    *,
    model_name: str,
    tracker_name: str,
    confidence: float,
    detector_iou: float,
    detector_max_side: int,
) -> list[list[PersonTrack]]:
    tracker = UltralyticsTrackerBackend(
        model_name=model_name,
        tracker_name=tracker_name,
        confidence=confidence,
        detector_iou=detector_iou,
        detector_max_side=detector_max_side,
    )
    return [tracker.track(frame) for frame in frames]


def run_tracks(
    *,
    frames: list[np.ndarray] | None,
    frame_shapes: list[tuple[int, int, int]],
    tracked_frames: list[list[PersonTrack]],
    fps: float,
    variant: str,
    output_dir: Path,
    write_video: bool,
    config: PassageCounterConfig,
    expected_direction: str,
) -> dict[str, Any]:
    counter = DoorPassageCounter(config)
    events: list[DoorEvent] = []
    annotated_path = output_dir / f"{variant}.mp4"
    if write_video and frames is None:
        raise ValueError("frames are required when writing annotated video")
    writer = make_writer(annotated_path, fps, frame_shapes[0]) if write_video else None
    frame_summaries: list[dict[str, Any]] = []
    started = time.perf_counter()

    for frame_index, tracks in enumerate(tracked_frames):
        frame_shape = frame_shapes[frame_index]
        timestamp_ms = (frame_index / max(fps, 1.0)) * 1000.0
        frame_events = counter.update(
            tracks=tracks,
            frame_width=frame_shape[1],
            frame_height=frame_shape[0],
            frame_index=frame_index,
            timestamp_ms=timestamp_ms,
        )
        events.extend(frame_events)
        frame_summaries.append(
            {
                "frame_index": frame_index,
                "track_count": len(tracks),
                "tracks": [
                    {"track_id": track.track_id, "bbox": list(track.bbox), "confidence": round(float(track.confidence), 4)}
                    for track in tracks
                ],
                "events": [asdict(event) for event in frame_events],
            }
        )
        if writer is not None:
            if frames is None:
                raise RuntimeError("Video writer requested but source frames were not loaded")
            frame = frames[frame_index]
            annotated = frame.copy()
            for track in tracks:
                draw_track(annotated, track, (60, 220, 255), f"id {track.track_id} {track.confidence:.2f}")
            draw_counter_state(annotated, counter, events, variant)
            writer.write(annotated)

    flushed = counter.flush()
    events.extend(flushed)
    if writer is not None:
        if frames is None:
            raise RuntimeError("Video writer requested but source frames were not loaded")
        final = frames[-1].copy()
        draw_counter_state(final, counter, events, variant)
        for _ in range(max(5, int(round(fps * 0.5)))):
            writer.write(final)
        writer.release()

    expected = expected_direction_for_variant(expected_direction, variant)
    predicted = [event.direction for event in events]
    elapsed = time.perf_counter() - started
    return {
        "variant": variant,
        "expected_direction": expected,
        "predicted_directions": predicted,
        "correct": predicted == expected_predictions(expected),
        "event_count": len(events),
        "events": [asdict(event) for event in events],
        "decisions": [asdict(decision) for decision in counter.decisions],
        "frames": len(tracked_frames),
        "fps": fps,
        "elapsed_seconds": round(elapsed, 3),
        "annotated_video": str(annotated_path) if write_video else None,
        "frame_summaries": frame_summaries,
    }


def parse_suite_item(value: str) -> tuple[str, Path, str]:
    parts = value.split(":", 2)
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("suite items must be name:path:expected, where expected is entry, exit, or none")
    name, path, expected = parts
    if expected not in {"entry", "exit", "none"}:
        raise argparse.ArgumentTypeError("expected must be entry, exit, or none")
    return name, Path(path), expected


def config_grid() -> list[tuple[str, PassageCounterConfig]]:
    configs: list[tuple[str, PassageCounterConfig]] = []
    for near_area in (0.08, 0.10, 0.12):
        for final_area in (0.10, 0.12, 0.16):
            for growth in (1.7, 2.1, 2.6):
                configs.append(
                    (
                        f"near{near_area:.2f}_final{final_area:.2f}_growth{growth:.1f}",
                        PassageCounterConfig(
                            near_area_fraction=near_area,
                            min_final_area_fraction=final_area,
                            approach_growth_ratio=growth,
                            exit_shrink_ratio=growth,
                        ),
                    )
                )
    return configs


def score_result(result: dict[str, Any]) -> dict[str, int]:
    expected = result["expected_direction"]
    predicted = result["predicted_directions"]
    false_positive = 1 if expected == "none" and predicted else 0
    missed = 1 if expected != "none" and not predicted else 0
    wrong_direction = 1 if expected != "none" and predicted and predicted != [expected] else 0
    correct = 1 if result["correct"] else 0
    return {
        "correct": correct,
        "false_positive": false_positive,
        "missed": missed,
        "wrong_direction": wrong_direction,
    }


def main() -> None:
    defaults = default_app_config()
    parser = argparse.ArgumentParser(description="Evaluate near-camera doorway passage counting on a clip and simple variants.")
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--expected", choices=["entry", "exit", "none"], default="entry")
    parser.add_argument("--suite", action="store_true", help="Run the built-in local passage/no-entry suite.")
    parser.add_argument("--suite-item", action="append", type=parse_suite_item, help="Extra suite item: name:path:expected")
    parser.add_argument("--grid-search", action="store_true", help="Try a small threshold grid and rank configs by false positives, misses, and correctness.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "output" / "passage_counter")
    parser.add_argument("--variants", nargs="+", default=["original", "mirror", "reverse", "mirror_reverse"])
    parser.add_argument("--model", default=defaults.model.yolo_model)
    parser.add_argument("--tracker", default=defaults.model.tracker)
    parser.add_argument("--conf", type=float, default=defaults.model.person_confidence)
    parser.add_argument("--detector-iou", type=float, default=defaults.model.detector_iou)
    parser.add_argument("--detector-max-side", type=int, default=defaults.model.detector_max_side)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--min-track-frames", type=int, default=8)
    parser.add_argument("--lost-frames", type=int, default=8)
    parser.add_argument("--near-area", type=float, default=0.08)
    parser.add_argument("--min-final-area", type=float, default=0.10)
    parser.add_argument("--growth", type=float, default=1.7)
    parser.add_argument("--shrink", type=float, default=1.7)
    parser.add_argument("--min-secondary-progress", type=float, default=0.08)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    base_config = PassageCounterConfig(
        min_track_frames=args.min_track_frames,
        lost_frames=args.lost_frames,
        near_area_fraction=args.near_area,
        min_final_area_fraction=args.min_final_area,
        approach_growth_ratio=args.growth,
        exit_shrink_ratio=args.shrink,
        min_secondary_progress_ratio=args.min_secondary_progress,
    )

    suite_items = []
    if args.suite:
        suite_items.extend((name, path, expected) for name, path, expected in DEFAULT_SUITE if path.exists())
    if args.suite_item:
        suite_items.extend(args.suite_item)
    if not suite_items:
        suite_items = [(args.video.stem, args.video, args.expected)]

    tracked_variants: dict[
        tuple[str, str],
        tuple[list[np.ndarray] | None, list[tuple[int, int, int]], list[list[PersonTrack]], float],
    ] = {}
    for clip_name, clip_path, _expected in suite_items:
        frames, fps = read_video(clip_path)
        for variant in args.variants:
            current_frames = variant_frames(frames, variant)
            frame_shapes = [tuple(frame.shape) for frame in current_frames]
            tracked_variants[(clip_name, variant)] = (
                current_frames if not args.no_video else None,
                frame_shapes,
                track_frames(
                    current_frames,
                    model_name=args.model,
                    tracker_name=args.tracker,
                    confidence=args.conf,
                    detector_iou=args.detector_iou,
                    detector_max_side=args.detector_max_side,
                ),
                fps,
            )
            if args.no_video:
                del current_frames
                gc.collect()
        if args.no_video:
            del frames
            gc.collect()

    search_configs = config_grid() if args.grid_search else [("selected", base_config)]
    config_reports: list[dict[str, Any]] = []
    for config_name, config in search_configs:
        results = []
        config_dir = args.output_dir / config_name if args.grid_search else args.output_dir
        for clip_name, clip_path, expected in suite_items:
            for variant in args.variants:
                frames, frame_shapes, tracked_frames, fps = tracked_variants[(clip_name, variant)]
                result = run_tracks(
                    frames=frames,
                    frame_shapes=frame_shapes,
                    tracked_frames=tracked_frames,
                    fps=fps,
                    variant=f"{clip_name}_{variant}",
                    output_dir=config_dir,
                    write_video=not args.no_video and not args.grid_search,
                    config=config,
                    expected_direction=expected,
                )
                result["clip"] = clip_name
                result["clip_path"] = str(clip_path)
                results.append(result)
                print(
                    f"{config_name} {clip_name}/{variant}: expected={result['expected_direction']} "
                    f"predicted={result['predicted_directions']} correct={result['correct']}"
                )
        scores = [score_result(result) for result in results]
        summary = {
            "correct": sum(score["correct"] for score in scores),
            "false_positive": sum(score["false_positive"] for score in scores),
            "missed": sum(score["missed"] for score in scores),
            "wrong_direction": sum(score["wrong_direction"] for score in scores),
            "total": len(results),
        }
        config_reports.append(
            {
                "name": config_name,
                "config": asdict(config),
                "summary": summary,
                "results": results,
            }
        )

    config_reports.sort(
        key=lambda item: (
            item["summary"]["false_positive"],
            item["summary"]["missed"],
            item["summary"]["wrong_direction"],
            -item["summary"]["correct"],
        )
    )

    report = {
        "model": args.model,
        "tracker": args.tracker,
        "detector_iou": args.detector_iou,
        "detector_max_side": args.detector_max_side,
        "variants": args.variants,
        "suite_items": [{"name": name, "path": str(path), "expected": expected} for name, path, expected in suite_items],
        "configs": config_reports,
        "best_config": config_reports[0] if config_reports else None,
    }
    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {report_path}")


if __name__ == "__main__":
    main()
