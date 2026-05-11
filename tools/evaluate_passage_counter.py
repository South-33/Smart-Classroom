from __future__ import annotations

import argparse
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


def expected_direction_for_variant(variant: str) -> str:
    return "exit" if "reverse" in variant else "entry"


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


def run_variant(
    *,
    frames: list[np.ndarray],
    fps: float,
    variant: str,
    output_dir: Path,
    model_name: str,
    tracker_name: str,
    confidence: float,
    detector_max_side: int,
    write_video: bool,
    config: PassageCounterConfig,
) -> dict[str, Any]:
    tracker = UltralyticsTrackerBackend(
        model_name=model_name,
        tracker_name=tracker_name,
        confidence=confidence,
        detector_max_side=detector_max_side,
    )
    counter = DoorPassageCounter(config)
    events: list[DoorEvent] = []
    annotated_path = output_dir / f"{variant}.mp4"
    writer = make_writer(annotated_path, fps, frames[0].shape) if write_video else None
    frame_summaries: list[dict[str, Any]] = []
    started = time.perf_counter()

    for frame_index, frame in enumerate(frames):
        timestamp_ms = (frame_index / max(fps, 1.0)) * 1000.0
        tracks = tracker.track(frame)
        frame_events = counter.update(
            tracks=tracks,
            frame_width=frame.shape[1],
            frame_height=frame.shape[0],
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
            annotated = frame.copy()
            for track in tracks:
                draw_track(annotated, track, (60, 220, 255), f"id {track.track_id} {track.confidence:.2f}")
            draw_counter_state(annotated, counter, events, variant)
            writer.write(annotated)

    flushed = counter.flush()
    events.extend(flushed)
    if writer is not None:
        final = frames[-1].copy()
        draw_counter_state(final, counter, events, variant)
        for _ in range(max(5, int(round(fps * 0.5)))):
            writer.write(final)
        writer.release()

    expected = expected_direction_for_variant(variant)
    predicted = [event.direction for event in events]
    elapsed = time.perf_counter() - started
    return {
        "variant": variant,
        "expected_direction": expected,
        "predicted_directions": predicted,
        "correct": predicted == [expected],
        "event_count": len(events),
        "events": [asdict(event) for event in events],
        "decisions": [asdict(decision) for decision in counter.decisions],
        "frames": len(frames),
        "fps": fps,
        "elapsed_seconds": round(elapsed, 3),
        "annotated_video": str(annotated_path) if write_video else None,
        "frame_summaries": frame_summaries,
    }


def main() -> None:
    defaults = default_app_config()
    parser = argparse.ArgumentParser(description="Evaluate near-camera doorway passage counting on a clip and simple variants.")
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "output" / "passage_counter")
    parser.add_argument("--variants", nargs="+", default=["original", "mirror", "reverse", "mirror_reverse"])
    parser.add_argument("--model", default=defaults.model.yolo_model)
    parser.add_argument("--tracker", default=defaults.model.tracker)
    parser.add_argument("--conf", type=float, default=defaults.model.person_confidence)
    parser.add_argument("--detector-max-side", type=int, default=defaults.model.detector_max_side)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--min-track-frames", type=int, default=8)
    parser.add_argument("--lost-frames", type=int, default=8)
    parser.add_argument("--near-area", type=float, default=0.08)
    parser.add_argument("--growth", type=float, default=1.7)
    parser.add_argument("--shrink", type=float, default=1.7)
    args = parser.parse_args()

    frames, fps = read_video(args.video)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = PassageCounterConfig(
        min_track_frames=args.min_track_frames,
        lost_frames=args.lost_frames,
        near_area_fraction=args.near_area,
        approach_growth_ratio=args.growth,
        exit_shrink_ratio=args.shrink,
    )
    results = []
    for variant in args.variants:
        result = run_variant(
            frames=variant_frames(frames, variant),
            fps=fps,
            variant=variant,
            output_dir=args.output_dir,
            model_name=args.model,
            tracker_name=args.tracker,
            confidence=args.conf,
            detector_max_side=args.detector_max_side,
            write_video=not args.no_video,
            config=config,
        )
        results.append(result)
        print(
            f"{variant}: expected={result['expected_direction']} "
            f"predicted={result['predicted_directions']} correct={result['correct']}"
        )

    report = {
        "video": str(args.video),
        "config": asdict(config),
        "model": args.model,
        "tracker": args.tracker,
        "detector_max_side": args.detector_max_side,
        "results": results,
        "accuracy": sum(1 for result in results if result["correct"]) / max(1, len(results)),
    }
    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {report_path}")


if __name__ == "__main__":
    main()
