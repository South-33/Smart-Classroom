from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any

import cv2
import joblib
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from smartcampus.backends.ultralytics_tracker import UltralyticsTrackerBackend  # noqa: E402
from smartcampus.config import default_app_config  # noqa: E402
from smartcampus.entry_classifier import (  # noqa: E402
    FEATURE_NAMES,
    evaluate_inside_entry_confirmation,
    features_from_sample,
    predict_track_boxes,
    sample_from_track_boxes,
)
from smartcampus.passage_counter import DoorPassageCounter, PassageCounterConfig  # noqa: E402
from smartcampus.types import PersonTrack  # noqa: E402


DEFAULT_ITEMS = (
    ("phone_backlit_close_walk", PROJECT_ROOT / "Liveness test" / "phone_backlit_close_walk.MOV", "entry"),
    ("phone_backlit_close_walk_no_entry", PROJECT_ROOT / "Liveness test" / "phone_backlit_close_walk_no_entry.mp4", "none"),
)


def parse_suite_item(value: str) -> tuple[str, Path, str]:
    name, rest = value.split(":", 1)
    path, expected = rest.rsplit(":", 1)
    if expected not in {"entry", "not_entry", "none", "unknown"}:
        raise argparse.ArgumentTypeError("expected must be entry, not_entry, none, or unknown")
    return name, Path(path), expected


def parse_args() -> argparse.Namespace:
    defaults = default_app_config()
    parser = argparse.ArgumentParser(description="Run the tuned bbox entry classifier on real tracked video clips.")
    parser.add_argument(
        "--model",
        type=Path,
        default=PROJECT_ROOT / "output" / "entry_classifier" / "entry_classifier_observable100ms_hgb_fast_60k_tuned.joblib",
    )
    parser.add_argument("--suite-item", action="append", type=parse_suite_item)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "output" / "entry_classifier" / "real_video_report.json")
    parser.add_argument("--yolo-model", default=defaults.model.yolo_model)
    parser.add_argument("--tracker", default=defaults.model.tracker)
    parser.add_argument("--conf", type=float, default=defaults.model.person_confidence)
    parser.add_argument("--detector-iou", type=float, default=defaults.model.detector_iou)
    parser.add_argument("--detector-max-side", type=int, default=defaults.model.detector_max_side)
    parser.add_argument("--lost-tail-frames", type=int, default=4)
    return parser.parse_args()


class OnnxProbabilityModel:
    def __init__(self, session: Any) -> None:
        self.session = session

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        input_name = self.session.get_inputs()[0].name
        outputs = self.session.run(None, {input_name: np.asarray(features, dtype=np.float32)})
        for output in outputs:
            array = np.asarray(output)
            if array.ndim == 2 and array.shape[1] >= 2:
                return array.astype(np.float32, copy=False)
            if isinstance(output, list) and output and isinstance(output[0], dict):
                return np.asarray(
                    [[float(row.get(0, 0.0)), float(row.get(1, 0.0))] for row in output],
                    dtype=np.float32,
                )
        raise RuntimeError("ONNX entry classifier did not return two-class probabilities")


def load_model_payload(path: Path) -> dict:
    if path.suffix.casefold() != ".onnx":
        return joblib.load(path)
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return {"model": OnnxProbabilityModel(session)}


def main() -> None:
    args = parse_args()
    model_payload = load_model_payload(args.model)
    feature_index = {name: index for index, name in enumerate(FEATURE_NAMES)}
    suite_items = args.suite_item or list(DEFAULT_ITEMS)
    results = [
        evaluate_clip(
            name=name,
            path=path,
            expected=expected,
            model_payload=model_payload,
            yolo_model=args.yolo_model,
            tracker_name=args.tracker,
            confidence=args.conf,
            detector_iou=args.detector_iou,
            detector_max_side=args.detector_max_side,
            feature_index=feature_index,
            lost_tail_frames=args.lost_tail_frames,
        )
        for name, path, expected in suite_items
    ]
    report = {
        "entry_classifier_model": str(args.model),
        "yolo_model": args.yolo_model,
        "tracker": args.tracker,
        "confidence": args.conf,
        "detector_iou": args.detector_iou,
        "detector_max_side": args.detector_max_side,
        "lost_tail_frames": args.lost_tail_frames,
        "results": results,
        "summary": {
            "total": len(results),
            "classifier_correct": sum(1 for result in results if result["classifier_correct"]),
            "passage_counter_correct": sum(1 for result in results if result["passage_counter_correct"]),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for result in results:
        print(
            f"{result['clip']}: expected={result['expected']} "
            f"classifier={result['classifier_main_label']}({result['classifier_main_probability']}) "
            f"passage={result['passage_counter_predicted']} "
            f"classifier_correct={result['classifier_correct']} passage_correct={result['passage_counter_correct']}"
        )
    print(f"wrote {args.output}")


def evaluate_clip(
    *,
    name: str,
    path: Path,
    expected: str,
    model_payload: dict,
    yolo_model: str,
    tracker_name: str,
    confidence: float,
    detector_iou: float,
    detector_max_side: int,
    feature_index: dict[str, int],
    lost_tail_frames: int,
    sample_params: dict | None = None,
) -> dict[str, Any]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video: {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    tracker = UltralyticsTrackerBackend(
        model_name=yolo_model,
        tracker_name=tracker_name,
        confidence=confidence,
        detector_iou=detector_iou,
        detector_max_side=detector_max_side,
    )
    frame_index = 0
    frame_tracks: list[list[PersonTrack]] = []
    while True:
        ok, frame = capture.read()
        if not ok or frame is None:
            break
        frame_tracks.append(tracker.track(frame))
        frame_index += 1
    capture.release()

    counter = DoorPassageCounter(PassageCounterConfig())
    events = []
    by_track: dict[int, dict[int, tuple[int, int, int, int]]] = {}
    for index, tracks in enumerate(frame_tracks):
        timestamp_ms = (index / max(fps, 1e-6)) * 1000.0
        events.extend(
            counter.update(
                tracks=tracks,
                frame_width=width,
                frame_height=height,
                frame_index=index,
                timestamp_ms=timestamp_ms,
            )
        )
        for track in tracks:
            by_track.setdefault(int(track.track_id), {})[index] = track.bbox
    events.extend(counter.flush())

    track_rows = []
    for track_id, boxes_by_frame in sorted(by_track.items()):
        first = min(boxes_by_frame)
        last = max(boxes_by_frame)
        end = min(len(frame_tracks) - 1, last + max(0, lost_tail_frames))
        boxes = [boxes_by_frame.get(index) for index in range(first, end + 1)]
        prediction = predict_track_boxes(
            model_payload,
            boxes,
            frame_width=width,
            frame_height=height,
            fps=fps,
            track_id=track_id,
            params=sample_params,
        )
        sample = sample_from_track_boxes(
            boxes,
            frame_width=width,
            frame_height=height,
            fps=fps,
            track_id=track_id,
            params=sample_params,
        )
        features = features_from_sample(sample, frame_width=width, frame_height=height)
        confirmation = evaluate_inside_entry_confirmation(prediction.probability, features)
        track_rows.append(
            {
                "track_id": track_id,
                "first_frame": first,
                "last_visible_frame": last,
                "sample_frames": len(boxes),
                "visible_frames": sum(1 for box in boxes if box is not None),
                "label": prediction.label,
                "probability": round(prediction.probability, 6),
                "reason": prediction.reason,
                "visible_ratio": round(prediction.visible_ratio, 6),
                "inside_confirmation": asdict(confirmation),
                "feature_summary": {
                    key: round(float(features[feature_index[key]]), 6)
                    for key in (
                        "area_growth",
                        "area_peak_to_last",
                        "tail_missing_ratio",
                        "last_visible_fraction",
                        "floor_max_commit_margin",
                        "floor_tail_commit_ratio",
                        "floor_last_committed",
                        "floor_last_commit_margin",
                        "visible_tail_ratio",
                    )
                },
            }
        )
    main_track = max(track_rows, key=lambda row: (row["visible_frames"], row["sample_frames"], row["probability"]), default=None)
    predicted_events = [event.direction for event in events]
    expected_classifier = "not_entry" if expected == "none" else expected
    return {
        "clip": name,
        "path": str(path),
        "expected": expected,
        "frame_count": len(frame_tracks),
        "frame_width": width,
        "frame_height": height,
        "fps": fps,
        "classifier_main_label": None if main_track is None else main_track["label"],
        "classifier_main_probability": None if main_track is None else main_track["probability"],
        "classifier_main_reason": None if main_track is None else main_track["reason"],
        "classifier_main_inside_confirmation": None if main_track is None else main_track["inside_confirmation"],
        "classifier_correct": main_track is not None and main_track["label"] == expected_classifier,
        "passage_counter_predicted": predicted_events,
        "passage_counter_correct": predicted_events == ([] if expected == "none" else [expected]),
        "passage_counter_events": [asdict(event) for event in events],
        "passage_counter_decisions": [asdict(decision) for decision in counter.decisions],
        "tracks": track_rows,
    }


if __name__ == "__main__":
    main()
