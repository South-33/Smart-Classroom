from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcampus.backends.ultralytics_batched import UltralyticsBatchedByteTracker  # noqa: E402
from smartcampus.backends.ultralytics_tracker import detector_imgsz_for_shape  # noqa: E402


@dataclass(slots=True)
class FrameRecord:
    frame_index: int
    person_count: int
    max_nested_iou: float
    min_confidence: float | None
    max_confidence: float | None


def _load_config(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _parse_csv_floats(value: str) -> list[float]:
    return [float(part.strip()) for part in value.split(",") if part.strip()]


def _parse_csv_strings(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_w = max(0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0, min(ay2, by2) - max(ay1, by1))
    inter = float(inter_w * inter_h)
    area_a = float(max(0, ax2 - ax1) * max(0, ay2 - ay1))
    area_b = float(max(0, bx2 - bx1) * max(0, by2 - by1))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _max_pair_iou(boxes: list[tuple[int, int, int, int]]) -> float:
    best = 0.0
    for i, left in enumerate(boxes):
        for right in boxes[i + 1 :]:
            best = max(best, _iou(left, right))
    return best


def _person_boxes_from_result(result: Any) -> tuple[list[tuple[int, int, int, int]], list[float]]:
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return [], []
    xyxy = boxes.xyxy.detach().cpu().numpy()
    confs = boxes.conf.detach().cpu().numpy() if boxes.conf is not None else np.zeros((len(boxes),), dtype=float)
    classes = boxes.cls.detach().cpu().numpy() if boxes.cls is not None else np.full((len(boxes),), -1, dtype=float)
    names = getattr(result, "names", {}) or {}
    person_boxes: list[tuple[int, int, int, int]] = []
    person_confs: list[float] = []
    for raw_box, raw_conf, raw_class in zip(xyxy, confs, classes, strict=True):
        class_id = int(raw_class)
        class_name = names.get(class_id) if isinstance(names, dict) else None
        if class_name != "person":
            continue
        x1, y1, x2, y2 = raw_box
        person_boxes.append((int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))))
        person_confs.append(float(raw_conf))
    return person_boxes, person_confs


def _annotate(frame: np.ndarray, boxes: list[tuple[int, int, int, int]], confs: list[float], label: str) -> np.ndarray:
    annotated = frame.copy()
    for index, (box, conf) in enumerate(zip(boxes, confs, strict=True), start=1):
        x1, y1, x2, y2 = box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 220, 255), 2)
        cv2.putText(
            annotated,
            f"{index}:{conf:.2f}",
            (x1, max(24, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 220, 255),
            2,
            cv2.LINE_AA,
        )
    cv2.putText(
        annotated,
        label,
        (24, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return annotated


def _collect_frames(video: Path, *, max_frames: int, stride: int) -> list[tuple[int, np.ndarray]]:
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video}")
    frames: list[tuple[int, np.ndarray]] = []
    frame_index = -1
    try:
        while len(frames) < max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            frame_index += 1
            if frame_index % stride == 0:
                frames.append((frame_index, frame))
    finally:
        capture.release()
    if not frames:
        raise RuntimeError(f"No frames read from {video}")
    return frames


def _summarize(records: list[FrameRecord], max_expected: int, soft_max_expected: int) -> dict[str, Any]:
    under_min = [record for record in records if record.person_count < 1]
    over_limit = [record for record in records if record.person_count > max_expected]
    over_soft_limit = [record for record in records if record.person_count > soft_max_expected]
    counts = [record.person_count for record in records]
    nested = [record for record in records if record.max_nested_iou >= 0.5 and record.person_count > max_expected]
    return {
        "frames": len(records),
        "average_person_count": float(sum(counts) / len(counts)) if counts else 0.0,
        "min_person_count": min(counts) if counts else 0,
        "max_person_count": max(counts) if counts else 0,
        "under_one_person_frames": len(under_min),
        "under_one_person_ratio": float(len(under_min) / len(records)) if records else 0.0,
        "over_expected_frames": len(over_limit),
        "over_expected_ratio": float(len(over_limit) / len(records)) if records else 0.0,
        "over_soft_expected_frames": len(over_soft_limit),
        "over_soft_expected_ratio": float(len(over_soft_limit) / len(records)) if records else 0.0,
        "nested_duplicate_frames": len(nested),
        "worst_frames": [
            {
                "frame_index": record.frame_index,
                "person_count": record.person_count,
                "max_nested_iou": record.max_nested_iou,
                "min_confidence": record.min_confidence,
                "max_confidence": record.max_confidence,
            }
            for record in sorted(records, key=lambda item: (item.person_count, item.max_nested_iou), reverse=True)[:10]
        ],
    }


def _run_predict_case(
    *,
    model: Any,
    frames: list[tuple[int, np.ndarray]],
    confidence: float,
    detector_iou: float,
    detector_max_side: int | None,
    force_nms: bool,
    max_expected: int,
    soft_max_expected: int,
    batch_size: int,
    sample_dir: Path,
    sample_limit: int,
) -> tuple[dict[str, Any], list[FrameRecord]]:
    records: list[FrameRecord] = []
    saved = 0
    for start in range(0, len(frames), batch_size):
        batch = frames[start : start + batch_size]
        batch_frames = [frame for _frame_index, frame in batch]
        kwargs: dict[str, Any] = {"conf": confidence, "iou": detector_iou, "verbose": False, "batch": len(batch_frames)}
        if force_nms:
            kwargs["end2end"] = False
        detector_imgsz = detector_imgsz_for_shape(batch_frames[0].shape, detector_max_side)
        if detector_imgsz is not None:
            kwargs["imgsz"] = detector_imgsz
        results = model.predict(batch_frames, **kwargs)
        for (frame_index, frame), result in zip(batch, results, strict=True):
            boxes, confs = _person_boxes_from_result(result)
            record = FrameRecord(
                frame_index=frame_index,
                person_count=len(boxes),
                max_nested_iou=_max_pair_iou(boxes),
                min_confidence=min(confs) if confs else None,
                max_confidence=max(confs) if confs else None,
            )
            records.append(record)
            if saved < sample_limit and (record.person_count > soft_max_expected or record.person_count < 1):
                sample_path = (
                    sample_dir
                    / f"predict_f{frame_index:05d}_c{confidence:.2f}_iou{detector_iou:.2f}_nms{int(force_nms)}.jpg"
                )
                cv2.imwrite(
                    str(sample_path),
                    _annotate(frame, boxes, confs, f"predict conf={confidence:.2f} iou={detector_iou:.2f} nms={force_nms}"),
                )
                saved += 1
    return _summarize(records, max_expected, soft_max_expected), records


def _run_batched_track_case(
    *,
    video: Path,
    model_name: str,
    tracker_name: str,
    confidence: float,
    detector_iou: float,
    detector_max_side: int | None,
    max_frames: int,
    max_expected: int,
    soft_max_expected: int,
) -> dict[str, Any]:
    detector = UltralyticsBatchedByteTracker(
        model_name=model_name,
        tracker_name=tracker_name,
        confidence=confidence,
        detector_max_side=detector_max_side,
        detector_iou=detector_iou,
        stream_count=1,
        frame_rate=60,
    )
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video}")
    records: list[FrameRecord] = []
    frame_index = -1
    try:
        while len(records) < max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            frame_index += 1
            result = detector.track_frames([frame], stream_indices=[0])[0]
            boxes = [track.bbox for track in result.person_tracks]
            confs = [track.confidence for track in result.person_tracks]
            records.append(
                FrameRecord(
                    frame_index=frame_index,
                    person_count=len(boxes),
                    max_nested_iou=_max_pair_iou(boxes),
                    min_confidence=min(confs) if confs else None,
                    max_confidence=max(confs) if confs else None,
                )
            )
    finally:
        capture.release()
    return _summarize(records, max_expected, soft_max_expected)


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe low-light person duplicate detections on a local clip.")
    parser.add_argument("--config", type=Path, default=ROOT_DIR / "config.json")
    parser.add_argument("--video", type=Path, default=ROOT_DIR / "Liveness test" / "ardu cam low light.mkv")
    parser.add_argument("--model", default=None)
    parser.add_argument("--tracker", default=None)
    parser.add_argument("--conf", default="0.30,0.35,0.40,0.45,0.50")
    parser.add_argument("--iou", default="0.70,0.55")
    parser.add_argument("--nms", default="auto", help="Comma list of auto,forced")
    parser.add_argument("--max-frames", type=int, default=240)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--max-expected", type=int, default=2)
    parser.add_argument("--soft-max-expected", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--sample-limit", type=int, default=3)
    parser.add_argument("--skip-track", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT_DIR / "output" / "low_light_person_duplicate_probe")
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Ultralytics is not installed. Run: pip install -e .[prototype]") from exc

    config = _load_config(args.config)
    model_name = args.model or str(config.get("model", {}).get("yolo_model") or "yolo26s.pt")
    tracker_name = args.tracker or str(config.get("model", {}).get("tracker") or "bytetrack.yaml")
    detector_max_side = config.get("model", {}).get("detector_max_side")
    detector_max_side = int(detector_max_side) if detector_max_side is not None else None
    confidences = _parse_csv_floats(args.conf)
    detector_ious = _parse_csv_floats(args.iou)
    nms_modes = _parse_csv_strings(args.nms)
    batch_size = max(1, int(args.batch_size))

    output_dir = args.output
    sample_dir = output_dir / "samples"
    if output_dir.exists():
        shutil.rmtree(output_dir)
    sample_dir.mkdir(parents=True, exist_ok=True)

    frames = _collect_frames(args.video, max_frames=args.max_frames, stride=max(1, args.stride))
    model = YOLO(model_name)

    cases: list[dict[str, Any]] = []
    for confidence in confidences:
        for detector_iou in detector_ious:
            for nms_mode in nms_modes:
                force_nms = nms_mode == "forced"
                print(f"predict conf={confidence:.2f} iou={detector_iou:.2f} nms={nms_mode}")
                summary, _records = _run_predict_case(
                    model=model,
                    frames=frames,
                    confidence=confidence,
                    detector_iou=detector_iou,
                    detector_max_side=detector_max_side,
                    force_nms=force_nms,
                    max_expected=args.max_expected,
                    soft_max_expected=args.soft_max_expected,
                    batch_size=batch_size,
                    sample_dir=sample_dir,
                    sample_limit=args.sample_limit,
                )
                cases.append(
                    {
                        "mode": "predict",
                        "confidence": confidence,
                        "detector_iou": detector_iou,
                        "force_nms": force_nms,
                        **summary,
                    }
                )

    track_cases: list[dict[str, Any]] = []
    if not args.skip_track:
        for confidence in confidences:
            for detector_iou in detector_ious:
                print(f"batched-track conf={confidence:.2f} iou={detector_iou:.2f}")
                track_cases.append(
                    {
                        "mode": "batched_track",
                        "confidence": confidence,
                        "detector_iou": detector_iou,
                        **_run_batched_track_case(
                            video=args.video,
                            model_name=model_name,
                            tracker_name=tracker_name,
                            confidence=confidence,
                            detector_iou=detector_iou,
                            detector_max_side=detector_max_side,
                            max_frames=args.max_frames,
                            max_expected=args.max_expected,
                            soft_max_expected=args.soft_max_expected,
                        ),
                    }
                )

    payload = {
        "video": str(args.video),
        "model": model_name,
        "tracker": tracker_name,
        "detector_max_side": detector_max_side,
        "max_expected_persons": args.max_expected,
        "soft_max_expected_persons": args.soft_max_expected,
        "batch_size": batch_size,
        "sample_dir": str(sample_dir),
        "predict_cases": cases,
        "batched_track_cases": track_cases,
    }
    (output_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\nTop predict cases by fewest over-limit frames:")
    for row in sorted(cases, key=lambda item: (item["over_expected_frames"], item["average_person_count"]))[:8]:
        print(
            f"conf={row['confidence']:.2f} iou={row['detector_iou']:.2f} "
            f"nms={row['force_nms']} over={row['over_expected_frames']}/{row['frames']} "
            f"over3={row['over_soft_expected_frames']} under1={row['under_one_person_frames']} "
            f"avg={row['average_person_count']:.2f} max={row['max_person_count']}"
        )
    print("\nTop batched-track cases by fewest over-limit frames:")
    for row in sorted(track_cases, key=lambda item: (item["over_expected_frames"], item["average_person_count"]))[:8]:
        print(
            f"conf={row['confidence']:.2f} iou={row['detector_iou']:.2f} "
            f"over={row['over_expected_frames']}/{row['frames']} avg={row['average_person_count']:.2f} "
            f"max={row['max_person_count']}"
        )
    print(f"\nSaved summary to {output_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
