"""Stage-1 single-stream probe for Ultralytics YOLO detect/pose candidates.

This is a fast screening tool, not the final dual-camera production benchmark.
It records detector/pose presence and latency on targeted SmartCampus clips so
one-stage candidates can be compared fairly with top-down viability probes.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "pipeline" / "src"
for path in (ROOT, SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from smartcampus.runtime_env import configure_inference_process_environment
configure_inference_process_environment()

import cv2
import numpy as np

from pipeline.evaluation.human_stack_metrics import person_height_bucket, production_pose_face_gate
from smartcampus.backends.ultralytics_tracker import detector_imgsz_for_shape
from smartcampus.jetson_performance import JetsonPerformanceLease, is_jetson
from smartcampus.system_resources import jetson_clock_snapshot, jetson_thermal_snapshot


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Probe one Ultralytics detect/pose model on a SmartCampus clip.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--task", choices=("detect", "pose"), required=True)
    parser.add_argument("--detector-max-side", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.18)
    parser.add_argument("--iou", type=float, default=0.78)
    parser.add_argument("--face-keypoint-score", type=float, default=0.45)
    parser.add_argument("--face-min-size", type=float, default=50.0)
    parser.add_argument("--pose-min-eye-span-ratio", type=float, default=0.025)
    parser.add_argument("--pose-max-nose-offset-ratio", type=float, default=0.58)
    parser.add_argument("--sample-fps", type=float, default=30.0)
    parser.add_argument("--start-seconds", type=float, default=0.0)
    parser.add_argument("--warmup-frames", type=int, default=20)
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument(
        "--performance-lease",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _summary(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "max": None}
    ordered = sorted(values)
    return {
        "count": len(values),
        "mean": round(statistics.fmean(values), 3),
        "p50": round(ordered[round((len(ordered) - 1) * 0.50)], 3),
        "p95": round(ordered[round((len(ordered) - 1) * 0.95)], 3),
        "max": round(max(values), 3),
    }


def _face_usable(scores: np.ndarray, threshold: float) -> bool:
    return scores.size >= 3 and all(float(scores[index]) >= threshold for index in (0, 1, 2))


def run(args: argparse.Namespace) -> dict[str, object]:
    from ultralytics import YOLO

    model_path = args.model.expanduser().resolve()
    video_path = args.video.expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    if not video_path.is_file():
        raise FileNotFoundError(video_path)
    model = YOLO(str(model_path), task=args.task)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"unable to open {video_path}")
    native_fps = float(capture.get(cv2.CAP_PROP_FPS) or args.sample_fps)
    sample_every = max(1, round(native_fps / args.sample_fps))
    start_frame = max(0, round(float(args.start_seconds) * native_fps))
    if start_frame:
        capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    source_index = start_frame - 1
    sampled = 0
    timed = 0
    active_frames = 0
    detection_instances = 0
    pose_instances = 0
    face_usable = 0
    production_face_usable = 0
    production_face_reasons: Counter[str] = Counter()
    by_height_pose: Counter[str] = Counter()
    by_height_face: Counter[str] = Counter()
    by_height_production_face: Counter[str] = Counter()
    total_ms: list[float] = []
    inference_ms: list[float] = []
    preprocess_ms: list[float] = []
    postprocess_ms: list[float] = []
    people_per_frame: list[float] = []
    box_heights: list[float] = []
    try:
        while timed < args.max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            source_index += 1
            if source_index % sample_every:
                continue
            sampled += 1
            imgsz = detector_imgsz_for_shape(frame.shape, args.detector_max_side)
            started = time.perf_counter()
            result = model.predict(
                frame,
                imgsz=imgsz,
                conf=args.conf,
                iou=args.iou,
                classes=[0],
                max_det=50,
                verbose=False,
            )[0]
            elapsed = (time.perf_counter() - started) * 1000.0
            if sampled <= args.warmup_frames:
                continue
            timed += 1
            count = len(result.boxes)
            detection_instances += count
            people_per_frame.append(float(count))
            xyxy = np.empty((0, 4), dtype=np.float32)
            if count:
                active_frames += 1
                xyxy = result.boxes.xyxy.detach().cpu().numpy()
                box_heights.extend(max(0.0, float(box[3] - box[1])) for box in xyxy)
            if args.task == "pose" and getattr(result, "keypoints", None) is not None:
                data = result.keypoints.data.detach().cpu().numpy()
                pose_instances += len(data)
                for index, points in enumerate(data):
                    if index >= len(xyxy) or points.ndim != 2 or points.shape[1] < 3:
                        continue
                    box = xyxy[index]
                    height_bucket = person_height_bucket(max(0.0, float(box[3] - box[1])))
                    by_height_pose[height_bucket] += 1
                    keypoints = [[float(point[0]), float(point[1]), float(point[2])] for point in points]
                    if _face_usable(points[:, 2], args.face_keypoint_score):
                        face_usable += 1
                        by_height_face[height_bucket] += 1
                    production_ok, production_reason = production_pose_face_gate(
                        keypoints,
                        [float(value) for value in box],
                        min_confidence=args.face_keypoint_score,
                        min_eye_span_ratio=args.pose_min_eye_span_ratio,
                        max_nose_offset_ratio=args.pose_max_nose_offset_ratio,
                        min_face_size=args.face_min_size,
                    )
                    if production_ok:
                        production_face_usable += 1
                        by_height_production_face[height_bucket] += 1
                    elif production_reason is not None:
                        production_face_reasons[production_reason] += 1
            total_ms.append(elapsed)
            speed = result.speed if isinstance(result.speed, dict) else {}
            preprocess_ms.append(float(speed.get("preprocess", 0.0)))
            inference_ms.append(float(speed.get("inference", 0.0)))
            postprocess_ms.append(float(speed.get("postprocess", 0.0)))
    finally:
        capture.release()
    return {
        "schema_version": 1,
        "benchmark": "ultralytics_candidate_viability_probe",
        "video": str(video_path),
        "native_fps": native_fps,
        "sample_fps": args.sample_fps,
        "start_seconds": args.start_seconds,
        "warmup_frames": min(sampled, args.warmup_frames),
        "timed_frames": timed,
        "models": {
            "model": str(model_path),
            "task": args.task,
            "detector_max_side": args.detector_max_side,
        },
        "thresholds": {"confidence": args.conf, "iou": args.iou, "face_keypoint": args.face_keypoint_score},
        "latency_ms": {
            "total": _summary(total_ms),
            "preprocess": _summary(preprocess_ms),
            "inference": _summary(inference_ms),
            "postprocess": _summary(postprocess_ms),
        },
        "observations": {
            "active_frame_ratio": None if not timed else round(active_frames / timed, 6),
            "detection_instances": detection_instances,
            "people_per_frame": _summary(people_per_frame),
            "box_height_px": _summary(box_heights),
            "pose_instances": pose_instances if args.task == "pose" else None,
            "eyes_nose_usable": face_usable if args.task == "pose" else None,
            "eyes_nose_usable_ratio": (
                None if args.task != "pose" or not pose_instances else round(face_usable / pose_instances, 6)
            ),
            "production_face_gate_usable": production_face_usable if args.task == "pose" else None,
            "production_face_gate_usable_ratio": (
                None if args.task != "pose" or not pose_instances else round(production_face_usable / pose_instances, 6)
            ),
            "production_face_gate_rejections": (
                dict(sorted(production_face_reasons.items())) if args.task == "pose" else None
            ),
            "by_person_height_px": (
                {
                    label: {
                        "pose_instances": by_height_pose[label],
                        "eyes_nose_usable": by_height_face[label],
                        "eyes_nose_usable_ratio": None if not by_height_pose[label] else round(by_height_face[label] / by_height_pose[label], 6),
                        "production_face_gate_usable": by_height_production_face[label],
                        "production_face_gate_usable_ratio": None if not by_height_pose[label] else round(by_height_production_face[label] / by_height_pose[label], 6),
                    }
                    for label in (">400", "250-400", "150-250", "100-150", "75-100", "50-75", "30-50", "<30")
                }
                if args.task == "pose" else None
            ),
            "ground_truth": False,
        },
        "limitations": [
            "Stage-1 single-stream screen only; finalists require dual-stream canonical replay.",
            "Presence ratios are only recall proxies on clips whose subject-presence interval is known.",
        ],
    }


def main() -> int:
    args = _arguments()
    hold_name = "SMARTCAMPUS_JETSON_PERFORMANCE_HOLD"
    previous_hold = os.environ.get(hold_name)
    lease = JetsonPerformanceLease(enabled=bool(args.performance_lease))
    acquired = False
    try:
        if args.performance_lease and is_jetson():
            os.environ[hold_name] = "1"
            acquired = lease.acquire()
            if not acquired:
                raise RuntimeError("unable to acquire Jetson performance lease")
            deadline = time.monotonic() + 5.0
            while not lease.boosted and time.monotonic() < deadline:
                time.sleep(0.05)
            if not lease.boosted:
                raise RuntimeError("Jetson performance lease did not reach boosted state")
        thermals_before = jetson_thermal_snapshot()
        clocks_before = jetson_clock_snapshot()
        result = run(args)
        result["performance_profile"] = {
            "requested": bool(args.performance_lease),
            "acquired": bool(acquired),
            "boosted": bool(lease.boosted),
            "clocks_before": clocks_before,
            "clocks_after": jetson_clock_snapshot(),
            "thermals_before": thermals_before,
            "thermals_after": jetson_thermal_snapshot(),
        }
    finally:
        lease.release()
        if previous_hold is None:
            os.environ.pop(hold_name, None)
        else:
            os.environ[hold_name] = previous_hold
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
