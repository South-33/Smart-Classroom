"""Compare RTMPose CUDA and TensorRT-EP outputs on identical SmartCampus crops."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "pipeline" / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pipeline.evaluation.rtmlib_candidate_probe import _replace_session  # noqa: E402
from smartcampus.jetson_performance import JetsonPerformanceLease, is_jetson  # noqa: E402

FACE_INDICES = (0, 1, 2)


def _summary(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "max": None}
    ordered = sorted(values)
    return {
        "count": len(values),
        "mean": round(statistics.fmean(values), 6),
        "p50": round(ordered[round((len(ordered) - 1) * 0.50)], 6),
        "p95": round(ordered[round((len(ordered) - 1) * 0.95)], 6),
        "max": round(max(values), 6),
    }


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare RTMPose CUDA vs TensorRT-EP parity.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--rtmlib-root", type=Path, required=True)
    parser.add_argument("--detector-model", type=Path, required=True)
    parser.add_argument("--pose-model", type=Path, required=True)
    parser.add_argument("--pose-input", nargs=2, type=int, default=(192, 256))
    parser.add_argument("--det-score", type=float, default=0.18)
    parser.add_argument("--det-iou", type=float, default=0.78)
    parser.add_argument("--face-threshold", type=float, default=0.45)
    parser.add_argument("--warmup-frames", type=int, default=10)
    parser.add_argument("--max-frames", type=int, default=60)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--trt-builder-level", type=int, default=0)
    parser.add_argument("--trt-precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = _args()
    rtmlib_root = args.rtmlib_root.expanduser().resolve()
    sys.path.insert(0, str(rtmlib_root))
    from rtmlib import RTMPose
    from ultralytics import YOLO

    video = args.video.expanduser().resolve()
    detector_model = args.detector_model.expanduser().resolve()
    pose_model = args.pose_model.expanduser().resolve()
    detector = YOLO(str(detector_model), task="detect")

    pose_cuda = RTMPose(str(pose_model), model_input_size=tuple(args.pose_input), backend="onnxruntime", device="cuda")
    pose_trt = RTMPose(str(pose_model), model_input_size=tuple(args.pose_input), backend="onnxruntime", device="cuda")
    cuda_init_ms = _replace_session(pose_cuda, pose_model, provider="cuda", cache_dir=None, trt_builder_level=args.trt_builder_level)
    trt_init_ms = _replace_session(
        pose_trt,
        pose_model,
        provider="tensorrt",
        cache_dir=args.cache_dir.expanduser().resolve(),
        trt_builder_level=args.trt_builder_level,
        trt_precision=args.trt_precision,
    )

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"unable to open {video}")

    xy_errors: list[float] = []
    score_abs_errors: list[float] = []
    face_score_abs_errors: list[float] = []
    face_cuda_scores: list[float] = []
    face_trt_scores: list[float] = []
    cuda_pose_ms: list[float] = []
    trt_pose_ms: list[float] = []
    cuda_face_usable = 0
    trt_face_usable = 0
    instances = 0
    mismatched_instance_frames = 0
    sampled = 0
    timed = 0

    hold_name = "SMARTCAMPUS_JETSON_PERFORMANCE_HOLD"
    previous_hold = os.environ.get(hold_name)
    lease = JetsonPerformanceLease(enabled=True)
    acquired = False
    try:
        if is_jetson():
            os.environ[hold_name] = "1"
            acquired = lease.acquire()
            if not acquired:
                raise RuntimeError("unable to acquire Jetson performance lease")
            deadline = time.monotonic() + 5.0
            while not lease.boosted and time.monotonic() < deadline:
                time.sleep(0.05)
            if not lease.boosted:
                raise RuntimeError("Jetson performance lease did not reach boosted state")

        while timed < args.max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            sampled += 1
            result = detector.predict(frame, conf=args.det_score, iou=args.det_iou, classes=[0], max_det=50, imgsz=(384, 640), verbose=False)[0]
            boxes = result.boxes.xyxy.detach().cpu().numpy().astype(np.float32).reshape(-1, 4) if len(result.boxes) else np.empty((0, 4), dtype=np.float32)
            if sampled <= args.warmup_frames:
                if len(boxes):
                    pose_cuda(frame, bboxes=boxes.tolist())
                    pose_trt(frame, bboxes=boxes.tolist())
                continue
            timed += 1
            if not len(boxes):
                continue

            started = time.perf_counter()
            cuda_points, cuda_scores = pose_cuda(frame, bboxes=boxes.tolist())
            cuda_pose_ms.append((time.perf_counter() - started) * 1000.0)
            started = time.perf_counter()
            trt_points, trt_scores = pose_trt(frame, bboxes=boxes.tolist())
            trt_pose_ms.append((time.perf_counter() - started) * 1000.0)

            cuda_points = np.asarray(cuda_points, dtype=np.float32)
            trt_points = np.asarray(trt_points, dtype=np.float32)
            cuda_scores = np.asarray(cuda_scores, dtype=np.float32)
            trt_scores = np.asarray(trt_scores, dtype=np.float32)
            if cuda_points.shape != trt_points.shape or cuda_scores.shape != trt_scores.shape:
                mismatched_instance_frames += 1
                continue

            instances += int(cuda_points.shape[0])
            if cuda_points.size:
                xy_errors.extend(np.linalg.norm(cuda_points[..., :2] - trt_points[..., :2], axis=-1).reshape(-1).astype(float).tolist())
            if cuda_scores.size:
                score_abs_errors.extend(np.abs(cuda_scores - trt_scores).reshape(-1).astype(float).tolist())
                for row_cuda, row_trt in zip(cuda_scores, trt_scores, strict=True):
                    cuda_face = [float(row_cuda[index]) for index in FACE_INDICES]
                    trt_face = [float(row_trt[index]) for index in FACE_INDICES]
                    face_cuda_scores.extend(cuda_face)
                    face_trt_scores.extend(trt_face)
                    face_score_abs_errors.extend(abs(a - b) for a, b in zip(cuda_face, trt_face, strict=True))
                    cuda_face_usable += all(score >= args.face_threshold for score in cuda_face)
                    trt_face_usable += all(score >= args.face_threshold for score in trt_face)
    finally:
        capture.release()
        lease.release()
        if previous_hold is None:
            os.environ.pop(hold_name, None)
        else:
            os.environ[hold_name] = previous_hold

    result = {
        "schema_version": 1,
        "video": str(video),
        "detector_model": str(detector_model),
        "pose_model": str(pose_model),
        "pose_input": list(args.pose_input),
        "trt_precision": args.trt_precision,
        "timed_frames": timed,
        "instances": instances,
        "mismatched_instance_frames": mismatched_instance_frames,
        "session_initialization_ms": {"cuda": cuda_init_ms, "tensorrt": trt_init_ms},
        "latency_ms": {"cuda_pose": _summary(cuda_pose_ms), "tensorrt_pose": _summary(trt_pose_ms)},
        "parity": {
            "xy_error_px": _summary(xy_errors),
            "score_abs_error": _summary(score_abs_errors),
            "face_score_abs_error": _summary(face_score_abs_errors),
            "face_scores_cuda": _summary(face_cuda_scores),
            "face_scores_tensorrt": _summary(face_trt_scores),
            "xy_error_gt_1px_rate": None if not xy_errors else round(sum(v > 1.0 for v in xy_errors) / len(xy_errors), 6),
            "xy_error_gt_2px_rate": None if not xy_errors else round(sum(v > 2.0 for v in xy_errors) / len(xy_errors), 6),
            "xy_error_gt_5px_rate": None if not xy_errors else round(sum(v > 5.0 for v in xy_errors) / len(xy_errors), 6),
            "face_threshold": args.face_threshold,
            "cuda_face_usable_ratio": None if not instances else round(cuda_face_usable / instances, 6),
            "tensorrt_face_usable_ratio": None if not instances else round(trt_face_usable / instances, 6),
        },
        "performance_profile": {"requested": True, "acquired": acquired},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
