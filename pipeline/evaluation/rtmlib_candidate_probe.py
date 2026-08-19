"""Stage-1 viability probe for RTMO and RTMPose ONNX candidates.

This script is intentionally *not* a production inference implementation.  It
uses rtmlib's reference preprocessing/postprocessing to answer a narrower
question before integration work: does a candidate load with the Jetson's
accelerated ONNX Runtime providers, produce sane poses on SmartCampus footage,
and fit the rough latency budget?

Survivors must still be integrated through the canonical SmartCampus detector /
tracker path and re-run with ``replay.py`` before they can be production
candidates.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "pipeline" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from smartcampus.runtime_env import configure_inference_process_environment

configure_inference_process_environment()

import cv2
import numpy as np

from smartcampus.jetson_performance import JetsonPerformanceLease, is_jetson
from smartcampus.system_resources import jetson_clock_snapshot, jetson_thermal_snapshot


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Probe RTMO/RTMPose candidates on recorded footage.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--rtmlib-root", type=Path, required=True)
    parser.add_argument("--kind", choices=("rtmo", "topdown"), required=True)
    parser.add_argument("--pose-model", type=Path, required=True)
    parser.add_argument("--detector-model", type=Path)
    parser.add_argument(
        "--detector-backend",
        choices=("yolox", "ultralytics"),
        default="yolox",
        help=(
            "Top-down detector implementation. 'ultralytics' accepts the native "
            "SmartCampus YOLO detect .pt/.engine path and is the preferred fair "
            "screen for YOLO26n Detect -> RTMPose."
        ),
    )
    parser.add_argument("--pose-input", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"), required=True)
    parser.add_argument("--detector-input", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"), default=(416, 416))
    parser.add_argument("--provider", choices=("tensorrt", "cuda"), default="tensorrt")
    parser.add_argument(
        "--trt-precision",
        choices=("fp16", "fp32"),
        default="fp16",
        help="TensorRT EP precision. RTMPose FP16 must pass parity before quality results are trusted.",
    )
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument(
        "--trt-builder-level",
        type=int,
        choices=range(0, 6),
        default=0,
        help=(
            "TensorRT builder optimization level for stage-1 screening. Level 0 "
            "keeps candidate builds practical; finalists must be rebuilt at level 3."
        ),
    )
    parser.add_argument("--sample-fps", type=float, default=30.0)
    parser.add_argument("--warmup-frames", type=int, default=20)
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--det-score", type=float, default=0.15)
    parser.add_argument("--det-iou", type=float, default=0.78)
    parser.add_argument("--rtmo-score", type=float, default=0.15)
    parser.add_argument("--face-keypoint-score", type=float, default=0.45)
    parser.add_argument(
        "--performance-lease",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Hold the same reversible 816 MHz Jetson inference profile used by production replay.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.kind == "topdown" and args.detector_model is None:
        parser.error("--detector-model is required for --kind topdown")
    if args.sample_fps <= 0 or args.max_frames <= 0 or args.warmup_frames < 0:
        parser.error("sample/max/warmup values are invalid")
    return args


def _summary(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "max": None}
    ordered = sorted(values)

    def percentile(fraction: float) -> float:
        return float(ordered[round((len(ordered) - 1) * fraction)])

    return {
        "count": len(values),
        "mean": round(statistics.fmean(values), 3),
        "p50": round(percentile(0.50), 3),
        "p95": round(percentile(0.95), 3),
        "max": round(max(values), 3),
    }


def _ort_session(
    model: Path,
    *,
    provider: str,
    cache_dir: Path | None,
    trt_builder_level: int,
    trt_precision: str = "fp16",
):
    import onnxruntime as ort

    if provider == "cuda":
        providers: list[Any] = [("CUDAExecutionProvider", {"device_id": 0})]
    else:
        if "TensorrtExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("TensorRTExecutionProvider is unavailable in this ONNX Runtime build")
        cache = cache_dir or (ROOT / "output" / "human_stack" / "ort_trt_cache")
        cache.mkdir(parents=True, exist_ok=True)
        trt_options: dict[str, object] = {
            "device_id": 0,
            "trt_fp16_enable": trt_precision == "fp16",
            "trt_max_workspace_size": 2 * 1024**3,
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": str(cache.resolve()),
            "trt_timing_cache_enable": True,
            "trt_timing_cache_path": str(cache.resolve()),
            "trt_builder_optimization_level": int(trt_builder_level),
        }
        # The deployed Jetson currently uses TensorRT 10.3. ORT documents a
        # 10.0-10.5 performance issue when data-dependent-shape ops run inside
        # TRT. Keep the neural subgraphs on TRT while allowing CUDA/CPU fallback
        # for those post-processing ops. This preserves the model output contract.
        try:
            import tensorrt as trt

            version = tuple(int(part) for part in trt.__version__.split(".")[:2])
        except (ImportError, ValueError):
            version = ()
        if version and (10, 0) <= version < (10, 7):
            trt_options["trt_op_types_to_exclude"] = "NonMaxSuppression,NonZero,RoiAlign"
        providers = [
            ("TensorrtExecutionProvider", trt_options),
            ("CUDAExecutionProvider", {"device_id": 0}),
        ]
    started = time.perf_counter()
    session = ort.InferenceSession(str(model.resolve()), providers=providers)
    return session, (time.perf_counter() - started) * 1000.0


def _replace_session(
    tool: object,
    model: Path,
    *,
    provider: str,
    cache_dir: Path | None,
    trt_builder_level: int,
    trt_precision: str = "fp16",
) -> float:
    session, init_ms = _ort_session(
        model,
        provider=provider,
        cache_dir=cache_dir,
        trt_builder_level=trt_builder_level,
        trt_precision=trt_precision,
    )
    setattr(tool, "session", session)
    setattr(tool, "backend", "onnxruntime")
    return init_ms


def _load_models(args: argparse.Namespace):
    rtmlib_root = args.rtmlib_root.expanduser().resolve()
    if not (rtmlib_root / "rtmlib").is_dir():
        raise FileNotFoundError(f"invalid rtmlib root: {rtmlib_root}")
    sys.path.insert(0, str(rtmlib_root))
    from rtmlib import RTMO, RTMPose, YOLOX

    pose_model = args.pose_model.expanduser().resolve()
    if not pose_model.is_file():
        raise FileNotFoundError(pose_model)
    cache_root = None if args.cache_dir is None else args.cache_dir.expanduser().resolve()

    # Construct once with CUDA so rtmlib owns the exact reference pre/post
    # processing, then replace only its ORT session with the requested EP.
    # Session-build time is reported separately and excluded from frame latency.
    if args.kind == "rtmo":
        pose = RTMO(
            str(pose_model),
            model_input_size=tuple(args.pose_input),
            score_thr=args.rtmo_score,
            backend="onnxruntime",
            device="cuda",
        )
        init_ms = {
            "pose_requested_provider_session": _replace_session(
                pose,
                pose_model,
                provider=args.provider,
                cache_dir=cache_root,
                trt_builder_level=args.trt_builder_level,
                trt_precision=args.trt_precision,
            )
        }
        return None, pose, init_ms

    detector_model = args.detector_model.expanduser().resolve()
    if not detector_model.is_file():
        raise FileNotFoundError(detector_model)
    if args.detector_backend == "ultralytics":
        from ultralytics import YOLO

        detector = YOLO(str(detector_model), task="detect")
    else:
        detector = YOLOX(
            str(detector_model),
            model_input_size=tuple(args.detector_input),
            score_thr=args.det_score,
            backend="onnxruntime",
            device="cuda",
        )
    pose = RTMPose(
        str(pose_model),
        model_input_size=tuple(args.pose_input),
        backend="onnxruntime",
        device="cuda",
    )
    init_ms = {
        "pose_requested_provider_session": _replace_session(
            pose,
            pose_model,
            provider=args.provider,
            cache_dir=cache_root,
            trt_builder_level=args.trt_builder_level,
            trt_precision=args.trt_precision,
        ),
    }
    if args.detector_backend == "yolox":
        init_ms["detector_requested_provider_session"] = _replace_session(
            detector,
            detector_model,
            provider=args.provider,
            cache_dir=cache_root,
            trt_builder_level=args.trt_builder_level,
            trt_precision=args.trt_precision,
        )
    return detector, pose, init_ms


def _pose_instances(keypoints: object, scores: object, minimum_score: float) -> list[tuple[np.ndarray, np.ndarray]]:
    keypoints_array = np.asarray(keypoints)
    scores_array = np.asarray(scores)
    if keypoints_array.ndim != 3 or scores_array.ndim != 2:
        return []
    instances: list[tuple[np.ndarray, np.ndarray]] = []
    for points, point_scores in zip(keypoints_array, scores_array, strict=True):
        if point_scores.size and float(np.max(point_scores)) >= minimum_score:
            instances.append((points, point_scores))
    return instances


def _face_usable(point_scores: np.ndarray, threshold: float) -> bool:
    return point_scores.size >= 3 and all(float(point_scores[index]) >= threshold for index in (0, 1, 2))


def run(args: argparse.Namespace) -> dict[str, object]:
    detector, pose, session_init_ms = _load_models(args)
    capture = cv2.VideoCapture(str(args.video.expanduser().resolve()))
    if not capture.isOpened():
        raise RuntimeError(f"unable to open {args.video}")
    native_fps = float(capture.get(cv2.CAP_PROP_FPS) or args.sample_fps)
    sample_every = max(1, round(native_fps / args.sample_fps))

    source_index = -1
    sampled = 0
    timed = 0
    active_frames = 0
    detector_active_frames = 0
    detector_instances = 0
    pose_instances = 0
    face_usable = 0
    detector_ms: list[float] = []
    pose_ms: list[float] = []
    total_ms: list[float] = []
    people_per_frame: list[float] = []
    detector_people_per_frame: list[float] = []
    detector_box_heights: list[float] = []
    try:
        while timed < args.max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            source_index += 1
            if source_index % sample_every:
                continue
            sampled += 1
            total_started = time.perf_counter()
            det_elapsed = 0.0
            frame_detection_count = 0
            frame_box_heights: list[float] = []
            if detector is None:
                pose_started = time.perf_counter()
                keypoints, scores = pose(frame, score_thr=args.rtmo_score)
                pose_elapsed = (time.perf_counter() - pose_started) * 1000.0
                instances = _pose_instances(keypoints, scores, args.rtmo_score)
            else:
                det_started = time.perf_counter()
                if args.detector_backend == "ultralytics":
                    detector_result = detector.predict(
                        frame,
                        imgsz=tuple(args.detector_input),
                        conf=args.det_score,
                        iou=args.det_iou,
                        classes=[0],
                        max_det=50,
                        verbose=False,
                    )[0]
                    bboxes = (
                        detector_result.boxes.xyxy.detach().cpu().numpy()
                        if len(detector_result.boxes)
                        else np.empty((0, 4), dtype=np.float32)
                    )
                else:
                    bboxes = detector(frame)
                det_elapsed = (time.perf_counter() - det_started) * 1000.0
                bboxes = np.asarray(bboxes).reshape(-1, 4) if np.asarray(bboxes).size else np.empty((0, 4))
                frame_detection_count = len(bboxes)
                frame_box_heights = [max(0.0, float(box[3] - box[1])) for box in bboxes]
                # rtmlib's RTMPose receives the *original* decoded 1920x1080
                # frame plus original-frame boxes and performs the crop/affine
                # transform itself.  It never crops from the detector's 416/640
                # resized tensor.
                pose_started = time.perf_counter()
                if len(bboxes):
                    keypoints, scores = pose(frame, bboxes=bboxes.tolist())
                    instances = _pose_instances(keypoints, scores, 0.0)
                else:
                    instances = []
                pose_elapsed = (time.perf_counter() - pose_started) * 1000.0
            elapsed = (time.perf_counter() - total_started) * 1000.0

            if sampled <= args.warmup_frames:
                continue
            timed += 1
            detector_ms.append(det_elapsed)
            pose_ms.append(pose_elapsed)
            total_ms.append(elapsed)
            people_per_frame.append(float(len(instances)))
            if detector is not None:
                detector_people_per_frame.append(float(frame_detection_count))
                detector_instances += frame_detection_count
                detector_box_heights.extend(frame_box_heights)
                if frame_detection_count:
                    detector_active_frames += 1
            if instances:
                active_frames += 1
            pose_instances += len(instances)
            face_usable += sum(
                _face_usable(point_scores, args.face_keypoint_score)
                for _points, point_scores in instances
            )
    finally:
        capture.release()

    return {
        "schema_version": 1,
        "benchmark": "rtmlib_candidate_viability_probe",
        "kind": args.kind,
        "provider": args.provider,
        "trt_builder_optimization_level": (
            args.trt_builder_level if args.provider == "tensorrt" else None
        ),
        "trt_precision": args.trt_precision if args.provider == "tensorrt" else None,
        "video": str(args.video.expanduser().resolve()),
        "native_fps": native_fps,
        "sample_fps": args.sample_fps,
        "warmup_frames": min(sampled, args.warmup_frames),
        "timed_frames": timed,
        "models": {
            "detector": None if args.detector_model is None else str(args.detector_model.expanduser().resolve()),
            "pose": str(args.pose_model.expanduser().resolve()),
            "detector_input": list(args.detector_input) if detector is not None else None,
            "detector_backend": args.detector_backend if detector is not None else None,
            "pose_input": list(args.pose_input),
        },
        "session_initialization_ms": session_init_ms,
        "latency_ms": {
            "detector": _summary(detector_ms),
            "pose": _summary(pose_ms),
            "total": _summary(total_ms),
        },
        "observations": {
            "active_frame_ratio": None if not timed else round(active_frames / timed, 6),
            "detector_active_frame_ratio": (
                None if detector is None or not timed else round(detector_active_frames / timed, 6)
            ),
            "detector_instances": detector_instances if detector is not None else None,
            "detector_people_per_frame": (
                _summary(detector_people_per_frame) if detector is not None else None
            ),
            "pose_instances": pose_instances,
            "people_per_frame": _summary(people_per_frame),
            "eyes_nose_usable": face_usable,
            "eyes_nose_usable_ratio": (
                None if not pose_instances else round(face_usable / pose_instances, 6)
            ),
            "detector_box_height_px": _summary(detector_box_heights),
            "ground_truth": False,
        },
        "runtime": {
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "onnxruntime": __import__("onnxruntime").__version__,
        },
        "limitations": [
            "This is a stage-1 single-stream viability probe, not the dual-stream production benchmark.",
            "Observation ratios are not recall because the SmartCampus clip has no independent per-frame pose ground truth.",
            "Only survivors should be integrated with the canonical SmartCampus tracker and replay harness.",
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
                raise RuntimeError("unable to acquire the production Jetson performance lease")
            deadline = time.monotonic() + 5.0
            while not lease.boosted and time.monotonic() < deadline:
                time.sleep(0.05)
            if not lease.boosted:
                raise RuntimeError("Jetson performance lease did not reach the boosted state")
        clocks_before = jetson_clock_snapshot()
        thermals_before = jetson_thermal_snapshot()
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
