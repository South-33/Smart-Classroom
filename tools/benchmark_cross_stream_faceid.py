from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any

import cv2
import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcampus.backends.adaface_embedder import AdaFaceEmbedder  # noqa: E402
from smartcampus.backends.ultralytics_batched import UltralyticsBatchedByteTracker  # noqa: E402
from smartcampus.config import load_config  # noqa: E402
from smartcampus.liveness import AntiSpoofModel  # noqa: E402
from smartcampus.utils import clamp_box  # noqa: E402


DEFAULT_RESULTS_PATH = ROOT_DIR / "output" / "cross_stream_faceid_benchmark.json"
DEFAULT_VIDEO_A = ROOT_DIR / "Liveness test" / "phone_indoor_fullbody_walk.MOV"
DEFAULT_VIDEO_B = ROOT_DIR / "Liveness test" / "2026-04-25 07-37-24.mkv"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _synchronize_cuda() -> None:
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _summary(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean_ms": None, "median_ms": None, "p95_ms": None, "min_ms": None, "max_ms": None}
    ordered = sorted(values)
    p95_index = min(len(ordered) - 1, int(round((len(ordered) - 1) * 0.95)))
    return {
        "mean_ms": round(float(statistics.fmean(values)), 3),
        "median_ms": round(float(statistics.median(values)), 3),
        "p95_ms": round(float(ordered[p95_index]), 3),
        "min_ms": round(float(ordered[0]), 3),
        "max_ms": round(float(ordered[-1]), 3),
    }


def _open_video(video_path: Path) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    return capture


def _load_frame_pairs(video_a: Path, video_b: Path, warmup_pairs: int, max_pairs: int) -> list[tuple[np.ndarray, np.ndarray]]:
    capture_a = _open_video(video_a)
    capture_b = _open_video(video_b)
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    seen = 0
    try:
        while len(pairs) < max_pairs:
            ok_a, frame_a = capture_a.read()
            ok_b, frame_b = capture_b.read()
            if not ok_a or not ok_b or frame_a is None or frame_b is None:
                break
            seen += 1
            if seen <= warmup_pairs:
                continue
            pairs.append((frame_a, frame_b))
    finally:
        capture_a.release()
        capture_b.release()
    if not pairs:
        raise RuntimeError("No paired frames were loaded")
    return pairs


def _track_crop(frame: np.ndarray, bbox: tuple[int, int, int, int]) -> tuple[np.ndarray, tuple[int, int]]:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = clamp_box(bbox, width, height)
    return frame[y1:y2, x1:x2], (x1, y1)


def _detect_live_candidates(
    *,
    embedder: AdaFaceEmbedder,
    pad_model: AntiSpoofModel,
    frames: list[np.ndarray],
    batch_results: list[Any],
    live_threshold: float,
) -> tuple[list[list[dict[str, Any]]], dict[str, int]]:
    per_stream: list[list[dict[str, Any]]] = [[] for _ in frames]
    counts = {
        "tracks": 0,
        "face_detections": 0,
        "pad_runs": 0,
        "live_candidates": 0,
    }
    for stream_index, (frame, result) in enumerate(zip(frames, batch_results, strict=True)):
        for track in result.person_tracks:
            counts["tracks"] += 1
            crop, (offset_x, offset_y) = _track_crop(frame, track.bbox)
            if crop.size == 0:
                continue
            det, _rejection = embedder.detect_best(crop)
            if det is None:
                continue
            counts["face_detections"] += 1
            pad_bbox = (
                det.pad_bbox[0] + offset_x,
                det.pad_bbox[1] + offset_y,
                det.pad_bbox[2] + offset_x,
                det.pad_bbox[3] + offset_y,
            )
            counts["pad_runs"] += 1
            score = pad_model.score(frame, pad_bbox, track_id=int(track.track_id))
            if score is None or score < live_threshold:
                continue
            counts["live_candidates"] += 1
            per_stream[stream_index].append(
                {
                    "aligned": np.array(det.aligned, copy=True),
                    "stream_index": stream_index,
                    "track_id": int(track.track_id),
                }
            )
    return per_stream, counts


def _bench_faceid_modes(
    *,
    embedder: AdaFaceEmbedder,
    detector: UltralyticsBatchedByteTracker,
    pad_model: AntiSpoofModel,
    frame_pairs: list[tuple[np.ndarray, np.ndarray]],
    live_threshold: float,
) -> dict[str, Any]:
    detect_ms: list[float] = []
    preface_ms: list[float] = []
    split_faceid_ms: list[float] = []
    shared_faceid_ms: list[float] = []
    split_total_ms: list[float] = []
    shared_total_ms: list[float] = []
    count_totals = {"tracks": 0, "face_detections": 0, "pad_runs": 0, "live_candidates": 0}
    shared_batch_sizes: list[int] = []
    split_batch_sizes: list[int] = []

    for pair_index, (frame_a, frame_b) in enumerate(frame_pairs):
        frames = [frame_a, frame_b]
        _synchronize_cuda()
        detect_started = time.perf_counter()
        batch_results = detector.track_frames(frames, stream_indices=[0, 1])
        _synchronize_cuda()
        detect_elapsed = (time.perf_counter() - detect_started) * 1000.0

        preface_started = time.perf_counter()
        per_stream, counts = _detect_live_candidates(
            embedder=embedder,
            pad_model=pad_model,
            frames=frames,
            batch_results=batch_results,
            live_threshold=live_threshold,
        )
        preface_elapsed = (time.perf_counter() - preface_started) * 1000.0
        for key in count_totals:
            count_totals[key] += counts[key]

        _synchronize_cuda()
        split_started = time.perf_counter()
        for candidates in per_stream:
            if not candidates:
                continue
            split_batch_sizes.append(len(candidates))
            embedder._encode_batch([candidate["aligned"] for candidate in candidates])
        _synchronize_cuda()
        split_elapsed = (time.perf_counter() - split_started) * 1000.0

        shared_candidates = [candidate for candidates in per_stream for candidate in candidates]
        _synchronize_cuda()
        shared_started = time.perf_counter()
        if shared_candidates:
            shared_batch_sizes.append(len(shared_candidates))
            embedder._encode_batch([candidate["aligned"] for candidate in shared_candidates])
        _synchronize_cuda()
        shared_elapsed = (time.perf_counter() - shared_started) * 1000.0

        detect_ms.append(detect_elapsed)
        preface_ms.append(preface_elapsed)
        split_faceid_ms.append(split_elapsed)
        shared_faceid_ms.append(shared_elapsed)
        split_total_ms.append(detect_elapsed + preface_elapsed + split_elapsed)
        shared_total_ms.append(detect_elapsed + preface_elapsed + shared_elapsed)

    return {
        "pairs": len(frame_pairs),
        "counts": count_totals,
        "average_tracks_per_pair": round(count_totals["tracks"] / max(1, len(frame_pairs)), 3),
        "average_live_candidates_per_pair": round(count_totals["live_candidates"] / max(1, len(frame_pairs)), 3),
        "detect_ms": _summary(detect_ms),
        "preface_scrfd_pad_ms": _summary(preface_ms),
        "split_stream_faceid_ms": _summary(split_faceid_ms),
        "shared_cross_stream_faceid_ms": _summary(shared_faceid_ms),
        "split_total_ms": _summary(split_total_ms),
        "shared_total_ms": _summary(shared_total_ms),
        "split_faceid_batch_sizes": {
            "count": len(split_batch_sizes),
            "mean": round(float(statistics.fmean(split_batch_sizes)), 3) if split_batch_sizes else 0.0,
            "max": max(split_batch_sizes) if split_batch_sizes else 0,
        },
        "shared_faceid_batch_sizes": {
            "count": len(shared_batch_sizes),
            "mean": round(float(statistics.fmean(shared_batch_sizes)), 3) if shared_batch_sizes else 0.0,
            "max": max(shared_batch_sizes) if shared_batch_sizes else 0,
        },
    }


def _load_aligned_face_crops(embedder: AdaFaceEmbedder, image_dir: Path) -> list[np.ndarray]:
    crops: list[np.ndarray] = []
    for image_path in sorted(path for path in image_dir.glob("*") if path.suffix.lower() in IMAGE_SUFFIXES):
        frame = cv2.imread(str(image_path))
        if frame is None:
            continue
        det, _rejection = embedder.detect_best(frame)
        if det is None:
            continue
        crops.append(np.array(det.aligned, copy=True))
    if not crops:
        raise RuntimeError(f"No aligned face crops were collected from {image_dir}")
    return crops


def _bench_synthetic_cross_stream_faceid(
    *,
    embedder: AdaFaceEmbedder,
    crops: list[np.ndarray],
    candidates_per_stream: list[int],
    iterations: int,
    warmup: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    cursor = 0
    for per_stream in candidates_per_stream:
        if per_stream <= 0:
            continue
        for _ in range(warmup):
            stream_a = [crops[(cursor + index) % len(crops)] for index in range(per_stream)]
            stream_b = [crops[(cursor + per_stream + index) % len(crops)] for index in range(per_stream)]
            cursor += per_stream * 2
            embedder._encode_batch(stream_a)
            embedder._encode_batch(stream_b)
            embedder._encode_batch(stream_a + stream_b)

        split_times: list[float] = []
        shared_times: list[float] = []
        for _ in range(iterations):
            stream_a = [crops[(cursor + index) % len(crops)] for index in range(per_stream)]
            stream_b = [crops[(cursor + per_stream + index) % len(crops)] for index in range(per_stream)]
            cursor += per_stream * 2

            _synchronize_cuda()
            started = time.perf_counter()
            embedder._encode_batch(stream_a)
            embedder._encode_batch(stream_b)
            _synchronize_cuda()
            split_times.append((time.perf_counter() - started) * 1000.0)

            _synchronize_cuda()
            started = time.perf_counter()
            embedder._encode_batch(stream_a + stream_b)
            _synchronize_cuda()
            shared_times.append((time.perf_counter() - started) * 1000.0)

        split_mean = statistics.fmean(split_times)
        shared_mean = statistics.fmean(shared_times)
        rows.append(
            {
                "candidates_per_stream": per_stream,
                "total_candidates": per_stream * 2,
                "iterations": iterations,
                "split_stream_faceid_ms": _summary(split_times),
                "shared_cross_stream_faceid_ms": _summary(shared_times),
                "speedup": round(split_mean / shared_mean, 3) if shared_mean > 0 else None,
                "split_per_face_ms": round(split_mean / float(per_stream * 2), 3),
                "shared_per_face_ms": round(shared_mean / float(per_stream * 2), 3),
            }
        )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark split-stream vs shared cross-stream AdaFace face-ID batching.")
    parser.add_argument("--config", type=Path, default=ROOT_DIR / "config.json")
    parser.add_argument("--video-a", type=Path, default=DEFAULT_VIDEO_A)
    parser.add_argument("--video-b", type=Path, default=DEFAULT_VIDEO_B)
    parser.add_argument("--warmup-pairs", type=int, default=20)
    parser.add_argument("--max-pairs", type=int, default=80)
    parser.add_argument("--synthetic-faceid", action="store_true", help="Benchmark controlled cross-stream face-ID batches from liveness image crops.")
    parser.add_argument("--image-dir", type=Path, default=ROOT_DIR / "Liveness test")
    parser.add_argument("--candidates-per-stream", default="1,2,4")
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULTS_PATH)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    embedder = AdaFaceEmbedder(
        det_size=config.model.face_det_size,
        providers=config.model.face_providers,
        model_path=config.model.adaface_model_path,
        face_config=config.face,
    )
    if args.synthetic_faceid:
        crops = _load_aligned_face_crops(embedder, args.image_dir)
        result = {
            "mode": "synthetic_cross_stream_faceid",
            "aligned_crops": len(crops),
            "rows": _bench_synthetic_cross_stream_faceid(
                embedder=embedder,
                crops=crops,
                candidates_per_stream=[int(chunk.strip()) for chunk in args.candidates_per_stream.split(",") if chunk.strip()],
                iterations=args.iterations,
                warmup=args.warmup,
            ),
        }
    else:
        pad_model = AntiSpoofModel(config.liveness)
        pad_model._debug = False  # noqa: SLF001 - keep benchmark focused on model work
        detector = UltralyticsBatchedByteTracker(
            model_name=config.model.yolo_model,
            tracker_name=config.model.tracker,
            confidence=config.model.person_confidence,
            detector_max_side=config.model.detector_max_side,
            detector_iou=config.model.detector_iou,
            stream_count=2,
            frame_rate=30,
        )
        frame_pairs = _load_frame_pairs(args.video_a, args.video_b, args.warmup_pairs, args.max_pairs)
        result = _bench_faceid_modes(
            embedder=embedder,
            detector=detector,
            pad_model=pad_model,
            frame_pairs=frame_pairs,
            live_threshold=float(config.liveness.antispoof_threshold),
        )
    payload = {
        "video_a": str(args.video_a),
        "video_b": str(args.video_b),
        "config": str(args.config),
        "result": result,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
