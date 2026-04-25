from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import cv2
import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcampus.backends.factory import create_face_embedder  # noqa: E402
from smartcampus.config import load_config_payload  # noqa: E402
from smartcampus.liveness import LivenessGate  # noqa: E402
from smartcampus.utils import blur_score, brightness_score, clamp_box, motion_anisotropy_score  # noqa: E402


DEFAULT_GAUSSIAN_SIGMAS = (0.5, 1.0, 1.5, 2.0, 3.0)
DEFAULT_MOTION_LENGTHS = (5, 9, 13, 17, 21)
DEFAULT_MOTION_ANGLES = (0, 45, 90, 135)


def _iter_frames(path: Path, max_frames: int):
    if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
        frame = cv2.imread(str(path))
        if frame is None:
            raise RuntimeError(f"Failed to load image: {path}")
        yield frame
        return

    cap = cv2.VideoCapture(str(path))
    try:
        for _ in range(max_frames):
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            yield frame
    finally:
        cap.release()


def _motion_kernel(length: int, angle_deg: float) -> np.ndarray:
    length = max(3, int(length))
    if length % 2 == 0:
        length += 1
    kernel = np.zeros((length, length), dtype=np.float32)
    kernel[length // 2, :] = 1.0
    center = (length / 2.0 - 0.5, length / 2.0 - 0.5)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    rotated = cv2.warpAffine(kernel, matrix, (length, length))
    total = float(rotated.sum())
    if total <= 0.0:
        rotated[length // 2, length // 2] = 1.0
        total = 1.0
    return rotated / total


def _apply_gaussian(image: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(image, ksize=(0, 0), sigmaX=sigma, sigmaY=sigma)


def _apply_motion(image: np.ndarray, length: int, angle_deg: float) -> np.ndarray:
    kernel = _motion_kernel(length, angle_deg)
    return cv2.filter2D(image, -1, kernel)


def _evaluate_region(face_embedder: Any, liveness_gate: LivenessGate | None, region: np.ndarray) -> dict[str, Any]:
    metrics = {
        "blur_score": blur_score(region),
        "brightness_score": brightness_score(region),
        "motion_anisotropy_score": motion_anisotropy_score(region),
    }

    if not hasattr(face_embedder, "detect_best"):
        raise RuntimeError("This calibration tool currently expects a detect_best()-capable embedder.")

    pre, rejection = face_embedder.detect_best(region)
    if pre is None:
        metrics.update({"stage": "detect", "passed": False, "reason": rejection})
        return metrics

    metrics["det_confidence"] = float(pre.confidence)
    metrics["passed_detect"] = True

    if liveness_gate is not None:
        pad_bbox = getattr(pre, "pad_bbox", None) or getattr(pre, "bbox", None)
        if pad_bbox is None:
            metrics.update({"stage": "antispoof", "passed": False, "reason": "No PAD bbox"})
            return metrics
        live = liveness_gate.check_antispoof(region, pad_bbox, track_id=0)
        metrics["antispoof_score"] = live.antispoof_score
        metrics["antispoof_status"] = live.status
        if not live.is_live:
            metrics.update({"stage": "antispoof", "passed": False, "reason": live.reason})
            return metrics

    observation = face_embedder.embed_detection(pre)
    metrics.update(
        {
            "stage": "embed",
            "passed": True,
            "embedding_norm": float(np.linalg.norm(observation.embedding)),
            "embedding_confidence": float(observation.confidence),
        }
    )
    return metrics


def _extract_face_region(face_embedder: Any, frame: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    if not hasattr(face_embedder, "detect_best"):
        raise RuntimeError("This calibration tool currently expects a detect_best()-capable embedder.")
    pre, rejection = face_embedder.detect_best(frame)
    if pre is None:
        raise RuntimeError(f"Could not find a usable face in the source frame: {rejection}")
    x1, y1, x2, y2 = pre.bbox
    width = x2 - x1
    height = y2 - y1
    center_x = x1 + width / 2.0
    center_y = y1 + height / 2.0
    region_width = int(round(width * 2.2))
    region_height = int(round(height * 2.0))
    rx1 = int(round(center_x - region_width / 2.0))
    ry1 = int(round(center_y - region_height / 2.0))
    rx2 = int(round(center_x + region_width / 2.0))
    ry2 = int(round(center_y + region_height / 2.0))
    rx1, ry1, rx2, ry2 = clamp_box((rx1, ry1, rx2, ry2), frame.shape[1], frame.shape[0])
    region = frame[ry1:ry2, rx1:rx2]
    if region.size == 0:
        raise RuntimeError("Detected face region is empty.")
    return region, (rx1, ry1, rx2, ry2)


def _find_face_region(face_embedder: Any, path: Path, max_frames: int) -> tuple[np.ndarray, tuple[int, int, int, int], int]:
    last_error: str | None = None
    frame_count = 0
    for frame_count, frame in enumerate(_iter_frames(path, max_frames), start=1):
        try:
            region, bbox = _extract_face_region(face_embedder, frame)
            return region, bbox, frame_count
        except RuntimeError as exc:
            last_error = str(exc)
            continue
    if frame_count == 0:
        raise RuntimeError(f"No readable frame found in: {path}")
    raise RuntimeError(last_error or f"Could not find a usable face in the first {max_frames} frame(s): {path}")


def run_case(path: Path, config_payload: dict[str, Any], max_frames: int) -> dict[str, Any]:
    config = load_config_payload(config_payload)
    face_embedder = create_face_embedder(config)
    liveness_gate = LivenessGate(config.liveness) if config.liveness.enabled else None

    region, bbox, frame_index = _find_face_region(face_embedder, path, max_frames)
    baseline = _evaluate_region(face_embedder, liveness_gate, region)

    gaussian_results = []
    for sigma in DEFAULT_GAUSSIAN_SIGMAS:
        gaussian_results.append(
                {
                    "sigma": sigma,
                    **_evaluate_region(face_embedder, liveness_gate, _apply_gaussian(region, sigma)),
                }
            )

    motion_results = []
    for length in DEFAULT_MOTION_LENGTHS:
        for angle in DEFAULT_MOTION_ANGLES:
            motion_results.append(
                {
                    "length": length,
                    "angle_deg": angle,
                    **_evaluate_region(face_embedder, liveness_gate, _apply_motion(region, length, angle)),
                }
            )

    return {
        "source": str(path),
        "source_frame_index": frame_index,
        "region_bbox": bbox,
        "region_shape": list(region.shape),
        "baseline": baseline,
        "gaussian": gaussian_results,
        "motion": motion_results,
    }


def run_case_safe(path: Path, config_payload: dict[str, Any], max_frames: int) -> dict[str, Any]:
    try:
        return run_case(path, config_payload, max_frames)
    except Exception as exc:
        return {
            "source": str(path),
            "error": str(exc),
        }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Calibrate current face-quality metrics against synthetic defocus and motion blur using the active face/PAD stack."
    )
    parser.add_argument("--config", type=Path, default=ROOT_DIR / "config.json")
    parser.add_argument("--input", type=Path, action="append", required=True, help="Image or video to calibrate from.")
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--output", type=Path, default=ROOT_DIR / "output" / "face_quality_calibration.json")
    args = parser.parse_args()

    config_payload = json.loads(args.config.read_text(encoding="utf-8"))
    results = [run_case_safe(path, deepcopy(config_payload), args.max_frames) for path in args.input]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"\nSaved results to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
