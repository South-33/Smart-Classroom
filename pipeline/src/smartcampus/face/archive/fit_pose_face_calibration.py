"""Archived fit for the rejected pose-to-SCRFD landmark calibration.

The fit is diagnostic only: SCRFD is treated as a proxy reference and the
held-out residual is reported before a calibration can be considered for a
production face path.  The output model is intentionally plain JSON so it can
be inspected and reproduced without a training framework.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[5]
SRC = ROOT / "pipeline" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from smartcampus.face.pose_face_crop import align_from_three_points


def _features(sample: dict[str, object]) -> tuple[np.ndarray, np.ndarray]:
    bbox = np.asarray(sample["person_bbox"], dtype=np.float64)
    points = np.asarray(sample["pose_eye_nose"], dtype=np.float64)
    landmarks = np.asarray(sample["scrfd_landmarks"], dtype=np.float64)
    # Runtime pose alignment normalizes eyes to image-left/image-right.  The
    # raw comparison file preserves COCO's anatomical left/right order, which
    # is reversed in the camera image for the recorded streams.
    if points.shape == (3, 2) and points[0, 0] > points[1, 0]:
        points[[0, 1]] = points[[1, 0]]
    x1, y1, x2, y2 = bbox
    width = max(1.0, x2 - x1)
    height = max(1.0, y2 - y1)
    normalized_points = points.copy()
    normalized_points[:, 0] = (normalized_points[:, 0] - x1) / width
    normalized_points[:, 1] = (normalized_points[:, 1] - y1) / height
    normalized_landmarks = landmarks.copy()
    normalized_landmarks[:, 0] = (normalized_landmarks[:, 0] - x1) / width
    normalized_landmarks[:, 1] = (normalized_landmarks[:, 1] - y1) / height
    return np.concatenate([normalized_points.reshape(-1), [1.0]]), normalized_landmarks.reshape(-1)


def _direct_landmarks(points: np.ndarray) -> np.ndarray:
    result = align_from_three_points(np.zeros((2048, 2048, 3), dtype=np.uint8), points)
    if result is None:
        raise RuntimeError("unable to solve a direct pose alignment")
    return np.asarray(result[1], dtype=np.float64)


def _normalized_error(predicted: np.ndarray, actual: np.ndarray) -> float:
    eye_span = float(np.linalg.norm(actual[1] - actual[0]))
    return 0.0 if eye_span <= 1e-9 else float(np.linalg.norm(predicted - actual, axis=1).mean() / eye_span)


def _fit(samples: list[dict[str, object]], train_indices: list[int]) -> np.ndarray:
    x_values, y_values = zip(*(_features(samples[index]) for index in train_indices), strict=True)
    x = np.asarray(x_values, dtype=np.float64)
    y = np.asarray(y_values, dtype=np.float64)
    coefficients, _residuals, _rank, _singular_values = np.linalg.lstsq(x, y, rcond=None)
    return coefficients


def _predict(sample: dict[str, object], coefficients: np.ndarray) -> np.ndarray:
    features, _target = _features(sample)
    bbox = np.asarray(sample["person_bbox"], dtype=np.float64)
    x1, y1, x2, y2 = bbox
    width = max(1.0, x2 - x1)
    height = max(1.0, y2 - y1)
    normalized = (features @ coefficients).reshape(5, 2)
    normalized[:, 0] = normalized[:, 0] * width + x1
    normalized[:, 1] = normalized[:, 1] * height + y1
    return normalized


def _error_summary(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"count": 0, "p50": None, "p95": None, "mean": None}
    ordered = sorted(values)
    return {
        "count": len(values),
        "p50": float(ordered[round((len(ordered) - 1) * 0.50)]),
        "p95": float(ordered[round((len(ordered) - 1) * 0.95)]),
        "mean": statistics.fmean(values),
    }


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit held-out pose face landmark calibration.")
    parser.add_argument("comparison", type=Path)
    parser.add_argument("--test-mod", type=int, default=5)
    parser.add_argument("--test-remainder", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def run(args: argparse.Namespace) -> dict[str, object]:
    payload = json.loads(args.comparison.read_text(encoding="utf-8"))
    samples = list(payload.get("raw_calibration_samples") or payload.get("paired_samples", []))
    if len(samples) < 20:
        raise RuntimeError("comparison file does not contain enough paired samples")
    modulo = max(2, int(args.test_mod))
    test_remainder = int(args.test_remainder) % modulo
    test_indices = [index for index, sample in enumerate(samples) if int(sample["pair_index"]) % modulo == test_remainder]
    train_indices = [index for index in range(len(samples)) if index not in set(test_indices)]
    if not train_indices or not test_indices:
        raise RuntimeError("calibration split produced an empty train or test set")

    global_coefficients = _fit(samples, train_indices)
    streams = sorted({int(sample["stream"]) for sample in samples})
    stream_coefficients: dict[str, np.ndarray] = {}
    for stream in streams:
        stream_train = [index for index in train_indices if int(samples[index]["stream"]) == stream]
        if len(stream_train) >= 10:
            stream_coefficients[str(stream)] = _fit(samples, stream_train)

    errors = {"direct": [], "global": [], **{f"stream_{stream}": [] for stream in streams}}
    for index in test_indices:
        sample = samples[index]
        actual = np.asarray(sample["scrfd_landmarks"], dtype=np.float64)
        points = np.asarray(sample["pose_eye_nose"], dtype=np.float64)
        errors["direct"].append(_normalized_error(_direct_landmarks(points), actual))
        errors["global"].append(_normalized_error(_predict(sample, global_coefficients), actual))
        stream_key = f"stream_{int(sample['stream'])}"
        coefficients = stream_coefficients.get(str(sample["stream"]))
        if coefficients is not None:
            errors[stream_key].append(_normalized_error(_predict(sample, coefficients), actual))

    result = {
        "source_comparison": str(args.comparison),
        "sample_count": len(samples),
        "train_count": len(train_indices),
        "test_count": len(test_indices),
        "test_split": {"modulo": modulo, "remainder": test_remainder},
        "errors_normalized_by_scrfd_eye_span": {
            key: _error_summary(values) for key, values in errors.items()
        },
        "model": {
            "feature_order": [
                "pose_left_eye_x_norm",
                "pose_left_eye_y_norm",
                "pose_right_eye_x_norm",
                "pose_right_eye_y_norm",
                "pose_nose_x_norm",
                "pose_nose_y_norm",
                "bias",
            ],
            "global_coefficients": global_coefficients.tolist(),
            "stream_coefficients": {
                key: value.tolist() for key, value in stream_coefficients.items()
            },
        },
        "limitations": [
            "SCRFD is the calibration proxy, not hand-labeled facial landmark ground truth.",
            "This fit is not a production decision; its held-out residual must be paired with identity and quality evaluation.",
        ],
    }
    return result


def main() -> None:
    args = _arguments()
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
