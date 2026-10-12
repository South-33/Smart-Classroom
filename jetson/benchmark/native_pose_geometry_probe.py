"""Jetson parity/performance probe for dense pose-face geometry batching."""

from __future__ import annotations

import json
import statistics
import time

import numpy as np

from pipeline.production.config import FaceConfig
from pipeline.production.recognition.pose_face_crop import (
    PoseFaceCalibration,
    PoseFaceGeometry,
    _native_pose_face_geometries,
    pose_face_geometries,
    pose_face_geometry,
)
from pipeline.production.types import PersonTrack


FRAME_SHAPE = (720, 1280, 3)
ROUNDS = 240


def _track(track_id: int, *, valid: bool, rng: np.random.Generator) -> PersonTrack:
    x1 = int(rng.integers(80, 850))
    y1 = int(rng.integers(60, 250))
    width = int(rng.integers(220, 330))
    height = int(rng.integers(380, 520))
    x2 = min(1279, x1 + width)
    y2 = min(719, y1 + height)
    eye_span = float(rng.uniform(45.0, 100.0))
    center_x = float(x1 + width * rng.uniform(0.42, 0.58))
    eye_y = float(y1 + height * rng.uniform(0.12, 0.24))
    confidence = float(rng.uniform(0.65, 0.99)) if valid else 0.2
    points = np.zeros((17, 3), dtype=np.float32)
    points[0] = (
        center_x + float(rng.uniform(-0.12, 0.12)) * eye_span,
        eye_y + float(rng.uniform(8.0, 24.0)),
        confidence,
    )
    points[1] = (center_x - eye_span * 0.5, eye_y, confidence)
    points[2] = (
        center_x + eye_span * 0.5,
        eye_y + float(rng.uniform(-4.0, 4.0)),
        confidence,
    )
    if track_id % 7 == 0:
        points[[1, 2]] = points[[2, 1]]
    rows = tuple(tuple(float(value) for value in point) for point in points)
    return PersonTrack(track_id, (x1, y1, x2, y2), 0.9, pose_keypoints=rows)


def _same_geometry(left: PoseFaceGeometry, right: PoseFaceGeometry) -> None:
    assert left.bbox == right.bbox
    assert left.confidence == right.confidence
    assert left.score == right.score
    np.testing.assert_array_equal(left.source_landmarks, right.source_landmarks)
    np.testing.assert_array_equal(left.landmarks, right.landmarks)
    np.testing.assert_array_equal(left.transform, right.transform)


def _assert_exact(expected, actual) -> None:
    assert len(expected) == len(actual)
    for (left, left_rejection), (right, right_rejection) in zip(
        expected, actual, strict=True
    ):
        assert left_rejection == right_rejection
        assert (left is None) == (right is None)
        if left is not None and right is not None:
            _same_geometry(left, right)


def _time(callable_) -> list[float]:
    samples = []
    for _ in range(ROUNDS):
        started = time.thread_time_ns()
        callable_()
        samples.append((time.thread_time_ns() - started) / 1_000_000.0)
    return samples


def _stats(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)
    return {
        "mean_ms": statistics.mean(samples),
        "median_ms": statistics.median(samples),
        "p95_ms": ordered[int(0.95 * (len(ordered) - 1))],
        "min_ms": min(samples),
        "max_ms": max(samples),
    }


def case(count: int, valid_count: int) -> dict[str, object]:
    rng = np.random.default_rng(20261012 + count * 100 + valid_count)
    tracks = [
        _track(index + 1, valid=index < valid_count, rng=rng)
        for index in range(count)
    ]
    face = FaceConfig()

    def scalar():
        return [pose_face_geometry(track, FRAME_SHAPE, face) for track in tracks]

    calibration = PoseFaceCalibration()

    def native_forced():
        result = _native_pose_face_geometries(tracks, FRAME_SHAPE, calibration)
        assert result is not None
        return result

    def dispatch():
        return pose_face_geometries(tracks, FRAME_SHAPE, face)

    expected = scalar()
    actual = native_forced()  # build/load once outside timed samples
    _assert_exact(expected, actual)
    _assert_exact(expected, dispatch())
    for _ in range(5):
        scalar()
        native_forced()
        dispatch()
    scalar_samples = _time(scalar)
    native_samples = _time(native_forced)
    dispatch_samples = _time(dispatch)
    scalar_mean = statistics.mean(scalar_samples)
    native_mean = statistics.mean(native_samples)
    return {
        "tracks": count,
        "valid": valid_count,
        "exact": True,
        "scalar": _stats(scalar_samples),
        "native_forced": _stats(native_samples),
        "dispatch": _stats(dispatch_samples),
        "saving_mean_ms": scalar_mean - native_mean,
        "saving_percent": 100.0 * (1.0 - native_mean / scalar_mean),
    }


def main() -> None:
    results = [
        case(1, 1),
        case(2, 2),
        case(3, 2),
        case(4, 3),
        case(6, 4),
        case(8, 5),
        case(12, 8),
        case(16, 11),
        case(20, 13),
        case(24, 16),
        case(30, 20),
        case(30, 30),
    ]
    print(json.dumps({"rounds": ROUNDS, "cases": results}, indent=2))


if __name__ == "__main__":
    main()
