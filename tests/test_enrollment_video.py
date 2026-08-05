from __future__ import annotations

from pathlib import Path
import struct

import numpy as np
import pytest

from smartcampus.config import AppConfig, CameraConfig, FaceConfig, ModelConfig
from smartcampus.enrollment_video import (
    MAX_ENROLLMENT_IMAGE_PIXELS,
    VideoEnrollmentSample,
    _evaluate_frame,
    _pose_matches_target,
    _read_image_dimensions,
    _sample_payload,
    _validate_image_dimensions,
)
from smartcampus.types import FaceObservation, FacePose


def _crop(size: int = 96) -> np.ndarray:
    rng = np.random.default_rng(820 + size)
    gray = rng.integers(55, 205, size=(size, size), dtype=np.uint8)
    return np.repeat(gray[:, :, None], 3, axis=2)


def _profile_landmarks() -> np.ndarray:
    return np.asarray(
        [
            (40, 44),
            (78, 44),
            (112, 66),
            (48, 98),
            (76, 98),
        ],
        dtype=np.float32,
    )


class _ProfileDetection:
    embedding = np.array([1.0, 0.0], dtype=np.float32)
    confidence = 0.95
    bbox = (32, 24, 128, 120)
    blur_score = 120.0
    brightness_score = 128.0
    crop = _crop()
    landmarks = _profile_landmarks()
    pose = FacePose(
        yaw_deg=-46.0,
        pitch_deg=2.0,
        roll_deg=0.0,
        face_size=96,
        bucket="left",
        verified=True,
        reason="Left pose verified",
    )
    embedding_norm = 27.0


class _ProfileEmbedder:
    backend_id = "adaface-test"

    def detect_best(self, _frame: np.ndarray):
        return _ProfileDetection(), None

    def embed_detection(self, _det: _ProfileDetection) -> FaceObservation:
        return FaceObservation(
            embedding=np.array([1.0, 0.0], dtype=np.float32),
            confidence=_ProfileDetection.confidence,
            bbox=_ProfileDetection.bbox,
            blur_score=_ProfileDetection.blur_score,
            brightness_score=_ProfileDetection.brightness_score,
            crop=_ProfileDetection.crop,
            pose=_ProfileDetection.pose,
            landmarks=_ProfileDetection.landmarks,
            embedding_norm=_ProfileDetection.embedding_norm,
        )


def _config() -> AppConfig:
    return AppConfig(
        model=ModelConfig(face_backend="adaface"),
        face=FaceConfig(min_face_size=40, min_det_score=0.3, min_blur_score=3.0),
        camera=CameraConfig(),
    )


def test_sample_payload_drops_transient_face_crop() -> None:
    sample = VideoEnrollmentSample(
        bucket="frontal",
        frame_index=4,
        timestamp_ms=1200.0,
        quality_score=0.9,
        face_confidence=0.95,
        blur_score=120.0,
        brightness_score=128.0,
        face_size=96,
        pose_bucket="frontal",
        pose_yaw_deg=0.0,
        pose_pitch_deg=0.0,
        pose_roll_deg=0.0,
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        embedding_norm=27.0,
        face_crop=_crop(16),
    )

    payload = _sample_payload(sample)

    assert "embedding" not in payload
    assert "face_crop" not in payload
    assert payload["bucket"] == "frontal"


def test_trusted_side_prompt_allows_profile_geometry_quality_reason() -> None:
    result = type("Result", (), {"rejection_counts": {}, "latest_rejection_reason": None})()

    sample = _evaluate_frame(
        frame=np.full((160, 160, 3), 128, dtype=np.uint8),
        frame_index=2,
        timestamp_ms=700.0,
        target_bucket="left",
        config=_config(),
        embedder=_ProfileEmbedder(),
        result=result,
        trust_target_pose=True,
    )

    assert sample is not None
    assert sample.bucket == "left"
    assert result.rejection_counts == {}


def test_untrusted_side_prompt_still_rejects_profile_geometry_quality_reason() -> None:
    result = type("Result", (), {"rejection_counts": {}, "latest_rejection_reason": None})()

    sample = _evaluate_frame(
        frame=np.full((160, 160, 3), 128, dtype=np.uint8),
        frame_index=2,
        timestamp_ms=700.0,
        target_bucket="left",
        config=_config(),
        embedder=_ProfileEmbedder(),
        result=result,
        trust_target_pose=False,
    )

    assert sample is None
    assert result.latest_rejection_reason == "Face quality deferred: profile_or_cheek"


def test_vertical_enrollment_prompts_distinguish_chin_up_and_down() -> None:
    up = FacePose(yaw_deg=0.0, pitch_deg=22.0, roll_deg=0.0, face_size=96, bucket="vertical", verified=True, reason="up")
    down = FacePose(yaw_deg=0.0, pitch_deg=-22.0, roll_deg=0.0, face_size=96, bucket="vertical", verified=True, reason="down")

    assert _pose_matches_target(up, "vertical") is True
    assert _pose_matches_target(up, "down") is False
    assert _pose_matches_target(down, "vertical") is False
    assert _pose_matches_target(down, "down") is True


def test_jpeg_dimensions_are_checked_before_decode(tmp_path: Path) -> None:
    path = tmp_path / "frame.jpg"
    # A minimal JPEG SOF segment is enough for the header probe; no pixel
    # buffer is needed to exercise the pre-decode safety check.
    path.write_bytes(
        b"\xff\xd8"
        + b"\xff\xc0"
        + struct.pack(">H", 17)
        + struct.pack(">BHH", 8, 1080, 1920)
        + b"\x03\x01\x11\x00\x02\x11\x00\x03\x11\x00"
    )

    assert _read_image_dimensions(path) == (1920, 1080)
    _validate_image_dimensions(path)


def test_oversized_png_is_rejected_before_decode(tmp_path: Path) -> None:
    path = tmp_path / "oversized.png"
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + b"\x00\x00\x00\x0dIHDR"
        + struct.pack(">II", MAX_ENROLLMENT_IMAGE_PIXELS + 1, 1)
        + b"\x08\x02\x00\x00\x00"
    )

    with pytest.raises(ValueError, match="safe decode limit"):
        _validate_image_dimensions(path)
