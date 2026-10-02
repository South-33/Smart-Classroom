from __future__ import annotations

from pathlib import Path
import struct
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from smartcampus.config import AppConfig, CameraConfig, FaceConfig, ModelConfig
from smartcampus.face.enrollment_video import (
    CAPTURE_PLAN,
    MAX_ENROLLMENT_IMAGE_PIXELS,
    VideoEnrollmentSample,
    _build_curated_samples,
    _evaluate_frame,
    enroll_from_frame_files,
    _pose_matches_target,
    _pose_plausible_for_target,
    _read_image_dimensions,
    _sample_payload,
    _validate_image_dimensions,
)
from smartcampus.face.identity import EnrollmentStore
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


def test_three_landmark_crop_uses_validated_browser_pose_and_requires_it(monkeypatch) -> None:
    class Embedder(_ProfileEmbedder):
        def detect_best(self, frame):
            detection = _ProfileDetection()
            detection.pose = None
            return detection, None

        def embed_detection(self, detection):
            observation = super().embed_detection(detection)
            observation.pose = None
            return observation

    monkeypatch.setattr(
        "smartcampus.face.enrollment_video.FaceQualityGate",
        lambda config: SimpleNamespace(evaluate=lambda **kwargs: SimpleNamespace(usable_for_face_id=True, reasons=[])),
    )
    for trusted in (False, True):
        result = SimpleNamespace(rejection_counts={}, latest_rejection_reason=None)
        sample = _evaluate_frame(
            frame=np.full((160, 160, 3), 128, dtype=np.uint8),
            frame_index=0,
            timestamp_ms=0,
            target_bucket="down",
            config=_config(),
            embedder=Embedder(),
            result=result,
            trust_target_pose=trusted,
        )
        if trusted:
            assert sample is not None and sample.pose_bucket == "down"
            assert sample.pose_yaw_deg is None and sample.pose_pitch_deg is None
        else:
            assert sample is None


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


def test_untrusted_side_prompt_uses_exact_jetson_pose_before_profile_exception() -> None:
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

    assert sample is not None
    assert sample.bucket == "left"
    assert result.rejection_counts == {}


def test_untrusted_browser_side_label_rejects_opposite_jetson_pose() -> None:
    result = type("Result", (), {"rejection_counts": {}, "latest_rejection_reason": None})()

    sample = _evaluate_frame(
        frame=np.full((160, 160, 3), 128, dtype=np.uint8),
        frame_index=2,
        timestamp_ms=700.0,
        target_bucket="right",
        config=_config(),
        embedder=_ProfileEmbedder(),
        result=result,
        trust_target_pose=False,
    )

    assert sample is None
    assert result.latest_rejection_reason == "Left pose verified for right prompt"


def test_trusted_browser_pose_still_requires_loose_jetson_plausibility() -> None:
    left = FacePose(yaw_deg=-46.0, pitch_deg=2.0, roll_deg=0.0, face_size=96, bucket="left", verified=True, reason="left")
    opposite = FacePose(yaw_deg=28.0, pitch_deg=2.0, roll_deg=0.0, face_size=96, bucket="right_34", verified=True, reason="right")
    noisy_up = FacePose(yaw_deg=2.0, pitch_deg=2.0, roll_deg=0.0, face_size=96, bucket="frontal", verified=True, reason="noisy")

    assert _pose_plausible_for_target(left, "left", {"relativeYaw": -44.0}) is True
    assert _pose_plausible_for_target(opposite, "left", {"relativeYaw": -44.0}) is False
    assert _pose_plausible_for_target(noisy_up, "vertical", {"relativePitch": 22.0}) is True


def test_vertical_enrollment_prompts_distinguish_chin_up_and_down() -> None:
    up = FacePose(yaw_deg=0.0, pitch_deg=22.0, roll_deg=0.0, face_size=96, bucket="vertical", verified=True, reason="up")
    down = FacePose(yaw_deg=0.0, pitch_deg=-22.0, roll_deg=0.0, face_size=96, bucket="vertical", verified=True, reason="down")

    assert _pose_matches_target(up, "vertical") is True
    assert _pose_matches_target(up, "down") is False
    assert _pose_matches_target(down, "vertical") is False
    assert _pose_matches_target(down, "down") is True


def test_curated_enrollment_builds_four_pose_cluster_templates() -> None:
    vectors = {
        "frontal": np.array([1.0, 0.0, 0.0], dtype=np.float32),
        "left_34": np.array([0.8, 0.6, 0.0], dtype=np.float32),
        "left": np.array([0.4, 0.9, 0.0], dtype=np.float32),
        "right_34": np.array([0.8, -0.6, 0.0], dtype=np.float32),
        "right": np.array([0.4, -0.9, 0.0], dtype=np.float32),
        "vertical": np.array([0.9, 0.0, 0.3], dtype=np.float32),
        "down": np.array([0.9, 0.0, -0.3], dtype=np.float32),
    }
    samples = [
        VideoEnrollmentSample(
            embedding=vector / np.linalg.norm(vector),
            bucket=bucket,
            quality_score=0.8 + index * 0.01,
            face_confidence=0.95,
            blur_score=80.0,
            brightness_score=0.9,
            face_size=96,
            frame_index=index,
            timestamp_ms=float(index * 100),
            embedding_norm=22.0,
            pose_bucket=bucket,
            pose_yaw_deg=0.0,
            pose_pitch_deg=0.0,
            pose_roll_deg=0.0,
            source_session_id="session-1",
            source_object_key=f"enrollment/session-1/{index:03d}.jpg",
            source_sha256=f"{index + 1:064x}",
            source_media_manifest_hash="a" * 64,
        )
        for index, (bucket, vector) in enumerate(vectors.items())
    ]

    curated, template_count = _build_curated_samples(samples)

    assert template_count == 4
    assert len(curated) == 11
    assert [sample.bucket for sample in curated if sample.is_template] == [
        "template_center",
        "template_left",
        "template_right",
        "template_global",
    ]
    assert all(sample.source_session_id == "session-1" for sample in curated)
    assert all(sample.source_media_manifest_hash == "a" * 64 for sample in curated)
    assert all(sample.source_object_key for sample in curated if not sample.is_template)
    assert all(sample.source_object_key is None for sample in curated if sample.is_template)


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


@pytest.mark.parametrize(
    ("batch_limit", "expected_batches"),
    [
        (None, [4, 3]),
        (2, [2, 2, 2, 1]),
        (1, [1, 1, 1, 1, 1, 1, 1]),
    ],
)
def test_uploaded_enrollment_batches_adaface_embeddings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    batch_limit: int | None,
    expected_batches: list[int],
) -> None:
    class AlwaysUsableQualityGate:
        def __init__(self, _config) -> None:
            pass

        def evaluate(self, **_kwargs):
            return SimpleNamespace(usable_for_face_id=True, reasons=[])

    class BatchEmbedder:
        backend_id = "adaface-test"

        def __init__(self) -> None:
            self.detected = 0
            self.detection_batches: list[int] = []
            self.batch_sizes: list[int] = []
            self.max_embedding_batch_size = batch_limit
            self.max_detection_batch_size = 2

        def detect_best(self, _frame: np.ndarray):
            index = self.detected
            self.detected += 1
            crop = np.full((96, 96, 3), 110 + index, dtype=np.uint8)
            return SimpleNamespace(
                index=index,
                bbox=(20, 20, 116, 116),
                confidence=0.98,
                blur_score=120.0,
                brightness_score=130.0,
                crop=crop,
                aligned=np.full((112, 112, 3), 110 + index, dtype=np.uint8),
                pose=FacePose(
                    yaw_deg=None,
                    pitch_deg=None,
                    roll_deg=None,
                    face_size=96,
                    bucket="unknown",
                    verified=False,
                    reason="browser-guided pose",
                ),
                landmarks=np.zeros((5, 2), dtype=np.float32),
            ), None

        def detect_best_batch(self, frames):
            self.detection_batches.append(len(frames))
            return [self.detect_best(frame) for frame in frames]

        def embed_detections_batch(self, detections):
            self.batch_sizes.append(len(detections))
            observations = []
            for detection in detections:
                embedding = np.zeros(8, dtype=np.float32)
                embedding[detection.index] = 1.0
                observations.append(
                    FaceObservation(
                        embedding=embedding,
                        confidence=detection.confidence,
                        bbox=detection.bbox,
                        blur_score=detection.blur_score,
                        brightness_score=detection.brightness_score,
                        crop=detection.crop,
                        pose=detection.pose,
                        landmarks=detection.landmarks,
                        embedding_norm=1.0,
                    )
                )
            return observations

    monkeypatch.setattr(
        "smartcampus.face.enrollment_video.FaceQualityGate",
        AlwaysUsableQualityGate,
    )
    frame_paths: list[Path] = []
    for index, _entry in enumerate(CAPTURE_PLAN):
        path = tmp_path / f"frame-{index}.jpg"
        assert cv2.imwrite(str(path), np.full((160, 160, 3), 120 + index, dtype=np.uint8))
        frame_paths.append(path)

    duration_ms = len(frame_paths) * 0.35 * 1000.0
    timestamps = [
        index / max(len(frame_paths) - 1, 1) * duration_ms
        for index in range(len(frame_paths))
    ]
    timeline = []
    for index, (bucket, _target, _instruction) in enumerate(CAPTURE_PLAN):
        start_ms = 0.0 if index == 0 else (timestamps[index - 1] + timestamps[index]) / 2.0
        end_ms = duration_ms if index == len(timestamps) - 1 else (timestamps[index] + timestamps[index + 1]) / 2.0
        timeline.append({
            "bucket": bucket,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "trusted_pose": True,
        })

    embedder = BatchEmbedder()
    store = EnrollmentStore([], embedding_backend=embedder.backend_id)
    result = enroll_from_frame_files(
        frame_paths=frame_paths,
        label="student-1",
        config=_config(),
        store=store,
        challenge_timeline=timeline,
        trust_challenge_pose=True,
        shared_embedder=embedder,
    )

    assert result.status == "completed"
    assert result.accepted_count == 7
    assert result.saved_embedding_count == 11
    assert result.template_embedding_count == 4
    assert len(store.snapshot().identities[0][1]) == 4
    assert embedder.detection_batches == [2, 2, 2, 1]
    assert embedder.batch_sizes == expected_batches
