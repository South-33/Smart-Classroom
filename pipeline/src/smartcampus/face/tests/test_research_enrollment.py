from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import smartcampus.face.research_enrollment as research
from smartcampus.face.research_enrollment import (
    CANONICAL_BUCKETS,
    ResearchFrame,
    analyze_research_frame_files,
    _browser_pose_metadata_trusted,
    _build_strategies,
    _mark_duplicates_and_outliers,
    _public_frame,
)
from smartcampus.utils import l2_normalize


def _guidance(bucket: str, *, trusted: bool = True) -> dict[str, object]:
    relative = {
        "frontal": (0.0, 0.0),
        "left_34": (-22.0, 0.0),
        "left": (-44.0, 0.0),
        "right_34": (22.0, 0.0),
        "right": (44.0, 0.0),
        "vertical": (0.0, 22.0),
        "down": (0.0, -22.0),
    }[bucket]
    return {
        "poseBucket": bucket,
        "relativeYaw": relative[0],
        "relativePitch": relative[1],
        "relativeRoll": 0.0,
        "centerOffset": 0.04,
        "scale": 0.42,
        "brightnessMean": 135.0,
        "brightnessStd": 42.0,
        "blurScore": 95.0,
        "stability": 0.004,
        "faceCount": 1,
        "guideOk": True,
        "neutralCalibrated": True,
        "captureEligible": True,
        "poseTrusted": trusted,
    }


def _frame(index: int, bucket: str, vector: np.ndarray, quality: float) -> ResearchFrame:
    embedding = l2_normalize(np.asarray(vector, dtype=np.float32))
    return ResearchFrame(
        frame_id=f"f{index:03d}",
        frame_index=index,
        object_key=f"research-enrollment/session/{index:03d}.jpg",
        source_sha256=f"{index:064x}"[-64:],
        timestamp_ms=index * 350.0,
        bucket=bucket,
        embedding=embedding,
        embedding_key=f"key-{index}",
        quality_score=quality,
        face_confidence=0.95,
        blur_score=100.0,
        brightness_score=135.0,
        face_size=112,
        backend_pose_bucket=bucket,
        backend_yaw=0.0,
        backend_pitch=0.0,
        backend_roll=0.0,
        browser_yaw=0.0,
        browser_pitch=0.0,
        browser_roll=0.0,
        browser_relative_yaw=0.0,
        browser_relative_pitch=0.0,
        browser_relative_roll=0.0,
        browser_pose_trusted=True,
    )


def test_research_browser_trust_requires_complete_quality_and_pose_evidence() -> None:
    assert _browser_pose_metadata_trusted("left", _guidance("left")) is True

    multiple_faces = _guidance("left")
    multiple_faces["faceCount"] = 2
    assert _browser_pose_metadata_trusted("left", multiple_faces) is False

    wrong_direction = _guidance("left")
    wrong_direction["relativeYaw"] = 30.0
    assert _browser_pose_metadata_trusted("left", wrong_direction) is False

    assert _browser_pose_metadata_trusted("left", _guidance("left", trusted=False)) is False


def test_research_benchmark_generates_all_candidate_strategies_without_raw_embeddings() -> None:
    frames: list[ResearchFrame] = []
    index = 0
    dimensions = len(CANONICAL_BUCKETS) * 4
    for bucket_index, bucket in enumerate(CANONICAL_BUCKETS):
        for variant in range(3):
            vector = np.zeros(dimensions, dtype=np.float32)
            vector[bucket_index] = 1.0
            vector[len(CANONICAL_BUCKETS) + bucket_index * 3 + variant] = 0.25
            frames.append(_frame(index, bucket, vector, 0.95 - variant * 0.04))
            index += 1

    _mark_duplicates_and_outliers(frames)
    strategies = _build_strategies(frames)

    assert [strategy["name"] for strategy in strategies] == [
        "current_7_plus_centroid",
        "frontal_heavy",
        "even_pose_distribution",
        "highest_quality",
        "moderate_pose",
        "wide_pose",
        "global_weighted_centroid",
        "multiple_pose_cluster_centroids",
    ]
    current = strategies[0]
    assert current["frameEmbeddingCount"] == 7
    assert current["templateCount"] == 1
    assert current["totalTemplateCount"] == 8
    assert current["poseCoverage"] == {bucket: 1 for bucket in CANONICAL_BUCKETS}
    centroid = strategies[-2]
    assert centroid["sourceFrameCount"] == len(frames)
    assert centroid["frameEmbeddingCount"] == 0
    assert centroid["templateCount"] == 1
    assert centroid["totalTemplateCount"] == 1
    assert centroid["estimatedMatchingCost"]["cosineComparisonsPerProbe"] == 1
    clusters = strategies[-1]
    assert clusters["frameEmbeddingCount"] == 0
    assert clusters["templateCount"] == len(CANONICAL_BUCKETS)
    assert clusters["totalTemplateCount"] == len(CANONICAL_BUCKETS)
    assert clusters["estimatedMatchingCost"]["cosineComparisonsPerProbe"] == len(CANONICAL_BUCKETS)
    assert "embedding" not in current
    assert all("embedding" not in template for template in current["templates"])
    assert all("embeddingKey" in template for template in current["templates"])


def test_untrusted_opposite_browser_label_is_rejected_not_relabelled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame_paths = [tmp_path / "opposite.jpg", tmp_path / "frontal.jpg"]
    for index, path in enumerate(frame_paths):
        image = np.random.default_rng(1100 + index).integers(30, 220, size=(160, 160, 3), dtype=np.uint8)
        assert cv2.imwrite(str(path), image)

    opposite_pose = SimpleNamespace(
        yaw_deg=44.0,
        pitch_deg=0.0,
        roll_deg=0.0,
        bucket="right",
        verified=True,
    )
    frontal_pose = SimpleNamespace(
        yaw_deg=0.0,
        pitch_deg=0.0,
        roll_deg=0.0,
        bucket="frontal",
        verified=True,
    )
    detections = iter([
        SimpleNamespace(
            pose=opposite_pose,
            bbox=(32, 24, 128, 120),
            crop=np.ones((96, 96, 3), dtype=np.uint8),
            landmarks=None,
        ),
        SimpleNamespace(
            pose=frontal_pose,
            bbox=(32, 24, 128, 120),
            crop=np.ones((96, 96, 3), dtype=np.uint8),
            landmarks=None,
        ),
    ])

    class Embedder:
        backend_id = "adaface-test"

        def detect_best(self, _frame):
            return next(detections), None

        def embed_detections_batch(self, batch):
            assert len(batch) == 1
            return [SimpleNamespace(
                embedding=np.asarray([1.0, 0.0, 0.0], dtype=np.float32),
                confidence=0.96,
                bbox=(32, 24, 128, 120),
                blur_score=120.0,
                brightness_score=135.0,
                pose=frontal_pose,
            )]

    class QualityGate:
        def evaluate(self, **_kwargs):
            return SimpleNamespace(usable_for_face_id=True, reasons=[])

    monkeypatch.setattr(research, "FaceQualityGate", lambda _config: QualityGate())
    config = SimpleNamespace(
        face_quality=object(),
        face=SimpleNamespace(min_face_size=40, min_det_score=0.3, min_blur_score=3.0),
    )
    report = analyze_research_frame_files(
        frame_paths=frame_paths,
        frame_records=[
            {
                "objectKey": "research-enrollment/session/000.jpg",
                "sha256": "a" * 64,
                "poseBucket": "left",
                "guidance": _guidance("left", trusted=False),
            },
            {
                "objectKey": "research-enrollment/session/001.jpg",
                "sha256": "b" * 64,
                "poseBucket": "frontal",
                "guidance": _guidance("frontal"),
            },
        ],
        participant_label="participant-1",
        session_id="session-1",
        source_manifest_hash="c" * 64,
        config=config,
        shared_embedder=Embedder(),
    )

    assert report["session"]["acceptedFrameCount"] == 1
    assert report["rejections"]["pose_contradiction"] == 1
    assert report["frames"][0]["poseBucket"] == "frontal"


def test_duplicate_and_frame_report_use_references_not_embedding_arrays() -> None:
    base = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    frames = [
        _frame(0, "frontal", base, 0.95),
        _frame(1, "frontal", base + np.array([0.0001, 0.0, 0.0], dtype=np.float32), 0.80),
        _frame(2, "left", np.array([0.0, 1.0, 0.0], dtype=np.float32), 0.90),
        _frame(3, "right", np.array([0.0, 0.0, 1.0], dtype=np.float32), 0.89),
    ]

    _mark_duplicates_and_outliers(frames)
    payload = _public_frame(frames[1])

    assert frames[1].duplicate_of == "f000"
    assert payload["duplicateOf"] == "f000"
    assert payload["embeddingKey"] == "key-1"
    assert "embedding" not in payload
