from __future__ import annotations

import numpy as np
import subprocess
import sys

from smartcampus.config import GuestMemoryConfig
from smartcampus.guest_memory import GuestProfile, GuestSample
from smartcampus.profile_quality import EmbeddingProfile, rate_guest_profile
from smartcampus.identity import EnrollmentRegistry, EnrollmentRecord, EnrollmentStore


def _embedding(x: float, y: float = 0.0) -> np.ndarray:
    value = np.asarray([x, y], dtype=np.float32)
    return value / np.linalg.norm(value)


def _sample(
    embedding: np.ndarray,
    *,
    usefulness: float = 0.9,
    quality_score: float = 0.9,
    pose_bucket: str | None = "frontal",
    embedding_norm: float | None = None,
    frame_index: int = 0,
) -> GuestSample:
    return GuestSample(
        embedding=embedding,
        quality_score=quality_score,
        usefulness=usefulness,
        liveness_status="live",
        liveness_score=0.9,
        embedding_norm=embedding_norm,
        pose_bucket=pose_bucket,
        face_size=96,
        frame_index=frame_index,
        timestamp_ms=float(frame_index),
        source_track_id=1,
    )


def test_profile_quality_reports_duplicates_and_curated_samples() -> None:
    config = GuestMemoryConfig(usable_min_samples=2, duplicate_similarity=0.985)
    profile = GuestProfile(
        guest_id="Guest-0001",
        samples=[
            _sample(_embedding(1.0), pose_bucket="frontal", frame_index=0),
            _sample(_embedding(1.0), pose_bucket="frontal", frame_index=1),
            _sample(_embedding(0.94, 0.25), pose_bucket="left", frame_index=2),
        ],
    )

    report = rate_guest_profile(profile, config=config)

    assert report.label == "Guest-0001"
    assert report.duplicate_groups == [[0, 1]]
    assert 1 not in report.curated_indices
    assert "remove_duplicate_samples" in report.needs
    assert report.score_10 > 6.0


def test_profile_quality_marks_missing_better_frontal() -> None:
    config = GuestMemoryConfig(stable_sample_usefulness=0.72)
    profile = GuestProfile(
        guest_id="Guest-0001",
        samples=[
            _sample(_embedding(0.96, 0.1), usefulness=0.62, quality_score=0.55, pose_bucket="frontal"),
            _sample(_embedding(0.94, 0.2), usefulness=0.80, quality_score=0.82, pose_bucket="left"),
            _sample(_embedding(0.92, -0.2), usefulness=0.82, quality_score=0.84, pose_bucket="right"),
        ],
    )

    report = rate_guest_profile(profile, config=config)

    assert "better_frontal" in report.needs
    assert "side_or_three_quarter" not in report.needs


def test_profile_quality_marks_separation_risk_against_other_profiles() -> None:
    config = GuestMemoryConfig(assign_threshold=0.54)
    profile = GuestProfile(
        guest_id="Guest-0001",
        samples=[
            _sample(_embedding(1.0), frame_index=0),
            _sample(_embedding(0.98, 0.05), frame_index=1),
            _sample(_embedding(0.97, -0.05), frame_index=2),
        ],
    )
    other = EmbeddingProfile("South", [_embedding(0.99, 0.02)])

    report = rate_guest_profile(profile, config=config, comparison_profiles=[other])

    assert report.status == "confusion_risk"
    assert report.nearest_other_label == "South"
    assert "more_separation_from_nearest_identity" in report.needs


def test_rate_identity_profiles_cli_reads_enrollment_registry(tmp_path) -> None:
    registry_path = tmp_path / "enrollment_registry.json"
    registry = EnrollmentRegistry(
        {
            "adaface-test": EnrollmentStore(
                [
                    EnrollmentRecord(
                        label="South",
                        embeddings=[_embedding(1.0), _embedding(0.98, 0.05), _embedding(0.97, -0.05)],
                    )
                ],
                embedding_backend="adaface-test",
            )
        }
    )
    registry.save(registry_path)

    result = subprocess.run(
        [
            sys.executable,
            "tools/rate_identity_profiles.py",
            "--enrollment-registry",
            str(registry_path),
            "--guest-memory",
            str(tmp_path / "missing_guest_memory.json"),
            "--include-enrollment",
            "--backend",
            "adaface-test",
            "--label",
            "South",
            "--curate-dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "South:" in result.stdout
    assert "would_keep_count:" in result.stdout
