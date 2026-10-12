from __future__ import annotations

import pytest

from pipeline.passage.track_sequence import (
    TRACK_STEP_DIM,
    TrackSequenceBuffer,
    TrackSequenceObservation,
    pack_track_step,
)


def _observation(
    timestamp_ms: float,
    *,
    x: int = 100,
    pose: bool = True,
) -> TrackSequenceObservation:
    keypoints = (
        tuple((120.0 + index, 140.0 + index * 2.0, 0.8) for index in range(17))
        if pose
        else None
    )
    return TrackSequenceObservation(
        camera_role="inside",
        timestamp_ms=timestamp_ms,
        bbox=(x, 100, x + 100, 300),
        frame_size=(1920, 1080),
        detection_confidence=0.9,
        pose_keypoints=keypoints,
    )


def test_track_step_is_fixed_width_and_missing_pose_is_masked() -> None:
    with_pose = pack_track_step(_observation(100.0))
    without_pose = pack_track_step(_observation(100.0, pose=False))

    assert len(with_pose) == TRACK_STEP_DIM
    assert len(without_pose) == TRACK_STEP_DIM
    assert any(value > 0.0 for value in with_pose[12:])
    assert without_pose[12:] == (0.0,) * (TRACK_STEP_DIM - 12)


def test_track_history_stays_bounded_after_sustained_input() -> None:
    history = TrackSequenceBuffer(sample_hz=10.0, max_history_seconds=5.0)
    for index in range(30 * 30):
        timestamp_ms = index * (1_000.0 / 30.0)
        history.observe(_observation(timestamp_ms, x=100 + index % 10))

    assert 49 <= len(history) <= 52
    assert len(history) <= history.max_samples
    features = history.tensor()
    assert features.shape == (len(history), TRACK_STEP_DIM)


def test_track_history_samples_at_fixed_rate_not_camera_rate() -> None:
    history = TrackSequenceBuffer(sample_hz=5.0, max_history_seconds=10.0)
    accepted = 0
    for index in range(31):
        accepted += int(history.observe(_observation(index * (1_000.0 / 30.0))))

    assert accepted == 6
    assert len(history) == 6
    assert history.oldest_timestamp_ms == 0.0
    assert history.observations[-1].timestamp_ms == pytest.approx(1_000.0)


def test_track_history_keeps_real_delta_across_irregular_observation_gap() -> None:
    history = TrackSequenceBuffer(sample_hz=10.0, max_history_seconds=5.0)
    assert history.observe(_observation(0.0, x=100))
    assert history.observe(_observation(100.0, x=110))
    assert history.observe(_observation(600.0, x=160))

    features = history.tensor()
    assert features.shape == (3, TRACK_STEP_DIM)
    assert features[1, 11].item() == pytest.approx(0.1)
    assert features[2, 11].item() == pytest.approx(0.5)


def test_timing_feature_distinguishes_multi_second_gaps_within_history() -> None:
    short_gap = pack_track_step(_observation(1_500.0), previous=_observation(0.0))
    long_gap = pack_track_step(_observation(3_500.0), previous=_observation(0.0))

    assert short_gap[11] == pytest.approx(1.5)
    assert long_gap[11] == pytest.approx(3.5)
    assert short_gap[11] != long_gap[11]
