from __future__ import annotations

import pytest
import torch

from smartcampus.passage.track_sequence import (
    DEFAULT_MAX_HISTORY_SECONDS,
    DEFAULT_SAMPLE_HZ,
    PassageTrackGRU,
    TRACK_STEP_DIM,
    TrackSequenceBuffer,
    TrackSequenceObservation,
    pack_track_step,
    parameter_count,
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


def test_track_history_stays_bounded_even_for_fifteen_minute_track() -> None:
    history = TrackSequenceBuffer()
    for index in range(15 * 60 * 30):
        timestamp_ms = index * (1_000.0 / 30.0)
        history.observe(_observation(timestamp_ms, x=100 + index % 10))

    assert DEFAULT_SAMPLE_HZ == 10.0
    assert DEFAULT_MAX_HISTORY_SECONDS == 5.0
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
    assert history.latest_timestamp_ms == pytest.approx(1_000.0)


def test_track_history_keeps_real_delta_across_irregular_observation_gap() -> None:
    history = TrackSequenceBuffer(sample_hz=10.0, max_history_seconds=5.0)
    assert history.observe(_observation(0.0, x=100))
    assert history.observe(_observation(100.0, x=110))
    assert history.observe(_observation(600.0, x=160))

    features = history.tensor()
    assert features.shape == (3, TRACK_STEP_DIM)
    assert features[1, 11].item() == pytest.approx(0.1)
    assert features[2, 11].item() == pytest.approx(0.5)


def test_track_history_preserves_real_gap_without_fake_timesteps() -> None:
    history = TrackSequenceBuffer(sample_hz=10.0, max_history_seconds=5.0)
    assert history.observe(_observation(0.0))
    assert history.observe(_observation(100.0, x=105))
    assert history.observe(_observation(500.0, x=125))

    features = history.features()
    assert len(features) == 3
    assert features[-1][11] == pytest.approx(0.4)


def test_buffer_stores_one_observation_history_not_a_duplicate_feature_cache() -> None:
    history = TrackSequenceBuffer()
    history.observe(_observation(0.0))

    assert hasattr(history, "_observations")
    assert not hasattr(history, "_features")


def test_passage_gru_is_small_and_accepts_variable_length_batch() -> None:
    model = PassageTrackGRU(hidden_size=32)
    inputs = torch.zeros((3, 20, TRACK_STEP_DIM), dtype=torch.float32)
    logits = model(inputs, lengths=torch.tensor([20, 12, 5]))

    assert logits.shape == (3, 2)
    assert parameter_count(model) < 20_000
