from __future__ import annotations

import pytest
import torch

from smartcampus.passage.track_sequence import (
    DECISION_CONTEXT_DIM,
    DEFAULT_MAX_HISTORY_SECONDS,
    DEFAULT_SAMPLE_HZ,
    PassageRoutedTrackGRU,
    PassageTrackGRU,
    TRACK_STEP_DIM,
    TRACK_STEP_FEATURES,
    TrackSequenceBuffer,
    TrackSequenceObservation,
    passage_crossing_prediction,
    pack_decision_context,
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


def test_timing_feature_distinguishes_multi_second_gaps_within_history() -> None:
    short_gap = pack_track_step(_observation(1_500.0), previous=_observation(0.0))
    long_gap = pack_track_step(_observation(3_500.0), previous=_observation(0.0))

    assert short_gap[11] == pytest.approx(1.5)
    assert long_gap[11] == pytest.approx(3.5)
    assert short_gap[11] != long_gap[11]


def test_buffer_stores_one_observation_history_not_a_duplicate_feature_cache() -> None:
    history = TrackSequenceBuffer()
    history.observe(_observation(0.0))

    assert hasattr(history, "_observations")
    assert not hasattr(history, "_features")


def test_passage_gru_is_small_and_accepts_variable_length_batch() -> None:
    model = PassageTrackGRU(hidden_size=32)
    inputs = torch.zeros((3, 20, TRACK_STEP_DIM), dtype=torch.float32)
    context = torch.tensor(
        [
            pack_decision_context("start"),
            pack_decision_context("end"),
            pack_decision_context("start"),
        ],
        dtype=torch.float32,
    )
    logits = model(
        inputs,
        lengths=torch.tensor([20, 12, 5]),
        decision_context=context,
    )

    assert context.shape == (3, DECISION_CONTEXT_DIM)
    assert logits.shape == (3, 2)
    assert parameter_count(model) == 11_014
    assert hasattr(model, "head")
    assert not hasattr(model, "start_head")
    assert not hasattr(model, "end_head")


def test_separate_boundary_head_can_reinterpret_identical_sequence() -> None:
    model = PassageTrackGRU(hidden_size=32, decision_head="separate_boundary_linear")
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.start_head.bias[:] = torch.tensor([0.0, 2.0])
        model.end_head.bias[:] = torch.tensor([2.0, 0.0])

    identical = torch.zeros((2, 5, TRACK_STEP_DIM), dtype=torch.float32)
    context = torch.tensor(
        [pack_decision_context("start"), pack_decision_context("end")],
        dtype=torch.float32,
    )
    logits = model(identical, decision_context=context)

    assert torch.argmax(logits, dim=1).tolist() == [1, 0]
    assert parameter_count(model) == 11_076
    assert not hasattr(model, "head")
    assert hasattr(model, "start_head")
    assert hasattr(model, "end_head")


def test_boundary_film_head_can_reinterpret_identical_sequence() -> None:
    model = PassageTrackGRU(hidden_size=32, decision_head="boundary_film_linear")
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.context_shift.weight[0, 0] = 1.0
        model.context_shift.weight[0, 1] = -1.0
        model.head.weight[0, 0] = -1.0
        model.head.weight[1, 0] = 1.0

    identical = torch.zeros((2, 5, TRACK_STEP_DIM), dtype=torch.float32)
    context = torch.tensor(
        [pack_decision_context("start"), pack_decision_context("end")],
        dtype=torch.float32,
    )
    logits = model(identical, decision_context=context)

    assert torch.argmax(logits, dim=1).tolist() == [1, 0]
    assert parameter_count(model) == 11_138
    assert hasattr(model, "head")
    assert hasattr(model, "context_scale")
    assert hasattr(model, "context_shift")


def test_routed_gru_uses_specialist_only_for_inside_start() -> None:
    model = PassageRoutedTrackGRU(hidden_size=8)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.base_model.head.bias[:] = torch.tensor([2.0, 0.0])
        model.inside_start_model.head.bias[:] = torch.tensor([0.0, 2.0])

    inputs = torch.zeros((4, 5, TRACK_STEP_DIM), dtype=torch.float32)
    inputs[0:2, :, 0] = 1.0
    inputs[2:4, :, 1] = 1.0
    context = torch.tensor(
        [
            pack_decision_context("start"),
            pack_decision_context("end"),
            pack_decision_context("start"),
            pack_decision_context("end"),
        ],
        dtype=torch.float32,
    )

    logits = model(
        inputs,
        lengths=torch.tensor([5, 4, 3, 2]),
        decision_context=context,
    )

    assert torch.argmax(logits, dim=1).tolist() == [1, 0, 0, 0]


def test_shared_classifier_preserves_not_crossing_on_equal_probabilities() -> None:
    model = PassageTrackGRU()
    assert passage_crossing_prediction(model, 0.5, camera_role="inside", boundary="end") == 0
    assert passage_crossing_prediction(model, 0.5001, camera_role="inside", boundary="end") == 1


def test_routed_gru_applies_selected_threshold_only_to_inside_start() -> None:
    model = PassageRoutedTrackGRU(
        hidden_size=8,
        inside_start_threshold=0.675,
    )

    assert (
        passage_crossing_prediction(
            model,
            0.67,
            camera_role="inside",
            boundary="start",
        )
        == 0
    )
    assert (
        passage_crossing_prediction(
            model,
            0.68,
            camera_role="inside",
            boundary="start",
        )
        == 1
    )
    assert (
        passage_crossing_prediction(
            model,
            0.60,
            camera_role="inside",
            boundary="end",
        )
        == 1
    )
    assert (
        passage_crossing_prediction(
            model,
            0.60,
            camera_role="outside",
            boundary="start",
        )
        == 1
    )


def test_passage_gru_rejects_unknown_decision_head() -> None:
    with pytest.raises(ValueError, match="unsupported passage decision head"):
        PassageTrackGRU(hidden_size=8, decision_head="mystery")


def test_passage_gru_bbox_motion_mode_masks_pose_features() -> None:
    model = PassageTrackGRU(hidden_size=8, feature_mode="bbox_motion")
    first = torch.zeros((1, 3, TRACK_STEP_DIM), dtype=torch.float32)
    second = first.clone()
    pose_indices = [
        index for index, name in enumerate(TRACK_STEP_FEATURES) if name.startswith("pose_")
    ]
    second[:, :, pose_indices] = torch.linspace(
        -0.5,
        1.5,
        steps=3 * len(pose_indices),
    ).reshape(1, 3, len(pose_indices))
    context = torch.tensor([[1.0, 0.0]], dtype=torch.float32)

    assert torch.equal(
        model(first, decision_context=context),
        model(second, decision_context=context),
    )
    assert model.feature_mode == "bbox_motion"


def test_routed_gru_can_mask_pose_only_for_inside_start_specialist() -> None:
    model = PassageRoutedTrackGRU(
        hidden_size=8,
        base_feature_mode="bbox_pose",
        inside_start_feature_mode="bbox_motion",
    )

    assert model.base_model.feature_mode == "bbox_pose"
    assert model.inside_start_model.feature_mode == "bbox_motion"


def test_passage_gru_rejects_unknown_feature_mode() -> None:
    with pytest.raises(ValueError, match="unsupported passage feature mode"):
        PassageTrackGRU(hidden_size=8, feature_mode="mystery")


def test_passage_gru_requires_explicit_lifecycle_context() -> None:
    model = PassageTrackGRU(hidden_size=8)
    inputs = torch.zeros((1, 3, TRACK_STEP_DIM), dtype=torch.float32)

    with pytest.raises(ValueError, match="decision context"):
        model(inputs)
    assert pack_decision_context("start") == (1.0, 0.0)
    assert pack_decision_context("end") == (0.0, 1.0)
    with pytest.raises(ValueError, match="decision boundary"):
        pack_decision_context("middle")


def test_passage_gru_requires_one_boundary_selection_per_sample() -> None:
    model = PassageTrackGRU(hidden_size=8)
    inputs = torch.zeros((1, 3, TRACK_STEP_DIM), dtype=torch.float32)

    with pytest.raises(ValueError, match="exactly one lifecycle boundary"):
        model(inputs, decision_context=torch.tensor([[0.5, 0.5]]))
