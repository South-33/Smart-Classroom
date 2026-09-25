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


def test_passage_gru_encode_path_matches_forward_logits() -> None:
    model = PassageTrackGRU(hidden_size=16, decision_head="boundary_film_linear")
    inputs = torch.randn((3, 9, TRACK_STEP_DIM), dtype=torch.float32)
    lengths = torch.tensor([9, 6, 4])
    context = torch.tensor(
        [
            pack_decision_context("start"),
            pack_decision_context("end"),
            pack_decision_context("start"),
        ],
        dtype=torch.float32,
    )

    direct = model(inputs, lengths=lengths, decision_context=context)
    encoded = model.encode(inputs, lengths=lengths)
    split = model.logits_from_encoded(encoded, decision_context=context)

    assert encoded.shape == (3, 16)
    assert torch.equal(direct, split)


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


def test_boundary_film_mlp_can_reinterpret_identical_sequence() -> None:
    model = PassageTrackGRU(hidden_size=32, decision_head="boundary_film_mlp")
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.context_shift.weight[0, 0] = 1.0
        model.context_shift.weight[0, 1] = -1.0
        model.head[0].weight[0, 0] = 1.0
        model.head[2].weight[0, 0] = -1.0
        model.head[2].weight[1, 0] = 1.0

    identical = torch.zeros((2, 5, TRACK_STEP_DIM), dtype=torch.float32)
    context = torch.tensor(
        [pack_decision_context("start"), pack_decision_context("end")],
        dtype=torch.float32,
    )
    logits = model(identical, decision_context=context)

    assert torch.argmax(logits, dim=1).tolist() == [1, 0]
    assert model.head_hidden_size == 32
    assert isinstance(model.head, torch.nn.Sequential)
    assert parameter_count(model) > 11_138


def test_boundary_film_bottleneck_mlp_keeps_small_nonlinear_readout() -> None:
    model = PassageTrackGRU(
        hidden_size=512,
        decision_head="boundary_film_bottleneck_mlp",
    )

    assert model.head_hidden_size == 32
    assert model.head[0].in_features == 512
    assert model.head[0].out_features == 32
    assert model.head[2].in_features == 32
    assert model.head[2].out_features == 2


def test_boundary_scalar_film_mlp_broadcasts_lifecycle_conditioning() -> None:
    model = PassageTrackGRU(
        hidden_size=32,
        decision_head="boundary_scalar_film_mlp",
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.context_shift.weight[0, 0] = 1.0
        model.context_shift.weight[0, 1] = -1.0
        model.head[0].weight[0, 0] = 1.0
        model.head[2].weight[0, 0] = -1.0
        model.head[2].weight[1, 0] = 1.0

    identical = torch.zeros((2, 5, TRACK_STEP_DIM), dtype=torch.float32)
    context = torch.tensor(
        [pack_decision_context("start"), pack_decision_context("end")],
        dtype=torch.float32,
    )
    logits = model(identical, decision_context=context)

    assert torch.argmax(logits, dim=1).tolist() == [1, 0]
    assert model.context_scale.out_features == 1
    assert model.context_shift.out_features == 1
    assert model.head_hidden_size == 32


def test_boundary_late_film_mlp_conditions_compact_shared_readout() -> None:
    model = PassageTrackGRU(hidden_size=32, decision_head="boundary_late_film_mlp")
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
    assert model.head_hidden_size == 32
    assert isinstance(model.pre_head, torch.nn.Sequential)
    assert model.context_scale.out_features == 32
    assert model.context_shift.out_features == 32


def test_boundary_film_separate_mlp_starts_shared_then_routes_by_boundary() -> None:
    model = PassageTrackGRU(
        hidden_size=32,
        decision_head="boundary_film_separate_mlp",
    )
    assert all(
        torch.equal(start, end)
        for start, end in zip(
            model.start_head.state_dict().values(),
            model.end_head.state_dict().values(),
            strict=True,
        )
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.start_head[-1].bias[:] = torch.tensor([0.0, 2.0])
        model.end_head[-1].bias[:] = torch.tensor([2.0, 0.0])

    identical = torch.zeros((2, 5, TRACK_STEP_DIM), dtype=torch.float32)
    context = torch.tensor(
        [pack_decision_context("start"), pack_decision_context("end")],
        dtype=torch.float32,
    )
    logits = model(identical, decision_context=context)

    assert torch.argmax(logits, dim=1).tolist() == [1, 0]
    assert model.head_hidden_size == 32
    assert isinstance(model.start_head, torch.nn.Sequential)
    assert isinstance(model.end_head, torch.nn.Sequential)
    assert parameter_count(model) > parameter_count(
        PassageTrackGRU(hidden_size=32, decision_head="boundary_film_mlp")
    )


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


def test_passage_gru_bbox_relative_pose_ignores_constant_absolute_bbox_offsets() -> None:
    torch.manual_seed(19)
    model = PassageTrackGRU(hidden_size=8, feature_mode="bbox_relative_pose")
    model.eval()
    first = torch.randn((2, 5, TRACK_STEP_DIM), dtype=torch.float32)
    second = first.clone()
    for name, offset in {
        "bbox_center_x": 0.25,
        "bbox_center_y": -0.15,
        "bbox_width": 0.08,
        "bbox_height": 0.12,
        "bbox_bottom": -0.05,
    }.items():
        second[:, :, TRACK_STEP_FEATURES.index(name)] += offset
    context = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    lengths = torch.tensor([5, 4], dtype=torch.long)

    with torch.inference_mode():
        first_logits = model(first, lengths, decision_context=context)
        second_logits = model(second, lengths, decision_context=context)

    assert torch.allclose(first_logits, second_logits, atol=1e-6, rtol=0.0)
    assert model.feature_mode == "bbox_relative_pose"


def test_passage_gru_bbox_relative_x_pose_only_removes_horizontal_offset() -> None:
    model = PassageTrackGRU(hidden_size=8, feature_mode="bbox_relative_x_pose")
    model.eval()
    base = torch.zeros((1, 3, TRACK_STEP_DIM), dtype=torch.float32)
    center_x = TRACK_STEP_FEATURES.index("bbox_center_x")
    center_y = TRACK_STEP_FEATURES.index("bbox_center_y")
    base[0, :, center_x] = torch.tensor([0.2, 0.3, 0.4])
    base[0, :, center_y] = torch.tensor([0.2, 0.3, 0.4])
    shifted_x = base.clone()
    shifted_x[0, :, center_x] += 0.25
    shifted_y = base.clone()
    shifted_y[0, :, center_y] += 0.25
    context = torch.tensor([[1.0, 0.0]], dtype=torch.float32)

    with torch.inference_mode():
        encoded_base = model.encode(base, decision_context=context)
        encoded_shifted_x = model.encode(shifted_x, decision_context=context)
        encoded_shifted_y = model.encode(shifted_y, decision_context=context)

    torch.testing.assert_close(encoded_base, encoded_shifted_x)
    assert not torch.allclose(encoded_base, encoded_shifted_y)
    assert model.feature_mode == "bbox_relative_x_pose"


def test_passage_gru_factorized_x_pose_separates_motion_from_absolute_x() -> None:
    model = PassageTrackGRU(hidden_size=8, feature_mode="bbox_factorized_x_pose")
    model.eval()
    base = torch.zeros((1, 3, TRACK_STEP_DIM), dtype=torch.float32)
    center_x = TRACK_STEP_FEATURES.index("bbox_center_x")
    base[0, :, center_x] = torch.tensor([0.2, 0.3, 0.4])
    shifted = base.clone()
    shifted[0, :, center_x] += 0.25
    context = torch.tensor([[1.0, 0.0]], dtype=torch.float32)

    with torch.inference_mode():
        encoded_base = model.encode(base, decision_context=context)
        encoded_shifted = model.encode(shifted, decision_context=context)

    assert model.encoded_size == 9
    torch.testing.assert_close(encoded_base[:, :-1], encoded_shifted[:, :-1])
    torch.testing.assert_close(encoded_base[:, -1], torch.tensor([0.2]))
    torch.testing.assert_close(encoded_shifted[:, -1], torch.tensor([0.45]))


def test_passage_gru_factorized_last_x_pose_uses_last_valid_absolute_x() -> None:
    model = PassageTrackGRU(
        hidden_size=8,
        feature_mode="bbox_factorized_last_x_pose",
    ).eval()
    sequences = torch.zeros((2, 4, TRACK_STEP_DIM), dtype=torch.float32)
    center_x = TRACK_STEP_FEATURES.index("bbox_center_x")
    sequences[0, :, center_x] = torch.tensor([0.1, 0.2, 0.3, 0.9])
    sequences[1, :, center_x] = torch.tensor([0.4, 0.5, 0.6, 0.7])
    lengths = torch.tensor([3, 4], dtype=torch.long)
    context = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)

    with torch.inference_mode():
        encoded = model.encode(
            sequences,
            lengths,
            decision_context=context,
        )

    assert model.encoded_size == 9
    torch.testing.assert_close(encoded[:, -1], torch.tensor([0.3, 0.7]))


def test_passage_gru_factorized_x_pose_requires_last_pooling() -> None:
    with pytest.raises(ValueError, match="factorized horizontal geometry"):
        PassageTrackGRU(
            hidden_size=8,
            feature_mode="bbox_factorized_x_pose",
            sequence_pooling="phase3",
        )


def test_passage_gru_factorized_x_pose_bottleneck_compresses_pose_before_gru() -> None:
    model = PassageTrackGRU(
        hidden_size=512,
        feature_mode="bbox_factorized_x_pose_bottleneck",
    )

    assert model.pose_bottleneck_size == 16
    assert isinstance(model.pose_encoder, torch.nn.Sequential)
    assert model.pose_encoder[0].in_features == 68
    assert model.pose_encoder[0].out_features == 16
    assert model.gru.input_size == 28
    assert model.encoded_size == 513


def test_passage_gru_factorized_x_pose_bottleneck_keeps_absolute_x_outside_recurrence() -> None:
    model = PassageTrackGRU(
        hidden_size=8,
        feature_mode="bbox_factorized_x_pose_bottleneck",
    ).eval()
    base = torch.zeros((1, 3, TRACK_STEP_DIM), dtype=torch.float32)
    center_x = TRACK_STEP_FEATURES.index("bbox_center_x")
    base[0, :, center_x] = torch.tensor([0.2, 0.3, 0.4])
    shifted = base.clone()
    shifted[0, :, center_x] += 0.25
    context = torch.tensor([[1.0, 0.0]], dtype=torch.float32)

    with torch.inference_mode():
        encoded_base = model.encode(base, decision_context=context)
        encoded_shifted = model.encode(shifted, decision_context=context)

    torch.testing.assert_close(encoded_base[:, :-1], encoded_shifted[:, :-1])
    torch.testing.assert_close(encoded_base[:, -1], torch.tensor([0.2]))
    torch.testing.assert_close(encoded_shifted[:, -1], torch.tensor([0.45]))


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


def test_phase3_sequence_pooling_exposes_early_middle_late_hidden_states() -> None:
    model = PassageTrackGRU(
        hidden_size=8,
        decision_head="boundary_film_linear",
        sequence_pooling="phase3",
    )
    inputs = torch.randn((2, 9, TRACK_STEP_DIM), dtype=torch.float32)
    lengths = torch.tensor([9, 5])
    context = torch.tensor(
        [pack_decision_context("start"), pack_decision_context("end")],
        dtype=torch.float32,
    )

    encoded = model.encode(inputs, lengths)
    logits = model(inputs, lengths, decision_context=context)

    assert encoded.shape == (2, 24)
    assert logits.shape == (2, 2)
    assert model.encoded_size == 24
    assert model.sequence_pooling == "phase3"
    assert parameter_count(model) < 3_000


def test_summary3_residual_uses_raw_first_middle_last_without_gru_compression() -> None:
    model = PassageTrackGRU(
        hidden_size=TRACK_STEP_DIM * 3,
        decision_head="boundary_film_linear",
        sequence_pooling="summary3_residual",
    )
    assert model.summary_encoder is not None
    projection = model.summary_encoder[0]
    assert isinstance(projection, torch.nn.Linear)
    with torch.no_grad():
        projection.weight.copy_(torch.eye(TRACK_STEP_DIM * 3))
        projection.bias.zero_()
    inputs = torch.arange(
        5 * TRACK_STEP_DIM,
        dtype=torch.float32,
    ).reshape(1, 5, TRACK_STEP_DIM) / 100.0

    encoded = model.encode(inputs, torch.tensor([5]))
    expected_summary = torch.cat(
        (
            inputs[0, 4],
            inputs[0, 0] - inputs[0, 4],
            inputs[0, 2] - inputs[0, 4],
        )
    )

    assert torch.allclose(encoded[0], torch.tanh(expected_summary))
    assert all(not parameter.requires_grad for parameter in model.gru.parameters())
    assert all(parameter.requires_grad for parameter in model.summary_encoder.parameters())


def test_summary3_residual_ignores_padding_after_true_length() -> None:
    model = PassageTrackGRU(
        hidden_size=8,
        decision_head="boundary_film_linear",
        sequence_pooling="summary3_residual",
    )
    inputs = torch.randn((2, 7, TRACK_STEP_DIM), dtype=torch.float32)
    lengths = torch.tensor([7, 4])
    original = model.encode(inputs, lengths)
    changed = inputs.clone()
    changed[1, 4:] = 1_000.0

    assert torch.equal(original, model.encode(changed, lengths))


def test_passage_gru_rejects_unknown_sequence_pooling() -> None:
    with pytest.raises(ValueError, match="unsupported passage sequence pooling"):
        PassageTrackGRU(hidden_size=8, sequence_pooling="mystery")


def test_bidirectional_gru_encodes_complete_observed_history_without_changing_head_width() -> None:
    model = PassageTrackGRU(
        hidden_size=32,
        decision_head="boundary_film_linear",
        encoder_direction="bidirectional",
    )
    inputs = torch.randn((2, 9, TRACK_STEP_DIM), dtype=torch.float32)
    lengths = torch.tensor([9, 5])
    context = torch.tensor(
        [pack_decision_context("start"), pack_decision_context("end")],
        dtype=torch.float32,
    )

    encoded = model.encode(inputs, lengths)
    logits = model(inputs, lengths, decision_context=context)

    assert encoded.shape == (2, 64)
    assert logits.shape == (2, 2)
    assert model.encoded_size == 64
    assert model.encoder_direction == "bidirectional"
    assert parameter_count(model) < 25_000


def test_bidirectional_gru_rejects_phase_pooling() -> None:
    with pytest.raises(ValueError, match="requires last pooling"):
        PassageTrackGRU(
            hidden_size=8,
            sequence_pooling="phase3",
            encoder_direction="bidirectional",
        )


def test_passage_gru_rejects_unknown_encoder_direction() -> None:
    with pytest.raises(ValueError, match="unsupported passage encoder direction"):
        PassageTrackGRU(hidden_size=8, encoder_direction="mystery")


def test_passage_gru_can_condition_encoder_on_lifecycle_boundary() -> None:
    model = PassageTrackGRU(
        hidden_size=8,
        encoder_boundary_conditioning="append",
    )
    inputs = torch.zeros((2, 5, TRACK_STEP_DIM), dtype=torch.float32)
    lengths = torch.tensor([5, 5])
    context = torch.tensor(
        [pack_decision_context("start"), pack_decision_context("end")],
        dtype=torch.float32,
    )

    encoded = model.encode(inputs, lengths, decision_context=context)

    assert encoded.shape == (2, 8)
    assert model.encoder_boundary_conditioning == "append"
    assert model.gru.input_size == TRACK_STEP_DIM + DECISION_CONTEXT_DIM
    assert not torch.equal(encoded[0], encoded[1])


def test_encoder_boundary_conditioning_requires_context() -> None:
    model = PassageTrackGRU(hidden_size=8, encoder_boundary_conditioning="append")
    inputs = torch.zeros((1, 3, TRACK_STEP_DIM), dtype=torch.float32)

    with pytest.raises(ValueError, match="requires lifecycle decision context"):
        model.encode(inputs)


def test_passage_gru_rejects_unknown_encoder_boundary_conditioning() -> None:
    with pytest.raises(
        ValueError, match="unsupported passage encoder boundary conditioning"
    ):
        PassageTrackGRU(hidden_size=8, encoder_boundary_conditioning="mystery")


def test_passage_gru_supports_layernorm_input_conditioning() -> None:
    model = PassageTrackGRU(hidden_size=8, input_normalization="layernorm")
    inputs = torch.randn((2, 5, TRACK_STEP_DIM), dtype=torch.float32)

    normalized = model.input_norm(inputs)

    assert model.input_normalization == "layernorm"
    assert isinstance(model.input_norm, torch.nn.LayerNorm)
    assert torch.allclose(normalized.mean(dim=-1), torch.zeros((2, 5)), atol=1e-5)


def test_passage_gru_rejects_unknown_input_normalization() -> None:
    with pytest.raises(ValueError, match="unsupported passage input normalization"):
        PassageTrackGRU(hidden_size=8, input_normalization="mystery")


def test_passage_gru_supports_layernorm_encoded_conditioning() -> None:
    model = PassageTrackGRU(hidden_size=8, encoded_normalization="layernorm")
    encoded = torch.randn((3, 8), dtype=torch.float32)

    normalized = model.encoded_norm(encoded)

    assert model.encoded_normalization == "layernorm"
    assert isinstance(model.encoded_norm, torch.nn.LayerNorm)
    assert torch.allclose(normalized.mean(dim=-1), torch.zeros(3), atol=1e-5)


def test_passage_gru_rejects_unknown_encoded_normalization() -> None:
    with pytest.raises(ValueError, match="unsupported passage encoded normalization"):
        PassageTrackGRU(hidden_size=8, encoded_normalization="mystery")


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
