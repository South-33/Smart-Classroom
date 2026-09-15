from __future__ import annotations

import numpy as np
import torch

from pipeline.validation.experiments.passage_research.synthetic_dual_witness_toggle_model import (
    DualCameraWitnessToggleGRU,
    decode_agreed_state_sequences,
    evaluate_model_and_camera_contract,
)
from pipeline.validation.experiments.passage_research.synthetic_scene_event_model import (
    CacheData,
    FeatureConfig,
)
from pipeline.validation.experiments.passage_research.synthetic_scene_toggle_event_model import (
    STATE_TO_INDEX,
)


def _states(*names: str) -> list[int]:
    return [STATE_TO_INDEX[name] for name in names]


def test_dual_witness_model_splits_fixed_camera_feature_halves() -> None:
    model = DualCameraWitnessToggleGRU(input_size=10, hidden_size=4).eval()
    features = torch.randn(2, 7, 10)

    with torch.no_grad():
        inside_logits, outside_logits = model(features)

    assert model.camera_input_size == 5
    assert inside_logits.shape == (2, 7, 5)
    assert outside_logits.shape == (2, 7, 5)


def test_dual_witness_towers_are_independently_causal() -> None:
    torch.manual_seed(43)
    model = DualCameraWitnessToggleGRU(input_size=12, hidden_size=5).eval()
    prefix = torch.randn(1, 8, 12)
    first = torch.cat([prefix, torch.zeros(1, 4, 12)], dim=1)
    second = torch.cat([prefix, torch.randn(1, 4, 12) * 25.0], dim=1)

    with torch.no_grad():
        first_inside, first_outside = model(first)
        second_inside, second_outside = model(second)

    torch.testing.assert_close(first_inside[:, :8], second_inside[:, :8])
    torch.testing.assert_close(first_outside[:, :8], second_outside[:, :8])


def test_hard_agreement_does_not_emit_when_only_one_camera_advances() -> None:
    timestamps = np.asarray([0.0, 100.0, 200.0], dtype=np.float32)

    events = decode_agreed_state_sequences(
        _states("initial", "odd_entry", "odd_entry"),
        _states("initial", "initial", "initial"),
        timestamps,
        decision_delay_ms=0.0,
    )

    assert events == []


def test_hard_agreement_waits_for_lagging_camera_then_emits_once() -> None:
    timestamps = np.asarray([0.0, 100.0, 200.0, 300.0], dtype=np.float32)

    events = decode_agreed_state_sequences(
        _states("initial", "odd_entry", "odd_entry", "odd_entry"),
        _states("initial", "initial", "odd_entry", "odd_entry"),
        timestamps,
        decision_delay_ms=0.0,
    )

    assert events == [
        {"transfer": "B_to_A", "direction": "entry", "timestamp_ms": 200.0}
    ]


def test_hard_agreement_preserves_repeated_same_direction_crossings() -> None:
    timestamps = np.asarray([0.0, 100.0, 200.0, 300.0, 400.0], dtype=np.float32)

    events = decode_agreed_state_sequences(
        _states("initial", "odd_exit", "odd_exit", "even_exit", "even_exit"),
        _states("initial", "odd_exit", "odd_exit", "even_exit", "even_exit"),
        timestamps,
        decision_delay_ms=0.0,
    )

    assert events == [
        {"transfer": "A_to_B", "direction": "exit", "timestamp_ms": 100.0},
        {"transfer": "A_to_B", "direction": "exit", "timestamp_ms": 300.0},
    ]


def test_hard_agreement_rejects_illegal_skipped_parity_state() -> None:
    timestamps = np.asarray([0.0, 100.0, 200.0], dtype=np.float32)

    events = decode_agreed_state_sequences(
        _states("initial", "even_entry", "odd_entry"),
        _states("initial", "even_entry", "odd_entry"),
        timestamps,
        decision_delay_ms=0.0,
    )

    assert events == [
        {"transfer": "B_to_A", "direction": "entry", "timestamp_ms": 200.0}
    ]


def test_combined_evaluator_fails_closed_for_initial_only_dual_witness() -> None:
    config = FeatureConfig(sample_hz=15.0)
    model = DualCameraWitnessToggleGRU(input_size=config.feature_count, hidden_size=5).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    runtime_records = [
        {
            "sample_id": f"world-{index}",
            "runtime": {"fps": 30.0, "frame_count": 61 + 30 * index, "observations": []},
        }
        for index in range(2)
    ]
    label_records = [
        {
            "sample_id": f"world-{index}",
            "labels": {"events": []},
            "diagnostics": {"family": "unit"},
        }
        for index in range(2)
    ]
    cache = CacheData(
        manifest={"cache_order": {"name": "sample_id_sha256_v1"}},
        runtime_records=runtime_records,
        label_records=label_records,
    )

    score, contract = evaluate_model_and_camera_contract(model, cache, config=config)

    assert score["events"]["predicted"] == 0
    assert score["safety"]["unsafe_event_count"] == 0
    assert contract["mismatched_camera_pair"]["events"] == 0
    assert contract["passes"] is True
