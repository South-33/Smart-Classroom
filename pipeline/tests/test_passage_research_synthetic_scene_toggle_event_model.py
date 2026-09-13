from __future__ import annotations

import numpy as np
import torch

from pipeline.validation.experiments.passage_research.synthetic_scene_event_model import FeatureConfig
from pipeline.validation.experiments.passage_research.synthetic_scene_toggle_event_model import (
    STATE_TO_INDEX,
    ToggleSceneGRU,
    build_toggle_targets,
    decode_toggle_events,
)


def test_toggle_targets_keep_repeated_same_direction_events_distinct() -> None:
    config = FeatureConfig(sample_hz=10.0, decision_delay_ms=0.0)
    timestamps = np.asarray([0.0, 100.0, 200.0, 300.0, 400.0], dtype=np.float32)
    labels = {
        "sample_id": "same-direction",
        "labels": {
            "events": [
                {"direction": "entry", "timestamp_ms": 100.0},
                {"direction": "entry", "timestamp_ms": 300.0},
            ]
        },
    }
    targets = build_toggle_targets(timestamps, labels, config=config)
    assert targets.tolist() == [
        STATE_TO_INDEX["initial"],
        STATE_TO_INDEX["odd_entry"],
        STATE_TO_INDEX["odd_entry"],
        STATE_TO_INDEX["even_entry"],
        STATE_TO_INDEX["even_entry"],
    ]


def test_toggle_decoder_emits_only_parity_changes() -> None:
    states = ["initial", "odd_entry", "odd_entry", "even_entry", "even_entry"]
    logits = torch.full((len(states), 5), -10.0)
    for step, state in enumerate(states):
        logits[step, STATE_TO_INDEX[state]] = 10.0
    timestamps = np.asarray([0.0, 100.0, 200.0, 300.0, 400.0], dtype=np.float32)
    assert decode_toggle_events(logits, timestamps, decision_delay_ms=0.0) == [
        {"direction": "entry", "timestamp_ms": 100.0},
        {"direction": "entry", "timestamp_ms": 300.0},
    ]


def test_transition_filter_suppresses_low_confidence_parity_flicker() -> None:
    states = ["initial", "odd_entry", "even_entry", "odd_entry", "even_entry"]
    logits = torch.zeros((len(states), len(STATE_TO_INDEX)))
    for step, state in enumerate(states):
        logits[step, STATE_TO_INDEX[state]] = 10.0 if step < 3 else 0.25
    matrix = np.asarray(
        [
            [0.98, 0.01, 0.01, 0.0, 0.0],
            [0.0, 0.98, 0.0, 0.01, 0.01],
            [0.0, 0.0, 0.98, 0.01, 0.01],
            [0.0, 0.01, 0.01, 0.98, 0.0],
            [0.0, 0.01, 0.01, 0.0, 0.98],
        ],
        dtype=np.float64,
    )
    timestamps = np.asarray([0.0, 100.0, 200.0, 300.0, 400.0], dtype=np.float32)
    assert decode_toggle_events(
        logits,
        timestamps,
        decision_delay_ms=0.0,
        transition_matrix=matrix,
    ) == [
        {"direction": "entry", "timestamp_ms": 100.0},
        {"direction": "entry", "timestamp_ms": 200.0},
    ]


def test_toggle_gru_is_causal() -> None:
    torch.manual_seed(41)
    model = ToggleSceneGRU(input_size=6, hidden_size=5).eval()
    prefix = torch.randn(1, 10, 6)
    first = torch.cat([prefix, torch.zeros(1, 4, 6)], dim=1)
    second = torch.cat([prefix, torch.randn(1, 4, 6) * 30.0], dim=1)
    with torch.no_grad():
        first_logits = model(first)
        second_logits = model(second)
    torch.testing.assert_close(first_logits[:, :10], second_logits[:, :10])
