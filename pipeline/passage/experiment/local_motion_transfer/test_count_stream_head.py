"""Narrow physical event peaks must preserve distinct anonymous crossings."""

import numpy as np
import pytest

from pipeline.passage.benchmark.synthetic_actor_credit import credit_events
from pipeline.passage.experiment.local_motion_transfer import count_stream_head as head


def _event(actor: str, direction: str, time_ms: float):
    return dict(actor_id=actor, direction=direction, timestamp_ms=time_ms)


def test_soft_physical_targets_keep_close_same_direction_peaks_separate():
    clock = np.arange(0, 2400, 1000 / 15)
    truth = [_event("one", "entry", 700), _event("two", "entry", 1300)]
    y = head.density_targets(clock, truth)
    assert y.shape == (len(clock), 2)
    assert y[np.argmin(abs(clock-700)), 0] > .9
    assert y[np.argmin(abs(clock-1300)), 0] > .9
    assert y[np.argmin(abs(clock-1000)), 0] < .04
    assert np.array_equal(y[:, 1], np.zeros(len(clock)))


def test_close_pulses_settle_as_two_real_events_not_duration_fragments():
    clock = np.arange(0, 2400, 1000 / 15)
    truth = [_event("one", "entry", 700), _event("two", "entry", 1300)]
    scores = head.density_targets(clock, truth)
    events = head.emit_density(clock, scores, .35, fps=15.)
    assert credit_events(events, truth)["tp"] == 2
    assert len(events) == 2
    assert all(e["emitted_ms"] > e["timestamp_ms"] for e in events)


def test_long_high_episode_produces_one_event_not_many():
    clock = np.arange(0, 3000, 1000 / 15)
    scores = np.zeros((len(clock), 2))
    scores[5:27, 0] = .98
    events = head.emit_density(clock, scores, .35, fps=15.)
    assert len(events) == 1
    assert events[0]["direction"] == "entry"


def test_very_close_opposite_directions_both_count_anonymously():
    clock = np.arange(0, 2400, 1000 / 15)
    truth = [_event("a", "exit", 900), _event("b", "entry", 1100)]
    events = head.emit_density(clock, head.density_targets(clock, truth),
                               .35, fps=15.)
    assert credit_events(events, truth)["tp"] == 2


def test_invalid_feature_clock_rejected():
    with pytest.raises(ValueError, match="two directional"):
        head.emit_density(np.arange(5), np.zeros((5, 1)), .35, fps=15.)


def test_shared_encoder_has_two_outputs_without_second_detector():
    import torch
    model = head.new_model()
    with torch.no_grad():
        assert tuple(model(torch.zeros((2, 12, 32, 8, 8))).shape) == (2, 2)
