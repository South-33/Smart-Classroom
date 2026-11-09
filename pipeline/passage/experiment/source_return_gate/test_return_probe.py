"""The synthetic source-return decision cannot use future frames or actors."""

import numpy as np
import pytest

from pipeline.passage.benchmark.synthetic_actor_credit import credit_events
from pipeline.passage.experiment.source_return_gate.return_probe import (
    anonymous_signals, propose,
)


def _signals(*, source_returns: bool = False):
    outside = np.zeros(60)
    outside[:11] = 8.0
    inside = np.zeros(60)
    additions = np.zeros(60)
    inside[20:] = 12.0
    additions[20] = 8.0
    if source_returns:
        outside[29:36] = 7.0
    return outside, inside, additions


def test_entry_is_credited_once_and_only_after_causal_confirmation():
    signals = _signals()
    events = propose(*signals, fps=15.0)
    assert len(events) == 1
    event = events[0]
    assert event["direction"] == "entry"
    assert 0 <= event["timestamp_ms"] <= event["emitted_ms"]
    assert event["emitted_ms"] - event["timestamp_ms"] < 3000
    physical = [{"actor_id": "actor-0", "direction": "entry",
                 "timestamp_ms": 1200.0}]
    assert credit_events(events, physical)["tp"] == 1
    # A prefix ending before source-return confirmation cannot emit.
    assert propose(*(x[:40] for x in signals), fps=15.0) == []
    assert propose(*(x[:42] for x in signals), fps=15.0) == events


def test_return_and_no_source_departure_both_block_false_events():
    assert propose(*_signals(source_returns=True), fps=15.0) == []
    source, inside, additions = _signals()
    source[:] = 0
    assert propose(source, inside, additions, fps=15.0) == []


def test_earlier_event_unchanged_by_future_frames():
    original = list(_signals())
    before = propose(*original, fps=15.0)
    original[0][47:] = 12.0
    original[1][47:] = 55.0
    original[2][47:] = 42.0
    assert propose(*original, fps=15.0) == before


def test_pixel_union_source_and_arrival_features_are_camera_local():
    values = np.zeros((3, 2, 240, 320), dtype=np.bool_)
    values[0, 0, 0:20, 300:320] = True
    values[1, 1, 20:70, 0:24] = True
    outside, occupied, new = anonymous_signals(values)
    assert outside[0] > 0 and outside[1] == 0
    assert occupied[1] > 0 and new[1] == occupied[1]
    with pytest.raises(ValueError, match="expected timestamped"):
        anonymous_signals(values[:, :1])
