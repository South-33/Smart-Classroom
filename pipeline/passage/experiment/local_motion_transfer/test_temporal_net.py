"""Causal event windows cannot see subsequent raw camera frames or identity."""

import numpy as np
import pytest
import torch

from pipeline.passage.benchmark.synthetic_actor_credit import credit_events
from pipeline.passage.experiment.local_motion_transfer.temporal_net import (
    CausalMotionNet, emit, make_windows,
)


def test_window_alignment_and_prefix_causality():
    flow = np.zeros((42, 2, 8, 8, 6), dtype=np.float32)
    flow[4:30, 0, 5, 6, 0] = 4.0
    truth = [{"actor_id": "synthetic", "direction": "entry", "timestamp_ms": 1400.0}]
    windows, times, labels = make_windows(flow, 15., truth)
    assert windows.shape == (11, 12, 32, 8, 8)
    assert times[0] == pytest.approx(1000.0)
    assert times[-1] == pytest.approx(1666.6666667)
    assert labels.sum() > 0
    changed = flow.copy()
    changed[37:] = 10.0
    other, _, _ = make_windows(changed, 15., truth)
    np.testing.assert_array_equal(windows[:6], other[:6])
    with pytest.raises(ValueError, match="invalid"):
        make_windows(flow[:, :1], 15., truth)


def test_small_local_flow_network_output_is_a_single_causal_score():
    model = CausalMotionNet()
    with torch.no_grad():
        value = model(torch.zeros((2, 12, 32, 8, 8)))
    assert value.shape == (2,)
    assert torch.isfinite(value).all()


def test_event_refractory_and_physical_actor_credit():
    times = np.array([1200.0, 1266.667, 1333.333, 3200.0])
    scores = np.array([.8, .9, .7, .8])
    events = emit(times, scores, .75, fps=15.0)
    assert len(events) == 2
    assert all(e["emitted_ms"] > e["timestamp_ms"] for e in events)
    truth = [{"actor_id": "a", "direction": "entry", "timestamp_ms": 1210.0}]
    assert (credit_events(events, truth)["tp"],
            credit_events(events, truth)["fp"]) == (1, 1)
