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


def test_clock_shift_does_not_change_the_same_raw_motion_window():
    rng = np.random.default_rng(2401)
    frames = rng.uniform(0, 2, (44, 2, 8, 8, 6)).astype(np.float32)
    truth = [{"actor_id": "synthetic", "direction": "entry",
              "timestamp_ms": 1600.0}]
    baseline, baseline_times, _ = make_windows(frames, 15.0, truth)
    prefix = np.zeros((7, 2, 8, 8, 6), dtype=np.float32)
    shifted_truth = [{**truth[0], "timestamp_ms": 1600.0 + 7 * 1000 / 15}]
    padded, shifted_times, _ = make_windows(
        np.concatenate((prefix, frames)), 15.0, shifted_truth,
    )
    np.testing.assert_array_equal(baseline, padded[7:])
    np.testing.assert_allclose(
        shifted_times[7:], baseline_times + 7 * 1000 / 15, atol=1e-9,
    )


def test_small_local_flow_network_output_is_a_single_causal_score():
    model = CausalMotionNet()
    with torch.no_grad():
        value = model(torch.zeros((2, 12, 32, 8, 8)))
    assert value.shape == (2,)
    assert torch.isfinite(value).all()


def test_event_refractory_and_physical_actor_credit():
    times = np.array([1200, 1266.667, 1333.333, 1400,
                      3200, 3266.667, 3333.333, 3400], dtype=np.float64)
    scores = np.array([.8, .9, .7, .4, .8, .9, .1, .2])
    events = emit(times, scores, .75, fps=15.0)
    assert len(events) == 2
    assert all(e["emitted_ms"] > e["timestamp_ms"] for e in events)
    truth = [{"actor_id": "a", "direction": "entry", "timestamp_ms": 1210.0}]
    assert (credit_events(events, truth)["tp"],
            credit_events(events, truth)["fp"]) == (1, 1)


def test_unsettled_spikes_and_clips_do_not_claim_physical_crossings():
    times = np.arange(10, dtype=np.float64) * (1000 / 15)
    isolated = np.array([0, 0, .81, .2, 0, 0, 0, 0, 0, 0])
    assert emit(times, isolated, .8, fps=15.0) == []
    unfinished = np.array([0, 0, .9, .94, .93, .96, .92, .9, .88, .87])
    assert emit(times, unfinished, .8, fps=15.0) == []


def test_event_timestamp_uses_last_supported_tick_not_premature_activation():
    times = np.arange(10, dtype=np.float64) * (1000 / 15)
    scores = np.array([0, .92, .99, .98, .96, .82, .2, .1, .1, 0])
    events = emit(times, scores, .8, fps=15.0)
    assert len(events) == 1
    assert events[0]["timestamp_ms"] == pytest.approx(times[5], abs=.000001)
    assert events[0]["emitted_ms"] == pytest.approx(
        times[7] + (16 * 1000 / 15), abs=.000001,
    )
    # The frame that makes the decision is the second quiet frame, not a
    # future sample, and future-only scene changes cannot modify this result.
    assert emit(times[:7], scores[:7], .8, fps=15.0) == []
    assert emit(times[:8], scores[:8], .8, fps=15.0) == events
    changed = scores.copy()
    changed[8:] = .99
    assert emit(times, changed, .8, fps=15.0) == events
