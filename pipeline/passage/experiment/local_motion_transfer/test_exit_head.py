"""Exit head must learn real reverse transfers, not reuse entry labels."""

import json

import numpy as np
import pytest

from pipeline.passage.benchmark.synthetic_actor_credit import credit_events
from pipeline.passage.experiment.local_motion_transfer.exit_head import (
    _load, exit_events, exit_targets, evaluate,
)
from pipeline.passage.experiment.local_motion_transfer.temporal_net import Scene


def test_exit_targets_ignore_true_entries_at_same_source_timestamp():
    times = np.array([1000., 1100., 1200., 1300., 1400.])
    event = [{"actor_id": "a", "direction": "exit", "timestamp_ms": 1200.}]
    assert exit_targets(times, event).sum() == 5  # radius 200 ms inclusive
    assert exit_targets(times, [{**event[0], "direction": "entry"}]).sum() == 0
    assert exit_targets(times, []).sum() == 0


def test_exit_decision_preserves_causal_settlement_clock():
    clock = np.arange(10) * 1000. / 15
    posterior = np.array([0., .94, .96, .93, .1, .1, 0, 0, 0, 0])
    events = exit_events(clock, posterior, .8, fps=15.)
    assert len(events) == 1
    assert events[0]["direction"] == "exit"
    assert events[0]["emitted_ms"] > events[0]["timestamp_ms"]
    assert exit_events(clock[:5], posterior[:5], .8, fps=15.) == []
    truth = [{"actor_id": "person", "direction": "exit",
              "timestamp_ms": events[0]["timestamp_ms"]}]
    assert credit_events(events, truth)["tp"] == 1
    assert credit_events(events, [{**truth[0], "direction": "entry"}])["fp"] == 1


def test_complete_scene_credit_rejects_opposite_direction_and_retreat():
    clock = np.arange(10) * 1000. / 15
    posterior = np.array([0., .94, .96, .93, .1, .1, 0, 0, 0, 0])
    empty = np.zeros((10, 12, 32, 8, 8), dtype=np.float32)
    fake = [dict(actor_id="other", direction="entry", timestamp_ms=clock[3])]
    entry_scene = Scene("test-entry", "control", "testsha", "train", 15., fake,
                        empty, clock, exit_targets(clock, fake))
    result = evaluate([(entry_scene, posterior)], .8)
    assert result["counts"] == {"tp": 0, "fp": 1, "fn": 0}
    assert result["rows"][0]["scored_exit_truth"] == []


def test_fresh_holdout_rejected_before_decompressing_model_inputs(tmp_path):
    source = tmp_path / "future-physical-source.json"
    source.write_text("{}", encoding="utf-8")
    tape = tmp_path / "future-tape"
    tape.mkdir()
    (tape / "manifest.json").write_text(
        json.dumps({"split": "holdout"}), encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must not be loaded"):
        _load([(source, tape)], source, "develop")
    # Metadata inspection did not require a motion NPZ or other source pixels.
