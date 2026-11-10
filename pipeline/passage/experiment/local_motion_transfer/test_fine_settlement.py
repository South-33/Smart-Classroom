"""Count distinct anonymous temporal pulses without track or actor identity."""

import numpy as np
import pytest

from pipeline.passage.benchmark.synthetic_actor_credit import credit_events
from pipeline.passage.experiment.local_motion_transfer import fine_settlement


def test_separated_same_direction_pulses_count_twice_without_duplication():
    times = np.arange(0, 2400, 1000/15)
    entry = np.zeros(len(times))
    entry[9:13] = .99
    entry[21:25] = .99
    exit = np.zeros(len(times))
    events = fine_settlement.settle_both(
        times, entry, exit, 15., entry_threshold=.95, exit_threshold=.95)
    truth = [dict(actor_id="first", direction="entry", timestamp_ms=800.),
             dict(actor_id="second", direction="entry", timestamp_ms=1600.)]
    assert len(events) == 2
    assert credit_events(events, truth)["tp"] == 2


def test_long_one_person_episode_does_not_produce_track_fragments():
    times = np.arange(0, 3000, 1000/15)
    entry = np.zeros(len(times))
    entry[7:30] = .99
    assert len(fine_settlement.settle_direction(times, entry, .95, 15., "entry")) == 1


def test_short_reacquisition_inside_refractory_does_not_double_count():
    times = np.arange(0, 3000, 1000/15)
    entry = np.zeros(len(times))
    entry[9:13] = .99
    entry[15:19] = .99
    assert len(fine_settlement.settle_direction(times, entry, .95, 15., "entry")) == 1


def test_opposite_direction_pulses_can_both_settle_without_identity_matching():
    times = np.arange(0, 3000, 1000/15)
    scores = np.zeros(len(times))
    scores[10:14] = .99
    events = fine_settlement.settle_both(
        times,scores,scores,15.,entry_threshold=.95,exit_threshold=.95)
    assert {e["direction"] for e in events} == {"entry","exit"}
    assert len(events) == 2


def test_immutable_gate_refuses_to_reopen_existing_score(tmp_path):
    target = tmp_path / "saved.json"
    target.write_text("previously opened",encoding="utf-8")
    with pytest.raises(FileExistsError,match="may not be overwritten"):
        fine_settlement.score(tmp_path/"missing-plan",tmp_path/"missing-source",
                              tmp_path/"coarse",tmp_path/"fine",tmp_path/"model",target)
