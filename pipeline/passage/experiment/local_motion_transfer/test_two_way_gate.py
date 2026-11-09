"""Credit actual settled physical transfers, including simultaneous directions."""

import numpy as np

from pipeline.passage.benchmark.synthetic_actor_credit import credit_events
from pipeline.passage.experiment.local_motion_transfer.two_way_gate import (
    _totals, settled_two_way_events,
)


def test_two_way_settlement_credits_distinct_simultaneous_people():
    clock = np.arange(16, dtype=float) * (1000. / 15)
    entry = np.zeros(len(clock))
    exit = np.zeros(len(clock))
    entry[2:5] = .95
    exit[2:5] = .92
    events = settled_two_way_events(clock, entry, exit, 15.,
                                    entry_threshold=.8, exit_threshold=.35)
    assert len(events) == 2
    assert {e["direction"] for e in events} == {"entry", "exit"}
    truth = [dict(actor_id=e["direction"], direction=e["direction"],
                  timestamp_ms=e["timestamp_ms"]) for e in events]
    assert credit_events(events, truth)["tp"] == 2
    assert credit_events(events, truth[:1])["fp"] == 1


def test_two_way_credit_cannot_reuse_one_event_for_two_people():
    events = [dict(direction="entry", timestamp_ms=2000., emitted_ms=3200.)]
    truth = [dict(actor_id=actor, direction="entry", timestamp_ms=2000.)
             for actor in ("first", "second")]
    row = dict(credit=credit_events(events, truth))
    assert _totals([row]) == {"tp": 1, "fp": 0, "fn": 1}


def test_two_way_reports_direction_conflicts_as_false_events():
    clock = np.arange(16, dtype=float) * (1000. / 15)
    scores = np.zeros(len(clock))
    scores[2:5] = .95
    events = settled_two_way_events(clock, scores, scores, 15.,
                                    entry_threshold=.8, exit_threshold=.35)
    assert credit_events(events, []) == {
        "tp": 0, "fp": 2, "fn": 0, "matched_actors": [],
        "missed_actors": [], "unmatched_events": events,
    }
