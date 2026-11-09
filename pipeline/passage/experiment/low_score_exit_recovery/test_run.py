from pipeline.passage.experiment.low_score_exit_recovery.run import (
    candidate_thresholds, compare,
)


def test_challenger_cannot_lower_entry_thresholds():
    baseline = ((.45, .45), (.55, .35))
    assert candidate_thresholds(baseline, (.35, .25)) == ((.45, .35), (.55, .25))


def test_recall_gain_cannot_override_added_false_exits_or_lost_trues():
    before = {"overall": {"tp": 20, "fp": 4, "exit_tp": 10, "exit_fp": 2}}
    safe = {"overall": {"tp": 22, "fp": 4, "exit_tp": 12, "exit_fp": 2}}
    matches = {"world": {0, 1}}
    events = {"world": ()}
    assert compare(before, safe, matches, matches, events, events)["eligible"]
    assert not compare(before, safe, matches, {"world": {0}}, events, events)["eligible"]
    unsafe = {"overall": {**safe["overall"], "exit_fp": 3}}
    assert not compare(before, unsafe, matches, matches, events, events)["eligible"]
