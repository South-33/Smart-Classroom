from types import SimpleNamespace

import pytest
import torch

from pipeline.passage.experiment.anonymous_neural_orphan_rescue.real_replay import (
    _summary,
    add_frozen_orphans,
    peaks_from_recorded_scores,
)
from pipeline.passage.experiment.anonymous_neural_orphan_rescue.run import (
    RESCUE_DELAY_MS,
    neural_peaks,
)
from pipeline.passage.settlement import SettledEvent


def _scores():
    times = (1000.0, 1100.0, 1200.0, 1300.0, 1400.0)
    # Primary exit has one local peak; overflow and entry stay below threshold.
    p = torch.tensor([
        [[.05, .02], [.08, .04]],
        [[.05, .02], [.42, .04]],
        [[.05, .02], [.84, .04]],
        [[.05, .02], [.25, .04]],
        [[.05, .02], [.05, .04]],
    ], dtype=torch.float64)
    rows = [
        dict(timestamp_ms=t,
             entry_probability=float(p[i, 0, 0]),
             exit_probability=float(p[i, 1, 0]),
             entry_overflow_probability=float(p[i, 0, 1]),
             exit_overflow_probability=float(p[i, 1, 1]))
        for i, t in enumerate(times)
    ]
    return times, p, rows


def test_recorded_score_decoder_mirrors_frozen_neural_peak_contract():
    times, probabilities, rows = _scores()
    thresholds = ((.5, .5), (.5, .5))
    expected = neural_peaks(
        SimpleNamespace(timestamps_ms=torch.tensor(times, dtype=torch.float64)),
        torch.logit(probabilities), thresholds=thresholds, prominence=.1,
    )
    observed = peaks_from_recorded_scores(rows, thresholds=thresholds, prominence=.1)
    assert len(expected) == len(observed) == 1
    assert expected[0][0] == observed[0][0] == 0
    assert expected[0][1].direction == observed[0][1].direction == "exit"
    assert expected[0][1].evidence_timestamp_ms == observed[0][1].evidence_timestamp_ms
    assert expected[0][1].confidence == pytest.approx(observed[0][1].confidence, abs=1e-6)


def test_real_adapter_preserves_baseline_and_delays_qualifying_orphan():
    _, _, rows = _scores()
    runtime = SimpleNamespace(thresholds=((.5, .5), (.5, .5)),
                              peak_prominence=.1, run_id="reviewed-session")
    base = (SettledEvent("reviewed-session", "entry", 500,
                         ("p065",), (0,), "single"),)
    result = add_frozen_orphans(base, rows, runtime)
    assert result[0] == base[0]
    assert len(result) == 2
    assert result[1].direction == "exit"
    assert result[1].emitted_at_ms >= result[1].evidence_timestamps_ms[0] + RESCUE_DELAY_MS
    assert add_frozen_orphans((result[1],), rows, runtime) == (result[1],)


def test_unreviewed_and_false_events_are_not_silently_counted_as_true():
    from collections import Counter
    summary = _summary(Counter(tp=2, fp=1, fn=3, unlabelled_emitted_events=4))
    assert summary["precision"] == pytest.approx(2 / 3)
    assert summary["recall"] == pytest.approx(2 / 5)
    assert summary["unlabelled_emitted_events"] == 4
