"""Synthetic physical actor-event credit is independent of detector machinery."""

from pipeline.passage.benchmark.synthetic_actor_credit import credit_events


def test_close_truths_are_credited_to_distinct_physical_actors():
    truth = [
        {'actor_id': 'target', 'direction': 'exit', 'timestamp_ms': 2998.0},
        {'actor_id': 'companion', 'direction': 'exit', 'timestamp_ms': 3548.0},
    ]
    result = credit_events([{'direction': 'exit', 'timestamp_ms': 3500.0}], truth)
    assert result['tp'] == 1
    assert result['fp'] == 0
    assert result['fn'] == 1
    assert result['matched_actors'][0]['physical_actor'] == 'companion'
    assert result['missed_actors'] == ['target']


def test_alias_negative_does_not_get_free_true_crossing_credit():
    result = credit_events([{'direction': 'entry', 'timestamp_ms': 3000.0}], [])
    assert (result['tp'], result['fp'], result['fn']) == (0, 1, 0)


def test_wrong_direction_and_out_of_window_emissions_are_false():
    truth = [{'actor_id': 'person', 'direction': 'entry', 'timestamp_ms': 2998.0}]
    events = [
        {'direction': 'exit', 'timestamp_ms': 3000.0},
        {'direction': 'entry', 'timestamp_ms': 3400.0},
    ]
    result = credit_events(events, truth)
    assert (result['tp'], result['fp'], result['fn']) == (0, 2, 1)
