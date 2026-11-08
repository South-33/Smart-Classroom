from __future__ import annotations

from types import SimpleNamespace

from pipeline.passage.experiment.person_pair_utility import all_pairs
from pipeline.passage.experiment.person_pair_utility import all_pairs_audit
from pipeline.passage.settlement import SettledEvent
from pipeline.passage.training.train import TruthEvent


def test_causal_pair_enumeration_keeps_competing_persons_and_consumed_candidates():
    departure = [(1, 1000., 1), (2, 1200., 1), (3, 4000., 1)]
    arrivals = [(4, 1500., 1), (5, 4500., 1)]
    snapshots = {index: SimpleNamespace(observed_span_ms=900.) for index in range(1, 6)}
    pairs = all_pairs.candidate_pairs(departure, arrivals, snapshots, {4}, max_gap_ms=1600)
    assert pairs == [(1, 4, 1000., 1500.), (2, 4, 1200., 1500.)]
    assert all_pairs.candidate_pairs(departure, arrivals, snapshots, set(), max_gap_ms=1600) == []
    assert all_pairs.candidate_pairs(departure, arrivals, {4: snapshots[4]}, {4}, max_gap_ms=1600) == []


def test_offline_event_utility_requires_additional_nonduplicate_true_exit():
    truth = TruthEvent(world_id='w', family='multi_crossing', actor_id='one',
                       direction='exit', timestamp_ms=1500.)
    example = SimpleNamespace(world_id='w', family='multi_crossing', truth_events=(truth,),
                              observable_event_keys=frozenset({truth.key}))
    row = {'source_edge_id': 1, 'destination_edge_id': 2,
           'first_available_ms': 1600., 'event_time_ms': 1500.}
    baseline = all_pairs._score((), example)
    delta, useful = all_pairs._event_utility(row, (), example, baseline)
    assert useful and delta['tp'] == 1 and delta['fp'] == 0
    prior = SettledEvent(stream_id='w', direction='exit', emitted_at_ms=1600.,
                         evidence_ids=('p065',), evidence_timestamps_ms=(1500.,),
                         settlement='paired')
    baseline = all_pairs._score((prior,), example)
    delta, useful = all_pairs._event_utility(row, (prior,), example, baseline)
    assert not useful and delta['tp'] == 0 and delta['fp'] == 1


def test_summarize_requires_distinct_event_utility_worlds_not_identity_only():
    rows = [
        {'world_id': f'w{i}', 'physical_exit': True, 'ownership': 'same_actor',
         'family': 'multi_crossing', 'already_p065_supported_pair': True,
         'event_utility_positive': False} for i in range(30)
    ]
    rows.extend({
        'world_id': f'neg{i}', 'physical_exit': False, 'ownership': 'different_actors',
        'family': 'multi_crossing', 'already_p065_supported_pair': False,
        'event_utility_positive': False,
    } for i in range(40))
    report = all_pairs.summarize(rows)
    assert report['checks']['identity_positive_worlds']
    assert report['checks']['multi_person_negative_worlds']
    assert not report['checks']['additional_tp_worlds']
    assert not report['sufficient_for_event_utility_trial']


def test_strict_audit_rejects_temporally_matched_wrong_person_and_consumed_pair():
    def row(world, physical, consumed):
        return {'world_id': world, 'event_utility_positive': True,
                'physical_exit': physical, 'already_p065_supported_pair': False,
                'p065_source_consumed': consumed, 'p065_destination_consumed': False}
    report = all_pairs_audit.strict_coverage([
        row('wrong-actor', False, False), row('p065-owned', True, True),
        row('fresh:echo_clean', True, False), row('fresh:echo_ghost', True, False),
    ])
    assert report['event_matcher_positive_without_physical_same_person_exit'] == 1
    assert report['strict_unconsumed_physically_valid_positive_pairs'] == 2
    assert report['strict_positive_physical_worlds'] == 1
    assert not report['strict_additional_event_utility_sufficient']
