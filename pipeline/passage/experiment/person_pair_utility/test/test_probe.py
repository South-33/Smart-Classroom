from __future__ import annotations

from types import SimpleNamespace

from pipeline.passage.experiment.person_pair_utility import probe
from pipeline.passage.experiment.person_pair_utility import audit


def _label(track, frame, actor, *, slot='inside'):
    return {
        'slot_id': slot, 'local_track_id': track, 'frame_index': frame,
        'timestamp_ms': float(frame * 100), 'actor_id': actor,
    }


def test_synthetic_actor_lookup_requires_nearby_unambiguous_label():
    labels = [_label(5, 10, 'one'), _label(5, 60, 'two')]
    assert probe._actor_at_snapshot(labels, slot_id='inside', track_id=5,
                                     timestamp_ms=1010, tolerance_ms=175) == 'one'
    assert probe._actor_at_snapshot(labels, slot_id='inside', track_id=5,
                                     timestamp_ms=2500, tolerance_ms=175) is None
    assert probe._actor_at_snapshot(labels, slot_id='outside', track_id=5,
                                     timestamp_ms=1010, tolerance_ms=175) is None
    labels += [_label(5, 10, 'different')]
    assert probe._actor_at_snapshot(labels, slot_id='inside', track_id=5,
                                     timestamp_ms=1000, tolerance_ms=175) is None


def test_physical_exit_label_is_separate_from_ownership_and_event_prediction():
    labels = [_label(4, 10, 'a'), _label(8, 11, 'a', slot='outside')]
    row = {
        'source_slot_id': 'inside', 'source_track_id': 4, 'src_snapshot_time_ms': 1000.,
        'destination_slot_id': 'outside', 'destination_track_id': 8,
        'dst_snapshot_time_ms': 1100., 'event_time_ms': 1080.,
    }
    assert probe._annotate(row, labels, [SimpleNamespace(
        actor_id='a', direction='exit', timestamp_ms=1150,
    )])['physical_exit'] is True
    assert probe._annotate(row, labels, [])['physical_exit'] is False
    unrelated = [_label(4, 10, 'a'), _label(8, 11, 'b', slot='outside')]
    assert probe._annotate(row, unrelated, [])['ownership'] == 'different_actors'
    assert probe._annotate(row, [], [])['physical_exit'] is None


def test_census_counts_independent_worlds_and_multi_person_negatives():
    def proposal(world, family, positive):
        return {'world_id': world, 'family': family, 'emitted': True,
                'physical_exit': positive, 'ownership': 'same_actor' if positive else 'different_actors'}
    rows = [proposal('one', 'echo_local_double_exit_clean', True)] * 10
    rows += [proposal('two', 'multi_crossing', False)] * 10
    rows += [{'world_id': 'three', 'family': 'multi_crossing', 'emitted': True,
              'physical_exit': None, 'ownership': 'unknown'}]
    outcome = probe._census(rows)
    assert outcome['physical_exit_pairs'] == 10
    assert outcome['distinct_physical_exit_worlds'] == 1
    assert outcome['known_multi_person_negative_pairs'] == 10
    assert outcome['unknown_ownership_proposals'] == 1
    assert not outcome['sufficient_for_model_training']


def test_coverage_does_not_double_count_clean_and_ghost_arms():
    def row(world, arm, family, positive):
        return {'world_id': world + ':echo_' + arm, 'family': family,
                'emitted': True, 'physical_exit': positive}
    records = [row('w1', arm, f'echo_local_double_exit_{arm}', True)
               for arm in ('clean', 'ghost')]
    records += [row('w2', arm, f'echo_local_double_exit_{arm}', True)
                for arm in ('clean', 'ghost')]
    records += [{'world_id': 'hard-one', 'family': 'multi_crossing',
                 'emitted': True, 'physical_exit': False} for _ in range(30)]
    report = audit.coverage(records)
    assert report['physical_exit_positive_worlds'] == 2
    assert report['duplicated_positive_worlds_across_arms'] == 2
    assert report['multi_person_negative_physical_worlds'] == 1
    assert not report['sufficient_for_identity_pretraining_only']
