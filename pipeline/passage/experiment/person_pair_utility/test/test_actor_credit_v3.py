"""New training worlds cannot leak physical actor truth into P065 inference."""

from __future__ import annotations

from types import SimpleNamespace

from pipeline.passage.experiment.person_pair_utility import actor_credit_v3 as v3


def test_new_train_seed_and_worlds_do_not_reuse_consumed_v1():
    assert v3.PROTOCOL['local_seed'] != v3.probe.PROTOCOL['train_seed']
    assert v3.PROTOCOL['multi_seed'] != v3.probe.PROTOCOL['broad_seed']
    assert v3.TRAIN_PREFIX.startswith('person-pair-credit-v3-train')
    assert v3.CONTRACT.training_world_prefix == v3.TRAIN_PREFIX
    assert v3.PROTOCOL['validation_generated'] is False
    assert v3.PROTOCOL['independent_generated'] is False


def test_physical_actors_only_enter_offline_credit_not_counterfactual(monkeypatch):
    item = {
        'world_id': v3.TRAIN_PREFIX + '-multi_crossing-0001',
        'source_edge_id': 1, 'destination_edge_id': 2,
        'first_available_ms': 2000, 'event_time_ms': 800,
        'source_slot_id': 'inside', 'source_track_id': 31,
        'src_snapshot_time_ms': 750.0,
        'destination_slot_id': 'outside', 'destination_track_id': 44,
        'dst_snapshot_time_ms': 900.0,
    }
    def actor(labels, *, slot_id, **_kwargs):
        return 'person-correct' if slot_id == 'inside' else 'person-correct'

    monkeypatch.setattr(v3.probe, '_actor_at_snapshot', actor)
    monkeypatch.setattr(v3, '_match_events_to_truth',
                        lambda *args, **kwargs: ([(0, 0)], (), ()))
    example = SimpleNamespace(
        world_id=item['world_id'],
        truth_events=(SimpleNamespace(actor_id='person-correct'),),
    )
    counted = v3._credit(item, (), (), example)
    assert counted['source_actor_id'] == 'person-correct'
    assert counted['destination_actor_id'] == counted['matched_truth_actor_id']
    event = v3._counterfactual_event(item, item['world_id'])
    assert 'person-correct' not in repr(event)
    assert event.emitted_at_ms == 3500.0


def test_crediting_other_actor_does_not_change_pair_feature_schema(monkeypatch):
    item = {
        'world_id': v3.TRAIN_PREFIX + '-multi_crossing-0002',
        'source_edge_id': 1, 'destination_edge_id': 2,
        'first_available_ms': 2000, 'event_time_ms': 800,
        'source_slot_id': 'inside', 'source_track_id': 31,
        'src_snapshot_time_ms': 750.0,
        'destination_slot_id': 'outside', 'destination_track_id': 44,
        'dst_snapshot_time_ms': 900.0,
    }
    monkeypatch.setattr(v3.probe, '_actor_at_snapshot',
                        lambda *args, **kwargs: 'person-source')
    monkeypatch.setattr(v3, '_match_events_to_truth',
                        lambda *args, **kwargs: ([(0, 0)], (), ()))
    example = SimpleNamespace(
        world_id=item['world_id'],
        truth_events=(SimpleNamespace(actor_id='person-different'),),
    )
    credited = v3._credit(item, (), (), example)
    assert credited['matched_truth_actor_id'] != credited['source_actor_id']
    assert 'source_actor_id' not in item
    assert 'matched_truth_actor_id' not in item
