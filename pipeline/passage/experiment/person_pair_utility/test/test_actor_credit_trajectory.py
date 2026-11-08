"""Causal history must join by frozen edge identity, not world order or truth."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from pipeline.passage.experiment.person_pair_utility import actor_credit_trajectory as trial
from pipeline.passage.experiment.person_pair_utility import actor_credit_ranker as base
from pipeline.passage.experiment.person_pair_utility import trajectory


def test_new_representation_only_replaces_features_not_gate_or_split():
    assert trial.PROTOCOL['source_history_ms'] == 1500.0
    assert trial.PROTOCOL['destination_continuation_ms'] == 750.0
    assert trial.PROTOCOL['folds'] == base.PROTOCOL['folds']
    assert trial.PROTOCOL['seeds'] == base.PROTOCOL['seeds']
    assert trial.PROTOCOL['threshold'] == base.PROTOCOL['decision_threshold']
    assert trial.PROTOCOL['selected_false_pairs_per_seed_max'] == 0
    assert 'actor_id' not in trial.PROTOCOL['causal_features']
    assert trial.PROTOCOL['new_validation_or_independent_generated'] is False


def test_frozen_world_key_keeps_clean_and_ghost_arms_distinct():
    item = SimpleNamespace(world=SimpleNamespace(world_id='v4-training-local-0001'))
    clean = SimpleNamespace(item=item, family='echo_local_double_exit_clean')
    ghost = SimpleNamespace(item=item, family='echo_local_double_exit_ghost')
    assert trial._case_world_id(clean).endswith(':echo_clean')
    assert trial._case_world_id(ghost).endswith(':echo_ghost')


def test_training_features_rejoin_original_pair_order(monkeypatch):
    world_id = 'person-pair-credit-v4-train-multi_crossing-0001'
    rows = [
        {'world_id': world_id, 'source_edge_id': 2, 'destination_edge_id': 4},
        {'world_id': world_id, 'source_edge_id': 1, 'destination_edge_id': 3},
    ]
    tape = SimpleNamespace(observations=())
    case = SimpleNamespace(item=SimpleNamespace(world=SimpleNamespace(world_id=world_id)),
                           family='multi_crossing', tape=tape)
    monkeypatch.setattr(trial.v4, '_cases', lambda: iter([(case, ())]))
    monkeypatch.setattr(trajectory, '_tracks', lambda _tape: {})
    monkeypatch.setattr(trajectory, 'causal_trajectory_features',
                        lambda row, tracks: [float(row['source_edge_id'])])
    assert trial._features(rows) == [[2.0], [1.0]]
    with pytest.raises(RuntimeError, match='reconstructed'):
        trial._features(rows + [{**rows[0], 'world_id': world_id + '-missing'}])
