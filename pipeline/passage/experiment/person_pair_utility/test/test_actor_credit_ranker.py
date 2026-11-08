"""Group close echo arms, exclude unknown actor labels from training only."""

from __future__ import annotations

from pipeline.passage.experiment.person_pair_utility import actor_credit_ranker as ranker


def row(world, family='multi_crossing'):
    return {
        'world_id': world, 'family': family,
        'p065_source_consumed': False,
        'p065_destination_consumed': False,
    }


def test_arms_of_one_close_exit_physical_world_share_one_fold():
    rows = [
        row('person-pair-credit-v4-train-local-0001:echo_clean',
            'echo_local_double_exit_clean'),
        row('person-pair-credit-v4-train-local-0001:echo_ghost',
            'echo_local_double_exit_ghost'),
        row('person-pair-credit-v4-train-multi_crossing-0002'),
    ]
    folds = ranker.grouped_folds(rows, [True, False, True])
    assert len(folds) == 2
    assert all(value in (0, 1, 2) for value in folds.values())
    assert ranker.audit.physical_world_id(rows[0]['world_id']) == (
        ranker.audit.physical_world_id(rows[1]['world_id'])
    )


def test_only_runtime_p065_consumption_restricts_pair_eligibility():
    candidate = row('person-pair-credit-v4-train-multi_crossing-0001')
    assert ranker.eligible(candidate)
    assert not ranker.eligible({**candidate, 'p065_source_consumed': True})
    assert not ranker.eligible({**candidate, 'p065_destination_consumed': True})
    assert 'actor_id' not in ranker.PROTOCOL['features']
    assert 'ownership' not in ranker.PROTOCOL['features']


def test_strict_internal_gate_rejects_any_selected_false_pair():
    positive = {
        'true_actor_correct_exit_pairs': 3,
        'false_or_unresolved_pair_selections': 0,
        'selected_close_double_exit_pairs': 1,
        'selected_true_distinct_physical_worlds': 3,
    }
    assert ranker._gate([positive])['pass']
    assert not ranker._gate([{**positive, 'false_or_unresolved_pair_selections': 1}])['pass']
    assert not ranker._gate([{**positive, 'selected_close_double_exit_pairs': 0}])['pass']
    assert not ranker._gate([{**positive, 'selected_true_distinct_physical_worlds': 2}])['pass']


def test_training_is_explicitly_not_fresh_validation_or_production():
    assert ranker.PROTOCOL['validation_generated'] is False
    assert ranker.PROTOCOL['independent_generated'] is False
    assert ranker.PROTOCOL['save_checkpoint_or_deploy'] is False
