"""A duplicate veto cannot pass after removing a protected second crossing."""

from __future__ import annotations

from pipeline.passage.experiment.person_pair_utility import event_owner_audit as audit


def test_veto_that_suppresses_real_exits_fails_despite_many_removed_duplicates():
    sample = {
        'counts': {
            'strict_extra_exit:count': 4,
            'strict_extra_exit:owned_same_edge': 1,
            'strict_extra_exit:owned_same_edge_or_track': 3,
            'different_person_pair:count': 5,
            'different_person_pair:owned_same_edge': 4,
            'different_person_pair:owned_same_edge_or_track': 5,
        },
    }
    by_edge = audit.assess(sample, gate='owned_same_edge')
    by_track = audit.assess(sample, gate='owned_same_edge_or_track')
    assert by_edge['remaining_true_extra_exit_pairs'] == 3
    assert by_track['remaining_true_extra_exit_pairs'] == 1
    assert by_track['remaining_false_pair_selections'] == 0
    assert not by_edge['safe_to_promote'] and not by_track['safe_to_promote']


def test_only_no_regression_and_zero_false_debt_can_pass():
    sample = {'counts': {
        'strict_extra_exit:count': 2,
        'strict_extra_exit:owned_same_edge': 0,
        'different_person_pair:count': 1,
        'different_person_pair:owned_same_edge': 1,
    }}
    assert audit.assess(sample, gate='owned_same_edge')['safe_to_promote']
