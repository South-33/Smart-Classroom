"""A wrong person must not become a positive event-utility training target."""

from __future__ import annotations

import json

import pytest

from pipeline.passage.training.person_credit_gate import (
    PersonCreditContract, UnqualifiedActorCredit,
    audit_person_credit_rows,
    require_actor_credit_pretraining,
)

def row(world, index, *, positive=True, family='multi_crossing',
        ownership='same_actor'):
    return {
        'world_id': world, 'source_edge_id': index, 'destination_edge_id': index + 100,
        'family': family, 'ownership': ownership,
        'event_utility_positive': positive,
        'physical_exit': positive,
        'already_p065_supported_pair': False,
        'p065_source_consumed': False,
        'p065_destination_consumed': False,
    }


def credit(item, *, correct=True):
    return {
        'world_id': item['world_id'], 'source_edge_id': item['source_edge_id'],
        'destination_edge_id': item['destination_edge_id'],
        'source_actor_id': 'person-a', 'destination_actor_id': 'person-a',
        'matched_truth_actor_id': 'person-a' if correct else 'person-b',
    }


def sample():
    rows = [
        row('person-pair-census-v1-train-local-1:echo_clean', 1,
            family='echo_local_double_exit_clean'),
        row('person-pair-census-v1-train-local-1:echo_ghost', 1,
            family='echo_local_double_exit_ghost'),
        row('person-pair-census-v1-train-multi_crossing-2', 2),
        row('person-pair-census-v1-train-multi_crossing-3', 3),
        row('person-pair-census-v1-train-multi_crossing-4', 4, positive=False,
            ownership='different_actors'),
        row('person-pair-census-v1-train-multi_crossing-5', 5, positive=False,
            ownership='different_actors'),
    ]
    credits = [credit(rows[0]), credit(rows[1]),
               credit(rows[2], correct=False), credit(rows[3])]
    contract = PersonCreditContract(
        minimum_correct_actor_worlds=2, minimum_correct_close_double_worlds=1,
        minimum_multi_person_negative_worlds=2, minimum_correct_actor_pairs=3,
    )
    return rows, credits, contract


def test_wrong_person_credit_corrects_training_target_without_leaking_actor_ids():
    rows, credits, contract = sample()
    report, targets = require_actor_credit_pretraining(rows, credits, contract=contract)
    assert report['qualified_for_training'] is True
    assert targets == [True, True, False, True, False, False]
    assert report['counts']['verified_correct_physical_worlds'] == 2
    assert report['counts']['verified_close_double_physical_worlds'] == 1
    assert report['counts']['wrong_event_actor_pairs'] == 1
    assert 'person-a' not in json.dumps(report)


def test_missing_or_duplicate_or_nonpositive_credit_fails_closed():
    rows, credits, contract = sample()
    for bad in (credits[:-1], credits + credits[:1], credits + [credit(rows[-1])]):
        with pytest.raises(ValueError):
            audit_person_credit_rows(rows, bad, contract=contract)


def test_repeated_echo_arms_count_as_one_physical_world():
    rows, credits, contract = sample()
    report, targets = audit_person_credit_rows(
        rows, credits, contract=PersonCreditContract(
            minimum_correct_actor_worlds=3, minimum_correct_close_double_worlds=1,
            minimum_multi_person_negative_worlds=2, minimum_correct_actor_pairs=3,
        ),
    )
    assert not report['qualified_for_training']
    assert len(targets) == len(rows)
    with pytest.raises(UnqualifiedActorCredit):
        require_actor_credit_pretraining(rows, credits,
            contract=PersonCreditContract(
                minimum_correct_actor_worlds=3,
                minimum_correct_close_double_worlds=1,
                minimum_multi_person_negative_worlds=2,
                minimum_correct_actor_pairs=3,
            ))


def test_unknown_actor_credit_is_not_an_implicit_negative_that_can_pass():
    rows, credits, contract = sample()
    credits[0]['matched_truth_actor_id'] = None
    report, targets = audit_person_credit_rows(rows, credits, contract=contract)
    assert not report['qualified_for_training']
    assert report['counts']['unresolved_credit_pairs'] == 1
    assert targets[0] is False


def test_reject_validation_independent_and_duplicate_population():
    rows, credits, contract = sample()
    with pytest.raises(ValueError):
        PersonCreditContract(training_world_prefix='person-pair-independent-2026')
    with pytest.raises(ValueError):
        audit_person_credit_rows(rows + rows[:1], credits, contract=contract)
    rows[0]['world_id'] = 'person-pair-census-v1-validation-10'
    with pytest.raises(ValueError):
        audit_person_credit_rows(rows, credits, contract=contract)
