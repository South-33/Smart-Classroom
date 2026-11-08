"""Canonical timestamp matches cannot silently replace physical actor truth."""

from __future__ import annotations

from pipeline.passage.experiment.person_pair_utility.actor_credit_audit import classify_actor_credit


def test_correct_physical_person_and_truth_credit():
    assert classify_actor_credit('person-a', 'person-a', 'person-a') == 'same_person_correct_event_credit'


def test_correct_source_and_destination_can_credit_another_person_by_time():
    assert classify_actor_credit('person-a', 'person-a', 'person-b') == 'different_person_wrong_event_credit'


def test_cross_person_source_destination_pair_cannot_credit_person():
    assert classify_actor_credit('person-a', 'person-b', 'person-a') == 'bad_physical_pair_annotation'


def test_missing_label_and_no_new_event_match_never_pass_as_correct():
    assert classify_actor_credit(None, 'person-a', 'person-a') == 'unresolved_missing_actor_or_canonical_match'
    assert classify_actor_credit('person-a', 'person-a', None) == 'unresolved_missing_actor_or_canonical_match'
