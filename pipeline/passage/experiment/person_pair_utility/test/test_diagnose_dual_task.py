"""Posthoc error accounting must distinguish identity from event ownership."""

from __future__ import annotations

from pipeline.passage.experiment.person_pair_utility import diagnose_dual_task as audit


def pair(*, ownership='same_actor', physical_exit=True, utility=False,
         supported=False, consumed=False):
    return {
        'ownership': ownership, 'physical_exit': physical_exit,
        'event_utility_positive': utility,
        'already_p065_supported_pair': supported,
        'p065_source_consumed': consumed,
        'p065_destination_consumed': False,
    }


def test_strict_real_exit_is_separate_from_identity_and_p065_ownership():
    assert audit.mistake_kind(pair(utility=True)) == 'strict_new_physical_exit'
    assert audit.mistake_kind(pair(ownership='different_actors')) == 'different_person_pair'
    assert audit.mistake_kind(pair(physical_exit=False)) == 'same_person_without_matching_exit'
    assert audit.mistake_kind(pair(supported=True)) == 'already_supported_or_consumed_by_p065'
    assert audit.mistake_kind(pair(consumed=True)) == 'already_supported_or_consumed_by_p065'
    assert audit.mistake_kind(pair()) == 'same_person_exit_already_matched_or_event_not_useful'
