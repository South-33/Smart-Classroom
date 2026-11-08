"""Causal ownership must preserve a second physical person at the same time."""

from __future__ import annotations

from pipeline.passage.experiment.person_pair_utility import event_owner_probe as probe


def row(*, source_edge=1, destination_edge=3, source_track=10, destination_track=30):
    return {
        'first_available_ms': 1000.0, 'event_time_ms': 700.0,
        'source_edge_id': source_edge, 'destination_edge_id': destination_edge,
        'source_slot_id': 'A', 'source_track_id': source_track,
        'destination_slot_id': 'B', 'destination_track_id': destination_track,
    }


def event(*, emitted_at=1200.0, event_time=650.0, source_edge=1,
          destination_edge=3, source_track=10, destination_track=30):
    return {
        'emitted_at_ms': emitted_at, 'timestamp_ms': event_time,
        'source': {'edge_id': source_edge, 'slot_id': 'A', 'track_id': source_track},
        'destination': {'edge_id': destination_edge, 'slot_id': 'B',
                        'track_id': destination_track},
    }


def test_same_edge_ownership_blocks_existing_p065_exit():
    result = probe.owner_at_decision(row(), [event()])
    assert result['owned_same_edge']
    assert result['owned_same_track']


def test_different_edge_same_track_detects_fragment_owned_by_prior_exit():
    candidate = row(source_edge=14, destination_edge=45)
    result = probe.owner_at_decision(candidate, [event()])
    assert result['owned_same_track']
    assert not result['owned_same_edge']


def test_two_close_separate_people_are_not_merged_by_time_alone():
    candidate = row(source_edge=4, destination_edge=8,
                    source_track=11, destination_track=31)
    result = probe.owner_at_decision(candidate, [event(event_time=700.0)])
    assert result['near_p065_exit_count'] == 1
    assert not result['owned_same_edge_or_track']


def test_event_not_yet_emitted_cannot_own_an_earlier_candidate():
    candidate = row()
    result = probe.owner_at_decision(candidate, [event(emitted_at=2500.01)])
    assert not result['owned_same_edge_or_track']
    assert result['near_p065_exit_count'] == 0


def test_time_gap_cannot_claim_unrelated_later_crossing_by_track_id_reuse():
    candidate = row()
    result = probe.owner_at_decision(candidate, [event(event_time=-1500.0)])
    assert not result['owned_same_edge_or_track']


def test_supportless_p065_event_does_not_claim_any_person_track():
    candidate = row()
    result = probe.owner_at_decision(candidate, [{
        'emitted_at_ms': 1200.0, 'timestamp_ms': 650.0,
        'source': None, 'destination': None,
    }])
    assert result['near_p065_exit_count'] == 1
    assert not result['owned_same_edge_or_track']
