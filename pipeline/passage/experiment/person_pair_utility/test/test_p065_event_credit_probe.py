"""P065 event evidence remains anonymous; offline actor credit is separate."""

from __future__ import annotations

from pipeline.passage.experiment.person_pair_utility import p065_event_credit_probe as probe


def test_event_support_actor_must_agree_with_canonical_truth_actor():
    classify = probe.classify_event_actor_credit
    assert classify('actor-a', 'actor-a', 'actor-a') == 'supported_same_person_true_event'
    assert classify('actor-a', 'actor-a', 'actor-b') == 'wrong_person_canonical_credit'
    assert classify('actor-a', 'actor-b', 'actor-a') == 'cross_person_support_tracks'
    assert classify('actor-a', None, 'actor-a') == 'missing_or_ambiguous_support_actor'
    assert classify(None, None, None) == 'anonymous_unmatched_event'


def test_missing_runtime_support_fields_never_infer_person(monkeypatch):
    assert probe._supported_actor(None, []) is None
    assert probe._supported_actor({'camera_role': 'inside'}, []) is None
    requested = []

    def fake_actor(labels, **kw):
        requested.append(kw)
        return 'synthetic-offline-a'

    monkeypatch.setattr(probe.probe, '_actor_at_snapshot', fake_actor)
    result = probe._supported_actor({
        'slot_id': 'camera-1', 'track_id': 12,
        'evidence_timestamp_ms': 2150.0,
        'camera_role': 'inside',
    }, [])
    assert result == 'synthetic-offline-a'
    assert requested == [{
        'slot_id': 'camera-1', 'track_id': 12,
        'timestamp_ms': 2150.0, 'tolerance_ms': 175.0,
    }]


def test_selected_cohort_is_only_frozen_training_world_prefix():
    assert probe.PROTOCOL['local_generator_prefix_count'] == 72
    assert probe.PROTOCOL['local_predata_pattern'] == 'local_double_exit'
    assert probe.PROTOCOL['multi_generator_prefix_count'] == 18
    assert probe.PROTOCOL['validation_generated'] is False
    assert probe.PROTOCOL['independent_generated'] is False
