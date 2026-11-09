"""Reviewed handoff selection must be inside truth and ID-reuse safe."""

import gzip
import json

import pytest

from pipeline.passage.benchmark.handoff_visibility import _review_target, analyze, reviewed_handoff


def _event():
    return {
        'direction': 'entry', 'start_seconds': 2.0, 'end_seconds': 3.0,
        'details': {'track_membership': 'same_person', 'track_fragments': [
            {'camera': 'outside', 'start_frame': 0, 'end_frame': 33},
            {'camera': 'inside', 'start_frame': 39, 'end_frame': 100},
        ]},
    }


def test_observation_gap_uses_reviewer_within_event_fragments() -> None:
    assert reviewed_handoff(_event(), 15.0) == (33, 39)


def test_does_not_use_track_reappearance_outside_crossing_window() -> None:
    event = _event()
    event['details']['track_fragments'] += [
        {'camera': 'outside', 'start_frame': 100, 'end_frame': 145},
        {'camera': 'inside', 'start_frame': 1, 'end_frame': 12},
    ]
    assert reviewed_handoff(event, 15.0) == (33, 39)


def test_unverified_or_missing_camera_fragments_do_not_make_visibility_claim() -> None:
    event = _event()
    event['details']['track_membership'] = 'unknown'
    assert reviewed_handoff(event, 15.0) is None
    event['details']['track_membership'] = 'same_person'
    event['details']['track_fragments'] = event['details']['track_fragments'][:1]
    assert reviewed_handoff(event, 15.0) is None


def test_handoff_audit_counts_only_complete_anonymous_empty_frames(tmp_path) -> None:
    truth = tmp_path / 'truth.json'
    event = _event()
    event['event_id'] = 'reviewed-entry'
    truth.write_text(json.dumps({'events': [event], 'source_videos': {
        'inside': {'fps': 15}, 'outside': {'fps': 15},
    }}), encoding='utf-8')
    traces = tmp_path / 'observations'
    traces.mkdir()
    for role in 'AB':
        with gzip.open(traces / f'camera_{role}.samples.jsonl.gz', 'wt') as f:
            for frame in range(46):
                tracked = frame >= 39 if role == 'A' else frame <= 33
                f.write(json.dumps({'sample_index': frame, 'tracks': {
                    role: {'tracks': [{'track_id': 1}] if tracked else []},
                }}) + '\n')
    report = tmp_path / 'report.json'
    session_id = '20261106_153340_abc12345'
    report.write_text(json.dumps({'sessions': [{
        'session_id': session_id, 'aggregate_metrics': True,
        'ground_truth': str(truth), 'trace_dir': str(traces),
        'event_outcomes': [{'outcome': 'tp', 'matched_truth_event_id': 'reviewed-entry'}],
    }]}), encoding='utf-8')
    result = analyze(report)
    assert result['counts']['qualified_handoffs'] == 1
    entry = result['by_direction_p065_outcome']['entry_tp']
    assert entry['positive_track_gap'] == 1
    assert entry['both_cameras_empty_frames'] == 5
    assert entry['entire_gap_without_tracks'] == 1
    assert entry['median_gap_frames'] == 5
    assert result['triage_category_counts']['tp_both_cameras_trackless_control'] == 1
    control = result['review_targets'][0]
    assert control['reviewed_event_id'] == 'reviewed-entry'
    assert control['source_frame_reference'] == [30, 45]
    assert control['both_cameras_without_tracks_frames'] == 5
    assert f'passage-review inspect --session {session_id}' in control['inspect_command']

    # Missing one outside-camera tick invalidates the *entire gap* claim:
    # do not silently promote four known empty ticks into five reviewed ticks.
    with gzip.open(traces / 'camera_B.samples.jsonl.gz', 'wt') as f:
        for frame in range(46):
            if frame == 36:
                continue
            f.write(json.dumps({'sample_index': frame, 'tracks': {'B': {
                'tracks': [{'track_id': 1}] if frame <= 33 else [],
            }}}) + '\n')
    partial = analyze(report)['by_direction_p065_outcome']['entry_tp']
    assert partial['unverified_gap_coverage'] == 1
    assert partial.get('entire_gap_without_tracks', 0) == 0


def test_historical_triage_joins_misses_duplicates_and_wrong_direction(tmp_path) -> None:
    truth_path = tmp_path / 'truth.json'
    confirmed = _event()
    confirmed['details']['track_fragments'][1]['start_frame'] = 32  # overlapping; no trace access needed
    truth_path.write_text(json.dumps({
        'events': [
            {**confirmed, 'event_id': 'confirmed'},
            {'event_id': 'missed', 'direction': 'exit', 'start_seconds': 4.0,
             'end_seconds': 5.0, 'details': {'track_membership': 'unknown'}},
        ],
        'source_videos': {'inside': {'fps': 15}, 'outside': {'fps': 15}},
    }), encoding='utf-8')
    report_path = tmp_path / 'report.json'
    session_id = '20261106_153340_abcdef01'
    report_path.write_text(json.dumps({'sessions': [{
        'session_id': session_id, 'aggregate_metrics': True,
        'ground_truth': str(truth_path), 'trace_dir': str(tmp_path),
        'event_outcomes': [
            {'outcome': 'tp', 'matched_truth_event_id': 'confirmed'},
            {'outcome': 'duplicate', 'positive_matches': ['confirmed']},
            {'outcome': 'wrong_direction', 'wrong_direction_matches': ['missed']},
        ],
    }]}), encoding='utf-8')
    result = analyze(report_path, session_ids=[session_id])
    counts = result['triage_category_counts']
    assert counts['fn_incomplete_reviewed_handoff'] == 1
    assert counts['duplicate_false_event'] == 1
    assert counts['wrong_direction_false_event'] == 1
    selected = {x['category']: x for x in result['review_targets']}
    assert selected['fn_incomplete_reviewed_handoff']['reviewed_event_id'] == 'missed'
    assert selected['fn_incomplete_reviewed_handoff']['source_frame_reference'] == [60, 75]
    assert selected['duplicate_false_event']['reviewed_event_id'] == 'confirmed'
    assert selected['wrong_direction_false_event']['reviewed_event_id'] == 'missed'
    with pytest.raises(ValueError, match='unknown or non-aggregate'):
        analyze(report_path, session_ids=['not-a-reviewed-session'])
    with pytest.raises(ValueError, match='unsafe session id'):
        _review_target('duplicate_false_event', 'x;Remove-Item', confirmed, 15.0)
