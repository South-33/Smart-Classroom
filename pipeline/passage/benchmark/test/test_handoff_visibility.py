"""Reviewed handoff selection must be inside truth and ID-reuse safe."""

import gzip
import json

from pipeline.passage.benchmark.handoff_visibility import analyze, reviewed_handoff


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
    report.write_text(json.dumps({'sessions': [{
        'session_id': 'synthetic-review-test', 'aggregate_metrics': True,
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
