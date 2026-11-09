"""Read-only, reviewed-real camera-local handoff continuity diagnostic.

Uses within-event *human reviewed* track fragments as truth, never infers
cross-camera identity. This is an evidence-quality audit, not a new labeler,
model feature, model selection rule, or a physical FOV calibration.

Only aggregate-eligible sessions from an already-scored historical report are
read. Running it on an unopened prediction-blind cohort would break that
cohort's review protocol: finish all visual truth first.

Use --triage for actionable historical review examples. Add --session ID to
investigate a known error without decompressing the entire reviewed suite.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
from typing import Any, Mapping, Sequence


# Disjoint diagnostic categories select representative *historical* failures
# and successful controls. They do not select training examples or blind truth.
TRIAGE_CATEGORIES = (
    'fn_both_cameras_trackless',
    'fn_other_track_gap',
    'fn_incomplete_reviewed_handoff',
    'fn_no_track_gap',
    'duplicate_false_event',
    'wrong_direction_false_event',
    'tp_both_cameras_trackless_control',
    'tp_overlapping_tracks_control',
)


def reviewed_handoff(event: Mapping[str, Any], fps: float) -> tuple[int, int] | None:
    """Return source-end and destination-start paired frame indices.

    Ignore fragments whose endpoints fall outside the reviewed crossing window,
    even when a long track ID survives into another physical event. An ID can
    describe several different people after tracker churn or reuse; the only
    admitted relationship is the human reviewer's *within-event* annotation.
    """
    details = event.get('details') or {}
    if details.get('track_membership') != 'same_person' or int(event.get('count', 1)) != 1:
        return None
    start = round(float(event['start_seconds']) * fps)
    end = round(float(event['end_seconds']) * fps)
    if start > end:
        raise ValueError('reversed reviewed crossing interval')
    if event['direction'] not in ('entry', 'exit'):
        raise ValueError('unsupported reviewed direction')
    source, destination = ('outside', 'inside') if event['direction'] == 'entry' else ('inside', 'outside')
    source_ends = [int(fragment['end_frame']) for fragment in details.get('track_fragments', ())
                   if fragment.get('camera') == source
                   and start <= int(fragment['end_frame']) <= end]
    destination_starts = [int(fragment['start_frame']) for fragment in details.get('track_fragments', ())
                          if fragment.get('camera') == destination
                          and start <= int(fragment['start_frame']) <= end]
    if not source_ends or not destination_starts:
        return None
    return max(source_ends), min(destination_starts)


def _role_track_counts(path: Path, role: str) -> dict[int, int]:
    """Keep only camera-local anonymous counts, not boxes, faces, or labels."""
    counts: dict[int, int] = {}
    with gzip.open(path, 'rt', encoding='utf-8') as source:
        for text in source:
            row = json.loads(text)
            index = int(row['sample_index'])
            if index in counts:
                raise ValueError(f'duplicate {role} sample index {index}')
            data = row.get('tracks', {}).get(role, {})
            if not isinstance(data.get('tracks'), list):
                raise ValueError(f'{role} sample has no explicit track list')
            counts[index] = len(data['tracks'])
    return counts


def _review_target(
    category: str, session_id: str, event: Mapping[str, Any], fps: float,
    *, gap_frames: int | None = None, both_empty_frames: int | None = None,
    exclusion: str | None = None,
) -> dict[str, Any]:
    if not re.fullmatch(r'\d{8}_\d{6}_[0-9A-Fa-f]{8}', session_id):
        raise ValueError('unsafe session id in historical report')
    timing = (event.get('details') or {}).get('review_timing') or {}
    first = timing.get('source_start_frame')
    last = timing.get('source_end_frame')
    if first is None or last is None:
        if fps > 0 and 'start_seconds' in event and 'end_seconds' in event:
            first = round(float(event['start_seconds']) * fps)
            last = round(float(event['end_seconds']) * fps)
    result: dict[str, Any] = {
        'category': category,
        'session_id': session_id,
        'reviewed_event_id': event['event_id'],
        'direction': event['direction'],
        'pull_command': f'.\\dev.ps1 jetson passage-review pull --session {session_id}',
        'inspect_command': (
            f'.\\dev.ps1 jetson passage-review inspect --session {session_id} --format image --sheet'
        ),
    }
    if first is not None and last is not None:
        result['source_frame_reference'] = [int(first), int(last)]
    if gap_frames is not None:
        result['gap_frames'] = gap_frames
    if both_empty_frames is not None:
        result['both_cameras_without_tracks_frames'] = both_empty_frames
    if exclusion:
        result['review_limitation'] = exclusion
    return result


def _triage_examples(candidates: Mapping[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Choose two deterministic witnesses per failure/control category."""
    result = []
    for category in TRIAGE_CATEGORIES:
        ranked = sorted(candidates.get(category, ()), key=lambda target: (
            -int(target.get('both_cameras_without_tracks_frames', 0)),
            -int(target.get('gap_frames', 0)),
            target['session_id'], target['reviewed_event_id'],
        ))
        result.extend(ranked[:2])
    return result


def analyze(report_path: Path, *, session_ids: Sequence[str] = ()) -> dict[str, Any]:
    raw = report_path.read_bytes()
    report = json.loads(raw)
    selected = set(session_ids)
    available = {session['session_id'] for session in report['sessions']
                 if session.get('aggregate_metrics') is True}
    if selected and not selected.issubset(available):
        raise ValueError(f'unknown or non-aggregate sessions: {sorted(selected - available)}')
    tally: Counter[str] = Counter()
    by_direction_outcome: dict[str, Counter[str]] = defaultdict(Counter)
    gaps: dict[str, list[int]] = defaultdict(list)
    reviewed_files: list[str] = []
    candidates: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for session in report['sessions']:
        if (session.get('aggregate_metrics') is not True
                or selected and session['session_id'] not in selected):
            continue
        tally['aggregate_sessions'] += 1
        truth_path = Path(session['ground_truth'])
        truth_bytes = truth_path.read_bytes()
        reviewed_files.append(f'{session["session_id"]}:{sha256(truth_bytes).hexdigest()}')
        truth = json.loads(truth_bytes)
        fps_inside = float(truth.get('source_videos', {}).get('inside', {}).get('fps', 0))
        fps_outside = float(truth.get('source_videos', {}).get('outside', {}).get('fps', 0))
        matched = {event['matched_truth_event_id'] for event in session.get('event_outcomes', ())
                   if event.get('outcome') == 'tp' and event.get('matched_truth_event_id')}
        truth_by_id = {event['event_id']: event for event in truth.get('events', ())}
        sample_dir = Path(session['trace_dir'])
        # Amortize the gzip read over all events from this recording, without
        # retaining camera images or joining IDs across camera streams.
        role_counts: tuple[dict[int, int], dict[int, int]] | None = None
        for event in truth.get('events', ()):
            tally['reviewed_event_records'] += 1
            outcome = 'tp' if event['event_id'] in matched else 'fn'
            if (fps_inside < 10 or abs(fps_inside - fps_outside) > 1e-6):
                tally['excluded_ineligible_or_unaligned_fps'] += 1
                if outcome == 'fn':
                    candidates['fn_incomplete_reviewed_handoff'].append(_review_target(
                        'fn_incomplete_reviewed_handoff', session['session_id'], event, fps_inside,
                        exclusion='unaligned_or_under_10fps_source',
                    ))
                continue
            handoff = reviewed_handoff(event, fps_inside)
            if handoff is None:
                tally['excluded_without_in_window_verified_fragments'] += 1
                if outcome == 'fn':
                    candidates['fn_incomplete_reviewed_handoff'].append(_review_target(
                        'fn_incomplete_reviewed_handoff', session['session_id'], event, fps_inside,
                        exclusion='no_verified_within_event_source_and_destination_track_endpoints',
                    ))
                continue
            tally['qualified_handoffs'] += 1
            src_end, dest_start = handoff
            gap = dest_start - src_end - 1
            key = f'{event["direction"]}_{outcome}'
            bucket = by_direction_outcome[key]
            bucket['events'] += 1
            gaps[key].append(gap)
            if gap < 0:
                bucket['track_fragment_overlap'] += 1
                if outcome == 'tp':
                    candidates['tp_overlapping_tracks_control'].append(_review_target(
                        'tp_overlapping_tracks_control', session['session_id'], event,
                        fps_inside, gap_frames=gap,
                    ))
                else:
                    candidates['fn_no_track_gap'].append(_review_target(
                        'fn_no_track_gap', session['session_id'], event,
                        fps_inside, gap_frames=gap,
                    ))
            elif gap == 0:
                bucket['adjacent_frames'] += 1
                if outcome == 'fn':
                    candidates['fn_no_track_gap'].append(_review_target(
                        'fn_no_track_gap', session['session_id'], event,
                        fps_inside, gap_frames=gap,
                    ))
            else:
                bucket['positive_track_gap'] += 1
                bucket['gap_at_least_3_frames'] += int(gap >= 3)
                if role_counts is None:
                    role_counts = (
                        _role_track_counts(sample_dir / 'camera_A.samples.jsonl.gz', 'A'),
                        _role_track_counts(sample_dir / 'camera_B.samples.jsonl.gz', 'B'),
                    )
                a, b = role_counts
                frame_numbers = range(src_end + 1, dest_start)
                covered = all(index in a and index in b for index in frame_numbers)
                if not covered:
                    bucket['unverified_gap_coverage'] += 1
                    if outcome == 'fn':
                        candidates['fn_incomplete_reviewed_handoff'].append(_review_target(
                            'fn_incomplete_reviewed_handoff', session['session_id'], event,
                            fps_inside, gap_frames=gap, exclusion='missing_paired_source_samples',
                        ))
                    continue
                empty = sum(a[index] == 0 and b[index] == 0 for index in frame_numbers)
                bucket['any_both_cameras_without_tracks'] += int(empty > 0)
                bucket['entire_gap_without_tracks'] += int(empty == gap)
                bucket['both_cameras_empty_frames'] += empty
                category = (
                    'fn_both_cameras_trackless' if empty > 0 else 'fn_other_track_gap'
                ) if outcome == 'fn' else (
                    'tp_both_cameras_trackless_control' if empty > 0 else None
                )
                if category:
                    candidates[category].append(_review_target(
                        category, session['session_id'], event, fps_inside,
                        gap_frames=gap, both_empty_frames=empty,
                    ))
        for prediction in session.get('event_outcomes', ()):
            if prediction.get('outcome') not in ('duplicate', 'wrong_direction'):
                continue
            category = ('duplicate_false_event' if prediction['outcome'] == 'duplicate'
                        else 'wrong_direction_false_event')
            related = (prediction.get('positive_matches') if category == 'duplicate_false_event'
                       else prediction.get('wrong_direction_matches')) or ()
            for event_id in related:
                if event_id in truth_by_id:
                    candidates[category].append(_review_target(
                        category, session['session_id'], truth_by_id[event_id], fps_inside,
                    ))
                    break
    for key, bucket in by_direction_outcome.items():
        bucket['median_gap_frames'] = median(gaps[key])
    return {
        'schema_version': 1,
        'kind': 'reviewed_real_anonymous_handoff_track_continuity',
        'scope': ('selected_historical_aggregate_sessions' if selected else 'all_historical_aggregate_sessions'),
        'source_report_sha256': sha256(raw).hexdigest(),
        'source_truth_set_sha256': sha256('\n'.join(sorted(reviewed_files)).encode()).hexdigest(),
        'method': 'Within-event human-verified fragments, in-window endpoints only; no runtime cross-camera ID or appearance matching. Gap = first destination source frame - last source source frame - 1.',
        'caveat': 'A positive track gap measures *missing annotated camera-local tracks*, not proven physical invisibility. Empty-scene ticks mean no recorded tracks on either camera, not necessarily no person in pixels. Historical reviewed-real diagnosis, not independent headline accuracy or an intervention.',
        'counts': dict(tally),
        'by_direction_p065_outcome': {key: dict(value) for key, value in sorted(by_direction_outcome.items())},
        'triage_category_counts': {key: len(candidates.get(key, ())) for key in TRIAGE_CATEGORIES},
        'review_targets': _triage_examples(candidates),
        'triage_note': 'Historical prediction-aware diagnostic targets only. Commands open paired pixels, not predictions. Inspect the complete source and any neighbors; source frame bounds are navigation references, never new labels. Do not run against an unopened school-clock cohort.',
        'production_action': 'none_P065_retained',
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--session', action='append', default=[], help='Only a previously scored aggregate session; may be repeated')
    parser.add_argument('--triage', action='store_true', help='Print short, actionable historical review targets instead of full statistics')
    args = parser.parse_args()
    result = analyze(args.report, session_ids=args.session)
    value = json.dumps(result, indent=2, sort_keys=True) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(value, encoding='utf-8')
    print(json.dumps({
        'scope': result['scope'],
        'aggregate_sessions': result['counts']['aggregate_sessions'],
        'source_report_sha256': result['source_report_sha256'],
        'source_truth_set_sha256': result['source_truth_set_sha256'],
        'triage_category_counts': result['triage_category_counts'],
        'review_targets': result['review_targets'],
        'triage_note': result['triage_note'],
    }, indent=2) if args.triage else value)


if __name__ == '__main__':
    main()
