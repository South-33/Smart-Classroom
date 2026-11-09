"""Read-only, reviewed-real camera-local handoff continuity diagnostic.

Uses within-event *human reviewed* track fragments as truth, never infers
cross-camera identity. This is an evidence-quality audit, not a new labeler,
model feature, model selection rule, or a physical FOV calibration.

Only aggregate-eligible sessions from an already-scored historical report are
read. Running it on an unopened prediction-blind cohort would break that
cohort's review protocol: finish all visual truth first.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from typing import Any, Mapping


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


def analyze(report_path: Path) -> dict[str, Any]:
    raw = report_path.read_bytes()
    report = json.loads(raw)
    tally: Counter[str] = Counter()
    by_direction_outcome: dict[str, Counter[str]] = defaultdict(Counter)
    gaps: dict[str, list[int]] = defaultdict(list)
    reviewed_files: list[str] = []
    for session in report['sessions']:
        if session.get('aggregate_metrics') is not True:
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
        sample_dir = Path(session['trace_dir'])
        # Amortize the gzip read over all events from this recording, without
        # retaining camera images or joining IDs across camera streams.
        role_counts: tuple[dict[int, int], dict[int, int]] | None = None
        for event in truth.get('events', ()):
            tally['reviewed_event_records'] += 1
            if (fps_inside < 10 or abs(fps_inside - fps_outside) > 1e-6):
                tally['excluded_ineligible_or_unaligned_fps'] += 1
                continue
            handoff = reviewed_handoff(event, fps_inside)
            if handoff is None:
                tally['excluded_without_in_window_verified_fragments'] += 1
                continue
            tally['qualified_handoffs'] += 1
            src_end, dest_start = handoff
            gap = dest_start - src_end - 1
            outcome = 'tp' if event['event_id'] in matched else 'fn'
            key = f'{event["direction"]}_{outcome}'
            bucket = by_direction_outcome[key]
            bucket['events'] += 1
            gaps[key].append(gap)
            if gap < 0:
                bucket['track_fragment_overlap'] += 1
            elif gap == 0:
                bucket['adjacent_frames'] += 1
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
                    continue
                empty = sum(a[index] == 0 and b[index] == 0 for index in frame_numbers)
                bucket['any_both_cameras_without_tracks'] += int(empty > 0)
                bucket['entire_gap_without_tracks'] += int(empty == gap)
                bucket['both_cameras_empty_frames'] += empty
    for key, bucket in by_direction_outcome.items():
        bucket['median_gap_frames'] = median(gaps[key])
    return {
        'schema_version': 1,
        'kind': 'reviewed_real_anonymous_handoff_track_continuity',
        'source_report_sha256': sha256(raw).hexdigest(),
        'source_truth_set_sha256': sha256('\n'.join(sorted(reviewed_files)).encode()).hexdigest(),
        'method': 'Within-event human-verified fragments, in-window endpoints only; no runtime cross-camera ID or appearance matching. Gap = first destination source frame - last source source frame - 1.',
        'caveat': 'A positive track gap measures *missing annotated camera-local tracks*, not proven physical invisibility. Empty-scene ticks mean no recorded tracks on either camera, not necessarily no person in pixels. Historical reviewed-real diagnosis, not independent headline accuracy or an intervention.',
        'counts': dict(tally),
        'by_direction_p065_outcome': {key: dict(value) for key, value in sorted(by_direction_outcome.items())},
        'production_action': 'none_P065_retained',
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = analyze(args.report)
    value = json.dumps(result, indent=2, sort_keys=True) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(value, encoding='utf-8')
    print(value)


if __name__ == '__main__':
    main()
