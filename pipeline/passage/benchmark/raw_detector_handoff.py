"""Historical-only raw detector evidence audit at reviewed camera handoffs.

The installed recordings store detector proposals *before* the camera-local
tracker decides whether a person exists. Count proposals during reviewer-bound
source/destination track gaps and compare with fully reviewed zero-crossing
sessions. Never join identities across cameras, produce new ground truth,
select real training thresholds, or inspect unopened clock-cohort predictions.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path

from pipeline.passage.benchmark.handoff_visibility import reviewed_handoff


def raw_person_proposals(row: dict, role: str) -> list[dict]:
    side = row.get(role) or {}
    if side.get('recording_available') is not True:
        return []
    if not (side.get('detector_signal') or {}).get('usable', False):
        return []
    result = []
    width, height = row['tracks'][role]['frame_size']
    for detection in side.get('detections') or ():
        if len(detection) < 6 or int(round(float(detection[5]))) != 0:
            continue
        x1, y1, x2, y2, confidence = (float(value) for value in detection[:5])
        result.append({
            'confidence': confidence,
            'width_fraction': max(0.0, x2 - x1) / width,
            'height_fraction': max(0.0, y2 - y1) / height,
            'touches_frame_edge': (
                x1 <= 4 or y1 <= 4 or x2 >= width - 4 or y2 >= height - 4
            ),
        })
    return result


def reviewed_no_crossing_frames(truth: dict) -> set[int]:
    """Return only explicit blind-reviewed no-crossing source frames.

    A file with zero crossing *events* is not a certification that its entire
    recording was reviewed. Non-event intervals need their own visual truth.
    """
    if truth.get('events'):
        return set()
    result = set()
    for interval in truth.get('hard_negative_intervals') or ():
        timing = (interval.get('details') or {}).get('review_timing') or {}
        start = timing.get('source_start_frame')
        end = timing.get('source_end_frame')
        if not isinstance(start, int) or not isinstance(end, int) or start > end:
            continue
        result.update(range(start, end + 1))
    return result


def summarize(report_path: Path, *, limit_negative_sessions: int = 60) -> dict:
    report_bytes = report_path.read_bytes()
    report = json.loads(report_bytes)
    events = []
    base = Counter()
    scanned = Counter()
    for session in report['sessions']:
        if not session.get('aggregate_metrics'):
            continue
        truth_path = Path(session['ground_truth'])
        truth = json.loads(truth_path.read_bytes())
        fps = truth['source_videos']['inside']['fps']
        if fps < 10 or fps != truth['source_videos']['outside']['fps']:
            continue
        eligible = []
        matched = {x.get('matched_truth_event_id') for x in session['event_outcomes']
                   if x.get('outcome') == 'tp'}
        for event in truth.get('events', ()):
            first = max(0, int(round(float(event['start_seconds']) * fps)))
            last = int(round(float(event['end_seconds']) * fps))
            if last >= first:
                eligible.append({
                    'session_id': session['session_id'],
                    'event_id': event['event_id'],
                    'scope': 'reviewed_event_interval',
                    'direction': event['direction'],
                    'p065_outcome': 'tp' if event['event_id'] in matched else 'fn',
                    'first': first, 'last': last,
                    'source_role': 'B' if event['direction'] == 'entry' else 'A',
                    'destination_role': 'A' if event['direction'] == 'entry' else 'B',
                    'per_role': {'A': Counter(), 'B': Counter()},
                })
            handoff = reviewed_handoff(event, fps)
            if handoff is not None and handoff[1] - handoff[0] >= 2:
                eligible.append({
                    'session_id': session['session_id'],
                    'event_id': event['event_id'],
                    'scope': 'verified_within_event_handoff_gap',
                    'direction': event['direction'],
                    'p065_outcome': 'tp' if event['event_id'] in matched else 'fn',
                    'first': handoff[0] + 1, 'last': handoff[1] - 1,
                    'gap_frames': handoff[1] - handoff[0] - 1,
                    'source_role': 'B' if event['direction'] == 'entry' else 'A',
                    'destination_role': 'A' if event['direction'] == 'entry' else 'B',
                    'per_role': {'A': Counter(), 'B': Counter()},
                })
        negative_frames = reviewed_no_crossing_frames(truth)
        negative = bool(negative_frames) and base['zero_crossing_sessions'] < limit_negative_sessions
        if not eligible and not negative:
            continue
        scanned['sessions'] += 1
        if negative:
            base['zero_crossing_sessions'] += 1
        for role in ('A', 'B'):
            frames = defaultdict(list)
            for e in eligible:
                for index in range(e['first'], e['last'] + 1):
                    frames[index].append(e)
            p = Path(session['trace_dir']) / f'camera_{role}.samples.jsonl.gz'
            with gzip.open(p, 'rt', encoding='utf-8') as source:
                for line in source:
                    row = json.loads(line)
                    index = int(row['sample_index'])
                    relevant = frames.get(index)
                    reviewed_negative_tick = negative and index in negative_frames and index % 15 == 0
                    if not relevant and not reviewed_negative_tick:
                        continue
                    tracks = row['tracks'][role]['tracks']
                    proposals = raw_person_proposals(row, role)
                    if reviewed_negative_tick:
                        base[role + '_1fps_ticks'] += 1
                        if not tracks:
                            base[role + '_trackless_1fps_ticks'] += 1
                            base[role + '_trackless_1fps_with_person_proposal'] += int(bool(proposals))
                            base[role + '_trackless_1fps_with_clipped_proposal'] += int(
                                any(p['touches_frame_edge'] for p in proposals)
                            )
                    for e in relevant or ():
                        c = e['per_role'][role]
                        c['sampled_ticks'] += 1
                        c['untracked_ticks'] += int(not tracks)
                        c['untracked_with_raw_person'] += int(not tracks and bool(proposals))
                        c['untracked_with_clipped_raw_person'] += int(
                            not tracks and any(p['touches_frame_edge'] for p in proposals)
                        )
                        c['all_raw_person'] += len(proposals)
        events.extend(eligible)
    totals = Counter()
    by_scope_outcome: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    witnesses = []
    for e in events:
        c = by_scope_outcome[e['scope']][e['p065_outcome']]
        c['reviewed_events'] += 1
        source = e['per_role'][e['source_role']]
        dest = e['per_role'][e['destination_role']]
        c['any_raw_untracked_in_source'] += int(source['untracked_with_raw_person'] > 0)
        c['any_raw_untracked_in_destination'] += int(dest['untracked_with_raw_person'] > 0)
        c['any_raw_untracked_in_either'] += int(
            source['untracked_with_raw_person'] > 0 or dest['untracked_with_raw_person'] > 0
        )
        c['any_clipped_raw_untracked_in_either'] += int(
            source['untracked_with_clipped_raw_person'] > 0
            or dest['untracked_with_clipped_raw_person'] > 0
        )
        c['source_untracked_with_raw_ticks'] += source['untracked_with_raw_person']
        c['destination_untracked_with_raw_ticks'] += dest['untracked_with_raw_person']
        if len(witnesses) < 24 and (
            source['untracked_with_raw_person'] or dest['untracked_with_raw_person']
        ):
            witnesses.append({
                'session': e['session_id'], 'reviewed_event_id': e['event_id'],
                'scope': e['scope'], 'p065_outcome': e['p065_outcome'],
                'direction': e['direction'],
                'sampled_frames': e['last'] - e['first'] + 1,
                'source_untracked_person_proposal_ticks': source['untracked_with_raw_person'],
                'destination_untracked_person_proposal_ticks': dest['untracked_with_raw_person'],
            })
        totals[e['scope']] += 1
    return {
        'kind': 'historical_pretracker_person_proposals_during_reviewed_handoff_gaps',
        'source_report_sha256': sha256(report_bytes).hexdigest(),
        'population': {'aggregate_sessions_read': scanned['sessions'], **dict(totals)},
        'p065_outcomes_by_scope': {
            scope: {outcome: dict(values) for outcome, values in groups.items()}
            for scope, groups in by_scope_outcome.items()
        },
        'zero_crossing_1fps_control': dict(base),
        'example_reviewed_witnesses': witnesses,
        'limitations': (
            'Detections are camera-local class-0 proposals, not tracked person identities or '
            'proof of the reviewed actor. The 1-FPS control is sampled ONLY inside explicit '
            'visually reviewed no-crossing frame intervals; it can contain real people. '
            'Those rates are not false-positive probabilities. The real historical report '
            'is prediction-selected, so none of this is model training/selection, blind '
            'headline accuracy, or a calibrated camera-plane model.'
        ),
        'production_action': 'none_P065_retained',
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--negative-sessions', type=int, default=60)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.report, limit_negative_sessions=args.negative_sessions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps({k: result[k] for k in (
        'population', 'p065_outcomes_by_scope', 'zero_crossing_1fps_control',
    )}, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
