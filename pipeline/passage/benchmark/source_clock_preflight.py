"""Check planned synthetic render clocks before expensive acquisition or fitting.

Read only: bind the index and render specs, not pixels, predictions or scores.
The minimum extension is a planning bound, never permission to pad a video.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from pipeline.passage.scene_crossing import EVENT_SUPPORT_MAX_DELAY_MS
from pipeline.passage.training.source_binding import sha256_file


def clock_budget(events, fps, duration_seconds):
    if not math.isfinite(fps) or fps <= 0 or not math.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError('invalid render clock')
    last_tick = round(fps * duration_seconds)
    end_ms = last_tick * 1000 / fps
    times = [e['timestamp_ms'] for e in events]
    if any(type(t) not in (float, int) or not math.isfinite(t) or not 0 <= t <= end_ms for t in times):
        raise ValueError('event outside render clock')
    required_ms = max(times) + EVENT_SUPPORT_MAX_DELAY_MS if times else None
    required_tick = last_tick
    if required_ms is not None and required_ms > end_ms:
        required_tick = max(last_tick, math.ceil(required_ms * fps / 1000))
        # Compare on the actual render clock, including floating point edges.
        while required_tick * 1000 / fps < required_ms:
            required_tick += 1
        while required_tick > last_tick and (required_tick - 1) * 1000 / fps >= required_ms:
            required_tick -= 1
    return dict(truths=len(times), duration_ms=end_ms,
                minimum_tail_ms=end_ms-max(times) if times else None,
                eligible=required_tick == last_tick, source_frames=last_tick+1,
                minimum_additional_ticks=required_tick-last_tick,
                minimum_required_frames=required_tick+1)


def inspect(index: Path, *, expected_sha256: str, root: Path = Path('.')):
    if sha256_file(index) != expected_sha256:
        raise ValueError('index digest differs')
    data = json.loads(index.read_bytes())
    rows = data['rows']
    if not rows or ('scene_count' in data and len(rows) != data['scene_count']):
        raise ValueError('index extent differs')
    seen = set()
    groups = {}
    report = []
    for row in rows:
        key = tuple(row['key']) if 'key' in row else (row['group'], row['arm'])
        if len(key) != 2 or not all(isinstance(k, str) and k for k in key) or key in seen:
            raise ValueError('invalid or duplicate scene key')
        seen.add(key)
        path = root / row['spec_path']
        if sha256_file(path) != row['spec_sha256']:
            raise ValueError('spec digest differs: ' + str(path))
        spec = json.loads(path.read_bytes())
        fps = spec['fps']
        budget = clock_budget(row['events'], fps, spec['duration_seconds'])
        # An authored trajectory must actually span the planned native clock.
        for actor in spec['actors']:
            samples = actor['trajectory']['samples']
            if len(samples) != budget['source_frames'] or any(
                s['source_frame'] != i or not math.isfinite(s['timestamp_ms'])
                or abs(s['timestamp_ms'] - i*1000/fps) > .001
                for i, s in enumerate(samples)
            ):
                raise ValueError('trajectory clock differs: ' + str(path))
        result = dict(key=list(key), spec_path=row['spec_path'], spec_sha256=row['spec_sha256'], fps=fps, **budget)
        report.append(result)
        groups.setdefault(key[0], []).append(result)
    for family, arms in groups.items():
        if len({a['fps'] for a in arms}) != 1:
            raise ValueError('matched family cadence differs: ' + family)
        common = max(a['minimum_required_frames'] for a in arms)
        for a in arms:
            a['matched_family_required_frames'] = common
            a['matched_family_additional_ticks'] = common - a['source_frames']
    short = [a for a in report if not a['eligible']]
    unequal = [name for name, arms in groups.items() if len({a['source_frames'] for a in arms}) > 1]
    return dict(kind='passage_source_clock_preflight', index_sha256=expected_sha256,
                support_tail_ms=EVENT_SUPPORT_MAX_DELAY_MS, scenes=len(report), truths=sum(a['truths'] for a in report),
                short_scenes=len(short), short_scene_truths=sum(a['truths'] for a in short),
                minimum_additional_ticks=sum(a['minimum_additional_ticks'] for a in report),
                matched_family_additional_ticks=sum(a['matched_family_additional_ticks'] for a in report),
                unequal_duration_families=unequal, complete_clock=not short,
                rows=report, limits='Authored clock only. Does not verify rendered pixels, event truth, physical motion, negative exposure, or runtime sufficiency. Never pad with repeated frames.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=Path, required=True)
    parser.add_argument('--sha256', required=True)
    args = parser.parse_args()
    result = inspect(args.index, expected_sha256=args.sha256)
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result['complete_clock'] and not result['unequal_duration_families'] else 1)


if __name__ == '__main__':
    main()
