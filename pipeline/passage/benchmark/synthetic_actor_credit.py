"""One-to-one physical actor-time credit for synthetic Passage event replays.

This is not a reviewed-real scorer and never matches identities across cameras.
Keep the saved-replay credit policy stable so historical synthetic comparisons
can be audited without importing a detector or Passage runtime.
"""

from __future__ import annotations

MATCH_TOLERANCE_MS = 250.0


def credit_events(events: list[dict], physical_truth: list[dict],
                  *, tolerance_ms: float = MATCH_TOLERANCE_MS) -> dict:
    """Credit each distinct synthetic physical actor at most once by event time."""
    remaining = set(range(len(events)))
    matched = []
    for truth in sorted(physical_truth, key=lambda row: row['timestamp_ms']):
        candidates = sorted(
            (abs(float(events[i]['timestamp_ms']) - float(truth['timestamp_ms'])), i)
            for i in remaining if events[i]['direction'] == truth['direction']
        )
        if candidates and candidates[0][0] <= tolerance_ms:
            dt, i = candidates[0]
            remaining.remove(i)
            matched.append({
                'physical_actor': truth['actor_id'],
                'emitted_ms': float(events[i]['timestamp_ms']),
                'error_ms': round(dt, 3),
            })
    return {
        'tp': len(matched), 'fp': len(remaining),
        'fn': len(physical_truth) - len(matched),
        'matched_actors': matched,
        'missed_actors': [item['actor_id'] for item in physical_truth
                          if item['actor_id'] not in {m['physical_actor'] for m in matched}],
        'unmatched_events': [events[i] for i in sorted(remaining)],
    }
