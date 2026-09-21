"""Offline diagnostics for experimental event proposals, without truth inputs."""

from __future__ import annotations

import math
from typing import Sequence

from ..settlement import SettledEvent


def merge_causal_rescues(
    base_events: Sequence[SettledEvent],
    rescue_proposals: Sequence[SettledEvent],
    *,
    suppression_ms: float,
) -> tuple[SettledEvent, ...]:
    """Audit the prototype's 'rescue unless already emitted' policy causally.

    A future base event cannot suppress a rescue made earlier. Base events at
    the same time take precedence. All base events remain, including ones that
    later duplicate a rescue. Competing rescue pairs also remain: do not hide
    their false events by secretly matching people or choosing a pair with truth.
    This finite offline comparison does not implement a production rescue policy.
    """
    if not math.isfinite(suppression_ms) or suppression_ms < 0:
        raise ValueError("suppression_ms must be finite and non-negative")
    timeline = [(event, False) for event in base_events]
    timeline.extend((event, True) for event in rescue_proposals)
    if any(not math.isfinite(event.emitted_at_ms) for event, _ in timeline):
        raise ValueError("event emission time must be finite")
    timeline.sort(key=lambda item: (
        item[0].emitted_at_ms, item[1], item[0].stream_id,
        item[0].direction, item[0].evidence_ids,
    ))
    past_base: dict[tuple[str, str], list[SettledEvent]] = {}
    accepted: list[SettledEvent] = []
    for event, is_rescue in timeline:
        key = (event.stream_id, event.direction)
        if not is_rescue:
            past_base.setdefault(key, []).append(event)
        elif any(
            abs(old_time - new_time) <= suppression_ms
            for old in past_base.get(key, ())
            for old_time in old.evidence_timestamps_ms
            for new_time in event.evidence_timestamps_ms
        ):
            continue
        accepted.append(event)
    return tuple(accepted)
