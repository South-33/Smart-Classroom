"""Reusable source-only P065 adequacy scoring for synthetic Passage worlds.

This module exists to answer one question before candidate training: does a
synthetic source naturally reproduce enough observable P065 close-count misses
to make a later intervention measurable?

It keeps the installed P065 checkpoint and production settlement unchanged.
Callers own source construction and acceptance criteria.  This module owns the
repeated scoring, matching, close-miss extraction, and standard summaries.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch

from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training import train as scorer
from pipeline.passage.training.curriculum import CurriculumWorld
from pipeline.passage.training.resource_policy import (
    exclusive_heavy_job,
    lower_current_process_priority,
)


WorldMetadata = Callable[
    [CurriculumWorld, training.SceneCrossingExample],
    Mapping[str, Any],
]

ROOT = Path(__file__).resolve().parents[3]

_WORLD_RESERVED_KEYS = {
    "world_id",
    "family",
    "pattern",
    "close_fn",
    "events",
    "truths",
    "observable_truths",
    "matched_events",
    "matched_observable_truths",
    "selected_pairs",
}


def close_rows(
    example: training.SceneCrossingExample,
    events: Sequence[Any],
    *,
    close_min_ms: float = 750.0,
    close_max_ms: float = 3_000.0,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Return observable unmatched truths that have a matched same-direction peer."""

    truth = list(example.truth_events)
    selected, matched_events, matched_truth = scorer._match_events_to_truth(
        events,
        truth,
        event_association_ms=training.DEFAULT_EVENT_ASSOCIATION_MS,
    )
    observable = set(example.observable_event_keys)
    matched_truth_indices = {
        index for index in matched_truth if truth[index].key in observable
    }

    rows: list[dict[str, Any]] = []
    for truth_index, target in enumerate(truth):
        if target.key not in observable or truth_index in matched_truth_indices:
            continue
        peers = []
        for peer_index in matched_truth_indices:
            peer = truth[peer_index]
            if str(peer.direction) != str(target.direction):
                continue
            gap = abs(float(peer.timestamp_ms) - float(target.timestamp_ms))
            if close_min_ms <= gap <= close_max_ms:
                peers.append((gap, peer_index, peer))
        if not peers:
            continue

        gap, _peer_index, peer = min(peers, key=lambda row: (row[0], row[1]))
        rows.append(
            {
                "world_id": example.world_id,
                "family": example.family,
                "target_key": list(target.key),
                "target_direction": str(target.direction),
                "target_timestamp_ms": float(target.timestamp_ms),
                "peer_key": list(peer.key),
                "peer_timestamp_ms": float(peer.timestamp_ms),
                "peer_gap_ms": float(gap),
                "settled_events": len(events),
                "observable_truths": sum(item.key in observable for item in truth),
                "matched_observable_truths": len(matched_truth_indices),
            }
        )

    counts = {
        "events": len(events),
        "truths": len(truth),
        "observable_truths": sum(item.key in observable for item in truth),
        "matched_events": len(matched_events),
        "matched_observable_truths": len(matched_truth_indices),
        "selected_pairs": len(selected),
    }
    return rows, counts


def summarize_close_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    worlds: int,
) -> dict[str, Any]:
    """Return the common source-adequacy summary used by Passage research."""

    by_family = Counter(str(row["family"]) for row in rows)
    by_direction = Counter(str(row["target_direction"]) for row in rows)
    over_900 = sum(float(row["peer_gap_ms"]) > 900.0 for row in rows)
    return {
        "worlds": int(worlds),
        "close_fn": len(rows),
        "close_fn_over_900_ms": over_900,
        "families_with_two_close_fn": sum(value >= 2 for value in by_family.values()),
        "by_family": dict(sorted(by_family.items())),
        "by_direction": dict(sorted(by_direction.items())),
        "gap_bins": {
            "750-900": sum(750.0 <= float(row["peer_gap_ms"]) <= 900.0 for row in rows),
            "900-1600": sum(900.0 < float(row["peer_gap_ms"]) <= 1_600.0 for row in rows),
            "1600-2200": sum(1_600.0 < float(row["peer_gap_ms"]) <= 2_200.0 for row in rows),
            "2200-3000": sum(2_200.0 < float(row["peer_gap_ms"]) <= 3_000.0 for row in rows),
        },
    }


def score_p065_close_source(
    items: Sequence[CurriculumWorld],
    *,
    source: Path,
    action: str,
    progress_every: int = 24,
    world_metadata: WorldMetadata | None = None,
    close_min_ms: float = 750.0,
    close_max_ms: float = 3_000.0,
) -> dict[str, Any]:
    """Replay unchanged P065 over a synthetic source and extract close misses.

    The result is intentionally threshold-free.  Callers freeze and apply their
    own source-adequacy criteria after this function returns.
    """

    if progress_every < 1:
        raise ValueError("progress_every must be positive")
    if close_min_ms < 0.0 or close_max_ms < close_min_ms:
        raise ValueError("invalid close-miss gap range")

    population = tuple(items)
    model, _meta = training._load_weights_for_decoder_recalibration(source)
    thresholds, prominence = training._decoder_settings_from_checkpoint(source)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    close: list[dict[str, Any]] = []
    worlds: list[dict[str, Any]] = []
    with exclusive_heavy_job(ROOT, action=action):
        lower_current_process_priority()
        for index, item in enumerate(population, 1):
            example = training._example_for_item(item)
            logits = training._logits_for_examples(model, [example], device=device)[0]
            events = training._events_for_logits(
                example,
                logits,
                thresholds=thresholds,
                peak_prominence=prominence,
            )
            rows, counts = close_rows(
                example,
                events,
                close_min_ms=close_min_ms,
                close_max_ms=close_max_ms,
            )
            close.extend(rows)

            metadata = dict(world_metadata(item, example)) if world_metadata else {}
            collisions = _WORLD_RESERVED_KEYS.intersection(metadata)
            if collisions:
                raise ValueError(
                    "world metadata uses reserved keys: "
                    + ", ".join(sorted(collisions))
                )
            worlds.append(
                {
                    "world_id": example.world_id,
                    "family": example.family,
                    "pattern": str(getattr(item.world, "pattern", "unknown")),
                    **metadata,
                    "close_fn": len(rows),
                    **counts,
                }
            )

            if index % progress_every == 0 or index == len(population):
                print(
                    json.dumps(
                        {
                            "phase": "source_adequacy_score",
                            "done": index,
                            "total": len(population),
                            "close_fn_so_far": len(close),
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )

    return {
        "close_rows": close,
        "world_rows": worlds,
        "summary": summarize_close_rows(close, worlds=len(worlds)),
    }
