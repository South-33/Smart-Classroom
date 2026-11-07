"""Reusable training-only negative supervision for the post-9101 compact path.

The rule is deliberately independent of the transition representation: an active
anonymous transition tick is an exit negative only when it lies outside the
evaluation association window of every physical exit truth.  This module exposes
no runner and consumes no fresh seed.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Sequence

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.training import scene_crossing as training


def guaranteed_negative_exit_ticks(example: Any, active: torch.Tensor) -> torch.Tensor:
    """Return active ticks outside every physical exit association window."""

    negative = active.clone()
    association_ms = float(training.DEFAULT_EVENT_ASSOCIATION_MS)
    for truth in example.truth_events:
        if truth.direction != "exit":
            continue
        negative &= (
            (example.timestamps_ms - float(truth.timestamp_ms)).abs()
            > association_ms + 1e-9
        )
    return negative


def add_guaranteed_negative_exit_supervision(
    examples: Sequence[Any],
    transition_probe: Any,
    *,
    device: torch.device,
) -> tuple[list[Any], dict[str, int]]:
    """Add direct exit-negative supervision only at guaranteed-negative active ticks."""

    exit_index = live.DIRECTIONS.index("exit")
    active_ticks = 0
    guaranteed_negative_ticks = 0
    newly_supervised = 0
    dense_newly_supervised = 0
    output: list[Any] = []

    with torch.inference_mode():
        for example in examples:
            if example.lifecycle_events is None:
                output.append(example)
                continue
            features, _ambiguity = transition_probe._transition_features_and_ambiguity(
                example.lifecycle_events.unsqueeze(0).to(device),
                example.people.unsqueeze(0).to(device),
            )
            active = (features[0, :, 0] > 1e-9).cpu()
            active_ticks += int(active.sum().item())
            guaranteed_negative = guaranteed_negative_exit_ticks(example, active)
            guaranteed_negative_ticks += int(guaranteed_negative.sum().item())
            if not bool(guaranteed_negative.any().item()):
                output.append(example)
                continue

            supervision = example.event_supervision_mask.clone()
            labels = example.event_labels[:, exit_index, :]
            if bool((labels[guaranteed_negative] > 0.0).any().item()):
                raise RuntimeError(
                    "guaranteed-negative transition overlaps positive exit label support"
                )
            already = (supervision[:, exit_index, :] > 0.0).any(dim=-1)
            fresh = guaranteed_negative & ~already
            count = int(fresh.sum().item())
            newly_supervised += count
            dense_newly_supervised += count * int(example.family == "dense_crowd")
            supervision[guaranteed_negative, exit_index, :] = 1.0
            output.append(replace(example, event_supervision_mask=supervision))

    return output, {
        "active_transition_ticks": active_ticks,
        "guaranteed_negative_transition_ticks": guaranteed_negative_ticks,
        "guaranteed_negative_transition_ticks_newly_supervised": newly_supervised,
        "dense_guaranteed_negative_transition_ticks_newly_supervised": (
            dense_newly_supervised
        ),
    }
