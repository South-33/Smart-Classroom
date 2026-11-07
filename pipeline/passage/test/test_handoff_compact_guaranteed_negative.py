from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.experiment.handoff_transition_compact_pair_relation import (
    guaranteed_negative,
)


@dataclass(frozen=True)
class _Example:
    lifecycle_events: torch.Tensor
    people: torch.Tensor
    timestamps_ms: torch.Tensor
    truth_events: tuple[SimpleNamespace, ...]
    event_supervision_mask: torch.Tensor
    event_labels: torch.Tensor
    family: str


class _Probe:
    def __init__(self, active: torch.Tensor):
        self.active = active

    def _transition_features_and_ambiguity(self, lifecycle_events, reference):
        features = torch.zeros(
            lifecycle_events.shape[0], lifecycle_events.shape[1], 24,
            device=lifecycle_events.device,
        )
        features[..., 0] = self.active.to(lifecycle_events.device)
        gate = torch.ones(features.shape[:2], device=lifecycle_events.device)
        return features, gate


def _example() -> _Example:
    steps = 4
    directions = len(live.DIRECTIONS)
    return _Example(
        lifecycle_events=torch.zeros(steps, 1),
        people=torch.zeros(steps, 1),
        timestamps_ms=torch.tensor([0.0, 1000.0, 4000.0, 7000.0]),
        truth_events=(SimpleNamespace(direction="exit", timestamp_ms=0.0),),
        event_supervision_mask=torch.zeros(steps, directions, 1),
        event_labels=torch.zeros(steps, directions, 1),
        family="dense_crowd",
    )


def test_guaranteed_negative_rule_uses_physical_exit_window() -> None:
    example = _example()
    active = torch.tensor([True, True, True, False])

    negative = guaranteed_negative.guaranteed_negative_exit_ticks(example, active)

    assert negative.tolist() == [False, False, True, False]


def test_add_guaranteed_negative_supervision_changes_only_eligible_active_ticks() -> None:
    example = _example()
    probe = _Probe(torch.tensor([1.0, 1.0, 1.0, 0.0]))
    output, stats = guaranteed_negative.add_guaranteed_negative_exit_supervision(
        [example], probe, device=torch.device("cpu")
    )
    exit_index = live.DIRECTIONS.index("exit")

    assert output[0].event_supervision_mask[:, exit_index, 0].tolist() == [
        0.0, 0.0, 1.0, 0.0
    ]
    assert stats == {
        "active_transition_ticks": 3,
        "guaranteed_negative_transition_ticks": 1,
        "guaranteed_negative_transition_ticks_newly_supervised": 1,
        "dense_guaranteed_negative_transition_ticks_newly_supervised": 1,
    }


def test_guaranteed_negative_supervision_rejects_positive_label_overlap() -> None:
    example = _example()
    exit_index = live.DIRECTIONS.index("exit")
    labels = example.event_labels.clone()
    labels[2, exit_index, 0] = 1.0
    example = _Example(**{**example.__dict__, "event_labels": labels})
    probe = _Probe(torch.tensor([0.0, 0.0, 1.0, 0.0]))

    try:
        guaranteed_negative.add_guaranteed_negative_exit_supervision(
            [example], probe, device=torch.device("cpu")
        )
    except RuntimeError as error:
        assert "overlaps positive exit label support" in str(error)
    else:
        raise AssertionError("positive-label overlap must fail closed")
