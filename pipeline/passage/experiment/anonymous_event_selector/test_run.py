from types import SimpleNamespace

import torch

from pipeline.passage.experiment.anonymous_event_selector.run import (
    AnonymousEventSelector,
    candidate_features,
    collate,
    criterion,
)
from pipeline.passage.settlement import SettledEvent


def _event(direction: str, at_ms: float, lane: str = "primary") -> SettledEvent:
    return SettledEvent(
        stream_id="world", direction=direction, emitted_at_ms=at_ms,
        evidence_ids=(f"world:joint-scene:{lane}:1:0",),
        evidence_timestamps_ms=(at_ms - 700.0,), settlement="single",
    )


def test_candidate_features_use_anonymous_evidence_and_preserve_lane_and_order():
    example = SimpleNamespace(timestamps_ms=torch.arange(101, dtype=torch.float64) * 100)
    sequence = torch.zeros((70, 46), dtype=torch.float32)
    sequence[:, 40:44] = torch.tensor([.75, .2, .6, .35])
    group = (_event("exit", 5100), _event("exit", 5700, "overflow"))
    indices, metadata = candidate_features(example, sequence, group)
    assert indices.tolist() == [35, 41]
    assert tuple(metadata.shape) == (2, 12)
    assert metadata[:, 0].tolist() == [1, 1]
    assert metadata[:, 1].tolist() == [0, 1]
    assert abs(float(metadata[0, 8]) - 0.6) < 1e-6
    assert abs(float(metadata[1, 8]) - 0.35) < 1e-6
    assert metadata[0, 6] < 3.0  # competing future exit is in the group
    assert metadata[1, 5] < 3.0  # previous exit is in the group


def test_selector_has_per_event_logits_with_null_compatible_loss():
    first = (torch.zeros((7, 46)), torch.zeros(3), torch.tensor([3, 5]),
             torch.zeros((2, 12)), torch.tensor([1.0, 0.0]))
    second = (torch.ones((3, 46)), torch.ones(3), torch.tensor([2]),
              torch.ones((1, 12)), torch.tensor([0.0]))
    frames, aux, lengths, steps, metadata, targets, valid = collate((first, second))
    model = AnonymousEventSelector()
    logits = model(frames, aux, lengths, steps, metadata)
    assert tuple(logits.shape) == (2, 2)
    assert valid.tolist() == [[True, True], [True, False]]
    loss = criterion(logits, targets, valid)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0
               for parameter in model.parameters())
