from types import SimpleNamespace

import torch

from pipeline.passage.experiment.anonymous_event_cardinality.run import (
    GAP_MS,
    anonymous_envelope,
    cardinality_veto,
    group_events,
    group_features,
)
from pipeline.passage.settlement import SettledEvent


def _event(direction, emitted):
    return SettledEvent("world", direction, emitted, (str(emitted),), (emitted - 500,), "single")


def _scene():
    return SimpleNamespace(
        people=torch.zeros((81, 2, 8, 93)),
        people_mask=torch.zeros((81, 2, 8), dtype=torch.bool),
        camera_meta=torch.zeros((81, 2, 4)),
        timestamps_ms=torch.arange(81, dtype=torch.float64) * 100,
    )


def test_grouping_uses_only_emission_timing_and_allows_two_true_close_events():
    events = (_event("exit", 6000), _event("entry", 1000),
              _event("exit", 1200), _event("exit", 6100))
    grouped = group_events(events)
    assert tuple(len(group) for group in grouped) == (2, 2)
    assert grouped[0][0].direction == "entry"
    assert grouped[1][0].emitted_at_ms == 6000
    assert GAP_MS < 6000 - 1200


def test_envelope_merges_duplicate_boxes_without_identity():
    example = _scene()
    example.people_mask[:, 0, 0] = True
    example.people[:, 0, 0, :4] = torch.tensor((0.5, 0.5, 0.1, 0.3))
    logits = torch.zeros((81, 2, 2))
    before = anonymous_envelope(example, logits)
    example.people_mask[:, 0, 1] = True
    example.people[:, 0, 1, :4] = example.people[:, 0, 0, :4]
    assert torch.equal(before, anonymous_envelope(example, logits))


def test_group_features_use_only_steps_before_group_closure():
    example = _scene()
    source = torch.arange(81).float().unsqueeze(-1).repeat(1, 44)
    features, aux = group_features(example, source, (_event("exit", 2000), _event("exit", 2500)))
    assert features[0, 0] == 0
    assert features[-1, 0] == 49  # 2500 + 2400 ms closure
    assert aux[1] == 2 / 5
    assert features[:, -1].sum() == 2


def test_confident_one_exit_count_removes_only_second_proposal():
    events = (_event("exit", 2000), _event("exit", 2500))
    probs = torch.zeros((2, 6))
    probs[1, 0], probs[1, 1] = 0.01, 0.98
    kept, removed = cardinality_veto(events, probs, confidence=0.9)
    assert kept == [events[0]]
    assert removed == [events[1]]


def test_confident_two_exit_count_keeps_both_real_proposals():
    events = (_event("exit", 2000), _event("exit", 2500))
    probs = torch.zeros((2, 6))
    probs[1, 2] = 0.99
    kept, removed = cardinality_veto(events, probs, confidence=0.9)
    assert kept == list(events)
    assert not removed
