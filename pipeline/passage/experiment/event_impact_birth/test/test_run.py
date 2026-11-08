from __future__ import annotations

from types import SimpleNamespace

import torch

from pipeline.passage.experiment.event_impact_birth.run import (
    CONTEXT_NAMES, ImpactBirth, _context, _gate, _threshold,
)
from pipeline.passage.experiment.causal_token_echo.run import FEATURES


def _example():
    return SimpleNamespace(
        timestamps_ms=torch.tensor([0.0, 100.0, 200.0], dtype=torch.float64),
        people_mask=torch.zeros(3, 2, 8, dtype=torch.bool),
        camera_meta=torch.zeros(3, 2, 12),
    )


def test_causal_context_cannot_read_logits_from_future_ticks():
    example = _example()
    scores = torch.zeros(3, 2, 2)
    future = scores.clone()
    future[1:] = 8
    assert _context(example, scores, -1) == (0.0,) * len(CONTEXT_NAMES)
    assert _context(example, scores, 50) == _context(example, future, 50)
    assert _context(example, scores, 100) != _context(example, future, 100)
    future[1] = 0
    future[2] = -8
    assert _context(example, scores, 100) == _context(example, future, 100)


class _Score(torch.nn.Module):
    def forward(self, features):
        return features[:, 0]


def test_strict_birth_threshold_never_removes_any_genuine_birth():
    feature_length = len(FEATURES) + len(CONTEXT_NAMES)
    def birth(key, score, injected, harmful):
        return ImpactBirth(("A", key), (score, *(0.0 for _ in range(feature_length - 1))), injected, harmful)
    cutoff, details = _threshold(_Score(), [[
        birth(1, 0.1, False, False),
        birth(2, 0.9, True, True),
        birth(3, -0.2, False, False),
    ]])
    assert details["genuine_removed"] == 0
    assert details["selected_causal_positive_births"] == 1
    assert cutoff > details["max_genuine_score"]


def test_event_gate_preserves_true_crossings_and_each_arm():
    def score(tp, fp, fn, duplicates):
        return {
            "total": {"tp": tp, "fp": fp, "fn": fn, "duplicates": duplicates, "wrong_direction": 0},
            "families": {
                "echo_single_ghost": {"tp": tp // 2, "fp": fp // 2, "fn": fn // 2},
                "echo_single_jitter": {"tp": tp - tp // 2, "fp": fp - fp // 2, "fn": fn - fn // 2},
            },
        }
    before = score(10, 4, 0, 4)
    after = score(10, 0, 0, 0)
    removals = {
        "echo_single_ghost": {"genuine": 0, "harmful_injected": 2},
        "echo_single_jitter": {"genuine": 0, "harmful_injected": 2},
    }
    assert _gate(before, after, removals, minimum_reduction=2)["pass"] is True
    assert _gate(before, score(9, 0, 1, 0), removals, minimum_reduction=2)["pass"] is False
    removals["echo_single_ghost"]["genuine"] = 1
    assert _gate(before, after, removals, minimum_reduction=2)["pass"] is False
