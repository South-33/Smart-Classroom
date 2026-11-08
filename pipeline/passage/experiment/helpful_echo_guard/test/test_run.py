from __future__ import annotations

from types import SimpleNamespace

import torch

from pipeline.passage.experiment.helpful_echo_guard import run
from pipeline.passage.experiment.event_impact_birth.run import ImpactBirth
from pipeline.passage.experiment.causal_token_echo.run import FEATURES
from pipeline.passage.experiment.event_impact_birth.run import CONTEXT_NAMES


def test_helpful_ghost_labels_require_true_positive_gain(monkeypatch):
    cases = [
        SimpleNamespace(
            item=SimpleNamespace(world=SimpleNamespace(world_id="w")),
            family="echo_local_double_exit_clean", ghost_keys=frozenset(),
        ),
        SimpleNamespace(
            item=SimpleNamespace(world=SimpleNamespace(world_id="w")),
            family="echo_local_double_exit_ghost", ghost_keys=frozenset({("A", 3)}),
        ),
    ]
    monkeypatch.setattr(run.first, "_score_one", lambda example, *_: example)
    helpful, summary = run._helpful_cases(
        cases, [{"tp": 1, "fp": 0}, {"tp": 2, "fp": 1}], [None, None], None, None,
    )
    assert helpful == [False, True]
    assert summary["helpful_ghost_cases"] == 1


class _Constant(torch.nn.Module):
    def forward(self, x):
        return x.new_zeros(x.shape[0])


def test_gate_rejects_suppressing_helpful_ghost_even_if_aggregate_tp_matches():
    def report(tp, fp, duplicates):
        return {
            "total": {"tp": tp, "fp": fp, "fn": 0, "duplicates": duplicates, "wrong_direction": 0},
            "families": {
                "echo_double_ghost": {"tp": tp // 2, "fp": fp // 2, "fn": 0},
                "echo_double_jitter": {"tp": tp - tp // 2, "fp": fp - fp // 2, "fn": 0},
            },
        }
    feature = (0.0,) * (len(FEATURES) + len(CONTEXT_NAMES))
    cases = [SimpleNamespace(ghost_keys=frozenset({("A", 9)}), family="echo_double_ghost")]
    births = [[ImpactBirth(("A", 9), feature, True, False)]]
    removals = {
        "echo_double_ghost": {"genuine": 0, "harmful_injected": 2},
        "echo_double_jitter": {"genuine": 0, "harmful_injected": 2},
    }
    gate = run._gate(
        _Constant(), cases, births, [True], 0.4,
        report(10, 4, 4), report(10, 0, 0), removals, min_gain=2,
    )
    assert gate["helpful_ghost_routes_removed"] == 1
    assert gate["checks"]["preserve_all_helpful_echo_routes"] is False
    assert gate["pass"] is False
