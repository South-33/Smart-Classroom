from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from pipeline.passage.experiment.source_preserving_mediation import run
from pipeline.passage.experiment.harness.evidence_coverage import audit_helpful_echo_population


def _score(tp: int, fp: int, fn: int, duplicates: int):
    return {"total": {"tp": tp, "fp": fp, "fn": fn, "duplicates": duplicates,
                      "wrong_direction": 0},
            "families": {"echo_local_double_exit_ghost": {"tp": tp, "fp": fp, "fn": fn}}}


def test_blend_only_changes_exit_neural_scores_and_never_modifies_entry():
    original = torch.tensor([
        [[-2.0, -1.0], [1.0, 2.0]],
        [[2.0, 3.0], [3.0, 4.0]],
    ])
    filtered = torch.tensor([
        [[10.0, 20.0], [0.0, -2.0]],
        [[30.0, 40.0], [-3.0, -4.0]],
    ])
    full = run.blend_logits(original, filtered, alpha=1.0)
    zero = run.blend_logits(original, filtered, alpha=0.0)
    half = run.blend_logits(original, filtered, alpha=0.5)
    assert torch.equal(full, original)
    assert torch.equal(zero[:, 0], original[:, 0])
    assert torch.equal(zero[:, 1], filtered[:, 1])
    assert torch.equal(half[:, 1], (original[:, 1] + filtered[:, 1]) / 2)
    assert torch.equal(original[:, 0], full[:, 0])
    with pytest.raises(ValueError):
        run.blend_logits(original, filtered, alpha=1.2)
    with pytest.raises(ValueError):
        run.blend_logits(original, filtered[:-1], alpha=0.5)


def test_neural_mediation_preserves_true_crossings_in_every_family():
    details = {"genuine_route_count": 0}
    good = run._gate(
        _score(15, 8, 2, 4), _score(15, 3, 2, 1),
        minimum_gain=2, helpful_loss=0, selected_details=details,
    )
    assert good["pass"] is True
    lost = run._gate(
        _score(15, 8, 2, 4), _score(14, 2, 3, 1),
        minimum_gain=2, helpful_loss=0, selected_details=details,
    )
    assert lost["pass"] is False
    assert lost["checks"]["echo_local_double_exit_ghost:tp"] is False
    helped = run._gate(
        _score(15, 8, 2, 4), _score(15, 2, 2, 1),
        minimum_gain=2, helpful_loss=1, selected_details=details,
    )
    assert helped["pass"] is False
    assert helped["checks"]["no_helpful_echo_true_exit_lost"] is False
    details["genuine_route_count"] = 1
    assert run._gate(_score(15, 8, 2, 4), _score(15, 2, 2, 1),
                     minimum_gain=2, helpful_loss=0, selected_details=details)["pass"] is False


def test_source_hardcase_coverage_is_not_inferred_from_candidate_score():
    population = {"eligible_echo_worlds": {"local_double_exit": 30}}
    helpful = {"helpful_ghost_cases": 0, "by_family": {}}
    harmful = {"causal_cases": 5, "births": {
        "echo_local_double_exit_ghost_caused_fp": 3,
        "echo_local_double_exit_jitter_caused_fp": 2,
    }}
    coverage = audit_helpful_echo_population(
        validation_population=population, validation_helpful=helpful,
        validation_event_effects=harmful,
    )
    assert coverage["qualified"] is False
    helpful = {"helpful_ghost_cases": 2, "by_family": {
        "echo_local_double_exit_ghost": 1, "echo_local_double_exit_jitter": 1,
    }}
    coverage = audit_helpful_echo_population(
        validation_population=population, validation_helpful=helpful,
        validation_event_effects=harmful,
    )
    assert coverage["qualified"] is True


def test_teacher_hardcases_are_distinguished_from_harmful_routes(monkeypatch):
    cases = []
    for family, keys in (
        ("echo_local_double_exit_clean", frozenset()),
        ("echo_local_double_exit_ghost", frozenset({("A", 9)})),
        ("echo_local_double_exit_jitter", frozenset({("A", 9)})),
    ):
        cases.append(SimpleNamespace(
            family=family, item=SimpleNamespace(family="local_double_exit", world=SimpleNamespace(world_id="w")),
            ghost_keys=keys,
        ))
    examples = [
        {"tp": 1, "fp": 0}, {"tp": 2, "fp": 1}, {"tp": 1, "fp": 2},
    ]
    monkeypatch.setattr(run.impact, "_score_one", lambda example, *_args: example)
    info = run._physical_information(cases, examples, [None] * 3, thresholds=None, prominence=None)
    assert info["helpful"]["helpful_ghost_cases"] == 1
    assert info["helpful"]["by_family"]["echo_local_double_exit_ghost"] == 1
    assert info["event_effects"]["causal_cases"] == 1
    assert info["event_effects"]["births"]["echo_local_double_exit_jitter_caused_fp"] == 1
