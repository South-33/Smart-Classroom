"""Unit tests for physical-time mixed-cadence gradient training helpers."""

from __future__ import annotations

import torch

from pipeline.passage.experiment.outcome_reward.physical_time_train import (
    apply_input_exclusions,
    eligible,
    rank_key,
)
from pipeline.passage.scene_crossing import SceneCrossingPhysicalTimeDirectionalModel


def test_apply_input_exclusions_zeros_target_columns() -> None:
    model = SceneCrossingPhysicalTimeDirectionalModel()
    with torch.no_grad():
        model.exit_expert.person[0].weight.fill_(1.0)
    apply_input_exclusions(model, {"exit_expert.person.0.weight": [6, 68]})
    w = model.exit_expert.person[0].weight
    assert int(w[:, 6:68].count_nonzero()) == 0
    assert int(w[:, :6].count_nonzero()) > 0
    assert int(w[:, 68:].count_nonzero()) > 0


def test_eligible_enforces_per_cadence_and_negative_gates() -> None:
    base = dict(
        tp=39, fp=8, fn=35, negative_fp=8,
        cadence={"8.0": dict(tp=31, fp=4, fn=29, negative_fp=4), "15.0": dict(tp=8, fp=4, fn=6, negative_fp=4)},
    )
    good = dict(
        tp=48, fp=0, fn=26, negative_fp=0,
        cadence={"8.0": dict(tp=38, fp=0, fn=22, negative_fp=0), "15.0": dict(tp=10, fp=0, fn=4, negative_fp=0)},
    )
    bad_neg = {**good, "negative_fp": 1}
    bad_15 = {**good, "cadence": {**good["cadence"], "15.0": dict(tp=7, fp=0, fn=7, negative_fp=0)}}
    assert eligible(good, base)
    assert not eligible(bad_neg, base)
    assert not eligible(bad_15, base)
    assert rank_key(good, dict(tp=50, fp=2)) > rank_key(good, dict(tp=40, fp=2))
