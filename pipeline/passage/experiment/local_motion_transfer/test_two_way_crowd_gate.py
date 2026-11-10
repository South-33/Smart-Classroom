"""Frozen candidate binding precedes reading any reserved crowd RGB."""

import json

import pytest
import torch

from pipeline.passage.experiment.local_motion_transfer.two_way_crowd_gate import (
    _load_frozen_models,
)


def test_new_crowd_gate_rejects_unmatched_plan_without_loading_weights(tmp_path):
    plan = tmp_path / "reserved.json"
    plan.write_text("{}", encoding="utf-8")
    stem = tmp_path / "candidate"
    stem.with_suffix(".json").write_text(json.dumps({
        "kind": "frozen_crowd_refit_motion_heads_v1",
        "reserved_plan_sha256": "not-matching",
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="no longer match freeze"):
        _load_frozen_models(stem, plan, torch.device("cpu"))
