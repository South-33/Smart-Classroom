"""Crowd refit must only consume diagnosed sources, never reserved RGB."""

import json

import pytest

from pipeline.passage.experiment.local_motion_transfer import two_way_crowd_fit


def test_crowd_refit_requires_six_preselected_reserved_families(tmp_path):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({
        "kind": "independent_two_way_physical_source_plan_v1",
        "training_or_threshold_selection_allowed": False, "cases": [],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="six independent"):
        two_way_crowd_fit.fit(plan, tmp_path / "new")


def test_crowd_refit_does_not_overwrite_frozen_weights(tmp_path):
    stem = tmp_path / "candidate"
    stem.with_name("candidate-entry.pt").write_bytes(b"already-frozen")
    with pytest.raises(FileExistsError, match="may not be overwritten"):
        two_way_crowd_fit.fit(tmp_path / "nonexistent.json", stem)
