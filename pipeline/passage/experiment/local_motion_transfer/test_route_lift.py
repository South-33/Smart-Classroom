"""Prevent new evaluation routes from leaking into expanded model training."""

import json

import pytest

from pipeline.passage.experiment.local_motion_transfer.route_lift_fit import fit
from pipeline.passage.experiment.local_motion_transfer.route_lift_sources import (
    CASES, freeze,
)
from pipeline.passage.experiment.local_motion_transfer.stress_sources import (
    _arms, _crossings,
)


def test_reserved_routes_and_direction_controls_are_physically_valid(tmp_path):
    target = tmp_path / "future-plan.json"
    plan = freeze(target)
    assert len(CASES) == len(plan["cases"]) == 6
    assert not plan["model_selection_allowed"]
    for case in plan["cases"]:
        pair = _arms(case)
        assert [event[0] for event in _crossings(pair["positive"])] == ["entry"]
        assert [event[0] for event in _crossings(pair["control"])] == (
            ["exit"] if case["control"] == "exit" else []
        )
    with pytest.raises(FileExistsError):
        freeze(target)


def test_v3_fit_rejects_sources_outside_consumed_allowlist_before_training(tmp_path):
    plan = tmp_path / "future.json"
    plan.write_text(json.dumps({"cases": [{"seed": n} for n in range(6)],
                                "model_selection_allowed": False}), encoding="utf-8")
    unused = tmp_path / "unused-source.json"
    unused.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="explicitly consumed"):
        fit([(unused, tmp_path)], plan, tmp_path / "model.pt",
            tmp_path / "model.json")
    assert not (tmp_path / "model.pt").exists()
