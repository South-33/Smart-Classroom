"""Physical event truth is declared before exit-head model selection."""

import pytest

from pipeline.passage.experiment.local_motion_transfer.exit_sources import (
    _arms, _cases, freeze,
)
from pipeline.passage.experiment.local_motion_transfer.stress_sources import _crossings


def test_exit_pairs_have_one_exit_and_no_unrelated_transfers():
    cases = list(_cases())
    assert len(cases) == 12
    assert sum(c["split"] == "train" for c in cases) == 8
    assert sum(c["split"] == "holdout" for c in cases) == 4
    assert sum(c["control"] == "entry" for c in cases) == 6
    for case in cases:
        pair = _arms(case)
        truth = _crossings(pair["positive"])
        assert len(truth) == 1 and truth[0][0] == "exit"
        controls = _crossings(pair["control"])
        assert [d for d, _ in controls] == (
            ["entry"] if case["control"] == "entry" else []
        )
        assert pair["positive"][1:] == pair["control"][1:]


def test_exit_source_selection_is_immutable(tmp_path):
    path = tmp_path / "source-plan.json"
    plan = freeze(path)
    assert len(plan["cases"]) == 12
    assert plan["no_cross_camera_identity"]
    with pytest.raises(FileExistsError):
        freeze(path)
