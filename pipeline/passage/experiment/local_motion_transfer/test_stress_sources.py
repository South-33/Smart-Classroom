"""Stress selection validates true transfer direction without model predictions."""

from pipeline.passage.experiment.local_motion_transfer.stress_sources import (
    _arms, _case_rows, _crossings, freeze,
)


def test_new_goal_walks_include_entry_and_independent_same_side_controls():
    cases = list(_case_rows())
    assert len(cases) == 6
    assert [c["control"] for c in cases].count("exit") == 3
    for case in cases:
        pair = _arms(case)
        positive = _crossings(pair["positive"])
        control = _crossings(pair["control"])
        assert len(positive) == 1
        assert positive[0][0] == "entry"
        assert [direction for direction, _ in control] == (
            ["exit"] if case["control"] == "exit" else []
        )
        assert pair["positive"][1:] == pair["control"][1:]
        assert all(actor.actor_id != "target" for actor in pair["positive"][1:])


def test_stress_freeze_is_immutable(tmp_path):
    path = tmp_path / "plan.json"
    plan = freeze(path)
    assert plan["model_selection_allowed"] is False
    assert len(plan["cases"]) == 6
    try:
        freeze(path)
    except FileExistsError:
        pass
    else:
        raise AssertionError("stress selection was overwritten")
