"""Freeze a physically independent adversarial source before camera rendering."""

from pipeline.passage.experiment.doorway_flow.render_aliases import _world_crossings
from pipeline.passage.experiment.local_motion_transfer.sources import (
    _cases, _worlds, freeze,
)


def test_every_new_pair_has_only_one_true_transfer_and_matched_outside_decoys():
    cases = list(_cases())
    assert len(cases) == 10
    assert sum(row["split"] == "holdout" for row in cases) == 4
    for case in cases:
        positive, control, timestamp = _worlds(case)
        crossings = _world_crossings(positive)
        assert len(crossings) == 1
        assert crossings[0][0] == "entry"
        assert abs(crossings[0][1] - timestamp) < .1
        assert _world_crossings(control) == []
        p_decoys = [a for a in positive.world.actors
                    if a.actor_id.startswith("independent-outside-")]
        c_decoys = [a for a in control.world.actors
                    if a.actor_id.startswith("independent-outside-")]
        assert p_decoys == c_decoys
        if case["outside_interference"] == "outside_two":
            assert len(p_decoys) == 2


def test_no_plan_overwrite(tmp_path):
    target = tmp_path / "plan.json"
    first = freeze(target)
    assert len(first["cases"]) == 10
    try:
        freeze(target)
    except FileExistsError:
        pass
    else:
        raise AssertionError("source freeze must be immutable")
