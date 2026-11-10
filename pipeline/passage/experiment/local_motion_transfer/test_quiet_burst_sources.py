"""Quiet/burst held-out world truth remains independent of neural events."""

from pipeline.passage.experiment.local_motion_transfer import (
    quiet_burst_sources, stress_sources,
)


def test_source_bursts_are_same_side_and_real_crossings_are_separate():
    assert len(quiet_burst_sources.CASES) == 6
    assert {row[-1] for row in quiet_burst_sources.CASES} == {"early", "late", "overlap"}
    for seed, first, second, delta, control, burst in quiet_burst_sources.CASES:
        case = dict(seed=seed, first_direction=first, second_direction=second,
                    delta_ms=delta, control=control, burst=burst)
        arms = quiet_burst_sources._arms(case)
        assert len(arms["positive"]) == len(arms["control"]) == 4
        assert arms["positive"][2:] == arms["control"][2:]
        # The matched target approach must be geometrically identical until
        # the retreat/crossing decision, not offset by a target start position.
        assert arms["positive"][0].floor_trajectory[:3] == arms["control"][0].floor_trajectory[:3]
        assert arms["positive"][1].floor_trajectory[:3] == arms["control"][1].floor_trajectory[:3]
        assert sorted(direction for direction, _ in stress_sources._crossings(arms["positive"])) == sorted((first, second))
        control_directions = [] if control == "both_retreat" else [first]
        assert sorted(direction for direction, _ in stress_sources._crossings(arms["control"])) == control_directions


def test_frozen_plan_has_all_six_physical_pairs(tmp_path):
    plan = quiet_burst_sources.freeze(tmp_path/"future.json")
    assert len(plan["cases"]) == 6
    assert plan["predeclared_gate"] == {"min_tp": 14, "max_fp": 0}
    assert sum(2 + len(c["control_directions"]) for c in plan["cases"]) == 16
    assert all(c["split"] == "holdout" for c in plan["cases"])
