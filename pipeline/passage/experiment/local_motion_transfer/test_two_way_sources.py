"""Two-way evaluation must count distinct physical actors, not track fragments."""

from pipeline.passage.experiment.local_motion_transfer import (
    stress_sources, two_way_sources,
)


def test_two_way_preselected_scenes_have_distinct_physical_truth_and_controls():
    cases = list(two_way_sources._cases())
    assert len(cases) == 8
    assert any(c["delta_ms"] < 0 for c in cases)
    assert any(abs(c["delta_ms"]) > 1400 for c in cases)
    for case in cases:
        arms = two_way_sources._arms(case)
        for actors in arms.values():
            assert len({actor.actor_id for actor in actors}) == len(actors)
        assert arms["positive"][2:] == arms["control"][2:]
        positive = stress_sources._crossings(arms["positive"])
        control = stress_sources._crossings(arms["control"])
        assert sorted(direction for direction, _ in positive) == sorted(
            (case["first_direction"], case["second_direction"])
        )
        expected_control = ([] if case["control"] == "both_retreat"
                            else [case["first_direction"]])
        assert sorted(direction for direction, _ in control) == expected_control
        assert all(abs(t - 3400) < 75 or abs(t - 3400 - case["delta_ms"]) < 75
                   for _, t in positive)


def test_two_way_plan_freezes_without_rendering_or_score_access(tmp_path):
    path = tmp_path / "plan.json"
    result = two_way_sources.freeze(path)
    assert len(result["cases"]) == 8
    assert result["training_or_threshold_selection_allowed"] is False
    assert all(c["split"] == "holdout" for c in result["cases"])
    assert all(c["start_world_ms"] >= 0 for c in result["cases"])
    assert all(c["end_world_ms"] <= 7500 for c in result["cases"])
