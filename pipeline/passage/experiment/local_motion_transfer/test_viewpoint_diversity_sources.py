from pipeline.passage.experiment.local_motion_transfer import (
    viewpoint_diversity_sources as source,
    stress_sources,
)


def test_new_worlds_are_complete_and_preselected_before_rendering():
    cases = source.cases()
    assert len(cases) == 12
    assert [row["split"] for row in cases].count("train") == 8
    assert [row["split"] for row in cases].count("development") == 4
    assert len({row["seed"] for row in cases}) == len(cases)
    assert len({(row["inside_yaw_deg"], row["outside_yaw_deg"])
                for row in cases}) == len(cases)
    for case in cases:
        arms = source.actors_for(case)
        for arm in ("positive", "control"):
            actual = sorted(d for d, _ in stress_sources._crossings(arms[arm]))
            assert actual == sorted(case["positive_directions"]
                                    if arm == "positive"
                                    else case["control_directions"])


def test_controls_include_both_zero_crossing_and_one_crossing_retreats():
    cases = source.cases()
    assert sum(not c["control_directions"] for c in cases) == 6
    assert sum(len(c["control_directions"]) for c in cases) == 6
    assert max(c["inside_hfov_deg"] for c in cases) > 120
    assert min(c["inside_yaw_deg"] for c in cases) < -30
