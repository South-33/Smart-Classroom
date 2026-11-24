import pytest

from pipeline.passage.training.pose_qualification import summarize


def test_pose_gate_checks_complete_coverage_and_agreement():
    rows = [dict(actor='a', tick=t, max_bone_difference=0., max_root_difference_m=0.,
                 max_vertex_difference_m=0., pose_change_from_initial=.1 if t else 0.)
            for t in (0, 1)]
    args = (['a'], range(2), {0, 1})
    assert summarize(rows, *args)['passed']
    with pytest.raises(ValueError):
        summarize(rows[:-1], *args)
    with pytest.raises(ValueError):
        summarize([rows[0], dict(rows[1], max_vertex_difference_m=None)], *args)
    assert not summarize([rows[0], dict(rows[1], max_vertex_difference_m=.001)], *args)['passed']
    assert not summarize([dict(r, pose_change_from_initial=0.) for r in rows], *args)['passed']
