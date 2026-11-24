import pytest

from pipeline.passage.experiment.renderer_phase_correction.probe import summarize


def test_gate_requires_complete_ticks_and_pose_motion():
    rows=[dict(actor='first',tick=t,max_bone_difference=0.,max_root_difference_m=0.,
               max_vertex_difference_m=0. if t in {0,1,39,47,49,50,60,88} else None,
               pose_change_from_initial=.1 if t else 0.) for t in range(89)]
    assert summarize(rows)['passed']
    with pytest.raises(ValueError):
        summarize(rows[:-1])
    for r in rows:
        r['pose_change_from_initial']=0.
    assert not summarize(rows)['passed']
