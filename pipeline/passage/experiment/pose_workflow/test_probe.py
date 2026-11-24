import pytest

from pipeline.passage.experiment.pose_workflow.probe import compare


def test_compare_requires_exact_sample_membership_and_values():
    rows=[dict(actor='a',tick=t,max_bone_difference=0.,max_root_difference_m=0.,
               max_vertex_difference_m=0.,pose_change_from_initial=.1 if t else 0.) for t in (0,1)]
    args=(['a'],range(2),{0,1})
    assert compare({'x':rows},{'x':rows},*args)['x']['exact_rows']
    modified=[dict(r,max_bone_difference=.00001) for r in rows]
    assert not compare({'x':rows},{'x':modified},*args)['x']['exact_rows']
    with pytest.raises(ValueError):
        compare({'x':rows},{'x':rows[:-1]},*args)
