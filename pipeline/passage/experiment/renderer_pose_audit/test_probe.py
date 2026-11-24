import copy

import pytest

from pipeline.passage.experiment.renderer_pose_audit.probe import differences


def sample():
    return dict(frame=49, actor='first', mode='nla', requested_phase=16.5,
                actual_strip_times=[16.5], bones={'Root':[1.,0.]},
                meshes={'body':[[.1,.2,.3]]},root=[0.,0.,0.])


def test_pose_difference_reports_relative_mesh_and_root_separately():
    a=sample()
    b=copy.deepcopy(a)
    b['meshes']['body'][0][1]=.4
    b['root'][0]=1.
    d=differences(a,b)
    assert d['max_root_relative_vertex_difference_m']==pytest.approx(.2)
    assert d['max_bone_matrix_difference']==0
    assert d['root_difference_m']==1


def test_reject_incomplete_mesh_membership():
    a=sample()
    b=copy.deepcopy(a)
    b['meshes']={}
    with pytest.raises(ValueError):
        differences(a,b)
