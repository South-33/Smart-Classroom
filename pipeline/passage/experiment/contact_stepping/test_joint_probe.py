import pytest

from pipeline.passage.experiment.contact_stepping.joint_probe import boundary_diagnostics


def test_boundary_diagnostics_detects_overlap_and_mesh_change():
    expected={name:[dict(tick=0,mesh_sha256=name,vertex_count=10)] for name in ('first','second')}
    rows=[dict(tick=0,camera_index=c,actors={name:dict(mesh_sha256=name,vertex_count=10,matches_inspection=True) for name in expected},
        actor_surface_overlap_pairs=0 if c==0 else None) for c in range(2)]
    assert boundary_diagnostics(rows,expected,1,2)==([],[])
    rows[0]['actor_surface_overlap_pairs']=3
    rows[1]['actors']['second'].update(mesh_sha256='changed',matches_inspection=False)
    assert boundary_diagnostics(rows,expected,1,2)==([dict(tick=0,camera_index=1,actors=['second'])],[dict(tick=0,pairs=3)])
    rows[1]['actors']['second']['matches_inspection']=True
    with pytest.raises(AssertionError): boundary_diagnostics(rows,expected,1,2)
    with pytest.raises(AssertionError): boundary_diagnostics(rows[:1],expected,1,2)
