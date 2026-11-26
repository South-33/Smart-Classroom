import numpy as np

from pipeline.passage.experiment.transfer_feasibility.full_row_continuity import (
    fit, project, projection, row_geometry,
)
from pipeline.passage.experiment.transfer_feasibility.coherent_region_motion import project_rows
from pipeline.passage.experiment.transfer_feasibility.ground_region_capacity import NORMALS


def boxes(points,radius):
    return np.asarray(points)@NORMALS.T+radius


def test_vector_projection_matches_original():
    geometry=row_geometry(boxes([[0.,.4],[1.,-.4]],.2),['inside','outside'])
    planes,rhs,polys,_=geometry
    x=np.array([[1.,1.],[-1.,-1.]])
    assert np.allclose(project(x,projection(polys),planes,rhs),project_rows(x,polys,planes,rhs))


def test_full_fit_can_change_measured_shape_to_connect():
    b=boxes([[0.,.2],[.2,.2],[.4,.2]],.06)
    geometry=row_geometry(b,['inside']*3)
    target=np.array([[.3,0.],[.1,0.]])
    result=fit(geometry,target,np.array([1.,10.]),np.array([.21,.21]))
    assert result['strict']
    assert 0.<result['motion_lower']<=result['motion_cost']
    assert result['motion_cost']-result['motion_lower']<1e-5


def test_outer_reachability_and_missing_motion():
    b=boxes([[0.,.2],[.1,.2],[.8,.2]],.01)
    result=fit(row_geometry(b,['inside']*3),np.zeros((2,2)),np.zeros(2),np.array([.2,.2]))
    assert result['reason']=='outer_empty'
    b=boxes([[0.,.2],[.1,.2],[.2,.2]],.01)
    result=fit(row_geometry(b,['inside']*3),np.zeros((2,2)),np.zeros(2),np.array([.2,.2]))
    assert result['strict'] and result['motion_cost']==result['motion_lower']==0.
