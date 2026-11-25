import numpy as np
from shapely.geometry import MultiPoint
from shapely.ops import unary_union
from shapely.geometry import Polygon

from pipeline.passage.experiment.contact_stepping.notre_dame_curved_sole import (
    footprint, lower_surface, measure,
)


def test_lower_surface_enforces_both_height_bounds():
    xy=np.array([[0.,0.],[.1,0.]])
    constraints=[(np.array([[.2,0.,-1.],[0.,0.,1.]]),np.array([0.,.025]))]
    v=lower_surface(xy,constraints)
    np.testing.assert_allclose(v[:,2],[0.,.020])
    assert lower_surface(xy,[(constraints[0][0],np.array([0.,.015]))]) is None
    assert lower_surface(xy,[(np.array([[1.,0.,0.]]),np.array([.01]))]) is None


def test_mesh_footprint_has_fixed_dense_material_samples():
    ref=np.array([[0.,0.,.03],[.13,-.04,.04],[.13,.04,.04],[.23,0.,.03]])
    xy,faces=footprint(ref)
    hull=MultiPoint(ref[:,:2]).convex_hull.buffer(.015,quad_segs=4)
    mesh=unary_union([Polygon(xy[f]) for f in faces])
    assert mesh.symmetric_difference(hull).area < 1e-8
    assert len(xy)>500


def test_contact_checks_same_material_points_and_cop():
    corners=np.array([[[1.,-1.,0.],[-1.,-1.,0.],[-1.,1.,0.],[1.,1.,0.]]])
    analog=np.zeros((25,6,5))
    analog[:,2]=-300
    data=dict(corners=corners,analog=analog,plate_channels=np.arange(6)[None],
              origins=np.zeros((1,3)))
    common=(np.zeros(3),np.array([0.,0.,1.]))
    pose=(np.broadcast_to(np.eye(3),(25,3,3)),np.zeros((25,3)))
    v=np.array([[-.1,-.1,0.],[.1,-.1,0.],[.1,.1,0.],[-.1,.1,0.]])
    assert measure(data,pose,v,common,[1],-1)["passed"]
    assert not measure(data,pose,v+[0.,0.,.04],common,[1],-1)["passed"]
    analog[:,4]=150
    assert not measure(data,pose,v,common,[1],-1)["passed"]
