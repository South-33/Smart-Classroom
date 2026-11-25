import numpy as np
import pytest
from shapely.geometry import Point, box

from pipeline.passage.experiment.contact_stepping.notre_dame_shape_bound import (
    box_faces, clip, floor_constraints, near_region, vertices, volume,
)


def test_clip_corner_and_empty_volume():
    f = box_faces(np.zeros(3), np.ones(3))
    n = np.ones(3)/np.sqrt(3)
    v = vertices(clip(f, n, .5/np.sqrt(3)))
    assert len(v) == 4
    assert np.max(v.sum(axis=1)) == pytest.approx(.5)
    assert not clip(f, n, -.1)


def test_floor_constraints_transform_reference_coordinates():
    r = np.array([[[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]]])
    t = np.array([[0., 0., .1]])
    n, b = floor_constraints((r,t), (np.zeros(3), np.array([0.,0.,1.])), .02)
    np.testing.assert_allclose(n, [[1.,0.,0.]])
    np.testing.assert_allclose(b, [.12])
    v = vertices(volume(-np.ones(3), np.ones(3), [(n,b)]))
    assert v[:,0].max() == pytest.approx(.12)


def test_contact_region_allows_resultant_between_points_but_not_outside():
    f = box_faces(np.array([-.2,-.1,-.01]), np.array([.2,.1,.1]))
    basis = np.diag([1.,-1.,-1.])
    region = near_region(f, np.eye(3), np.zeros(3), np.zeros(3), basis, box(-1,-1,1,1))
    assert region.covers(Point(0,0))
    assert region.distance(Point(.3,0)) == pytest.approx(.1)
    assert near_region(f, np.eye(3), np.array([0.,0.,.1]), np.zeros(3), basis,
                       box(-1,-1,1,1)) is None
