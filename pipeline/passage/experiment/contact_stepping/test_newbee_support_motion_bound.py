import numpy as np

from pipeline.passage.experiment.contact_stepping.newbee_support_motion_bound import interval_bound


def test_static_point_and_unavoidable_translation():
    q=np.array([[1.,0,0,0],[1.,0,0,0]])
    p=np.array([[0.,0,.1],[0.,0,.1]])
    t=np.array([0,16])
    np.testing.assert_allclose(interval_bound(p,q,t,[0],[(-.2,.2)]*3),[0.],atol=1e-8)
    p[1,0]=.016
    np.testing.assert_allclose(interval_bound(p,q,t,[0],[(-.2,.2)]*3),[1.],atol=1e-8)


def test_two_heights_do_not_imply_shared_contact():
    q=np.array([[1.,0,0,0],[1.,0,0,0]])
    p=np.array([[0.,0,.1],[0.,0,.15]])
    assert np.isinf(interval_bound(p,q,np.array([0,17]),[0],[(-.2,.2)]*3)[0])


def test_pivot_permits_stationary_material_point():
    q=np.array([[1.,0,0,0],[np.sqrt(.5),0,0,np.sqrt(.5)]])
    p=np.array([[0.,0,.1],[.1,-.1,.1]])
    np.testing.assert_allclose(interval_bound(p,q,np.array([0,17]),[0],[(-.2,.2)]*3),[0.],atol=1e-8)
