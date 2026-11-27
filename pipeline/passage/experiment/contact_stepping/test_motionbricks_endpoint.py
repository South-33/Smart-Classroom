import numpy as np

from pipeline.passage.experiment.contact_stepping.motionbricks_endpoint import endpoint_blend, localize, rotation_matrices, rotation_vectors
from pipeline.passage.experiment.contact_stepping.motionbricks_probe import fk, yaw


def test_endpoint_exact_and_root_linear():
    local=np.broadcast_to(np.eye(4),(5,2,4,4)).copy()
    local[:,0,0,3]=np.arange(5)
    local[:,1,1,3]=1
    guide=local[[0,-1]].copy()
    guide[0,0,:3,3]+=[0,1,0]
    guide[1,0,:3,3]+=[0,3,0]
    guide[0,1,:3,:3]=yaw(.5)
    guide[1,1,:3,:3]=yaw(-.5)
    out=endpoint_blend(local,guide)
    np.testing.assert_allclose(out[[0,-1]],guide,atol=1e-9)
    np.testing.assert_allclose(out[:,0,1,3],np.linspace(1,3,5))
    np.testing.assert_allclose(out[2,1,:3,:3],np.eye(3),atol=1e-9)
    root=endpoint_blend(local,guide,root_only=True)
    np.testing.assert_array_equal(root[:,1],local[:,1])
    np.testing.assert_allclose(localize(fk(out,[-1,0]),[-1,0]),out,atol=1e-9)


def test_rotation_round_trip_at_zero_and_pi():
    axis=np.array([1.,2.,3.])/np.sqrt(14)
    v=np.array([axis*t for t in (0.,1e-9,.5,np.pi-1e-8,np.pi,-2.)])
    r=rotation_matrices(v)
    np.testing.assert_allclose(rotation_matrices(rotation_vectors(r)),r,atol=1e-9)
    assert np.linalg.norm(rotation_vectors(r),axis=1).max()<=np.pi+1e-9
