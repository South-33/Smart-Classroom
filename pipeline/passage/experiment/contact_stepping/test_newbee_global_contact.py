import numpy as np
import torch

from pipeline.passage.experiment.contact_stepping.newbee_global_contact import rotate_vector,solve


def test_rotation_preserves_length_and_zero_gradient_is_finite():
    r=torch.zeros((1,3),dtype=torch.float64,requires_grad=True)
    v=torch.tensor([[0.,0.,1.]],dtype=torch.float64)
    w=rotate_vector(r,v)
    w[0,0].backward()
    assert torch.isfinite(r.grad).all()
    np.testing.assert_allclose(rotate_vector(torch.tensor([[0.,np.pi/2,0.]],dtype=torch.float64),v),
                               [[1.,0.,0.]],atol=1e-12)


def test_joint_solver_can_lift_a_small_penetration_with_exact_lengths():
    n=12
    hip=np.tile([0.,0.,.8],(n,1))
    knee=np.tile([0.,.15,.4],(n,1))
    ankle=np.zeros((n,3))
    vertices=np.broadcast_to([[-.1,-.05,-.016],[.1,.05,-.016]],(n,2,3)).copy()
    kd,d,_=solve(hip,knee,ankle,vertices,np.ones(n,dtype=bool),np.full(n-1,.016),device="cpu",steps=250)
    np.testing.assert_allclose(np.linalg.norm(knee+kd-hip,axis=1),np.linalg.norm(knee-hip,axis=1),atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(ankle+d-knee-kd,axis=1),np.linalg.norm(ankle-knee,axis=1),atol=1e-12)
    assert np.min(vertices[:,:,2]+d[:,None,2])>=-.010
