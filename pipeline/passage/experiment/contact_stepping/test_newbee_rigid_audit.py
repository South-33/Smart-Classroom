import numpy as np

from pipeline.passage.experiment.contact_stepping.newbee_rigid_audit import measure, rotate
from pipeline.passage.experiment.contact_stepping.newbee_source_probe import SEGMENTS


def test_scalar_first_rotation_and_sign():
    q = np.array([np.sqrt(.5), 0, 0, np.sqrt(.5)])
    np.testing.assert_allclose(rotate(q, [1,0,0]), [0,1,0], atol=1e-12)
    np.testing.assert_allclose(rotate(-q, [1,0,0]), [0,1,0], atol=1e-12)


def test_first_frame_offset_reconstructs_rigid_motion():
    n = len(SEGMENTS)
    p0 = np.arange(n*3).reshape(n,3)*.01
    q0 = np.array([1.,0,0,0])
    q1 = np.array([np.sqrt(.5),0,0,np.sqrt(.5)])
    p = np.stack([p0,rotate(q1,p0)+[1,2,3]])
    q = np.broadcast_to(np.stack([q0,q1])[:,None,:], (2,n,4)).copy()
    assert measure(p,q)["decision"] == "fixed_offsets_candidate"
    p[1,SEGMENTS.index("LeftToe"),2] += .003
    assert measure(p,q)["decision"] == "reject_rigid_representation"
    q[1,0] *= 2
    assert measure(p,q)["links"] == []
