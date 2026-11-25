import numpy as np
import pytest

from pipeline.passage.experiment.contact_stepping.newbee_contact_ik import (
    evaluate_contact, knee_ik, swing_quaternion, translation,
)
from pipeline.passage.experiment.contact_stepping.newbee_rigid_audit import rotate


def test_knee_preserves_lengths_and_rejects_unreachable_target():
    hip=np.array([0.,0.,.8])
    knee=np.array([0.,.1,.4])
    ankle=np.zeros(3)
    target=np.array([.02,0.,.01])
    corrected=knee_ik(hip,knee,ankle,target)
    assert np.linalg.norm(corrected-hip)==pytest.approx(np.linalg.norm(knee-hip))
    assert np.linalg.norm(target-corrected)==pytest.approx(np.linalg.norm(ankle-knee))
    q=swing_quaternion(knee-hip,corrected-hip)
    np.testing.assert_allclose(rotate(q,knee-hip),corrected-hip,atol=1e-12)
    np.testing.assert_array_equal(knee_ik(hip,knee,ankle,ankle),knee)
    with pytest.raises(ValueError,match="reach"):
        knee_ik(hip,knee,ankle,np.array([0.,0.,-.2]))


def test_contact_translation_repairs_small_penetration_and_sliding():
    v=np.array([[-.1,-.04,-.015],[.1,-.04,-.015],[.1,.04,-.015],[-.1,.04,-.015]])
    verts=np.broadcast_to(v,(12,4,3)).copy()
    verts[:,:,0]+=np.arange(12)[:,None]*.004
    support=np.ones(12,dtype=bool)
    dt=np.full(11,.016)
    assert not evaluate_contact(verts,support,dt)["passed"]
    delta=translation(verts,support,dt)
    assert evaluate_contact(verts+delta[:,None,:],support,dt)["passed"]
    assert np.max(np.linalg.norm(delta[:,:2],axis=1))<=.030


def test_contact_gate_rejects_fast_shared_material_slide():
    v=np.array([[-.1,-.04,0.],[.1,-.04,0.],[.1,.04,0.],[-.1,.04,0.]])
    verts=np.broadcast_to(v,(12,4,3)).copy()
    verts[:,:,0]+=np.arange(12)[:,None]*.020
    support=np.ones(12,dtype=bool)
    dt=np.full(11,.016)
    row=evaluate_contact(verts+translation(verts,support,dt)[:,None,:],support,dt)
    assert row["support_fraction"]==1 and not row["passed"]
