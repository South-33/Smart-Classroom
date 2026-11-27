import numpy as np

from pipeline.passage.experiment.contact_stepping.motionbricks_context import encode, transform


def test_motion_encoding_resets_velocity_at_context_and_target_end():
    rig=dict(names=np.array(["Hips","LeftLeg","RightLeg"]),parents=np.array([-1,0,0]))
    p=np.broadcast_to(np.eye(4),(8,3,4,4)).copy()
    p[:,1,0,3]=1;p[:,2,0,3]=-1
    p[:,0,2,3]=np.arange(8)*.01
    p[:,0,1,3]=1
    inputs,guide,angle,origin=encode(p,rig,rig["names"].tolist(),16)
    np.testing.assert_allclose(inputs["global_root_values"][0,3,:3],[0,1,0],atol=1e-7)
    velocity=inputs["local_root_values"][0,:,1:3]
    np.testing.assert_allclose(np.linalg.norm(velocity,axis=1),[.3,.3,.3,0,.3,.3,.3,0],atol=1e-7)
    np.testing.assert_allclose(transform(guide,angle,origin),p[[3,4]],atol=1e-10)
