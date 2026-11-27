import numpy as np
import pytest

from pipeline.passage.experiment.contact_stepping.motionbricks_probe import skin, yaw
from pipeline.passage.experiment.contact_stepping.native_skinning import NativeSkinning, audit, foot_masks


def test_prepared_skinning_matches_reference_with_repeated_influences():
    bind = np.repeat(np.eye(4)[None], 3, axis=0)
    bind[1,:3,3] = [1,2,3]
    bind[1,:3,:3] = yaw(.5)
    rig = dict(bind=bind, points=np.array([[1.,2,3],[4,5,6]]),
               indices=np.array([[1,0,1,2],[0,1,2,2]]),
               weights=np.array([[.25,.25,.5,0],[.3,.7,0,0]]))
    prepared = NativeSkinning(rig)
    for a in (0., .3, np.pi):
        world = bind.copy()
        world[1,:3,:3] = yaw(a)
        world[1,:3,3] += [1,0,2]
        np.testing.assert_allclose(prepared.frame(world),skin(world,rig),rtol=0,atol=1e-12)
    assert len(prepared.groups) == 2
    with pytest.raises(ValueError, match="world"):
        prepared.frame(world[:2])
    rig["weights"][0,0] = -1
    with pytest.raises(ValueError, match="rig"):
        NativeSkinning(rig)


def test_audit_checks_full_body_and_both_feet_without_retaining_full_history():
    rig = dict(bind=np.repeat(np.eye(4)[None], 5, axis=0),
               names=np.array(["Hips","LeftFoot","LeftToeBase","RightFoot","RightToeBase"]),
               points=np.array([[0.,-.03,0],[1.,0,0],[2.,0,0]]),
               indices=np.array([[0],[1],[3]]), weights=np.ones((3,1)))
    skinning = NativeSkinning(rig)
    masks = foot_masks(rig)
    worlds = np.stack((rig["bind"],rig["bind"]))
    floor, contact = audit(skinning, iter(worlds), [0,1/30], masks, idle=True)
    np.testing.assert_allclose(floor,[-.03,-.03])
    assert contact["passed"] and contact["continuous_intervals"] == 1
    with pytest.raises(ValueError, match="fewer"):
        audit(skinning, iter(worlds[:1]), [0,1/30], masks)
    with pytest.raises(ValueError, match="more"):
        audit(skinning, iter(worlds[[0,1,1]]), [0,1/30], masks)
