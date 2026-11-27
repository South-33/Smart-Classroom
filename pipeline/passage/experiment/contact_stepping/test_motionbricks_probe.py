import numpy as np
import pytest

from pipeline.passage.experiment.contact_stepping.motionbricks_probe import fk, skin, rotations6d, decode, heading, yaw


def test_native_skinning_remapped_weights_and_fk():
    local = np.repeat(np.eye(4)[None], 2, axis=0)
    local[1, 0, 3] = 1
    bind = fk(local, [-1, 0])
    rig = dict(bind=bind, points=np.array([[1., 0, 0], [2, 0, 0]]),
               indices=np.array([[1, 0], [0, 1]]), weights=np.array([[.75, .25], [.25, .75]]))
    np.testing.assert_allclose(skin(bind, rig), rig["points"])
    local[1, 1, 3] = 2
    np.testing.assert_allclose(skin(fk(local, [-1, 0]), rig), [[1, 1.5, 0], [2, 1.5, 0]])
    with pytest.raises(ValueError, match="parent"):
        fk(local, [-1, 1])


def test_model_rotation_decode_keeps_reference_bone_lengths():
    rig = dict(names=np.array(["Hips", "LeftLeg", "LeftFoot", "Extra"]),
               parents=np.array([-1, 0, 1, 2]), rest=np.repeat(np.eye(4)[None], 4, axis=0))
    rig["rest"][1:, 1, 3] = -1
    raw = np.zeros((2, 5+6+18))
    raw[:, :3] = [2, 3, 4]
    r = yaw(np.pi/2)
    raw[:, 11:] = np.tile(r[:, :2].T.reshape(-1), 3)
    world = decode(raw, rig, ["Hips", "LeftLeg", "LeftFoot"])
    np.testing.assert_allclose(world[0, :, :3, 3], [[2, 3, 4], [2, 2, 4], [2, 1, 4], [2, 0, 4]])
    np.testing.assert_allclose(world[0, 3, :3, :3], r, atol=1e-10)
    with pytest.raises(ValueError, match="degenerate"):
        rotations6d(np.zeros(6))
    assert heading(np.array([[1., 0, 0], [-1, 0, 0]]), ["LeftLeg", "RightLeg"]) == 0
