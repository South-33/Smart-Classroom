import numpy as np

from pipeline.passage.experiment.contact_stepping.native_walk_joint_bound import (
    fit_center, shared_error,
)


def poses(center, axes):
    # Rodrigues rotations for known synthetic joint motion.
    rotations = []
    for axis in np.asarray(axes, dtype=float):
        theta = np.linalg.norm(axis)
        x, y, z = axis/theta
        skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        rotations.append(np.eye(3)+np.sin(theta)*skew+(1-np.cos(theta))*(skew@skew))
    rotation = np.array(rotations)
    stationary = np.broadcast_to(np.eye(3), rotation.shape)
    translation = center - center @ rotation
    return (stationary, np.zeros_like(translation)), (rotation, translation)


def test_common_center_recovered_from_multiple_rotation_axes():
    center = np.array([.1, .2, .3])
    parent, child = poses(center, [[.4, 0, 0], [0, .5, 0], [0, 0, .6]])
    fit, info = fit_center(parent, child, np.zeros(3))
    np.testing.assert_allclose(fit, center, atol=1e-12)
    assert info["identifiable"]
    assert shared_error(parent, child, fit)["passed"]
    assert not shared_error(parent, child, np.zeros(3))["passed"]


def test_hinge_axis_is_not_identifiable_despite_perfect_fit():
    center = np.array([.1, .2, .3])
    parent, child = poses(center, [[0, 0, .2], [0, 0, .5], [0, 0, 1.]])
    fit, info = fit_center(parent, child, np.zeros(3))
    assert info["rank"] == 2
    assert info["sensitivity_bound_m"] is None
    assert not info["identifiable"]
    assert shared_error(parent, child, fit)["passed"]


def test_weak_rotation_has_large_noise_amplification():
    parent, child = poses(np.ones(3), np.eye(3)*.001)
    _, info = fit_center(parent, child, np.zeros(3))
    assert info["rank"] == 3
    assert info["sensitivity_bound_m"] > 1
    assert not info["identifiable"]


def test_fit_does_not_guarantee_cross_take_transfer():
    parent, child = poses(np.zeros(3), np.eye(3)*.7)
    fit, _ = fit_center(parent, child, np.zeros(3))
    other_parent, other_child = poses(np.array([.1, .1, .1]), np.eye(3)*.7)
    assert shared_error(parent, child, fit)["passed"]
    assert not shared_error(other_parent, other_child, fit)["passed"]
