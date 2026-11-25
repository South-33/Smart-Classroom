import numpy as np
import pytest

from pipeline.passage.experiment.contact_stepping.native_walk_clusters import (
    metrics, rigid_fit, transform,
)


def test_rigid_fit_preserves_reference_and_shared_anchor():
    ref = np.array([[0., 0., 0.], [.1, 0., 0.], [0., .2, 0.], [0., 0., .3]])
    rotation = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
    observed = np.stack([ref, ref @ rotation + [1., 2., 3.]])
    pose = rigid_fit(ref, observed)
    np.testing.assert_allclose(transform(ref, pose), observed, atol=1e-12)
    anchor = np.array([[.4, .5, .6]])
    other = rigid_fit(ref + .1, np.stack([ref + .1, (ref + .1) @ rotation + [1., 2., 3.]]))
    np.testing.assert_allclose(transform(anchor, pose), transform(anchor, other), atol=1e-12)


def test_reflection_and_distortion_are_not_silently_retargeted():
    ref = np.eye(3)*.1
    ref = np.vstack([ref, [0., 0., 0.]])
    observed = ref.copy()
    observed[:, 0] *= -1
    pose = rigid_fit(ref, observed[None])
    assert np.linalg.det(pose[0][0]) == pytest.approx(1)
    assert not metrics(np.linalg.norm(transform(ref, pose)-observed, axis=-1), .010, .015)["passed"]
    with pytest.raises(ValueError, match="degenerate"):
        rigid_fit(ref[:3]*0, observed[None, :3])


def test_single_bad_native_tick_rejects_even_when_p95_passes():
    error = np.zeros(100)
    error[9] = .031
    row = metrics(error, .020, .030)
    assert row["p95_m"] == 0
    assert row["worst_sample"] == [9]
    assert not row["passed"]
