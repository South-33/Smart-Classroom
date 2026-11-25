import numpy as np
import pytest

from pipeline.passage.experiment.contact_stepping.notre_dame_cop import (
    audit, local_cop, plate_frame,
)


def test_type2_wrench_shift_and_force_sign():
    origin = np.array([.02, -.03, -.04])
    f = np.array([20., -10., -500.])
    target = np.array([.12, -.08, 0.])
    m = np.cross(origin+target, f)+[0., 0., 3.]
    w = np.stack([np.r_[f, m], np.zeros(6)])
    xy, loaded = local_cop(w, origin, -1)
    np.testing.assert_allclose(xy[0], target[:2])
    assert loaded.tolist() == [True, False]
    assert np.isnan(xy[1]).all()
    xy2, _ = local_cop(-w, origin, 1)
    np.testing.assert_array_equal(xy, xy2)


def test_declared_corner_order_and_tilt():
    c = np.array([[1., -1., 0.], [-1., -1., 0.], [-1., 1., 0.], [1., 1., 0.]])
    c[:, 2] = .01*c[:, 1]
    center, basis, local = plate_frame(c)
    np.testing.assert_allclose(local @ basis+center, c, atol=1e-12)
    assert np.linalg.det(basis) == pytest.approx(1.)
    with pytest.raises(ValueError, match="geometry"):
        plate_frame(c[::-1])


def test_valid_plate_cop_can_still_miss_assigned_foot():
    c = np.array([[1., -1., 0.], [-1., -1., 0.], [-1., 1., 0.], [1., 1., 0.]])
    foot = np.array([[-.1, 0., .03], [.1, -.04, .03], [.1, .04, .03], [.2, 0., .03]])
    analog = np.zeros((2, 6, 5))
    analog[:, 2] = -300
    d = dict(corners=c[None], plate_types=[2], plate_channels=np.arange(6)[None],
             origins=np.zeros((1, 3)), analog=analog,
             labels=["RFCC", "RFM1", "RFM5", "RDP1"], xyz=np.stack([foot, foot]))
    assert audit(d, {"R": [1]}, -1)[0]["passed"]
    analog[:, 4] = 150
    result = audit(d, {"R": [1]}, -1)[0]
    assert result["plate"]["within_fraction"] == 1
    assert result["foot"]["within_fraction"] == 0
    assert not result["passed"]
    with pytest.raises(ValueError, match="unexpected loaded plate"):
        audit(d, {"L": [2]}, -1)
