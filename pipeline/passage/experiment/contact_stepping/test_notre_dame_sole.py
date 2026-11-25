import numpy as np
import pytest

from pipeline.passage.experiment.contact_stepping.notre_dame_sole import (
    calibrate, heights, measure, plane, project,
)


def fixture():
    corners = np.array([[0., 0., 0.], [1., 0., .01], [1., 1., .01], [0., 1., 0.]])
    floor = plane(corners)
    footprint = np.array([[.1, .1, 0.], [.24, .06, 0.], [.24, .14, 0.], [.32, .1, 0.]])
    markers = project(footprint, floor) + .03*floor[1]
    data = dict(labels=["RFCC", "RFM1", "RFM5", "RDP1"],
                xyz=np.broadcast_to(markers, (40, 4, 3)).copy(),
                force=np.full((40, 1, 5), -300.))
    return data, floor


def test_project_preserves_tangential_position_on_tilted_floor():
    data, floor = fixture()
    points = data["xyz"][0]
    projected = project(points, floor)
    np.testing.assert_allclose(heights(projected, floor), 0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(points-projected, axis=-1), .03)


def test_measured_contact_catches_hover_and_held_out_toe_displacement():
    data, floor = fixture()
    cal = calibrate(data, "R", floor)
    assert measure(data, "R", cal, floor, [floor], [1], -1)["passed"]
    data["xyz"] += .04*floor[1]
    row = measure(data, "R", cal, floor, [floor], [1], -1)
    assert row["contact_fraction"] == 0 and not row["passed"]
    data["xyz"] -= .04*floor[1]
    data["xyz"][:, 3] += .04*floor[1]
    row = measure(data, "R", cal, floor, [floor], [1], -1)
    assert row["contact_fraction"] == 1 and not row["held_out_toe"]["passed"]


def test_material_point_slide_rejected_despite_correct_height():
    data, floor = fixture()
    cal = calibrate(data, "R", floor)
    data["xyz"][:, :, 1] += np.arange(40)[:, None]*.002
    row = measure(data, "R", cal, floor, [floor], [1], -1)
    assert row["contact_fraction"] == 1
    assert row["longest_sliding_intervals"] == 39
    assert not row["passed"]


def test_missing_load_is_not_a_pass():
    data, floor = fixture()
    cal = calibrate(data, "R", floor)
    data["force"][:] = 0
    with pytest.raises(ValueError, match="missing measured support"):
        measure(data, "R", cal, floor, [floor], [1], -1)
