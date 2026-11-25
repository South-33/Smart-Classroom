import numpy as np
import pytest

from pipeline.passage.experiment.contact_stepping.notre_dame_source import contact, excursion_bound, zero_based_extent


def test_zero_based_count_requires_exact_header_and_payload():
    assert zero_based_extent(0, 644, 645, 49, 180, 12, 975712) == 645
    assert zero_based_extent(0, 644, np.uint16(645), 49, 180, 12, 975712) == 645
    for invalid in ((0, 645, 645, 49, 180, 12, 975712),
                    (0, 644, 645, 49, 180, 12, 975712-1504),
                    (0, 644, 645, 49, 180, 12, 975712+1504)):
        with pytest.raises(ValueError, match="incomplete"):
            zero_based_extent(*invalid)


def test_excursion_bound_rejects_in_place_rotation_and_one_way_walk():
    assert excursion_bound(np.array([[0., 0.], [.1, .1], [0., 0.]])) == pytest.approx(.141421356)
    assert excursion_bound(np.array([[0., 0.], [1., 0.], [0., 0.]])) == 1
    assert excursion_bound(np.array([[0., 0.], [.4, 0.], [.8, 0.]])) == pytest.approx(.4)


def test_contact_rejects_ambiguous_feet_and_two_plates_per_foot():
    corners = np.array([[[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]]]*6)
    foot = np.array([[.2, .2, .04], [.3, .2, .04], [.2, .3, .04], [.3, .3, .04]])
    data = dict(labels=[side+t for side in ("R", "L") for t in ("FCC", "FM1", "FM5", "DP1")],
                xyz=np.concatenate([foot, foot])[None], corners=corners,
                force=np.zeros((1, 6, 5)))
    data["force"][0, 0] = 30
    assert not contact(data, 1, ({1}, {1}))["passed"]
    assert contact(data, 1, ({1}, {2}))["passed"]
    data["force"][0, 1] = 30
    assert not contact(data, 1, ({1, 2}, set()))["passed"]
