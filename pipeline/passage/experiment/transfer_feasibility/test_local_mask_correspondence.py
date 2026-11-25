import numpy as np

from pipeline.passage.experiment.transfer_feasibility.local_mask_correspondence import fixture, iou, square_gray


def test_square_gray_preserves_coordinates_and_pads_only_bottom():
    a = np.arange(24,dtype=np.uint8).reshape(4,6)
    b = square_gray(a)
    assert b.shape == (6,6,3)
    assert np.array_equal(b[:4],np.repeat(a[...,None],3,axis=2))
    assert (b[4:]==114).all()


def test_fixture_has_distinct_objects_and_overlap():
    _, a, b = fixture(0)
    _, aa, bb = fixture(9)
    assert iou(a,b)==0
    assert np.array_equal(np.roll(a,9,axis=1),aa)
    assert np.array_equal(np.roll(b,9,axis=0),bb)
