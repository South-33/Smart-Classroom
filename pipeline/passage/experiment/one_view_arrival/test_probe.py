import numpy as np
import pytest

from pipeline.passage.experiment.one_view_arrival.probe import compare_images


def test_rgb_difference_counts_pixels_not_channels_and_does_not_wrap():
    a=np.zeros((2,2,3),np.uint8)
    b=a.copy()
    b[0,0]=[255,128,1]
    assert compare_images(a,b)==dict(changed_pixels=1,pixels=4,max_abs=255,mean_abs=32.)
    assert compare_images(b,a)==compare_images(a,b)


def test_exact_mask_equality_and_mismatched_shape():
    a=np.array([[0,255],[0,0]],np.uint8)
    assert compare_images(a,a)==dict(changed_pixels=0,pixels=4,max_abs=0,mean_abs=0.)
    with pytest.raises(ValueError):
        compare_images(a,a[:1])
