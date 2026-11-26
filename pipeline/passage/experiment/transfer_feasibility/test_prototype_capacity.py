import numpy as np
import torch

from pipeline.passage.experiment.transfer_feasibility.prototype_capacity import (
    best, box, candidate_scope, crop_features, decode, fit_coefficients,
)


def test_crop_features_match_stock_interpolation_coordinates():
    rng=np.random.default_rng(4)
    p=rng.normal(size=(3,5,7)).astype(np.float32)
    b=np.array([1,2,12,9])
    up=torch.nn.functional.interpolate(torch.from_numpy(p)[None],scale_factor=4,
                                      mode='bilinear',align_corners=False)[0,:,::2,::2].numpy()
    expected=up[:,2:9,1:12].reshape(3,-1).T
    assert np.allclose(crop_features(p,b),expected,atol=3e-7)


def test_oracle_separates_disconnected_foreground_without_intercept():
    p=np.array([[[1.,-1.,1.],[-1.,-1.,-1.]]],np.float32)
    coeff=np.array([[1.]],np.float32)
    proto=torch.from_numpy(p)
    crop=np.array([[0,0,12,8]],np.float32)
    truth=decode(proto,coeff,crop,(8,12))[0]
    b=box(truth)
    x=crop_features(p,b)
    y=truth[b[1]:b[3],b[0]:b[2]]
    c,s=fit_coefficients(x,y,1.)
    assert s['loss']<s['initial_loss']
    assert best(truth,decode(proto,c[None],(b*2)[None],(8,12)))['match']


def test_candidate_scope_uses_pixel_coverage_not_box_iou_only():
    mask=np.zeros((10,10),bool)
    mask[2:4,2:4]=True;mask[6:8,6:8]=True
    # First box covers half the actual foreground, second covers neither.
    c=np.array([[6,6,4,4,.7,0],[10,10,2,2,.9,0]],np.float32)
    ids,info=candidate_scope(c,mask,box(mask))
    assert set(ids)=={0,1}
    assert info['covering_boxes']==1
    assert np.isclose(info['covering_score'],.7)
