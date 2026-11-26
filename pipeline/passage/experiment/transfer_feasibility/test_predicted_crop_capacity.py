import numpy as np
import pytest
import torch

from pipeline.passage.experiment.transfer_feasibility.predicted_crop_capacity import (
    allocate, bounds, coverage, decide, fit_crop, selected_ids,
)
from pipeline.passage.experiment.transfer_feasibility.prototype_capacity import xyxy


def test_native_crop_support_and_coverage():
    boxes = np.array([[-3.5,2.1,5.0,9.0],[4.,4.,8.,8.]])
    crops = bounds(boxes,(5,5))
    assert crops.tolist()==[[0,2,3,5],[2,2,4,4]]
    truth = np.zeros((5,5),bool)
    truth[2:4,1:4] = True
    assert coverage(truth,crops).tolist()==[4,4]


def test_distinct_allocation_protects_current_match_and_reassigns():
    edges = {0:{10,11},1:{10},2:{10},3:{12}}
    a = allocate(edges,[0],[1,2,3],{10,11,12})
    assert a[0]==11 and a[3]==12
    assert len(a)==3 and len(set(a.values()))==3
    a = allocate(edges,[0],[1,2,3],{10,12})
    assert a=={0:10,3:12}
    with pytest.raises(ValueError,match='preserve'):
        allocate(edges,[0],[1],{12})


def test_actual_crop_witness_uses_stock_native_decoder():
    proto = torch.zeros(32,120,160)
    proto[0] = -1
    proto[0,20:30,20:30] = 1
    proto[1] = 1
    truth = np.zeros((240,320),bool)
    truth[40:60,40:60] = True
    raw = np.array([70.,70.,130.,130.],np.float32)
    crop = tuple(bounds(raw[None],truth.shape)[0])
    coeff,history = fit_crop(proto,proto.numpy(),truth,raw,crop)
    assert coeff is not None
    assert history[-1]['iou']>=.5 and history[-1]['purity']>=.8


def test_selected_identity_and_decision_distinguish_bound_from_witness():
    raw = np.zeros((3,37),np.float32)
    raw[:,:4] = [[80,100,40,50],[80,100,40,50],[90,100,40,50]]
    raw[:,4] = .6
    raw[:,5] = [1,2,3]
    j = [2,1]
    selected = np.concatenate((xyxy(raw[j]),raw[j,4:5],np.zeros((2,1)),raw[j,5:]),axis=1)
    assert selected_ids(raw,selected).tolist()==j
    s = dict(targets=40,prior_raw_support=14,raw_upper=40,raw_witness=35,
             selected_upper=11,selected_witness=8)
    assert decide(s)[0]=='change_candidate_selection'
    s['selected_upper']=12
    assert decide(s)[0]=='selected_crop_witness_insufficient'
    s['selected_witness']=12
    assert decide(s)[0]=='actual_crop_capacity_supports_new_mask_mechanism'
