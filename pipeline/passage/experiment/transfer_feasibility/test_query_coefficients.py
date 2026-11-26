import numpy as np
import pytest
import torch

from pipeline.passage.experiment.transfer_feasibility.query_coefficients import (
    LEVELS, WIDTH, Residual, descriptor, refined, selected_ids, irreversible,
)
from pipeline.passage.experiment.transfer_feasibility.prototype_capacity import xyxy


def test_query_descriptor_and_zero_residual():
    torch.manual_seed(4)
    feats = [torch.randn(c,h,w) for c,h,w,_ in LEVELS]
    proto = torch.randn(32,120,160)
    raw = torch.zeros(6300,37)
    raw[:,:4] = torch.tensor([80.,100.,40.,50.])
    raw[:,4:] = torch.randn(6300,33)
    ids = torch.tensor([0,4799,4800,6000,6299])
    x = descriptor(feats,proto,raw,ids,True)
    y = descriptor(feats,proto,raw,ids,False)
    assert x.shape == (5,WIDTH)
    assert torch.equal(x[:,:-800],y[:,:-800])
    assert x[:,-800:].abs().sum()>0 and not y[:,-800:].any()
    head = Residual()
    z = refined(head,'local',feats,proto,raw,ids)
    assert torch.equal(z,raw[ids,5:])
    assert refined(head,'local',feats,proto,raw,ids[:0]).shape==(0,32)
    z.square().mean().backward()
    assert head.net[-1].weight.grad.abs().sum()>0
    assert all(t.grad is None for t in feats)


def test_selected_identity_preserves_exact_original_candidate():
    raw = np.zeros((3,37),np.float32)
    raw[:,:4] = [[80,100,40,50],[80,100,40,50],[90,100,40,50]]
    raw[:,4] = .6
    raw[:,5] = [1,2,3]
    j = [2,1]
    selected = np.concatenate((xyxy(raw[j]),raw[j,4:5],np.zeros((2,1)),raw[j,5:]),axis=1)
    assert selected_ids(raw,selected).tolist()==j
    raw[0] = raw[1]
    with pytest.raises(ValueError,match='not unique'):
        selected_ids(raw,selected)


def test_irreversible_gate_checks_full_suite_limit_and_remaining_targets():
    limits = dict(unmatched=54,duplicates=13,merges=28,empty_fp=0,dense_negative=18)
    s = dict(all=dict(local=dict(unmatched=55)),dense_negative=dict(local=dict(unmatched=18)),
             raw=dict(targets=30,local=dict(qualifying=12,lost=0)))
    bad = irreversible(s,'local',limits)
    assert bad['unmatched'] and bad['raw_gain']
    assert not bad['dense_negative'] and not bad['raw_loss']
    s['raw']['local']['qualifying'] = 13
    s['raw']['local']['lost'] = 1
    assert not irreversible(s,'local',limits)['raw_gain']
    assert irreversible(s,'local',limits)['raw_loss']
