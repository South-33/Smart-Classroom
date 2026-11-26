import numpy as np
import torch
from ultralytics.utils.ops import process_mask

from pipeline.passage.experiment.transfer_feasibility.coefficient_learning import (
    balanced_terms, native_logits, sample,
)


def test_rectangular_disconnected_truth():
    truth = np.zeros((2,240,320),bool)
    truth[0,0:3,1:4] = True
    truth[0,8:10,2:5] = True
    truth[1,239,319] = True
    r = sample(np.zeros((240,320,3),np.uint8),truth)
    assert r['img'].shape == (3,480,640)
    assert np.array_equal(r['masks'].numpy(),truth)
    expected = torch.tensor([[3/320,5/240,4/320,10/240],
                             [319.5/320,239.5/240,1/320,1/240]])
    torch.testing.assert_close(r['bboxes'],expected)


def test_actual_native_crop_and_gradient():
    torch.manual_seed(7)
    proto = torch.randn(32,120,160)
    coeff = torch.randn(2,32,requires_grad=True)
    boxes = torch.tensor([[5.1,6.0,31.2,32.0],[0.,0.,640.,480.]])
    logits,support = native_logits(proto,coeff,boxes)
    expected = process_mask(proto,coeff.detach(),boxes,(480,640),upsample=True)[:,::2,::2].bool()
    assert torch.equal((logits>0)&support,expected)
    (logits*support).mean().backward()
    assert coeff.grad.abs().sum()>0


def test_balanced_group_and_instance_weight():
    # Two candidates for target 0, one for target 1. Competing pixels receive
    # their own negative group even when there are many background pixels.
    truth = torch.zeros(2,3,4,dtype=torch.bool)
    truth[0,0,0] = True
    truth[1,0,1] = True
    logits = torch.zeros(3,3,4,requires_grad=True)
    support = torch.ones_like(logits,dtype=torch.bool)
    support[:,2,3] = False
    terms = balanced_terms(logits,support,truth,torch.tensor([0,0,1]))
    torch.stack(terms).mean().backward()
    g = logits.grad
    assert g[0,0,0]<0 and g[0,0,1]>0
    assert g[0,0,1]>g[0,1,1]>0
    assert torch.equal(g[0],g[1])
    torch.testing.assert_close(g[2,0,1],2*g[0,0,0])
    assert (g[:,2,3]==0).all()
