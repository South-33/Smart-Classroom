import numpy as np
import torch

from pipeline.passage.experiment.transfer_feasibility.mask_quality_scores import (
    score_loss, unique_quality_targets,
)


def test_quality_rank_over_original_score_and_duplicate_null_labels():
    truth = np.zeros((2,12,12),bool)
    truth[0,:4,:4] = True
    truth[1,4:8,:4] = True
    partial = truth[0].copy()
    partial[0] = False
    masks = np.stack((partial,truth[0],truth[1],truth.any(axis=0),truth[0]))
    ids = np.array([5,8,9,11,14])
    group,values = unique_quality_targets(truth,masks,ids,np.array([.99,.2,.1,.98,.3]))
    assert group.tolist()==[2,2,1,0,1]
    assert values.tolist()==[0.,0.,1.,0.,1.]
    group,values = unique_quality_targets(truth[:0],masks,ids,np.ones(5))
    assert not group.any() and not values.any()


def test_quality_loss_rewards_one_and_penalizes_duplicate_and_null_only():
    logits = torch.zeros(2,6,requires_grad=True)
    labels = [dict(ids=[1,2,3,4],groups=[1,2,0,0],values=[.8,0.,0.,0.]),
              dict(ids=[2,3],groups=[0,0],values=[0.,0.])]
    loss = score_loss(logits,labels,'balanced')
    loss.backward()
    assert logits.grad[0,1]<0
    assert logits.grad[0,2]>logits.grad[0,3]>0
    assert logits.grad[0,0]==logits.grad[0,5]==0
    assert logits.grad[1,2]>0 and logits.grad[1,3]>0
    assert logits.grad[1,0]==0


def test_stock_loss_uses_frozen_soft_weights():
    logits = torch.zeros(1,4,requires_grad=True)
    loss = score_loss(logits,[dict(stock_ids=[2],stock_values=[.9])],'stock')
    loss.backward()
    assert logits.grad[0,2]<0 and (logits.grad[0,[0,1,3]]>0).all()
