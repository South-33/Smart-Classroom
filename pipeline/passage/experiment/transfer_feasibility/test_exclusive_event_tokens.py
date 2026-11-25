import numpy as np
import torch

from pipeline.passage.experiment.transfer_feasibility.exclusive_event_tokens import allocate,pair,loss_fn


def test_allocation_does_not_reuse_local_token():
    rows=[dict(role=role,direction="entry",arrival=role=="inside",indices=idx,
               times=np.array(times)) for role,idx,times in (
                   ("outside",[0,1,2],[0,125,250]),("inside",[3,4,5],[500,625,750]))]
    truth=[dict(actor_id="a",direction="entry",timestamp_ms=375)]*2
    targets,both=allocate(rows,["a"]*6,truth)
    assert len(targets)==2 and len(both)==1


def test_pairing_cannot_double_credit_one_token():
    rows=[dict(index=i,role=role,direction="entry",timestamp_ms=t)
          for i,role,t in [(0,"inside",1000),(1,"inside",1100),(2,"outside",1050)]]
    assert len(pair(rows))==1
    assert not pair([dict(rows[0],timestamp_ms=0),dict(rows[2],timestamp_ms=2000)])


def test_null_normalization_has_no_length_prior():
    logit=torch.zeros(2,3);offset=logit.clone()
    valid=torch.tensor([[True,False,False],[True,True,True]])
    anchor=torch.zeros_like(valid)
    loss=loss_fn(logit,offset,valid,anchor,offset,torch.tensor([False,False]),torch.ones(2))
    assert torch.isclose(loss,torch.tensor(0.69314718))
