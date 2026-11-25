from types import SimpleNamespace
from itertools import combinations
import pytest
import torch

from pipeline.passage.experiment.transfer_feasibility.interval_set_evidence import (
    ConflictRecurrence, LogPartition, positive_sets, padded, set_scores, features,
    bridge_options, pure_bridges, path_credits, eligible, eligible_from_credit, frame_credits,
)
from pipeline.passage.experiment.transfer_feasibility.interval_path_capacity import LocalPath, Candidate, ResourceFrame, candidates
from pipeline.passage.benchmark.track_audit_snapshot import audit_credit
from pipeline.passage.training.runtime_tape import CameraSample


def test_exact_sets_null_conflicts_and_latent_assignment_dedup():
    p=[SimpleNamespace(capacity=frozenset(x)) for x in ((1,),(1,2),(3,))]
    graph=ConflictRecurrence(p)
    assert graph.count==6 and graph.max_events==2
    assert graph.map(torch.zeros(3).numpy())==()
    assert positive_sets({0:[0,1,2],1:[0,1,2]},p)==({(0,2),(1,2)},2)
    assert positive_sets({},p)==({()},0)
    with pytest.raises(OverflowError):
        ConflictRecurrence(p,limit=2)


def test_exact_partition_and_gradient():
    z=torch.tensor([1.,-2.,3.],requires_grad=True)
    sets=[(),(0,),(1,),(0,2)]
    scores=set_scores(z,padded(sets,3))
    assert scores.tolist()==[0.,1.,-2.,4.]
    loss=torch.logsumexp(scores,0)-torch.logsumexp(scores[2:],0)
    loss.backward()
    assert torch.isfinite(z.grad).all()


def test_recurrence_matches_enumerated_partition_gradient_and_map():
    p=[SimpleNamespace(capacity=frozenset(x)) for x in ((1,),(1,2),(3,),(2,3),(4,),(5,))]
    sets=[s for k in range(len(p)+1) for s in combinations(range(len(p)),k)
          if all(p[i].capacity.isdisjoint(p[j].capacity) for i,j in combinations(s,2))]
    graph=ConflictRecurrence(p)
    assert graph.count==len(sets) and graph.max_events==max(map(len,sets))
    z=torch.tensor([1.,-2.,.3,2.,.7,-.4],dtype=torch.float64,requires_grad=True)
    scores=set_scores(z,padded(sets,len(p)))
    expected=torch.logsumexp(scores,0); actual=LogPartition.apply(z,graph)
    assert torch.allclose(actual,expected,atol=1e-12)
    assert torch.allclose(torch.autograd.grad(actual,z)[0],torch.autograd.grad(expected,z)[0],atol=1e-12)
    assert graph.map(z.detach().numpy())==sets[int(scores.argmax())]
    empty=ConflictRecurrence([])
    assert empty.count==1 and empty.map([])==()
    v=torch.empty(0,requires_grad=True)
    LogPartition.apply(v,empty).backward(); assert v.grad.numel()==0


def test_features_anonymous_shape_and_missing_rows():
    a=LocalPath('outside','track',({'frame_index':0,'bbox':[0,0,10,10],'detection_confidence':.4},),(0,))
    b=LocalPath('inside','detector',({'frame_index':3,'bbox':[0,0,10,10],'confidence':.1},),(1,))
    x=features((a,b),candidates((a,b)),{'outside':(320,240),'inside':(320,240)})
    assert x.shape==(1,148)
    assert features((),[],{}).shape==(0,148)


def test_bridge_indices_are_observable_and_do_not_assume_continuity():
    def path(role,ticks,ids):
        return LocalPath(role,'track',tuple(dict(camera_role=role,frame_index=t,bbox=[0,0,10,10]) for t in ticks),tuple(ids))
    local=(path('inside',range(3),range(3)),path('outside',range(4,7),range(6,9)),
           path('inside',range(7),[0,1,2,3,4,5,13]),path('outside',range(7),[9,10,11,12,6,7,8]))
    # The source alternative has shared rows 0..2 and observed rows 4..6;
    # the destination alternative has shared rows 4..6 and earlier rows 0..2.
    q=Candidate(0,1,'exit',250,500,(2,6),frozenset())
    options=bridge_options(local,(q,))
    assert [(b.endpoint,b.path,b.shared,b.opposite) for b in options[0]]==[
        ('source',2,(0,1,2),(4,5,6)),('destination',3,(4,5,6),(0,1,2))]
    credits=(('a',)*3,('a',)*3,('a','a','a','a','b','b','b'),('a',)*7)
    assert pure_bridges((q,),options,credits)==((options[0][1],),)


def test_path_credit_batch_keeps_alternative_boxes_not_just_resource_ids():
    a=LocalPath('inside','track',({'camera_role':'inside','frame_index':0,'bbox':[0,0,10,10]},),(0,))
    b=LocalPath('inside','detector',({'camera_role':'inside','frame_index':0,'bbox':[10,0,20,10]},),(0,))
    boxes=[dict(role='inside',source_frame=0,actor_id=actor,bbox=box)
           for actor,box in [('a',[0,0,10,10]),('b',[10,0,20,10])]]
    local=(a,b)
    assert path_credits(local,boxes)==tuple(tuple(audit_credit(p.rows,boxes)) for p in local)==(('a',),('b',))
    assert eligible(local,[],boxes,[])==eligible_from_credit([],path_credits(local,boxes),[])=={}


def test_frame_credit_keeps_geometry_specific_aliases_and_visible_without_rows():
    raw=dict(camera_role='inside',frame_index=0,bbox=[0,0,10,10])
    tracked=dict(camera_role='inside',frame_index=0,bbox=[10,0,20,10])
    frames=(ResourceFrame(CameraSample('A','inside',0.,0),((0,raw),),((0,tracked),)),
            ResourceFrame(CameraSample('A','inside',125.,1),(),()))
    boxes=[dict(role='inside',source_frame=t,actor_id=a,bbox=b) for t,a,b in
           [(0,'a',raw['bbox']),(0,'b',tracked['bbox']),(1,'a',raw['bbox']),(1,'b',None)]]
    first,second=frame_credits(frames,boxes)
    assert first.raw==('a',) and first.tracked==('b',) and first.visible==('a','b')
    assert second.raw==second.tracked==() and second.visible==('a',)
