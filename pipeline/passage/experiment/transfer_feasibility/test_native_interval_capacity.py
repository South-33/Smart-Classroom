import numpy as np

from pipeline.passage.experiment.transfer_feasibility.native_interval_capacity import (
    audit_paths, continuation_options, local_paths, native_candidates,
    observation_index, owner_groups,
)
from pipeline.passage.experiment.transfer_feasibility.interval_path_capacity import candidates


def rows(role, ticks, start=0):
    return [dict(index=start+i,camera_role=role,frame_index=t) for i,t in enumerate(ticks)]


def test_native_clock_preserves_original_interval_and_resource_rules():
    rr=rows('outside',[0,1,2])+rows('inside',[1,2,3],3)
    paths=local_paths([[0,1,2],[3,4,5]],rr)
    old,=candidates(paths)
    new,=native_candidates(paths,62.5)
    assert (new.lo_ms,new.hi_ms,new.anchors)==(0,187.5,(0,5))
    assert (new.direction,new.capacity)==(old.direction,old.capacity)
    assert native_candidates(paths,125)==[old]


def test_fragments_share_resources_and_continuations_do_not_veto_truth():
    rr=rows('outside',[0,1,5,6])+rows('inside',[2,3],4)
    paths=local_paths([[0,1,2,3],[4,5]],rr,True)
    proposals=native_candidates(paths,62.5)
    options=continuation_options(paths,proposals,62.5)
    credits=[('a',1.)]*6
    truth=[dict(actor_id='a',direction='entry',timestamp_ms=100.)]
    score=audit_paths(paths,proposals,options,credits,truth,62.5)
    assert score['matched']==1
    assert score['eligible_with_continuation']>=1
    assert len(score['local_resources'])==4
    assert any(p.capacity & q.capacity for i,p in enumerate(proposals) for q in proposals[i+1:])


def test_empty_ticks_and_deduplication_keep_original_resource_ids():
    data=dict(rows=[dict(role=role,source_frame=t,timestamp_ms=t*62.5)
                    for role in ('inside','outside') for t in range(3)],
              offsets=np.array([0,2,2,3,4,4,4]), masks=[None]*4,
              confidence=[.9,.8,.9,.9])
    rr=observation_index(data,16)
    assert [(r['index'],r['frame_index']) for r in rr]==[(0,0),(1,0),(2,2),(3,0)]
    groups=owner_groups(rr,[('a',.8),('a',.9),('a',.9),('a',.7)],data)
    assert groups==[[1,2]]
