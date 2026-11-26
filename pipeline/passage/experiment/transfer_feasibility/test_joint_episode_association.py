import numpy as np

from pipeline.passage.experiment.transfer_feasibility.joint_episode_association import (
    joins, select, transitions, score,
)


def test_same_side_joins_compete_with_crossing_and_null():
    rows=[dict(frame_index=t) for t in (0,1,2,3)]
    states=['inside','inside','outside','outside']
    pos={i:np.asarray(p) for i,p in enumerate([(0,1),(0,1.1),(0,-1),(0,-1.1)])}
    fragments=[(0,),(1,),(2,),(3,)]
    alternatives=joins(fragments,rows,pos,states,62.5,'ground')
    assert (1,2) not in alternatives
    links,groups,_=select(4,alternatives)
    assert links==[(0,1),(2,3)] and groups==[[0,1],[2,3]]
    assert transitions(groups,rows,states,62.5)==[]


def test_one_observed_intermediate_state_can_support_return():
    rows=[dict(frame_index=t) for t in (0,8,16)]
    states=['outside','inside','outside']
    pos={i:np.asarray(p) for i,p in enumerate([(0,-.1),(0,.1),(0,-.1)])}
    links,groups,_=select(3,joins([(0,),(1,),(2,)],rows,pos,states,62.5,'ground'))
    assert links==[(0,1),(1,2)]
    e=transitions(groups,rows,states,62.5)
    truth=[dict(actor_id='a',direction='entry',timestamp_ms=250),
           dict(actor_id='a',direction='exit',timestamp_ms=750)]
    r=score(e,truth,[('a',1.)]*3)
    assert r['actor_interval125']==r['midpoint500']==dict(tp=2,fp=0,fn=0)
    r=score(e,truth,[('a',1.),('b',1.),('a',1.)])
    assert r['midpoint500']['tp']==2 and r['actor_interval125']['tp']==0


def test_position_compatibility_uses_endpoint_history_not_just_boundary():
    rows=[dict(frame_index=t) for t in (0,1,2,3)]
    states=['inside']*4
    pos={i:np.asarray(p) for i,p in enumerate([(2,1),(0,1),(0,1),(2,1)])}
    f=[(0,1),(2,3)]
    assert (0,1) in joins(f,rows,pos,states,62.5,'longitudinal')
    assert (0,1) not in joins(f,rows,pos,states,62.5,'ground')
