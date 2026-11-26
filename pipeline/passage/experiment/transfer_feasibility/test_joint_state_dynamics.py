import numpy as np

from pipeline.passage.experiment.transfer_feasibility import joint_episode_association as joint
from pipeline.passage.experiment.transfer_feasibility.joint_state_dynamics import (
    motion_joins, short_partition, velocity,
)


def test_counterflow_motion_breaks_shorter_same_side_swaps():
    # Two observed straight segments per actor, with an unobserved crossing.
    ticks=[0,1,0,1,25,26,25,26]
    rows=[dict(frame_index=t) for t in ticks]
    pos={i:np.asarray(p) for i,p in enumerate([
        (0,.54),(0,.5),(.66,-.54),(.66,-.5),
        (0,-.46),(0,-.5),(.66,.46),(.66,.5)])}
    states=['inside','inside','outside','outside','outside','outside','inside','inside']
    fragments=[(0,1),(2,3),(4,5),(6,7)]
    dt=62.5
    ground=joint.joins(fragments,rows,pos,states,dt,'ground')
    assert joint.select(4,ground)[0]==[(0,3),(1,2)]
    motion,details=motion_joins(fragments,rows,pos,states,dt)
    assert joint.select(4,motion)[0]==[(0,2),(1,3)]
    assert all(d['velocity_support']==2 for d in details)


def test_short_state_partition_uses_native_clock_and_same_side():
    rows=[dict(frame_index=t) for t in (0,1,2,2,5)]
    pos={i:np.asarray(p) for i,p in enumerate([(0,.2),(0,.15),(0,.1),(0,-.1),(0,.1)])}
    states=['inside','inside','inside','outside','inside']
    groups,links=short_partition(range(5),rows,pos,states,62.5)
    assert links==[(0,1),(1,2)]
    assert sorted(groups)==[(0,1,2),(3,),(4,)]


def test_turn_is_soft_and_missing_velocity_is_explicit():
    rows=[dict(frame_index=t) for t in (0,1,5,6)]
    pos={i:np.asarray(p) for i,p in enumerate([(0,.14),(0,.1),(0,.1),(0,.14)])}
    states=['inside']*4
    assert velocity((0,),rows,pos,62.5,True) is None
    options,details=motion_joins([(0,1),(2,3)],rows,pos,states,62.5)
    assert (0,1) in options and details[0]['penalty']>0
    _,details=motion_joins([(0,1),(2,)],rows,pos,states,62.5)
    assert details[0]['velocity_support']==1
