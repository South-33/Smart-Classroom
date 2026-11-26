from pipeline.passage.experiment.transfer_feasibility.physical_episode_capacity import (
    local_episodes, joint_episodes, anchor_consistent,
)
from pipeline.passage.experiment.transfer_feasibility.native_interval_capacity import native_candidates


def test_physical_episode_splits_crossing_even_in_one_camera():
    rows=[dict(index=i,camera_role='inside',frame_index=i) for i in range(5)]
    states=['outside','outside','inside','inside','outside']
    local=local_episodes([list(range(5))],states,rows)
    assert [(p.role,p.resources) for p in local]==[('outside',(0,1)),('inside',(2,3)),('outside',(4,))]
    ps=native_candidates(local,62.5)
    assert {p.direction for p in ps}=={'entry','exit'}
    assert all(anchor_consistent(p,states) for p in ps)


def test_joint_control_collapses_dual_view_not_true_return():
    rows=[dict(index=i,camera_role=role,frame_index=t) for i,(role,t) in enumerate(
        [('inside',0),('inside',1),('inside',2),('outside',0),('outside',1),('outside',3)])]
    states=['outside','inside','outside','outside','inside','outside']
    p,dup=joint_episodes(rows,[('a',1.)]*len(rows),states)
    assert dup==[3,4]
    assert [(q.role,q.resources) for q in p]==[('outside',(0,)),('inside',(1,)),('outside',(2,5))]
    assert {x.direction for x in native_candidates(p,62.5)}=={'entry','exit'}
