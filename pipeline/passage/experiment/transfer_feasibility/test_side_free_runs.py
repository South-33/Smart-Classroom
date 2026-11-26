from pipeline.passage.experiment.transfer_feasibility.side_free_runs import merge


def test_merge_removes_only_side_splits():
    e=dict(rows=[dict(frame_index=i,camera_role=r) for i,r in
                 ((0,'outside'),(1,'outside'),(2,'inside'),(5,'inside'))],
           dt=62.5,exact={str(i):[0,0] for i in range(4)},credits=[['a',1.]]*4,
           groups=[[0],[1],[2],[3]],side=['outside','inside','inside','inside'])
    groups,new=merge(e)
    assert groups==[[0,1],[2],[3]]
    assert new==[(0,1)]
