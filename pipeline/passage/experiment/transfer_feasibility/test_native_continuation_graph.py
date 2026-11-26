from pipeline.passage.experiment.transfer_feasibility.native_continuation_graph import (
    chains, oracle_rows, stitch, stitch_candidates, temporal_graph,
)


def test_graph_excludes_same_tick_cross_camera_and_overlong_links():
    rows=[dict(index=i,camera_role=r,frame_index=t) for i,(r,t) in enumerate(
        [('inside',0),('inside',0),('inside',2),('inside',65),('outside',3)])]
    graph=temporal_graph(rows,62.5)
    assert graph=={(0,2):125.,(1,2):125.,(2,3):3937.5}
    exact=[[0,2,3],[4]]
    groups,links,desired=oracle_rows(exact,graph,125,rows,True)
    assert links==[(0,2)]
    assert desired==[(0,2),(2,3)]
    assert groups==[[0,2],[3],[4],[1]]
    assert oracle_rows(exact,graph,4000,rows,False)[0]==exact


def test_whole_group_stitch_cannot_split_mixed_or_overlapping_paths():
    rows=[dict(index=i,camera_role='inside',frame_index=t) for i,t in enumerate([0,1,2,3,4])]
    groups=[[0,2],[1,3],[4]]
    graph=temporal_graph(rows,62.5)
    edges=stitch_candidates(groups,graph)
    assert (0,1) not in edges and (1,0) not in edges
    credits=[('a',1.),('b',1.),('a',1.),('a',1.),('a',1.)]
    stitched,n=stitch(groups,edges,credits)
    assert n==1
    assert stitched==[[0,2,4],[1,3]]
    assert chains(range(3),[])==[[0],[1],[2]]
