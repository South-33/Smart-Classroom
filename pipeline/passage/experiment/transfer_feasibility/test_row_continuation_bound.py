from pipeline.passage.experiment.transfer_feasibility.interval_path_capacity import ResourceFrame
from pipeline.passage.experiment.transfer_feasibility.row_continuation_bound import RowGraph,local_null,witness
from pipeline.passage.training.runtime_tape import CameraSample


def test_reachability_keeps_all_alternatives_and_clutter():
    def frame(t,rows):
        return ResourceFrame(CameraSample('A','inside',125.*t,t),tuple((i,dict(bbox=[x,0,x+10,10])) for i,x in rows),())
    graph=RowGraph([frame(0,[(0,0)]),frame(1,[(1,0),(2,2),(3,20)]),frame(2,[(4,2),(5,20)])])
    assert graph.reachable(0)==frozenset({0,1,2,4})
    assert graph.reachable(4,True)==frozenset({0,1,2,4})
    assert local_null(graph,0,4,graph.reachable)
    assert not local_null(graph,1,2,graph.reachable)
    owners={0:'a',1:'a',2:'b',3:'b',4:'b',5:'b'}
    assert not local_null(graph,0,4,lambda i,b:graph.reachable(i,b,owners))
    assert witness(graph,5,0,1,graph.reachable)==((3,1),(3,2))
    assert witness(graph,4,0,1,graph.reachable)==()
    assert witness(graph,5,0,3,graph.reachable)==()
