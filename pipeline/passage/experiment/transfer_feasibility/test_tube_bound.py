import numpy as np
import shapely

from pipeline.passage.experiment.transfer_feasibility import probe, tube_bound


def test_tube_node_distance_and_path_verification():
    floor=shapely.box(-2,-2,2,2); grid=tube_bound.grid_nodes(floor)
    rays=[(0.,0.,0.,0.,-1.),(1.,0.,0.,0.,1.)]
    nodes=[tube_bound.tube_nodes(grid,r) for r in rays]
    assert all(np.all(abs(n[:,0])<=probe.RADIUS+probe.EPS) for n in nodes)
    result=probe.witnesses(rays,floor,(-.5,.5),nodes=nodes,ray_tolerance=probe.RADIUS)
    assert 'entry_once' in result
    assert result['entry_once']['max_ray_distance_m']<=probe.RADIUS+probe.EPS


def test_tube_models_a_forward_ray_not_infinite_line():
    grid=np.array([[0.,-.19],[0.,-.21],[.2,.3],[.21,.3]])
    result=tube_bound.tube_nodes(grid,(0.,0.,0.,0.,1.))
    assert np.array_equal(result,grid[[0,2]])
