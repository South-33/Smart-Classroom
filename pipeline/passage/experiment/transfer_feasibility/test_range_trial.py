import numpy as np

from pipeline.passage.experiment.transfer_feasibility.range_trial import range_nodes, root_range


def test_range_anchor_is_radial_not_a_signed_side_label():
    ray=(0.,0.,0.,1.,0.)
    nodes=np.array([[1.,0.],[.9,.1],[.5,0.],[1.3,0.],[-1.,0.]])
    # An annulus alone cannot determine the side or horizontal direction.
    assert np.array_equal(range_nodes(nodes,ray,1.),nodes[[0,1,4]])


def test_range_anchor_uses_bound_source_tick_and_origin():
    record=[[1,0,3],'a',0]
    spec={'cameras':{'outside':{'origin':[2.,0.,1.]}},'actors':[{'actor_id':'a','trajectory':{'samples':[
        {'timestamp_ms':0.,'position_m':[2.,-1.,0.],'actor_present':True}]}}]}
    assert root_range(record,(0.,2.,0.,0.,-1.),spec)==1.
