from pipeline.passage.experiment.transfer_feasibility.endpoint_clearance import eligible_edges


def test_partial_opposite_role_cannot_establish_transfer():
    endpoints={(0,0):dict(role=1,root_y_m=-.5,lower_bound_forces_role=True,interval_forces_role=True,clipped=False),
               (1,-1):dict(role=0,root_y_m=-.1,lower_bound_forces_role=False,interval_forces_role=False,clipped=True),
               (2,-1):dict(role=0,root_y_m=.5,lower_bound_forces_role=True,interval_forces_role=True,clipped=True)}
    for mode in ('root','lower_range','interval_range'):
        assert eligible_edges([(0,1),(0,2)],endpoints,mode)==[(0,2)]
    assert eligible_edges([(0,1),(0,2)],endpoints,'unclipped')==[]
