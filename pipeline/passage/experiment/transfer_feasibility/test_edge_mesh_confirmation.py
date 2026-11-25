from pipeline.passage.experiment.transfer_feasibility.edge_mesh_confirmation import same_events


def test_simultaneous_events_can_reorder_but_not_change():
    a=dict(actor_id='first',direction='entry',timestamp_ms=100.)
    b=dict(actor_id='second',direction='exit',timestamp_ms=100.00001)
    assert same_events([b,a],[a,b])
    assert same_events([dict(a,timestamp_ms=0.),dict(b,timestamp_ms=.00001)],[a,b],100.)
    assert not same_events([a,dict(b,direction='entry')],[a,b])
    assert not same_events([a,dict(b,timestamp_ms=102.)],[a,b])
