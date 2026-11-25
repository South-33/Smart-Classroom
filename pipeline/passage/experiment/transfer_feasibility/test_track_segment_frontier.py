from pipeline.passage.experiment.transfer_feasibility.track_segment_frontier import minimum_costs


def test_exact_cost_frontier_preserves_original_witnesses_and_close_scope():
    def row(both,cost,selected=(),lost=()):
        return dict(both=both,unassigned=cost,selected=selected,lost=lost)
    cases=[dict(close=True,options=[row([0],2),row([0,1],3,[1]),row([1],0,[2],[0])]),
           dict(close=False,options=[row([0],1),row([0,1],4,[1])])]
    assert minimum_costs(cases)==[
        dict(total=2,close=1,unassigned=3,splits=0,option_indices=[0,0]),
        dict(total=3,close=1,unassigned=6,splits=1,option_indices=[0,1]),
        dict(total=3,close=2,unassigned=4,splits=1,option_indices=[1,0]),
        dict(total=4,close=2,unassigned=7,splits=2,option_indices=[1,1])]
