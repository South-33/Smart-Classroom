from pipeline.passage.experiment.transfer_feasibility.event_utility_expansion import optimal_subsets,uncertain_indices
from pipeline.passage.training.runtime_tape import RuntimeTape


def test_utility_labels_keep_all_optimal_ties_and_exclude_loss():
    def row(both,selected,cost,lost=()):
        return dict(both=both,selected=selected,unassigned=cost,lost=lost)
    r=optimal_subsets([row([0],[],2),row([0,1],[3],3),row([0,1],[4],3),row([1,2],[5],0,[0])])
    assert r==dict(coverage=2,unassigned=3,splits=1,ties=2,required=[],possible=[3,4])


def test_uncertain_index_keeps_unknown_owner_separate():
    rows=tuple(dict(slot_id="A",local_track_id=1,frame_index=i,camera_role="inside",
                    association=dict(margin=m,reciprocal=True)) for i,m in ((0,None),(3,.5),(4,.001)))
    assert [(r["index"],r["owner_change"]) for r in uncertain_indices(RuntimeTape(rows),["a","b",None])]==[(1,True),(2,None)]
