from pipeline.passage.experiment.transfer_feasibility.track_split_capacity import split
from pipeline.passage.training.runtime_tape import RuntimeTape


def test_gap_and_uncertain_link_split_without_actor_credit():
    rows=tuple(dict(slot_id="A",local_track_id=2,frame_index=i,
                    association=dict(reciprocal=True,margin=m))
               for i,m in [(0,None),(1,.2),(4,.3),(5,.001),(6,.5)])
    tape=RuntimeTape(rows,censored_births=frozenset({("A",2)}))
    g,_=split(tape,[None]*5,"gap")
    a,_=split(tape,[None]*5,"ambiguous")
    assert [r["local_track_id"] for r in g.observations]==[1,1,2,2,2]
    assert [r["local_track_id"] for r in a.observations]==[1,1,2,3,3]
    assert a.censored_births==frozenset({("A",1)})
    assert split(tape,["x","y","z","q","p"],"ambiguous")==split(tape,[None]*5,"ambiguous")


def test_owner_control_splits_only_owner_changes_and_preserves_rows():
    rows=tuple(dict(slot_id="A",local_track_id=2,frame_index=i) for i in range(5))
    out,reasons=split(RuntimeTape(rows),["a",None,"a","b","b"],"owner")
    assert [r["local_track_id"] for r in out.observations]==[1,1,1,2,2]
    assert len(reasons)==1 and reasons[0]["tick"]==3
    assert all({k:v for k,v in r.items() if k!="local_track_id"}==
               {k:v for k,v in a.items() if k!="local_track_id"} for r,a in zip(rows,out.observations))
