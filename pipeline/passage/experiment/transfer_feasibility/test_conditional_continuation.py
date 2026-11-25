from pipeline.passage.experiment.transfer_feasibility.conditional_continuation import candidates,rekey
from pipeline.passage.experiment.transfer_feasibility.track_split_capacity import split
from pipeline.passage.training.runtime_tape import RuntimeTape


def test_candidates_preserve_unconditional_boundary_parity_and_ignore_credit():
    rows=tuple(dict(slot_id="A",camera_role="inside",local_track_id=2,frame_index=i,
                    timestamp_ms=125*i,bbox=[10,10,30,40],frame_size=[100,100],
                    association=dict(reciprocal=True,margin=m))
               for i,m in [(0,None),(1,.2),(4,.3),(5,.001),(6,.5)])
    tape=RuntimeTape(rows,censored_births=frozenset({("A",2)}))
    c=candidates(tape)
    assert [r["index"] for r in c]==[2,3]
    assert all(len(r["motion"])==62 for r in c)
    assert rekey(tape,{2,3})==split(tape,[None]*5,"ambiguous")[0]
    assert [r["local_track_id"] for r in rekey(tape,{3}).observations]==[1,1,1,2,2]
