from pipeline.passage.experiment.transfer_feasibility.track_endpoint_capacity import assign, endpoints
from pipeline.passage.training.runtime_tape import RuntimeTape, CameraSample


def test_matching_does_not_reuse_endpoint():
    assert len(assign({0:[0],1:[0]}))==1
    assert assign({0:[0,1],1:[0]})=={1:0,0:1}


def test_distinct_local_ids_and_censored_edges():
    rows=[]
    for role,slot,times in (("outside","A",[0,125,250]),("inside","B",[500,625,750])):
        for t in times:
            rows.append(dict(camera_role=role,slot_id=slot,local_track_id=1,timestamp_ms=t,
                             bbox=[1,1,5,5],frame_size=[10,10]))
    samples=(CameraSample("A","outside",0,0),CameraSample("B","inside",1000,8))
    tape=RuntimeTape(tuple(rows),camera_samples=samples)
    truth=[dict(actor_id="a",direction="entry",timestamp_ms=375)]
    out,both=endpoints(tape,["a"]*6,truth)
    assert both==[0]
    assert sum(r["target"] for r in out)==2
    _,both=endpoints(tape,["a","b","a","a","a","a"],truth)
    assert not both
