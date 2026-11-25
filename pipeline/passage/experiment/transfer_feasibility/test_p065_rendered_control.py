from pipeline.passage.experiment.transfer_feasibility.p065_rendered_control import close_witnesses,iou,score


def test_close_witness_requires_supported_miss_and_matched_same_direction_peer():
    rows=[dict(actor_id="a",direction="entry",timestamp_ms=1000),
          dict(actor_id="b",direction="entry",timestamp_ms=1500),
          dict(actor_id="c",direction="exit",timestamp_ms=1600)]
    support=[dict(both_tracked=True) for _ in rows]
    assert close_witnesses(rows,{0},support)==[dict(missed=1,peer=0)]
    support[1]["both_tracked"]=False
    assert close_witnesses(rows,{0},support)==[]
    assert iou([0,0,10,10],[0,0,10,10])==1
    assert iou([0,0,10,10],[10,0,20,10])==0


def test_score_does_not_merge_two_close_truths():
    truth=[dict(actor_id=a,direction="entry",timestamp_ms=t) for a,t in (("a",1000),("b",1250))]
    event=dict(timestamp_ms=1100,emitted_at_ms=1500,direction="entry",settlement="paired",evidence_ids=[])
    row=score(dict(events=[event]),truth,"test/positive")
    assert row["canonical"]==row["midpoint500"]==dict(tp=1,fp=0,fn=1)
