from pipeline.passage.experiment.transfer_feasibility.missing_role_perception import audit,canonical_geometry
from pipeline.passage.training.runtime_tape import RuntimeTape


def test_geometry_ignores_id_values_but_not_continuity():
    rows=tuple(dict(slot_id="A",camera_role="inside",frame_index=i,timestamp_ms=i*125,
                    local_track_id=5,bbox=[0,0,10,10],frame_size=[320,240]) for i in range(3))
    a=RuntimeTape(rows)
    b=RuntimeTape(tuple(dict(r,local_track_id=19) for r in rows))
    c=RuntimeTape(tuple(dict(r,local_track_id=i) for i,r in enumerate(rows)))
    assert canonical_geometry(a)==canonical_geometry(b)
    assert canonical_geometry(a)!=canonical_geometry(c)


def test_union_can_recover_but_may_add_false_intervals():
    rows=[dict(camera_role="outside",frame_index=0,bbox=[0,0,10,10])]
    raw=[dict(camera_role="inside",frame_index=i,bbox=[0,0,10,10],confidence=.4) for i in (4,5,6)]
    boxes=[dict(role=r["camera_role"],source_frame=r["frame_index"],actor_id="a",bbox=r["bbox"])
           for r in rows+raw]
    truth=[dict(actor_id="a",direction="entry",timestamp_ms=250)]
    r,_=audit(RuntimeTape(tuple(rows)),raw,boxes,truth)
    assert r[0]["arms"]["tracked"]["score"]["tp"]==0
    assert r[0]["arms"]["union"]["score"]["tp"]==1
    assert r[0]["roles"]["inside"]["three_high_starts"]==[4]
    r,_=audit(RuntimeTape(tuple(rows)),raw,boxes,[])
    assert r[0]["arms"]["union"]["score"]["fp"]==1
