from copy import deepcopy

import pytest

from pipeline.passage.training.matched_curriculum_preflight import audit_groups, physical_events


def actor(name, ys, x=2.2):
    return dict(actor_id=name, trajectory=dict(samples=[
        dict(source_frame=i,timestamp_ms=i*125.,actor_present=True,position_m=[x,y,0.])
        for i,y in enumerate(ys)]))


def group(name="g", split="train", yaw=0., x=2.2):
    camera=dict(origin=[3.,0.,1.6],forward=[yaw,1.,0.],hfov_deg=110.)
    base=dict(fps=8.,duration_seconds=.25,width=320,height=240,
              animation_phase_seed=19,scene_glb="scene.glb",
              cameras={"inside":camera,"outside":deepcopy(camera)})
    arms={}
    for arm,ys in (("positive",[-1.,0.,1.]),("retreat",[-1.,-.1,-1.]),("counterflow",[1.,0.,-1.])):
        arms[arm]=deepcopy(base)
        arms[arm]["actors"]=[actor("first",[-1.,0.,1.],x),actor("second",ys,x+.3)]
    return dict(name=name,split=split,direction="entry",arms=arms)


def test_preflight_preserves_simultaneous_crossings():
    r=audit_groups([group()],(1.63,3.07))[0]
    events=r["arms"]["positive"]["events"]
    assert len(events)==2
    assert [e["timestamp_ms"] for e in events]==[125.,125.]
    assert len(r["arms"]["retreat"]["events"])==1


def test_reject_camera_split_leakage():
    a,b=group(),group("h","validation",x=2.3)
    for s in b["arms"].values():
        s["cameras"]["inside"]["hfov_source"]="renamed"
    with pytest.raises(ValueError,match="layout crosses splits"):
        audit_groups([a,b],(1.63,3.07))


def test_reject_reused_world_even_with_new_camera():
    with pytest.raises(ValueError,match="duplicate physical world"):
        audit_groups([group(),group("h","validation",yaw=.1)],(1.63,3.07))


def test_reject_changed_fixed_actor():
    g=group()
    g["arms"]["retreat"]["actors"][0]["trajectory"]["samples"][0]["position_m"][0]+=.1
    with pytest.raises(ValueError,match="changes fixed actor"):
        audit_groups([g],(1.63,3.07))


def test_reject_crossing_retreat_and_invalid_doorway():
    g=group()
    g["arms"]["retreat"]["actors"][1]=deepcopy(g["arms"]["positive"]["actors"][1])
    with pytest.raises(ValueError,match="physical truth mismatch"):
        audit_groups([g],(1.63,3.07))
    with pytest.raises(ValueError,match="crossing outside doorway"):
        physical_events(group(x=3.2)["arms"]["positive"],(1.63,3.07))


def test_reject_clock_drift():
    spec=group()["arms"]["positive"]
    spec["actors"][0]["trajectory"]["samples"][1]["timestamp_ms"]+=1
    with pytest.raises(ValueError,match="clock"):
        physical_events(spec,(1.63,3.07))
