"""Freeze diverse matched physical source plans before rendering or inference."""
from collections import Counter
import itertools
import json
import math
from pathlib import Path
import random

import numpy as np
from shapely.geometry import LineString

from pipeline.passage.training.worlds import Actor, actor_state
from pipeline.passage.training.classroom_scene import reference_classroom
from pipeline.passage.training.crowd_motion import walkable_floor
from pipeline.passage.training.matched_curriculum_preflight import audit_groups, physical_events, layout_digest
from pipeline.passage.training.rendered_observation import build_owned_world_render_spec
from pipeline.passage.training.source_binding import sha256_file

P=Path("pipeline/passage")
OUT=P/"experiment/joint_diverse_curriculum/output"
RENDER=P/"training/output/rendered-observation/joint-diverse-v1"
SEED=202611250901
DURATION=11000.
RADIUS=.20
# Within the earlier rendered camera envelope; fixed physical lens origins.
STRATA=((-14,4,114,118),(19,-4,100,112),(3,-20,116,98),(-10,13,92,94))


def actor(name,height,points):
    return Actor(actor_id=name,scenario="goal_walk",x=points[0][1],height=height,
                 start_ms=0.,end_ms=DURATION,
                 floor_trajectory=tuple((t/DURATION,x,y) for t,x,y in points))


def target(name,x,height,t,speed,direction,retreat=False):
    sign=1 if direction=="entry" else -1
    before=-1.27 if sign==1 else 2.4
    after=2.4 if sign==1 else -1.27
    # Constant velocity near the plane; independently vary start time and speed.
    if retreat:
        points=[(0.,x,before),(t-abs(before)/speed*1000,x,before),
                (t-350,x,-sign*speed*.35),(t,x,-sign*.10),
                (t+350,x,-sign*speed*.35),
                (t+abs(before)/speed*1000,x,before),(DURATION,x,before)]
    else:
        points=[(0.,x,before),(t-abs(before)/speed*1000,x,before),
                (t-350,x,-sign*speed*.35),(t,x,0.),
                (t+350,x,sign*speed*.35),
                (t+abs(after)/speed*1000,x,after),(DURATION,x,after)]
    if any(b[0]<=a[0] for a,b in zip(points,points[1:])):
        raise ValueError("trajectory exceeds source clock")
    return actor(name,height,points)


def nuisance(rng,n):
    actors=[]
    for i,y in enumerate((-1.10,-.45,1.2,2.2)[:n]):
        a=rng.uniform(-2.8,-1.8)
        b=rng.uniform(.25,1.15)
        if rng.randrange(2):a,b=b,a
        # Stay in separate lateral lanes, away from the target doorway aisle.
        t=rng.uniform(2500,8000)
        actors.append(actor(f"passby-{i}",rng.uniform(1.35,1.88),
                      [(0.,a,y),(t,a+(b-a)*.5,y),(DURATION,b,y)]))
    return tuple(actors)


def clearance(actors,floor):
    # Exact piecewise-linear swept center paths, not just sampled frame positions.
    min_wall=float("inf")
    min_pair=float("inf")
    for a in actors:
        line=LineString([(x,y) for _,x,y in a.floor_trajectory])
        distance=line.distance(floor.boundary)
        if not floor.covers(line) or distance<RADIUS-1e-8:
            raise ValueError(f"static clearance {a.actor_id}: {distance}")
        min_wall=min(min_wall,distance)
    for a,b in itertools.combinations(actors,2):
        times=sorted({t*DURATION for t,_,_ in (*a.floor_trajectory,*b.floor_trajectory)})
        relative=np.array([np.array(actor_state(a,t)[0][:2])-np.array(actor_state(b,t)[0][:2])
                           for t in times])
        delta=np.diff(relative,axis=0)
        fraction=np.clip(-np.sum(relative[:-1]*delta,axis=1)/
                         np.maximum(1e-15,np.sum(delta*delta,axis=1)),0,1)
        distance=float(np.linalg.norm(relative[:-1]+fraction[:,None]*delta,axis=1).min())
        if distance<2*RADIUS-1e-8:
            raise ValueError(f"actor clearance {a.actor_id}/{b.actor_id}: {distance}")
        min_pair=min(min_pair,distance)
    return dict(min_wall_m=min_wall,min_pair_m=min_pair if math.isfinite(min_pair) else None)


def camera_settings(rng,index,split):
    iy,oy,ifov,ofov=STRATA[index%4]
    # Interpolate within regimes in both splits, rather than holding out an
    # entire optical regime as the previous diagnostic did.
    return dict(inside_yaw_deg=iy+rng.uniform(-6,6),outside_yaw_deg=oy+rng.uniform(-6,6),
                inside_hfov_deg=max(88,min(122,ifov+rng.uniform(-6,6))),
                outside_hfov_deg=max(88,min(122,ofov+rng.uniform(-6,6))),
                inside_pitch_delta_deg=rng.uniform(-4,4),outside_pitch_delta_deg=rng.uniform(-4,4))


def spec(name,arm,actors,seed,camera):
    folder=RENDER/name/arm
    s=build_owned_world_render_spec(output_dir=folder,actors=actors,fps=8.,width=320,height=240,
                                    clip="Walk_Loop",animation_phase_seed=seed,post_world_tail_ms=0.)
    for role in ("inside","outside"):
        c=s["cameras"][role]
        x,y,z=c["forward"]
        yaw=math.atan2(y,x)+math.radians(camera[f"{role}_yaw_deg"])
        pitch=math.asin(z)+math.radians(camera[f"{role}_pitch_delta_deg"])
        c["forward"]=[math.cos(yaw)*math.cos(pitch),math.sin(yaw)*math.cos(pitch),math.sin(pitch)]
        c["hfov_deg"]=camera[f"{role}_hfov_deg"]
        c["hfov_source"]+="; joint diverse synthetic variation"
    s["render_options"]={**s.get("render_options",{}),"actor_instance_masks":True}
    s["renderer"]={"purpose":"joint_diverse_curriculum_v1"}
    return s


def build():
    scene,_=reference_classroom()
    floor=walkable_floor(scene)
    door=(scene.doorway_min_x,scene.doorway_max_x)
    groups=[]
    negatives=[]
    metadata={}
    for split,n in (("train",32),("validation",12)):
        for i in range(n):
            seed=SEED+(0 if split=="train" else 10000)+i
            rng=random.Random(seed)
            name=f"{split}-{i:02d}"
            direction="entry" if (i//4+i%2)%2==0 else "exit"
            opposite="exit" if direction=="entry" else "entry"
            camera=camera_settings(rng,i,split)
            gap=(0.,125.,450.,900.,-450.,-900.,1500.,-1500.)[(i//4+i%4)%8]
            center=rng.uniform(4600,6400)
            t1,t2=center-gap/2,center+gap/2
            x1,x2=rng.uniform(1.96,2.10),rng.uniform(2.62,2.77)
            if rng.randrange(2):x1,x2=x2,x1
            h1,h2=rng.uniform(1.35,1.88),rng.uniform(1.35,1.88)
            speed1,speed2=rng.uniform(.9,1.5),rng.uniform(.9,1.5)
            first=target("first",x1,h1,t1,speed1,direction)
            background=nuisance(rng,i%5)
            arms={}
            checks={}
            for arm in ("positive","retreat","counterflow"):
                second=target("second",x2,h2,t2,speed2,opposite if arm=="counterflow" else direction,arm=="retreat")
                actors=(first,second,*background)
                checks[arm]=clearance(actors,floor)
                arms[arm]=spec(name,arm,actors,seed,camera)
            groups.append(dict(name=name,split=split,direction=direction,arms=arms))
            metadata[name]=dict(seed=seed,split=split,camera=camera,gap_ms=gap,
                                nuisance_count=len(background),clearance=checks)
        for i in range(8 if split=="train" else 4):
            seed=SEED+(0 if split=="train" else 10000)+1000+i
            rng=random.Random(seed)
            name=f"{split}-negative-{i:02d}"
            camera=camera_settings(rng,i,split)
            direction="entry" if i%2==0 else "exit"
            actors=(target("first",2.03,rng.uniform(1.35,1.88),rng.uniform(4500,6000),1.1,direction,True),
                    target("second",2.70,rng.uniform(1.35,1.88),rng.uniform(4500,6000),1.2,
                           "exit" if direction=="entry" else "entry",True),
                    *nuisance(rng,2+i%3))
            checks=clearance(actors,floor)
            s=spec(name,"negative",actors,seed,camera)
            if physical_events(s,door):raise ValueError("negative crosses doorway")
            negatives.append(dict(name=name,split=split,arms={"negative":s}))
            metadata[name]=dict(seed=seed,split=split,camera=camera,nuisance_count=len(actors)-2,clearance={"negative":checks})
    audit=audit_groups(groups,door)
    layouts={g["layout_sha256"]:g["split"] for g in audit}
    all_rows=[]
    by={g["name"]:g for g in audit}
    for g in groups+negatives:
        for arm,s in g["arms"].items():
            layout=layout_digest(s)
            if layouts.setdefault(layout,g["split"])!=g["split"]:
                raise ValueError("layout crosses splits")
            events=physical_events(s,door)
            if g["name"] in by:assert events==by[g["name"]]["arms"][arm]["events"]
            all_rows.append(dict(group=g["name"],split=g["split"],arm=arm,layout_sha256=layout,
                                 events=events,spec=s))
    assert len(layouts)==len(groups)+len(negatives)
    return all_rows,metadata,audit


def main():
    rows,meta,audit=build()
    OUT.mkdir(parents=True,exist_ok=True)
    plan=OUT/"plan.json"
    if plan.exists():raise FileExistsError(plan)
    summary={}
    for split in ("train","validation"):
        selected=[r for r in rows if r["split"]==split]
        counts=Counter(r["arm"] for r in selected)
        events=Counter(e["direction"] for r in selected for e in r["events"])
        co=sum(1 for r in selected if r["arm"]=="positive" and
               round(r["events"][0]["timestamp_ms"]/125)==round(r["events"][1]["timestamp_ms"]/125))
        summary[split]=dict(arms=dict(counts),events=dict(events),same_frame_positive=co,
                            layouts=len({r["layout_sha256"] for r in selected}))
        assert co>0
    for r in rows:
        path=OUT/"specs"/r["group"]/r["arm"]/"render-spec.json"
        path.parent.mkdir(parents=True,exist_ok=False)
        path.write_bytes((json.dumps(r.pop("spec"),sort_keys=True,indent=2)+"\n").encode())
        r["spec_path"]=path.as_posix()
        r["spec_sha256"]=sha256_file(path)
    payload=dict(seed=SEED,summary=summary,metadata=meta,matched_preflight=audit,rows=rows,
                 clearance_radius_m=RADIUS)
    plan.write_bytes((json.dumps(payload,indent=2)+"\n").encode())
    print(json.dumps(summary,indent=2),flush=True)


if __name__=="__main__":
    main()
