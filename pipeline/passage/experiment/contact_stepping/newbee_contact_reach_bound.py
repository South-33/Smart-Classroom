"""Relaxed necessary reach/height/velocity bound on fixed-orientation foot translations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pipeline.passage.experiment.contact_stepping.authored_motion import digest
from pipeline.passage.experiment.contact_stepping.authored_sole_audit import longest_run
from pipeline.passage.experiment.contact_stepping.newbee_source_probe import PRESSURE, LABELS, read_columns


def reach_height(hip, knee, ankle, min_z):
    """Optimistic allowable dz: drop lower reach, knee/angle and coupled norm limits."""
    radius=np.linalg.norm(knee-hip,axis=1)+np.linalg.norm(ankle-knee,axis=1)
    h=np.maximum(np.linalg.norm((ankle-hip)[:,:2],axis=1)-.030,0.)
    feasible=h<=radius
    vertical=np.sqrt(np.maximum(radius**2-h**2,0.))
    center=(hip-ankle)[:,2]
    lo=np.maximum.reduce([center-vertical,np.full(len(hip),-.050),-.010-min_z])
    hi=np.minimum(center+vertical,.050)
    lo=np.where(feasible,lo,np.inf)
    return lo,hi


def propagate(lo,hi,dt):
    """Reachable vertical intervals under the relaxed speed limit, both directions."""
    lo,hi=lo.copy(),hi.copy()
    for i in range(1,len(lo)):
        lo[i]=max(lo[i],lo[i-1]-.50*dt[i-1])
        hi[i]=min(hi[i],hi[i-1]+.50*dt[i-1])
    if (lo>hi+1e-9).any():
        return None
    for i in range(len(lo)-2,-1,-1):
        lo[i]=max(lo[i],lo[i+1]-.50*dt[i])
        hi[i]=min(hi[i],hi[i+1]+.50*dt[i])
    return lo,hi


def audit(hip,knee,ankle,min_z,support,dt):
    lo,hi=reach_height(hip,knee,ankle,min_z)
    # Height is a necessary test for support: any material vertex above
    # 20mm implies no contact. Other contact tests deliberately omitted.
    bad=lo>hi+1e-9
    loaded=support&(lo>.020-min_z+1e-9)
    row=dict(frames=len(lo),support_ticks=int(support.sum()),
             instantaneous_impossible_ticks=int(bad.sum()),
             first_impossible_tick=int(np.flatnonzero(bad)[0]) if bad.any() else None,
             instantaneous_impossible_support_ticks=int(loaded.sum()),
             longest_instantaneous_hover_ticks=longest_run(loaded))
    if not support.any():
        raise ValueError("no measured support")
    interval=propagate(lo,hi,dt) if not bad.any() else None
    row["floor_reach_speed_feasible"]=interval is not None
    if interval is not None:
        low,_=interval
        missed=support&(low>.020-min_z+1e-9)
        row.update(optimistic_contact_fraction=1-float(missed.sum()/support.sum()),
                   longest_impossible_hover_ticks=longest_run(missed))
    row["passed"]=bool(interval is not None and row["optimistic_contact_fraction"]>=.9
                       and row["longest_impossible_hover_ticks"]<=6)
    return row


def run(freeze_path):
    f=json.loads(freeze_path.read_bytes())
    if digest(Path(__file__))!=f["bindings"]["helper_sha256"]:
        raise ValueError("helper digest differs")
    for path,sha in f["bindings"]["files"].items():
        if digest(Path(path))!=sha:
            raise ValueError("bound input differs: "+path)
    folder=Path(f["source"])
    source=json.loads(Path(f["source_result"]).read_bytes())
    window=source["windows"][source["selected"]["window"]]
    sl=slice(window["start"],window["end"]+1)
    t,pressure=read_columns(folder/"insoles.csv",PRESSURE)
    lt,labels=read_columns(folder/"labels.csv",LABELS)
    if not np.array_equal(t,lt):
        raise ValueError("source clock differs")
    support=(labels[sl,2:]=="True")&(pressure[sl].astype(float).reshape(-1,2,8).max(2)>0)
    spec=json.loads(Path(f["baseline_spec"]).read_bytes())
    if spec["timestamps_ms"]!=t[sl].tolist():
        raise ValueError("pose clock differs")
    dt=np.diff(t[sl])/1000
    rows={}
    with np.load(f["feet_path"]) as feet:
        for j,(side,short) in enumerate((("Left","l"),("Right","r"))):
            joints=[np.array([tick[side+k][0] for tick in spec["poses"]],dtype=float)
                    for k in ("UpperLeg","LowerLeg","Foot")]
            minimum=feet[short][:,:,2].min(axis=1)
            if len(minimum)!=len(dt)+1 or not np.isfinite(minimum).all():
                raise ValueError("invalid captured foot")
            rows[side]=audit(*joints,minimum,support[:,j],dt)
    result=dict(freeze_sha256=digest(freeze_path),bindings=f["bindings"],legs=rows,
                decision="translation_not_excluded" if all(r["passed"] for r in rows.values())
                else "reject_fixed_orientation_translation_bound")
    with Path(f["result_path"]).open("x",encoding="utf-8",newline="\n") as stream:
        stream.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="bindings"},indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze",type=Path,required=True)
    run(parser.parse_args().freeze)
