"""Contact-authored leg correction on a complete consumed native return."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import subprocess

import numpy as np

from pipeline.passage.experiment.contact_stepping.authored_motion import digest
from pipeline.passage.experiment.contact_stepping.authored_sole_audit import longest_run
from pipeline.passage.experiment.contact_stepping.newbee_source_probe import (
    PRESSURE, LABELS, read_columns,
)


def unit(v):
    n = np.linalg.norm(v)
    if n < 1e-9:
        raise ValueError("degenerate limb")
    return v/n


def quat_product(a, b):
    return np.r_[a[0]*b[0]-a[1:]@b[1:],
                 a[0]*b[1:]+b[0]*a[1:]+np.cross(a[1:],b[1:])]


def swing_quaternion(old, new):
    a,b=unit(old),unit(new)
    return unit(np.r_[1+a@b,np.cross(a,b)])


def knee_ik(hip, knee, ankle, target):
    """Closest knee in the original bend plane at unchanged native lengths."""
    if np.linalg.norm(target-ankle)<1e-12:
        return knee.copy()
    a,b=np.linalg.norm(knee-hip),np.linalg.norm(ankle-knee)
    d=np.linalg.norm(target-hip)
    if not abs(a-b)+1e-8 < d < a+b-1e-8:
        raise ValueError("target outside nonsingular leg reach")
    axis=(target-hip)/d
    x=(a*a-b*b+d*d)/(2*d)
    radial=knee-hip-((knee-hip)@axis)*axis
    return hip+x*axis+np.sqrt(max(0.,a*a-x*x))*unit(radial)


def toward_zero(v, step):
    return v*max(0.,1-step/max(np.linalg.norm(v),1e-12))


def translation(verts, supported, dt):
    """Greedy deterministic contact correction, not a global optimal bound."""
    z=verts[:,:,2].min(1)
    low=-.005-z
    high=np.where(supported,.015-z,np.inf)
    dz=np.clip(np.zeros(len(z)),low,high)
    out=np.zeros((len(z),3))
    out[:,2]=dz
    h=verts[:,:,2]+dz[:,None]
    near=(h>=-.010)&(h<=.020)
    for i in range(1,len(z)):
        prev=out[i-1,:2]
        target=toward_zero(prev,.35*dt[i-1])
        if supported[i-1] and supported[i]:
            ids=np.flatnonzero(near[i-1]&near[i])
            if len(ids):
                centers=prev-(verts[i,ids,:2]-verts[i-1,ids,:2])
                # Closest point to zero in each same-material speed disk.
                norms=np.linalg.norm(centers,axis=1)
                choices=centers*np.maximum(0.,1-.15*dt[i-1]/np.maximum(norms,1e-12))[:,None]
                admissible=(np.linalg.norm(choices-prev,axis=1)<=.35*dt[i-1]+1e-9)
                admissible &= np.linalg.norm(choices,axis=1)<=.030
                if admissible.any():
                    valid=choices[admissible]
                    target=valid[np.argmin(np.linalg.norm(valid,axis=1))]
        out[i,:2]=target
    return out


def evaluate_contact(verts,supported,dt):
    h=verts[:,:,2]
    minimum=h.min(1)
    near=(h>=-.010)&(h<=.020)
    shared=near[:-1]&near[1:]
    active=supported[:-1]&supported[1:]
    velocity=np.linalg.norm(np.diff(verts[:,:,:2],axis=0),axis=2)/dt[:,None]
    bad=active&~np.any(shared&(velocity<=.20),axis=1)
    misses=supported&~near.any(1)
    if not supported.any() or not active.any():
        raise ValueError("no measured support intervals")
    contact=int((supported&~misses).sum())/int(supported.sum())
    continuity=int((active&~bad).sum())/int(active.sum())
    return dict(min_z_m=float(minimum.min()),support_ticks=int(supported.sum()),
                support_fraction=contact,intervals=int(active.sum()),continuity_fraction=continuity,
                longest_bad_ticks=longest_run(misses),longest_bad_intervals=longest_run(bad),
                passed=bool(minimum.min()>=-.010 and contact>=.9 and continuity>=.9
                            and longest_run(misses)<=6 and longest_run(bad)<=6))


def author(spec,feet,support,dt):
    corrected=copy.deepcopy(spec)
    yaw=np.deg2rad(spec["yaw_deg"])
    c,s=np.cos(yaw),np.sin(yaw)
    inv=np.array([[c,s,0],[-s,c,0],[0,0,1]])
    rows={}
    for j,(side,short) in enumerate((("Left","l"),("Right","r"))):
        correction=translation(feet[short],support[:,j],dt)
        ankle_displacement=np.linalg.norm(correction,axis=1)
        correction_speed=np.linalg.norm(np.diff(correction,axis=0),axis=1)/dt
        row=dict(max_ankle_displacement_m=float(ankle_displacement.max()),
                 max_correction_speed_m_s=float(correction_speed.max()),
                 optimistic_contact=evaluate_contact(feet[short]+correction[:,None,:],support[:,j],dt))
        knees,angles=[],[]
        for i,tick in enumerate(corrected["poses"]):
            hip,knee,ankle,toe=(np.asarray(tick[side+k][0],dtype=float) for k in
                                ("UpperLeg","LowerLeg","Foot","Toe"))
            delta=inv@correction[i]
            target=ankle+delta
            try:
                new_knee=knee_ik(hip,knee,ankle,target)
            except ValueError:
                row.update(passed=False,failed_reach_tick=i)
                break
            knees.append(float(np.linalg.norm(new_knee-knee)))
            for name,old,new in (("UpperLeg",knee-hip,new_knee-hip),
                                 ("LowerLeg",ankle-knee,target-new_knee)):
                q=swing_quaternion(old,new)
                angles.append(float(np.rad2deg(2*np.arccos(np.clip(q[0],-1,1)))))
                tick[side+name][1]=unit(quat_product(q,np.asarray(tick[side+name][1]))).tolist()
            tick[side+"LowerLeg"][0]=new_knee.tolist()
            tick[side+"Foot"][0]=target.tolist()
            tick[side+"Toe"][0]=(toe+delta).tolist()
        else:
            row.update(max_knee_displacement_m=max(knees),max_angle_deg=max(angles))
            row["passed"]=bool(row["optimistic_contact"]["passed"]
                and row["max_ankle_displacement_m"]<=.050 and row["max_knee_displacement_m"]<=.050
                and row["max_angle_deg"]<=15 and row["max_correction_speed_m_s"]<=.50)
        rows[side]=row
    return corrected,rows


def evaluate(spec,freeze,output,tag):
    spec=copy.deepcopy(spec)
    spec["worker_result"]=str((output/(tag+"-mesh.json")).resolve())
    spec["foot_result"]=str((output/(tag+"-feet.npz")).resolve())
    path=output/(tag+"-spec.json")
    path.write_bytes((json.dumps(spec,separators=(",",":"))+"\n").encode())
    with (output/(tag+"-blender.log")).open("wb") as log:
        subprocess.run([freeze["blender"],"-b","--python-exit-code","1","--python",
                        freeze["worker"],"--",str(path.resolve())],stdout=log,stderr=subprocess.STDOUT,check=True)
    mesh=json.loads(Path(spec["worker_result"]).read_bytes())
    with np.load(spec["foot_result"]) as data:
        feet={side:data[side] for side in "lr"}
    if any(len(v)!=len(spec["poses"]) or not np.isfinite(v).all() for v in feet.values()):
        raise ValueError("incomplete material replay")
    return mesh,feet


def run(freeze_path):
    f=json.loads(freeze_path.read_bytes())
    if digest(Path(__file__))!=f["bindings"]["helper_sha256"]:
        raise ValueError("helper digest differs")
    for path,sha in f["bindings"]["files"].items():
        if digest(Path(path))!=sha:
            raise ValueError("bound input differs: "+path)
    source=Path(f["source"])
    old=json.loads(Path(f["source_result"]).read_bytes())
    window=old["windows"][old["selected"]["window"]]
    sl=slice(window["start"],window["end"]+1)
    t,pressure=read_columns(source/"insoles.csv",PRESSURE)
    lt,labels=read_columns(source/"labels.csv",LABELS)
    if not np.array_equal(t,lt):
        raise ValueError("pressure clock differs")
    t=t[sl]
    support=(labels[sl,2:]=="True")&(pressure[sl].astype(float).reshape(-1,2,8).max(2)>0)
    dt=np.diff(t)/1000
    spec=json.loads(Path(f["baseline_spec"]).read_bytes())
    if spec["timestamps_ms"]!=t.tolist():
        raise ValueError("pose clock differs")
    out=Path(f["output"])
    out.mkdir(exist_ok=False)
    mesh,feet=evaluate(spec,f,out,"baseline")
    old_mesh=json.loads(Path(f["baseline_mesh"]).read_bytes())
    if mesh!=old_mesh:
        raise ValueError("baseline evaluated mesh differs")
    corrected,rows=author(spec,feet,support,dt)
    result=dict(freeze_sha256=digest(freeze_path),bindings=f["bindings"],frames=len(t),
                exact_baseline=True,legs=rows,decision="reject_contact_ik_preflight")
    if all(r["passed"] for r in rows.values()):
        # Root, upper body, hip positions, and all clocks remain unchanged.
        for old_tick,new_tick in zip(spec["poses"],corrected["poses"],strict=True):
            for name in old_tick:
                if name not in [s+k for s in ("Left","Right") for k in ("UpperLeg","LowerLeg","Foot","Toe")]:
                    if old_tick[name]!=new_tick[name]:
                        raise ValueError("nonleg pose changed")
        actual,actual_feet=evaluate(corrected,f,out,"corrected")
        result["actual_contact"]={side:evaluate_contact(actual_feet[short],support[:,i],dt)
                                  for i,(side,short) in enumerate((("Left","l"),("Right","r")))}
        result["actual_mesh_min_z_m"]=min(r["min_z_m"] for r in actual["rows"])
        result["actual_max_head_error_m"]=max(r["head_error_m"] for r in actual["rows"])
        if (all(r["passed"] for r in result["actual_contact"].values())
                and result["actual_mesh_min_z_m"]>=-.010 and result["actual_max_head_error_m"]<=.002):
            result["decision"]="contact_ik_candidate_only"
        else:
            result["decision"]="reject_evaluated_contact_ik"
    result["output_sha256"]={p.name:digest(p) for p in out.iterdir() if p.is_file()}
    with Path(f["result_path"]).open("x",encoding="utf-8",newline="\n") as stream:
        stream.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="bindings"},indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze",type=Path,required=True)
    run(parser.parse_args().freeze)
