"""Joint native-clock leg rotations for a bounded contact-authoring trial."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from pipeline.passage.experiment.contact_stepping.authored_motion import digest
from pipeline.passage.experiment.contact_stepping.newbee_contact_ik import (
    evaluate, evaluate_contact, quat_product, swing_quaternion, unit,
)
from pipeline.passage.experiment.contact_stepping.newbee_source_probe import (
    PRESSURE, LABELS, read_columns,
)


def rotate_vector(r, v):
    """Rodrigues rotation vector with well-defined derivative at zero."""
    a = torch.linalg.vector_norm(r, dim=-1, keepdim=True)
    cross = torch.linalg.cross(r, v)
    return v + torch.sinc(a / torch.pi)*cross + .5*torch.sinc(a/(2*torch.pi))**2*torch.linalg.cross(r,cross)


def length(v):
    return torch.linalg.vector_norm(v, dim=-1)


def hinge(v):
    return torch.relu(v).square().mean()


def solve(hip, knee, ankle, verts, support, dt, *, device, steps=2400):
    # Metres -> millimetres for consistent objective scale. Optimization
    # includes every tick and every adjacent interval at once.
    def tensor(x):
        return torch.as_tensor(x, device=device, dtype=torch.float64)
    a,b=tensor(1000*(knee-hip)),tensor(1000*(ankle-knee))
    v=tensor(1000*verts)
    d=tensor(dt)
    active=torch.as_tensor(support,device=device,dtype=torch.bool)
    consecutive=active[:-1]&active[1:]
    if not active.any() or not consecutive.any():
        raise ValueError("missing support")
    r=torch.zeros((2,len(hip),3),device=device,dtype=torch.float64,requires_grad=True)
    opt=torch.optim.Adam([r],lr=.004)
    for iteration in range(steps):
        opt.zero_grad()
        aa,bb=rotate_vector(r[0],a),rotate_vector(r[1],b)
        kd=aa-a
        delta=kd+bb-b
        h=v[:,:,2]+delta[:,None,2]
        hz=h.min(1).values
        dv=v[1:,:,:2]-v[:-1,:,:2]+(delta[1:,:2]-delta[:-1,:2])[:,None,:]
        # Existence of a shared near-floor material vertex at both ends.
        # All violations in mm, including the per-interval slip allowance.
        violation=torch.maximum(torch.maximum(h[:-1]-18,h[1:]-18),
                                length(dv)-180*d[:,None])
        continuity=torch.relu(violation.min(1).values[consecutive])
        dd=delta[1:]-delta[:-1]
        hard=(hinge(-8-hz)+hinge(length(delta)-48)+hinge(length(delta[:,:2])-29)
              +hinge(length(kd)-48)+hinge(length(dd)-480*d)
              +hinge(100*(length(r)-np.deg2rad(14.5))))
        contact=hinge(hz[active]-18)+continuity.square().mean()
        # Fixed regularization only; no threshold selection or restarts.
        loss=20*hard+contact+.0005*delta.square().mean()+.002*kd.square().mean()
        loss=loss+.02*(kd[1:]-kd[:-1]).square().mean()
        if not torch.isfinite(loss):
            raise ValueError("nonfinite objective")
        loss.backward()
        opt.step()
        if iteration==1599:
            opt.param_groups[0]["lr"]=.001
    with torch.no_grad():
        aa,bb=rotate_vector(r[0],a),rotate_vector(r[1],b)
        kd=aa-a
        delta=kd+bb-b
        return kd.cpu().numpy()/1000,delta.cpu().numpy()/1000,float(loss)


def author(spec, feet, support, dt, device):
    corrected=copy.deepcopy(spec)
    yaw=np.deg2rad(spec["yaw_deg"])
    c,s=np.cos(yaw),np.sin(yaw)
    rot=np.array([[c,-s,0],[s,c,0],[0,0,1]])
    rows={}
    for j,(side,short) in enumerate((("Left","l"),("Right","r"))):
        joints=[np.array([t[side+k][0] for t in spec["poses"]],dtype=float) for k in
                ("UpperLeg","LowerLeg","Foot")]
        hip,knee,ankle=joints
        kd,d,loss=solve(hip@rot.T,knee@rot.T,ankle@rot.T,feet[short],support[:,j],dt,device=device)
        kn=knee+kd@rot
        an=ankle+d@rot
        angles=[]
        for i,tick in enumerate(corrected["poses"]):
            for name,old,new in (("UpperLeg",knee[i]-hip[i],kn[i]-hip[i]),
                                 ("LowerLeg",ankle[i]-knee[i],an[i]-kn[i])):
                q=swing_quaternion(old,new)
                angles.append(float(np.rad2deg(2*np.arccos(np.clip(q[0],-1,1)))))
                tick[side+name][1]=unit(quat_product(q,np.asarray(tick[side+name][1]))).tolist()
            tick[side+"LowerLeg"][0]=kn[i].tolist()
            tick[side+"Foot"][0]=an[i].tolist()
            tick[side+"Toe"][0]=(np.asarray(tick[side+"Toe"][0])+d[i]@rot).tolist()
        err=max(float(np.max(np.abs(np.linalg.norm(kn-hip,axis=1)-np.linalg.norm(knee-hip,axis=1)))),
                float(np.max(np.abs(np.linalg.norm(an-kn,axis=1)-np.linalg.norm(ankle-knee,axis=1)))))
        row=dict(objective=loss,max_length_error_m=err,max_ankle_displacement_m=float(np.linalg.norm(d,axis=1).max()),
                 max_horizontal_m=float(np.linalg.norm(d[:,:2],axis=1).max()),
                 max_knee_displacement_m=float(np.linalg.norm(kd,axis=1).max()),
                 max_angle_deg=max(angles),max_correction_speed_m_s=float((np.linalg.norm(np.diff(d,axis=0),axis=1)/dt).max()),
                 optimistic_contact=evaluate_contact(feet[short]+d[:,None,:],support[:,j],dt))
        row["passed"]=bool(err<=1e-9 and row["max_ankle_displacement_m"]<=.050
            and row["max_horizontal_m"]<=.030 and row["max_knee_displacement_m"]<=.050
            and row["max_angle_deg"]<=15 and row["max_correction_speed_m_s"]<=.50
            and row["optimistic_contact"]["passed"])
        rows[side]=row
    return corrected,rows


def run(freeze_path):
    f=json.loads(freeze_path.read_bytes())
    if digest(Path(__file__))!=f["bindings"]["helper_sha256"]:
        raise ValueError("helper digest differs")
    for path,sha in f["bindings"]["files"].items():
        if digest(Path(path))!=sha:
            raise ValueError("bound input differs: "+path)
    source=Path(f["source"])
    old=json.loads(Path(f["source_result"]).read_bytes())
    w=old["windows"][old["selected"]["window"]]
    sl=slice(w["start"],w["end"]+1)
    t,p=read_columns(source/"insoles.csv",PRESSURE)
    lt,labels=read_columns(source/"labels.csv",LABELS)
    if not np.array_equal(t,lt):
        raise ValueError("pressure clock differs")
    support=(labels[sl,2:]=="True")&(p[sl].astype(float).reshape(-1,2,8).max(2)>0)
    t=t[sl]
    dt=np.diff(t)/1000
    spec=json.loads(Path(f["baseline_spec"]).read_bytes())
    if spec["timestamps_ms"]!=t.tolist():
        raise ValueError("pose clock differs")
    with np.load(f["feet_path"]) as data:
        feet={s:data[s] for s in "lr"}
    if any(len(v)!=len(t) or not np.isfinite(v).all() for v in feet.values()):
        raise ValueError("invalid material evidence")
    torch.set_num_threads(1)
    device=f["device"]
    corrected,rows=author(spec,feet,support,dt,device)
    out=Path(f["output"])
    out.mkdir(exist_ok=False)
    result=dict(freeze_sha256=digest(freeze_path),bindings=f["bindings"],frames=len(t),
                torch_version=torch.__version__,device=device,legs=rows,decision="reject_global_contact_preflight")
    if all(r["passed"] for r in rows.values()):
        for before,after in zip(spec["poses"],corrected["poses"],strict=True):
            for name in before:
                if name not in [s+k for s in ("Left","Right") for k in ("UpperLeg","LowerLeg","Foot","Toe")]:
                    if before[name]!=after[name]:
                        raise ValueError("nonleg pose changed")
        actual,actual_feet=evaluate(corrected,f,out,"corrected")
        result["actual_contact"]={side:evaluate_contact(actual_feet[short],support[:,i],dt)
                                  for i,(side,short) in enumerate((("Left","l"),("Right","r")))}
        result["actual_mesh_min_z_m"]=min(r["min_z_m"] for r in actual["rows"])
        result["actual_max_head_error_m"]=max(r["head_error_m"] for r in actual["rows"])
        result["decision"]=("global_contact_candidate_only" if
            all(r["passed"] for r in result["actual_contact"].values())
            and result["actual_mesh_min_z_m"]>=-.010 and result["actual_max_head_error_m"]<=.002
            else "reject_global_contact_skin")
    result["output_sha256"]={p.name:digest(p) for p in out.iterdir() if p.is_file()}
    with Path(f["result_path"]).open("x",encoding="utf-8",newline="\n") as stream:
        stream.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="bindings"},indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze",type=Path,required=True)
    run(parser.parse_args().freeze)
