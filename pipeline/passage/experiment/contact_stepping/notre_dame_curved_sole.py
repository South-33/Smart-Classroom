"""Foot-sized fixed material surface from native floor constraints."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from shapely import covers, distance, points
from shapely.geometry import MultiPoint, Polygon
from shapely.ops import triangulate

from pipeline.passage.experiment.contact_stepping.authored_sole_audit import longest_run
from pipeline.passage.experiment.contact_stepping.c3d_source import read_trial, stance_polarity
from pipeline.passage.experiment.contact_stepping.native_walk_clusters import rigid_fit, transform, metrics
from pipeline.passage.experiment.contact_stepping.notre_dame_cop import local_cop, plate_frame
from pipeline.passage.experiment.contact_stepping.notre_dame_sole import plane, heights
from pipeline.passage.experiment.contact_stepping.notre_dame_shape_bound import floor_constraints
from pipeline.passage.training.source_binding import sha256_file


def foot(data, side):
    return data["xyz"][:, [data["labels"].index(side+s) for s in ("FCC", "FM1", "FM5", "DP1")]]


def reference(stance, side, floor):
    p = foot(stance, side)[0]
    o, z = floor
    x = p[3]-p[0]
    x -= (x @ z)*z
    x /= np.linalg.norm(x)
    basis = np.stack([x, np.cross(z, x), z])
    origin = p[0]-((p[0]-o) @ z)*z
    return (p-origin) @ basis.T


def footprint(ref):
    poly = MultiPoint(ref[:, :2]).convex_hull.buffer(.015, quad_segs=4)
    lo, hi = np.array(poly.bounds).reshape(2, 2)
    grid = np.array([[x,y] for x in np.arange(lo[0],hi[0],.005)
                     for y in np.arange(lo[1],hi[1],.005)])
    grid = grid[covers(poly, points(grid))]
    boundary = np.asarray(poly.exterior.coords)
    edges = []
    for a,b in zip(boundary[:-1],boundary[1:],strict=True):
        edges.extend(a+(b-a)*u for u in np.linspace(0,1,max(1,int(np.ceil(np.linalg.norm(b-a)/.005))),endpoint=False))
    xy = np.unique(np.round(np.concatenate([grid,np.asarray(edges)]),10),axis=0)
    index = {tuple(p):i for i,p in enumerate(xy)}
    faces = np.asarray([[index[tuple(p)] for p in tri.exterior.coords[:-1]]
                        for tri in triangulate(MultiPoint(xy))],dtype=int)
    return xy, faces


def lower_surface(xy, constraints):
    """Lowest feasible height at every fixed horizontal sample."""
    lo, hi = np.full(len(xy),-.009), np.full(len(xy),.060)
    for n,b in constraints:
        rhs = b[:,None]-n[:,:2] @ xy.T
        down, up = n[:,2]<-1e-9, n[:,2]>1e-9
        if down.any():
            lo = np.maximum(lo,(rhs[down]/n[down,2,None]).max(axis=0))
        if up.any():
            hi = np.minimum(hi,(rhs[up]/n[up,2,None]).min(axis=0))
        if (rhs[~(down|up)] < -1e-8).any():
            return None
    if (lo > hi+1e-8).any():
        return None
    return np.column_stack([xy,lo])


def constraints(data, pose, common, allowed, sign):
    yield floor_constraints(pose,common,.009)
    for k in allowed:
        i=k-1
        loaded=(sign*data["vertical_force"][:,i]>=20).any(axis=1)
        yield floor_constraints((pose[0][loaded],pose[1][loaded]),plane(data["corners"][i]),.009)


def measure(data, pose, vertices, common, allowed, sign):
    sole=transform(vertices,pose)
    ground=heights(sole,common)
    active=np.zeros(len(sole),dtype=bool)
    near=np.zeros(ground.shape,dtype=bool)
    bad=np.zeros(len(sole),dtype=bool)
    rows=[]
    for k in allowed:
        i=k-1
        center,basis,local=plate_frame(data["corners"][i])
        plate=Polygon(local[:,:2]).buffer(.010,join_style=2)
        w=data["analog"][:,data["plate_channels"][i],:].transpose(0,2,1)
        cop,load=local_cop(w,data["origins"][i],sign)
        loaded=(sign*w[...,2]>=20).any(axis=1)
        active |= loaded
        q=(sole-center) @ basis.T
        h=-q[:,:,2]
        minima=h[loaded].min(axis=1)
        valid=(minima>=-.010)&(minima<=.020)
        bad[loaded] |= ~valid
        count,good,empty=0,0,0
        max_distance=0.
        for j in np.flatnonzero(loaded):
            contact=(h[j]>=-.010)&(h[j]<=.020)
            ids=np.flatnonzero(contact)
            if len(ids):
                ids=ids[covers(plate,points(q[j,ids,:2]))]
            near[j,ids]=True
            n=int(load[j].sum())
            count+=n
            if not n:
                continue
            if not len(ids):
                empty+=n
                continue
            region=MultiPoint(q[j,ids,:2]).convex_hull
            d=distance(points(cop[j,load[j]]),region)
            good+=int((d<=.030).sum())
            max_distance=max(max_distance,float(d.max()))
        if not len(minima) or not count:
            raise ValueError("missing assigned plate load")
        rows.append(dict(plate=k,loaded_ticks=len(minima),height_fraction=float(valid.mean()),
                         min_height_m=float(minima.min()),max_height_m=float(minima.max()),
                         cop_samples=count,cop_fraction=good/count,empty_samples=empty,
                         cop_max_distance_m=max_distance,
                         passed=bool(valid.mean()>=.95 and good/count>=.95 and max_distance<=.10
                                     and minima.min()>=-.010)))
    delta=np.diff(sole,axis=0)
    tangent=delta-(delta @ common[1])[...,None]*common[1]
    speed=np.linalg.norm(tangent,axis=-1)*200
    shared=near[:-1]&near[1:]
    sliding=shared.any(axis=1)&np.all(~shared|(speed>=.20),axis=1)
    missing=active[:-1]&active[1:]&~shared.any(axis=1)
    row=dict(plates=rows,ground_min_m=float(ground.min()),longest_bad_ticks=longest_run(bad),
             longest_missing_shared_intervals=longest_run(missing),longest_sliding_intervals=longest_run(sliding))
    row["passed"]=bool(all(r["passed"] for r in rows) and row["ground_min_m"]>=-.010
                       and max(row[k] for k in ("longest_bad_ticks","longest_missing_shared_intervals",
                                                "longest_sliding_intervals"))<20)
    return row


def run(freeze):
    f=json.loads(freeze.read_bytes())
    if sha256_file(Path(__file__))!=f["bindings"]["helper_sha256"]:
        raise ValueError("helper digest differs")
    for path,digest in f["bindings"]["files"].items():
        if sha256_file(Path(path))!=digest:
            raise ValueError("bound input differs: "+path)
    folder,reader=Path(f["source_folder"]),Path(f["reader_path"])
    stance=read_trial(folder/"eyes_closed_1.c3d",reader,"notre_dame")
    stride=read_trial(folder/"stride_1.c3d",reader,"notre_dame")
    if not np.array_equal(stance["corners"],stride["corners"]):
        raise ValueError("plate geometry differs")
    common=plane(stance["corners"])
    sign=stance_polarity(stance["vertical_force"])
    rows={}
    for side,sp,wp in (("R",[1],[1,3,4]),("L",[2],[2,5,6])):
        ref=reference(stance,side,plane(stance["corners"][sp[0]-1]))
        data=(stance,stride)
        poses=[rigid_fit(ref[:3],foot(d,side)[:,:3]) for d in data]
        xy,faces=footprint(ref)
        c=[q for d,p,a in zip(data,poses,(sp,wp),strict=True) for q in constraints(d,p,common,a,sign)]
        v=lower_surface(xy,c)
        if v is None:
            rows[side]=dict(passed=False,reason="no bounded height surface")
            continue
        err=max(float((v @ n.T-b).max()) for n,b in c)
        if err>1e-8:
            raise ValueError("surface constraint violation")
        edges=np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]])
        diff=v[edges[:,1]]-v[edges[:,0]]
        slope=float((abs(diff[:,2])/np.linalg.norm(diff[:,:2],axis=1)).max())
        trials={name:measure(d,p,v,common,a,sign) for name,d,p,a in
                zip(("stance","stride"),data,poses,(sp,wp),strict=True)}
        errors={name:metrics(np.linalg.norm(transform(ref[3:],p)-foot(d,side)[:,3:],axis=-1),.020,.030)
                for name,d,p in zip(("stance","stride"),data,poses,strict=True)}
        rows[side]=dict(vertices=v.tolist(),faces=faces.tolist(),reference=ref.tolist(),
                        height_range_m=[float(v[:,2].min()),float(v[:,2].max())],
                        footprint_extent_m=np.ptp(xy,axis=0).tolist(),max_edge_slope=slope,
                        constraint_violation_m=err,trials=trials,toe=errors,
                        passed=bool(slope<=1 and all(r["passed"] for r in trials.values())
                                    and all(r["passed"] for r in errors.values())))
    result=dict(freeze_sha256=sha256_file(freeze),bindings=f["bindings"],feet=rows,
                decision="curved_sole_candidate_only" if all(r["passed"] for r in rows.values())
                else "reject_sampled_curved_sole")
    with Path(f["result_path"]).open("x",encoding="utf-8",newline="\n") as stream:
        stream.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(dict(decision=result["decision"],feet={
        s:{k:v for k,v in r.items() if k not in ("vertices","faces","reference")} for s,r in rows.items()}),indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze",type=Path,required=True)
    run(parser.parse_args().freeze)
