"""Replay the upstream endpoint blend on bound raw motions, without inference."""
import argparse
import json
from pathlib import Path

import numpy as np

from pipeline.passage.experiment.contact_stepping.motionbricks_probe import (
    decode, fk, heading, make_inputs, measure, rig_parity, skin, yaw,
)
from pipeline.passage.experiment.contact_stepping.style_material_contact import contact_metrics, write_new
from pipeline.passage.training.source_binding import sha256_file


def localize(world, parents):
    local = world.copy()
    for j, p in enumerate(parents):
        if p >= 0:
            local[..., j, :, :] = np.linalg.inv(world[..., p, :, :]) @ world[..., j, :, :]
    return local


def guides(rig, case):
    local = localize(rig["bind"], rig["parents"])
    local[1:, :3, 3] = rig["rest"][1:, :3, 3]
    world = fk(local, rig["parents"])
    angle = heading(world[:, :3, 3], rig["names"].tolist())
    world[:, :3, 3] -= world[0, :3, 3].copy() * [1, 0, 1]
    world[:, :3, :] = yaw(np.pi/2-angle) @ world[:, :3, :]
    target = world.copy()
    target[:, :3, :] = yaw(np.deg2rad(case["yaw_deg"])) @ target[:, :3, :]
    target[:, :3, 3] += [case["x_m"], 0, case["z_m"]]
    return localize(np.stack((world, target)), rig["parents"])


def rotation_vectors(m):
    """Shortest rotation via symmetric quaternion eigensystem (xyzw)."""
    a,b,c = m[...,0,0],m[...,0,1],m[...,0,2]
    d,e,f = m[...,1,0],m[...,1,1],m[...,1,2]
    g,h,i = m[...,2,0],m[...,2,1],m[...,2,2]
    k = np.stack((a-e-i,b+d,c+g,h-f,
                  b+d,e-a-i,f+h,c-g,
                  c+g,f+h,i-a-e,d-b,
                  h-f,c-g,d-b,a+e+i),axis=-1).reshape(*m.shape[:-2],4,4)
    q = np.linalg.eigh(k)[1][...,-1]
    q *= np.where(q[...,3:] < 0,-1,1)
    n = np.linalg.norm(q[...,:3],axis=-1,keepdims=True)
    scale = np.divide(2*np.arctan2(n,q[...,3:]),n,out=np.full_like(n,2.),where=n>1e-12)
    return q[...,:3]*scale


def rotation_matrices(v):
    x,y,z = np.moveaxis(v,-1,0)
    zero = np.zeros_like(x)
    k = np.stack((zero,-z,y,z,zero,-x,-y,x,zero),axis=-1).reshape(*v.shape[:-1],3,3)
    theta = np.linalg.norm(v,axis=-1)[...,None,None]
    return np.eye(3)+np.sinc(theta/np.pi)*k+.5*np.sinc(theta/(2*np.pi))**2*(k@k)


def endpoint_blend(local, guide, *, root_only=False):
    """Upstream right-multiplied local deltas; root translation is world-space."""
    out = local.copy()
    start, end = guide[0], guide[1]
    delta = np.linalg.inv(local[[0, -1]]) @ guide
    vectors = rotation_vectors(delta[:, :, :3, :3])
    for i, w in enumerate(np.linspace(0, 1, len(local))):
        out[i, 0, :3, 3] += (1-w)*(start[0,:3,3]-local[0,0,:3,3])+w*(end[0,:3,3]-local[-1,0,:3,3])
        for k, weight in enumerate((1-w,w)):
            rot = rotation_matrices(vectors[k]*weight)
            if root_only:
                out[i,0,:3,:3] = out[i,0,:3,:3] @ rot[0]
            else:
                out[i,1:,:3,3] += (out[i,1:,:3,:3] @ (delta[k,1:,:3,3]*weight)[...,None])[...,0]
                out[i,:,:3,:3] = out[i,:,:3,:3] @ rot
    count = 1 if root_only else local.shape[1]
    if not np.allclose(out[[0,-1],:count],guide[:,:count],atol=1e-8):
        raise ValueError("endpoint parity failed")
    return out


def evaluate(local, rig, case):
    world = fk(local, rig["parents"])
    v = np.stack([skin(w, rig) for w in world])
    feet = {}
    for side in ("Left","Right"):
        ids = [rig["names"].tolist().index(side+n) for n in ("Foot","ToeBase")]
        mask = (np.isin(rig["indices"], ids)*rig["weights"]).sum(1) > .5
        feet[side] = v[:,mask][:,:,[0,2,1]]*[1,-1,1]
    contact = contact_metrics(feet,np.arange(len(v))/30,idle=case["key"]=="idle")
    floor = v[:,:,1].min(1)
    root = local[:,0,:3,3]
    return dict(min_mesh_z_m=float(floor.min()), worst_tick=int(floor.argmin()),
                floor_violating_ticks=int((floor<-.01).sum()),
                floor_violating_interior_ticks=int((floor[6:-6]<-.01).sum()),
                root_max_speed_mps=float(np.linalg.norm(np.diff(root[:,[0,2]],axis=0),axis=1).max()*30),
                root_x_extent=[float(root[:,0].min()),float(root[:,0].max())],
                crossings=int(np.count_nonzero((root[1:,0]<.3)!=(root[:-1,0]<.3))),
                contact=contact,material_passed=bool(floor.min()>=-.01 and contact["passed"]))


def run(path):
    f=json.loads(path.read_bytes())
    files=f["bindings"]["files"]
    if sha256_file(Path(__file__))!=f["bindings"]["helper_sha256"]:
        raise ValueError("helper differs")
    for p,h in files.items():
        if sha256_file(Path(p))!=h:
            raise ValueError("binding differs: "+p)
    parent=json.loads(Path(f["parent_freeze"]).read_bytes())
    old=json.loads(Path(parent["result_path"]).read_bytes())
    if old["freeze_sha256"]!=files[f["parent_freeze"]] or old["bindings"]!=parent["bindings"]:
        raise ValueError("parent mismatch")
    with np.load(parent["rig"],allow_pickle=False) as d:
        rig=dict(d)
    rig_parity(rig)
    names=json.loads(Path(parent["model_spec"]).read_bytes())["joint_names"]
    folder=Path(f["result_path"]).parent
    folder.mkdir(parents=True,exist_ok=True)
    rows=[]
    for case, prior in zip(parent["cases"],old["cases"],strict=True):
        if case["key"]!=prior["key"] or files[prior["cache"]]!=prior["sha256"]:
            raise ValueError("case mismatch")
        with np.load(prior["cache"],allow_pickle=False) as cache:
            inputs=make_inputs(rig,names,case)
            if any(not np.array_equal(cache[k],v) for k,v in inputs.items()):
                raise ValueError("guide inputs differ")
            raw=cache["output"][0,3:4*int(cache["count"][0])-3].astype(float)
        replay=measure(raw,rig,names,case)
        if any(v!=prior[k] for k,v in replay.items()):
            raise ValueError("raw replay differs")
        local=localize(decode(raw,rig,names),rig["parents"])
        guide=guides(rig,case)
        # Verify the exact full guide's projected model joint features.
        g=fk(guide,rig["parents"])
        idx=[rig["names"].tolist().index(n) for n in names]
        g=g[:,idx]
        pos=g[:,1:,:3,3]-g[:,0,None,:3,3]*[1,0,1]
        rot=g[:,:,:3,:2].swapaxes(-1,-2).reshape(2,-1)
        features=np.concatenate((pos.reshape(2,-1),rot),axis=1)
        if not np.allclose(features,inputs["local_poses"][0,[3,4]],atol=1e-7):
            raise ValueError("guide pose feature parity failed")
        corrected=endpoint_blend(local,guide)
        root_only=endpoint_blend(local,guide,root_only=True)
        row=dict(key=case["key"],raw=evaluate(local,rig,case),
                 root_only=evaluate(root_only,rig,case),full=evaluate(corrected,rig,case),
                 endpoint_max_error=float(np.abs(corrected[[0,-1]]-guide).max()),
                 max_root_vertical_correction_m=float(np.abs(corrected[:,0,1,3]-local[:,0,1,3]).max()))
        write_new(folder/(case["key"]+".json"),row)
        rows.append(row)
        print(json.dumps(row),flush=True)
    write_new(Path(f["result_path"]),dict(freeze_sha256=sha256_file(path),bindings=f["bindings"],cases=rows,
              decision="endpoint_capacity_only" if all(r["full"]["material_passed"] for r in rows)
              else "reject_endpoint_correction_as_sufficient"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--freeze",type=Path,required=True)
    run(p.parse_args().freeze)
