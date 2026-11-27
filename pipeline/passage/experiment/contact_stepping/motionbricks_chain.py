"""Qualify new fixed native motions with common guide endpoints and seams."""
import argparse
import json
from pathlib import Path

import numpy as np

from pipeline.passage.experiment.contact_stepping.motionbricks_probe import decode, fk, make_inputs, rig_parity, yaw
from pipeline.passage.experiment.contact_stepping.motionbricks_endpoint import endpoint_blend, guides, localize
from pipeline.passage.experiment.contact_stepping.native_skinning import NativeSkinning, audit, foot_masks
from pipeline.passage.experiment.contact_stepping.style_material_contact import write_new
from pipeline.passage.training.source_binding import sha256_file


def request(start, end, tokens):
    """World guide [X,Z,yaw degrees] to model's canonical start frame."""
    delta = yaw(-np.deg2rad(start[2])) @ np.array([end[0]-start[0],0.,end[1]-start[1]])
    return dict(x_m=float(delta[0]),z_m=float(delta[2]),yaw_deg=end[2]-start[2],tokens=tokens)


def place(local, start):
    out = local.copy()
    rot = yaw(np.deg2rad(start[2]))
    out[:,0,:3,:] = rot @ out[:,0,:3,:]
    out[:,0,:3,3] += [start[0],0,start[1]]
    return out


def join(parts):
    seams = []
    n = len(parts[0])
    for a,b in zip(parts,parts[1:]):
        error = float(np.abs(a[-1]-b[0]).max())
        if error > 1e-8:
            raise ValueError("common native guide seam differs")
        seams.append(dict(tick=n-1,max_matrix_error=error))
        n += len(b)-1
    return np.concatenate([parts[0],*[p[1:] for p in parts[1:]]]),seams


def crossings(root, margin=.25):
    """Report plane transitions and settled sides separately; no debounce."""
    x = root[:,0]
    rows = []
    for i in np.flatnonzero((x[1:]<0)!=(x[:-1]<0)):
        alpha = -x[i]/(x[i+1]-x[i])
        rows.append(dict(time_s=float((i+alpha)/30),direction="entry" if x[i+1]>x[i] else "exit",
                         transverse_m=float(root[i,2]+alpha*(root[i+1,2]-root[i,2]))))
    settled = []
    for v in x:
        side = -1 if v<=-margin else 1 if v>=margin else 0
        if side and (not settled or side!=settled[-1]):
            settled.append(side)
    return rows,settled


def generate(session, rig, names, segment, folder, freeze_hash):
    key = segment["key"]
    spec = request(segment["start"],segment["end"],segment["tokens"])
    inputs = make_inputs(rig,names,spec)
    p = folder/(key+".npz")
    if p.exists():
        with np.load(p,allow_pickle=False) as a:
            if a["freeze_sha256"].item()!=freeze_hash or any(not np.array_equal(a[k],v) for k,v in inputs.items()):
                raise ValueError("cached request differs")
            raw,count = a["output"],a["count"]
    else:
        raw,count = session.run(["pred_global_motions","pred_num_tokens"],inputs)
        with p.open("xb") as h:
            np.savez_compressed(h,**inputs,output=raw,count=count,freeze_sha256=freeze_hash)
    if raw.shape!=(1,64,366) or count.tolist()!=[segment["tokens"]] or not np.isfinite(raw).all():
        raise ValueError("native prediction contract differs")
    samples = raw[0,3:4*int(count[0])-3].astype(float)
    local = localize(decode(samples,rig,names),rig["parents"])
    guide = guides(rig,spec)
    corrected = place(endpoint_blend(local,guide),segment["start"])
    # A separately constructed world guide must agree, including orientation.
    neutral = guides(rig,dict(x_m=0.,z_m=0.,yaw_deg=0.))[0]
    expected = np.stack([place(neutral[None],v)[0] for v in (segment["start"],segment["end"])])
    if not np.allclose(corrected[[0,-1]],expected,atol=1e-8):
        raise ValueError("placed endpoint differs")
    return corrected,dict(key=key,cache=p.as_posix(),sha256=sha256_file(p),frames=len(corrected))


def qualify(local,seams,rig,skinning,masks,case):
    world = fk(local,rig["parents"])
    clock = np.arange(len(local))/30
    floor,contact = audit(skinning,iter(world),clock,masks,idle=case["idle"])
    root = local[:,0,:3,3]
    events,settled = crossings(root)
    velocity = np.diff(root[:,[0,2]],axis=0)*30
    speed = np.linalg.norm(velocity,axis=1)
    for s in seams:
        k=s["tick"]
        s.update(speed_before_mps=float(speed[k-1]),speed_after_mps=float(speed[k]),
                 velocity_jump_mps=float(np.linalg.norm(velocity[k]-velocity[k-1])))
    gap = events[1]["time_s"]-events[0]["time_s"] if len(events)==2 else None
    checks = dict(floor=bool(floor.min()>=-.01),contact=contact["passed"],speed=bool(speed.max()<=2),
                  events=[e["direction"] for e in events]==case["directions"],
                  settled=settled==case["settled"],duration=bool(clock[-1]>=case["min_seconds"]),
                  return_gap=case.get("max_return_gap_s") is None or gap is not None and gap<=case["max_return_gap_s"])
    return dict(ticks=len(local),duration_s=float(clock[-1]),min_mesh_z_m=float(floor.min()),
                floor_violating_ticks=int((floor<-.01).sum()),worst_floor_tick=int(floor.argmin()),
                contact=contact,max_root_speed_mps=float(speed.max()),
                root_x_extent=[float(root[:,0].min()),float(root[:,0].max())],
                crossings=events,settled_sides=settled,return_gap_s=gap,seams=seams,checks=checks,
                passed=all(checks.values()))


def run(path):
    import onnxruntime as ort
    f=json.loads(path.read_bytes())
    files=f["bindings"]["files"]
    digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f["bindings"]["helper_sha256"]:
        raise ValueError("helper differs")
    for p,h in files.items():
        if sha256_file(Path(p))!=h:
            raise ValueError("binding differs: "+p)
    parent=json.loads(Path(f["raw_freeze"]).read_bytes())
    with np.load(parent["rig"],allow_pickle=False) as a:
        rig=dict(a)
    parity=rig_parity(rig)
    skinning=NativeSkinning(rig); masks=foot_masks(rig)
    names=json.loads(Path(parent["model_spec"]).read_bytes())["joint_names"]
    options=ort.SessionOptions(); options.intra_op_num_threads=4;options.inter_op_num_threads=1
    session=ort.InferenceSession(parent["model"],sess_options=options,providers=["CPUExecutionProvider"])
    folder=Path(f["result_path"]).parent
    folder.mkdir(parents=True,exist_ok=True)
    segments={s["key"]:s for s in f["segments"]}
    if len(segments)!=len(f["segments"]):
        raise ValueError("duplicate segment key")
    parts={}; receipts={}; rows=[]
    for case in f["cases"]:
        for key in case["segments"]:
            if key not in parts:
                # Fixed per-request seed, independent of checkpoint order.
                ort.set_seed(0)
                parts[key],receipts[key]=generate(session,rig,names,segments[key],folder,digest)
        local,seams=join([parts[key] for key in case["segments"]])
        row=dict(key=case["key"],segments=case["segments"],**qualify(local,seams,rig,skinning,masks,case))
        write_new(folder/(case["key"]+".json"),row)
        rows.append(row);print(json.dumps(row),flush=True)
    write_new(Path(f["result_path"]),dict(freeze_sha256=digest,bindings=f["bindings"],rig_parity=parity,
              cases=rows,segments=list(receipts.values()),decision="physical_chain_capacity_only" if all(r["passed"] for r in rows)
              else "reject_static_guide_chain_as_complete_source"))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--freeze",type=Path,required=True);run(p.parse_args().freeze)
