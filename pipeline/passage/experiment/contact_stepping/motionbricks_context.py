"""Matched moving/repeated guide context test using one qualified native motion."""
import argparse
import json
from pathlib import Path

import numpy as np

from pipeline.passage.experiment.contact_stepping.motionbricks_probe import decode, fk, heading, yaw
from pipeline.passage.experiment.contact_stepping.motionbricks_endpoint import endpoint_blend, guides, localize
from pipeline.passage.experiment.contact_stepping.motionbricks_chain import join, qualify
from pipeline.passage.experiment.contact_stepping.native_skinning import NativeSkinning, foot_masks
from pipeline.passage.experiment.contact_stepping.style_material_contact import write_new
from pipeline.passage.training.source_binding import sha256_file


def transform(local, angle, delta):
    out=local.copy()
    out[...,0,:3,:]=yaw(angle)@out[...,0,:3,:]
    out[...,0,:3,3]+=delta
    return out


def anchor(source, index, goal, rig):
    world=fk(source[index],rig["parents"])
    angle=np.deg2rad(goal[2])-heading(world[:,:3,3],rig["names"].tolist())
    root=yaw(angle)@source[index,0,:3,3]
    return transform(source,angle,np.array([goal[0]-root[0],0.,goal[1]-root[2]]))


def encode(poses, rig, names, tokens):
    """Replicate published context/target root and pose feature equations."""
    if len(poses)!=8:
        raise ValueError("need four context and four target poses")
    world=fk(poses,rig["parents"])
    angle=float(heading(world[3,:,:3,3],rig["names"].tolist())-np.pi/2)
    origin=poses[3,0,:3,3]*[1,0,1]
    aligned=transform(poses,-angle,-yaw(-angle)@origin)
    w=fk(aligned,rig["parents"])
    w=w[:,[rig["names"].tolist().index(n) for n in names]]
    pos=w[:,:,:3,3]
    root=pos[:,0]
    h=heading(pos,names)
    following=[1,2,3,3,5,6,7,7]
    dh=h[following]-h
    velocity=(root[following]-root)*30
    local_root=np.column_stack((np.arctan2(np.sin(dh),np.cos(dh))*30,velocity[:,0],velocity[:,2],root[:,1]))
    relative=pos[:,1:]-root[:,None]*[1,0,1]
    rot=w[:,:,:3,:2].swapaxes(-1,-2).reshape(8,-1)
    mask=np.ones((1,8),np.int32);allowed=np.zeros((1,11),np.int32)
    allowed[0,tokens-6]=1
    inputs=dict(global_root_values=np.column_stack((root,np.cos(h),np.sin(h)))[None].astype("f"),
                local_root_values=local_root[None].astype("f"),
                local_poses=np.concatenate((relative.reshape(8,-1),rot),axis=1)[None].astype("f"),
                has_global_root_values=mask,has_local_root_values=mask.copy(),has_local_poses=mask.copy(),
                allowed_pred_num_tokens=allowed)
    return inputs,aligned[[3,4]],angle,origin


def run(path):
    import onnxruntime as ort
    f=json.loads(path.read_bytes());files=f["bindings"]["files"];digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f["bindings"]["helper_sha256"]:raise ValueError("helper differs")
    for p,h in files.items():
        if sha256_file(Path(p))!=h:raise ValueError("binding differs: "+p)
    rawfreeze=json.loads(Path(f["raw_freeze"]).read_bytes())
    with np.load(rawfreeze["rig"],allow_pickle=False) as z:rig=dict(z)
    names=json.loads(Path(rawfreeze["model_spec"]).read_bytes())["joint_names"]
    old=json.loads(Path(rawfreeze["result_path"]).read_bytes())
    endpoint=json.loads(Path(f["endpoint_result"]).read_bytes())
    original=old["cases"][0];spec=rawfreeze["cases"][0]
    if original["key"]!="straight" or endpoint["cases"][0]["key"]!="straight":raise ValueError("source differs")
    with np.load(original["cache"],allow_pickle=False) as z:raw=z["output"][0,3:61].astype(float)
    source=endpoint_blend(localize(decode(raw,rig,names),rig["parents"]),guides(rig,spec))
    skin=NativeSkinning(rig);masks=foot_masks(rig)
    from pipeline.passage.experiment.contact_stepping.motionbricks_endpoint import evaluate
    if evaluate(source,rig,spec)!=endpoint["cases"][0]["full"]:raise ValueError("source replay differs")
    if not endpoint["cases"][0]["full"]["material_passed"] or endpoint["cases"][0]["full"]["root_max_speed_mps"]>2:
        raise ValueError("source not qualified numerically")
    folder=Path(f["result_path"]).parent;folder.mkdir(parents=True,exist_ok=True)
    anchors={k:anchor(source,v["index"],v["goal"],rig) for k,v in f["anchors"].items()}
    opt=ort.SessionOptions();opt.intra_op_num_threads=4;opt.inter_op_num_threads=1
    session=ort.InferenceSession(rawfreeze["model"],sess_options=opt,providers=["CPUExecutionProvider"])
    arms={}; receipts=[]
    for mode in ("repeated","moving"):
        parts={}
        for s in f["segments"]:
            a=f["anchors"][s["start"]]["index"];b=f["anchors"][s["end"]]["index"]
            poses=np.concatenate((anchors[s["start"]][a-3:a+1],anchors[s["end"]][b:b+4]))
            if mode=="repeated":poses=np.concatenate((np.repeat(poses[3:4],4,0),np.repeat(poses[4:5],4,0)))
            inputs,guide,angle,origin=encode(poses,rig,names,s["tokens"])
            key=mode+"-"+s["key"];cache=folder/(key+".npz")
            if cache.exists():
                with np.load(cache,allow_pickle=False) as z:
                    if z["freeze_sha256"].item()!=digest or any(not np.array_equal(z[k],v) for k,v in inputs.items()):
                        raise ValueError("cached context differs")
                    output,count=z["output"],z["count"]
            else:
                ort.set_seed(0)
                output,count=session.run(["pred_global_motions","pred_num_tokens"],inputs)
                with cache.open("xb") as h:np.savez_compressed(h,**inputs,output=output,count=count,freeze_sha256=digest)
            if output.shape!=(1,64,366) or count.tolist()!=[s["tokens"]] or not np.isfinite(output).all():
                raise ValueError("output differs")
            native=decode(output[0,3:4*int(count[0])-3].astype(float),rig,names)
            local=transform(endpoint_blend(localize(native,rig["parents"]),guide),angle,origin)
            if not np.allclose(local[[0,-1]],poses[[3,4]],atol=1e-8):raise ValueError("world endpoint differs")
            parts[s["key"]]=local
            receipts.append(dict(key=key,cache=cache.as_posix(),sha256=sha256_file(cache),
                                 context_velocity_max=float(np.linalg.norm(inputs["local_root_values"][0,:3,1:3],axis=1).max())))
        rows=[]
        for c in f["cases"]:
            local,seams=join([parts[k] for k in c["segments"]])
            row=dict(key=c["key"],**qualify(local,seams,rig,skin,masks,c))
            write_new(folder/(mode+"-"+c["key"]+".json"),row)
            rows.append(row);print(mode,json.dumps(row),flush=True)
        arms[mode]=rows
    write_new(Path(f["result_path"]),dict(freeze_sha256=digest,bindings=f["bindings"],arms=arms,segments=receipts,
              decision="moving_context_capacity_only" if all(c["passed"] for c in arms["moving"])
              else "reject_moving_context_as_sufficient"))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--freeze",type=Path,required=True);run(p.parse_args().freeze)
