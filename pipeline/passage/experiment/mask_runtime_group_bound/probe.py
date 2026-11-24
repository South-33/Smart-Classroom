"""Fixed state classifier on identical masks with oracle and causal motion grouping."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pipeline.passage.benchmark.mask_observations import unpack
from pipeline.passage.benchmark.mask_sidecar_observations import observe_sidecar
from pipeline.passage.benchmark.mask_state_rows import observation_rows, audit_credits, ideal_tracks, runtime_tracks
from pipeline.passage.training.source_binding import sha256_file

p=Path("pipeline/passage")
out=p/"experiment/mask_runtime_group_bound/output"
out.mkdir(parents=True,exist_ok=True)
reference=p/"benchmark/receipts/broad-single-mask-state-bound-v1-result-20261125.json"
prior=json.loads(reference.read_text())
raw=subprocess.check_output(["git","show","801a7fd658f71c420e17399bb584884c918ad4b6:pipeline/passage/benchmark/receipts/temporal-peer-curriculum-v3-source-20261111.json"])
assert hashlib.sha256(raw).hexdigest()==prior["curriculum_source_sha256"]
expected={r["scene"]:r for g in json.loads(raw)["groups"] for r in g["arms"].values()}
assert len(expected)==96
model=p/"experiment/synthetic_instance_finetune/output/train-v1/best.pt"
model_hash="c6b5492bee5ea57f3a387ca76799702e3a3e3440fa822e114268a1742abef8b1"
renders=p/"training/output/rendered-observation"
sidecars=p/"experiment/track_local_rgb_endpoint/output/mask-sidecars-v1"
torch.set_num_threads(2)
cv2.setNumThreads(1)

def iou_box(a,b):
    wh=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]))
    inter=float(np.prod(wh));return inter/max(1,float(np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter))
def cost(track,i,j,boxes,masks,times):
    k,a=track[-1];last=boxes[k][a];c=(last[:2]+last[2:])/2
    pred=c.copy()
    if len(track)>1:
        h,b=track[-2];prev=boxes[h][b]
        pred+=(c-(prev[:2]+prev[2:])/2)*(times[i]-times[k])/(times[k]-times[h])
    size=last[2:]-last[:2];pb=np.r_[pred-size/2,pred+size/2]
    db=boxes[i][j];dc=(db[:2]+db[2:])/2
    center=float(np.linalg.norm(dc-pred))/max(1,size[1],db[3]-db[1])
    area=max(1,float(np.prod(size)));other=max(1,float(np.prod(db[2:]-db[:2])))
    ratio=max(area,other)/min(area,other)
    if center>.75 or ratio>2.5:return 1000.
    dx,dy=pred-c;mask=masks[k][a];h,w=mask.shape
    shifted=cv2.warpAffine(mask.astype(np.uint8),np.array([[1,0,dx],[0,1,dy]],np.float32),(w,h),flags=cv2.INTER_NEAREST).astype(bool)
    target=masks[i][j];iou=np.count_nonzero(shifted&target)/max(1,np.count_nonzero(shifted|target))
    return .55*(1-iou)+.25*(1-iou_box(pb,db))+.15*min(center/.75,1)+.05*min(np.log(ratio)/np.log(2.5),1)

def associate(masks,boxes,times):
    from ultralytics.trackers.utils.matching import linear_assignment
    tracks=[]
    for i,ms in enumerate(masks):
        active=[t for t in tracks if times[i]-times[t[-1][0]]<=300.00001]
        used=set()
        if active and ms:
            mat=np.array([[cost(t,i,j,boxes,masks,times) for j in range(len(ms))] for t in active],np.float32)
            pairs,_,_=linear_assignment(mat,thresh=.85,use_lap=True)
            for a,j in np.asarray(pairs,dtype=int).reshape(-1,2):
                active[a].append((i,j));used.add(j)
        for j in range(len(ms)):
            if j not in used:tracks.append([(i,j)])
    return tracks

def feature(t, shape):
    x=t['features'].numpy() if shape else t['features'][:,:6].numpy();times=t['timestamps_ms'].numpy()
    assert len(x)>0 and len(x)==len(times)
    q=np.linspace(times[0],times[-1],9)
    seq=np.stack([np.interp(q,times,x[:,i]) for i in range(x.shape[1])],axis=1)
    # Geometry in image coordinates only. No physical actor labels, camera family or truth time.
    return np.r_[seq.ravel(),x.min(0),x.max(0),x.mean(0),(times[-1]-times[0])/1000.,float(t['role']=='outside')]
def match(src,dst):
    owner={}
    def assign(i,seen):
        for j in sorted(range(len(dst)),key=lambda j:(abs(dst[j]-src[i]),dst[j])):
            if j in seen or not -300<=dst[j]-src[i]<=3000:continue
            seen.add(j)
            if j not in owner or assign(owner[j],seen):
                owner[j]=i;return True
        return False
    for i in range(len(src)):assign(i,set())
    return len(owner)
def count(ts,pred):
    ends=defaultdict(list)
    for t,l in zip(ts,pred,strict=True):
        if l in (1,2):
            ends[(t['role'],l)].append(float(t['timestamps_ms'][-1 if l==1 else 0]))
    return {d:match(ends[(src,1)],ends[(dst,2)]) for d,src,dst in [('entry','outside','inside'),('exit','inside','outside')]}


def motion_groups(data):
    """Use the previously tested causal mask/box motion association unchanged."""
    groups=[]
    for role in ("inside","outside"):
        frames=[i for i,r in enumerate(data["rows"]) if r["role"]==role]
        ids=[list(range(*data["offsets"][i:i+2])) for i in frames]
        masks=[[unpack(data["masks"][j],tuple(data["shape"])) for j in js] for js in ids]
        boxes=[[data["boxes"][j] for j in js] for js in ids]
        times=[float(data["rows"][i]["timestamp_ms"]) for i in frames]
        groups.extend([[ids[i][j] for i,j in group] for group in associate(masks,boxes,times)])
    return groups

def audit_groups(rows,groups,credits):
    """Split mixed tracks by credit only for diagnosis; never for runtime."""
    split=[]
    stats=Counter()
    actor_total=Counter()
    best=Counter()
    for row,(a,share) in zip(rows,credits,strict=True):
        if a is not None and share>=.5:
            actor_total[(row["role"],a)]+=1
    for group in groups:
        by=defaultdict(list)
        for i in group:
            a,share=credits[i]
            key=a if a is not None and share>=.5 else None
            by[key].append(i)
        known={a:len(ids) for a,ids in by.items() if a is not None}
        stats["runtime_groups"]+=1
        stats["mixed_groups"]+=len(known)>1
        stats["unknown_rows"]+=len(by.get(None,[]))
        stats["known_rows"]+=sum(known.values())
        stats["dominant_rows"]+=max(known.values(),default=0)
        for a,n in known.items():
            key=(rows[group[0]]["role"],a)
            best[key]=max(best[key],n)
        split.extend(by.values())
    stats["best_actor_rows"]=sum(best.values())
    stats["actor_roles"]=len(actor_total)
    stats["complete_actor_roles"]=sum(best[a]==n for a,n in actor_total.items())
    stats["split_groups"]=len(split)
    return split,dict(stats)

def capture(s):
    scene=s["scene"]
    e=expected[scene]
    data,masks,hit,path=observe_sidecar(renders/scene,sidecars/scene,model,e["manifest_sha256"],e["frames_sha256"],model_hash)
    assert hit and sha256_file(path)==prior["cache_sha256"][scene]
    rows=observation_rows(data)
    groups=motion_groups(data)  # No audit credit passed to association.
    rt=runtime_tracks(rows,groups)
    credits=audit_credits(data,masks,sidecars/scene)
    ideal=ideal_tracks(rows,credits,s["tracks"])
    split,stats=audit_groups(rows,groups,credits)
    st=runtime_tracks(rows,split)
    return {**s,"ideal":ideal,"runtime":rt,"oracle_split":st,"group_stats":stats}

scenes=[]
files=sorted((p/"experiment/track_local_return_state/output/v1/scenes").glob("scene-*.pt"))
assert len(files)==96
digest=hashlib.sha256()
for f in files:
    digest.update(f.name.encode("ascii"));digest.update(sha256_file(f).encode("ascii"))
assert digest.hexdigest()==prior["state_cache_digest"]
for f in files:
    s=capture(torch.load(f,map_location="cpu",weights_only=True))
    scenes.append(s)
    print(len(scenes),s["scene"],s["group_stats"],flush=True)
assert {s["scene"] for s in scenes}==set(expected)
results={}
for shape in (False,True):
    modes=("ideal","runtime","oracle_split")
    rows={m:[] for m in modes}
    for family in sorted({s["family"] for s in scenes}):
        train=[t for s in scenes if s["family"]!=family for t in s["ideal"]]
        x=torch.tensor(np.stack([feature(t,shape) for t in train]),dtype=torch.float32)
        y=torch.tensor([t["label"] for t in train])
        mean=x.mean(0);std=x.std(0).clamp(min=.01);x=(x-mean)/std
        models=[]
        for seed in (17,29,43):
            torch.manual_seed(seed)
            m=nn.Sequential(nn.Linear(x.shape[1],64),nn.GELU(),nn.Linear(64,4))
            opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.01)
            for _ in range(100):
                opt.zero_grad();loss=F.cross_entropy(m(x),y);loss.backward();opt.step()
            models.append(m.eval())
        with torch.no_grad():
            for s in scenes:
                if s["family"]!=family:continue
                for mode in modes:
                    ts=s[mode]
                    z=(torch.tensor(np.stack([feature(t,shape) for t in ts]),dtype=torch.float32)-mean)/std
                    pred=torch.stack([m(z) for m in models]).mean(0).argmax(1).tolist()
                    rows[mode].append(dict(scene=s["scene"],family=family,arm=s["arm"],truth=s["truth_counts"],counts=count(ts,pred),tracks=[dict(role=t["role"],actor=t.get("actor_id"),truth=t.get("label"),pred=pr,observations=len(t["features"]),first_ms=float(t["timestamps_ms"][0]),last_ms=float(t["timestamps_ms"][-1])) for t,pr in zip(ts,pred,strict=True)]))
    for mode,rs in rows.items():
        summary={"exact":sum(r["counts"]==r["truth"] for r in rs),"fp":sum(max(0,r["counts"][d]-r["truth"][d]) for r in rs for d in ("entry","exit")),"fn":sum(max(0,r["truth"][d]-r["counts"][d]) for r in rs for d in ("entry","exit"))}
        name=("shape" if shape else "geometry")+"_"+mode
        results[name]={"summary":summary,"rows":rs}
        if mode=="ideal":
            key="geometry_shape" if shape else "geometry"
            original=prior["summary"][key]["overall"]
            assert summary=={k:original[k] for k in ("exact","fp","fn")}
            for r,q in zip(rs,prior["rows"],strict=True):
                assert r["scene"]==q["scene"] and r["counts"]==q[key]
        print(name,summary,flush=True)
stats=Counter()
for s in scenes:stats.update(s["group_stats"])
result={"scope":"96 consumed synthetic directional counts; same fixed ideal-trained classifier evaluated on oracle, causal runtime and oracle-split runtime groups; no settled events","reference_sha256":sha256_file(reference),"state_cache_digest":digest.hexdigest(),"group_stats":dict(stats),"scene_group_stats":{s["scene"]:s["group_stats"] for s in scenes},"results":results}
(out/"v1.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
