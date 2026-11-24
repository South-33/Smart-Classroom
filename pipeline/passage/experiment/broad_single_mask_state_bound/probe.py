"""Broader consumed synthetic single-mask shape diagnostic; fixed prior feature and fit."""
import hashlib
import subprocess
import json
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from pipeline.passage.benchmark.mask_observations import unpack
from pipeline.passage.benchmark.mask_sidecar_observations import observe_sidecar
from pipeline.passage.training.source_binding import sha256_file

torch.set_num_threads(2)
cv2.setNumThreads(1)
p=Path("pipeline/passage")
out=p/"experiment/broad_single_mask_state_bound/output"
out.mkdir(parents=True,exist_ok=True)
source=p/"benchmark/receipts/raw-pathlet-time-coverage-result-20261125.json"
prior=json.loads(source.read_text())
reference=p/"benchmark/receipts/single-mask-state-bound-v1-freeze-20261125.json"
ref=json.loads(reference.read_text())
model=p/"experiment/synthetic_instance_finetune/output/train-v1/best.pt"
model_hash="c6b5492bee5ea57f3a387ca76799702e3a3e3440fa822e114268a1742abef8b1"
renders=p/"training/output/rendered-observation"
sidecars=p/"experiment/track_local_rgb_endpoint/output/mask-sidecars-v1"
raw=subprocess.check_output(["git","show","801a7fd658f71c420e17399bb584884c918ad4b6:pipeline/passage/benchmark/receipts/temporal-peer-curriculum-v3-source-20261111.json"])
assert hashlib.sha256(raw).hexdigest()==prior["bindings"]["curriculum_source_sha256"]
expected={r["scene"]:r for group in json.loads(raw)["groups"] for r in group["arms"].values()}
assert len(expected)==96
def mask_feature(mask):
    ys,xs=np.nonzero(mask)
    h,w=mask.shape
    x1,x2,y1,y2=int(xs.min()),int(xs.max()+1),int(ys.min()),int(ys.max()+1)
    geom=[(x1+x2)*.5/w,(y1+y2)*.5/h,(x2-x1)/w,(y2-y1)/h,y2/h,len(xs)/(w*h)]
    # Shape within each visible bounding box, independent of absolute location.
    # Four vertical bands, normalized horizontal mass centroid and spread,
    # plus fill fraction; retain the visible truncation pattern over time.
    crop=mask[y1:y2,x1:x2]
    raster=cv2.resize(crop.astype(np.float32),(8,8),interpolation=cv2.INTER_AREA)
    bands=[]
    for band in np.split(raster,4,axis=0):
        weights=band.sum(0)
        xx=(np.arange(8)+.5)/8
        mass=float(weights.sum())
        center=float((weights*xx).sum()/max(mass,1e-8))
        spread=float(np.sqrt((weights*(xx-center)**2).sum()/max(mass,1e-8)))
        bands.extend([float(band.mean()),center,spread])
    return torch.tensor(geom+bands,dtype=torch.float32)

def capture(scene):
    folder=renders/scene["scene"]
    sidecar=sidecars/scene["scene"]
    spec=expected[scene["scene"]]
    data,mask_rows,hit,path=observe_sidecar(folder,sidecar,model,spec["manifest_sha256"],spec["frames_sha256"],model_hash)
    credit=defaultdict(list)
    for row in mask_rows:
        credit[(row["role"],row["source_frame"])].append(row)
    by=defaultdict(dict)
    for i,row in enumerate(data["rows"]):
        lo,hi=data["offsets"][i:i+2]
        if lo==hi:continue
        truth=[]
        for r in credit[(row["role"],row["source_frame"])]:
            mask=cv2.imread(str(sidecar/r["path"]),cv2.IMREAD_GRAYSCALE)
            assert mask is not None
            truth.append((r["actor_id"],mask>0))
        for j in range(lo,hi):
            mask=unpack(data["masks"][j],tuple(data["shape"]))
            overlaps=sorted(((int(np.count_nonzero(mask&m)),a) for a,m in truth),reverse=True)
            if not overlaps or overlaps[0][0]==0:continue
            overlap,actor=overlaps[0]
            share=overlap/int(mask.sum())
            if share<.5:continue
            key=(row["role"],actor)
            time=float(row["timestamp_ms"])
            rank=(share,float(data["confidence"][j]))
            previous=by[key].get(time)
            if previous is None or rank>previous[0]:
                by[key][time]=(rank,mask_feature(mask))
    tracks=[]
    for t in scene["tracks"]:
        values=by[(t["role"],t["actor_id"])]
        if not values:continue
        times=sorted(values)
        tracks.append({"role":t["role"],"actor_id":t["actor_id"],"label":t["label"],"timestamps_ms":torch.tensor(times),"features":torch.stack([values[t][1] for t in times])})
    result={**scene,"tracks":tracks,"cache_sha256":sha256_file(path),"cache_hit":hit}
    return result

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

scenes=[]
files=sorted((p/"experiment/track_local_return_state/output/v1/scenes").glob("scene-*.pt"))
assert len(files)==96
digest=hashlib.sha256()
for f in files:
    digest.update(f.name.encode("ascii"))
    digest.update(sha256_file(f).encode("ascii"))
assert digest.hexdigest()==prior["bindings"]["cache_digests"]["state"]
# Each scene acquisition is independently committed by the observation cache.
# Resume uses verified hits without re-running segmentation.
for f in files:
    s=torch.load(f,map_location="cpu",weights_only=True)
    s=capture(s)
    scenes.append(s)
    print(len(scenes),s["scene"],s["cache_hit"],sum(len(t["features"]) for t in s["tracks"]),flush=True)
assert {s["scene"] for s in scenes}==set(expected)
results={}
for shape in (False,True):
    rows=[]
    for family in sorted({s["family"] for s in scenes}):
        train=[t for s in scenes if s["family"]!=family for t in s["tracks"]]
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
                ts=s["tracks"]
                z=(torch.tensor(np.stack([feature(t,shape) for t in ts]),dtype=torch.float32)-mean)/std
                pred=torch.stack([m(z) for m in models]).mean(0).argmax(1).tolist()
                rows.append(dict(scene=s["scene"],family=family,truth=s["truth_counts"],counts=count(ts,pred),tracks=[dict(role=t["role"],actor=t["actor_id"],truth=t["label"],pred=pr,observations=len(t["features"])) for t,pr in zip(ts,pred,strict=True)]))
    summary={"exact":sum(r["counts"]==r["truth"] for r in rows),"fp":sum(max(0,r["counts"][d]-r["truth"][d]) for r in rows for d in ("entry","exit")),"fn":sum(max(0,r["truth"][d]-r["counts"][d]) for r in rows for d in ("entry","exit"))}
    results["geometry_shape" if shape else "geometry"]={"summary":summary,"rows":rows}
    print(shape,summary,flush=True)
result={"scope":"96 consumed synthetic scenes; held-family, ideal grouping, directional counts not settled events","source_sha256":sha256_file(source),"reference_sha256":sha256_file(reference),"state_cache_digest":digest.hexdigest(),"curriculum_source_sha256":hashlib.sha256(raw).hexdigest(),"cache_sha256":{s["scene"]:s["cache_sha256"] for s in scenes},"results":results}
(out/"v1.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
