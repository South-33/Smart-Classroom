import hashlib,json,subprocess
from pathlib import Path
from collections import Counter,defaultdict
import torch
from pipeline.passage.training.source_binding import sha256_file
p=Path("pipeline/passage")
root=p/"experiment"
dirs={"absolute_mask":root/"pathlet_absolute_mask_pair_affinity/output/v1/scenes","pathlet":root/"pathlet_transaction_pair_affinity/output/v1/scenes","state":root/"track_local_return_state/output/v1/scenes"}
ref="pipeline/passage/benchmark/receipts/jamb-occlusion-topology-v1-freeze-20261116.json"
data=subprocess.check_output(["git","show","bb7bc39d66cb045c8c4e2590cda56ac29ba3f6cb:"+ref])
assert hashlib.sha256(data).hexdigest()=="499b96b4b7401119bed2b821052c81123900869ff115f191ed02c5ac2ef5f797"
binding=json.loads(data)["bindings"]
files={k:sorted(v.glob("scene-*.pt")) for k,v in dirs.items()}
for k,fs in files.items():
 h=hashlib.sha256()
 assert len(fs)==96
 for f in fs:
  h.update(f.name.encode("ascii"));h.update(sha256_file(f).encode("ascii"))
 assert h.hexdigest()==binding[k+"_cache_digest"],k
print("All three cache digests match original freeze",flush=True)
share_min=0.5
src=subprocess.check_output(["git","show","801a7fd658f71c420e17399bb584884c918ad4b6:pipeline/passage/benchmark/receipts/temporal-peer-curriculum-v3-source-20261111.json"])
source=json.loads(src)
anchors={}
for group in source["groups"]:
    anchor=[e for e in group["arms"]["positive"]["truth_events"] if e["actor_id"]=="first" and e["direction"]==group["direction"]]
    assert len(anchor)==1
    for arm in group["arms"].values():
        anchors[arm["scene"]]=float(anchor[0]["timestamp_ms"])
assert len(anchors)==96

import numpy as np
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
def feature(t):
    x=t['features'][:,:6].numpy();times=t['timestamps_ms'].numpy()
    assert len(x)>0 and len(x)==len(times)
    q=np.linspace(times[0],times[-1],9)
    seq=np.stack([np.interp(q,times,x[:,i]) for i in range(6)],axis=1)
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

modes=("full","interior","pathlet_interior")
scenes={mode:[] for mode in modes}
for af,pf,sf in zip(files["absolute_mask"],files["pathlet"],files["state"],strict=True):
    a,b,s=[torch.load(f,map_location="cpu",weights_only=True) for f in (af,pf,sf)]
    assert a["scene"]==b["scene"]==s["scene"]
    spec=json.loads((p/"training/output/rendered-observation"/s["scene"]/"render-spec.json").read_text())
    dt=1000/float(spec["fps"])
    roles=("outside","inside") if b["direction"]=="entry" else ("inside","outside")
    by=defaultdict(set)
    for actor,share,role,mid in zip(b["actor_ids"],b["actor_shares"],b["roles"],b["midpoints_ms"],strict=True):
        if actor.startswith("__dustbin__") or float(share)<share_min:
            continue
        by[(roles[int(role)],actor)].update(round(float(mid)+offset*dt,3) for offset in (-1,0,1))
    for mode in modes:
        tracks=[]
        for t in s["tracks"]:
            supported=by[(t["role"],t["actor_id"])]
            keep=torch.tensor([mode=="full" or (abs(float(v)-anchors[s["scene"]])<=3300-dt and (mode=="interior" or any(abs(float(v)-w)<.1 for w in supported))) for v in t["timestamps_ms"]],dtype=torch.bool)
            tracks.append({**t,"features":t["features"][keep],"timestamps_ms":t["timestamps_ms"][keep]})
        scenes[mode].append({**s,"tracks":tracks})
assert [sum(len(t["features"]) for s in scenes[m] for t in s["tracks"]) for m in modes]==[20079,14793,13227]
results={}
for mode,ss in scenes.items():
    rows=[]
    for family in sorted({s["family"] for s in ss}):
        train=[t for s in ss if s["family"]!=family for t in s["tracks"] if len(t["features"])]
        x=torch.tensor(np.stack([feature(t) for t in train]),dtype=torch.float32)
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
            for s in ss:
                if s["family"]!=family:continue
                ts=[t for t in s["tracks"] if len(t["features"])]
                z=(torch.tensor(np.stack([feature(t) for t in ts]),dtype=torch.float32)-mean)/std
                pred=torch.stack([m(z) for m in models]).mean(0).argmax(1).tolist()
                counts=count(ts,pred)
                rows.append(dict(scene=s["scene"],family=family,arm=s["arm"],truth=s["truth_counts"],counts=counts,tracks=[dict(role=t["role"],actor=t["actor_id"],truth=t["label"],pred=pr) for t,pr in zip(ts,pred,strict=True)]))
    summary={"exact":sum(r["counts"]==r["truth"] for r in rows),"fp":sum(max(0,r["counts"][d]-r["truth"][d]) for r in rows for d in ("entry","exit")),"fn":sum(max(0,r["truth"][d]-r["counts"][d]) for r in rows for d in ("entry","exit"))}
    results[mode]={"summary":summary,"rows":rows}
    print(mode,summary,flush=True)
out={"scope":"consumed synthetic ideal-group geometry selection ablation, independent models per arm; truth peer anchors for diagnostic only","cache_digests":{k:binding[k+"_cache_digest"] for k in dirs},"source_sha256":hashlib.sha256(src).hexdigest(),"results":results}
d=root/"observation_selection_bound/output"
d.mkdir(parents=True,exist_ok=True)
(d/"v1.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
