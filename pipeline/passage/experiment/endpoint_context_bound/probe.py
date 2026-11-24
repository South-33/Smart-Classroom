"""Paired temporal-context information test on frozen pure fragments."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pipeline.passage.benchmark.endpoint_fragment_inputs import read_bound_json, frozen_observations, pure_fragment_inputs
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.benchmark.mask_state_rows import observation_rows

P=Path("pipeline/passage")
B=P/"benchmark/receipts"
OUT=P/"experiment/endpoint_context_bound/output/v1.json"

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



def summarize(rows):
    c=Counter()
    confusion=np.zeros((3,3),dtype=int)
    for row in rows:
        c["exact"]+=row["counts"]==row["truth"]
        for d in ("entry","exit"):
            c["fp"]+=max(0,row["counts"][d]-row["truth"][d])
            c["fn"]+=max(0,row["truth"][d]-row["counts"][d])
        for t in row["tracks"]:
            confusion[t["target"],t["pred"]]+=1
    return dict(exact=c["exact"],fp=c["fp"],fn=c["fn"],confusion=confusion.tolist(),
                endpoint_precision=[float(confusion[k,k]/max(1,confusion[:,k].sum())) for k in (1,2)],
                endpoint_recall=[float(confusion[k,k]/max(1,confusion[k,:].sum())) for k in (1,2)])

def context(rows, group, credits=None):
    """Same-camera context in six 500 ms bins at each end.

    Nearest spatial observation to the boundary mask, then nearest time.
    The oracle variant restricts candidates to the credited actor; no actor
    identifier is returned. Both variants share all other computations.
    """
    role=rows[group[0]]["role"]
    actor=None
    if credits is not None:
        a,share=credits[group[0]]
        actor=a if share>=.5 else None
    out=[]
    for side,i in ((-1,group[0]),(1,group[-1])):
        anchor=rows[i]
        af=anchor["features"].numpy()
        at=anchor["timestamp_ms"]
        bins=[[] for _ in range(6)]
        for row in rows:
            if row["role"]!=role:continue
            dt=side*(row["timestamp_ms"]-at)
            if not 0<dt<=3000:continue
            if credits is not None:
                a,share=credits[row["index"]]
                if actor is None or a!=actor or share<.5:continue
            k=min(5,int(np.ceil(dt/500))-1)
            x=row["features"].numpy()
            distance=float(np.linalg.norm(x[:2]-af[:2]))/max(.01,float(x[3]),float(af[3]))
            bins[k].append((distance,dt,row["index"],x))
        for candidates in bins:
            if not candidates:
                out.extend([0.]*21)
            else:
                distance,dt,_,x=min(candidates,key=lambda c:c[:3])
                out.extend([1.,dt/3000.,distance,*x.tolist()])
    return np.asarray(out,dtype=np.float32)


def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    ref=B/"mask-endpoint-ownership-bound-v1-result-20261125.json"
    broad=B/"broad-single-mask-state-bound-v1-result-20261125.json"
    q=json.loads((B/"endpoint-fragment-input-workflow-result-20261125.json").read_text())
    assert sha256_file(ref)==q["bindings"]["endpoint_receipt_sha256"]
    assert sha256_file(broad)==q["bindings"]["observation_receipt_sha256"]
    receipt=json.loads(ref.read_text())
    prior=json.loads(broad.read_text())
    evidence=read_bound_json(Path(receipt["result_path"]),receipt["result_sha256"])
    cache={sha256_file(f):f for f in (P/"benchmark/output/mask-observations").glob("*.npz")}
    scenes=[]
    for scene in evidence["rows"]:
        name=scene["scene"]
        h=prior["cache_sha256"][name]
        ph=receipt["partition_sha256"][name]
        assert ph==scene["partition_sha256"]
        data,groups=frozen_observations(cache[h],h,Path(scene["partition_path"]),ph)
        tracks,y=pure_fragment_inputs(data,groups,scene)
        mask_rows=observation_rows(data)
        local=np.stack([feature(t,True) for t in tracks])
        pure=scene["arms"]["oracle_split"]["groups"]
        anonymous=np.stack([context(mask_rows,g) for g in pure])
        oracle=np.stack([context(mask_rows,g,scene["credits"]) for g in pure])
        features=dict(local=local,anonymous=np.concatenate([local,anonymous],axis=1),
                      oracle=np.concatenate([local,oracle],axis=1))
        assert count(tracks,y)==scene["truth"]
        scenes.append(dict(scene=name,family=scene["family"],truth=scene["truth"],tracks=tracks,y=y,
                           old=scene["arms"]["oracle_split"]["pred"],features=features))
    assert len(scenes)==96 and len({s["scene"] for s in scenes})==96
    assert Counter(y for s in scenes for y in s["y"])=={0:1863,1:160,2:160}
    families=sorted({s["family"] for s in scenes})
    assert len(families)==4
    results={}
    for name in ("local","anonymous","oracle"):
        rows=[]
        for family in families:
            train=[s for s in scenes if s["family"]!=family]
            test=[s for s in scenes if s["family"]==family]
            assert len(train)==72 and len(test)==24
            x=torch.tensor(np.concatenate([s["features"][name] for s in train]),dtype=torch.float32)
            y=torch.tensor([v for s in train for v in s["y"]],dtype=torch.long)
            mean=x.mean(0);std=x.std(0).clamp(min=.01);x=(x-mean)/std
            weights=(y.numel()/(3*torch.bincount(y,minlength=3).float())).sqrt()
            models=[]
            for seed in (17,29,43):
                torch.manual_seed(seed)
                m=nn.Sequential(nn.Linear(x.shape[1],64),nn.GELU(),nn.Linear(64,3))
                opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.01)
                for _ in range(100):
                    opt.zero_grad()
                    loss=F.cross_entropy(m(x),y,weight=weights)
                    loss.backward()
                    opt.step()
                models.append(m.eval())
            with torch.no_grad():
                for s in test:
                    z=(torch.tensor(s["features"][name],dtype=torch.float32)-mean)/std
                    logits=torch.stack([m(z) for m in models]).mean(0)
                    pred=logits.argmax(1).tolist()
                    rows.append(dict(scene=s["scene"],family=family,truth=s["truth"],counts=count(s["tracks"],pred),
                        tracks=[dict(role=t["role"],target=y,pred=p,old_pred=o,observations=len(t["features"]),
                                     first_ms=float(t["timestamps_ms"][0]),last_ms=float(t["timestamps_ms"][-1]),logits=l)
                                for t,y,p,o,l in zip(s["tracks"],s["y"],pred,s["old"],logits.tolist(),strict=True)]))
            print(name,family,summarize([r for r in rows if r["family"]==family]),flush=True)
        overall=summarize(rows)
        by_family={f:summarize([r for r in rows if r["family"]==f]) for f in families}
        by_arm={a:summarize([r for r in rows if r["scene"].endswith("/"+a)]) for a in ("positive","retreat","counterflow")}
        results[name]=dict(overall=overall,by_family=by_family,by_arm=by_arm,rows=rows)
        if name=="local":
            old_ref=json.loads((B/"endpoint-local-state-bound-v1-result-20261125.json").read_text())
            old=read_bound_json(Path(old_ref["result_path"]),old_ref["result_sha256"])["results"]["shape"]
            assert overall==old["overall"]
            for a,b in zip(rows,old["rows"],strict=True):
                assert a["scene"]==b["scene"] and a["counts"]==b["counts"]
                assert [t["pred"] for t in a["tracks"]]==[t["pred"] for t in b["tracks"]]
        print(name,overall,flush=True)
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(dict(scope="Consumed synthetic pure split fragments; same local classifier with anonymous or oracle same-actor context; held camera families; directional counts only",endpoint_receipt_sha256=sha256_file(ref),observation_receipt_sha256=sha256_file(broad),results=results),indent=2)+"\n",encoding="utf-8")

if __name__=="__main__":
    main()
