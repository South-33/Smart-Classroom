"""Joint camera physical event fields with paired spatial-mask ablation."""
from collections import Counter
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pipeline.passage.benchmark.endpoint_fragment_inputs import read_bound_json, frozen_observations
from pipeline.passage.benchmark.dense_endpoint_inputs import frame_inputs, pad_camera
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.benchmark.mask_observations import unpack

P=Path("pipeline/passage")
B=P/"benchmark/receipts"
OUT=P/"experiment/joint_physical_field/output"
FREEZE=B/"joint-physical-field-v1-freeze-20261125.json"
SEEDS=(17,29,43)
EPOCHS=120
BATCH=24


class JointField(nn.Module):
    def __init__(self,spatial):
        super().__init__()
        self.spatial=spatial
        self.mask=nn.Sequential(nn.Linear(19,48),nn.GELU(),nn.Linear(48,48),nn.GELU())
        self.grid=nn.Sequential(nn.Linear(2*12*16,48),nn.GELU(),nn.Linear(48,48),nn.GELU())
        self.frame=nn.Conv1d(2*(97+(48 if spatial else 0)),64,1)
        self.blocks=nn.ModuleList(nn.Conv1d(64,64,3,padding=d,dilation=d) for d in (1,2,4,8,16))
        self.head=nn.Conv1d(64,2,1)
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(self.head.bias,-4.6)

    def forward(self,x,valid,grid):
        # [batch, time, camera, mask, feature]; all masks retained.
        z=self.mask(x)*valid.unsqueeze(-1)
        empty=~valid.any(3)
        maximum=z.masked_fill(~valid.unsqueeze(-1),-1e4).amax(3)
        maximum=torch.where(empty.unsqueeze(-1),0.,maximum)
        pooled=torch.cat((z.sum(3),maximum,valid.sum(3,keepdim=True).float()),-1)
        if self.spatial:
            pooled=torch.cat((pooled,self.grid(grid)),dim=-1)
        h=F.gelu(self.frame(pooled.flatten(2).transpose(1,2)))
        for layer in self.blocks:
            h=h+F.gelu(layer(h))
        # No hard current-frame visibility gate: temporal observations can
        # carry evidence through an empty frame at physical crossing time.
        return F.softplus(self.head(h).transpose(1,2))


def grids(data,role):
    """Mean area occupancy and summed instance occupancy, per native frame."""
    output=[]
    for i,frame in enumerate(data["rows"]):
        if frame["role"]!=role:continue
        masks=[cv2.resize(unpack(data["masks"][j],tuple(data["shape"])).astype(np.float32),
                          (16,12),interpolation=cv2.INTER_AREA)
               for j in range(data["offsets"][i],data["offsets"][i+1])]
        if masks:
            # Per-cell maximum of instance fractions, not exact pixel union.
            m=np.stack(masks)
            output.append(np.stack((m.max(0),m.sum(0))).reshape(-1))
        else:output.append(np.zeros(384,np.float32))
    return torch.tensor(np.stack(output),dtype=torch.float32)


def decode(rate,times):
    """Round cumulative mass; preserve integer multiplicity, including co-timed units."""
    total=[0.,0.]
    previous=[0,0]
    ends=[[],[]]
    for values,time in zip(rate,times,strict=True):
        for k in (0,1):
            v=float(values[k])
            if not math.isfinite(v) or v<0:
                raise ValueError("invalid endpoint mass")
            total[k]+=v
            n=math.floor(total[k]+.5)
            ends[k].extend([float(time)]*(n-previous[k]))
            previous[k]=n
    assert [len(v) for v in ends]==[math.floor(v+.5) for v in total]
    return ends


def match(src,dst,low=-300,high=3000):
    owner={}
    def assign(i,seen):
        for j in sorted(range(len(dst)),key=lambda j:(abs(dst[j]-src[i]),dst[j])):
            if j in seen or not low<=dst[j]-src[i]<=high:continue
            seen.add(j)
            if j not in owner or assign(owner[j],seen):
                owner[j]=i
                return True
        return False
    for i in range(len(src)):assign(i,set())
    return len(owner)


def load():
    names={"target":"joint-physical-target-bound-v1-result-20261125.json",
           "endpoint":"mask-endpoint-ownership-bound-v1-result-20261125.json",
           "observation":"broad-single-mask-state-bound-v1-result-20261125.json"}
    freeze=json.loads(FREEZE.read_text())
    receipts={}
    for k,name in names.items():
        path=B/name
        assert sha256_file(path)==freeze["bindings"][k+"_receipt_sha256"]
        receipts[k]=json.loads(path.read_text())
    d,e,o=(receipts[k] for k in ("target","endpoint","observation"))
    physical=read_bound_json(Path(d["result_path"]),d["result_sha256"])
    endpoint=read_bound_json(Path(e["result_path"]),e["result_sha256"])
    by={s["scene"]:s for s in endpoint["rows"]}
    cache={sha256_file(f):f for f in (P/"benchmark/output/mask-observations").glob("*.npz")}
    records=[]
    for s in physical["rows"]:
        name=s["scene"]
        prior=by[name]
        data,_=frozen_observations(cache[o["cache_sha256"][name]],o["cache_sha256"][name],
                                  Path(prior["partition_path"]),e["partition_sha256"][name])
        inputs=frame_inputs(data)
        cameras=[]
        for role in ("inside","outside"):
            x,v,t=pad_camera(inputs,role)
            assert t.tolist()==s["times_ms"] and (t.diff()==125).all()
            cameras.append((x,v,grids(data,role)))
        records.append(dict(scene=name,family=s["family"],truth=s["truth"],
                            events=s["events"],time=t,y=torch.tensor(s["targets"]),
                            cameras=cameras))
    assert len(records)==96 and len({r["scene"] for r in records})==96
    assert sum(int(c[1].sum()) for r in records for c in r["cameras"])==20781
    assert sum(int(r["y"].sum()) for r in records)==160
    width=max(c[0].shape[1] for r in records for c in r["cameras"])
    for r in records:
        r["x"]=torch.stack([F.pad(c[0],(0,0,0,width-c[0].shape[1])) for c in r["cameras"]],dim=1)
        r["valid"]=torch.stack([F.pad(c[1],(0,width-c[1].shape[1])) for c in r["cameras"]],dim=1)
        r["grid"]=torch.stack([c[2] for c in r.pop("cameras")],dim=1)
        assert r["x"].shape[:2]==(89,2)
    return records


def tensors(records,device):
    return (torch.stack([r["x"] for r in records]).to(device),
            torch.stack([r["valid"] for r in records]).to(device),
            torch.stack([r["grid"] for r in records]).to(device),
            torch.stack([r["y"] for r in records]).float().to(device))


def fit(train,test,spatial,directory,device):
    x,v,grid,y=tensors(train,device)
    z,w,qgrid,_=tensors(test,device)
    observed=x[v]
    mean=observed.mean(0)
    std=observed.std(0).clamp_min(.01)
    x=(x-mean)/std
    z=(z-mean)/std
    predictions=[]
    weights=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        model=JointField(spatial).to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
        rng=torch.Generator().manual_seed(seed)
        for _ in range(EPOCHS):
            for batch in torch.randperm(len(x),generator=rng).split(BATCH):
                rate=model(x[batch],v[batch],grid[batch])
                target=y[batch]
                poisson=(rate-target*rate.clamp_min(1e-8).log()).sum(1).mean()
                mass_loss=F.smooth_l1_loss(rate.sum(1),target.sum(1))
                loss=poisson+.5*mass_loss
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
                opt.step()
        with torch.no_grad():
            predictions.append(model.eval()(z,w,qgrid).cpu())
        weight_path=directory/f"seed-{seed}.pt"
        torch.save(dict(model={k:v.cpu() for k,v in model.state_dict().items()},
                        mean=mean.cpu(),std=std.cpu()),weight_path)
        weights.append(dict(path=weight_path.as_posix(),sha256=sha256_file(weight_path)))
        print(directory.name,seed,"fit complete",flush=True)
    return torch.stack(predictions).mean(0),weights


def score(test,prediction):
    rows=[]
    for r,rate in zip(test,prediction,strict=True):
        times=r["time"].tolist()
        ends=decode(rate.tolist(),times)
        target=[[float(e["truth_ms"]) for e in r["events"] if e["direction"]==d]
                for d in ("entry","exit")]
        counts=dict(zip(("entry","exit"),map(len,ends)))
        assert dict(zip(("entry","exit"),map(len,target)))==r["truth"]
        rows.append(dict(scene=r["scene"],family=r["family"],truth=r["truth"],counts=counts,
                         times=times,rate=rate.tolist(),ends=ends,target=target))
    return rows


def summarize(rows):
    c=Counter()
    event=Counter()
    for r in rows:
        c["exact"]+=r["truth"]==r["counts"]
        for k,d in enumerate(("entry","exit")):
            c["fp"]+=max(0,r["counts"][d]-r["truth"][d])
            c["fn"]+=max(0,r["truth"][d]-r["counts"][d])
            tp=match(r["target"][k],r["ends"][k],-500,500)
            event.update(tp=tp,fp=len(r["ends"][k])-tp,fn=len(r["target"][k])-tp)
    return dict(exact=c["exact"],fp=c["fp"],fn=c["fn"],event_counts=dict(event),
                event_precision=event["tp"]/max(1,event["tp"]+event["fp"]),
                event_recall=event["tp"]/max(1,event["tp"]+event["fn"]))


def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    records=load()
    families=sorted({r["family"] for r in records})
    binding=dict(freeze_sha256=sha256_file(FREEZE),helper_sha256=sha256_file(Path(__file__)),
                 torch=str(torch.__version__),device=str(device))
    results={}
    for mode in ("compact","spatial"):
        rows=[]
        checkpoints=[]
        for family in families:
            train=[r for r in records if r["family"]!=family]
            test=[r for r in records if r["family"]==family]
            assert len(train)==72 and len(test)==24
            directory=OUT/mode/family
            directory.mkdir(parents=True,exist_ok=True)
            path=directory/"fold.json"
            if path.exists():
                fold=json.loads(path.read_text())
                assert fold["binding"]==binding and fold["mode"]==mode and fold["family"]==family
                assert all(sha256_file(Path(w["path"]))==w["sha256"] for w in fold["weights"])
            else:
                prediction,weights=fit(train,test,mode=="spatial",directory,device)
                fold=dict(binding=binding,mode=mode,family=family,weights=weights,rows=score(test,prediction))
                tmp=path.with_suffix(".tmp")
                tmp.write_text(json.dumps(fold,indent=2)+"\n",encoding="utf-8")
                tmp.replace(path)
            assert len(fold["rows"])==24
            rows.extend(fold["rows"])
            checkpoints.append(dict(path=path.as_posix(),sha256=sha256_file(path)))
            print(mode,family,summarize(fold["rows"]),flush=True)
        results[mode]=dict(overall=summarize(rows),by_family={f:summarize([r for r in rows if r["family"]==f]) for f in families},
                           by_arm={a:summarize([r for r in rows if r["scene"].endswith("/"+a)]) for a in ("positive","retreat","counterflow")},
                           checkpoints=checkpoints)
        print(mode,results[mode]["overall"],flush=True)
    result=dict(scope="96 consumed synthetic scenes, joint physical event supervision, held camera families; directional counts and physical timestamp matches, not deployed settlement",
                binding=binding,results=results)
    (OUT/"v1.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
