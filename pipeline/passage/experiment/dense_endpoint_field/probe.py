"""Track-free native frame endpoint mass with a held-family temporal control."""
from collections import Counter
import json
import math
from pathlib import Path

import cv2
import torch
from torch import nn
from torch.nn import functional as F

from pipeline.passage.benchmark.endpoint_fragment_inputs import read_bound_json, frozen_observations
from pipeline.passage.benchmark.dense_endpoint_inputs import frame_inputs, frame_targets, pad_camera
from pipeline.passage.training.source_binding import sha256_file

P=Path("pipeline/passage")
B=P/"benchmark/receipts"
OUT=P/"experiment/dense_endpoint_field/output"
FREEZE=B/"dense-endpoint-field-v1-freeze-20261125.json"
SEEDS=(17,29,43)
EPOCHS=120
BATCH=24


class SetField(nn.Module):
    def __init__(self,temporal):
        super().__init__()
        self.mask=nn.Sequential(nn.Linear(19,48),nn.GELU(),nn.Linear(48,48),nn.GELU())
        self.frame=nn.Conv1d(98,64,1)
        self.blocks=nn.ModuleList(nn.Conv1d(64,64,3 if temporal else 1,
            padding=d if temporal else 0,dilation=d if temporal else 1) for d in (1,2,4,8,16))
        self.head=nn.Conv1d(64,2,1)
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(self.head.bias,-4.6)

    def forward(self,x,valid,role):
        z=self.mask(x)*valid.unsqueeze(-1)
        empty=~valid.any(2)
        maximum=z.masked_fill(~valid.unsqueeze(-1),-1e4).amax(2)
        maximum=torch.where(empty.unsqueeze(-1),0.,maximum)
        pooled=torch.cat((z.sum(2),maximum,valid.sum(2,keepdim=True).float(),
            role[:,None,None].expand(-1,x.shape[1],1)),-1)
        h=F.gelu(self.frame(pooled.transpose(1,2)))
        for layer in self.blocks:
            h=h+F.gelu(layer(h))
        return F.softplus(self.head(h).transpose(1,2))*(~empty).unsqueeze(-1)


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
    names={"target":"dense-endpoint-target-bound-v1-result-20261125.json",
           "endpoint":"mask-endpoint-ownership-bound-v1-result-20261125.json",
           "observation":"broad-single-mask-state-bound-v1-result-20261125.json"}
    freeze=json.loads(FREEZE.read_text())
    receipts={}
    for k,name in names.items():
        path=B/name
        assert sha256_file(path)==freeze["bindings"][k+"_receipt_sha256"]
        receipts[k]=json.loads(path.read_text())
    d,e,o=(receipts[k] for k in ("target","endpoint","observation"))
    dense=read_bound_json(Path(d["result_path"]),d["result_sha256"])
    endpoint=read_bound_json(Path(e["result_path"]),e["result_sha256"])
    by={s["scene"]:s for s in endpoint["rows"]}
    cache={sha256_file(f):f for f in (P/"benchmark/output/mask-observations").glob("*.npz")}
    records=[]
    for s in dense["rows"]:
        name=s["scene"]
        prior=by[name]
        data,_=frozen_observations(cache[o["cache_sha256"][name]],o["cache_sha256"][name],
                                  Path(prior["partition_path"]),e["partition_sha256"][name])
        inputs=frame_inputs(data)
        targets=frame_targets(inputs,s)
        for role in ("inside","outside"):
            x,v,t=pad_camera(inputs,role)
            idx=[i for i,r in enumerate(inputs["roles"]) if r==role]
            y=targets[idx]
            assert (t.diff()==125).all() and len(t)==89
            assert not y[~v.any(1)].any()
            records.append(dict(scene=name,family=s["family"],truth=s["truth"],role=role,
                                x=x,valid=v,time=t,y=y))
    assert len(records)==192 and len({r["scene"] for r in records})==96
    assert sum(int(r["valid"].sum()) for r in records)==20781
    assert sum(int(r["y"].sum()) for r in records)==320
    width=max(r["x"].shape[1] for r in records)
    for r in records:
        gap=width-r["x"].shape[1]
        r["x"]=F.pad(r["x"],(0,0,0,gap))
        r["valid"]=F.pad(r["valid"],(0,gap))
    return records


def tensors(records,device):
    return (torch.stack([r["x"] for r in records]).to(device),
            torch.stack([r["valid"] for r in records]).to(device),
            torch.tensor([float(r["role"]=="outside") for r in records],device=device),
            torch.stack([r["y"] for r in records]).float().to(device))


def fit(train,test,temporal,directory,device):
    x,v,role,y=tensors(train,device)
    z,w,qr,_=tensors(test,device)
    observed=x[v]
    mean=observed.mean(0)
    std=observed.std(0).clamp_min(.01)
    x=(x-mean)/std
    z=(z-mean)/std
    predictions=[]
    weights=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        model=SetField(temporal).to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
        rng=torch.Generator().manual_seed(seed)
        for _ in range(EPOCHS):
            for batch in torch.randperm(len(x),generator=rng).split(BATCH):
                rate=model(x[batch],v[batch],role[batch])
                target=y[batch]
                poisson=(rate-target*rate.clamp_min(1e-8).log()).sum(1).mean()
                mass_loss=F.smooth_l1_loss(rate.sum(1),target.sum(1))
                loss=poisson+.5*mass_loss
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
                opt.step()
        with torch.no_grad():
            predictions.append(model.eval()(z,w,qr).cpu())
        weight_path=directory/f"seed-{seed}.pt"
        torch.save(dict(model={k:v.cpu() for k,v in model.state_dict().items()},
                        mean=mean.cpu(),std=std.cpu()),weight_path)
        weights.append(dict(path=weight_path.as_posix(),sha256=sha256_file(weight_path)))
        print(directory.name,seed,"fit complete",flush=True)
    return torch.stack(predictions).mean(0),weights


def score(test,prediction):
    scenes={}
    for r,rate in zip(test,prediction,strict=True):
        time=r["time"].tolist()
        ends=decode(rate.tolist(),time)
        target=[[float(t) for t,n in zip(time,r["y"][:,k],strict=True) for _ in range(int(n))]
                for k in (0,1)]
        s=scenes.setdefault(r["scene"],dict(scene=r["scene"],family=r["family"],truth=r["truth"],cameras={}))
        s["cameras"][r["role"]]=dict(times=time,rate=rate.tolist(),ends=ends,target=target)
    for s in scenes.values():
        a=s["cameras"]
        s["counts"]={d:match(a[src]["ends"][0],a[dst]["ends"][1])
                     for d,src,dst in (("entry","outside","inside"),("exit","inside","outside"))}
        assert {d:match(a[src]["target"][0],a[dst]["target"][1])
                for d,src,dst in (("entry","outside","inside"),("exit","inside","outside"))}==s["truth"]
    return list(scenes.values())


def summarize(rows):
    c=Counter()
    endpoints=[Counter(),Counter()]
    for r in rows:
        c["exact"]+=r["truth"]==r["counts"]
        for d in ("entry","exit"):
            c["fp"]+=max(0,r["counts"][d]-r["truth"][d])
            c["fn"]+=max(0,r["truth"][d]-r["counts"][d])
        for camera in r["cameras"].values():
            for k in (0,1):
                truth=camera["target"][k]
                pred=camera["ends"][k]
                tp=match(truth,pred,-500,500)
                endpoints[k].update(tp=tp,fp=len(pred)-tp,fn=len(truth)-tp)
    return dict(exact=c["exact"],fp=c["fp"],fn=c["fn"],
                endpoint_counts=[dict(e) for e in endpoints],
                endpoint_precision=[e["tp"]/max(1,e["tp"]+e["fp"]) for e in endpoints],
                endpoint_recall=[e["tp"]/max(1,e["tp"]+e["fn"]) for e in endpoints])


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
    for mode in ("frame","temporal"):
        rows=[]
        checkpoints=[]
        for family in families:
            train=[r for r in records if r["family"]!=family]
            test=[r for r in records if r["family"]==family]
            assert len(train)==144 and len(test)==48
            directory=OUT/mode/family
            directory.mkdir(parents=True,exist_ok=True)
            path=directory/"fold.json"
            if path.exists():
                fold=json.loads(path.read_text())
                assert fold["binding"]==binding and fold["mode"]==mode and fold["family"]==family
                assert all(sha256_file(Path(w["path"]))==w["sha256"] for w in fold["weights"])
            else:
                prediction,weights=fit(train,test,mode=="temporal",directory,device)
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
    result=dict(scope="96 consumed synthetic scenes, native camera-local frame sets, held families; directional count and endpoint timing diagnostics, not settled events",
                binding=binding,results=results)
    (OUT/"v1.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
