"""Offline local event-token supervision and exclusive two-view readout.

Synthetic owner credit is used only for target construction. The token
representation consumes one local track/direction at most once per scene.
This is a consumed-cohort diagnostic, not a streaming counter.
"""
from collections import defaultdict
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pipeline.passage.experiment.transfer_feasibility.production_cohort import ProductionCohort
from pipeline.passage.experiment.transfer_feasibility.p065_rendered_control import score
from pipeline.passage.experiment.transfer_feasibility.track_endpoint_capacity import assign
from pipeline.passage.training.source_binding import sha256_file


DIRECTIONS=("entry","exit")
LAGS=(-8,-4,-1,0,1,4,8)


def row_feature(row):
    frame=np.asarray(row["frame_size"],dtype=np.float32)
    bbox=np.asarray(row["bbox"],dtype=np.float32)/np.tile(frame,2)
    pose=row.get("pose_keypoints")
    p=np.zeros((17,3),dtype=np.float32) if pose is None else np.asarray(pose,dtype=np.float32).copy()
    if p.shape!=(17,3):
        raise ValueError("invalid pose")
    p[:,:2]=p[:,:2]/frame*p[:,2:]
    a=row.get("association") or {}
    return np.r_[bbox,p.ravel(),row["detection_confidence"],
                 float(a.get("cost") or 0),float(a.get("cost") is not None),
                 float(a.get("margin") or 0),float(a.get("margin") is not None),
                 float(a.get("reciprocal") is True),1.].astype(np.float32)


def tokens(tape):
    groups=defaultdict(list)
    for i,r in enumerate(tape.observations):
        groups[r["slot_id"],r["local_track_id"]].append(i)
    out=[]
    for key,indices in sorted(groups.items()):
        indices.sort(key=lambda i:tape.observations[i]["frame_index"])
        rows=[tape.observations[i] for i in indices]
        role=rows[0]["camera_role"]
        if any(r["camera_role"]!=role for r in rows):
            raise ValueError("track changes camera role")
        by_tick={r["frame_index"]:row_feature(r) for r in rows}
        if len(by_tick)!=len(rows):
            raise ValueError("duplicate track tick")
        zero=np.zeros_like(next(iter(by_tick.values())))
        local=np.stack([np.concatenate([by_tick.get(r["frame_index"]+k,zero) for k in LAGS])
                        for r in rows])
        for direction in DIRECTIONS:
            arrival=(role=="inside")== (direction=="entry")
            features=np.column_stack([local,np.full(len(rows),role=="inside"),
                                      np.full(len(rows),arrival)]).astype(np.float32)
            out.append(dict(role=role,direction=direction,arrival=arrival,indices=indices,
                            times=np.array([r["timestamp_ms"] for r in rows],dtype=np.float32),
                            features=features))
    return out


def allocate(rows,credit,truth):
    """Maximum per-role/direction matching; one local token per event.

    The target is a marginal set of credited observations, not an arbitrary
    birth/loss or a single chosen peak. No target influences token features.
    """
    matched={role:set() for role in ("inside","outside")}
    targets={}
    for role in matched:
        for direction in DIRECTIONS:
            edges={}
            anchors={}
            for j,e in enumerate(truth):
                if e["direction"]!=direction:
                    continue
                edges[j]=[]
                for k,r in enumerate(rows):
                    if (r["role"],r["direction"])!=(role,direction):
                        continue
                    gaps=(r["times"]-e["timestamp_ms"])*(1 if r["arrival"] else -1)
                    credited=np.array([credit[i]==e["actor_id"] for i in r["indices"]])
                    good=credited&(gaps>=0)&(gaps<=3000)
                    anchor=np.flatnonzero(good&(gaps<=1500))
                    if good.sum()>=3 and len(anchor):
                        anchors[j,k]=anchor
                        edges[j].append(k)
                edges[j].sort(key=lambda k:float(np.min(abs(rows[k]["times"][anchors[j,k]]-e["timestamp_ms"]))))
            for j,k in assign(edges).items():
                targets[k]=(anchors[j,k],truth[j]["timestamp_ms"])
                matched[role].add(j)
    return targets, sorted(matched["inside"]&matched["outside"])


class TokenModel(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(dim,64),nn.GELU(),nn.Linear(64,64),nn.GELU(),nn.Linear(64,2))

    def forward(self,x):
        z=self.encoder(x)
        return z[...,0],1.5*torch.tanh(z[...,1])


def loss_fn(logit,offset,valid,anchor,target_offset,positive,weight):
    # Null logit is log(valid count), making null vs event probability
    # independent of sequence length at zero initialization.
    mask=logit.masked_fill(~valid,-1e9)
    null=valid.sum(-1).float().log()
    denom=torch.logaddexp(torch.logsumexp(mask,-1),null)
    selected=logit.masked_fill(~anchor,-1e9)
    numerator=torch.where(positive,torch.logsumexp(selected,-1),null)
    regression=(F.smooth_l1_loss(offset,target_offset,reduction="none")*anchor).sum(-1)/anchor.sum(-1).clamp_min(1)
    return ((denom-numerator+regression)*weight).mean()


def pack(rows,labels,device):
    n=len(rows); width=max(len(r["times"]) for r in rows)
    dim=rows[0]["features"].shape[1]
    x=np.zeros((n,width,dim),dtype=np.float32)
    valid=np.zeros((n,width),dtype=bool)
    anchor=valid.copy(); offsets=np.zeros((n,width),dtype=np.float32)
    for i,r in enumerate(rows):
        k=len(r["times"]);x[i,:k]=r["features"];valid[i,:k]=True
        if i in labels:
            ids,t=labels[i]
            anchor[i,ids]=True
            offsets[i,ids]=(t-r["times"][ids])/1000
    return tuple(torch.from_numpy(v).to(device) for v in (x,valid,anchor,offsets))


def fit(train,labels,test,seed,device):
    torch.manual_seed(seed)
    x,v,a,o=pack(train,labels,device)
    positive=a.any(-1)
    prevalence=positive.float().mean()
    if not 0<prevalence<1:
        raise ValueError("missing positive or null tokens")
    weight=torch.where(positive,.5/prevalence,.5/(1-prevalence))
    mean=x[v].mean(0); scale=x[v].std(0,unbiased=False).clamp_min(.05)
    model=TokenModel(x.shape[-1]).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    losses=[]
    for epoch in range(80):
        total=0.
        for idx in torch.randperm(len(train),device=device).split(64):
            logit,offset=model((x[idx]-mean)/scale)
            loss=loss_fn(logit,offset,v[idx],a[idx],o[idx],positive[idx],weight[idx])
            optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
            total+=loss.item()*len(idx)
        losses.append(total/len(train))
    z,m,_,_=pack(test,{},device)
    model.eval()
    with torch.no_grad():
        logit,offset=model((z-mean)/scale)
        logit=logit.masked_fill(~m,-1e9)
        prob=torch.sigmoid(torch.logsumexp(logit,-1)-m.sum(-1).float().log())
        peak=logit.argmax(-1)
        shifts=offset[torch.arange(len(test),device=device),peak]
        predictions=[dict(index=i,role=r["role"],direction=r["direction"],
                          confidence=float(p),timestamp_ms=float(r["times"][j]+s*1000))
                     for i,(r,p,j,s) in enumerate(zip(test,prob.cpu().tolist(),peak.cpu().tolist(),shifts.cpu().tolist(),strict=True))
                     if p>=.5]
    return predictions,losses,dict(model=model.state_dict(),mean=mean.cpu(),scale=scale.cpu())


def pair(tokens):
    """Maximum cardinality with closest-time edge preference.

    Token index is only a local capacity resource. Pairing uses direction,
    role and estimated event clock, never appearance or cross-camera IDs.
    """
    events=[]
    for d in DIRECTIONS:
        left=[r for r in tokens if r["direction"]==d and r["role"]=="inside"]
        right=[r for r in tokens if r["direction"]==d and r["role"]=="outside"]
        if not left or not right:
            continue
        edges={i:sorted([j for j,b in enumerate(right)
                         if abs(a["timestamp_ms"]-b["timestamp_ms"])<=1500],
                        key=lambda j:abs(a["timestamp_ms"]-right[j]["timestamp_ms"]))
               for i,a in enumerate(left)}
        for i,j in assign(edges).items():
            a,b=left[i],right[j]
            events.append(dict(direction=d,timestamp_ms=(a["timestamp_ms"]+b["timestamp_ms"])/2,
                               token_indices=[a["index"],b["index"]]))
    return sorted(events,key=lambda e:(e["timestamp_ms"],e["direction"]))


def run(freeze):
    start=time.perf_counter()
    f=json.loads(freeze.read_bytes())
    if sha256_file(Path(__file__))!=f["bindings"]["helper_sha256"]:
        raise ValueError("helper differs")
    for p,h in f["bindings"]["files"].items():
        if sha256_file(Path(p))!=h:
            raise ValueError("bound input differs: "+p)
    cohort=ProductionCohort(Path(f["manifest"]),f["manifest_sha256"])
    data={}
    cases=[]
    for scene in cohort.scenes:
        tape=scene.observations()
        rows=tokens(tape)
        audit=cohort.audit(scene)
        c=cohort.control(scene)
        targets,both=allocate(rows,audit["credits"],c["truth"])
        data[scene.key]=(rows,targets)
        cases.append(dict(key=list(scene.key),fold=scene.fold,truth=c["truth"],close=bool(c["close_witnesses"]),
                          oracle=both,token_count=len(rows),allocated=len(targets),control=c["scores"]))
    oracle=sum(len(c["oracle"]) for c in cases)
    close=sum(len(c["oracle"]) for c in cases if c["close"])
    if sum(len(c["truth"]) for c in cases if c["close"])!=40:
        raise ValueError("close scope differs")
    summary=dict(oracle_total=oracle,oracle_close=close,tokens=sum(c["token_count"] for c in cases),
                 allocated=sum(c["allocated"] for c in cases))
    print("oracle",summary,flush=True)
    decision="reject_token_allocation_capacity"
    fits=[]
    if oracle>=140 and close>=36:
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_num_threads(1)
        for fold in range(4):
            train,held=cohort.held_fold(fold)
            tr=[];labels={};te=[];ranges={}
            for s in train:
                rr,ll=data[s.key]
                labels.update({len(tr)+i:v for i,v in ll.items()});tr.extend(rr)
            for s in held:
                rr,_=data[s.key];ranges[s.key]=(len(te),len(te)+len(rr));te.extend(rr)
            pred,losses,weights=fit(tr,labels,te,271+fold,device)
            model_path=Path(f["output"])/f"fold-{fold}.pt"
            torch.save(weights,model_path)
            fits.append(dict(fold=fold,losses=losses,model_path=model_path.as_posix(),
                             model_sha256=sha256_file(model_path),device=str(device)))
            for c in cases:
                if c["fold"]!=fold:
                    continue
                lo,hi=ranges[tuple(c["key"])]
                selected=[r for r in pred if lo<=r["index"]<hi]
                events=pair(selected)
                # Offline event-set readout at last source tick, not causal
                # settlement or a claim about emission latency.
                payload=[dict(**e,emitted_at_ms=11000.,settlement="joint_scene",evidence_ids=[]) for e in events]
                c["events"]=events
                c["predicted_tokens"]=selected
                c["scores"]=score(dict(events=payload),c["truth"],"/".join(c["key"]))
            print("fold",fold,"loss",losses[0],losses[-1],
                  {k:sum(c["scores"]["canonical"][k] for c in cases if c["fold"]==fold) for k in ("tp","fp","fn")},flush=True)
        for arm in ("all","close","positive","retreat","counterflow","negative"):
            rows=[c for c in cases if arm=="all" or (arm=="close" and c["close"]) or c["key"][1]==arm]
            summary[arm]={mode:{k:sum(c["scores"][mode][k] for c in rows) for k in ("tp","fp","fn")}
                          for mode in ("canonical","midpoint500")}
        s=summary["all"]["canonical"]; cl=summary["close"]["canonical"]
        passed=s["tp"]>=130 and s["fp"]<=11 and cl["tp"]>=32 and summary["negative"]["canonical"]["fp"]==0
        decision="offline_event_token_pilot_pass" if passed else "reject_offline_event_token_pilot"
    result=dict(freeze_sha256=sha256_file(freeze),bindings=f["bindings"],summary=summary,cases=cases,
                fits=fits,decision=decision,seconds=time.perf_counter()-start)
    with Path(f["result_path"]).open("x",encoding="utf-8",newline="\n") as h:
        h.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--freeze",type=Path,required=True)
    run(p.parse_args().freeze)
