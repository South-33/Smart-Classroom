"""Diagnostic of production camera-local track endpoint multiplicity."""
from collections import Counter, defaultdict
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.benchmark.mask_observations import source_rows
from pipeline.passage.benchmark.settlement_trace import read_tape
from pipeline.passage.experiment.transfer_feasibility.p065_rendered_control import iou
from pipeline.passage.training.source_binding import sha256_file


def assign(edges):
    """Maximum matching; one local endpoint cannot witness two events."""
    owners={}
    def augment(event,seen):
        for endpoint in edges[event]:
            if endpoint in seen:
                continue
            seen.add(endpoint)
            if endpoint not in owners or augment(owners[endpoint],seen):
                owners[endpoint]=event
                return True
        return False
    for event in sorted(edges,key=lambda e:(len(edges[e]),e)):
        augment(event,set())
    return {event:endpoint for endpoint,event in owners.items()}


def features(rows,kind):
    """Endpoint-aligned normalized box history; no identity or truth."""
    seq=rows if kind=="birth" else rows[::-1]
    t=np.asarray([abs(r["timestamp_ms"]-seq[0]["timestamp_ms"]) for r in seq])
    b=np.array([np.array(r["bbox"])/np.tile(r["frame_size"],2) for r in seq])
    x=[]
    for ms in (0,250,500,750,1000):
        i=int(np.argmin(abs(t-ms)))
        x.extend(b[i])
        x.append(float(t[i]>=ms-125 and abs(t[i]-ms)<=125))
    x.extend([min(t[-1]/3000,1),min(len(rows)/24,1)])
    return x


def endpoints(tape,credit,truth):
    groups=defaultdict(list)
    for i,row in enumerate(tape.observations):
        groups[row["slot_id"],row["local_track_id"]].append((row,credit[i]))
    last=max(s.timestamp_ms for s in tape.camera_samples)
    first=min(s.timestamp_ms for s in tape.camera_samples)
    rows=[]
    for key,group in sorted(groups.items()):
        group.sort(key=lambda x:x[0]["timestamp_ms"])
        obs=[r for r,_ in group]
        roles={r["camera_role"] for r in obs}
        if len(roles)!=1 or len({r["timestamp_ms"] for r in obs})!=len(obs):
            raise ValueError("ambiguous local track clock")
        role,=roles
        counts=Counter(a for _,a in group if a is not None)
        actor,n=counts.most_common(1)[0] if counts else (None,0)
        purity=n/sum(counts.values()) if n else 0.
        for kind,index in (("birth",0),("loss",-1)):
            t=obs[index]["timestamp_ms"]
            if (kind=="birth" and (t==first or key in tape.censored_births)) or (kind=="loss" and t==last):
                continue
            direction="entry" if (role=="inside")== (kind=="birth") else "exit"
            matches=[]
            for j,e in enumerate(truth):
                if e["direction"]!=direction or e["actor_id"]!=actor or purity<.8 or abs(t-e["timestamp_ms"])>3000:
                    continue
                sign=1 if kind=="birth" else -1
                nearby=sum(a==actor and 0<=sign*(r["timestamp_ms"]-e["timestamp_ms"])<=3000
                           for r,a in group)
                if nearby>=3:
                    matches.append(j)
            rows.append(dict(role=role,kind=kind,timestamp_ms=t,direction=direction,
                             track=list(key),purity=purity,credited=n,matches=matches,
                             features=features(obs,kind)))
    witnesses={}
    for role in ("inside","outside"):
        edge={j:sorted([i for i,r in enumerate(rows) if r["role"]==role and j in r["matches"]],
                      key=lambda i:abs(rows[i]["timestamp_ms"]-truth[j]["timestamp_ms"]))
              for j in range(len(truth))}
        witnesses[role]=assign(edge)
    for i,row in enumerate(rows):
        row["target"]=int(i in witnesses[row["role"]].values())
    both=set(witnesses["inside"])&set(witnesses["outside"])
    return rows,sorted(both)


def credit_rows(folder,manifest,tape):
    boxes=defaultdict(dict)
    for m in manifest["actor_masks"]:
        img=cv2.imread(str(folder/m["path"]),cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError("missing mask")
        y,x=np.nonzero(img)
        if len(x):
            boxes[m["role"],m["source_frame"]][m["actor_id"]]=(x.min(),y.min(),x.max()+1,y.max()+1)
    out=[]
    for r in tape.observations:
        candidates=sorted(((iou(r["bbox"],b),a) for a,b in boxes[r["camera_role"],r["frame_index"]].items()),reverse=True)
        out.append(candidates[0][1] if candidates and candidates[0][0]>=.5 and
                   (len(candidates)==1 or candidates[0][0]>candidates[1][0]) else None)
    return out


def ridge(train,test):
    x=np.array([r["features"] for r in train])
    y=np.array([r["target"] for r in train])
    z=np.array([r["features"] for r in test])
    if not test:
        return []
    if len(set(y))!=2:
        return [False]*len(test)
    mean=x.mean(0); scale=np.maximum(x.std(0),.05)
    x=np.column_stack([np.ones(len(x)),(x-mean)/scale])
    z=np.column_stack([np.ones(len(z)),(z-mean)/scale])
    w=np.where(y==1,.5/y.mean(),.5/(1-y.mean()))
    reg=np.eye(x.shape[1]); reg[0,0]=0
    coef=np.linalg.solve(x.T@(w[:,None]*x)+reg,x.T@(w*y))
    return (z@coef>=.5).tolist()


def held_family(cases):
    for c in cases:
        train=[r for x in cases if x["key"][0]!=c["key"][0] for r in x["endpoints"]]
        pred=[]
        for role in ("inside","outside"):
            for kind in ("birth","loss"):
                selected=[r for r in c["endpoints"] if (r["role"],r["kind"])==(role,kind)]
                labels=ridge([r for r in train if (r["role"],r["kind"])==(role,kind)],selected)
                pred.extend(r for r,p in zip(selected,labels,strict=True) if p)
        counts={}
        for d in ("entry","exit"):
            a=[r for r in pred if r["direction"]==d and r["role"]=="inside"]
            b=[r for r in pred if r["direction"]==d and r["role"]=="outside"]
            # Optimistic count only: no cross-camera association or timing fit.
            counts[d]=min(len(a),len(b))
        truth=Counter(e["direction"] for e in c["truth"])
        tp=sum(min(counts[d],truth[d]) for d in counts)
        c["held_family"]=dict(counts=counts,tp=tp,fp=sum(counts.values())-tp,fn=len(c["truth"])-tp)


def run(freeze):
    f=json.loads(freeze.read_bytes())
    if sha256_file(Path(__file__))!=f["bindings"]["helper_sha256"]:
        raise ValueError("helper differs")
    for path,h in f["bindings"]["files"].items():
        if sha256_file(Path(path))!=h:
            raise ValueError("binding differs: "+path)
    plan={(r["group"],r["arm"]):r for r in json.loads(Path(f["plan"]).read_bytes())["rows"]}
    acq={(r["group"],r["arm"]):r for r in json.loads(Path(f["acquisition"]).read_bytes())["rows"]}
    prior=json.loads(Path(f["control"]).read_bytes())
    cases=[]
    for c in prior["cases"]:
        key=tuple(c["binding"]["key"])
        row=plan[key]
        if row["events"]!=c["truth"] or sha256_file(Path(row["spec_path"]))!=row["spec_sha256"]:
            raise ValueError("truth or spec differs")
        folder=Path(json.loads(Path(row["spec_path"]).read_bytes())["output_dir"])
        source_rows(folder,acq[key]["source"]["source_sha256"])
        manifest=json.loads((folder/"render-manifest.json").read_bytes())
        tape=read_tape(Path(c["tape_path"]),c["tape_sha256"])
        rows,both=endpoints(tape,credit_rows(folder,manifest,tape),c["truth"])
        cases.append(dict(key=list(key),truth=c["truth"],close=bool(c["close_witnesses"]),
                          endpoints=rows,both=both))
        print("/".join(key),len(both),len(c["truth"]),flush=True)
    if len(cases)!=26 or sum(len(c["truth"]) for c in cases)!=40 or sum(c["close"] for c in cases)!=6:
        raise ValueError("scope differs")
    total=sum(len(c["both"]) for c in cases)
    close=sum(len(c["both"]) for c in cases if c["close"])
    summary=dict(oracle_total=total,oracle_close=close,oracle_passed=total>=36 and close>=10)
    if summary["oracle_passed"]:
        held_family(cases)
        for scope in ("all","close","positive","retreat","counterflow","negative"):
            selected=[c for c in cases if scope=="all" or (scope=="close" and c["close"]) or c["key"][1]==scope]
            summary[scope]={k:sum(c["held_family"][k] for c in selected) for k in ("tp","fp","fn")}
    result=dict(freeze_sha256=sha256_file(freeze),bindings=f["bindings"],summary=summary,cases=cases,
                decision="endpoint_diagnostic_complete" if summary["oracle_passed"] else "reject_local_endpoint_capacity")
    with Path(f["result_path"]).open("x",encoding="utf-8",newline="\n") as h:
        h.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--freeze",type=Path,required=True)
    run(p.parse_args().freeze)
