"""Held-family local continuation diagnostic; uncertain links are alternatives.

Only the synthetic supervision/evaluation sees actor credit. No runtime change.
"""
from collections import defaultdict
from dataclasses import replace
import argparse
import json
from pathlib import Path

import numpy as np

from pipeline.passage.benchmark.track_audit_snapshot import read_snapshot
from pipeline.passage.experiment.transfer_feasibility.track_endpoint_capacity import endpoints,ridge
from pipeline.passage.experiment.transfer_feasibility.track_split_capacity import split
from pipeline.passage.training.source_binding import sha256_file


def box(row):
    b=np.asarray(row["bbox"],dtype=float)/np.tile(row["frame_size"],2)
    return np.r_[(b[:2]+b[2:])/2,b[2:]-b[:2]]


def pose(row):
    p=row.get("pose_keypoints")
    if p is None:
        return np.zeros((17,3))
    p=np.asarray(p,dtype=float)
    if p.shape!=(17,3):
        raise ValueError("unexpected pose shape")
    p=p.copy()
    p[:,:2]/=row["frame_size"]
    return p


def motion_features(before,after):
    """Camera-local position/pose motion, including evidence availability.

    No appearance, body identity embedding, absolute track ID or actor label.
    """
    a,b=before[-1],after[0]
    delta=(b["timestamp_ms"]-a["timestamp_ms"])/1000
    if delta<=0:
        raise ValueError("non-increasing link clock")
    ba,bb=box(a),box(b)
    result=list(bb-ba)+list(abs(bb-ba)/max(delta,.125))
    for seq in (before,after):
        t=(seq[-1]["timestamp_ms"]-seq[0]["timestamp_ms"])/1000
        v=(box(seq[-1])-box(seq[0]))/max(t,.125)
        result.extend([*v,t])
    # Opposing limb/torso motion and image-space pose displacement. Confidence
    # gating means missing joints do not imply a jump.
    for r,s in ((before[0],a),(a,b),(b,after[-1])):
        p,q=pose(r),pose(s)
        dt=max((s["timestamp_ms"]-r["timestamp_ms"])/1000,.125)
        for joints in ((0,5,6),(5,6,11,12),(13,14,15,16)):
            p1,q1=p[list(joints)],q[list(joints)]
            valid=(p1[:,2]>=.5)&(q1[:,2]>=.5)
            d=(q1[valid,:2]-p1[valid,:2])/dt
            result.extend([*d.mean(0),np.linalg.norm(d,axis=1).mean(),valid.mean()]
                          if valid.any() else [0.,0.,0.,0.])
    return result


def candidates(tape):
    groups=defaultdict(list)
    for i,r in enumerate(tape.observations):
        groups[r["slot_id"],r["local_track_id"]].append(i)
    out=[]
    for key,indices in sorted(groups.items()):
        indices.sort(key=lambda i:tape.observations[i]["frame_index"])
        for j,i in enumerate(indices[1:],1):
            prior=indices[j-1]
            a,b=tape.observations[prior],tape.observations[i]
            gap=b["frame_index"]-a["frame_index"]
            if gap<=0:
                raise ValueError("non-increasing local frame")
            assoc=b.get("association") or {}
            cost,margin=assoc.get("cost"),assoc.get("margin")
            rec=assoc.get("reciprocal")
            if not (gap>=3 or rec is False or (margin is not None and margin<=.01)):
                continue
            # Fixed 500ms context on each side, no event timing input.
            before=[tape.observations[k] for k in indices[:j]
                    if a["timestamp_ms"]-tape.observations[k]["timestamp_ms"]<=500]
            after=[tape.observations[k] for k in indices[j:]
                   if tape.observations[k]["timestamp_ms"]-b["timestamp_ms"]<=500]
            base=[min(gap,24)/24,float(cost or 0),float(cost is not None),
                  float(margin or 0),float(margin is not None),float(rec is False),
                  float(rec is not None),float(b["camera_role"]=="inside")]
            out.append(dict(index=i,previous=prior,key=list(key),tick=b["frame_index"],
                            base=base,motion=base+motion_features(before,after)))
    return out


def rekey(tape, selected):
    groups=defaultdict(list)
    for i,r in enumerate(tape.observations):
        groups[r["slot_id"],r["local_track_id"]].append(i)
    new=list(tape.observations)
    censored=set()
    ids=defaultdict(int)
    for key,indices in sorted(groups.items()):
        indices.sort(key=lambda i:new[i]["frame_index"])
        for j,i in enumerate(indices):
            if j==0 or i in selected:
                ids[key[0]]+=1
                if j==0 and key in tape.censored_births:
                    censored.add((key[0],ids[key[0]]))
            new[i]=dict(new[i],local_track_id=ids[key[0]])
    return replace(tape,observations=tuple(new),boundaries=(),censored_births=frozenset(censored))


def evaluate(tape,credit,truth,selected,before):
    rows,both=endpoints(rekey(tape,selected),credit,truth)
    return dict(both=both,recovered=sorted(set(both)-set(before)),lost=sorted(set(before)-set(both)),
                unassigned=sum(not r["target"] for r in rows),endpoints=len(rows),
                negative_endpoints=len(rows) if not truth else 0,splits=len(selected))


def run(freeze):
    f=json.loads(freeze.read_bytes())
    if sha256_file(Path(__file__))!=f["bindings"]["helper_sha256"]:
        raise ValueError("helper differs")
    for p,h in f["bindings"]["files"].items():
        if sha256_file(Path(p))!=h:
            raise ValueError("input binding differs: "+p)
    def load(k):return json.loads(Path(f[k]).read_bytes())
    workflow=load("workflow")
    control={tuple(c["binding"]["key"]):c for c in load("control")["cases"]}
    prior={tuple(c["key"]):c for c in load("prior")["cases"]}
    cases=[]
    evidence={}
    for row in workflow["rows"]:
        key=tuple(row["key"])
        tape,data=read_snapshot(Path(row["snapshot_path"]),Path(row["tape_path"]),
                                  expected_sha256=row["snapshot_sha256"],binding=row["binding"])
        c=control[key]
        if row["tape_path"]!=c["tape_path"] or row["binding"]["tape_sha256"]!=c["tape_sha256"]:
            raise ValueError("control tape differs")
        credit=data["credits"]
        truth=c["truth"]
        before=prior[key]["baseline"]["both"]
        rows=candidates(tape)
        # Test all candidate boundaries against prior unconditional arm.
        raw,_=split(tape,credit,"ambiguous")
        all_selected={r["index"] for r in rows}
        if rekey(tape,all_selected)!=raw:
            raise ValueError("uncertainty split parity differs")
        for r in rows:
            a,b=credit[r["previous"]],credit[r["index"]]
            r["target"]=None if a is None or b is None else int(a!=b)
        cases.append(dict(key=list(key),truth=truth,close=bool(c["close_witnesses"]),
                          before=before,candidates=rows))
        evidence[key]=(tape,credit)
    if len(cases)!=26 or not set(evidence)==set(control)==set(prior):
        raise ValueError("scope differs")
    positive_families={c["key"][0] for c in cases if any(r["target"]==1 for r in c["candidates"])}
    known=[r for c in cases for r in c["candidates"] if r["target"] is not None]
    summary=dict(scenes=len(cases),candidate_links=sum(len(c["candidates"]) for c in cases),
                 labeled_links=len(known),switch_links=sum(r["target"] for r in known),
                 switch_families=len(positive_families))
    decision="insufficient_independent_switch_families"
    if len(positive_families)>=3 and len(known)-summary["switch_links"]>=10:
        for c in cases:
            key=tuple(c["key"])
            train=[r for x in cases if x["key"][0]!=key[0] for r in x["candidates"] if r["target"] is not None]
            test=c["candidates"]
            for mode in ("base","motion"):
                pred=ridge([dict(features=r[mode],target=r["target"]) for r in train],
                           [dict(features=r[mode]) for r in test])
                selected={r["index"] for r,p in zip(test,pred,strict=True) if p}
                c[mode]=evaluate(*evidence[key],c["truth"],selected,c["before"])
                c[mode]["selected_indices"]=sorted(selected)
                c[mode]["link_counts"]={name:sum(r["target"]==y and p==z for r,p in zip(test,pred,strict=True))
                    for name,y,z in (("tp",1,True),("fp",0,True),("fn",1,False),("tn",0,False))}
        decision="reject_conditional_continuation"
        for mode in ("base","motion"):
            rr=[c[mode] for c in cases]
            s=dict(total=sum(len(r["both"]) for r in rr),
                   close=sum(len(r["both"]) for c,r in zip(cases,rr) if c["close"]),
                   lost=sum(len(r["lost"]) for r in rr),recovered=sum(len(r["recovered"]) for r in rr),
                   unassigned=sum(r["unassigned"] for r in rr),splits=sum(r["splits"] for r in rr),
                   negative_endpoints=sum(r["negative_endpoints"] for r in rr),
                   link_counts={k:sum(r["link_counts"][k] for r in rr) for k in ("tp","fp","fn","tn")})
            s["passed"]=s["total"]>=36 and s["close"]>=10 and s["lost"]==0 and s["unassigned"]<=63
            summary[mode]=s
            if s["passed"]:
                decision="conditional_continuation_witness_only"
    result=dict(freeze_sha256=sha256_file(freeze),bindings=f["bindings"],summary=summary,cases=cases,decision=decision)
    with Path(f["result_path"]).open("x",encoding="utf-8",newline="\n") as stream:
        stream.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--freeze",type=Path,required=True)
    run(p.parse_args().freeze)
