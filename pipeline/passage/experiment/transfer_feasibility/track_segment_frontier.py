"""Exact capacity of conditional segmentation, with no learned selector.

Privileged endpoint witnesses and hindsight subset selection are diagnostics.
They must never be passed to production or treated as settled event scores.
"""
from collections import defaultdict
from dataclasses import replace
from itertools import combinations
import argparse
import json
from pathlib import Path

from pipeline.passage.benchmark.track_audit_snapshot import read_snapshot
from pipeline.passage.experiment.transfer_feasibility.track_endpoint_capacity import endpoints
from pipeline.passage.experiment.transfer_feasibility.track_split_capacity import split
from pipeline.passage.training.source_binding import sha256_file


def rekey(tape, selected):
    """Introduce only the requested local segment boundaries, retaining rows."""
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
    return dict(both=both,recovered=sorted(set(both)-set(before)),
                lost=sorted(set(before)-set(both)),selected=sorted(selected),
                unassigned=sum(not r["target"] for r in rows),endpoints=len(rows))


def minimum_costs(cases):
    """Exact (coverage, close coverage) -> least unassigned endpoint count.

    Require every original witness to remain, and break cost ties by using
    fewer split boundaries. Count labels and paths only for this oracle.
    """
    states={(0,0):(0,0,[])}
    for c in cases:
        new={}
        for (total,close),(cost,splits,path) in states.items():
            for j,r in enumerate(c["options"]):
                if r["lost"]:
                    continue
                n=len(r["both"])
                key=total+n,close+(n if c["close"] else 0)
                value=cost+r["unassigned"],splits+len(r["selected"]),path+[j]
                if key not in new or value[:2]<new[key][:2]:
                    new[key]=value
        states=new
    return [dict(total=t,close=c,unassigned=v[0],splits=v[1],option_indices=v[2])
            for (t,c),v in sorted(states.items())]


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
    conditional={tuple(c["key"]):c for c in load("conditional")["cases"]}
    cases=[]
    for row in workflow["rows"]:
        key=tuple(row["key"])
        tape,data=read_snapshot(Path(row["snapshot_path"]),Path(row["tape_path"]),
                                  expected_sha256=row["snapshot_sha256"],binding=row["binding"])
        c=control[key]
        if row["binding"]["tape_sha256"]!=c["tape_sha256"] or row["tape_path"]!=c["tape_path"]:
            raise ValueError("control tape differs")
        credit=data["credits"]
        prev=prior[key]
        source=conditional[key]
        if c["truth"]!=source["truth"] or prev["baseline"]["both"]!=source["before"]:
            raise ValueError("prior event scope differs")
        links={r["index"]:r["target"] for r in source["candidates"]}
        indices=sorted(links)
        if len(indices)!=len(source["candidates"]) or len(indices)>10:
            raise ValueError("unexpected subset extent")
        all_split,_=split(tape,credit,"ambiguous")
        if rekey(tape,set(indices))!=all_split:
            raise ValueError("split candidates differ")
        before=source["before"]
        truth=c["truth"]
        options=[evaluate(tape,credit,truth,set(subset),before)
                 for n in range(len(indices)+1) for subset in combinations(indices,n)]
        for candidate,original in ((options[0],prev["baseline"]),(options[-1],prev["arms"]["ambiguous"])):
            for k,old in (("both","both"),("unassigned","unassigned"),("endpoints","endpoint_count")):
                if candidate[k]!=original[old]:
                    raise ValueError("original endpoint parity differs")
        cases.append(dict(key=list(key),close=source["close"],truth=truth,links=source["candidates"],
                          options=options))
    if len(cases)!=26 or len(control)!=26 or sum(len(c["options"]) for c in cases)!=132:
        raise ValueError("scope differs")
    points=minimum_costs(cases)
    feasible=[p for p in points if p["total"]>=36 and p["close"]>=10 and p["unassigned"]<=63]
    best=max(feasible,key=lambda p:(p["total"],p["close"],-p["unassigned"],-p["splits"])) if feasible else None
    selected=[]
    if best:
        for c,i in zip(cases,best["option_indices"],strict=True):
            r=c["options"][i]
            labels={v["index"]:v["target"] for v in c["links"]}
            if r["selected"]:
                selected.append(dict(key=c["key"],**r,labels=[labels[k] for k in r["selected"]]))
    result=dict(freeze_sha256=sha256_file(freeze),bindings=f["bindings"],cases=cases,
                points=points,summary=dict(subsets=sum(len(c["options"]) for c in cases),
                    feasible_points=len(feasible),best=best,selected=selected,
                    all_known_switch_links=sum(r["target"]==1 for c in cases for r in c["links"])),
                decision="event_utility_selection_capacity" if feasible else "reject_split_subset_capacity")
    with Path(f["result_path"]).open("x",encoding="utf-8",newline="\n") as stream:
        stream.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result["summary"],indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--freeze",type=Path,required=True)
    run(p.parse_args().freeze)
