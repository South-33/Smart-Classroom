"""Test anonymous discontinuities against privileged local owner changes."""
from collections import defaultdict
from dataclasses import replace
import argparse
import json
from pathlib import Path

from pipeline.passage.benchmark.mask_observations import source_rows
from pipeline.passage.benchmark.settlement_trace import read_tape
from pipeline.passage.experiment.transfer_feasibility.track_endpoint_capacity import credit_rows,endpoints
from pipeline.passage.training.source_binding import sha256_file


def split(tape, credit, mode):
    """Rekey only diagnostic segments. Never use privileged credit for observable arms."""
    if mode not in ("gap","ambiguous","owner"):
        raise ValueError("unknown split mode")
    groups=defaultdict(list)
    for i,r in enumerate(tape.observations):
        groups[r["slot_id"],r["local_track_id"]].append(i)
    new=list(tape.observations)
    censored=set()
    reasons=[]
    ids=defaultdict(int)
    for key,indices in sorted(groups.items()):
        indices.sort(key=lambda i:new[i]["frame_index"])
        slot=key[0]
        previous=None
        owner=None
        for i in indices:
            row=new[i]
            a=row.get("association") or {}
            margin=a.get("margin")
            reason=None
            if previous is not None:
                if row["frame_index"]<=previous["frame_index"]:
                    raise ValueError("non-increasing track clock")
                if mode=="owner":
                    if owner is not None and credit[i] is not None and credit[i]!=owner:
                        reason="privileged_owner_change"
                elif row["frame_index"]-previous["frame_index"]>=3:
                    reason="two_missing_ticks"
                elif mode=="ambiguous" and (a.get("reciprocal") is False or (margin is not None and margin<=.01)):
                    reason="uncertain_association"
            if previous is None or reason:
                ids[slot]+=1
                if previous is None and key in tape.censored_births:
                    censored.add((slot,ids[slot]))
                if reason:
                    reasons.append(dict(slot=slot,original_track=key[1],tick=row["frame_index"],reason=reason))
            new[i]=dict(row,local_track_id=ids[slot])
            previous=row
            if credit[i] is not None:
                owner=credit[i]
    # This tape is for endpoint witness measurement only, not runtime replay.
    return replace(tape,observations=tuple(new),boundaries=(),censored_births=frozenset(censored)),reasons


def run(freeze):
    f=json.loads(freeze.read_bytes())
    if sha256_file(Path(__file__))!=f["bindings"]["helper_sha256"]:
        raise ValueError("helper differs")
    for p,h in f["bindings"]["files"].items():
        if sha256_file(Path(p))!=h:
            raise ValueError("bound input differs: "+p)
    def load(k):return json.loads(Path(f[k]).read_bytes())
    prior={tuple(c["key"]):c for c in load("endpoint_result")["cases"]}
    plan={(r["group"],r["arm"]):r for r in load("plan")["rows"]}
    acq={(r["group"],r["arm"]):r for r in load("acquisition")["rows"]}
    cases=[]
    for c in load("control")["cases"]:
        key=tuple(c["binding"]["key"])
        row=plan[key]
        if row["events"]!=c["truth"] or sha256_file(Path(row["spec_path"]))!=row["spec_sha256"]:
            raise ValueError("truth or spec differs")
        folder=Path(json.loads(Path(row["spec_path"]).read_bytes())["output_dir"])
        source_rows(folder,acq[key]["source"]["source_sha256"])
        manifest=json.loads((folder/"render-manifest.json").read_bytes())
        tape=read_tape(Path(c["tape_path"]),c["tape_sha256"])
        credit=credit_rows(folder,manifest,tape)
        rows,both=endpoints(tape,credit,c["truth"])
        if rows!=prior[key]["endpoints"] or both!=prior[key]["both"]:
            raise ValueError("original endpoint parity differs")
        result={}
        for mode in ("gap","ambiguous","owner"):
            altered,reasons=split(tape,credit,mode)
            erows,covered=endpoints(altered,credit,c["truth"])
            result[mode]=dict(both=covered,recovered=sorted(set(covered)-set(both)),
                lost=sorted(set(both)-set(covered)),splits=reasons,
                endpoint_count=len(erows),unassigned=sum(not r["target"] for r in erows),
                negative_endpoints=len(erows) if not c["truth"] else 0)
        cases.append(dict(key=list(key),truth=c["truth"],close=bool(c["close_witnesses"]),
            baseline=dict(both=both,endpoint_count=len(rows),unassigned=sum(not r["target"] for r in rows),
                          negative_endpoints=len(rows) if not c["truth"] else 0),arms=result))
        print("/".join(key),len(both),{m:len(r["both"]) for m,r in result.items()},flush=True)
    if len(cases)!=26 or set(prior)!={tuple(c["key"]) for c in cases}:
        raise ValueError("scope differs")
    summary={}
    for mode in ("baseline","gap","ambiguous","owner"):
        rows=[c["baseline"] if mode=="baseline" else c["arms"][mode] for c in cases]
        summary[mode]=dict(total=sum(len(r["both"]) for r in rows),
            close=sum(len(r["both"]) for c,r in zip(cases,rows) if c["close"]),
            endpoints=sum(r["endpoint_count"] for r in rows),
            unassigned=sum(r["unassigned"] for r in rows),
            negative_endpoints=sum(r["negative_endpoints"] for r in rows),
            recovered=sum(len(r.get("recovered",[])) for r in rows),
            lost=sum(len(r.get("lost",[])) for r in rows),
            splits=sum(len(r.get("splits",[])) for r in rows))
    result=dict(freeze_sha256=sha256_file(freeze),bindings=f["bindings"],cases=cases,summary=summary,
                decision="track_discontinuity_diagnostic_complete")
    with Path(f["result_path"]).open("x",encoding="utf-8",newline="\n") as stream:
        stream.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--freeze",type=Path,required=True)
    run(p.parse_args().freeze)
