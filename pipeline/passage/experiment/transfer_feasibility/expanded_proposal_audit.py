"""Exact replay and conservative proposal-count bound on consumed synthetic tapes."""
from collections import Counter
import argparse
import json
from pathlib import Path
import time

from pipeline.passage.benchmark.settlement_trace import read_tape,replay_trace
from pipeline.passage.experiment.transfer_feasibility.p065_rendered_control import digest_source,score,publish
from pipeline.passage.experiment.transfer_feasibility.peak_capacity import native_proposals,capacity
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.scene_crossing import DIRECTIONS


def decompose(truth,proposals,events,matched,witnesses,close):
    """Disjoint count bounds, not individual actor/event cause attribution.

    Preserve the canonical matched count, permit arbitrary settlement timing
    and reassignment of all proposals within each direction. For a subset of
    missed truths, at most P-S additional events could be recovered.
    """
    if not set(matched)<=set(range(len(truth))):
        raise ValueError("invalid truth assignment")
    result=[]
    for direction in DIRECTIONS:
        ids={i for i,e in enumerate(truth) if e["direction"]==direction}
        m=ids&set(matched)
        missed=ids-m
        t,p,e,s=len(ids),sum(r["direction"]==direction for r in proposals),sum(r["direction"]==direction for r in events),len(m)
        if not s<=min(t,e) or e>p:
            raise ValueError("unexpected proposal/emission accounting")
        row=dict(direction=direction,truth=t,proposals=p,emissions=e,matched=s,
                 fn=t-s,proposal_shortage=t-min(t,p),
                 settlement_count_shortage=min(t,p)-min(t,e),
                 settled_match_shortage=min(t,e)-s)
        for name,subset in (("original_witness",missed&set(witnesses)),
                            ("close_witness",missed&set(witnesses)&set(close))):
            row[name+"_misses"]=len(subset)
            row[name+"_proposal_shortage_lower"]=max(0,len(subset)-max(0,p-s))
        result.append(row)
    return result


def run(freeze):
    f=json.loads(freeze.read_bytes())
    if sha256_file(Path(__file__))!=f["bindings"]["helper_sha256"]:
        raise ValueError("helper differs")
    for path,h in f["bindings"]["files"].items():
        if sha256_file(Path(path))!=h:
            raise ValueError("input binding differs: "+path)
    if digest_source()!=f["runtime_source_sha256"]:
        raise ValueError("runtime source differs")
    def load(k):return json.loads(Path(f[k]).read_bytes())
    old=load("old_control")["cases"]
    expanded=load("expanded_control")["cases"]
    workflow={tuple(r["key"]):r for r in load("old_trace")["rows"]}
    witnesses={tuple(c["key"]):c["both"] for c in load("old_endpoint")["cases"]}
    if len(old)!=26 or len(expanded)!=78:
        raise ValueError("scope differs")
    cases=[]
    out=Path(f["output"])
    start=time.perf_counter()
    for c in old+expanded:
        key=tuple(c["binding"]["key"])
        if sha256_file(Path(c["checkpoint_path"]))!=c["checkpoint_sha256"]:
            raise ValueError("control checkpoint differs")
        if key in workflow:
            r=workflow[key]
            if r["tape_sha256"]!=c["tape_sha256"] or r["tape_path"]!=c["tape_path"]:
                raise ValueError("original trace tape differs")
            path=Path(r["trace_path"])
            if sha256_file(path)!=r["trace_sha256"]:
                raise ValueError("original trace differs")
            trace=json.loads(path.read_bytes())
            witness=witnesses[key]
        else:
            tape=read_tape(Path(c["tape_path"]),c["tape_sha256"])
            if len(tape.camera_samples)!=178:
                raise ValueError("source clock differs")
            trace=replay_trace(tape,checkpoint_path=Path(f["model"]),run_id="/".join(key),expected_events=c["events"])
            path=out/("-".join(key)+".json")
            publish(path,trace)
            witness=c["baseline"]["both"]
        if trace["emissions"]!=c["events"] or len(trace["scores"])!=89 or trace["model_sha256"]!=f["model_sha256"]:
            raise ValueError("event/model/clock parity differs")
        if trace["totals"]["pending_boundary_evidence"]!=0:
            raise ValueError("pending events remain")
        native=native_proposals(trace)
        rescored=score(dict(events=trace["emissions"]),c["truth"],"/".join(key))
        if rescored!=c["scores"]:
            raise ValueError("canonical score parity differs")
        close={r["missed"] for r in c["close_witnesses"]}
        breakdown=decompose(c["truth"],native,trace["emissions"],rescored["matched_truth"],witness,close)
        cases.append(dict(key=list(key),truth=c["truth"],original_witness=witness,close=sorted(close),
                          breakdown=breakdown,scores=rescored,proposal_time={str(t):capacity(c["truth"],native,t) for t in (500,3000)},
                          trace_path=path.as_posix(),trace_sha256=sha256_file(path),tape_sha256=c["tape_sha256"],
                          totals=trace["totals"],decisions=dict(Counter(r["status"] for r in trace["decisions"])),
                          counts={k:len(trace[k]) for k in ("scores","proposals","decisions","edges","emissions")},
                          queries=len(trace["support_queries"]["queries"])))
        print("/".join(key),rescored["canonical"],"proposals",len(native),flush=True)
    if len({tuple(c["key"]) for c in cases})!=104 or sum(len(c["truth"]) for c in cases)!=160:
        raise ValueError("combined scope differs")
    if digest_source()!=f["runtime_source_sha256"] or sha256_file(Path(f["model"]))!=f["model_sha256"]:
        raise ValueError("runtime/model changed")
    summary={}
    for scope in ("all","positive","retreat","counterflow","negative"):
        selected=[c for c in cases if scope=="all" or c["key"][1]==scope]
        summary[scope]=dict(scenes=len(selected))
        rows=[r for c in selected for r in c["breakdown"]]
        for k in rows[0]:
            if k!="direction":
                summary[scope][k]=sum(r[k] for r in rows)
        summary[scope]["canonical"]={k:sum(c["scores"]["canonical"][k] for c in selected) for k in ("tp","fp","fn")}
        summary[scope]["proposal_time"]={str(t):{k:sum(c["proposal_time"][str(t)][k] for c in selected)
                                                  for k in ("tp","fp","fn")} for t in (500,3000)}
        summary[scope]["decision_statuses"]=dict(Counter({k:sum(c["decisions"].get(k,0) for c in selected)
            for k in {s for c in selected for s in c["decisions"]}}))
        summary[scope]["counts"]={k:sum(c["counts"][k] for c in selected) for k in selected[0]["counts"]}
        summary[scope]["queries"]=sum(c["queries"] for c in selected)
    s=summary["all"]
    if s["canonical"]!=dict(tp=78,fp=11,fn=82) or s["original_witness_misses"]!=58 or s["close_witness_misses"]!=18:
        raise ValueError("prior combined cross-tab differs")
    if s["proposal_shortage"]+s["settlement_count_shortage"]+s["settled_match_shortage"]!=s["fn"]:
        raise ValueError("count partition differs")
    passed=s["original_witness_proposal_shortage_lower"]>=29 and s["close_witness_proposal_shortage_lower"]>=9
    result=dict(freeze_sha256=sha256_file(freeze),bindings=f["bindings"],summary=summary,cases=cases,
                seconds=time.perf_counter()-start,decision="upstream_proposal_deficit_dominates" if passed else "upstream_bound_insufficient")
    with Path(f["result_path"]).open("x",encoding="utf-8",newline="\n") as stream:
        stream.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--freeze",type=Path,required=True)
    run(p.parse_args().freeze)
