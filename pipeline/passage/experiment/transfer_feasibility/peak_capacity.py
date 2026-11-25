"""Consumed synthetic score diagnostic; no model or threshold selection."""
from dataclasses import asdict
import argparse
import json
from pathlib import Path

from pipeline.passage.scene_crossing import (
    SceneCrossingDecoder, DIRECTIONS, EVENT_LANES, DECISION_DELAY_MS,
)
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.experiment.joint_diverse_curriculum.compact_control import match


def peaks(scores, direction, lane):
    values = [r["probabilities"][direction][lane] for r in scores]
    return [dict(direction=DIRECTIONS[direction], lane=EVENT_LANES[lane],
                 evidence_timestamp_ms=scores[i]["timestamp_ms"]-DECISION_DELAY_MS,
                 confidence=values[i])
            for i in range(1,len(scores)-1)
            if values[i]>=values[i-1] and values[i]>values[i+1]]


def native_proposals(trace):
    decoders=[SceneCrossingDecoder(tuple(t),peak_prominence=trace["peak_prominence"])
              for t in trace["thresholds"]]
    rows=[]
    for r in trace["scores"]:
        for i,decoder in enumerate(decoders):
            for event in decoder.observe_probabilities(r["timestamp_ms"],tuple(p[i] for p in r["probabilities"])):
                rows.append(dict(lane=EVENT_LANES[i],observed_at_ms=r["timestamp_ms"],**asdict(event)))
    if rows!=trace["proposals"]:
        raise ValueError("original decoder parity differs")
    return rows


def capacity(truth, proposals, tolerance):
    tp=sum(match([r["timestamp_ms"] for r in truth if r["direction"]==d],
                 [r["evidence_timestamp_ms"] for r in proposals if r["direction"]==d],
                 -tolerance,tolerance) for d in DIRECTIONS)
    return dict(tp=tp,fp=len(proposals)-tp,fn=len(truth)-tp)


def audit(trace, truth):
    native=native_proposals(trace)
    all_peaks=[p for d in range(2) for l in range(2) for p in peaks(trace["scores"],d,l)]
    above=[p for p in all_peaks if p["confidence"]>=trace["thresholds"][EVENT_LANES.index(p["lane"])][DIRECTIONS.index(p["direction"])]]
    return dict(native={str(t):capacity(truth,native,t) for t in (500,3000)},
                no_peak_suppression={str(t):capacity(truth,above,t) for t in (500,3000)},
                all_peaks=all_peaks,above=above,native_proposals=native)


def overflow_bound(cases):
    """One score per direction/scene: any interior overflow local maximum.

    At zero control activations, use the strongest control as a strict
    lower threshold boundary, independently by direction. Hindsight
    necessary separability diagnostic only, not a candidate threshold.
    """
    out={}
    for direction in DIRECTIONS:
        positives,controls=[],[]
        for c in cases:
            ps=[p for p in c["all_peaks"] if p["direction"]==direction and p["lane"]=="overflow"]
            v=max((p["confidence"] for p in ps),default=0.)
            n=sum(e["direction"]==direction for e in c["truth"])
            row=dict(key=c["key"],maximum=v,truth_count=n,close_witness=c["close_witness"])
            (positives if n>=2 else controls).append(row)
        if not positives or not controls:
            raise ValueError("missing multiplicity controls")
        ceiling=max(r["maximum"] for r in controls)
        wins=[r for r in positives if r["maximum"]>ceiling]
        out[direction]=dict(positive=positives,control=controls,control_max=ceiling,
                            separable_positives=len(wins),
                            separable_close_witnesses=sum(r["close_witness"] for r in wins))
    return out


def run(freeze):
    f=json.loads(freeze.read_bytes())
    if sha256_file(Path(__file__))!=f["bindings"]["helper_sha256"]:
        raise ValueError("helper differs")
    for p,h in f["bindings"]["files"].items():
        if sha256_file(Path(p))!=h:
            raise ValueError("bound input differs: "+p)
    workflow=json.loads(Path(f["workflow"]).read_bytes())
    original=json.loads(Path(f["control_raw"]).read_bytes())
    prior={tuple(c["binding"]["key"]):c for c in original["cases"]}
    cases=[]
    for row in workflow["rows"]:
        key=tuple(row["key"])
        path=Path(row["trace_path"])
        if sha256_file(path)!=row["trace_sha256"]:
            raise ValueError("trace differs")
        trace=json.loads(path.read_bytes())
        c=prior[key]
        if trace["emissions"]!=c["events"] or len(trace["scores"])!=89:
            raise ValueError("original events or frame count differs")
        cases.append(dict(key=list(key),truth=c["truth"],close_witness=bool(c["close_witnesses"]),
                          **audit(trace,c["truth"])))
    if len(cases)!=26 or len({tuple(c["key"]) for c in cases})!=26 or sum(c["close_witness"] for c in cases)!=6:
        raise ValueError("scope differs")
    summary={}
    for arm in ("all","close","positive","retreat","counterflow","negative"):
        selected=[c for c in cases if arm=="all" or (arm=="close" and c["close_witness"]) or c["key"][1]==arm]
        summary[arm]=dict(scenes=len(selected),truths=sum(len(c["truth"]) for c in selected))
        for mode in ("native","no_peak_suppression"):
            summary[arm][mode]={t:{k:sum(c[mode][t][k] for c in selected) for k in ("tp","fp","fn")} for t in ("500","3000")}
    bound=overflow_bound(cases)
    result=dict(freeze_sha256=sha256_file(freeze),bindings=f["bindings"],summary=summary,
                overflow_bound=bound,cases=cases,decision="peak_capacity_diagnostic_complete")
    with Path(f["result_path"]).open("x",encoding="utf-8",newline="\n") as h:
        h.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(summary,indent=2))
    print(json.dumps({d:{k:v for k,v in r.items() if k not in ("positive","control")} for d,r in bound.items()},indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--freeze",type=Path,required=True)
    run(p.parse_args().freeze)
