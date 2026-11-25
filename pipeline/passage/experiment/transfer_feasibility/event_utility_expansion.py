"""Acquire unchanged P065 tapes and audit event utility of uncertain links."""
from collections import Counter, defaultdict
from itertools import combinations
import argparse
import json
from pathlib import Path
import time

from pipeline.passage.benchmark.mask_observations import source_rows
from pipeline.passage.benchmark.track_audit_snapshot import build,read_snapshot
from pipeline.passage.experiment.transfer_feasibility.p065_rendered_control import (
    digest_source,score,track_support,close_witnesses,publish,
)
from pipeline.passage.experiment.transfer_feasibility.track_endpoint_capacity import endpoints
from pipeline.passage.experiment.transfer_feasibility.track_segment_frontier import evaluate,rekey,minimum_costs
from pipeline.passage.experiment.transfer_feasibility.track_split_capacity import split
from pipeline.passage.scene_crossing import EVENT_SUPPORT_MAX_DELAY_MS, SceneCrossingRuntime
from pipeline.passage.training import rendered_observation as rendered
from pipeline.passage.training.runtime_replay import replay_runtime_tape
from pipeline.passage.training.source_binding import sha256_file


def uncertain_indices(tape,credit):
    groups=defaultdict(list)
    for i,row in enumerate(tape.observations):
        groups[row["slot_id"],row["local_track_id"]].append(i)
    links=[]
    for indices in groups.values():
        indices.sort(key=lambda i:tape.observations[i]["frame_index"])
        for a,b in zip(indices,indices[1:]):
            x,y=tape.observations[a],tape.observations[b]
            gap=y["frame_index"]-x["frame_index"]
            if gap<=0:
                raise ValueError("invalid local track clock")
            assoc=y.get("association") or {}
            margin=assoc.get("margin")
            if gap>=3 or assoc.get("reciprocal") is False or (margin is not None and margin<=.01):
                links.append(dict(index=b,previous=a,owner_change=None if credit[a] is None or credit[b] is None
                                  else credit[a]!=credit[b],role=y["camera_role"],tick=y["frame_index"]))
    return sorted(links,key=lambda r:r["index"])


def optimal_subsets(options):
    """All ties at maximum coverage, minimum distractors, fewest boundaries."""
    eligible=[r for r in options if not r["lost"]]
    key=lambda r:(-len(r["both"]),r["unassigned"],len(r["selected"]))
    best=min(map(key,eligible))
    tied=[r for r in eligible if key(r)==best]
    required=set(tied[0]["selected"]).intersection(*(set(r["selected"]) for r in tied))
    possible=set().union(*(set(r["selected"]) for r in tied))
    return dict(coverage=-best[0],unassigned=best[1],splits=best[2],ties=len(tied),
                required=sorted(required),possible=sorted(possible))


def audit(tape,credit,truth):
    rows,both=endpoints(tape,credit,truth)
    links=uncertain_indices(tape,credit)
    indices=[r["index"] for r in links]
    altered,_=split(tape,credit,"ambiguous")
    if rekey(tape,set(indices))!=altered:
        raise ValueError("original uncertainty definition differs")
    baseline=evaluate(tape,credit,truth,set(),both)
    if baseline["both"]!=both or baseline["unassigned"]!=sum(not r["target"] for r in rows):
        raise ValueError("empty subset parity differs")
    if len(indices)>12:
        return dict(links=links,baseline=baseline,options=[],optimal=None)
    options=[evaluate(tape,credit,truth,set(subset),both)
             for n in range(len(indices)+1) for subset in combinations(indices,n)]
    return dict(links=links,baseline=baseline,options=options,optimal=optimal_subsets(options))


def run(freeze):
    f=json.loads(freeze.read_bytes())
    h=sha256_file(freeze)
    if sha256_file(Path(__file__))!=f["bindings"]["helper_sha256"]:
        raise ValueError("helper differs")
    for p,sha in f["bindings"]["files"].items():
        if sha256_file(Path(p))!=sha:
            raise ValueError("bound input differs: "+p)
    if digest_source()!=f["runtime_source_sha256"]:
        raise ValueError("runtime source differs")
    production,*artifacts=rendered._model_paths()
    if [sha256_file(p) for p in artifacts]!=f["artifact_sha256"]:
        raise ValueError("model differs")
    def load(k):return json.loads(Path(f[k]).read_bytes())
    plan={(r["group"],r["arm"]):r for r in load("plan")["rows"] if r["split"]=="train"}
    acq={(r["group"],r["arm"]):r for r in load("acquisition")["rows"] if r["split"]=="train"}
    keys={tuple(c["key"]) for c in load("capacity")["cases"] if c["fold"]!=0}
    if keys!={tuple(k) for k in f["keys"]} or len(keys)!=78 or sum(len(plan[k]["events"]) for k in keys)!=120:
        raise ValueError("scope differs")
    out=Path(f["output"])
    cases=[]
    for key in sorted(keys):
        row=plan[key]
        spec=Path(row["spec_path"])
        if sha256_file(spec)!=row["spec_sha256"]:
            raise ValueError("spec differs")
        folder=Path(json.loads(spec.read_bytes())["output_dir"])
        source=acq[key]["source"]["source_sha256"]
        binding=dict(freeze_sha256=h,key=list(key),source_sha256=source,spec_sha256=row["spec_sha256"])
        stem="-".join(key)
        checkpoint=out/(stem+".json")
        tape_path=out/(stem+"-tape.json")
        audit_path=out/(stem+"-audit.json")
        if checkpoint.exists():
            saved=json.loads(checkpoint.read_bytes())
            if saved["binding"]!=binding or sha256_file(tape_path)!=saved["tape_sha256"] or sha256_file(audit_path)!=saved["audit_sha256"]:
                raise ValueError("checkpoint differs")
        else:
            start=time.perf_counter()
            source_rows(folder,source)
            manifest=json.loads((folder/"render-manifest.json").read_bytes())
            if manifest["spec_sha256"]!=row["spec_sha256"] or manifest["fps"]!=8 or manifest["source_frames"]!=89:
                raise ValueError("source clock differs")
            if any(e["timestamp_ms"]+EVENT_SUPPORT_MAX_DELAY_MS>11000 for e in row["events"]):
                raise ValueError("incomplete event decision tail")
            tape,_=rendered._production_tape(output_dir=folder,manifest=manifest,production=production)
            rendered._write_tape(tape_path,tape)
            tape_sha=sha256_file(tape_path)
            runtime=SceneCrossingRuntime(checkpoint_path=artifacts[2],run_id="/".join(key))
            snapshot=replay_runtime_tape(runtime,tape)
            scores=score(snapshot,row["events"],"/".join(key))
            support=track_support(folder,manifest,tape,row["events"])
            witness=close_witnesses(row["events"],set(scores["matched_truth"]),support)
            evidence=build(folder,tape_path,source_sha256=source,tape_sha256=tape_sha,spec_sha256=row["spec_sha256"])
            publish(audit_path,evidence)
            audit_sha=sha256_file(audit_path)
            loaded,verified=read_snapshot(audit_path,tape_path,expected_sha256=audit_sha,binding=evidence["binding"])
            if loaded!=tape:
                raise ValueError("tape roundtrip differs")
            saved=dict(binding=binding,truth=row["events"],events=snapshot["events"],scores=scores,
                       support=support,close_witnesses=witness,close=bool(witness),
                       tape_path=tape_path.as_posix(),tape_sha256=tape_sha,
                       audit_path=audit_path.as_posix(),audit_sha256=audit_sha,audit_binding=evidence["binding"],
                       **audit(loaded,verified["credits"],row["events"]),
                       seconds=time.perf_counter()-start)
            publish(checkpoint,saved)
        cases.append(dict(**saved,checkpoint_path=checkpoint.as_posix(),checkpoint_sha256=sha256_file(checkpoint)))
        print("/".join(key),saved["scores"]["canonical"],"links",len(saved["links"]),
              "coverage",len(saved["baseline"]["both"]),saved["optimal"]["coverage"] if saved["optimal"] else "deferred",flush=True)
    if digest_source()!=f["runtime_source_sha256"] or [sha256_file(p) for p in artifacts]!=f["artifact_sha256"]:
        raise ValueError("runtime inputs changed")
    incomplete=[c["binding"]["key"] for c in cases if c["optimal"] is None]
    beneficial=[c for c in cases if c["optimal"] is not None and c["optimal"]["coverage"]>len(c["baseline"]["both"])]
    families={c["binding"]["key"][0] for c in beneficial}
    # Report required labels, possible labels, and irrelevant alternatives.
    dirs=Counter()
    for c in beneficial:
        for r in c["options"]:
            if len(r["both"])==c["optimal"]["coverage"] and not r["lost"] and r["unassigned"]==c["optimal"]["unassigned"] and len(r["selected"])==c["optimal"]["splits"]:
                for j in r["recovered"]:
                    dirs[c["truth"][j]["direction"]]+=1
                break
    controls={c["binding"]["key"][0] for c in cases if c["binding"]["key"][0] in families and c["optimal"] is not None
              and any(r["owner_change"] is not None and r["index"] not in c["optimal"]["possible"] for r in c["links"])}
    summary=dict(scenes=len(cases),truths=120,links=sum(len(c["links"]) for c in cases),
                 subsets=sum(len(c["options"]) for c in cases),incomplete=incomplete,
                 baseline=sum(len(c["baseline"]["both"]) for c in cases),
                 optimal_covered=sum(c["optimal"]["coverage"] for c in cases if c["optimal"] is not None),
                 beneficial_scenes=len(beneficial),beneficial_families=sorted(families),
                 matched_control_families=sorted(controls),recovered_directions=dict(dirs),
                 required_links=sum(len(c["optimal"]["required"]) for c in cases if c["optimal"] is not None),
                 possible_links=sum(len(c["optimal"]["possible"]) for c in cases if c["optimal"] is not None))
    for mode in ("canonical","midpoint500"):
        summary[mode]={k:sum(c["scores"][mode][k] for c in cases) for k in ("tp","fp","fn")}
    if not incomplete:
        points=minimum_costs(cases)
        budget=int(1.25*sum(c["baseline"]["unassigned"] for c in cases))
        feasible=[p for p in points if p["unassigned"]<=budget]
        summary["frontier_best"]=max(feasible,key=lambda p:(p["total"],p["close"],-p["unassigned"]))
        summary["budget"]=budget
    else:
        points=[]
    passed=not incomplete and len(families)>=6 and len(controls)>=6 and set(dirs)=={"entry","exit"}
    result=dict(freeze_sha256=h,bindings=f["bindings"],summary=summary,points=points,cases=cases,
                decision="event_utility_source_coverage_pilot_pass" if passed else "event_utility_source_coverage_insufficient")
    with Path(f["result_path"]).open("x",encoding="utf-8",newline="\n") as stream:
        stream.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--freeze",type=Path,required=True)
    run(p.parse_args().freeze)
