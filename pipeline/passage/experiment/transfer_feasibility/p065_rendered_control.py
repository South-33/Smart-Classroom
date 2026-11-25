"""Replay the deployed checkpoint on existing consumed synthetic RGB controls."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from pipeline.passage.benchmark.mask_observations import source_rows
from pipeline.passage.experiment.joint_diverse_curriculum.compact_control import match
from pipeline.passage.scene_crossing import EVENT_SUPPORT_MAX_DELAY_MS, SceneCrossingRuntime
from pipeline.passage.training import rendered_observation as rendered
from pipeline.passage.training.runtime_replay import replay_runtime_tape, settled_events_from_snapshot
from pipeline.passage.training.source_binding import sha256_file, source_bindings
from pipeline.passage.training.train import TruthEvent, _match_events_to_truth, DEFAULT_EVENT_ASSOCIATION_MS


def digest_source():
    return hashlib.sha256(json.dumps(source_bindings(), sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def iou(a, b):
    a,b=np.asarray(a),np.asarray(b)
    inter=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
    return float(inter/max(1,np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter))


def score(snapshot, truth, stream):
    events=settled_events_from_snapshot(snapshot,stream_id=stream)
    targets=[TruthEvent(world_id=stream,family=stream.split("/")[0],
                       actor_id=r["actor_id"],direction=r["direction"],
                       timestamp_ms=r["timestamp_ms"]) for r in truth]
    pairs,_,matched=_match_events_to_truth(events,targets,event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS)
    strict=sum(match([r["timestamp_ms"] for r in truth if r["direction"]==d],
                     [r["timestamp_ms"] for r in snapshot["events"] if r["direction"]==d],-500,500)
               for d in ("entry","exit"))
    n=len(events)
    return dict(canonical=dict(tp=len(pairs),fp=n-len(pairs),fn=len(truth)-len(pairs)),
                midpoint500=dict(tp=strict,fp=n-strict,fn=len(truth)-strict),
                pairs=[list(p) for p in pairs],matched_truth=sorted(matched))


def close_witnesses(truth, matched, support):
    found=[]
    for i,r in enumerate(truth):
        if i in matched or not support[i]["both_tracked"]:
            continue
        peers=[j for j in matched if truth[j]["direction"]==r["direction"] and
               abs(truth[j]["timestamp_ms"]-r["timestamp_ms"])<=3000]
        if peers:
            found.append(dict(missed=i,peer=min(peers,key=lambda j:abs(truth[j]["timestamp_ms"]-r["timestamp_ms"]))))
    return found


def track_support(folder, manifest, tape, truth):
    """Audit-only visible bbox support, not an identity assignment to runtime."""
    boxes=defaultdict(dict)
    for r in manifest["actor_masks"]:
        mask=cv2.imread(str(folder/r["path"]),cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError("missing owned mask")
        y,x=np.nonzero(mask)
        if len(x):
            boxes[r["role"],r["source_frame"]][r["actor_id"]]=(x.min(),y.min(),x.max()+1,y.max()+1)
    tracked=defaultdict(set)
    for row in tape.observations:
        key=row["camera_role"],row["frame_index"]
        candidates=sorted(((iou(row["bbox"],b),actor) for actor,b in boxes[key].items()),reverse=True)
        if candidates and candidates[0][0]>=.5 and (len(candidates)==1 or candidates[0][0]>candidates[1][0]):
            tracked[key].add(candidates[0][1])
    rows=[]
    for e in truth:
        actor=e["actor_id"]; t=e["timestamp_ms"]
        src,dst=("outside","inside") if e["direction"]=="entry" else ("inside","outside")
        result={}
        for label,role,sign in (("source",src,-1),("destination",dst,1)):
            eligible=[(tick,sign*(tick*1000/manifest["fps"]-t)) for r,tick in boxes if r==role
                      and actor in boxes[r,tick] and 0<=sign*(tick*1000/manifest["fps"]-t)<=3000]
            visible=[gap for _,gap in eligible]
            support=[gap for tick,gap in eligible if actor in tracked[role,tick]]
            result[label]=dict(visible_ticks=len(visible),track_ticks=len(support),
                               nearest_track_ms=min(support) if support else None)
        result["both_tracked"]=all(result[k]["track_ticks"]>0 for k in ("source","destination"))
        rows.append(result)
    return rows


def publish(path, data):
    temporary=path.with_suffix(".tmp")
    temporary.write_bytes((json.dumps(data,indent=2,allow_nan=False)+"\n").encode())
    temporary.replace(path)


def run(freeze):
    f=json.loads(freeze.read_bytes())
    freeze_sha=sha256_file(freeze)
    if sha256_file(Path(__file__))!=f["bindings"]["helper_sha256"]:
        raise ValueError("helper differs")
    for path,sha in f["bindings"]["files"].items():
        if sha256_file(Path(path))!=sha:
            raise ValueError("bound input differs: "+path)
    if digest_source()!=f["runtime_source_sha256"]:
        raise ValueError("runtime source differs")
    production,*artifacts=rendered._model_paths()
    if [sha256_file(p) for p in artifacts]!=f["artifact_sha256"]:
        raise ValueError("production artifacts differ")
    plan={(r["group"],r["arm"]):r for r in json.loads(Path(f["plan"]).read_bytes())["rows"] if r["split"]=="train"}
    acquisition={(r["group"],r["arm"]):r for r in json.loads(Path(f["acquisition"]).read_bytes())["rows"] if r["split"]=="train"}
    capacity=json.loads(Path(f["capacity"]).read_bytes())
    keys={tuple(c["key"]) for c in capacity["cases"] if c["fold"]==0}
    if len(keys)!=26 or sum(len(plan[k]["events"]) for k in keys)!=40:
        raise ValueError("frozen scene scope differs")
    out=Path(f["output"]); out.mkdir(exist_ok=True)
    cases=[]
    for key in sorted(keys):
        row,acq=plan[key],acquisition[key]
        specpath=Path(row["spec_path"])
        if sha256_file(specpath)!=row["spec_sha256"]:
            raise ValueError("spec differs")
        spec=json.loads(specpath.read_bytes())
        folder=Path(spec["output_dir"])
        source_rows(folder,acq["source"]["source_sha256"])
        manifest=json.loads((folder/"render-manifest.json").read_bytes())
        if manifest["spec_sha256"]!=row["spec_sha256"] or manifest["fps"]!=8 or manifest["source_frames"]!=89:
            raise ValueError("source clock/spec differs")
        if any(e["timestamp_ms"]+EVENT_SUPPORT_MAX_DELAY_MS>11000 for e in row["events"]):
            raise ValueError("incomplete event decision tail")
        binding=dict(freeze_sha256=freeze_sha,source_sha256=acq["source"]["source_sha256"],key=list(key))
        checkpoint=out/("-".join(key)+".json")
        tape_path=out/("-".join(key)+"-tape.json")
        if checkpoint.exists():
            saved=json.loads(checkpoint.read_bytes())
            if saved["binding"]!=binding or sha256_file(tape_path)!=saved["tape_sha256"]:
                raise ValueError("checkpoint differs")
        else:
            t=time.perf_counter()
            tape,perception=rendered._production_tape(output_dir=folder,manifest=manifest,production=production)
            rendered._write_tape(tape_path,tape)
            stream="/".join(key)
            runtime=SceneCrossingRuntime(checkpoint_path=artifacts[2],run_id=stream)
            snapshot=replay_runtime_tape(runtime,tape)
            scored=score(snapshot,row["events"],stream)
            support=track_support(folder,manifest,tape,row["events"])
            saved=dict(binding=binding,tape_path=tape_path.as_posix(),tape_sha256=sha256_file(tape_path),
                       truth=row["events"],events=snapshot.get("events",[]),scores=scored,support=support,
                       close_witnesses=close_witnesses(row["events"],set(scored["matched_truth"]),support),
                       perception=dict(observations=len(tape.observations),boundaries=len(tape.boundaries),
                           roles={r:{k:len(v[k]) for k in ("detected_frames","tracked_frames","pose_matched_frames","track_ids")}
                                  for r,v in perception["roles"].items()}),
                       seconds=time.perf_counter()-t)
            publish(checkpoint,saved)
        cases.append(dict(**saved,checkpoint_path=checkpoint.as_posix(),checkpoint_sha256=sha256_file(checkpoint)))
        print("/".join(key),saved["scores"]["canonical"],"close",len(saved["close_witnesses"]),flush=True)
    if digest_source()!=f["runtime_source_sha256"] or [sha256_file(p) for p in artifacts]!=f["artifact_sha256"]:
        raise ValueError("runtime inputs changed during run")
    summary={}
    for arm in ("all","positive","retreat","counterflow","negative"):
        selected=[c for c in cases if arm=="all" or c["binding"]["key"][1]==arm]
        summary[arm]=dict(scenes=len(selected),truths=sum(len(c["truth"]) for c in selected),
                         two_role_track_support=sum(sum(s["both_tracked"] for s in c["support"]) for c in selected),
                         close_misses=sum(len(c["close_witnesses"]) for c in selected),
                         close_families=len({c["binding"]["key"][0] for c in selected if c["close_witnesses"]}))
        for name in ("canonical","midpoint500"):
            summary[arm][name]={k:sum(c["scores"][name][k] for c in selected) for k in ("tp","fp","fn")}
    qualified=summary["positive"]["close_misses"]>=3 and summary["positive"]["close_families"]>=2
    qualified=qualified and summary["retreat"]["canonical"]["fp"]+summary["negative"]["canonical"]["fp"]>=1
    result=dict(freeze_sha256=freeze_sha,bindings=f["bindings"],summary=summary,cases=cases,
                decision="source_reproduces_control_failure_pool" if qualified else "source_failure_pool_insufficient")
    with Path(f["result_path"]).open("x",encoding="utf-8",newline="\n") as h:
        h.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze",type=Path,required=True)
    run(parser.parse_args().freeze)
