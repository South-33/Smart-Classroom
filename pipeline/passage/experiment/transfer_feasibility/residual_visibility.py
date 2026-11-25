"""Full actor-role history diagnostic on consumed synthetic scenes.

All actor identity and visibility credit is privileged audit evidence.
The decoder uses no physical root, event timestamps, or tuned thresholds.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

from pipeline.passage.benchmark import mask_observations, verified_mask_scene
from pipeline.passage.experiment.joint_diverse_curriculum.compact_control import match
from pipeline.passage.experiment.transfer_feasibility.local_pair_evidence import bound_bytes
from pipeline.passage.training.source_binding import sha256_file


def exclusive_events(rows):
    """Emit at a change of exclusive visible role, skipping empty/dual ticks."""
    roles = defaultdict(set)
    for tick, role in rows:
        if role not in ("inside", "outside"):
            raise ValueError("unknown camera role")
        roles[tick].add(role)
    events = []
    previous = None
    for tick, visible in sorted(roles.items()):
        if len(visible) != 1:
            continue
        role, = visible
        if previous is not None and previous[1] != role:
            events.append(dict(direction="entry" if role == "inside" else "exit",
                               timestamp_ms=62.5*(tick+previous[0]),
                               gap_ms=125*(tick-previous[0])))
        previous = tick, role
    return events


def score(histories, events, actors):
    rows = []
    for actor in actors:
        truth = [e for e in events if e["actor_id"] == actor]
        predicted = exclusive_events(histories.get(actor, []))
        tp = sum(match([e["timestamp_ms"] for e in truth if e["direction"] == d],
                       [e["timestamp_ms"] for e in predicted if e["direction"] == d],
                       -500, 500) for d in ("entry", "exit"))
        rows.append(dict(actor=actor, truth=truth, predictions=predicted,
                         tp=tp,fp=len(predicted)-tp,fn=len(truth)-tp))
    return dict(**{k:sum(r[k] for r in rows) for k in ("tp","fp","fn")},actors=rows)


def histories_from_masks(frames, offsets, credits, keep, threshold):
    rows = defaultdict(list)
    if len(offsets) != len(frames)+1 or offsets[-1] != len(credits):
        raise ValueError("mask history extent differs")
    for i,f in enumerate(frames):
        for k in range(int(offsets[i]),int(offsets[i+1])):
            owner,share=credits[k]
            if owner is not None and share >= threshold and (keep is None or k in keep):
                rows[owner].append((f["source_frame"],f["role"]))
    return rows


def run(freeze):
    f=json.loads(freeze.read_bytes())
    if sha256_file(Path(__file__))!=f["bindings"]["helper_sha256"]:
        raise ValueError("helper digest differs")
    files=f["bindings"]["files"]
    for path,digest in files.items():
        if sha256_file(Path(path))!=digest:
            raise ValueError("bound input differs: "+path)
    def load(key):
        return json.loads(bound_bytes(Path(f[key]),files[f[key]]))
    plan={(r["group"],r["arm"]):r for r in load("plan")["rows"] if r["split"]=="train"}
    acquisition={(r["group"],r["arm"]):r for r in load("acquisition")["rows"] if r["split"]=="train"}
    frontier=load("frontier")
    residual={tuple(r["key"]) for r in frontier["results"]["expanded_privileged_regression"]["unresolved_scenes"]}
    graph={tuple(r["key"]):r for r in load("graph")["cases"]}
    capacity={tuple(r["key"]):r for r in load("capacity")["cases"] if r["fold"]!=0}
    duplicate={tuple(r["key"]):r for r in load("duplicate")["cases"]}
    audit=load("audit")["audit_cache_sha256"]
    anon={tuple(r["binding"]["key"]):r for r in load("anonymous")["cases"]}
    caches=verified_mask_scene.audit_paths()
    if set(graph)!=set(capacity) or set(graph)!=set(duplicate) or len(graph)!=78 or not residual<=graph.keys():
        raise ValueError("deciding scope differs")
    cases=[]
    for key in sorted(graph):
        row,acq=plan[key],acquisition[key]
        spec=json.loads(bound_bytes(Path(row["spec_path"]),row["spec_sha256"]))
        folder=Path(spec["output_dir"])
        # Verify original rendered source and observation bytes once.
        frames,source=mask_observations.source_rows(folder,acq["source"]["source_sha256"])
        path=Path(acq["observation_path"])
        if sha256_file(path)!=acq["observation_sha256"]:
            raise ValueError("observation digest differs")
        import numpy as np
        with np.load(path,allow_pickle=False) as z:
            binding=json.loads(str(z["binding"].item()))
            offsets=z["offsets"]
        if binding["source_sha256"]!=source or binding["model_sha256"]!=acq["model_sha256"]:
            raise ValueError("observation provenance differs")
        digest=audit["/".join(key)]
        cache=json.loads(bound_bytes(caches[digest],digest))
        expected=dict(source_sha256=source,model_sha256=acq["model_sha256"],
                      observation_sha256=acq["observation_sha256"])
        if any(cache["binding"][k]!=v for k,v in expected.items()):
            raise ValueError("audit provenance differs")
        evidence=cache["evidence"]
        manifest=json.loads((folder/"render-manifest.json").read_bytes())
        mask_rows=manifest["actor_masks"]
        if len(evidence["visible"])!=len(mask_rows):
            raise ValueError("owned mask extent differs")
        actors=[a["actor_id"] for a in spec["actors"]]
        owned=defaultdict(list)
        for m,visible in zip(mask_rows,evidence["visible"],strict=True):
            if visible:
                owned[m["actor_id"]].append((m["source_frame"],m["role"]))
        credits=evidence["credits"]
        obs=anon[key]["observations"]
        if len(obs)!=len(credits) or len(credits)!=acq["mask_rows"]:
            raise ValueError("credit extent differs")
        # Original mask order and owner binding, not a new tracking fit.
        for i,fr in enumerate(frames):
            for k in range(int(offsets[i]),int(offsets[i+1])):
                owner,share=credits[k]
                o=obs[k]
                if (o["index"],o["tick"],o["role"],o["owner"])!=(k,fr["source_frame"],fr["role"],owner if share>=.5 else None):
                    raise ValueError("prior anonymous observation binding differs")
        keep={i for g in duplicate[key]["retained_exact"]["ids"] for i in g}
        if not keep<=set(range(len(credits))):
            raise ValueError("retained mask indices differ")
        arms={"owned":score(owned,row["events"],actors)}
        for name,retained,threshold in (("credit50",None,.5),("credit98",None,.98),("retained50",keep,.5)):
            arms[name]=score(histories_from_masks(frames,offsets,credits,retained,threshold),row["events"],actors)
        if any(v["tp"]+v["fn"]!=len(row["events"]) for v in arms.values()):
            raise ValueError("truth count differs")
        cases.append(dict(key=list(key),residual=key in residual,truths=len(row["events"]),
                          arms=arms,learned_graph=capacity[key]["learned"],exact_graph=capacity[key]["exact"],
                          exact_physical=duplicate[key]["retained_exact"]["arms"]["physical"]["score"],
                          duplicate_physical=duplicate[key]["duplicate_exact"]["arms"]["physical"]["score"],
                          source_sha256=source,audit_sha256=digest))
        print("verified", "/".join(key), flush=True)
    summary={}
    for scope in ("all","residual","positive","retreat","counterflow","negative"):
        selected=[c for c in cases if scope=="all" or (scope=="residual" and c["residual"]) or c["key"][1]==scope]
        summary[scope]=dict(scenes=len(selected),truths=sum(c["truths"] for c in selected))
        for arm in ("owned","credit50","credit98","retained50"):
            summary[scope][arm]={k:sum(c["arms"][arm][k] for c in selected) for k in ("tp","fp","fn")}
        for arm in ("exact_physical","duplicate_physical"):
            summary[scope][arm]={k:sum(c[arm][k] for c in selected) for k in ("tp","fp","fn")}
        for arm in ("learned_graph","exact_graph"):
            summary[scope][arm]=dict(perfect_any=sum(c[arm]["perfect_any"] for c in selected),
                                     all_best_tp=sum(c[arm]["all_best_tp"] for c in selected),
                                     all_zero_fp_tp=sum(c[arm]["all_zero_fp_tp"] for c in selected))
    result=dict(freeze_sha256=sha256_file(freeze),bindings=f["bindings"],
                decision="diagnostic_complete",summary=summary,cases=cases)
    with Path(f["result_path"]).open("x",encoding="utf-8",newline="\n") as stream:
        stream.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze",type=Path,required=True)
    run(parser.parse_args().freeze)
