"""Privileged interval diagnostic on frozen production observation evidence.

Physical side is sampled ONLY at observed ticks in the root oracle. It is
not an input feature. No fitted model, no interval-width selection.
"""
from collections import Counter, defaultdict
import argparse
import json
from pathlib import Path
import statistics

from pipeline.passage.experiment.transfer_feasibility.production_cohort import ProductionCohort
from pipeline.passage.experiment.transfer_feasibility.track_endpoint_capacity import assign
from pipeline.passage.training.matched_curriculum_preflight import physical_events
from pipeline.passage.training.source_binding import sha256_file


ROLES=("inside","outside")


def intervals(tick_roles):
    """Bracket each exclusive state change; do not infer from dual/empty ticks."""
    result=[]
    previous=None
    run=0
    for tick, roles in sorted(tick_roles.items()):
        if len(roles)!=1:
            continue
        role,=roles
        if previous is not None and role!=previous[1]:
            result.append(dict(direction="entry" if role=="inside" else "exit",
                               lo_ms=125*previous[0],hi_ms=125*tick,
                               preceding_exclusive_count=run,following_exclusive_count=1))
            run=0
        if result and role==("inside" if result[-1]["direction"]=="entry" else "outside"):
            result[-1]["following_exclusive_count"]=run+1
        run+=1
        previous=tick,role
    return result


def compare(truth, candidates, tolerance=0):
    """Maximum one-to-one actor-local direction/interval matching."""
    edges={i:[j for j,p in enumerate(candidates) if p["direction"]==e["direction"]
              and p["lo_ms"]-tolerance<=e["timestamp_ms"]<=p["hi_ms"]+tolerance]
           for i,e in enumerate(truth)}
    matched=assign(edges)
    return dict(tp=len(matched),fp=len(candidates)-len(matched),fn=len(truth)-len(matched),
                pairs=sorted([i,j] for i,j in matched.items()))


def gate_counts(ticks,event,role):
    arrival=(role=="inside")==(event["direction"]=="entry")
    gaps=[(125*t-event["timestamp_ms"])*(1 if arrival else -1) for t in ticks]
    return dict(sided_3s=sum(0<=x<=3000 for x in gaps),
                near_1p5s=sum(0<=x<=1500 for x in gaps),
                nearest_sided_ms=min((x for x in gaps if x>=0),default=None),
                nearest_any_ms=min(map(abs,gaps),default=None))


def eligible(row):
    return row["sided_3s"]>=3 and row["near_1p5s"]>=1


def scene_audit(tape,audit,spec,truth):
    actors={a["actor_id"]:a["trajectory"]["samples"] for a in spec["actors"]}
    if len(actors)!=len(spec["actors"]) or any(len(v)!=89 for v in actors.values()):
        raise ValueError("actor/clock extent differs")
    owned=defaultdict(lambda:defaultdict(set))
    credited=defaultdict(lambda:defaultdict(set))
    expected={(a,r,t) for a in actors for r in ROLES for t in range(89)}
    seen=set()
    for row in audit["boxes"]:
        key=row["actor_id"],row["role"],row["source_frame"]
        if key not in expected or key in seen:
            raise ValueError("actor mask clock differs")
        seen.add(key)
        if row["bbox"] is not None:
            owned[key[0]][key[2]].add(key[1])
    if seen!=expected:
        raise ValueError("incomplete mask clock")
    for row,actor in zip(tape.observations,audit["credits"],strict=True):
        if actor is None:
            continue
        t,r=row["frame_index"],row["camera_role"]
        if r not in owned[actor][t]:
            raise ValueError("credited tick lacks owned mask")
        credited[actor][t].add(r)
    out=[]
    for actor,samples in actors.items():
        target=[e for e in truth if e["actor_id"]==actor]
        row=dict(actor=actor,truth=target,arms={})
        for name,hist in (("owned",owned[actor]),("credited",credited[actor])):
            # This oracle is stronger than observable camera roles but never
            # uses roots at completely unobserved ticks.
            root={t:{"inside" if samples[t]["position_m"][1]>0 else "outside"}
                  for t,roles in hist.items() if roles and samples[t]["actor_present"]}
            for suffix,states in (("role",hist),("root",root)):
                candidates=intervals(states)
                row["arms"][name+"_"+suffix]=dict(intervals=candidates,
                    exact=compare(target,candidates),one_tick=compare(target,candidates,125))
        row["gates"]=[]
        for e in target:
            gates={}
            for role in ROLES:
                a=gate_counts([t for t,rs in owned[actor].items() if role in rs],e,role)
                b=gate_counts([t for t,rs in credited[actor].items() if role in rs],e,role)
                if eligible(b) and not eligible(a):
                    raise ValueError("credit exceeds optical gate")
                gates[role]=dict(owned=a,credited=b,cause="optical" if not eligible(a)
                                 else "perception_or_credit" if not eligible(b) else "available")
            row["gates"].append(dict(event=e,roles=gates))
        out.append(row)
    return out


def run(freeze):
    f=json.loads(freeze.read_bytes())
    if sha256_file(Path(__file__))!=f["bindings"]["helper_sha256"]:
        raise ValueError("helper differs")
    for p,h in f["bindings"]["files"].items():
        if sha256_file(Path(p))!=h:
            raise ValueError("bound input differs: "+p)
    cohort=ProductionCohort(Path(f["manifest"]),f["manifest_sha256"])
    plan={(r["group"],r["arm"]):r for r in json.loads(Path(f["plan"]).read_bytes())["rows"]
          if r["split"]=="train"}
    prior={tuple(c["key"]):c for c in json.loads(Path(f["prior"]).read_bytes())["cases"]}
    cases=[]
    for scene in cohort.scenes:
        r=plan[scene.key];p=Path(r["spec_path"])
        if sha256_file(p)!=r["spec_sha256"]:
            raise ValueError("spec differs")
        spec=json.loads(p.read_bytes())
        tape=scene.observations();audit=cohort.audit(scene);control=cohort.control(scene)
        if spec["fps"]!=8 or audit["binding"]["spec_sha256"]!=r["spec_sha256"]:
            raise ValueError("source lineage differs")
        truth=physical_events(spec,tuple(f["doorway"]))
        if truth!=r["events"] or truth!=control["truth"] or truth!=prior[scene.key]["truth"]:
            raise ValueError("physical truth differs")
        rows=scene_audit(tape,audit,spec,truth)
        cases.append(dict(key=list(scene.key),close=bool(control["close_witnesses"]),
                          old_oracle=prior[scene.key]["oracle"],truth=truth,actors=rows))
    if len(cases)!=104 or sum(len(c["truth"]) for c in cases)!=160:
        raise ValueError("scope differs")
    summary={}
    for scope in ("all","close","positive","retreat","counterflow","negative"):
        selected=[c for c in cases if scope=="all" or (scope=="close" and c["close"]) or c["key"][1]==scope]
        actors=[a for c in selected for a in c["actors"]]
        s=dict(scenes=len(selected),truths=sum(len(a["truth"]) for a in actors))
        for mode in ("owned_role","credited_role","owned_root","credited_root"):
            rr=[a["arms"][mode] for a in actors]
            s[mode]={k:{v:sum(r[k][v] for r in rr) for v in ("tp","fp","fn")} for k in ("exact","one_tick")}
            for label in ("exact","one_tick"):
                widths=[r["intervals"][j]["hi_ms"]-r["intervals"][j]["lo_ms"] for r in rr for _,j in r[label]["pairs"]]
                s[mode][label]["median_width_ms"]=statistics.median(widths) if widths else None
                s[mode][label]["max_width_ms"]=max(widths,default=None)
        s["gate_role_causes"]={r:dict(Counter(g["roles"][r]["cause"] for a in actors for g in a["gates"])) for r in ROLES}
        summary[scope]=s
    # Partition previous token failures by whether any local track grouping
    # could meet the unchanged role/time gate on the available credited rows.
    old_fail=Counter()
    for c in cases:
        gates={(g["event"]["actor_id"],g["event"]["direction"],g["event"]["timestamp_ms"]):g
               for a in c["actors"] for g in a["gates"]}
        for i,e in enumerate(c["truth"]):
            if i in c["old_oracle"]:
                continue
            causes={x["cause"] for x in gates[e["actor_id"],e["direction"],e["timestamp_ms"]]["roles"].values()}
            old_fail["optical" if "optical" in causes else "perception_or_credit" if "perception_or_credit" in causes else "track_grouping_or_assignment"]+=1
    if sum(old_fail.values())!=43:
        raise ValueError("previous miss extent differs")
    s=summary["all"]["credited_role"]["one_tick"]
    passed=s["tp"]>=140 and s["fp"]<=3 and summary["close"]["credited_role"]["one_tick"]["tp"]>=36
    result=dict(freeze_sha256=sha256_file(freeze),bindings=f["bindings"],summary=summary,
                old_token_failures=dict(old_fail),cases=cases,
                decision="role_interval_capacity_pilot_pass" if passed else "role_interval_capacity_insufficient")
    with Path(f["result_path"]).open("x",encoding="utf-8",newline="\n") as h:
        h.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(dict(summary=summary,old_token_failures=dict(old_fail),decision=result["decision"]),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--freeze",type=Path,required=True)
    run(p.parse_args().freeze)
