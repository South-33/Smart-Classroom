"""Measure the actual pre-TrackTrack production detector seam.

The rendered tape runner applies the production person-row policy before
recording detector rows. Pose enriches, rather than rejects, tracks. No
live-runtime ROI gate is applied in this rendered runner. All actor credit
and the union of detector/track evidence are privileged diagnostics only.
"""
from collections import Counter, defaultdict
import argparse
import json
from pathlib import Path
import time

from pipeline.passage.benchmark.mask_observations import source_rows
from pipeline.passage.benchmark.track_audit_snapshot import audit_credit
from pipeline.passage.experiment.transfer_feasibility.observed_transition_intervals import intervals,compare
from pipeline.passage.experiment.transfer_feasibility.p065_rendered_control import digest_source,publish
from pipeline.passage.experiment.transfer_feasibility.production_cohort import ProductionCohort
from pipeline.passage.training import rendered_observation as rendered
from pipeline.passage.training.source_binding import sha256_file


def canonical_geometry(tape):
    """Exact boxes/clock and local continuity, independent of allocated ID values."""
    ids={}
    rows=[]
    for r in tape.observations:
        key=r["slot_id"],r["local_track_id"]
        if key not in ids:
            ids[key]=len(ids)
        rows.append((r["slot_id"],r["camera_role"],r["frame_index"],r["timestamp_ms"],
                     ids[key],tuple(r["bbox"]),tuple(r["frame_size"])))
    return rows


def raw_rows(stats):
    rows=[]
    for role in ("inside","outside"):
        timeline=stats["roles"][role]["raw_detector_timeline"]
        if [r["frame_index"] for r in timeline]!=list(range(89)):
            raise ValueError("incomplete detector clock")
        for frame in timeline:
            for r in frame["candidates"]:
                if r["class_id"]!=0:
                    raise ValueError("unexpected non-person row")
                rows.append(dict(camera_role=role,frame_index=frame["frame_index"],
                                 bbox=r["bbox_px"],confidence=r["confidence"]))
    return rows


def histories(rows,credits):
    out=defaultdict(lambda:defaultdict(set))
    for row,actor in zip(rows,credits,strict=True):
        if actor is not None:
            out[actor][row["frame_index"]].add(row["camera_role"])
    return out


def audit(tape,raw,boxes,truth):
    tc=audit_credit(tape.observations,boxes)
    rc=audit_credit(raw,boxes)
    tracked=histories(tape.observations,tc)
    detected=histories(raw,rc)
    actors=sorted({b["actor_id"] for b in boxes})
    result=[]
    for actor in actors:
        target=[e for e in truth if e["actor_id"]==actor]
        tr=tracked[actor]; dr=detected[actor]
        union={t:tr.get(t,set())|dr.get(t,set()) for t in set(tr)|set(dr)}
        arms={}
        for name,h in (("tracked",tr),("detector",dr),("union",union)):
            pred=intervals(h)
            arms[name]=dict(intervals=pred,score=compare(target,pred,125))
        counts={}
        for role in ("inside","outside"):
            visible=[b for b in boxes if b["actor_id"]==actor and b["role"]==role and b["bbox"] is not None]
            hits=[r for r,a in zip(raw,rc,strict=True) if a==actor and r["camera_role"]==role]
            times={r["frame_index"] for r in hits}
            high={r["frame_index"] for r in hits if r["confidence"]>=.25}
            new={r["frame_index"] for r in hits if r["confidence"]>=.30}
            starts=sorted(t for t in new if {t+1,t+2}<=high)
            counts[role]=dict(owned_ticks=len(visible),detector_ticks=len(times),
                tracked_ticks=sum(role in rs for rs in tr.values()),high_ticks=len(high),new_ticks=len(new),
                three_high_starts=starts,visible_boxes=[b["bbox"] for b in visible],
                detector_hits=hits)
        result.append(dict(actor=actor,truth=target,arms=arms,roles=counts))
    return result,tc


def run(freeze):
    f=json.loads(freeze.read_bytes()); h=sha256_file(freeze)
    if sha256_file(Path(__file__))!=f["bindings"]["helper_sha256"]:
        raise ValueError("helper differs")
    for path,sha in f["bindings"]["files"].items():
        if sha256_file(Path(path))!=sha:
            raise ValueError("bound file differs: "+path)
    production,*artifacts=rendered._model_paths()
    if digest_source()!=f["runtime_source_sha256"] or [sha256_file(p) for p in artifacts]!=f["artifact_sha256"]:
        raise ValueError("runtime/model differs")
    cohort=ProductionCohort(Path(f["manifest"]),f["manifest_sha256"])
    plan={(r["group"],r["arm"]):r for r in json.loads(Path(f["plan"]).read_bytes())["rows"] if r["split"]=="train"}
    old={tuple(c["key"]):c for c in json.loads(Path(f["prior"]).read_bytes())["cases"]}
    missing=json.loads(Path(f["missing"]).read_bytes())["rows"]
    targets={(tuple(r["key"]),r["truth"]["actor_id"]):r for r in missing if r["category"]=="missing_credited_role"}
    families={k[0][0] for k in targets}
    keys={s.key for s in cohort.scenes if s.key[0] in families}
    if len(targets)!=14 or len(families)!=6 or keys!={tuple(k) for k in f["keys"]} or len(keys)!=18:
        raise ValueError("scope differs")
    cases=[]
    for scene in cohort.scenes:
        if scene.key not in keys:
            continue
        start=time.perf_counter()
        spec_row=plan[scene.key]
        spec_path=Path(spec_row["spec_path"])
        if sha256_file(spec_path)!=spec_row["spec_sha256"]:
            raise ValueError("spec differs")
        source=cohort.audit(scene)
        binding=dict(freeze_sha256=h,key=list(scene.key),source_sha256=source["binding"]["source_sha256"],
                     tape_sha256=scene.tape_sha256)
        out=Path(f["output"])/("-".join(scene.key)+".json")
        if out.exists():
            saved=json.loads(out.read_bytes())
            if saved["binding"]!=binding:
                raise ValueError("checkpoint differs")
        else:
            original=scene.observations(); control=cohort.control(scene)
            folder=Path(json.loads(spec_path.read_bytes())["output_dir"])
            source_rows(folder,binding["source_sha256"])
            manifest=json.loads((folder/"render-manifest.json").read_bytes())
            if manifest["spec_sha256"]!=spec_row["spec_sha256"] or manifest["fps"]!=8 or manifest["source_frames"]!=89:
                raise ValueError("source clock differs")
            tape,stats=rendered._production_tape(output_dir=folder,manifest=manifest,production=production)
            if tape.camera_samples!=original.camera_samples or canonical_geometry(tape)!=canonical_geometry(original):
                raise ValueError("replayed tracked box/continuity parity differs: "+str(scene.key))
            raw=raw_rows(stats)
            rows,credits=audit(tape,raw,source["boxes"],control["truth"])
            if credits!=source["credits"]:
                raise ValueError("replayed credit differs")
            prior={a["actor"]:a for a in old[scene.key]["actors"]}
            for a in rows:
                if a["arms"]["tracked"]["score"]!=prior[a["actor"]]["arms"]["credited_role"]["one_tick"]:
                    raise ValueError("previous interval parity differs")
            saved=dict(binding=binding,actors=rows,stats=stats,raw=raw,seconds=time.perf_counter()-start)
            publish(out,saved)
        cases.append(dict(**saved,checkpoint_path=out.as_posix(),checkpoint_sha256=sha256_file(out)))
        print("/".join(scene.key),"raw",len(saved["raw"]), "seconds",round(saved["seconds"],2),flush=True)
    if digest_source()!=f["runtime_source_sha256"] or [sha256_file(p) for p in artifacts]!=f["artifact_sha256"]:
        raise ValueError("runtime/model changed")
    summary={}
    for arm in ("all","positive","retreat","counterflow"):
        rows=[a for c in cases if arm=="all" or c["binding"]["key"][1]==arm for a in c["actors"]]
        summary[arm]={m:{k:sum(a["arms"][m]["score"][k] for a in rows) for k in ("tp","fp","fn")}
                      for m in ("tracked","detector","union")}
    outcomes=[]
    for c in cases:
        for a in c["actors"]:
            key=tuple(c["binding"]["key"]),a["actor"]
            if key not in targets:
                continue
            t=targets[key]
            role,=t["absent_credited_roles"]
            r=a["roles"][role]
            if r["tracked_ticks"]!=0 or r["owned_ticks"]!=t["counts"][role]["owned"] or a["truth"]!=[t["truth"]]:
                raise ValueError("target parity differs")
            outcomes.append(dict(key=list(key[0]),actor=key[1],role=role,
                owned_ticks=r["owned_ticks"],detector_ticks=r["detector_ticks"],high_ticks=r["high_ticks"],
                new_ticks=r["new_ticks"],three_high_starts=r["three_high_starts"],
                recovered=a["arms"]["union"]["score"]["tp"]==1))
    if len(outcomes)!=14:
        raise ValueError("target count differs")
    summary["targets"]=dict(total=14,any_detector=sum(r["detector_ticks"]>0 for r in outcomes),
        any_high=sum(r["high_ticks"]>0 for r in outcomes),any_three_high=sum(bool(r["three_high_starts"]) for r in outcomes),
        recovered=sum(r["recovered"] for r in outcomes))
    # Target scope is six families, not a whole-cohort result.
    s=summary["all"]
    passed=summary["targets"]["recovered"]>=6 and s["union"]["fp"]<=s["tracked"]["fp"]+3 and s["union"]["tp"]>=s["tracked"]["tp"]+6
    result=dict(freeze_sha256=h,bindings=f["bindings"],summary=summary,targets=outcomes,cases=cases,
                decision="pretracker_evidence_capacity_pass" if passed else "pretracker_evidence_capacity_insufficient")
    with Path(f["result_path"]).open("x",encoding="utf-8",newline="\n") as h:
        h.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(dict(summary=summary,targets=outcomes,decision=result["decision"]),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--freeze",type=Path,required=True)
    run(p.parse_args().freeze)
