"""Fresh no-training gate for anonymous 16-person Passage observation capacity.

The candidate uses the exact frozen P065 exit weights. The only candidate-visible
difference is retaining ranked anonymous person tokens 9-16. Camera metadata,
top-8 tokens, entry events, settlement frames, decoder thresholds/prominence,
labels, and every model weight stay exact P065 cap-8 semantics. No optimizer,
threshold search, route identity, family filter, or learned rescue is used.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

from pipeline.passage.training.resource_policy import configure_development_environment
configure_development_environment()

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.curriculum import CurriculumCounts, build_curriculum
from pipeline.passage.training.resource_policy import exclusive_heavy_job, lower_current_process_priority
from pipeline.passage.training.runtime_replay import replay_runtime_tape
from pipeline.passage.training.source_binding import sha256_file, source_bindings

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/scene-cap16-p065-weight-v1-freeze-20261105.json"
SMOKE = ROOT / "pipeline/passage/benchmark/receipts/scene-cap16-p065-weight-v1-smoke-20261105.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/scene-cap16-p065-weight-v1-result-20261105.json"

PRODUCTION_CAPACITY = 8
CANDIDATE_CAPACITY = 16
TECHNICAL_SEED = 2026121314
PERMUTATION_ATOL = 2e-6
PROTOCOL = {
    "technical_seed": TECHNICAL_SEED,
    "dev_seed": 2026121312,
    "reserved_holdout_seed": 2026121313,
    "dev_source_counts": {
        "multi_crossing":72,"continuous_stream":24,"local_multiplicity":72,
        "handoff_robustness":8,"dense_crowd":64,"tangential_edge_transfer":16,
    },
    "source_fps": [15.0,20.0,30.0],
    "production_capacity": PRODUCTION_CAPACITY,
    "candidate_capacity": CANDIDATE_CAPACITY,
    "weights": "exact frozen P065 exit expert; no optimizer or parameter change",
    "camera_meta": "exact frozen P065 cap-8 camera metadata for both arms",
    "lifecycle_evidence": "exact frozen P065 cap-8 lifecycle tensor for both arms",
    "decoder": "exact frozen P065 thresholds/prominence and cap-8 settlement frames for both arms",
    "entry_policy": "exact frozen P065 cap-8 entry logits/events",
}
PATTERN_SELECTION = {
    "multi_crossing": ("triple_exit_close","triple_exit_staggered"),
    "local_multiplicity": ("local_double_exit","local_exit_single_confuser"),
}
POPULATION_GATE = {
    "source_worlds":160,
    "eligible_worlds_min":115,
    "exit_events_min":80,
    "multi_exit_worlds_min":15,
    "no_exit_worlds_min":4,
    "triple_close_exit_events_min":18,
    "local_double_exit_events_min":8,
    "dense_worlds_with_gt8_active_min":12,
}
ACCEPTANCE = {
    "overall_tp_gain_min":5,
    "dense_tp_gain_min":3,
    "overall_fp_nonincrease":True,
    "overall_duplicates_nonincrease":True,
    "overall_wrong_direction_nonincrease":True,
    "family_fp_fn_duplicates_wrong_direction_nonincrease":True,
    "pattern_fp_fn_duplicates_wrong_direction_nonincrease":True,
}
@dataclass(slots=True)
class PairRow:
    baseline: training.SceneCrossingExample
    candidate: training.SceneCrossingExample
    pattern: str


def _counts(values: Mapping[str,int]) -> CurriculumCounts:
    return CurriculumCounts(
        ordinary=0,crowded=0,mirrored_crowded=0,reverse_edge_negative=0,
        slow_out_and_back=0,archive_failure_per_pattern=0,
        multi_crossing=int(values["multi_crossing"]),continuous_stream=int(values["continuous_stream"]),
        local_multiplicity=int(values["local_multiplicity"]),handoff_robustness=int(values["handoff_robustness"]),
        dense_crowd=int(values["dense_crowd"]),tangential_edge_transfer=int(values["tangential_edge_transfer"]),
    )


def _selected_items(prefix: str, *, seed: int, counts: Mapping[str,int]) -> tuple[tuple[Any,...],dict[str,int]]:
    items=build_curriculum(split=f"scene-cap16-p065-weight-{prefix}",counts=_counts(counts),base_seed=int(seed))
    selected=[]; pattern_counts=Counter()
    for item in items:
        family=str(item.family); pattern=str(getattr(item.world,"pattern","unknown"))
        allowed=PATTERN_SELECTION.get(family)
        if allowed is not None and pattern not in allowed:
            continue
        pattern_counts[(family,pattern)]+=1
        selected.append(training._apply_source_fps_domain_randomization(item,PROTOCOL["source_fps"]))
    if prefix in {"train","dev"}:
        mult=2 if prefix=="train" else 1
        for key in (("multi_crossing","triple_exit_close"),("multi_crossing","triple_exit_staggered"),("local_multiplicity","local_double_exit"),("local_multiplicity","local_exit_single_confuser")):
            expected=12*mult
            if int(pattern_counts.get(key,0))!=expected:
                raise RuntimeError(f"cap16 source pattern count changed: {key}={pattern_counts.get(key,0)} expected={expected}")
    return tuple(selected),{f"{f}:{p}":int(n) for (f,p),n in sorted(pattern_counts.items())}


@contextmanager
def _capacity(capacity: int):
    old_live=int(live.MAX_PEOPLE); old_training=int(training.MAX_PEOPLE)
    live.MAX_PEOPLE=int(capacity); training.MAX_PEOPLE=int(capacity)
    try:
        yield
    finally:
        live.MAX_PEOPLE=old_live; training.MAX_PEOPLE=old_training
def _example_from_build(item: Any, build: Any, *, capacity: int) -> training.SceneCrossingExample:
    if build.tape is None:
        raise RuntimeError("cap16 world did not retain runtime tape")
    with _capacity(capacity):
        collector=training._FeatureCollector()
        replay_runtime_tape(collector,build.tape,flush_ms=0.0)
    if not collector.frames:
        raise RuntimeError("cap16 feature clock emitted no frames")
    timestamps=torch.tensor([float(frame.timestamp_ms) for frame in collector.frames],dtype=torch.float64)
    people=torch.stack([frame.people for frame in collector.frames])
    mask=torch.stack([frame.people_mask for frame in collector.frames])
    meta=torch.stack([frame.camera_meta for frame in collector.frames])
    lifecycle=torch.stack([frame.lifecycle_events if frame.lifecycle_events is not None else torch.zeros(live.LIFECYCLE_EVENT_DIM) for frame in collector.frames])
    truth=training._truth_events(item)
    labels,supervision=training._supervision_for(timestamps,meta,truth,policy=training.DEFAULT_SUPERVISION_POLICY)
    supervision=supervision.clone(); supervision[:,0,:]=0.0
    return training.SceneCrossingExample(
        world_id=str(item.world.world_id),family=str(item.family),timestamps_ms=timestamps,
        people=people,people_mask=mask,camera_meta=meta,lifecycle_events=lifecycle,
        endpoint_edges=tuple(collector.endpoint_edges),event_labels=labels,event_supervision_mask=supervision,
        truth_events=truth,observable_event_keys=frozenset(build.observable_event_keys),
    )


def _pair_for_item(item: Any, *, prove_baseline_parity: bool=False) -> PairRow:
    build=training.samples_for_world(item,start_observe_seconds=1.0)
    baseline=_example_from_build(item,build,capacity=PRODUCTION_CAPACITY)
    candidate=_example_from_build(item,build,capacity=CANDIDATE_CAPACITY)
    candidate=replace(
        candidate,
        camera_meta=baseline.camera_meta.clone(),
        lifecycle_events=baseline.lifecycle_events.clone(),
    )
    if not torch.equal(baseline.timestamps_ms,candidate.timestamps_ms):
        raise AssertionError("cap8/cap16 feature clocks differ")
    if baseline.truth_events!=candidate.truth_events or baseline.observable_event_keys!=candidate.observable_event_keys:
        raise AssertionError("cap8/cap16 truth or observability differs")
    if not torch.equal(baseline.people,candidate.people[...,:PRODUCTION_CAPACITY,:]):
        raise AssertionError("cap16 changed production top-8 person prefix")
    if not torch.equal(baseline.people_mask,candidate.people_mask[...,:PRODUCTION_CAPACITY]):
        raise AssertionError("cap16 changed production top-8 mask prefix")
    if not torch.equal(baseline.camera_meta,candidate.camera_meta):
        raise AssertionError("cap16 changed frozen P065 camera metadata semantics")
    if not torch.equal(baseline.lifecycle_events,candidate.lifecycle_events):
        raise AssertionError("cap16 changed frozen P065 lifecycle evidence")
    if not torch.equal(baseline.event_labels,candidate.event_labels):
        raise AssertionError("cap16 changed event labels")
    if not torch.equal(baseline.event_supervision_mask,candidate.event_supervision_mask):
        raise AssertionError("cap16 changed event supervision")
    if baseline.endpoint_edges!=candidate.endpoint_edges:
        raise AssertionError("cap16 changed endpoint lifecycle edges")
    if prove_baseline_parity:
        reference=training._example_for_item(item)
        for name in ("timestamps_ms","people","people_mask","camera_meta","lifecycle_events"):
            if not torch.equal(getattr(reference,name),getattr(baseline,name)):
                raise AssertionError(f"paired cap8 replay differs from production training builder: {name}")
    return PairRow(baseline=baseline,candidate=candidate,pattern=str(getattr(item.world,"pattern","unknown")))


def _build(prefix: str, *, prove_baseline_parity: bool=False) -> tuple[list[PairRow],dict[str,int]]:
    items,patterns=_selected_items(prefix,seed=int(PROTOCOL[f"{prefix}_seed"]),counts=PROTOCOL[f"{prefix}_source_counts"])
    rows=[]; started=time.perf_counter()
    for index,item in enumerate(items,start=1):
        rows.append(_pair_for_item(item,prove_baseline_parity=prove_baseline_parity and index==1))
        if index%8==0 or index==len(items):
            print(json.dumps({"phase":f"scene_cap16_p065_weight_{prefix}_build","completed":index,"total":len(items),"seconds":round(time.perf_counter()-started,3)}),flush=True)
    return rows,patterns


def _exit_truths(row: PairRow) -> list[Any]:
    return sorted((t for t in row.baseline.truth_events if str(t.direction)=="exit"),key=lambda t:float(t.timestamp_ms))


def _target_index(example: training.SceneCrossingExample, truth: Any) -> int|None:
    target=float(truth.timestamp_ms)+float(live.DECISION_DELAY_MS)
    for i,ts in enumerate(example.timestamps_ms.tolist()):
        if i>=1 and float(ts)>=target-1e-9:
            return i
    return None


def _eligibility(row: PairRow) -> tuple[bool,str|None]:
    for truth in _exit_truths(row):
        if truth.key not in row.baseline.observable_event_keys:
            return False,"unobservable_exit"
        if _target_index(row.baseline,truth) is None:
            return False,"untargetable_exit"
    return True,None


def _eligible_rows(rows: Sequence[PairRow]) -> list[PairRow]:
    return [row for row in rows if _eligibility(row)[0]]


def _population(rows: Sequence[PairRow]) -> dict[str,Any]:
    eligible=[]; reasons=Counter()
    for row in rows:
        ok,reason=_eligibility(row)
        if ok: eligible.append(row)
        else: reasons[str(reason)]+=1
    def summary(selected: Sequence[PairRow]) -> dict[str,int]:
        counts=[len(_exit_truths(r)) for r in selected]
        gt8=0
        for row in selected:
            live=row.candidate.people_mask & (row.candidate.people[...,training.BASE_PERSON_DIM]>=0.0)
            gt8+=int(bool((live.sum(dim=-1)>PRODUCTION_CAPACITY).any().item()))
        return {"worlds":len(selected),"exit_events":int(sum(counts)),"no_exit_worlds":int(sum(c==0 for c in counts)),"multi_exit_worlds":int(sum(c>=2 for c in counts)),"count3_worlds":int(sum(c>=3 for c in counts)),"worlds_with_gt8_active":gt8}
    by_family={f:summary([r for r in eligible if r.baseline.family==f]) for f in sorted({r.baseline.family for r in rows})}
    by_pattern={p:summary([r for r in eligible if r.pattern==p]) for p in sorted({r.pattern for r in rows})}
    result=summary(eligible)
    result.update({"source_worlds":len(rows),"eligible_worlds":len(eligible),"ineligible_worlds":len(rows)-len(eligible),"ineligible_reasons":dict(sorted(reasons.items())),"by_family":by_family,"by_pattern":by_pattern})
    return result



def _metric_no_regression(c: Mapping[str,Any], b: Mapping[str,Any]) -> bool:
    return (
        int(c["confusion"]["fp"])<=int(b["confusion"]["fp"])
        and int(c["confusion"]["fn"])<=int(b["confusion"]["fn"])
        and int(c["duplicates"])<=int(b["duplicates"])
        and int(c["wrong_direction"])<=int(b["wrong_direction"])
    )


def _score(rows: Sequence[PairRow], events_by_world: Mapping[str,Sequence[Any]]) -> dict[str,Any]:
    events=[]; truth=[]; observable=set(); family_by_stream={}
    for row in rows:
        events.extend(events_by_world.get(row.baseline.world_id,()))
        truth.extend(row.baseline.truth_events)
        observable.update(row.baseline.observable_event_keys)
        family_by_stream[row.baseline.world_id]=row.baseline.family
    return training._score_settled_events(
        events,truth_events=truth,observable_event_keys=observable,
        family_by_stream=family_by_stream,event_association_ms=training.DEFAULT_EVENT_ASSOCIATION_MS,
    )


def _score_groups(rows: Sequence[PairRow], events_by_world: Mapping[str,Sequence[Any]]) -> dict[str,Any]:
    out={"overall":_score(rows,events_by_world),"by_family":{},"by_pattern":{}}
    for family in sorted({r.baseline.family for r in rows}):
        out["by_family"][family]=_score([r for r in rows if r.baseline.family==family],events_by_world)
    for pattern in sorted({r.pattern for r in rows}):
        out["by_pattern"][pattern]=_score([r for r in rows if r.pattern==pattern],events_by_world)
    return out



@torch.inference_mode()
def _events_for_rows(
    base: live.SceneCrossingDirectionalModel,
    exit_model: live.SceneCrossingModel,
    rows: Sequence[PairRow],
    *,
    device: torch.device,
    thresholds,
    prominence,
    use_candidate_observation: bool,
) -> tuple[dict[str,list[Any]],dict[str,list[Any]]]:
    base=base.to(device).eval(); exit_model=exit_model.to(device).eval()
    baseline={}; candidate={}
    for row in rows:
        b_logits=base(
            row.baseline.people.unsqueeze(0).to(device),row.baseline.people_mask.unsqueeze(0).to(device),
            row.baseline.camera_meta.unsqueeze(0).to(device),row.baseline.lifecycle_events.unsqueeze(0).to(device),
        )[0].cpu()
        observed=row.candidate if use_candidate_observation else row.baseline
        x_logits=exit_model(
            observed.people.unsqueeze(0).to(device),observed.people_mask.unsqueeze(0).to(device),
            observed.camera_meta.unsqueeze(0).to(device),observed.lifecycle_events.unsqueeze(0).to(device),
        )[0].cpu()
        with _capacity(PRODUCTION_CAPACITY):
            base_events=list(training._events_for_logits(
                row.baseline,b_logits,thresholds=thresholds,peak_prominence=prominence,
            ))
        # Keep frozen P065 entry logits as counterflow/support context while
        # replacing only the exit direction. Settlement stays on the exact
        # cap-8 P065 observation contract for both arms; only model-visible
        # person-token capacity differs.
        combined=b_logits.clone(); combined[:,1,:]=x_logits[:,1,:]
        with _capacity(PRODUCTION_CAPACITY):
            learned_exit_events=list(training._events_for_logits(
                row.baseline,combined,thresholds=thresholds,peak_prominence=prominence,
            ))
        baseline[row.baseline.world_id]=base_events
        candidate[row.baseline.world_id]=sorted(
            [event for event in base_events if event.direction=="entry"]
            + [event for event in learned_exit_events if event.direction=="exit"],
            key=lambda event:(float(event.emitted_at_ms),str(event.direction),tuple(event.evidence_ids)),
        )
    return baseline,candidate



def _technical_items() -> tuple[Any,...]:
    counts={"multi_crossing":12,"continuous_stream":4,"local_multiplicity":12,"handoff_robustness":4,"dense_crowd":8,"tangential_edge_transfer":4}
    items,_=_selected_items("technical",seed=TECHNICAL_SEED,counts=counts)
    wanted={"multi_crossing","local_multiplicity","continuous_stream","handoff_robustness","tangential_edge_transfer"}
    out=[]; seen=set(); dense_seen=0
    for item in items:
        family=str(item.family)
        if family=="dense_crowd" and dense_seen<6:
            out.append(item); dense_seen+=1
        elif family in wanted and family not in seen:
            out.append(item); seen.add(family)
    if seen!=wanted or dense_seen<6:
        raise RuntimeError(f"technical smoke missing families: {sorted(wanted-seen)}")
    return tuple(out)




def _require_dev_population(pop: Mapping[str,Any]) -> dict[str,bool]:
    checks={
        "source_worlds":int(pop["source_worlds"])==int(POPULATION_GATE["source_worlds"]),
        "eligible_worlds":int(pop["eligible_worlds"])>=int(POPULATION_GATE["eligible_worlds_min"]),
        "exit_events":int(pop["exit_events"])>=int(POPULATION_GATE["exit_events_min"]),
        "multi_exit_worlds":int(pop["multi_exit_worlds"])>=int(POPULATION_GATE["multi_exit_worlds_min"]),
        "no_exit_worlds":int(pop["no_exit_worlds"])>=int(POPULATION_GATE["no_exit_worlds_min"]),
        "triple_close_exit_events":int(pop["by_pattern"].get("triple_exit_close",{}).get("exit_events",0))>=int(POPULATION_GATE["triple_close_exit_events_min"]),
        "local_double_exit_events":int(pop["by_pattern"].get("local_double_exit",{}).get("exit_events",0))>=int(POPULATION_GATE["local_double_exit_events_min"]),
        "dense_worlds_with_gt8_active":int(pop["by_family"].get("dense_crowd",{}).get("worlds_with_gt8_active",0))>=int(POPULATION_GATE["dense_worlds_with_gt8_active_min"]),
    }
    failed=[name for name,passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(f"cap16 P065-weight dev population failed frozen minimums: {failed}; population={dict(pop)}")
    return checks


def _accept(c: Mapping[str,Any], b: Mapping[str,Any]) -> dict[str,Any]:
    c_dense=c["by_family"]["dense_crowd"]
    b_dense=b["by_family"]["dense_crowd"]
    checks={
        "overall_tp_gain":int(c["overall"]["confusion"]["tp"])-int(b["overall"]["confusion"]["tp"])>=int(ACCEPTANCE["overall_tp_gain_min"]),
        "dense_tp_gain":int(c_dense["confusion"]["tp"])-int(b_dense["confusion"]["tp"])>=int(ACCEPTANCE["dense_tp_gain_min"]),
        "overall_fp":int(c["overall"]["confusion"]["fp"])<=int(b["overall"]["confusion"]["fp"]),
        "overall_duplicates":int(c["overall"]["duplicates"])<=int(b["overall"]["duplicates"]),
        "overall_wrong_direction":int(c["overall"]["wrong_direction"])<=int(b["overall"]["wrong_direction"]),
    }
    for family in ("dense_crowd","local_multiplicity","multi_crossing","continuous_stream","handoff_robustness","tangential_edge_transfer"):
        checks[f"{family}_no_regression"]=_metric_no_regression(c["by_family"][family],b["by_family"][family])
    for pattern in ("triple_exit_close","local_double_exit"):
        checks[f"{pattern}_no_regression"]=_metric_no_regression(c["by_pattern"][pattern],b["by_pattern"][pattern])
    return {
        "pass":all(checks.values()),"checks":checks,
        "overall_tp_gain":int(c["overall"]["confusion"]["tp"])-int(b["overall"]["confusion"]["tp"]),
        "dense_tp_gain":int(c_dense["confusion"]["tp"])-int(b_dense["confusion"]["tp"]),
    }


def _state_sha(model: torch.nn.Module) -> str:
    digest=hashlib.sha256()
    for key,value in sorted(model.state_dict().items()):
        v=value.detach().cpu().contiguous()
        digest.update(key.encode()); digest.update(str(v.dtype).encode()); digest.update(str(tuple(v.shape)).encode()); digest.update(v.numpy().tobytes())
    return digest.hexdigest()


def _technical_smoke() -> dict[str,Any]:
    if SMOKE.exists(): raise FileExistsError(SMOKE)
    base,_metadata,source_sha=live.load_scene_crossing_checkpoint(SOURCE)
    rows=[_pair_for_item(item,prove_baseline_parity=(i==0)) for i,item in enumerate(_technical_items())]
    exercised=[row for row in rows if bool((row.candidate.people_mask & (row.candidate.people[...,training.BASE_PERSON_DIM]>=0.0)).sum(dim=-1).gt(PRODUCTION_CAPACITY).any().item())]
    if not exercised: raise RuntimeError("cap16 technical smoke did not exercise more than eight live tokens")
    first=exercised[0].candidate
    model=base.exit_expert.eval()
    with torch.inference_mode():
        logits=model(first.people.unsqueeze(0),first.people_mask.unsqueeze(0),first.camera_meta.unsqueeze(0))[0]
        perm=torch.arange(CANDIDATE_CAPACITY-1,-1,-1)
        perm_logits=model(first.people[...,perm,:].unsqueeze(0),first.people_mask[...,perm].unsqueeze(0),first.camera_meta.unsqueeze(0))[0]
    permutation_error=float((logits-perm_logits).abs().max())
    thresholds,prominence=training._decoder_settings_from_checkpoint(SOURCE)
    baseline_events,candidate_events=_events_for_rows(base,base.exit_expert,rows[:1],device=torch.device("cpu"),thresholds=thresholds,prominence=prominence,use_candidate_observation=True)
    wid=rows[0].baseline.world_id
    baseline_entry=[(e.emitted_at_ms,e.evidence_ids) for e in baseline_events[wid] if e.direction=="entry"]
    candidate_entry=[(e.emitted_at_ms,e.evidence_ids) for e in candidate_events[wid] if e.direction=="entry"]
    result={
        "schema_version":1,"kind":"passage_scene_cap16_p065_weight_v1_smoke","date":"2026-11-05",
        "seed":TECHNICAL_SEED,"seed_disposition":"consumed_technical_only_do_not_reuse",
        "source_p065_sha256":source_sha,"helper_sha256":sha256_file(Path(__file__)),"worlds":len(rows),
        "baseline_feature_parity":True,"top8_prefix_parity":True,"camera_meta_exact":True,"lifecycle_exact":True,
        "max_live_tokens":max(int((r.candidate.people_mask & (r.candidate.people[...,training.BASE_PERSON_DIM]>=0.0)).sum(dim=-1).max().item()) for r in rows),
        "permutation_logit_max_error":permutation_error,"permutation_atol":PERMUTATION_ATOL,
        "entry_events_exact":baseline_entry==candidate_entry,"exit_state_sha256":_state_sha(base.exit_expert),"no_optimizer":True,
        "policy":"Technical-only smoke. Proves exact P065 weights can consume cap16 observations with top8/camera-meta parity and fixed entry/settlement behavior. No scientific population, training, threshold selection, holdout, reviewed-real use, runtime change, or production change.",
    }
    if permutation_error>PERMUTATION_ATOL: raise RuntimeError(f"cap16 set pooling permutation drift {permutation_error} exceeds {PERMUTATION_ATOL}")
    if not result["entry_events_exact"]: raise RuntimeError("cap16 candidate entry events diverged from P065")
    SMOKE.parent.mkdir(parents=True,exist_ok=True); SMOKE.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    return result


def _freeze_payload() -> dict[str,Any]:
    return {
        "schema_version":1,"kind":"passage_scene_cap16_p065_weight_v1_freeze","date":"2026-11-05",
        "status":"frozen_before_fresh_dev_generation","synthetic_only":True,"reviewed_real_used":False,"production_action":"none_P065_retained",
        "question":"Does pure anonymous observation capacity (tokens 9-16) improve frozen P065 materially without any training or error regression?",
        "production_baseline":{"path":str(SOURCE.relative_to(ROOT)).replace("\\","/"),"sha256":sha256_file(SOURCE)},
        "protocol":PROTOCOL,"population_gate":POPULATION_GATE,"acceptance":ACCEPTANCE,
        "technical_smoke":str(SMOKE.relative_to(ROOT)).replace("\\","/"),"technical_smoke_sha256":sha256_file(SMOKE) if SMOKE.is_file() else None,
        "technical_permutation_atol":PERMUTATION_ATOL,"helper_sha256":sha256_file(Path(__file__)),"owner_sources":source_bindings(scored_runtime_only=True),
        "single_change":"Candidate model weights are byte-for-byte frozen P065. Candidate-only input difference is retaining anonymous ranked person tokens 9-16. Camera metadata, lifecycle evidence, top8 prefix, entry events, settlement frames, labels, ranking and decoder remain cap8 P065 exact.",
        "consumed_diagnosis":"On consumed dev 2026121213, this exact no-training contrast moved 206/19/53 to 208/19/51 entirely through +2 dense TP with no FP/duplicate/direction regressions. This motivates the fresh test only and cannot qualify it.",
        "if_passes":"Only authorize a separately frozen fresh synthetic holdout on reserved seed 2026121313 using the exact same P065 weights and cap16 observation contract. Reviewed real/runtime remain later vetoes.",
        "if_fails":"Close token-capacity expansion as a practical Passage fix. Do not train, calibrate thresholds, change capacity, or tune family rules on consumed dev.",
    }


def _write_rejection(stage: str,error: Exception,**extra) -> dict[str,Any]:
    result={
        "schema_version":1,"kind":"passage_scene_cap16_p065_weight_v1_result","date":"2026-11-05",
        "decision":"reject_before_holdout","failure_stage":stage,"error":f"{type(error).__name__}: {error}",
        "synthetic_only":True,"reviewed_real_used":False,"production_action":"none_P065_retained",
        "protocol":PROTOCOL,"population_gate":POPULATION_GATE,"acceptance_contract":ACCEPTANCE,
        "helper_sha256":sha256_file(Path(__file__)),"seed_disposition":{
            f"dev_seed_{PROTOCOL['dev_seed']}":"consumed_if_generation_started_do_not_reuse",
            f"reserved_holdout_seed_{PROTOCOL['reserved_holdout_seed']}":"retired_unused_do_not_reuse",
        },**extra,
    }
    RESULT.parent.mkdir(parents=True,exist_ok=True); RESULT.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    return result


def _run() -> dict[str,Any]:
    if RESULT.exists(): raise FileExistsError(RESULT)
    if not FREEZE.is_file(): raise FileNotFoundError(FREEZE)
    freeze=json.loads(FREEZE.read_text(encoding="utf-8")); expected=_freeze_payload()
    for key in ("protocol","population_gate","acceptance","helper_sha256","owner_sources","technical_smoke_sha256"):
        if freeze.get(key)!=expected.get(key): raise RuntimeError(f"cap16 P065-weight freeze mismatch: {key}")
    smoke=json.loads(SMOKE.read_text(encoding="utf-8"))
    if smoke.get("seed")!=TECHNICAL_SEED or smoke.get("helper_sha256")!=expected["helper_sha256"]: raise RuntimeError("cap16 P065-weight technical smoke does not match helper")
    base,metadata,source_sha=live.load_scene_crossing_checkpoint(SOURCE)
    if source_sha!=freeze["production_baseline"]["sha256"]: raise RuntimeError("P065 changed after cap16 P065-weight freeze")
    initial_state=_state_sha(base.exit_expert); thresholds,prominence=training._decoder_settings_from_checkpoint(SOURCE)
    stage="dev_population"; rows=[]; population=None
    try:
        owners=source_bindings(scored_runtime_only=True)
        with exclusive_heavy_job(ROOT,action="scene-cap16-p065-weight-v1"):
            rows,patterns=_build("dev",prove_baseline_parity=True)
            population=_population(rows); population_checks=_require_dev_population(population)
            stage="independent_dev"; eligible=_eligible_rows(rows); device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
            baseline_events,candidate_events=_events_for_rows(base,base.exit_expert,eligible,device=device,thresholds=thresholds,prominence=prominence,use_candidate_observation=True)
            baseline=_score_groups(eligible,baseline_events); candidate=_score_groups(eligible,candidate_events); acceptance=_accept(candidate,baseline)
            if _state_sha(base.exit_expert)!=initial_state: raise RuntimeError("frozen P065 exit weights changed during capacity gate")
            if source_bindings(scored_runtime_only=True)!=owners: raise RuntimeError("Passage scored sources changed during cap16 P065-weight gate")
    except Exception as error:
        return _write_rejection(stage,error,dev_population=population)
    result={
        "schema_version":1,"kind":"passage_scene_cap16_p065_weight_v1_result","date":"2026-11-05",
        "decision":"eligible_for_fresh_synthetic_holdout" if acceptance["pass"] else "reject_before_holdout",
        "synthetic_only":True,"reviewed_real_used":False,"production_action":"none_P065_retained",
        "source_p065_sha256":source_sha,"exit_state_sha256":initial_state,"production_thresholds_unchanged":metadata["thresholds"],
        "protocol":PROTOCOL,"population_gate":population_checks,"dev_population":population,"dev_pattern_population":patterns,
        "acceptance":acceptance,"baseline_dev":baseline,"candidate_dev":candidate,"helper_sha256":sha256_file(Path(__file__)),"checkpoint":None,
        "seed_disposition":{f"dev_seed_{PROTOCOL['dev_seed']}":"consumed_do_not_reuse",f"reserved_holdout_seed_{PROTOCOL['reserved_holdout_seed']}":"reserved_only_if_dev_passes_otherwise_retired_do_not_reuse"},
        "policy":"Fresh one-way no-training synthetic capacity gate. Frozen P065 weights, thresholds, camera metadata, settlement and entry events remain exact; only anonymous person tokens 9-16 are added to candidate model input. No optimizer, calibration, holdout, reviewed-real replay, runtime change, or production change occurred.",
    }
    RESULT.parent.mkdir(parents=True,exist_ok=True); RESULT.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    return result


def main(argv: Sequence[str]|None=None) -> None:
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--technical-smoke",action="store_true"); parser.add_argument("--freeze-payload",action="store_true")
    args=parser.parse_args(argv); lower_current_process_priority()
    if args.technical_smoke: print(json.dumps(_technical_smoke(),indent=2,sort_keys=True)); return
    if args.freeze_payload: print(json.dumps(_freeze_payload(),indent=2,sort_keys=True)); return
    result=_run(); print(json.dumps({"decision":result["decision"],"acceptance":result.get("acceptance"),"result":str(RESULT)},indent=2,sort_keys=True))


if __name__=="__main__": main()
