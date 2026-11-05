"""Fresh synthetic gate for a frozen P065 pooled-context delta branch.

P065 stays authoritative. Every P065 parameter, entry logit, exit-primary logit,
camera/lifecycle feature, top-8 person token, decoder threshold and settlement
frame stays exact. The branch reads only the difference between the frozen P065
exit expert's anonymous per-frame pooled context with exact top-8 tokens and the
same pooled context with slots 9-16 included. This preserves the installed
sum/mean/max/learned-set interaction with the top-8 scene while remaining zero
when no extra token is present. The branch uses P065's 127-tick temporal horizon,
learns timing from the installed exit-primary heatmap, and can only add bounded
probability mass to exit overflow through probability-OR. It cannot suppress P065.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import random
import time
import traceback
from typing import Any, Mapping, Sequence

from pipeline.passage.training.resource_policy import configure_development_environment
configure_development_environment()

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from pipeline.passage import scene_crossing as live
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.curriculum import CurriculumCounts, build_curriculum
from pipeline.passage.training.resource_policy import exclusive_heavy_job, lower_current_process_priority
from pipeline.passage.training.runtime_replay import replay_runtime_tape
from pipeline.passage.training.source_binding import sha256_file, source_bindings

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/scene-cap16-pooled-context-delta-v1-freeze-20261105.json"
SMOKE = ROOT / "pipeline/passage/benchmark/receipts/scene-cap16-pooled-context-delta-v1-smoke-20261105.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/scene-cap16-pooled-context-delta-v1-result-20261105.json"
CHECKPOINT = ROOT / "pipeline/passage/output/tmp/scene-cap16-pooled-context-delta-v1-20261105.pt"
RUN_STATE = ROOT / "pipeline/passage/benchmark/receipts/scene-cap16-pooled-context-delta-v1-run-state-20261105.json"

PRODUCTION_CAPACITY = 8
CANDIDATE_CAPACITY = 16
TECHNICAL_SEED = 2026122022
PERMUTATION_ATOL = 2e-6
PROTOCOL = {
    "technical_seed": TECHNICAL_SEED,
    "train_seed": 2026122012,
    "dev_seed": 2026122013,
    "model_seed": 2026122014,
    "reserved_holdout_seed": 2026122015,
    "train_source_counts": {
        "multi_crossing":144,"continuous_stream":24,"local_multiplicity":144,
        "handoff_robustness":8,"dense_crowd":96,"tangential_edge_transfer":16,
    },
    "dev_source_counts": {
        "multi_crossing":72,"continuous_stream":24,"local_multiplicity":72,
        "handoff_robustness":8,"dense_crowd":64,"tangential_edge_transfer":16,
    },
    "source_fps": [15.0,20.0,30.0],
    "production_capacity": PRODUCTION_CAPACITY,
    "candidate_capacity": CANDIDATE_CAPACITY,
    "fit_fraction":0.8,
    "epochs":32,
    "batch_size":16,
    "learning_rate":8e-4,
    "weight_decay":1e-4,
    "grad_clip_norm":2.0,
    "branch_hidden":64,
    "branch_dilations":[1,2,4,8,16,32],
    "tail_history_steps":127,
    "tail_history_ms":6300.0,
    "representation":"frozen P065 exit-expert pooled-context delta: cap16 minus exact cap8 before temporal blocks",
    "merge":"primary-targeted bounded probability-OR into exit overflow only",
    "camera_lifecycle":"exact frozen P065 cap-8 metadata/lifecycle for both arms",
    "decoder":"exact frozen P065 thresholds/prominence and cap-8 settlement frames",
    "entry_primary":"exact frozen P065 final entry events and exit-primary logits; installed joint exit settlement remains unchanged",
}
PATTERN_SELECTION = {
    "multi_crossing": ("triple_exit_close","triple_exit_staggered"),
    "local_multiplicity": ("local_double_exit","local_exit_single_confuser"),
}
POPULATION_GATE = {
    "train_source_worlds":240,"dev_source_worlds":160,
    "train_eligible_worlds_min":180,"dev_eligible_worlds_min":115,
    "train_exit_events_min":140,"dev_exit_events_min":80,
    "train_multi_exit_worlds_min":30,"dev_multi_exit_worlds_min":15,
    "train_no_exit_worlds_min":8,"dev_no_exit_worlds_min":4,
    "train_triple_close_exit_events_min":36,"dev_triple_close_exit_events_min":18,
    "train_local_double_exit_events_min":24,"dev_local_double_exit_events_min":8,
    "train_dense_worlds_with_gt8_active_min":20,"dev_dense_worlds_with_gt8_active_min":12,
    "train_tail_history_primary_positive_centers_min":8,"dev_tail_history_primary_positive_centers_min":3,
    "fit_eligible_worlds_min":135,"validation_eligible_worlds_min":30,
    "fit_tail_history_primary_positive_centers_min":6,"validation_tail_history_primary_positive_centers_min":1,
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
CONTEXT_DIM = live.JOINT_DIM


def _write_run_state(stage: str, **extra: Any) -> None:
    """Durably record which fresh seed/stage has started before expensive work."""

    payload = {
        "schema_version": 1,
        "kind": "passage_scene_cap16_pooled_context_delta_v1_run_state",
        "date": "2026-11-05",
        "stage": str(stage),
        "helper_sha256": sha256_file(Path(__file__)),
        "train_seed": int(PROTOCOL["train_seed"]),
        "dev_seed": int(PROTOCOL["dev_seed"]),
        "model_seed": int(PROTOCOL["model_seed"]),
        "reserved_holdout_seed": int(PROTOCOL["reserved_holdout_seed"]),
        **extra,
    }
    RUN_STATE.parent.mkdir(parents=True, exist_ok=True)
    temporary = RUN_STATE.with_suffix(RUN_STATE.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\r\n", encoding="utf-8")
    json.loads(temporary.read_text(encoding="utf-8"))
    temporary.replace(RUN_STATE)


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
    items=build_curriculum(split=f"scene-cap16-extra-targeted-overflow-{prefix}",counts=_counts(counts),base_seed=int(seed))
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
                raise RuntimeError(f"extra-token source pattern count changed: {key}={pattern_counts.get(key,0)} expected={expected}")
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
            print(json.dumps({"phase":f"scene_cap16_extra_targeted_overflow_{prefix}_build","completed":index,"total":len(items),"seconds":round(time.perf_counter()-started,3)}),flush=True)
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


def _tail_active(row: PairRow) -> torch.Tensor:
    return row.candidate.people_mask[...,PRODUCTION_CAPACITY:CANDIDATE_CAPACITY].any(dim=(-1,-2))


def _tail_history_active(active: torch.Tensor) -> torch.Tensor:
    """Keep a causal tail-presence gate for exactly the branch receptive field."""

    if active.ndim < 1:
        raise ValueError("tail activity must have a time dimension")
    steps=int(PROTOCOL["tail_history_steps"])
    if steps < 1:
        raise ValueError("tail_history_steps must be positive")
    shape=active.shape
    value=active.to(torch.float32).reshape(-1,1,shape[-1])
    value=F.pad(value,(steps-1,0))
    value=F.max_pool1d(value,kernel_size=steps,stride=1)
    return value.reshape(shape)>0.0


def _population(rows: Sequence[PairRow]) -> dict[str,Any]:
    eligible=[]; reasons=Counter()
    for row in rows:
        ok,reason=_eligibility(row)
        if ok: eligible.append(row)
        else: reasons[str(reason)]+=1
    def summary(selected: Sequence[PairRow]) -> dict[str,int]:
        counts=[len(_exit_truths(r)) for r in selected]
        gt8=0; tail_ticks=0; history_ticks=0; primary_centers=0
        for row in selected:
            current_active=_tail_active(row)
            history_active=_tail_history_active(current_active)
            gt8+=int(bool(current_active.any().item()))
            tail_ticks+=int(current_active.sum().item())
            history_ticks+=int(history_active.sum().item())
            target=row.baseline.event_labels[:,1,0]>=1.0-1e-6
            supervised=row.baseline.event_supervision_mask[:,1,0]>0.0
            primary_centers+=int((target & supervised & history_active).sum().item())
        return {
            "worlds":len(selected),"exit_events":int(sum(counts)),
            "no_exit_worlds":int(sum(c==0 for c in counts)),
            "multi_exit_worlds":int(sum(c>=2 for c in counts)),
            "count3_worlds":int(sum(c>=3 for c in counts)),
            "worlds_with_gt8_active":gt8,"tail_active_ticks":tail_ticks,
            "tail_history_active_ticks":history_ticks,
            "tail_history_primary_positive_centers":primary_centers,
        }
    by_family={f:summary([r for r in eligible if r.baseline.family==f]) for f in sorted({r.baseline.family for r in rows})}
    by_pattern={p:summary([r for r in eligible if r.pattern==p]) for p in sorted({r.pattern for r in rows})}
    result=summary(eligible)
    result.update({"source_worlds":len(rows),"eligible_worlds":len(eligible),"ineligible_worlds":len(rows)-len(eligible),"ineligible_reasons":dict(sorted(reasons.items())),"by_family":by_family,"by_pattern":by_pattern})
    return result


def _split_fit_validation(rows: Sequence[PairRow]) -> tuple[list[PairRow],list[PairRow]]:
    groups: dict[tuple[str,str,int],list[PairRow]]=defaultdict(list)
    for row in _eligible_rows(rows):
        groups[(row.baseline.family,row.pattern,min(3,len(_exit_truths(row))))].append(row)
    fit=[]; validation=[]; validation_fraction=1.0-float(PROTOCOL["fit_fraction"])
    for key in sorted(groups):
        ordered=sorted(groups[key],key=lambda r:hashlib.sha256(r.baseline.world_id.encode()).hexdigest())
        if len(ordered)==1:
            fit.extend(ordered); continue
        n=max(1,min(len(ordered)-1,int(round(len(ordered)*validation_fraction))))
        validation.extend(ordered[:n]); fit.extend(ordered[n:])
    if not fit or not validation:
        raise RuntimeError("extra-token branch split produced empty partition")
    return fit,validation


def _gate_value(pop: Mapping[str,Any], name: str) -> int:
    if name=="source_worlds": return int(pop["source_worlds"])
    if name=="eligible_worlds": return int(pop["eligible_worlds"])
    if name in {"exit_events","multi_exit_worlds","no_exit_worlds","tail_history_primary_positive_centers"}: return int(pop[name])
    if name=="triple_close_exit_events": return int(pop["by_pattern"].get("triple_exit_close",{}).get("exit_events",0))
    if name=="local_double_exit_events": return int(pop["by_pattern"].get("local_double_exit",{}).get("exit_events",0))
    if name=="dense_worlds_with_gt8_active": return int(pop["by_family"].get("dense_crowd",{}).get("worlds_with_gt8_active",0))
    raise KeyError(name)


def _require_population(prefix: str, pop: Mapping[str,Any]) -> dict[str,bool]:
    checks={}
    for suffix in ("source_worlds","eligible_worlds","exit_events","multi_exit_worlds","no_exit_worlds","triple_close_exit_events","local_double_exit_events","dense_worlds_with_gt8_active","tail_history_primary_positive_centers"):
        exact=f"{prefix}_{suffix}"
        minimum=f"{exact}_min"
        if exact in POPULATION_GATE:
            checks[suffix]=_gate_value(pop,suffix)==int(POPULATION_GATE[exact])
        elif minimum in POPULATION_GATE:
            checks[suffix]=_gate_value(pop,suffix)>=int(POPULATION_GATE[minimum])
    failed=[name for name,passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(f"extra-token {prefix} population failed frozen minimums: {failed}; population={dict(pop)}")
    return checks


@dataclass(slots=True)
class EncodedRow:
    row: PairRow
    summary: torch.Tensor
    active: torch.Tensor
    base_primary: torch.Tensor
    target: torch.Tensor
    supervision: torch.Tensor


def _pooled_context_delta(
    exit_expert: live.SceneCrossingModel,
    baseline_people: torch.Tensor,
    baseline_mask: torch.Tensor,
    candidate_people: torch.Tensor,
    candidate_mask: torch.Tensor,
    camera_meta: torch.Tensor,
) -> torch.Tensor:
    """Return only the frozen P065 scene-context change caused by slots 9-16."""

    baseline_encoded=exit_expert.person(baseline_people)
    candidate_encoded=exit_expert.person(candidate_people)
    baseline_context=exit_expert._pool_frame(baseline_encoded,baseline_mask,camera_meta)
    candidate_context=exit_expert._pool_frame(candidate_encoded,candidate_mask,camera_meta)
    return candidate_context-baseline_context


@torch.no_grad()
def _encode_rows(base: live.SceneCrossingDirectionalModel, rows: Sequence[PairRow], *, device: torch.device, phase: str) -> list[EncodedRow]:
    base=base.to(device).eval(); base.requires_grad_(False)
    output=[]; started=time.perf_counter()
    for index,row in enumerate(rows,start=1):
        b_logits=base(
            row.baseline.people.unsqueeze(0).to(device),row.baseline.people_mask.unsqueeze(0).to(device),
            row.baseline.camera_meta.unsqueeze(0).to(device),row.baseline.lifecycle_events.unsqueeze(0).to(device),
        )[0,:,1,0].cpu()
        baseline_people=row.baseline.people.to(device)
        baseline_mask=row.baseline.people_mask.to(device)
        candidate_people=row.candidate.people.to(device)
        candidate_mask=row.candidate.people_mask.to(device)
        camera_meta=row.baseline.camera_meta.to(device)
        summary=_pooled_context_delta(
            base.exit_expert,baseline_people,baseline_mask,candidate_people,candidate_mask,camera_meta,
        ).cpu()
        tail_mask=candidate_mask[...,PRODUCTION_CAPACITY:CANDIDATE_CAPACITY]
        current_active=tail_mask.any(dim=(-1,-2)).cpu()
        active=_tail_history_active(current_active)
        output.append(EncodedRow(
            row=row,summary=summary,active=active,base_primary=b_logits,
            target=row.baseline.event_labels[:,1,0].clone(),
            supervision=row.baseline.event_supervision_mask[:,1,0].clone()*active.to(torch.float32),
        ))
        if index%16==0 or index==len(rows):
            print(json.dumps({"phase":f"extra_token_encode_{phase}","completed":index,"total":len(rows),"seconds":round(time.perf_counter()-started,3)}),flush=True)
    return output


class _EncodedDataset(Dataset):
    def __init__(self, rows: Sequence[EncodedRow]) -> None: self.rows=tuple(rows)
    def __len__(self) -> int: return len(self.rows)
    def __getitem__(self,index: int) -> EncodedRow: return self.rows[index]


def _collate_encoded(rows: Sequence[EncodedRow]):
    n=max(int(r.summary.shape[0]) for r in rows); b=len(rows)
    summary=torch.zeros((b,n,CONTEXT_DIM),dtype=torch.float32)
    active=torch.zeros((b,n),dtype=torch.bool)
    base=torch.zeros((b,n),dtype=torch.float32)
    target=torch.zeros((b,n),dtype=torch.float32)
    supervision=torch.zeros((b,n),dtype=torch.float32)
    for i,row in enumerate(rows):
        length=int(row.summary.shape[0])
        summary[i,:length]=row.summary; active[i,:length]=row.active
        base[i,:length]=row.base_primary; target[i,:length]=row.target
        supervision[i,:length]=row.supervision
    return summary,active,base,target,supervision


class PooledContextDeltaBranch(nn.Module):
    def __init__(self) -> None:
        super().__init__(); hidden=int(PROTOCOL["branch_hidden"])
        self.frame=nn.Sequential(nn.Linear(CONTEXT_DIM,hidden),nn.ReLU())
        self.temporal=nn.ModuleList(live.CausalConvBlock(hidden,int(d)) for d in PROTOCOL["branch_dilations"])
        self.head=nn.Linear(hidden,1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)

    def forward(self, summary: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        value=self.frame(summary).transpose(1,2)
        for block in self.temporal: value=block(value)
        raw=self.head(value.transpose(1,2)).squeeze(-1)
        centered=2.0*torch.sigmoid(raw)-1.0
        hard=torch.maximum(centered,torch.zeros_like(centered))
        # Preserve the exact one-sided forward contract while keeping the
        # latent margin trainable after it moves below zero. V2 used the hard
        # maximum directly, so a negative latent score could become a dead
        # region with no gradient back toward a useful supplement.
        extra=centered+(hard-centered).detach()
        return extra*active.to(extra.dtype)


def _combine_overflow(base_logit: torch.Tensor, extra_probability: torch.Tensor) -> torch.Tensor:
    # Probability-OR in logit space:
    #   logit(1 - (1-sigmoid(z)) * (1-q))
    # = z + log1p(q * exp(-z)) - log1p(-q)
    # This is exactly ``z`` at q=0 without a value-dependent ``where`` that
    # would sever the branch gradient at its required zero initialization.
    q=extra_probability.clamp(max=1.0-1e-6)
    return base_logit + torch.log1p(q*torch.exp(-base_logit)) - torch.log1p(-q)


def _positive_weight(rows: Sequence[EncodedRow]) -> torch.Tensor:
    positives=torch.tensor(1.0,dtype=torch.float64)
    supervised=torch.tensor(2.0,dtype=torch.float64)
    for row in rows:
        positives+=(row.target*row.supervision).sum(dtype=torch.float64)
        supervised+=row.supervision.sum(dtype=torch.float64)
    negatives=supervised-positives
    return torch.sqrt(negatives/positives).clamp(min=1.0,max=18.0).to(torch.float32)


@torch.inference_mode()
def _encoded_loss(branch: PooledContextDeltaBranch, rows: Sequence[EncodedRow], *, positive_weight: torch.Tensor, device: torch.device) -> float:
    branch.eval()
    loader=DataLoader(_EncodedDataset(rows),batch_size=int(PROTOCOL["batch_size"]),shuffle=False,collate_fn=_collate_encoded)
    total=0.0; count=0
    for summary,active,base,target,supervision in loader:
        summary=summary.to(device); active=active.to(device); base=base.to(device)
        target=target.to(device); supervision=supervision.to(device)
        extra=branch(summary,active); combined=_combine_overflow(base,extra)
        loss=training._event_focal_loss(combined,target,positive_weights=positive_weight.to(device),supervision_mask=supervision)
        n=int(supervision.sum().item()); total+=float(loss.item())*n; count+=n
    return total/max(1,count)


def _train_branch(fit: Sequence[EncodedRow], validation: Sequence[EncodedRow], *, device: torch.device) -> tuple[PooledContextDeltaBranch,int,float,list[dict[str,Any]]]:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    seed=int(PROTOCOL["model_seed"]); torch.manual_seed(seed); random.seed(seed)
    if device.type=="cuda":
        torch.cuda.manual_seed_all(seed); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    branch=PooledContextDeltaBranch().to(device); weight=_positive_weight(fit).to(device)
    optimizer=torch.optim.AdamW(branch.parameters(),lr=float(PROTOCOL["learning_rate"]),weight_decay=float(PROTOCOL["weight_decay"]))
    loader=DataLoader(_EncodedDataset(fit),batch_size=int(PROTOCOL["batch_size"]),shuffle=True,collate_fn=_collate_encoded,generator=torch.Generator().manual_seed(seed),pin_memory=device.type=="cuda")
    best_epoch=0; best_loss=_encoded_loss(branch,validation,positive_weight=weight,device=device)
    best_state={k:v.detach().cpu().clone() for k,v in branch.state_dict().items()}
    history=[{"epoch":0,"validation_loss":best_loss}]
    print(json.dumps({"phase":"extra_token_train_initial","validation_loss":best_loss,"positive_weight":float(weight.cpu()),"trainable_parameters":sum(p.numel() for p in branch.parameters())}),flush=True)
    for epoch in range(1,int(PROTOCOL["epochs"])+1):
        branch.train(); loss_sum=0.0; supervised_sum=0
        for summary,active,base,target,supervision in loader:
            summary=summary.to(device); active=active.to(device); base=base.to(device)
            target=target.to(device); supervision=supervision.to(device)
            extra=branch(summary,active); combined=_combine_overflow(base,extra)
            loss=training._event_focal_loss(combined,target,positive_weights=weight,supervision_mask=supervision)
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(branch.parameters(),float(PROTOCOL["grad_clip_norm"])); optimizer.step()
            n=int(supervision.sum().item()); loss_sum+=float(loss.item())*n; supervised_sum+=n
        validation_loss=_encoded_loss(branch,validation,positive_weight=weight,device=device)
        train_loss=loss_sum/max(1,supervised_sum)
        history.append({"epoch":epoch,"train_loss":train_loss,"validation_loss":validation_loss})
        if validation_loss<best_loss-1e-12:
            best_epoch=epoch; best_loss=validation_loss
            best_state={k:v.detach().cpu().clone() for k,v in branch.state_dict().items()}
        print(json.dumps({"phase":"extra_token_train_epoch","epoch":epoch,"train_loss":train_loss,"validation_loss":validation_loss,"best_epoch":best_epoch,"best_validation_loss":best_loss}),flush=True)
    branch.load_state_dict(best_state)
    return branch.eval(),best_epoch,best_loss,history


def _branch_state_sha(branch: nn.Module) -> str:
    digest=hashlib.sha256()
    for key,value in sorted(branch.state_dict().items()):
        v=value.detach().cpu().contiguous()
        digest.update(key.encode()); digest.update(str(v.dtype).encode()); digest.update(str(tuple(v.shape)).encode()); digest.update(v.numpy().tobytes())
    return digest.hexdigest()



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
def _events_with_branch(
    base: live.SceneCrossingDirectionalModel,
    branch: PooledContextDeltaBranch,
    rows: Sequence[PairRow],
    *,
    device: torch.device,
    thresholds,
    prominence,
) -> tuple[dict[str,list[Any]],dict[str,list[Any]]]:
    base=base.to(device).eval(); branch=branch.to(device).eval()
    baseline={}; candidate={}
    for row in rows:
        b_logits=base(
            row.baseline.people.unsqueeze(0).to(device),row.baseline.people_mask.unsqueeze(0).to(device),
            row.baseline.camera_meta.unsqueeze(0).to(device),row.baseline.lifecycle_events.unsqueeze(0).to(device),
        )[0]
        baseline_people=row.baseline.people.to(device)
        baseline_mask=row.baseline.people_mask.to(device)
        candidate_people=row.candidate.people.to(device)
        candidate_mask=row.candidate.people_mask.to(device)
        camera_meta=row.baseline.camera_meta.to(device)
        summary=_pooled_context_delta(
            base.exit_expert,baseline_people,baseline_mask,candidate_people,candidate_mask,camera_meta,
        ).unsqueeze(0)
        tail_mask=candidate_mask[...,PRODUCTION_CAPACITY:CANDIDATE_CAPACITY]
        current_active=tail_mask.any(dim=(-1,-2)).unsqueeze(0)
        active=_tail_history_active(current_active)
        extra=branch(summary,active)[0]
        combined=b_logits.clone()
        combined[:,1,1]=_combine_overflow(b_logits[:,1,1],extra)
        with _capacity(PRODUCTION_CAPACITY):
            base_events=list(training._events_for_logits(
                row.baseline,b_logits.cpu(),thresholds=thresholds,peak_prominence=prominence,
            ))
            learned_exit_events=list(training._events_for_logits(
                row.baseline,combined.cpu(),thresholds=thresholds,peak_prominence=prominence,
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
    with exclusive_heavy_job(ROOT,action="scene-cap16-pooled-context-delta-v1-smoke"):
        return _technical_smoke_locked()


def _technical_smoke_locked() -> dict[str,Any]:
    base,_metadata,source_sha=live.load_scene_crossing_checkpoint(SOURCE)
    base.requires_grad_(False)
    source_state=_state_sha(base)
    rows=[_pair_for_item(item,prove_baseline_parity=(i==0)) for i,item in enumerate(_technical_items())]
    exercised=[row for row in rows if bool(_tail_active(row).any().item())]
    if not exercised: raise RuntimeError("extra-token smoke did not exercise tail tokens")
    row=exercised[0]
    baseline_people=row.baseline.people
    baseline_mask=row.baseline.people_mask
    candidate_people=row.candidate.people
    candidate_mask=row.candidate.people_mask
    camera_meta=row.baseline.camera_meta
    tail_people=candidate_people[...,PRODUCTION_CAPACITY:CANDIDATE_CAPACITY,:]
    tail_mask=row.candidate.people_mask[...,PRODUCTION_CAPACITY:CANDIDATE_CAPACITY]
    with torch.no_grad():
        summary=_pooled_context_delta(
            base.exit_expert,baseline_people,baseline_mask,candidate_people,candidate_mask,camera_meta,
        )
        perm=torch.arange(CANDIDATE_CAPACITY-PRODUCTION_CAPACITY-1,-1,-1)
        permuted_people=candidate_people.clone()
        permuted_mask=candidate_mask.clone()
        permuted_people[...,PRODUCTION_CAPACITY:CANDIDATE_CAPACITY,:]=tail_people[...,perm,:]
        permuted_mask[...,PRODUCTION_CAPACITY:CANDIDATE_CAPACITY]=tail_mask[...,perm]
        permuted=_pooled_context_delta(
            base.exit_expert,baseline_people,baseline_mask,permuted_people,permuted_mask,camera_meta,
        )
        padded_people=torch.zeros_like(candidate_people)
        padded_mask=torch.zeros_like(candidate_mask)
        padded_people[...,:PRODUCTION_CAPACITY,:]=baseline_people
        padded_mask[...,:PRODUCTION_CAPACITY]=baseline_mask
        no_tail_delta=_pooled_context_delta(
            base.exit_expert,baseline_people,baseline_mask,padded_people,padded_mask,camera_meta,
        )
    permutation_error=float((summary-permuted).abs().max())
    no_tail_context_delta_max=float(no_tail_delta.abs().max())
    current_active=tail_mask.any(dim=(-1,-2))
    active_context_delta_max=float(summary[current_active].abs().max()) if bool(current_active.any().item()) else 0.0
    branch=PooledContextDeltaBranch()
    history_active=_tail_history_active(current_active.unsqueeze(0))
    zero_extra=branch(summary.unsqueeze(0),history_active)
    zero_max=float(zero_extra.detach().abs().max())
    history_steps=int(PROTOCOL["tail_history_steps"])
    history_probe=_tail_history_active(torch.tensor([[True]+[False]*history_steps],dtype=torch.bool))
    history_persistence_ok=bool(history_probe[0,:history_steps].all().item() and not bool(history_probe[0,history_steps].item()))
    empty_history_ok=not bool(_tail_history_active(torch.zeros((1,40),dtype=torch.bool)).any().item())
    forced_summary=torch.ones((1,1,CONTEXT_DIM))
    forced_active=torch.ones((1,1),dtype=torch.bool)
    forced_base=torch.tensor([[-1.0]])
    forced_target=torch.ones((1,1))
    forced_mask=torch.ones((1,1))
    forced_extra=branch(forced_summary,forced_active)
    forced_combined=_combine_overflow(forced_base,forced_extra)
    forced_loss=training._event_focal_loss(forced_combined,forced_target,positive_weights=torch.tensor(1.0),supervision_mask=forced_mask)
    branch.zero_grad(set_to_none=True); forced_loss.backward()
    gradient=sum(float(parameter.grad.abs().sum()) for parameter in branch.parameters() if parameter.grad is not None)
    recovery_branch=PooledContextDeltaBranch()
    with torch.no_grad():
        recovery_branch.head.bias.fill_(-1.0)
    recovery_extra=recovery_branch(forced_summary,forced_active)
    recovery_zero_max=float(recovery_extra.detach().abs().max())
    recovery_combined=_combine_overflow(forced_base,recovery_extra)
    recovery_loss=training._event_focal_loss(recovery_combined,forced_target,positive_weights=torch.tensor(1.0),supervision_mask=forced_mask)
    recovery_branch.zero_grad(set_to_none=True); recovery_loss.backward()
    recovery_gradient=sum(float(parameter.grad.abs().sum()) for parameter in recovery_branch.parameters() if parameter.grad is not None)
    recovery_bias_gradient=float(recovery_branch.head.bias.grad.item())
    empty_active=torch.zeros((1,3),dtype=torch.bool)
    empty_summary=torch.randn((1,3,CONTEXT_DIM))
    empty_extra=branch(empty_summary,empty_active)
    base_logits=torch.tensor([[0.2,-0.4,1.0]])
    identity_error=float((_combine_overflow(base_logits,empty_extra)-base_logits).abs().max())
    lane_probe=torch.tensor([
        [[-0.2,0.3],[0.1,-0.4]],
        [[0.5,-0.6],[-0.7,0.8]],
    ],dtype=torch.float32)
    lane_changed=lane_probe.clone()
    lane_changed[:,1,1]=_combine_overflow(lane_probe[:,1,1],torch.full((2,),0.25))
    entry_lane_exact=bool(torch.equal(lane_changed[:,0,:],lane_probe[:,0,:]))
    primary_logit_exact=bool(torch.equal(lane_changed[:,1,0],lane_probe[:,1,0]))
    overflow_increased=bool((lane_changed[:,1,1]>lane_probe[:,1,1]).all().item())
    thresholds,prominence=training._decoder_settings_from_checkpoint(SOURCE)
    encoded_probe=_encode_rows(base,rows[:1],device=torch.device("cpu"),phase="technical")
    with torch.no_grad():
        probe_logits=base(
            rows[0].baseline.people.unsqueeze(0),
            rows[0].baseline.people_mask.unsqueeze(0),
            rows[0].baseline.camera_meta.unsqueeze(0),
            rows[0].baseline.lifecycle_events.unsqueeze(0),
        )[0]
    training_reference_primary_exact=bool(torch.equal(encoded_probe[0].base_primary,probe_logits[:,1,0].cpu()))
    training_target_primary_exact=bool(torch.equal(encoded_probe[0].target,rows[0].baseline.event_labels[:,1,0]))
    baseline_events,candidate_events=_events_with_branch(base,PooledContextDeltaBranch(),rows[:1],device=torch.device("cpu"),thresholds=thresholds,prominence=prominence)
    wid=rows[0].baseline.world_id
    result={
        "schema_version":1,"kind":"passage_scene_cap16_pooled_context_delta_v1_smoke","date":"2026-11-05",
        "seed":TECHNICAL_SEED,"seed_disposition":"consumed_technical_only_do_not_reuse",
        "source_p065_sha256":source_sha,"helper_sha256":sha256_file(Path(__file__)),"worlds":len(rows),
        "feature_parity":True,"top8_camera_lifecycle_parity":True,
        "pooled_context_permutation_max_error":permutation_error,"permutation_atol":PERMUTATION_ATOL,
        "no_tail_pooled_context_delta_max":no_tail_context_delta_max,
        "active_tail_pooled_context_delta_max":active_context_delta_max,
        "zero_initialized_extra_max":zero_max,"tail_empty_identity_logit_max_error":identity_error,
        "tail_history_steps":int(PROTOCOL["tail_history_steps"]),
        "tail_history_persistence_ok":history_persistence_ok,
        "tail_history_empty_ok":empty_history_ok,
        "entry_lane_exact_under_forced_overflow_supplement":entry_lane_exact,
        "exit_primary_logit_exact_under_forced_overflow_supplement":primary_logit_exact,
        "exit_overflow_strictly_increases_under_forced_supplement":overflow_increased,
        "training_reference_primary_exact":training_reference_primary_exact,
        "training_target_primary_exact":training_target_primary_exact,
        "runtime_emission_lane":"exit_overflow",
        "forced_positive_gradient_l1":gradient,
        "negative_latent_forward_extra_max":recovery_zero_max,
        "negative_latent_positive_target_gradient_l1":recovery_gradient,
        "negative_latent_positive_target_bias_gradient":recovery_bias_gradient,
        "initial_events_exact":baseline_events[wid]==candidate_events[wid],
        "source_state_sha256":source_state,
        "policy":"Technical-only smoke. Proves the frozen P065 cap16-minus-cap8 pooled-context delta is permutation invariant, exactly zero when slots 9-16 are empty, nonzero when extra-token context is exercised, and uses the exact 127-tick causal history. Also proves exact-zero one-sided forward behavior, live straight-through recovery gradient from a deliberately negative latent score, primary-targeted bounded probability-OR into exit overflow, exact entry/primary preservation, P065 event parity at initialization, and unchanged source weights. No scientific population, optimization, holdout or reviewed-real use.",
    }
    if permutation_error>PERMUTATION_ATOL: raise RuntimeError(f"pooled-context permutation drift {permutation_error} exceeds {PERMUTATION_ATOL}")
    if no_tail_context_delta_max!=0.0: raise RuntimeError(f"pooled-context delta is not exact zero without tail tokens: {no_tail_context_delta_max}")
    if active_context_delta_max<=0.0: raise RuntimeError("pooled-context delta did not react to active tail tokens")
    if zero_max!=0.0 or identity_error!=0.0: raise RuntimeError("extra-token branch is not exact-zero/identity at initialization")
    if not history_persistence_ok or not empty_history_ok: raise RuntimeError("extra-token causal history gate is incorrect")
    if not entry_lane_exact or not primary_logit_exact or not overflow_increased: raise RuntimeError("targeted overflow supplement changed a frozen lane or failed to increase overflow")
    if not training_reference_primary_exact or not training_target_primary_exact: raise RuntimeError("targeted overflow training is not bound to frozen P065 primary evidence/target")
    if gradient<=0.0: raise RuntimeError("extra-token zero initialization has no useful gradient")
    if recovery_zero_max!=0.0 or recovery_gradient<=0.0 or recovery_bias_gradient>=0.0:
        raise RuntimeError("negative latent score cannot recover toward a positive supplement")
    if not result["initial_events_exact"]: raise RuntimeError("zero-initialized branch changed P065 events")
    if _state_sha(base)!=source_state: raise RuntimeError("technical smoke changed P065 state")
    SMOKE.parent.mkdir(parents=True,exist_ok=True); SMOKE.write_text(json.dumps(result,indent=2,sort_keys=True)+"\r\n",encoding="utf-8")
    return result


def _freeze_payload() -> dict[str,Any]:
    return {
        "schema_version":1,"kind":"passage_scene_cap16_pooled_context_delta_v1_freeze","date":"2026-11-05",
        "status":"frozen_before_fresh_train_or_dev_generation","synthetic_only":True,"reviewed_real_used":False,"production_action":"none_P065_retained",
        "question":"Can the frozen P065 cap16-minus-cap8 pooled exit-context delta disambiguate useful slots-9-16 evidence well enough to recover dense exits through overflow without adding false/duplicate events?",
        "production_baseline":{"path":str(SOURCE.relative_to(ROOT)).replace("\\","/"),"sha256":sha256_file(SOURCE)},
        "protocol":PROTOCOL,"population_gate":POPULATION_GATE,"acceptance":ACCEPTANCE,
        "technical_smoke":str(SMOKE.relative_to(ROOT)).replace("\\","/"),"technical_smoke_sha256":sha256_file(SMOKE) if SMOKE.is_file() else None,
        "technical_permutation_atol":PERMUTATION_ATOL,"helper_sha256":sha256_file(Path(__file__)),"owner_sources":source_bindings(scored_runtime_only=True),
        "architecture":"Freeze every P065 parameter. For each frame, run the frozen exit expert's installed person encoder plus sum/mean/max/learned-set pooling and camera/joint projection once on exact cap8 input and once on the same top-8 plus slots 9-16. Feed only the resulting 96-D joint-context difference to one 64-D frame projection, causal dilations 1/2/4/8/16/32 and one scalar head. This is the only representation change from targeted-overflow V3; it lets the supplement observe how extra tokens perturb the installed pooled scene context rather than summarizing the tail alone. The branch receptive field/activity gate remains exactly 127 model ticks. Forward probability remains exactly max(2*sigmoid(raw)-1,0) with the V3 straight-through recovery gradient.",
        "merge":"Only exit-overflow logits may increase: bounded probability OR with frozen P065 overflow. Final entry events and exit-primary logits stay exact; joint exit settlement remains installed and may expose duplicates/competition, which the strict dev veto must catch. No base probability can decrease, and sequences with no extra-token history are bit-exact P065.",
        "loss":"Use the installed exit-primary heatmap as the only timing target. During fitting, add the nonnegative branch probability to the frozen P065 primary logit so already-strong primary evidence naturally needs less supplement; at runtime the same learned branch probability is routed only into overflow and primary remains exact. Supervision is masked to ticks whose exact 127-tick causal branch history contains extra-token activity. Positive weighting uses the same sqrt(negative/positive), clamp 1..18 recipe on fit rows. No residual labels, P065-event matching, family filter or base-threshold gate defines the target.",
        "selection":"Generate and preflight fresh train and independent dev before optimization. Deterministically split eligible train by family/pattern/exit-count. Select epoch only by internal validation primary-targeted overflow focal loss with epoch 0 eligible. Score independent dev once after selection; no threshold, merge, branch-size or history search.",
        "execution_provenance":"After the heavy-job lock is acquired, atomically write a run-state receipt before each fresh generation/training/scoring stage. A pre-existing run-state blocks rerun so a killed process cannot silently reuse an indeterminate seed. Frozen population-floor failures are scientific reject_before_holdout results; unexpected runtime/infrastructure faults are execution_aborted results with traceback. Lock-acquisition conflicts do not write scientific result receipts.",
        "prior_evidence":"Targeted-overflow V3 gave the tail-only representation a real optimization test: epoch 19 improved internal validation from 0.0285113 to 0.0168782, but independent dev gained only one TP while adding three FP and three duplicates, all in dense crowd/dense_double_exit. The problem is therefore ambiguity/ownership, not absence of extra-token signal. This pooled-context gate keeps target, optimizer, straight-through floor, horizon, merge and acceptance fixed and changes only the branch representation.",
        "prior_representation_failure":{"protocol":"scene-cap16-extra-targeted-overflow-v3","train_seed":2026121912,"dev_seed":2026121913,"model_seed":2026121914,"result":"pipeline/passage/benchmark/receipts/scene-cap16-extra-targeted-overflow-v3-result-20261105.json","selected_epoch":19,"overall_tp_gain":1,"dense_tp_gain":1,"overall_fp_delta":3,"overall_duplicate_delta":3},
        "if_passes":"Save only the small branch and authorize a separately frozen fresh synthetic holdout on reserved 2026122015. Reviewed real/runtime remain later vetoes.",
        "if_fails":"Close slots-9-16 overflow supplementation. Do not tune the context-delta construction, straight-through gate, OR merge, overflow threshold, branch size, history, family weights or consumed dev, and do not spawn another output-ownership variant from this line.",
    }


def _scientific_rejection(error: Exception) -> bool:
    return isinstance(error, RuntimeError) and "population failed frozen minimums" in str(error)


def _seed_disposition(stage: str) -> dict[str,str]:
    dev_started = stage != "train_population"
    model_started = stage in {"training", "independent_dev"}
    return {
        f"train_seed_{PROTOCOL['train_seed']}": "consumed_do_not_reuse",
        f"dev_seed_{PROTOCOL['dev_seed']}": "consumed_do_not_reuse" if dev_started else "retired_unused_do_not_reuse",
        f"model_seed_{PROTOCOL['model_seed']}": "consumed_do_not_reuse" if model_started else "retired_unused_do_not_reuse",
        f"reserved_holdout_seed_{PROTOCOL['reserved_holdout_seed']}": "retired_unused_do_not_reuse",
    }


def _write_failure(stage: str,error: Exception,traceback_text: str,**extra) -> dict[str,Any]:
    decision = "reject_before_holdout" if _scientific_rejection(error) else "execution_aborted"
    result={
        "schema_version":1,"kind":"passage_scene_cap16_pooled_context_delta_v1_result","date":"2026-11-05",
        "decision":decision,"failure_stage":stage,"error":f"{type(error).__name__}: {error}",
        "traceback":traceback_text,
        "synthetic_only":True,"reviewed_real_used":False,"production_action":"none_P065_retained",
        "protocol":PROTOCOL,"population_gate":POPULATION_GATE,"acceptance_contract":ACCEPTANCE,
        "helper_sha256":sha256_file(Path(__file__)),"checkpoint":None,"seed_disposition":_seed_disposition(stage),**extra,
    }
    RESULT.parent.mkdir(parents=True,exist_ok=True); RESULT.write_text(json.dumps(result,indent=2,sort_keys=True)+"\r\n",encoding="utf-8")
    return result


def _write_freeze() -> dict[str,Any]:
    if FREEZE.exists(): raise FileExistsError(FREEZE)
    if not SMOKE.is_file(): raise FileNotFoundError(SMOKE)
    payload=_freeze_payload()
    smoke=json.loads(SMOKE.read_text(encoding="utf-8"))
    if smoke.get("helper_sha256")!=payload["helper_sha256"] or smoke.get("seed")!=TECHNICAL_SEED:
        raise RuntimeError("technical smoke does not bind the current helper")
    temporary=FREEZE.with_suffix(FREEZE.suffix+".tmp")
    FREEZE.parent.mkdir(parents=True,exist_ok=True)
    temporary.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\r\n",encoding="utf-8")
    parsed=json.loads(temporary.read_text(encoding="utf-8"))
    if parsed!=payload: raise RuntimeError("freeze round-trip validation failed")
    temporary.replace(FREEZE)
    return payload


def _run() -> dict[str,Any]:
    if RESULT.exists(): raise FileExistsError(RESULT)
    if CHECKPOINT.exists(): raise FileExistsError(CHECKPOINT)
    if RUN_STATE.exists(): raise FileExistsError(f"existing run-state requires provenance review before rerun: {RUN_STATE}")
    if not FREEZE.is_file(): raise FileNotFoundError(FREEZE)
    freeze=json.loads(FREEZE.read_text(encoding="utf-8")); expected=_freeze_payload()
    for key in ("protocol","population_gate","acceptance","helper_sha256","owner_sources","technical_smoke_sha256","architecture","merge","loss","selection","execution_provenance"):
        if freeze.get(key)!=expected.get(key): raise RuntimeError(f"extra-token freeze mismatch: {key}")
    smoke=json.loads(SMOKE.read_text(encoding="utf-8"))
    if smoke.get("seed")!=TECHNICAL_SEED or smoke.get("helper_sha256")!=expected["helper_sha256"]: raise RuntimeError("extra-token technical smoke does not match helper")
    base,metadata,source_sha=live.load_scene_crossing_checkpoint(SOURCE); base.requires_grad_(False)
    if source_sha!=freeze["production_baseline"]["sha256"]: raise RuntimeError("P065 changed after extra-token freeze")
    initial_state=_state_sha(base); thresholds,prominence=training._decoder_settings_from_checkpoint(SOURCE)
    stage="train_population"; train_pop=dev_pop=fit_pop=validation_pop=None
    science_started=False
    try:
        owners=source_bindings(scored_runtime_only=True)
        with exclusive_heavy_job(ROOT,action="scene-cap16-pooled-context-delta-v1"):
            _write_run_state("train_generation_started",source_p065_sha256=source_sha)
            science_started=True
            train_rows,train_patterns=_build("train",prove_baseline_parity=True)
            train_pop=_population(train_rows); train_checks=_require_population("train",train_pop)
            _write_run_state("train_population_complete",eligible_worlds=int(train_pop["eligible_worlds"]),exit_events=int(train_pop["exit_events"]),target_centers=int(train_pop["tail_history_primary_positive_centers"]))
            stage="dev_population"
            _write_run_state("dev_generation_started")
            dev_rows,dev_patterns=_build("dev",prove_baseline_parity=True)
            dev_pop=_population(dev_rows); dev_checks=_require_population("dev",dev_pop)
            _write_run_state("dev_population_complete",eligible_worlds=int(dev_pop["eligible_worlds"]),exit_events=int(dev_pop["exit_events"]),target_centers=int(dev_pop["tail_history_primary_positive_centers"]))
            fit_rows,validation_rows=_split_fit_validation(train_rows)
            fit_pop=_population(fit_rows); validation_pop=_population(validation_rows)
            fit_checks=_require_population("fit",fit_pop); validation_checks=_require_population("validation",validation_pop)
            device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
            stage="encoding"
            _write_run_state("encoding_started")
            fit_encoded=_encode_rows(base,fit_rows,device=device,phase="fit")
            validation_encoded=_encode_rows(base,validation_rows,device=device,phase="validation")
            stage="training"
            _write_run_state("training_started")
            branch,best_epoch,best_loss,history=_train_branch(fit_encoded,validation_encoded,device=device)
            stage="independent_dev"
            _write_run_state("independent_dev_started",selected_epoch=int(best_epoch),selected_validation_loss=float(best_loss))
            eligible=_eligible_rows(dev_rows)
            baseline_events,candidate_events=_events_with_branch(base,branch,eligible,device=device,thresholds=thresholds,prominence=prominence)
            baseline=_score_groups(eligible,baseline_events); candidate=_score_groups(eligible,candidate_events); acceptance=_accept(candidate,baseline)
            if _state_sha(base)!=initial_state: raise RuntimeError("frozen P065 state changed during extra-token gate")
            if source_bindings(scored_runtime_only=True)!=owners: raise RuntimeError("Passage scored sources changed during extra-token gate")
    except Exception as error:
        if not science_started:
            raise
        trace=traceback.format_exc()
        decision="reject_before_holdout" if _scientific_rejection(error) else "execution_aborted"
        _write_run_state(decision,failure_stage=stage,error=f"{type(error).__name__}: {error}",traceback=trace)
        return _write_failure(stage,error,trace,train_population=train_pop,dev_population=dev_pop,fit_population=fit_pop,validation_population=validation_pop)
    checkpoint=None
    if acceptance["pass"]:
        CHECKPOINT.parent.mkdir(parents=True,exist_ok=True)
        torch.save({"kind":"passage_scene_cap16_pooled_context_delta_v1_branch","branch_state":branch.state_dict(),"branch_state_sha256":_branch_state_sha(branch),"source_p065_sha256":source_sha,"helper_sha256":sha256_file(Path(__file__)),"protocol":PROTOCOL,"selected_epoch":best_epoch},CHECKPOINT)
        checkpoint={"path":str(CHECKPOINT.relative_to(ROOT)).replace("\\","/"),"sha256":sha256_file(CHECKPOINT),"branch_state_sha256":_branch_state_sha(branch)}
    result={
        "schema_version":1,"kind":"passage_scene_cap16_pooled_context_delta_v1_result","date":"2026-11-05",
        "decision":"eligible_for_fresh_synthetic_holdout" if acceptance["pass"] else "reject_before_holdout",
        "synthetic_only":True,"reviewed_real_used":False,"production_action":"none_P065_retained",
        "source_p065_sha256":source_sha,"source_state_sha256":initial_state,"production_thresholds_unchanged":metadata["thresholds"],
        "protocol":PROTOCOL,"population_gate":{"train":train_checks,"dev":dev_checks,"fit":fit_checks,"validation":validation_checks},
        "train_population":train_pop,"dev_population":dev_pop,"fit_population":fit_pop,"validation_population":validation_pop,
        "train_pattern_population":train_patterns,"dev_pattern_population":dev_patterns,
        "selected_epoch":best_epoch,"selected_validation_loss":best_loss,"training_history":history,"branch_state_sha256":_branch_state_sha(branch),
        "acceptance":acceptance,"baseline_dev":baseline,"candidate_dev":candidate,"helper_sha256":sha256_file(Path(__file__)),"checkpoint":checkpoint,
        "seed_disposition":{f"train_seed_{PROTOCOL['train_seed']}":"consumed_do_not_reuse",f"dev_seed_{PROTOCOL['dev_seed']}":"consumed_do_not_reuse",f"model_seed_{PROTOCOL['model_seed']}":"consumed_do_not_reuse",f"reserved_holdout_seed_{PROTOCOL['reserved_holdout_seed']}":"reserved_only_if_dev_passes_otherwise_retired_do_not_reuse"},
        "policy":"Fresh synthetic branch gate. P065 weights, final entry events and exit-primary logits stay frozen; anonymous extra-token evidence learns primary timing but can only add bounded probability to exit-overflow under the installed joint settlement. No threshold calibration, holdout, reviewed-real replay, runtime change or production change occurred.",
    }
    RESULT.parent.mkdir(parents=True,exist_ok=True); RESULT.write_text(json.dumps(result,indent=2,sort_keys=True)+"\r\n",encoding="utf-8")
    _write_run_state("completed",decision=result["decision"],selected_epoch=int(best_epoch),selected_validation_loss=float(best_loss))
    return result


def main(argv: Sequence[str]|None=None) -> None:
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--technical-smoke",action="store_true"); parser.add_argument("--freeze-payload",action="store_true"); parser.add_argument("--write-freeze",action="store_true")
    args=parser.parse_args(argv); lower_current_process_priority()
    if args.technical_smoke: print(json.dumps(_technical_smoke(),indent=2,sort_keys=True)); return
    if args.freeze_payload: print(json.dumps(_freeze_payload(),indent=2,sort_keys=True)); return
    if args.write_freeze:
        payload=_write_freeze()
        print(json.dumps({"freeze":str(FREEZE),"helper_sha256":payload["helper_sha256"],"technical_smoke_sha256":payload["technical_smoke_sha256"]},indent=2,sort_keys=True))
        return
    result=_run(); print(json.dumps({"decision":result["decision"],"selected_epoch":result.get("selected_epoch"),"acceptance":result.get("acceptance"),"result":str(RESULT)},indent=2,sort_keys=True))


if __name__=="__main__": main()
