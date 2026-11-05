"""Paired synthetic diagnosis of source-fragment history length for sparse exits."""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from typing import Any, Mapping

from pipeline.passage.training.resource_policy import configure_development_environment
configure_development_environment()

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.training import curriculum, scene_crossing as training
from pipeline.passage.training.resource_policy import exclusive_heavy_job, initialize_cpu_worker, recommended_dataset_workers
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.train import _match_events_to_truth
from pipeline.passage.training.worlds import truth_for_crowded_world

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/subject-fragment-horizon-reproduction-v2-freeze-20261106.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/subject-fragment-horizon-reproduction-v2-result-20261106.json"
PROTOCOL = {
    "seed": 2026123901,
    "split": "subject-fragment-horizon-reproduction-v2",
    "handoff_worlds": 128,
    "arms": {"fragment_1500ms": 1500.0, "fragment_1300ms": 1300.0, "fragment_900ms": 900.0, "fragment_600ms": 600.0},
    "source_fps": [15.0, 20.0, 30.0],
    "device": "cuda",
}
PATTERNS = ("fragmented_exit_handoff", "inside_fragmented_retreat_negative")
SOURCE_PATHS = (
    "pipeline/passage/features.py", "pipeline/passage/scene_crossing.py", "pipeline/passage/settlement.py",
    "pipeline/passage/training/crowded_worlds.py", "pipeline/passage/training/curriculum.py",
    "pipeline/passage/training/physical_worlds.py", "pipeline/passage/training/runtime_replay.py",
    "pipeline/passage/training/runtime_tape.py", "pipeline/passage/training/scene_crossing.py",
    "pipeline/passage/training/synthetic.py", "pipeline/passage/training/train.py", "pipeline/tracking/tracktrack.yaml",
)


def _write(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(dict(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    json.loads(tmp.read_text(encoding="utf-8")); tmp.replace(path)


def _source_hashes(): return {p: sha256_file(ROOT / p) for p in SOURCE_PATHS}


def _source_model():
    model, meta, digest = live.load_scene_crossing_checkpoint(SOURCE)
    if not isinstance(model, live.SceneCrossingDirectionalModel): raise TypeError("directional P065 required")
    return model, meta, digest


def _base_items():
    values = {name: 0 for name in curriculum.CurriculumCounts.__dataclass_fields__}
    values["handoff_robustness"] = int(PROTOCOL["handoff_worlds"])
    items = curriculum.build_curriculum(
        split=str(PROTOCOL["split"]), counts=curriculum.CurriculumCounts(**values), base_seed=int(PROTOCOL["seed"])
    )
    return [item for item in items if getattr(item.world, "pattern", None) in PATTERNS]


def _custom_item(item, visible_fragment_ms: float):
    world = item.world
    actor = world.actors[0]
    duration_ms = float(actor.end_ms - actor.start_ms)
    if world.pattern == "fragmented_exit_handoff":
        truth = truth_for_crowded_world(world)
        if len(truth) != 1 or str(truth[0].direction) != "exit": raise RuntimeError("fragmented positive truth changed")
        anchor_ms = float(truth[0].timestamp_ms)
    else:
        anchor_ms = float(actor.start_ms) + 0.5 * duration_ms
    rng = random.Random(int(world.seed) ^ 0xB815A)
    retirement_blackout_ms = rng.uniform(1750.0, 1900.0)
    blackout_end_ms = anchor_ms - float(visible_fragment_ms)
    blackout_start_ms = blackout_end_ms - retirement_blackout_ms
    start = (blackout_start_ms - float(actor.start_ms)) / duration_ms
    end = (blackout_end_ms - float(actor.start_ms)) / duration_ms
    anchor = (anchor_ms - float(actor.start_ms)) / duration_ms
    if not (0.0 < start < end < anchor < 1.0):
        raise RuntimeError(f"fragment arm escaped pre-handoff interval: {world.world_id} {visible_fragment_ms}")
    blackouts = (("inside", actor.actor_id, start, end),)
    if world.pattern == "inside_fragmented_retreat_negative":
        blackouts = (("outside", actor.actor_id, 0.0, 1.0), *blackouts)
    options = {
        "camera": {"randomize_geometry": 0.0},
        "detector": dict(curriculum._ISOLATED_FRAGMENTATION_DETECTOR),
        "visibility": {"forced_actor_blackout_progress": blackouts},
    }
    return replace(item, observation_options=options)


def _items_for_arms():
    base = _base_items()
    if len(base) != 32:
        raise RuntimeError(f"expected 32 matched subject-fragment worlds, got {len(base)}")
    output = []
    for arm, visible_ms in PROTOCOL["arms"].items():
        for item in base:
            # Rebuild every arm from the same world and the same deterministic
            # retirement gap.  The only observer variable is the visible
            # source-fragment duration before the handoff/pseudo-handoff.
            current = _custom_item(item, float(visible_ms))
            current = training._apply_source_fps_domain_randomization(current, tuple(PROTOCOL["source_fps"]))
            output.append((arm, current))
    return output


def _build():
    tagged = _items_for_arms()
    fn = partial(training._example_for_item, supervision_policy=training.DEFAULT_SUPERVISION_POLICY, retain_retired_tracklets=False)
    items = [item for _arm, item in tagged]
    workers = recommended_dataset_workers()
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=initialize_cpu_worker) as ex:
            examples = list(ex.map(fn, items, chunksize=1))
    else:
        examples = list(map(fn, items))
    return [(tagged[i][0], tagged[i][1], examples[i]) for i in range(len(tagged))]


def _quant(values: list[float]):
    if not values: return {"min": None, "p50": None, "p95": None, "max": None}
    x=torch.tensor(values,dtype=torch.float64)
    return {"min":float(x.min()),"p50":float(torch.quantile(x,.5)),"p95":float(torch.quantile(x,.95)),"max":float(x.max())}


def freeze():
    if FREEZE.exists() or RESULT.exists(): raise RuntimeError("fragment-horizon artifacts already exist")
    _m,meta,digest=_source_model()
    payload={
        "schema_version":1,"kind":"passage_subject_fragment_horizon_reproduction_v2_freeze","date":"2026-11-06",
        "status":"frozen_before_fresh_synthetic_generation","protocol":PROTOCOL,
        "question":"Does shortening only the respawned source fragment across P065's existing 1250/750 ms motion horizons create low-score fragmented exits while the matched fragmented-retreat negative stays safe?",
        "comparison_contract":"Same fresh physical subject-fragment worlds in every observer arm. For a given world, every arm uses the same deterministic retirement blackout and source FPS; only the time between source respawn and the handoff/pseudo-handoff anchor changes. Positive and negative differ only by crossing versus matched retreat physics.",
        "interpretation_rule":"A useful reconstruction arm must create at least four observable positive settled misses with all exit lanes below loaded thresholds, while producing at most one settled exit across matched negatives. Arms diagnose a synthetic information boundary only; they do not select model thresholds or reviewed-real parameters.",
        "source_p065":{"path":str(SOURCE.relative_to(ROOT)),"sha256":digest},"source_thresholds":meta["thresholds"],
        "source_peak_prominence":float(meta["architecture"]["peak_prominence"]),"owner_sources":_source_hashes(),
        "reviewed_real_used":False,"production_action":"none_P065_retained","helper_sha256":sha256_file(Path(__file__)),
    }
    _write(FREEZE,payload); return payload


def _require_freeze():
    f=json.loads(FREEZE.read_text())
    if f["helper_sha256"]!=sha256_file(Path(__file__)) or f["owner_sources"]!=_source_hashes() or f["source_p065"]["sha256"]!=sha256_file(SOURCE):
        raise RuntimeError("fragment-horizon freeze binding changed")
    return f


def run():
    frozen=_require_freeze()
    if RESULT.exists(): raise RuntimeError("fragment-horizon seed already consumed")
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required")
    device=torch.device("cuda")
    with exclusive_heavy_job(ROOT,action="subject-fragment-horizon-reproduction-v2"):
        rows=_build()
        model,meta,digest=_source_model(); model=model.to(device).eval()
        thresholds=tuple(tuple(float(v) for v in row) for row in meta["thresholds"]); prominence=float(meta["architecture"]["peak_prominence"])
        exit_idx=live.DIRECTIONS.index("exit"); exit_thresholds=torch.tensor(thresholds[exit_idx],dtype=torch.float32)
        summaries={}
        detail=[]
        for arm in PROTOCOL["arms"]:
            arm_rows=[(item,ex) for a,item,ex in rows if a==arm]
            examples=[ex for _item,ex in arm_rows]
            logits_rows=training._logits_for_examples(model,examples,device=device)
            pos=[]; neg=[]
            for (item,ex),logits in zip(arm_rows,logits_rows,strict=True):
                pattern=str(item.world.pattern); probs=torch.sigmoid(logits[:,exit_idx,:])
                events=training._events_for_logits(ex,logits,thresholds=thresholds,peak_prominence=prominence)
                _pairs,_me,matched_truth=_match_events_to_truth(events,ex.truth_events,event_association_ms=training.DEFAULT_EVENT_ASSOCIATION_MS)
                if pattern=="fragmented_exit_handoff":
                    for ti,truth in enumerate(ex.truth_events):
                        if truth.direction!="exit" or truth.key not in ex.observable_event_keys: continue
                        center=float(truth.timestamp_ms)+float(live.DECISION_DELAY_MS)
                        near=(ex.timestamps_ms-center).abs()<=float(training.DEFAULT_EVENT_ASSOCIATION_MS)+1e-9
                        maxima=probs[near].amax(dim=0).cpu(); margins=maxima-exit_thresholds
                        row={"arm":arm,"world_id":ex.world_id,"matched":ti in matched_truth,"primary":float(maxima[0]),"overflow":float(maxima[1]),"max_threshold_margin":float(margins.max()),"below_all":bool((margins<0).all())}
                        pos.append(row); detail.append(row)
                else:
                    maxima=probs.amax(dim=0).cpu(); margins=maxima-exit_thresholds
                    row={"arm":arm,"world_id":ex.world_id,"settled_exit_events":sum(1 for e in events if e.direction=="exit"),"max_threshold_margin":float(margins.max())}
                    neg.append(row); detail.append(row)
            misses=[r for r in pos if not r["matched"]]; low=[r for r in misses if r["below_all"]]; neg_fp=sum(r["settled_exit_events"] for r in neg)
            summaries[arm]={
                "positive_worlds":len(pos),"positive_settled_misses":len(misses),"positive_below_all_lane_threshold_misses":len(low),
                "positive_miss_threshold_margin":_quant([r["max_threshold_margin"] for r in misses]),
                "negative_worlds":len(neg),"negative_settled_exit_events":int(neg_fp),
                "negative_threshold_margin":_quant([r["max_threshold_margin"] for r in neg]),
                "clean_reproduction":len(low)>=4 and neg_fp<=1,
            }
        clean=[arm for arm,row in summaries.items() if row["clean_reproduction"]]
        result={
            "schema_version":1,"kind":"passage_subject_fragment_horizon_reproduction_v2_result","date":"2026-11-06",
            "decision":"mechanism_reproduced_with_subject_fragment_horizon" if clean else "mechanism_not_reproduced_fix_observer_or_input_hypothesis",
            "arm_summary":summaries,"clean_reproduction_arms":clean,"detail":detail,
            "freeze":{"path":str(FREEZE.relative_to(ROOT)),"sha256":sha256_file(FREEZE)},"helper_sha256":sha256_file(Path(__file__)),
            "reviewed_real_used":False,"production_action":"none_P065_retained","seed_disposition":"diagnostic seed consumed; do not reuse",
        }
        _write(RESULT,result); return result


def main():
    p=argparse.ArgumentParser(); p.add_argument("--freeze",action="store_true"); a=p.parse_args()
    result=freeze() if a.freeze else run(); print(json.dumps(result if a.freeze else {"decision":result["decision"],"arm_summary":result["arm_summary"],"result":str(RESULT)},indent=2,sort_keys=True))

if __name__=="__main__": main()
