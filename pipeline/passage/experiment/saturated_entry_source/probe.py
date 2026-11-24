"""Source-only P065 gate on matched dense classroom entry and retreat worlds."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import time
from unittest.mock import patch

import torch

from pipeline.passage import scene_crossing as sc
from pipeline.passage.benchmark.installed_evaluation import _replay_batched_scene
from pipeline.passage.training.crowd_motion import GoalWalker, simulate_goal_walkers
from pipeline.passage.training.curriculum import CurriculumWorld
from pipeline.passage.training.resource_policy import exclusive_heavy_job, lower_current_process_priority
from pipeline.passage.training.runtime_replay import extend_bounded_snapshot_history, settled_events_from_snapshot
from pipeline.passage.training.source_binding import sha256_file, source_bindings
from pipeline.passage.training.synthetic_runtime_evaluation import _prepare_worlds
from pipeline.passage.training.train import DEFAULT_EVENT_ASSOCIATION_MS, DEFAULT_START_OBSERVE_SECONDS, _match_events_to_truth
from pipeline.passage.training.worlds import Actor, CrowdedWorld, Scene, truth_for_crowded_world

ROOT = Path(__file__).resolve().parents[4]
P = ROOT / "pipeline/passage"
MODEL = P / "scene_crossing_p065_frozen_direction_heads.pt"
FREEZE = P / "benchmark/receipts/saturated-entry-source-v1-freeze-20261124.json"
OUTPUT = Path(__file__).parent / "output/v1.json"
SEED = 2026112491
PAIRS = 6
FPS = 15.0
SECONDS = 10.0
ORIGINAL = sc.SceneCrossingSettlement._record_support


def make_item(index, arm):
    seed = SEED + index
    rng = random.Random(seed)
    scene = Scene()
    # Occupants occupy a staggered classroom grid, not the clear door aisle.
    # Vary heights and seated/standing state; same physical peers in both arms.
    positions = [(x, y) for y in (1.75, 2.95, 4.15, 5.35)
                 for x in (-2.1, -.8, .55, 3.75, 4.5)]
    walkers = []
    for i, (x, y) in enumerate(positions):
        x += rng.uniform(-.06, .06)
        y += rng.uniform(-.10, .10)
        actor = Actor(actor_id=f"peer-{i}", scenario="goal_walk", x=x,
                      height=rng.uniform(1.50, 1.87), start_ms=0.,
                      seated=(i + index) % 3 != 0)
        # Two stationary peer tasks include small within-room movements,
        # identical in matched arms and outside the transfer aisle.
        goal = (x, y + .32) if i in (1, 8) else (x, y)
        walkers.append(GoalWalker(actor, (x, y), goal, .55, .20))
    x = rng.uniform(2.12, 2.58)
    speed = rng.uniform(.92, 1.35)
    actor = Actor(actor_id="target", scenario="goal_walk", x=x,
                  height=rng.uniform(1.52, 1.88), start_ms=rng.uniform(1700., 2300.))
    start = (x, -1.65)
    if arm == "entry":
        goal, subsequent = (x, 1.55), ()
    else:
        goal, subsequent = (x, -.34), (start,)
    walkers.append(GoalWalker(actor, start, goal, speed, .23, subsequent, .10))
    actors = simulate_goal_walkers(walkers, seed=seed, seconds=SECONDS, scene=scene)
    if len(actors) != len(walkers):
        raise ValueError("incomplete physical population")
    world = CrowdedWorld(world_id=f"saturated-entry-source-v1-{index:02d}-{arm}",
                         split="saturated-entry-source-v1", seed=seed,
                         pattern="dense_entry" if arm == "entry" else "dense_turnback",
                         actors=actors, scene=scene)
    truth = truth_for_crowded_world(world)
    if [(e.actor_id, e.direction) for e in truth] != ([("target", "entry")] if arm == "entry" else []):
        raise ValueError(f"physical truth contract failed: {world.world_id}")
    return CurriculumWorld("saturated_entry_source", world, {"fps": FPS})


def bindings():
    return {"helper_sha256": sha256_file(Path(__file__)),
            "model_sha256": sha256_file(MODEL),
            "runtime_source_sha256": source_bindings(scored_runtime_only=True)}


def freeze():
    if FREEZE.exists():
        raise FileExistsError(FREEZE)
    payload = {"schema_version": 1, "kind": "saturated_entry_source_v1_freeze",
               "date": "2026-11-24", "decision": "freeze_source_only_before_P065_scores",
               "seed": SEED, "pairs": PAIRS, "fps": FPS, "seconds": SECONDS, "bindings": bindings(),
               "source": "Matched physical JuPedSim entry/retreat; 20 shared classroom occupants, varied heights, two small peer motions, clear aisle; installed geometry, normal synthetic detector, TrackTrack and cadence. No alternate decoder.",
               "gate": {"minimum_expired_saturation_witness_truths": 2,
                        "minimum_saturated_negative_worlds": 2},
               "witness": "Unmatched entry truth, expired same-direction proposal within existing synthetic association tolerance, no recorded destination count arrival in support window, at least one raw destination count increase hidden by saturation in that window.",
               "stop": "Evaluate all six pairs unless technical source invalidity. No further source variants or candidate evaluation if gate fails.",
               "production_action": "none"}
    FREEZE.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")


def measure(item):
    world = _prepare_worlds([item], dataset_workers=1,
                            start_observe_seconds=DEFAULT_START_OBSERVE_SECONDS)[0]
    runtime = sc.SceneCrossingRuntime(checkpoint_path=MODEL, run_id=world.world_id)
    counts = []
    hidden = []
    previous = [0, 0]
    decisions, edges = [], []
    previous_decisions, previous_edges = [], []

    def record(self, frame):
        if frame.live_counts is None:
            raise ValueError("raw count unavailable")
        counts.append([frame.timestamp_ms, *frame.live_counts])
        for i, v in enumerate(frame.live_counts):
            if v > previous[i] and min(v, sc.MAX_PEOPLE) == min(previous[i], sc.MAX_PEOPLE):
                hidden.append({"role": sc.CAMERA_ROLES[i], "ms": frame.timestamp_ms,
                               "before": previous[i], "after": v})
            previous[i] = v
        return ORIGINAL(self, frame)

    def capture(_at, snapshot):
        nonlocal previous_decisions, previous_edges
        a = list(snapshot.get("recent_support_decisions") or ())
        b = list(snapshot.get("recent_support_edges") or ())
        extend_bounded_snapshot_history(decisions, previous_decisions, a)
        extend_bounded_snapshot_history(edges, previous_edges, b)
        previous_decisions, previous_edges = a, b

    with patch.object(sc.SceneCrossingSettlement, "_record_support", record):
        state = _replay_batched_scene(runtime, world.tape, on_advance=capture)
    events = settled_events_from_snapshot(state, stream_id=world.world_id)
    _, _, matched = _match_events_to_truth(events, world.truth,
                                           event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS)
    witnesses = []
    for i, truth in enumerate(world.truth):
        if i in matched:
            continue
        for d in decisions:
            if d["status"] != "expired" or d["direction"] != truth.direction:
                continue
            t = d["evidence_timestamp_ms"]
            if abs(t - truth.timestamp_ms) > DEFAULT_EVENT_ASSOCIATION_MS:
                continue
            lo = t - sc.EVENT_SUPPORT_ROLE_SLACK_MS - sc.EVENT_SUPPORT_ROLE_QUANTIZATION_MS
            hi = t + sc.EVENT_SUPPORT_MAX_DELAY_MS
            rises = [h for h in hidden if h["role"] == "inside" and lo <= h["ms"] <= hi]
            if rises and not any(e["role"] == "inside" and e["kind"] == "arrival"
                                and lo <= e["timestamp_ms"] <= hi for e in edges):
                witnesses.append({"truth_index": i, "proposal": d, "hidden_rises": rises})
    return {"world_id": world.world_id, "truth": [asdict(t) for t in world.truth],
            "observable_truths": len(world.observable_keys), "tp": len(matched),
            "fp": len(events) - len(matched), "fn": len(world.truth) - len(matched),
            "inside_max": max((row[1] for row in counts), default=0),
            "inside_saturated_samples": sum(row[1] > sc.MAX_PEOPLE for row in counts),
            "samples": len(counts), "inside_saturated_fraction": sum(row[1] > sc.MAX_PEOPLE for row in counts) / max(1, len(counts)),
            "hidden_rises": hidden, "support_decisions": decisions, "support_edges": edges,
            "witnesses": witnesses, "witness_truths": len({w["truth_index"] for w in witnesses})}


def save(report):
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUTPUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(OUTPUT)


def run():
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if frozen["bindings"] != bindings() or (frozen["seed"], frozen["pairs"], frozen["fps"], frozen["seconds"]) != (SEED, PAIRS, FPS, SECONDS):
        raise ValueError("frozen source changed")
    if frozen["bindings"]["model_sha256"] != "77dd5dfa8ae9e2f34c614df9c659668f2cfdbee78c5c360da4d03056cb67faf3":
        raise ValueError("P065 model changed")
    lower_current_process_priority()
    torch.set_num_threads(2)
    with exclusive_heavy_job(ROOT, action="saturated_entry_source"):
        report = json.loads(OUTPUT.read_text()) if OUTPUT.exists() else {"freeze_sha256": sha256_file(FREEZE), "rows": []}
        if report["freeze_sha256"] != sha256_file(FREEZE) or report.get("decision"):
            raise ValueError("stale or completed output")
        plan = [(i, arm) for i in range(PAIRS) for arm in ("entry", "retreat")]
        if [r["world_id"] for r in report["rows"]] != [f"saturated-entry-source-v1-{i:02d}-{arm}" for i, arm in plan[:len(report["rows"])]]:
            raise ValueError("resume identity mismatch")
        for i, arm in plan[len(report["rows"]):]:
            start = time.perf_counter()
            item = make_item(i, arm)
            row = measure(item)
            row.update(pair=i, arm=arm, seconds=time.perf_counter()-start,
                       physical_sha256=hashlib.sha256(json.dumps(asdict(item.world), sort_keys=True).encode()).hexdigest())
            report["rows"].append(row)
            save(report)
            print(row["world_id"], {k: row[k] for k in ("tp", "fp", "fn", "inside_max", "inside_saturated_fraction", "witness_truths", "seconds")}, flush=True)
        rows = report["rows"]
        summary = {k: sum(r[k] for r in rows) for k in ("tp", "fp", "fn", "witness_truths", "inside_saturated_samples")}
        summary.update(saturated_negative_worlds=sum(r["arm"] == "retreat" and r["inside_saturated_samples"] > 0 for r in rows),
                       saturated_positive_worlds=sum(r["arm"] == "entry" and r["inside_saturated_samples"] > 0 for r in rows))
        report["summary"] = summary
        report["decision"] = "source_adequate" if summary["witness_truths"] >= 2 and summary["saturated_negative_worlds"] >= 2 else "source_inadequate"
        save(report)
        print(report["decision"], summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    args = parser.parse_args()
    freeze() if args.action == "freeze" else run()
