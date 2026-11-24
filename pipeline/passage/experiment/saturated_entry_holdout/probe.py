"""Fresh, fixed-layout holdout of the unchanged settlement count repair."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random

import torch

from pipeline.passage.experiment.saturated_entry_source import compare, probe as source
from pipeline.passage.training.crowd_motion import GoalWalker, simulate_goal_walkers
from pipeline.passage.training.curriculum import CurriculumWorld
from pipeline.passage.training.resource_policy import exclusive_heavy_job, lower_current_process_priority
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.worlds import Actor, CrowdedWorld, Scene, truth_for_crowded_world


NAME = "saturated_entry_holdout"
FREEZE = source.P / "benchmark/receipts/saturated-entry-holdout-v1-freeze-20261125.json"
OUTPUT = Path(__file__).parent / "output/v1.json"
SEED = 20261125070
DEVELOPMENT = source.P / "benchmark/receipts/saturated-entry-settlement-v1-result-20261124.json"
# Distinct physical layouts, not just new detector randomness. Preserve the door aisle.
LAYOUTS = (
    ((-2.25, -.95, .35, 3.65, 4.45), (1.6, 2.8, 4.0, 5.2)),
    ((-2.35, -1.25, -.15, .95, 3.9, 4.65), (1.85, 3.05, 4.35, 5.65)),
    ((-2.05, -.65, .75, 3.85, 4.6), (2.1, 3.25, 4.5, 5.75)),
    ((-2.4, -1.05, .45, 3.8, 4.6), (1.45, 2.65, 3.85, 5.05, 6.15)),
)
PLAN = tuple((i, arm) for i in range(8) for arm in ("retreat", "entry")) + (
    (8, "churn"), (9, "churn"), (10, "sparse_entry"), (11, "sparse_exit"),
    (12, "sparse_retreat"), (13, "crowded_exit"),
)


def make_item(index, arm):
    seed = SEED + index
    rng = random.Random(seed)
    scene = Scene()
    xs, ys = LAYOUTS[index % len(LAYOUTS)]
    positions = [(x, y) for y in ys for x in xs]
    if arm.startswith("sparse_"):
        positions = positions[:2]
    walkers = []
    for i, (x, y) in enumerate(positions):
        x += rng.uniform(-.05, .05)
        y += rng.uniform(-.07, .07)
        moving = i % (4 if arm == "churn" else 9) == 1
        actor = Actor(actor_id=f"peer-{i}", scenario="goal_walk", x=x,
                      height=rng.uniform(1.48, 1.89), start_ms=0.,
                      seated=not moving and (i + index) % 4 != 0)
        # Within-room motion introduces anonymous population changes without crossings.
        goal = (x, y + .42) if moving else (x, y)
        walkers.append(GoalWalker(actor, (x, y), goal, .55, .19))
    x = rng.uniform(2.03, 2.68)
    actor = Actor(actor_id="target", scenario="goal_walk", x=x,
                  height=rng.uniform(1.48, 1.89), start_ms=rng.uniform(1400., 2600.))
    speed = rng.uniform(.88, 1.40)
    start = (x, -1.65)
    if arm.endswith("entry"):
        goal, subsequent = (x, 1.65), ()
    elif arm.endswith("exit"):
        start, goal, subsequent = (x, 1.65), start, ()
    elif arm == "churn":
        # Unrelated hallway pass-by, never through the door.
        start, goal, subsequent = (1.05, -.75), (3.85, -.75), ()
    else:
        goal, subsequent = (x, -.34), (start,)
    walkers.append(GoalWalker(actor, start, goal, speed, .23, subsequent, .10))
    actors = simulate_goal_walkers(walkers, seed=seed, seconds=source.SECONDS, scene=scene)
    if len(actors) != len(walkers):
        raise ValueError("incomplete physical population")
    world = CrowdedWorld(world_id=f"{NAME}-v1-{index:02d}-{arm}", split=NAME,
                         seed=seed, pattern=arm, actors=actors, scene=scene)
    expected = ([('target', 'entry')] if arm.endswith('entry') else
                [('target', 'exit')] if arm.endswith('exit') else [])
    if [(e.actor_id, e.direction) for e in truth_for_crowded_world(world)] != expected:
        raise ValueError(f"physical truth contract failed: {world.world_id}")
    return CurriculumWorld(NAME, world, {"fps": source.FPS})


def physical_hash(item):
    return hashlib.sha256(json.dumps(asdict(item.world), sort_keys=True).encode()).hexdigest()


def bindings():
    return {**compare.bindings(), "helper_sha256": sha256_file(Path(__file__)),
            "comparison_helper_sha256": sha256_file(Path(compare.__file__)),
            "development_result_sha256": sha256_file(DEVELOPMENT)}


def freeze():
    if FREEZE.exists():
        raise FileExistsError(FREEZE)
    compare.alternate()
    plan = []
    for index, arm in PLAN:
        item = make_item(index, arm)
        plan.append({"index": index, "arm": arm, "seed": SEED + index,
                     "world_id": item.world.world_id, "physical_sha256": physical_hash(item)})
    payload = {"schema_version": 1, "kind": "passage_saturated_entry_holdout_v1_freeze",
               "date": "2026-11-25", "decision": "freeze_independent_physical_holdout_before_scores",
               "bindings": bindings(), "plan": plan,
               "mechanism": "Unchanged development intervention: remove settlement-only raw live-count cap; no neural or threshold change.",
               "scope": "Eight fresh matched entry/retreat pairs across four physical layouts; two dense churn/pass-by negatives; sparse entry, exit, retreat and crowded exit controls. Single truth maximum per world.",
               "historical_scope": "Two plausible missing destination edges among 35 misses; not proof of actor ownership. Competing larger scope: duplicate/wrong-direction false events and close misses.",
               "gate": {"minimum_recovered_witnesses": 2, "minimum_saturated_negative_worlds": 4,
                        "minimum_saturated_churn_worlds": 1, "exact_neural_score_parity": True,
                        "per_world_fp_nonincrease": True, "no_lost_baseline_matches": True},
               "stop": "Stop on first safety regression, parity failure, or when remaining worlds cannot reach a gate. No consumed-case tuning. Pass earns historical replay only.",
               "production_action": "none"}
    FREEZE.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")


def save(report):
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUTPUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(OUTPUT)


def summarize(rows):
    summary = {mode: {k: sum(r[mode][k] for r in rows) for k in ("tp", "fp", "fn")}
               for mode in ("baseline", "candidate")}
    summary.update(worlds=len(rows), planned_worlds=len(PLAN),
                   recovered_witnesses=sum(r["recovered_witnesses"] for r in rows),
                   witness_truths=sum(r["baseline"]["witness_truths"] for r in rows),
                   saturated_negative_worlds=sum(not r["baseline"]["truth"] and r["baseline"]["inside_saturated_samples"] > 0 for r in rows),
                   saturated_churn_worlds=sum(r["arm"] == "churn" and r["baseline"]["inside_saturated_samples"] > 0 for r in rows))
    return summary


def run():
    frozen = json.loads(FREEZE.read_text())
    if frozen["bindings"] != bindings() or [(r["index"], r["arm"]) for r in frozen["plan"]] != list(PLAN):
        raise ValueError("frozen bindings changed")
    candidate = compare.alternate()
    torch.set_num_threads(2)
    lower_current_process_priority()
    with exclusive_heavy_job(source.ROOT, action=NAME):
        report = json.loads(OUTPUT.read_text()) if OUTPUT.exists() else {"freeze_sha256": sha256_file(FREEZE), "rows": []}
        if report["freeze_sha256"] != sha256_file(FREEZE) or report.get("decision"):
            raise ValueError("stale or completed result")
        rows = report["rows"]
        if [r["world_id"] for r in rows] != [r["world_id"] for r in frozen["plan"][:len(rows)]]:
            raise ValueError("resume identity mismatch")
        for plan in frozen["plan"][len(rows):]:
            item = make_item(plan["index"], plan["arm"])
            if physical_hash(item) != plan["physical_sha256"]:
                raise ValueError("physical source drift")
            prepared = source._prepare_worlds([item], dataset_workers=1, start_observe_seconds=source.DEFAULT_START_OBSERVE_SECONDS)
            a = compare.measure(item, prepared, compare.ORIGINAL)
            b = compare.measure(item, prepared, candidate)
            parity = all(a[k] == b[k] for k in ("score_sha256", "hidden_rises", "truth", "observable_truths", "samples", "inside_max", "inside_saturated_samples"))
            if len(a["truth"]) > 1:
                raise ValueError("single-truth preservation contract changed")
            recovered = min(a["witness_truths"], max(0, b["tp"] - a["tp"]))
            rows.append({**plan, "baseline": a, "candidate": b, "parity": parity, "recovered_witnesses": recovered})
            summary = report["summary"] = summarize(rows)
            remaining = frozen["plan"][len(rows):]
            if not parity:
                report["decision"] = "invalid_parity_failure"
            elif b["fp"] > a["fp"] or b["tp"] < a["tp"]:
                report["decision"] = "reject_safety_regression"
            elif (summary["recovered_witnesses"] + sum(r["arm"].endswith("entry") for r in remaining) < 2
                  or summary["saturated_negative_worlds"] + sum(r["arm"] in ("retreat", "churn", "sparse_retreat") for r in remaining) < 4
                  or summary["saturated_churn_worlds"] + sum(r["arm"] == "churn" for r in remaining) < 1):
                report["decision"] = "reject_holdout_gate_unreachable"
            elif not remaining:
                report["decision"] = "holdout_pass_historical_replay_next"
            save(report)
            print(plan["world_id"], [a[k] for k in ("tp", "fp", "fn")], [b[k] for k in ("tp", "fp", "fn")], "witnesses recovered", recovered, flush=True)
            if report.get("decision"):
                break
        print(report["decision"], report["summary"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    args = parser.parse_args()
    freeze() if args.action == "freeze" else run()
