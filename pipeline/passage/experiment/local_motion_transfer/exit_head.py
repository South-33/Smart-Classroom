"""Train and audit a causal exit-only head on anonymous local RGB motion.

Reuse the frozen small entry architecture and the shared optical-flow tapes.
Only the physical *exit* label changes. New training families are evaluated
leave-one-family-out, and four reserved physical exit/control pairs are kept
unopened until the model and threshold have passed development and are frozen.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from pipeline.passage.benchmark.synthetic_actor_credit import credit_events
from pipeline.passage.experiment.local_motion_transfer import temporal_net
from pipeline.passage.experiment.local_motion_transfer.motion_tape import digest


CONSUMED_SHAS = {
    "b1287f1fc499996828dd80d53787d611f3706eeabe9e09d4a6caaf952326565a",
    "5234d0aaaaaadce8fe5f0734f0dc0206ba03f5c46fb6e58c884d796c2e2981f7",
    "fd99090758fda8c81215b3fc5bc2165f789528a681eda4726d2a3c268ddda9b2",
    "90966472c53113c3c8a25bfdc5ce86e7d2a0c42fd76081522d988b0d84de3e26",
}
THRESHOLDS = (.35, .50, .65, .80, .90, .96)
MIN_DEVELOPMENT_EXIT_TP = 6
NEW_DEVELOPMENT_FAMILIES = 8
NEW_HELDOUT_FAMILIES = 4


def exit_targets(times: np.ndarray, physical_truth: list[dict]) -> np.ndarray:
    """Exit actor-time credit labels; entries are explicit zero-class controls."""
    return np.asarray([
        any(event["direction"] == "exit" and
            abs(float(event["timestamp_ms"]) - float(tick)) <=
            temporal_net.TRAIN_TARGET_RADIUS_MS for event in physical_truth)
        for tick in times
    ], dtype=np.float32)


def _load(pairs: list[tuple[Path, Path]], new_source: Path,
          mode: str):
    new_sha = digest(new_source)
    # Refuse forbidden held-out RGB before decompressing a single model input.
    if mode in ("develop", "fit"):
        for source_path, cache_dir in pairs:
            if digest(source_path) != new_sha:
                continue
            metadata = json.loads((cache_dir / "manifest.json").read_text())
            if metadata["split"] == "holdout":
                raise ValueError("independent exit holdout must not be loaded for fitting")
    scenes = temporal_net.load_scenes(pairs)
    by_source = {scene.source_sha256 for scene in scenes}
    if by_source != CONSUMED_SHAS | {new_sha}:
        raise ValueError("consumed source set or new physically frozen source incomplete")
    old = [s for s in scenes if s.source_sha256 != new_sha]
    fresh_dev = [s for s in scenes if s.source_sha256 == new_sha and s.split == "train"]
    fresh_held = [s for s in scenes if s.source_sha256 == new_sha and s.split == "holdout"]
    if len({s.family for s in fresh_dev}) != NEW_DEVELOPMENT_FAMILIES or (
        len(old) != 64
    ):
        raise ValueError("require complete 32 consumed and 8 new exit physical families")
    if mode == "holdout" and (
        len({s.family for s in fresh_held}) != NEW_HELDOUT_FAMILIES or
        len(fresh_held) != NEW_HELDOUT_FAMILIES * 2
    ):
        raise ValueError("require all four reserved positive/control physical exit pairs")
    return ([replace(s, targets=exit_targets(s.times, s.truth)) for s in old],
            [replace(s, targets=exit_targets(s.times, s.truth)) for s in fresh_dev],
            [replace(s, targets=exit_targets(s.times, s.truth)) for s in fresh_held])


def exit_events(times: np.ndarray, scores: np.ndarray, threshold: float,
                *, fps: float) -> list[dict]:
    """Emit physical exits using the already validated causal settlement rule."""
    return [dict(event, direction="exit") for event in
            temporal_net.emit(times, scores, threshold, fps=fps)]


def evaluate(scored: list[tuple[temporal_net.Scene, np.ndarray]],
             threshold: float) -> dict:
    totals = dict(tp=0, fp=0, fn=0)
    rows = []
    for scene, scores in scored:
        events = exit_events(scene.times, scores, threshold, fps=scene.fps)
        targets = [row for row in scene.truth if row["direction"] == "exit"]
        credit = credit_events(events, targets)
        for key in totals:
            totals[key] += credit[key]
        rows.append(dict(family=scene.family, arm=scene.arm,
                         model_input_source_sha256=scene.source_sha256,
                         all_physical_truth=scene.truth,
                         scored_exit_truth=targets,
                         times_ms=[round(float(t), 6) for t in scene.times],
                         scores=[round(float(x), 6) for x in scores],
                         events=events, credit=credit))
    return dict(counts=totals, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True,
                        choices=("develop", "fit", "holdout"))
    parser.add_argument("--tape", nargs=2, action="append", required=True,
                        metavar=("SOURCE", "CACHE"))
    parser.add_argument("--new-source", required=True, type=Path)
    parser.add_argument("--result", required=True, type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--development", type=Path)
    args = parser.parse_args()
    if args.result.exists():
        parser.error("results are immutable and cannot be overwritten")
    new_sha = digest(args.new_source)
    code_sha = digest(Path(__file__))
    tapes = [(Path(s), Path(cache)) for s, cache in args.tape]
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Validate the source list and heldout boundary before reading model data.
    old, fresh_dev, fresh_held = _load(tapes, args.new_source, args.mode)
    input_shas = sorted(digest(cache / "manifest.json") for _, cache in tapes)

    if args.mode == "develop":
        scored = []
        for family in sorted({s.family for s in fresh_dev}):
            fit = old + [s for s in fresh_dev if s.family != family]
            reserved = [s for s in fresh_dev if s.family == family]
            print(f"exit development left-out family {family}", flush=True)
            model = temporal_net.train(fit, device)
            scored.extend((s, temporal_net.probabilities(model, s, device))
                          for s in reserved)
        policies = []
        for threshold in THRESHOLDS:
            output = evaluate(scored, threshold)
            policies.append(dict(threshold=threshold, counts=output["counts"]))
        eligible = [policy for policy in policies
                    if policy["counts"]["tp"] > 0]
        chosen = min(eligible, key=lambda row: (
            row["counts"]["fp"], -row["counts"]["tp"], row["threshold"],
        )) if eligible else None
        result = dict(kind="anonymous_rgb_exit_event_development_v1",
                      new_source_sha256=new_sha, code_sha256=code_sha,
                      motion_model_sha256=digest(Path(temporal_net.__file__)),
                      input_tape_sha256s=input_shas,
                      development_families=NEW_DEVELOPMENT_FAMILIES,
                      thresholds=policies,
                      selected_threshold=chosen["threshold"] if chosen else None,
                      counts=chosen["counts"] if chosen else None,
                      gate_passed=bool(chosen and chosen["counts"]["fp"] == 0
                                       and chosen["counts"]["tp"] >= MIN_DEVELOPMENT_EXIT_TP),
                      rows=evaluate(scored, chosen["threshold"])["rows"] if chosen else [],
                      holdout_opened=False,
                      production_action="none_keep_P065")
    else:
        if args.development is None or args.model is None:
            parser.error("fit and holdout require development evidence and model")
        dev = json.loads(args.development.read_text(encoding="utf-8"))
        if not dev.get("gate_passed") or dev["new_source_sha256"] != new_sha or (
            dev["code_sha256"] != code_sha or
            dev["motion_model_sha256"] != digest(Path(temporal_net.__file__))
        ):
            parser.error("development failed or frozen code/source changed")
        if args.mode == "fit":
            if args.model.exists() or args.model.with_suffix(".json").exists():
                parser.error("frozen weights or metadata exist")
            trained = temporal_net.train(old + fresh_dev, device)
            state = {key: tensor.detach().cpu()
                     for key, tensor in trained.state_dict().items()}
            torch.save(state, args.model)
            result = dict(kind="frozen_rgb_exit_event_head_v1",
                          model_sha256=digest(args.model),
                          code_sha256=code_sha,
                          motion_model_sha256=digest(Path(temporal_net.__file__)),
                          new_source_sha256=new_sha,
                          development_sha256=digest(args.development),
                          selected_threshold=dev["selected_threshold"],
                          input_tape_sha256s=input_shas,
                          holdout_opened=False,
                          production_action="none_keep_P065")
            args.model.with_suffix(".json").write_text(
                json.dumps(result, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        else:
            frozen = json.loads(args.model.with_suffix(".json").read_text())
            if (frozen["model_sha256"] != digest(args.model) or
                frozen["code_sha256"] != code_sha or
                frozen["development_sha256"] != digest(args.development) or
                frozen["new_source_sha256"] != new_sha):
                parser.error("model/source/development binding changed after freeze")
            model = temporal_net.CausalMotionNet().to(device)
            model.load_state_dict(torch.load(args.model, map_location=device,
                                             weights_only=True))
            scored = [(s, temporal_net.probabilities(model, s, device))
                      for s in fresh_held]
            result = evaluate(scored, dev["selected_threshold"])
            result.update(kind="anonymous_rgb_exit_heldout_actor_time_gate_v1",
                          source_sha256=new_sha,
                          model_sha256=digest(args.model),
                          code_sha256=code_sha,
                          development_sha256=digest(args.development),
                          real_school_accuracy_claim_allowed=False,
                          production_action="none_keep_P065")
    args.result.parent.mkdir(parents=True, exist_ok=True)
    args.result.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    print(json.dumps({key: val for key, val in result.items()
                      if key not in ("rows", "thresholds")}, sort_keys=True))


if __name__ == "__main__":
    main()
