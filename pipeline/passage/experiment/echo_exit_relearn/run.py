"""Relearn a small P065 exit function on the missing duplicate-echo data.

A fixed two-frame post-crossing detector ghost independently produced 4
single-exit and 9 double-exit synthetic duplicates; 32 separately frozen
observation-eligible no-exit controls remained FP-free. This is a new training
mechanism, not a new post-hoc threshold or identity gate. Train P065's final
exit temporal block and head only. Keep entry and all person features, decoder,
support, settlement, thresholds and production serving unchanged.

Do not open independent data until fresh synthetic validation is safe.
Only a completely frozen model may proceed to reviewed-real replay; no
deployment occurs here.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.experiment.auxiliary_relation_event_path import run as base
from pipeline.passage.experiment.post_crossing_detector_echo import run as echo
from pipeline.passage.experiment.post_crossing_detector_echo import replicate, negative_control
from pipeline.passage.experiment.post_handoff_route_churn import run as route
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.crowded_worlds import generate_local_multiplicity_worlds
from pipeline.passage.training.curriculum import CurriculumWorld
from pipeline.passage.training.resource_policy import (
    configure_development_environment, exclusive_heavy_job,
    lower_current_process_priority,
)
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.train import samples_for_world, _truth_events


ROOT = Path(__file__).resolve().parents[4]
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
FREEZE = RECEIPTS / "echo-exit-relearn-v1-freeze-20261108.json"
RESULT = RECEIPTS / "echo-exit-relearn-v1-result-20261108.json"
RUN_STATE = RECEIPTS / "echo-exit-relearn-v1-run-state-20261108.json"
SELECTED = ROOT / "pipeline/passage/experiment/echo_exit_relearn/output/selected-v1.pt"
DATE = "2026-11-08"
ECHO_PATTERNS = ("local_exit_single_confuser", "local_double_exit", "local_dual_passby")
PROTECTED = (
    *base.PROTECTED_FAMILIES,
    *(f"echo_{pattern}_{arm}" for pattern in ECHO_PATTERNS for arm in ("clean", "ghost")),
)
PROTOCOL = {
    "train_broad_seed": 2026133501,
    "validation_broad_seed": 2026133502,
    "independent_broad_seed": 2026133503,
    "train_echo_seed": 2026133511,
    "validation_echo_seed": 2026133512,
    "independent_echo_seed": 2026133513,
    "model_seed": 2026133521,
    "broad_train_counts": {
        "continuous_stream": 12, "dense_crowd": 48, "handoff_robustness": 8,
        "local_multiplicity": 48, "multi_crossing": 24, "tangential_edge_transfer": 12,
    },
    "broad_validation_counts": {
        "continuous_stream": 8, "dense_crowd": 24, "handoff_robustness": 4,
        "local_multiplicity": 24, "multi_crossing": 12, "tangential_edge_transfer": 8,
    },
    "broad_independent_counts": {
        "continuous_stream": 8, "dense_crowd": 24, "handoff_robustness": 4,
        "local_multiplicity": 24, "multi_crossing": 12, "tangential_edge_transfer": 8,
    },
    "broad_scale": 0.001,
    "broad_source_fps": [15.0, 20.0, 30.0],
    "dataset_workers": 2,
    "echo_train_worlds": 192,
    "echo_validation_worlds": 96,
    "echo_independent_worlds": 96,
    "echo_arms": ["clean", "ghost"],
    "echo_frames": 2,
    "min_validation_echo_baseline_fp": 2,
    "min_validation_echo_baseline_duplicates": 2,
    "min_validation_echo_fp_reduction": 2,
    "min_independent_echo_fp_reduction": 2,
    "min_overall_error_reduction": 2,
    "epochs": 10,
    "batch_size": 16,
    "learning_rate": 0.0003,
    "source_preservation_weight": 0.5,
    "trainable": ["exit_expert.temporal.final", "exit_expert.head"],
}


def _write(path: Path, payload: Mapping[str, Any]) -> None:
    base._write_json(path, payload)


def _sources() -> dict[str, Path]:
    return {
        "launcher": Path(__file__), "p065": base.SOURCE,
        "echo_helper": Path(echo.__file__),
        "echo_replication": replicate.RESULT,
        "negative_control": negative_control.RESULT,
        "route_helper": Path(route.__file__),
        "curriculum": ROOT / "pipeline/passage/training/curriculum.py",
        "worlds": ROOT / "pipeline/passage/training/crowded_worlds.py",
        "training": ROOT / "pipeline/passage/training/scene_crossing.py",
        "source_tapes": ROOT / "pipeline/passage/training/train.py",
    }


def _require_freeze() -> dict:
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if frozen["protocol"] != PROTOCOL:
        raise RuntimeError("echo-exit retraining protocol changed after freeze")
    for name, path in _sources().items():
        if frozen["sources"][name] != sha256_file(path):
            raise RuntimeError(f"echo-exit source changed: {name}")
    return frozen


def _candidate(source: live.SceneCrossingDirectionalModel) -> live.SceneCrossingDirectionalModel:
    for parameter in source.parameters():
        parameter.requires_grad_(False)
    for parameter in source.exit_expert.temporal[-1].parameters():
        parameter.requires_grad_(True)
    for parameter in source.exit_expert.head.parameters():
        parameter.requires_grad_(True)
    return source


def _smoke() -> dict:
    model, _metadata, digest = base._source_model()
    baseline = model.eval()
    generator = torch.Generator().manual_seed(2026133590)
    people = torch.randn(2, 32, len(live.CAMERA_ROLES), live.MAX_PEOPLE, live.PERSON_DIM, generator=generator)
    mask = torch.rand(2, 32, len(live.CAMERA_ROLES), live.MAX_PEOPLE, generator=generator) > 0.5
    camera = torch.randn(2, 32, len(live.CAMERA_ROLES), live.CAMERA_META_DIM, generator=generator)
    with torch.inference_mode():
        before = baseline(people, mask, camera)
    _candidate(model)
    with torch.inference_mode():
        after = model(people, mask, camera)
    error = float((before - after).abs().max())
    names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    if error > 1e-6 or not names or any(not name.startswith("exit_expert.temporal.") and not name.startswith("exit_expert.head.") for name in names):
        raise RuntimeError("P065 exit training smoke failed")
    return {
        "source_p065_sha256": digest,
        "initial_p065_parity_max_abs": error,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "trainable_names": names,
    }


def freeze() -> dict:
    if any(path.exists() for path in (FREEZE, RESULT, RUN_STATE, SELECTED)):
        raise RuntimeError("echo-exit trial already frozen or started")
    replicate_result = json.loads(replicate.RESULT.read_text(encoding="utf-8"))
    negative = json.loads(negative_control.RESULT.read_text(encoding="utf-8"))
    if (
        replicate_result["gate"]["checks"].get("negative_population") is not False
        or any(not value for key, value in replicate_result["gate"]["checks"].items() if key != "negative_population")
        or negative["decision"] != "supports_qualified_synthetic_echo_ownership_training_family"
    ):
        raise RuntimeError("synthetic ghost failure class is not sufficiently qualified")
    if echo.PROTOCOL["source_echo_short_frames"] != PROTOCOL["echo_frames"]:
        raise RuntimeError("retraining changes qualified echo duration")
    smoke = _smoke()
    payload = {
        "schema_version": 1,
        "kind": "passage_echo_exit_relearn_v1_freeze",
        "date": DATE, "status": "frozen_before_training_synthetic_generation",
        "question": "Can P065's own final exit causal block and head learn to suppress independently reproduced false second crossing peaks under a fixed brief source echo without losing true same-direction multiplicity?",
        "architecture": "Exactly P065, with its final exit causal convolutional block and exit head trainable; all other network parameters, decoder, support, settlement, thresholds and entry behavior fixed.",
        "training_data": "Prediction-independent synthetic broad worlds plus paired clean/2-frame-source-ghost local worlds; each pair gets separate stream/truth keys to prevent cross-arm matching.",
        "protocol": PROTOCOL,
        "validation_gate": "Epoch >0, baseline ghost FP and duplicates each >=2, selected ghost FP reduction >=2, full FP+FN reduction >=2, overall TP nondecreasing, FP/duplicates/wrong-direction nonincreasing, protected broad and clean/ghost family FP+FN nonincreasing.",
        "independent_gate": "Candidate frozen on validation; newly generated independent worlds must meet the same non-regression checks plus >=2 ghost FP reduction; no re-selection on independent.",
        "data_policy": "synthetic-only train/validation/independent selection; independent generated only after validation gate; reviewed real held until frozen candidate passes",
        "technical_smoke": smoke,
        "production_action": "none_P065_retained",
        "sources": {name: sha256_file(path) for name, path in _sources().items()},
    }
    _write(FREEZE, payload)
    return payload


def _broad(split: str, seed: int, counts: Mapping[str, int]) -> list[training.SceneCrossingExample]:
    return training.build_examples(
        split=split, scale=PROTOCOL["broad_scale"], seed=seed,
        multi_crossing=int(counts["multi_crossing"]),
        continuous_stream=int(counts["continuous_stream"]),
        local_multiplicity=int(counts["local_multiplicity"]),
        handoff_robustness=int(counts["handoff_robustness"]),
        dense_crowd=int(counts["dense_crowd"]),
        tangential_edge_transfer=int(counts["tangential_edge_transfer"]),
        source_fps_values=PROTOCOL["broad_source_fps"],
        dataset_workers=PROTOCOL["dataset_workers"],
    )


def _rekey(example: training.SceneCrossingExample, *, arm: str, pattern: str):
    world_id = f"{example.world_id}:echo_{arm}"
    truth = tuple(replace(row, world_id=world_id) for row in example.truth_events)
    observable = frozenset(
        updated.key for old, updated in zip(example.truth_events, truth, strict=True)
        if old.key in example.observable_event_keys
    )
    return replace(
        example, world_id=world_id, family=f"echo_{pattern}_{arm}",
        truth_events=truth, observable_event_keys=observable,
    )


def _echo(split: str, seed: int, count: int) -> tuple[list[training.SceneCrossingExample], dict]:
    worlds = generate_local_multiplicity_worlds(count, split=split, base_seed=seed)
    examples: list[training.SceneCrossingExample] = []
    rows = {name: {"worlds": 0, "ghosts": 0} for name in ECHO_PATTERNS}
    for index, world in enumerate(worlds):
        if world.pattern not in ECHO_PATTERNS:
            continue
        item = CurriculumWorld(family=world.pattern, world=world)
        generated = samples_for_world(item, retain_scorer_labels=True, start_observe_seconds=1.0)
        if generated.tape is None:
            raise RuntimeError("echo training world missing production-shaped tape")
        truth = _truth_events(item)
        actor = next((row.actor_id for row in truth if row.direction == "exit"), None)
        if actor is None:
            actor = next((row.actor_id for row in world.actors if row.scenario == "inside_passby"), None)
        if actor is None:
            raise RuntimeError("echo negative control missing inside passby")
        destination = actor
        if not any(row.get("actor_id") == actor and row.get("camera_role") == "outside" for row in generated.scorer_labels):
            destination = next((row.actor_id for row in world.actors if row.scenario == "hall_passby"), "")
        for arm in PROTOCOL["echo_arms"]:
            tape, meta = echo._inject(
                generated.tape, generated.scorer_labels,
                actor=actor, destination_actor=destination,
                echo_frames=0 if arm == "clean" else PROTOCOL["echo_frames"],
                destination_rebirth=False,
            )
            if arm == "ghost" and meta.get("ghost_frames") == PROTOCOL["echo_frames"]:
                rows[world.pattern]["ghosts"] += 1
            example = route._example(item, tape, generated.observable_event_keys)
            examples.append(_rekey(example, arm=arm, pattern=world.pattern))
        rows[world.pattern]["worlds"] += 1
        if (index + 1) % 64 == 0:
            print(json.dumps({"phase": "echo_dataset", "split": split, "generated": index + 1, "total": count}), flush=True)
    return examples, rows


def _split(split: str, broad_seed: int, echo_seed: int, broad_counts: Mapping[str, int], echo_count: int):
    broad = _broad(f"{split}-broad", broad_seed, broad_counts)
    injected, stats = _echo(f"{split}-echo", echo_seed, echo_count)
    combined = [*broad, *injected]
    if len({example.world_id for example in combined}) != len(combined):
        raise AssertionError("echo split has duplicate event-stream keys")
    return combined, [row for row in injected if row.family.endswith("_ghost")], {
        "broad_worlds": len(broad), "echo_examples": len(injected),
        "total_examples": len(combined), "echo_patterns": stats,
    }


def _fam_error(metrics: Mapping[str, Any], name: str) -> int:
    row = metrics["by_family"].get(name, {})
    return int(row.get("fp", 0)) + int(row.get("fn", 0))


def _gate(baseline: Mapping[str, Any], candidate: Mapping[str, Any],
          ghost_base: Mapping[str, Any], ghost_candidate: Mapping[str, Any],
          *, min_ghost_fp_gain: int) -> dict:
    full = baseline["confusion"]
    cand = candidate["confusion"]
    before = ghost_base["confusion"]
    after = ghost_candidate["confusion"]
    checks = {
        "overall_tp": int(cand["tp"]) >= int(full["tp"]),
        "overall_fp": int(cand["fp"]) <= int(full["fp"]),
        "overall_duplicates": int(candidate["duplicates"]) <= int(baseline["duplicates"]),
        "overall_wrong_direction": int(candidate["wrong_direction"]) <= int(baseline["wrong_direction"]),
        "overall_error_reduction": (int(full["fp"]) + int(full["fn"])) - (int(cand["fp"]) + int(cand["fn"])) >= PROTOCOL["min_overall_error_reduction"],
        "ghost_fp_reduction": int(before["fp"]) - int(after["fp"]) >= min_ghost_fp_gain,
        "ghost_tp": int(after["tp"]) >= int(before["tp"]),
        "ghost_duplicates": int(ghost_candidate["duplicates"]) <= int(ghost_base["duplicates"]),
        "ghost_wrong_direction": int(ghost_candidate["wrong_direction"]) <= int(ghost_base["wrong_direction"]),
    }
    for family in PROTECTED:
        checks[f"family_{family}"] = _fam_error(candidate, family) <= _fam_error(baseline, family)
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "overall_tp_delta": int(cand["tp"]) - int(full["tp"]),
        "overall_fp_delta": int(cand["fp"]) - int(full["fp"]),
        "overall_duplicate_delta": int(candidate["duplicates"]) - int(baseline["duplicates"]),
        "ghost_fp_reduction": int(before["fp"]) - int(after["fp"]),
    }


def _selector(dev, ghost_dev, baseline, ghost_base, *, thresholds, prominence, device):
    def key(model) -> tuple[float, ...]:
        current = training.evaluate(model, dev, thresholds=thresholds, peak_prominence=prominence, device=device)
        ghost = training.evaluate(model, ghost_dev, thresholds=thresholds, peak_prominence=prominence, device=device)
        safety = (
            max(0, current["confusion"]["fp"] - baseline["confusion"]["fp"]),
            max(0, current["duplicates"] - baseline["duplicates"]),
            max(0, current["wrong_direction"] - baseline["wrong_direction"]),
            max(0, baseline["confusion"]["tp"] - current["confusion"]["tp"]),
            max(0, ghost_base["confusion"]["tp"] - ghost["confusion"]["tp"]),
        )
        family_excess = [max(0, _fam_error(current, family) - _fam_error(baseline, family)) for family in PROTECTED]
        return (
            float(max(safety)), float(sum(safety)),
            float(max(family_excess, default=0)), float(sum(family_excess)),
            float(ghost["confusion"]["fp"] + ghost["confusion"]["fn"]),
            float(current["confusion"]["fp"] + current["confusion"]["fn"]),
            float(-current["confusion"]["tp"]),
            float(current["duplicates"]), float(current["wrong_direction"]),
        )
    return key


def run() -> dict:
    _require_freeze()
    if any(path.exists() for path in (RESULT, RUN_STATE, SELECTED)):
        raise RuntimeError("echo-exit trial already started")
    if not torch.cuda.is_available():
        raise RuntimeError("echo-exit training requires laptop CUDA")
    configure_development_environment()
    lower_current_process_priority()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(PROTOCOL["model_seed"])
    torch.manual_seed(PROTOCOL["model_seed"])
    torch.cuda.manual_seed_all(PROTOCOL["model_seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda")
    with exclusive_heavy_job(ROOT, action="echo-exit-relearn-v1"):
        _write(RUN_STATE, {"date": DATE, "stage": "building_fresh_train_validation"})
        train, _train_ghost, train_info = _split(
            "echo-exit-relearn-v1-train", PROTOCOL["train_broad_seed"], PROTOCOL["train_echo_seed"],
            PROTOCOL["broad_train_counts"], PROTOCOL["echo_train_worlds"],
        )
        dev, ghost_dev, dev_info = _split(
            "echo-exit-relearn-v1-validation", PROTOCOL["validation_broad_seed"], PROTOCOL["validation_echo_seed"],
            PROTOCOL["broad_validation_counts"], PROTOCOL["echo_validation_worlds"],
        )
        _require_freeze()
        source, metadata, digest = base._source_model()
        thresholds = tuple(tuple(float(x) for x in row) for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        _write(RUN_STATE, {"date": DATE, "stage": "scoring_fresh_validation_baseline", "train_info": train_info, "validation_info": dev_info})
        baseline = training.evaluate(source.to(device), dev, thresholds=thresholds, peak_prominence=prominence, device=device)
        ghost_base = training.evaluate(source, ghost_dev, thresholds=thresholds, peak_prominence=prominence, device=device)
        source.cpu()
        result: dict[str, Any] = {
            "schema_version": 1, "kind": "passage_echo_exit_relearn_v1_result",
            "date": DATE, "freeze_sha256": sha256_file(FREEZE), "source_p065_sha256": digest,
            "train_info": train_info, "validation_info": dev_info,
            "baseline": base._compact(baseline), "baseline_ghost": base._compact(ghost_base),
            "data_policy": "synthetic-only; independent unopened until validation acceptance; no reviewed-real used",
            "production_action": "none_P065_retained",
        }
        if (
            int(ghost_base["confusion"]["fp"]) < PROTOCOL["min_validation_echo_baseline_fp"]
            or int(ghost_base["duplicates"]) < PROTOCOL["min_validation_echo_baseline_duplicates"]
        ):
            result.update(decision="reject_insufficient_fresh_echo_baseline_stress", independent_generated=False)
            _write(RESULT, result)
            _write(RUN_STATE, {"date": DATE, "stage": "completed", "decision": result["decision"]})
            return result
        candidate = _candidate(source)
        _write(RUN_STATE, {"date": DATE, "stage": "training_exit_last_temporal_and_head", "train_info": train_info, "validation_info": dev_info, "baseline": base._compact(baseline), "baseline_ghost": base._compact(ghost_base)})
        selector = _selector(dev, ghost_dev, baseline, ghost_base, thresholds=thresholds, prominence=prominence, device=device)
        candidate, epoch, loss, history = training.train_model(
            train, dev, model_seed=PROTOCOL["model_seed"],
            epochs=PROTOCOL["epochs"], batch_size=PROTOCOL["batch_size"],
            learning_rate=PROTOCOL["learning_rate"], device=device,
            initial_model=candidate,
            source_preservation_weight=PROTOCOL["source_preservation_weight"],
            selection_key_fn=selector,
        )
        validation = training.evaluate(candidate, dev, thresholds=thresholds, peak_prominence=prominence, device=device)
        validation_ghost = training.evaluate(candidate, ghost_dev, thresholds=thresholds, peak_prominence=prominence, device=device)
        gate = _gate(baseline, validation, ghost_base, validation_ghost, min_ghost_fp_gain=PROTOCOL["min_validation_echo_fp_reduction"])
        result.update(
            selected_epoch=int(epoch), selected_dev_loss=float(loss), history=history,
            validation=base._compact(validation), validation_ghost=base._compact(validation_ghost),
            validation_gate=gate,
        )
        if epoch <= 0 or not gate["pass"]:
            result.update(decision="reject_echo_exit_relearn_before_independent", independent_generated=False, next_action="Close this head/last-temporal architecture without tuning on consumed validation; consider explicit per-tracklet ownership learning.")
            _write(RESULT, result)
            _write(RUN_STATE, {"date": DATE, "stage": "completed", "decision": result["decision"]})
            return result

        _write(RUN_STATE, {"date": DATE, "stage": "building_unopened_independent_synthetic", "selected_epoch": int(epoch), "validation_gate": gate})
        independent, independent_ghost, independent_info = _split(
            "echo-exit-relearn-v1-independent", PROTOCOL["independent_broad_seed"], PROTOCOL["independent_echo_seed"],
            PROTOCOL["broad_independent_counts"], PROTOCOL["echo_independent_worlds"],
        )
        # _candidate(source) trains in place. The independent baseline must be
        # loaded anew from the frozen P065 checkpoint, never from that trained
        # object. Otherwise the control and candidate silently become identical.
        independent_source, _baseline_metadata, independent_digest = base._source_model()
        if independent_digest != digest:
            raise RuntimeError("independent P065 control changed after freeze")
        independent_baseline = training.evaluate(independent_source.to(device), independent, thresholds=thresholds, peak_prominence=prominence, device=device)
        independent_baseline_ghost = training.evaluate(independent_source, independent_ghost, thresholds=thresholds, peak_prominence=prominence, device=device)
        independent_candidate = training.evaluate(candidate, independent, thresholds=thresholds, peak_prominence=prominence, device=device)
        independent_candidate_ghost = training.evaluate(candidate, independent_ghost, thresholds=thresholds, peak_prominence=prominence, device=device)
        independent_gate = _gate(independent_baseline, independent_candidate, independent_baseline_ghost, independent_candidate_ghost, min_ghost_fp_gain=PROTOCOL["min_independent_echo_fp_reduction"])
        accepted = independent_gate["pass"]
        result.update(
            decision="supports_frozen_echo_exit_candidate_for_reviewed_real" if accepted else "reject_echo_exit_relearn_on_independent",
            independent_generated=True,
            independent_info=independent_info,
            independent_baseline=base._compact(independent_baseline),
            independent_baseline_ghost=base._compact(independent_baseline_ghost),
            independent_candidate=base._compact(independent_candidate),
            independent_candidate_ghost=base._compact(independent_candidate_ghost),
            independent_gate=independent_gate,
            next_action="If accepted: freeze candidate, prove incremental serving parity and run reviewed-real regression on laptop before any Jetson deployment. If rejected: do not retune on independent.",
        )
        if accepted:
            SELECTED.parent.mkdir(parents=True, exist_ok=True)
            payload = torch.load(base.SOURCE, map_location="cpu", weights_only=True)
            payload["state_dict"] = {name: value.detach().cpu().clone() for name, value in candidate.state_dict().items()}
            training_meta = dict(payload["training"])
            training_meta["echo_exit_relearn_freeze_sha256"] = sha256_file(FREEZE)
            training_meta["data_policy"] = "synthetic_only"
            payload["training"] = training_meta
            torch.save(payload, SELECTED)
            loaded, _meta, _digest = live.load_scene_crossing_checkpoint(SELECTED)
            with torch.inference_mode():
                a = training._logits_for_examples(candidate.cpu(), dev[:3], device=torch.device("cpu"))
                b = training._logits_for_examples(loaded, dev[:3], device=torch.device("cpu"))
            parity = max(float((x - y).abs().max()) for x, y in zip(a, b, strict=True))
            if parity > 1e-6:
                raise RuntimeError(f"selected P065 compatible checkpoint failed load parity: {parity}")
            result["selected_checkpoint"] = str(SELECTED.relative_to(ROOT)).replace("\\", "/")
            result["selected_checkpoint_sha256"] = sha256_file(SELECTED)
            result["selected_checkpoint_batch_parity"] = parity
        _write(RESULT, result)
        _write(RUN_STATE, {"date": DATE, "stage": "completed", "decision": result["decision"]})
        return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    print(json.dumps(freeze() if args.freeze else run(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
