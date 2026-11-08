"""Fresh-seed qualification of the frozen auxiliary relation event path.

The consumed-data probe selects this architecture, never its fresh data.
Independent dev is generated only after a safe fresh-validation selection.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random

import torch

from pipeline.passage.experiment.auxiliary_relation_event_path import run as probe
from pipeline.passage.experiment.auxiliary_relation_event_path import route_labels
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.resource_policy import (
    configure_development_environment,
    exclusive_heavy_job,
    lower_current_process_priority,
)
from pipeline.passage.training.source_binding import sha256_file


ROOT = probe.ROOT
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
FREEZE = RECEIPTS / "auxiliary-relation-event-path-fresh-v1-freeze-20261108.json"
RESULT = RECEIPTS / "auxiliary-relation-event-path-fresh-v1-result-20261108.json"
RUN_STATE = RECEIPTS / "auxiliary-relation-event-path-fresh-v1-run-state-20261108.json"
SELECTED = ROOT / "pipeline/passage/experiment/auxiliary_relation_event_path/output/fresh-v1-candidate.pt"

# Keep the exact architecture, optimizer, and selection rule from the consumed probe.
# Change only the synthetic populations. The model initialization seed remains
# fixed so the new split isolates the data-generalization question.
PROTOCOL = {
    "train_seed": 2026113901,
    "validation_seed": 2026113902,
    "independent_dev_seed": 2026113903,
    "train_counts": dict(probe.PROTOCOL["train_counts"]),
    "validation_counts": dict(probe.PROTOCOL["dev_counts"]),
    "independent_dev_counts": dict(probe.PROTOCOL["dev_counts"]),
    "scale": 0.001,
    "source_fps": list(probe.PROTOCOL["source_fps"]),
    "workers": int(probe.PROTOCOL["dataset_workers"]),
    "model_seed": int(probe.PROTOCOL["model_seed"]),
}


def _write_state(stage: str, **data: object) -> None:
    probe._write_json(RUN_STATE, {"stage": stage, "date": "2026-11-08", **data})


def _require_freeze() -> dict:
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if frozen["protocol"] != PROTOCOL:
        raise RuntimeError("fresh split protocol changed after freeze")
    sources = frozen["sources"]
    for name, path in {
        "launcher": Path(__file__),
        "consumed_probe": Path(probe.__file__),
        "route_labels": Path(route_labels.__file__),
        "consumed_result": probe.RESULT,
        "source_p065": probe.SOURCE,
    }.items():
        if sources[name] != sha256_file(path):
            raise RuntimeError(f"fresh freeze source changed: {name}")
    probe._require_freeze()
    return frozen


def freeze() -> dict:
    if any(path.exists() for path in (FREEZE, RESULT, RUN_STATE, SELECTED)):
        raise RuntimeError("fresh experiment already started")
    probe._require_freeze()
    consumed = json.loads(probe.RESULT.read_text(encoding="utf-8"))
    if (
        consumed.get("decision") != "supports_fresh_auxiliary_relation_event_path_trial"
        or not consumed["event_gate"]["pass"]
        or consumed["pair_metrics"]["dev_auc"] < probe.PROTOCOL["pair_dev_auc_min"]
    ):
        raise RuntimeError("consumed probe does not authorize fresh-seed trial")
    payload = {
        "kind": "passage_auxiliary_relation_event_path_fresh_v1_freeze",
        "schema_version": 1,
        "date": "2026-11-08",
        "status": "frozen_before_fresh_synthetic_generation",
        "question": "Does the same auxiliary-supervised anonymous relation path improve settled crossings on untouched synthetic worlds?",
        "protocol": PROTOCOL,
        "architecture_and_training": "Unchanged consumed auxiliary relation v1 architecture and training protocol, including model initialization, pair-loss epoch selection and safety-first event selection",
        "validation_gate": "Pair AUC >= 0.80; selected event epoch > 0; event FP+FN gain >= 2; TP nondecreasing; FP, duplicates and wrong-direction nonincreasing; each protected-family FP+FN nonincreasing",
        "independent_dev_gate": "Without selecting or tuning on independent dev: FP+FN gain >= 2; TP nondecreasing; FP, duplicates and wrong-direction nonincreasing; each protected-family FP+FN nonincreasing",
        "independent_policy": "Generate independent dev only after fresh validation passes. Do not retrain, tune or reselect after opening it.",
        "production_action": "none_P065_retained",
        "reviewed_real_used": False,
        "sources": {
            name: sha256_file(path)
            for name, path in {
                "launcher": Path(__file__),
                "consumed_probe": Path(probe.__file__),
                "route_labels": Path(route_labels.__file__),
                "consumed_result": probe.RESULT,
                "source_p065": probe.SOURCE,
            }.items()
        },
    }
    probe._write_json(FREEZE, payload)
    return payload


def _build(split: str, seed: int, counts: dict) -> list[route_labels.RoutedExample]:
    return route_labels.build_routed_examples(
        split,
        seed=seed,
        scale=PROTOCOL["scale"],
        counts=counts,
        source_fps=PROTOCOL["source_fps"],
        workers=PROTOCOL["workers"],
    )


def run() -> dict:
    _require_freeze()
    if any(path.exists() for path in (RESULT, RUN_STATE, SELECTED)):
        raise RuntimeError("fresh experiment already started")
    if not torch.cuda.is_available():
        raise RuntimeError("fresh relation trial requires CUDA")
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

    with exclusive_heavy_job(ROOT, action="auxiliary-relation-event-path-fresh-v1"):
        _write_state("building_fresh_train_validation")
        train_rows = _build("aux-relation-fresh-v1-train", PROTOCOL["train_seed"], PROTOCOL["train_counts"])
        validation_rows = _build("aux-relation-fresh-v1-validation", PROTOCOL["validation_seed"], PROTOCOL["validation_counts"])
        _require_freeze()
        source, metadata, digest = probe._source_model()
        thresholds = tuple(tuple(float(x) for x in row) for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        _write_state("training_fresh_pair_encoder", train_worlds=len(train_rows), validation_worlds=len(validation_rows))
        train_features, train_labels, train_population = probe._pair_dataset(source, train_rows, device=device)
        validation_features, validation_labels, validation_population = probe._pair_dataset(source, validation_rows, device=device)
        pair_encoder, pair_metrics = probe._train_pair_encoder(
            train_features, train_labels, validation_features, validation_labels, device=device
        )
        result = {
            "kind": "passage_auxiliary_relation_event_path_fresh_v1_result",
            "schema_version": 1,
            "date": "2026-11-08",
            "source_p065_sha256": digest,
            "freeze_sha256": sha256_file(FREEZE),
            "train_worlds": len(train_rows),
            "validation_worlds": len(validation_rows),
            "train_pair_population": train_population,
            "validation_pair_population": validation_population,
            "pair_metrics": pair_metrics,
            "production_action": "none_P065_retained",
            "reviewed_real_used": False,
        }
        if pair_metrics["dev_auc"] < probe.PROTOCOL["pair_dev_auc_min"]:
            result.update(decision="rejected_before_event_adapter", independent_dev_generated=False)
            probe._write_json(RESULT, result)
            _write_state("completed", decision=result["decision"])
            return result

        train_examples = [row.example for row in train_rows]
        validation_examples = [row.example for row in validation_rows]
        baseline = training.evaluate(source.to(device), validation_examples, thresholds=thresholds, peak_prominence=prominence, device=device)
        source.cpu()
        candidate = probe._candidate_model(source, pair_encoder.state_dict())
        with torch.inference_mode():
            check_examples = validation_examples[:8]
            reference = training._logits_for_examples(source, check_examples, device=torch.device("cpu"))
            candidate_logits = training._logits_for_examples(candidate, check_examples, device=torch.device("cpu"))
            parity = max(float((left - right).abs().max().item()) for left, right in zip(reference, candidate_logits, strict=True))
        if parity > 1e-6:
            raise RuntimeError(f"zero adapter broke source parity: {parity}")
        _write_state("training_fresh_event_adapter", pair_auc=pair_metrics["dev_auc"], parity=parity)
        selection = probe._selection_key_fn(validation_examples, baseline, thresholds=thresholds, prominence=prominence, device=device)
        candidate, epoch, loss, history = training.train_model(
            train_examples,
            validation_examples,
            model_seed=PROTOCOL["model_seed"],
            epochs=probe.PROTOCOL["event_epochs"],
            batch_size=probe.PROTOCOL["event_batch_size"],
            learning_rate=probe.PROTOCOL["event_learning_rate"],
            device=device,
            initial_model=candidate,
            source_preservation_weight=probe.PROTOCOL["event_source_preservation_weight"],
            selection_key_fn=selection,
        )
        validation_candidate = training.evaluate(candidate, validation_examples, thresholds=thresholds, peak_prominence=prominence, device=device)
        validation_gate = probe._event_gate(baseline, validation_candidate)
        result.update(
            initial_parity_max_abs_logit_error=parity,
            selected_event_epoch=epoch,
            selected_event_dev_loss=loss,
            event_history=history,
            validation_baseline=probe._compact(baseline),
            validation_candidate=probe._compact(validation_candidate),
            validation_gate=validation_gate,
        )
        if epoch <= 0 or not validation_gate["pass"]:
            result.update(decision="rejected_before_independent_dev", independent_dev_generated=False)
            probe._write_json(RESULT, result)
            _write_state("completed", decision=result["decision"])
            return result

        _write_state("building_independent_dev", selected_event_epoch=epoch, validation_gate=validation_gate)
        independent_rows = _build("aux-relation-fresh-v1-independent", PROTOCOL["independent_dev_seed"], PROTOCOL["independent_dev_counts"])
        independent_examples = [row.example for row in independent_rows]
        independent_baseline = training.evaluate(source.to(device), independent_examples, thresholds=thresholds, peak_prominence=prominence, device=device)
        independent_candidate = training.evaluate(candidate.to(device), independent_examples, thresholds=thresholds, peak_prominence=prominence, device=device)
        independent_gate = probe._event_gate(independent_baseline, independent_candidate)
        accepted = independent_gate["pass"]
        result.update(
            decision="supports_frozen_candidate_for_reviewed_real" if accepted else "rejected_on_independent_dev",
            independent_dev_generated=True,
            independent_worlds=len(independent_rows),
            independent_baseline=probe._compact(independent_baseline),
            independent_candidate=probe._compact(independent_candidate),
            independent_gate=independent_gate,
            next_action="Integrate and freeze candidate before reviewed-real replay; do not deploy" if accepted else "Close architecture; do not tune on independent dev",
        )
        if accepted:
            SELECTED.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": {key: value.detach().cpu() for key, value in candidate.state_dict().items()}, "source_metadata": metadata, "freeze_sha256": sha256_file(FREEZE)}, SELECTED)
            result["selected_prototype"] = str(SELECTED.relative_to(ROOT)).replace("\\", "/")
            result["selected_prototype_sha256"] = sha256_file(SELECTED)
        probe._write_json(RESULT, result)
        _write_state("completed", decision=result["decision"])
        return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    print(json.dumps(freeze() if args.freeze else run(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
