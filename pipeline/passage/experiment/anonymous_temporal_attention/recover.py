"""Recover the frozen V1 attention run after a scoring-only device abort.

The original scientific run completed train/validation generation, selected
epoch 7, and generated independent dev. It then failed before the first
independent-dev score because the reloaded P065 baseline remained on CPU while
evaluation tensors were on CUDA. This helper never regenerates data and never
changes a scientific setting. It binds the exact cached datasets, reconstructs
the deterministic selected model, verifies the pre-abort selection, and then
performs the originally frozen independent-dev comparison once.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

import torch

from pipeline.passage.experiment.anonymous_temporal_attention import run as trial
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.resource_policy import exclusive_heavy_job
from pipeline.passage.training.source_binding import sha256_file


ROOT = Path(__file__).resolve().parents[4]
ABORT = ROOT / "pipeline/passage/benchmark/receipts/anonymous-temporal-attention-v1-execution-abort-20261106.json"
RECOVERY_FREEZE = ROOT / "pipeline/passage/benchmark/receipts/anonymous-temporal-attention-v1-recovery-freeze-20261106.json"
RECOVERY_STATE = ROOT / "pipeline/passage/benchmark/receipts/anonymous-temporal-attention-v1-recovery-run-state-20261106.json"
INVALID_RETRY_RESULT = ROOT / "pipeline/passage/benchmark/receipts/anonymous-temporal-attention-v1-invalid-cpu-retry-result-20261106.json"
INVALID_RETRY_STATE = ROOT / "pipeline/passage/benchmark/receipts/anonymous-temporal-attention-v1-invalid-cpu-retry-run-state-20261106.json"
TECHNICAL_CRASH = ROOT / "pipeline/passage/benchmark/receipts/anonymous-temporal-attention-v1-technical-crash-20261106.json"
INVALID_RETRY_BRANCH = ROOT / "pipeline/passage/output/tmp/anonymous-temporal-attention-v1-invalid-cpu-retry-20261106.pt"
FRESH_INDEPENDENT_DEV_SEED = 2026122941

CACHE_ROOT = ROOT / "pipeline/passage/training/output/scene-crossing-datasets"
CACHES = {
    "train": {
        "path": CACHE_ROOT / "c6824d2ef773887eff0af5bcfc696c8f30a65b9e38008d15f8350dd636f97b24.pt",
        "sha256": "655e4acb27789dd5f3341474cb18c24bf773096ed714b2dd89ead80ea0a5fb45",
        "split": "anonymous-attention-train-v1",
        "seed": 2026122931,
        "worlds": 246,
    },
    "validation": {
        "path": CACHE_ROOT / "071ddeb052644abd2e222416f3278ccf0863a3f7a6219e9bd34fc95592e44e51.pt",
        "sha256": "2e510adc85881ab4b8d4171befc20de9a23a65c5da3e444459200a5bc7a6abce",
        "split": "anonymous-attention-validation-v1",
        "seed": 2026122932,
        "worlds": 124,
    },
    "consumed_independent_dev": {
        "path": CACHE_ROOT / "3e6c16cf3ce811a09f1e15424bdfa766877f091ee7515b4d703e4c52cf4b71b8.pt",
        "sha256": "fa0f32c32f9da56c59c269540554e3b7443734c549fb960ae603fdda28752378",
        "split": "anonymous-attention-independent-dev-v1",
        "seed": 2026122933,
        "worlds": 124,
    },
}

EXPECTED_SELECTION = {
    "epoch": 7,
    "dev_loss": 0.007640805329424354,
    "runtime_key": [35.0, 77.0, 28.0, 5.0, 17.0, -0.7867036011080333],
}


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(dict(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    json.loads(temporary.read_text(encoding="utf-8"))
    temporary.replace(path)


def _cache_manifest() -> dict[str, Any]:
    output: dict[str, Any] = {}
    for name, spec in CACHES.items():
        path = Path(spec["path"])
        if not path.is_file():
            raise FileNotFoundError(path)
        digest = sha256_file(path)
        if digest != spec["sha256"]:
            raise RuntimeError(f"{name} cache changed: {digest}")
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        binding = payload.get("binding") or {}
        if binding.get("split") != spec["split"] or int(binding.get("seed", -1)) != int(spec["seed"]):
            raise RuntimeError(f"{name} cache binding changed: {binding}")
        if len(payload.get("examples") or ()) != int(spec["worlds"]):
            raise RuntimeError(f"{name} cache population changed")
        output[name] = {
            "path": str(path.relative_to(ROOT)),
            "sha256": digest,
            "split": spec["split"],
            "seed": int(spec["seed"]),
            "worlds": int(spec["worlds"]),
        }
    return output


def _load_examples(name: str):
    spec = CACHES[name]
    path = Path(spec["path"])
    if sha256_file(path) != spec["sha256"]:
        raise RuntimeError(f"{name} cache changed before load")
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    return [
        training._example_from_cache(
            row, supervision_policy=training.DEFAULT_SUPERVISION_POLICY
        )
        for row in payload["examples"]
    ]


def freeze() -> dict[str, Any]:
    if ABORT.exists() or RECOVERY_FREEZE.exists() or RECOVERY_STATE.exists():
        raise RuntimeError("anonymous attention recovery artifacts already exist")
    if trial.RESULT.exists() or trial.BRANCH.exists():
        raise RuntimeError("scientific result/branch already exists; recovery is invalid")
    original_freeze = trial._require_freeze()
    for path in (INVALID_RETRY_RESULT, INVALID_RETRY_STATE, TECHNICAL_CRASH, INVALID_RETRY_BRANCH):
        if not path.is_file():
            raise FileNotFoundError(path)
    invalid_result = json.loads(INVALID_RETRY_RESULT.read_text(encoding="utf-8"))
    invalid_state = json.loads(INVALID_RETRY_STATE.read_text(encoding="utf-8"))
    if invalid_result.get("helper_sha256") != original_freeze.get("helper_sha256"):
        raise RuntimeError("invalid retry did not use the frozen helper")
    if int(invalid_result.get("selected_epoch", -1)) != 6:
        raise RuntimeError("invalid CPU retry no longer records selected epoch 6")
    if invalid_state.get("stage") != "completed" or int(invalid_state.get("selected_epoch", -1)) != 6:
        raise RuntimeError(f"unexpected invalid retry state: {invalid_state}")
    caches = _cache_manifest()

    abort = {
        "schema_version": 1,
        "kind": "passage_anonymous_temporal_attention_v1_execution_abort",
        "date": "2026-11-06",
        "decision": "execution_aborted_before_first_independent_dev_score",
        "failure_stage": "independent_dev_baseline_scoring",
        "error": (
            "RuntimeError: evaluation tensors were on cuda:0 while the newly reloaded "
            "P065 baseline remained on CPU"
        ),
        "scientific_state_before_abort": {
            "train_generated": True,
            "validation_generated": True,
            "training_completed": True,
            "selected_epoch": int(EXPECTED_SELECTION["epoch"]),
            "selected_validation_loss": float(EXPECTED_SELECTION["dev_loss"]),
            "selected_validation_runtime_key": list(EXPECTED_SELECTION["runtime_key"]),
            "independent_dev_generated": True,
            "independent_dev_scored": False,
            "result_written": False,
            "branch_written": False,
            "reviewed_real_used": False,
        },
        "cache_manifest": caches,
        "original_freeze": {
            "path": str(trial.FREEZE.relative_to(ROOT)),
            "sha256": sha256_file(trial.FREEZE),
            "helper_sha256": original_freeze["helper_sha256"],
        },
        "original_cuda_selection_observed_before_abort": {
            "selected_epoch": int(EXPECTED_SELECTION["epoch"]),
            "selected_validation_loss": float(EXPECTED_SELECTION["dev_loss"]),
            "selected_validation_runtime_key": list(EXPECTED_SELECTION["runtime_key"]),
            "note": (
                "The first run selected this state on CUDA and then failed at baseline scoring. "
                "Its transient run-state was later overwritten by the invalid CPU retry; these "
                "values are the captured pre-abort console/run-state values and must be reproduced "
                "exactly before any fresh independent-dev score."
            ),
        },
        "invalid_cpu_retry": {
            "result_path": str(INVALID_RETRY_RESULT.relative_to(ROOT)),
            "result_sha256": sha256_file(INVALID_RETRY_RESULT),
            "run_state_path": str(INVALID_RETRY_STATE.relative_to(ROOT)),
            "run_state_sha256": sha256_file(INVALID_RETRY_STATE),
            "branch_sha256": sha256_file(INVALID_RETRY_BRANCH),
            "selected_epoch": 6,
            "reason_invalid": (
                "The retry ran under the system Python where torch.cuda.is_available() was false. "
                "Changing the execution device changed the frozen validation selection from CUDA "
                "epoch 7 to CPU epoch 6. Its independent-dev score therefore cannot qualify the "
                "original frozen candidate and dev seed 2026122933 is retired."
            ),
            "detailed_metrics_used_for_recovery_selection": False,
        },
        "technical_crash_receipt": {
            "path": str(TECHNICAL_CRASH.relative_to(ROOT)),
            "sha256": sha256_file(TECHNICAL_CRASH),
        },
        "seed_disposition": (
            "Original train/validation/model seeds are consumed and may only reconstruct the "
            "already-selected CUDA candidate from exact cached train/validation bytes. Original "
            "independent-dev seed 2026122933 is consumed by the invalid CPU retry and may not be "
            "scored again. Recovery must use the separately frozen fresh dev seed."
        ),
        "production_action": "none_P065_retained",
    }
    _write_json(ABORT, abort)

    recovery = {
        "schema_version": 1,
        "kind": "passage_anonymous_temporal_attention_v1_recovery_freeze",
        "date": "2026-11-06",
        "status": "frozen_before_deterministic_reconstruction_and_first_dev_score",
        "original_freeze_sha256": sha256_file(trial.FREEZE),
        "execution_abort_sha256": sha256_file(ABORT),
        "original_helper_sha256": original_freeze["helper_sha256"],
        "recovery_helper_sha256": sha256_file(Path(__file__)),
        "cache_manifest": caches,
        "expected_selection": EXPECTED_SELECTION,
        "fresh_independent_dev": {
            "seed": FRESH_INDEPENDENT_DEV_SEED,
            "split": "anonymous-attention-independent-dev-recovery-v1",
            "configuration": trial.PROTOCOL["independent_dev"],
        },
        "execution_device_contract": "CUDA is required to reproduce the original selected epoch-7 candidate.",
        "recovery_contract": (
            "No train/validation regeneration, no scientific setting change, no threshold search "
            "and no new selection. Reconstruct the deterministic CUDA-selected model from the exact "
            "frozen train/validation caches and original model seed, require epoch/loss/runtime-key "
            "parity, then generate one fresh independent-dev population from the predeclared seed "
            "and score it once. The consumed 2933 dev result is not used for selection or scoring."
        ),
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
    }
    _write_json(RECOVERY_FREEZE, recovery)
    return recovery


def _require_recovery_freeze() -> dict[str, Any]:
    if not RECOVERY_FREEZE.is_file() or not ABORT.is_file():
        raise FileNotFoundError("freeze the anonymous attention recovery first")
    payload = json.loads(RECOVERY_FREEZE.read_text(encoding="utf-8"))
    if payload.get("recovery_helper_sha256") != sha256_file(Path(__file__)):
        raise RuntimeError("recovery helper changed after freeze")
    if payload.get("original_freeze_sha256") != sha256_file(trial.FREEZE):
        raise RuntimeError("original scientific freeze changed")
    if payload.get("execution_abort_sha256") != sha256_file(ABORT):
        raise RuntimeError("execution-abort receipt changed")
    if payload.get("cache_manifest") != _cache_manifest():
        raise RuntimeError("recovery cache manifest changed")
    if trial.RESULT.exists() or trial.BRANCH.exists():
        raise RuntimeError("scientific result/branch already exists")
    return payload


def run() -> dict[str, Any]:
    frozen = _require_recovery_freeze()
    if RECOVERY_STATE.exists():
        raise RuntimeError("recovery already started; do not silently repeat")
    with exclusive_heavy_job(ROOT, action="anonymous-temporal-attention-v1-recovery"):
        _write_json(RECOVERY_STATE, {"stage": "loading_exact_caches", "date": "2026-11-06"})
        train = _load_examples("train")
        validation = _load_examples("validation")

        source, metadata, digest = trial._source_model()
        original_freeze = trial._require_freeze()
        if digest != original_freeze["source_p065"]["sha256"]:
            raise RuntimeError("P065 changed before recovery")
        thresholds = tuple(tuple(float(v) for v in row) for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        model = trial.AnonymousTemporalAttentionModel(source)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required to reconstruct the original frozen candidate")
        device = torch.device("cuda")
        _write_json(RECOVERY_STATE, {"stage": "deterministic_reconstruction", "date": "2026-11-06"})
        model, selected_epoch, selected_loss, history = training.train_model(
            train,
            validation,
            model_seed=int(trial.PROTOCOL["model_seed"]),
            epochs=int(trial.PROTOCOL["epochs"]),
            batch_size=int(trial.PROTOCOL["batch_size"]),
            learning_rate=float(trial.PROTOCOL["learning_rate"]),
            device=device,
            initial_model=model,
            source_preservation_weight=0.0,
            selection_key_fn=lambda candidate: trial._selection_key(
                candidate,
                validation,
                thresholds=thresholds,
                prominence=prominence,
                device=device,
            ),
        )
        expected = frozen["expected_selection"]
        selected_key = list(
            trial._selection_key(
                model,
                validation,
                thresholds=thresholds,
                prominence=prominence,
                device=device,
            )
        )
        if int(selected_epoch) != int(expected["epoch"]):
            raise RuntimeError(f"reconstruction epoch drift: {selected_epoch} != {expected['epoch']}")
        if abs(float(selected_loss) - float(expected["dev_loss"])) > 1e-12:
            raise RuntimeError(f"reconstruction loss drift: {selected_loss} != {expected['dev_loss']}")
        if any(abs(float(a) - float(b)) > 1e-12 for a, b in zip(selected_key, expected["runtime_key"], strict=True)):
            raise RuntimeError(f"reconstruction runtime-key drift: {selected_key} != {expected['runtime_key']}")

        # Dev seed 2933 was contaminated by an invalid CPU-only retry after the
        # original CUDA run aborted. Generate the separately frozen fresh dev
        # only after exact selected-state parity is established.
        _write_json(
            RECOVERY_STATE,
            {
                "stage": "building_fresh_independent_dev",
                "date": "2026-11-06",
                "selected_epoch": int(selected_epoch),
                "selected_validation_runtime_key": selected_key,
                "fresh_independent_dev_seed": FRESH_INDEPENDENT_DEV_SEED,
            },
        )
        independent = trial._build_examples(
            "anonymous-attention-independent-dev-recovery-v1",
            FRESH_INDEPENDENT_DEV_SEED,
            trial.PROTOCOL["independent_dev"],
        )
        _write_json(
            RECOVERY_STATE,
            {
                "stage": "first_valid_independent_dev_score",
                "date": "2026-11-06",
                "selected_epoch": int(selected_epoch),
                "selected_validation_runtime_key": selected_key,
                "fresh_independent_dev_seed": FRESH_INDEPENDENT_DEV_SEED,
                "fresh_independent_dev_worlds": len(independent),
            },
        )
        baseline_source, _baseline_meta, baseline_sha = trial._source_model()
        if baseline_sha != digest:
            raise RuntimeError("baseline source changed during recovery")
        baseline_source = baseline_source.to(device)
        model = model.to(device)
        baseline = trial._compact(
            training.evaluate(
                baseline_source,
                independent,
                thresholds=thresholds,
                peak_prominence=prominence,
                device=device,
            )
        )
        candidate = trial._compact(
            training.evaluate(
                model,
                independent,
                thresholds=thresholds,
                peak_prominence=prominence,
                device=device,
            )
        )
        acceptance = trial._acceptance(baseline, candidate)

        trainable = [name for name, p in model.named_parameters() if p.requires_grad]
        branch_state = {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
            if not name.startswith("source.")
        }
        if acceptance["pass"]:
            trial.BRANCH.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "kind": "anonymous_temporal_attention_v1_branch",
                    "source_p065_sha256": digest,
                    "protocol": trial.PROTOCOL,
                    "selected_epoch": int(selected_epoch),
                    "state_dict": branch_state,
                    "recovery_freeze_sha256": sha256_file(RECOVERY_FREEZE),
                },
                trial.BRANCH,
            )

        result = {
            "schema_version": 1,
            "kind": "passage_anonymous_temporal_attention_v1_result",
            "date": "2026-11-06",
            "decision": (
                "integrate_runtime_and_freeze_before_reviewed_real"
                if acceptance["pass"]
                else "reject_before_reviewed_real"
            ),
            "selected_epoch": int(selected_epoch),
            "selected_validation_loss": float(selected_loss),
            "selected_validation_runtime_key": selected_key,
            "history": history,
            "independent_dev_baseline": baseline,
            "independent_dev_candidate": candidate,
            "synthetic_acceptance": acceptance,
            "technical_smoke": original_freeze["technical_smoke"],
            "trainable_parameter_names": trainable,
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "branch": (
                None
                if not acceptance["pass"]
                else {
                    "path": str(trial.BRANCH.relative_to(ROOT)),
                    "sha256": sha256_file(trial.BRANCH),
                }
            ),
            "recovery_provenance": {
                "execution_abort": str(ABORT.relative_to(ROOT)),
                "execution_abort_sha256": sha256_file(ABORT),
                "recovery_freeze": str(RECOVERY_FREEZE.relative_to(ROOT)),
                "recovery_freeze_sha256": sha256_file(RECOVERY_FREEZE),
                "cache_manifest": frozen["cache_manifest"],
                "fresh_independent_dev": frozen["fresh_independent_dev"],
                "recovery_helper_sha256": sha256_file(Path(__file__)),
                "original_dev_2933_retired_without_use_for_recovery": True,
                "fresh_independent_dev_first_scored_here": True,
            },
            "reviewed_real_used": False,
            "production_action": "none_P065_retained",
            "seed_disposition": (
                "Original train/validation/model seeds consumed; exact cached bytes and the same "
                "model seed were used only to reconstruct the already-selected CUDA model. Dev "
                "2933 is retired after the invalid CPU retry. Fresh dev 2026122941 is consumed by "
                "this one valid independent-dev score."
            ),
            "helper_sha256": original_freeze["helper_sha256"],
        }
        trial._write_json(trial.RESULT, result)
        _write_json(
            RECOVERY_STATE,
            {
                "stage": "completed",
                "date": "2026-11-06",
                "decision": result["decision"],
                "selected_epoch": int(selected_epoch),
            },
        )
        return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    payload = freeze() if args.freeze else run()
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
