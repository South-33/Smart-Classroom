"""Freeze the synthetic-selected V2 history-set adapter as a runtime checkpoint.

This step contains no model selection and does not read reviewed-real labels. It
only converts the already selected synthetic branch into the bounded V57 runtime
contract, proves exact branch/batch equivalence and batch/step parity, and binds
the candidate plus owner sources before the one-shot reviewed-real comparison.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Any, Mapping

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.experiment.temporal_set_exit_decoder.run import (
    HistoryExpandedExitDecoder,
)
from pipeline.passage.training.source_binding import sha256_file, source_bindings


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
SYNTHETIC_FREEZE = ROOT / "pipeline/passage/benchmark/receipts/temporal-set-exit-decoder-v2-freeze-20261106.json"
SYNTHETIC_RESULT = ROOT / "pipeline/passage/benchmark/receipts/temporal-set-exit-decoder-v2-result-20261106.json"
BRANCH = ROOT / "pipeline/passage/output/tmp/temporal-set-exit-decoder-v2-20261106.pt"
REAL_MANIFEST = ROOT / "pipeline/passage/review/labels/passage_current_real_benchmark.json"
CANDIDATE = ROOT / "pipeline/passage/output/tmp/scene-crossing-history-set-v57-20261106.pt"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/temporal-set-exit-decoder-v2-runtime-freeze-20261106.json"
TECHNICAL_SEED = 2026122991


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(dict(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    json.loads(temporary.read_text(encoding="utf-8"))
    temporary.replace(path)


def _require_inputs() -> tuple[dict[str, Any], dict[str, Any]]:
    if FREEZE.exists() or CANDIDATE.exists():
        raise RuntimeError("runtime candidate/freeze already exists; do not overwrite")
    for path in (SOURCE, SYNTHETIC_FREEZE, SYNTHETIC_RESULT, BRANCH, REAL_MANIFEST):
        if not path.is_file():
            raise FileNotFoundError(path)
    frozen = json.loads(SYNTHETIC_FREEZE.read_text(encoding="utf-8"))
    result = json.loads(SYNTHETIC_RESULT.read_text(encoding="utf-8"))
    if result.get("decision") != "integrate_runtime_and_freeze_before_reviewed_real":
        raise RuntimeError("synthetic result did not authorize runtime integration")
    if not bool((result.get("synthetic_acceptance") or {}).get("pass")):
        raise RuntimeError("synthetic acceptance did not pass")
    branch = result.get("branch") or {}
    if branch.get("sha256") != sha256_file(BRANCH):
        raise RuntimeError("selected branch bytes changed after synthetic result")
    if frozen.get("source_p065", {}).get("sha256") != sha256_file(SOURCE):
        raise RuntimeError("P065 source changed after synthetic freeze")
    return frozen, result


def _candidate_model(branch: Mapping[str, Any]) -> live.SceneCrossingHistorySetDirectionalModel:
    source, _metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    if source_sha != branch.get("source_p065_sha256"):
        raise RuntimeError("branch source hash does not match P065")
    protocol = branch.get("protocol") or {}
    lags = tuple(int(value) for value in protocol["history_lags_steps"])
    slots = int(protocol["history_slots_per_lag"])
    model = live.SceneCrossingHistorySetDirectionalModel(
        history_lags_steps=lags,
        history_slots_per_lag=slots,
    ).eval()
    incompatible = model.load_state_dict(source.state_dict(), strict=False)
    expected_missing = {"history_set.queries", "history_camera.weight"}
    if set(incompatible.missing_keys) != expected_missing or incompatible.unexpected_keys:
        raise RuntimeError(f"unexpected P065->V57 state mapping: {incompatible}")
    selected = branch.get("state_dict") or {}
    with torch.no_grad():
        model.history_set.queries.copy_(selected["history_set.queries"])
        model.history_camera.weight.copy_(selected["history_camera.weight"])
    return model


def _save_candidate(model: live.SceneCrossingHistorySetDirectionalModel, branch: Mapping[str, Any]) -> None:
    source_payload = torch.load(SOURCE, map_location="cpu", weights_only=True)
    payload = deepcopy(dict(source_payload))
    architecture = dict(payload["architecture"])
    architecture.update(
        {
            "history_set_policy": live.HISTORY_SET_POLICY,
            "history_set_lags_steps": list(model.history_lags_steps),
            "history_set_slots_per_lag": int(model.history_slots_per_lag),
            "history_set_source_p065_sha256": sha256_file(SOURCE),
        }
    )
    payload["checkpoint_version"] = live.HISTORY_SET_CHECKPOINT_VERSION
    payload["architecture"] = architecture
    payload["state_dict"] = model.state_dict()
    payload["training"] = {
        "data_policy": "synthetic_only",
        "source_model": str(SOURCE.relative_to(ROOT)),
        "source_model_sha256": sha256_file(SOURCE),
        "adaptation": {
            "kind": "anonymous_history_set_exit_v2",
            "selected_epoch": int(branch["selected_epoch"]),
            "selected_state_sha256": str(branch["selected_state_sha256"]),
            "synthetic_result_sha256": sha256_file(SYNTHETIC_RESULT),
        },
    }
    payload["training_data_policy"] = "synthetic_only"
    CANDIDATE.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, CANDIDATE)


@torch.inference_mode()
def _parity(candidate: live.SceneCrossingHistorySetDirectionalModel, branch: Mapping[str, Any]) -> dict[str, Any]:
    source, _metadata, _digest = live.load_scene_crossing_checkpoint(SOURCE)
    experiment = HistoryExpandedExitDecoder(source).eval()
    incompatible = experiment.load_state_dict(branch["state_dict"], strict=False)
    if incompatible.unexpected_keys or any(
        not key.startswith("source.") for key in incompatible.missing_keys
    ):
        raise RuntimeError(f"unexpected selected-branch reconstruction: {incompatible}")

    generator = torch.Generator().manual_seed(TECHNICAL_SEED)
    people = torch.randn(
        1, 144, len(live.CAMERA_ROLES), live.MAX_PEOPLE, live.PERSON_DIM,
        generator=generator,
    )
    mask = torch.rand(
        1, 144, len(live.CAMERA_ROLES), live.MAX_PEOPLE,
        generator=generator,
    ) > 0.35
    meta = torch.randn(
        1, 144, len(live.CAMERA_ROLES), live.CAMERA_META_DIM,
        generator=generator,
    )
    selected_batch = experiment(people, mask, meta)
    runtime_batch = candidate(people, mask, meta)
    selected_error = float((selected_batch - runtime_batch).abs().max().item())
    state = candidate.new_step_state()
    streamed = torch.stack(
        [
            candidate.forward_step(
                people[0, index], mask[0, index], meta[0, index], state
            )
            for index in range(144)
        ]
    ).unsqueeze(0)
    stream_error = float((runtime_batch - streamed).abs().max().item())
    if selected_error != 0.0 or stream_error > 3e-6:
        raise RuntimeError(
            f"V57 parity failed selected={selected_error} stream={stream_error}"
        )
    return {
        "technical_seed": TECHNICAL_SEED,
        "steps": 144,
        "selected_branch_batch_max_abs_error": selected_error,
        "batch_step_max_abs_error": stream_error,
        "logit_signs_equal": bool(torch.equal(runtime_batch > 0, streamed > 0)),
        "bounded_person_history_steps": len(state.encoded_history),
        "bounded_person_history_capacity": max(candidate.history_lags_steps),
    }


def run() -> dict[str, Any]:
    frozen, result = _require_inputs()
    branch = torch.load(BRANCH, map_location="cpu", weights_only=True)
    candidate = _candidate_model(branch)
    _save_candidate(candidate, branch)
    loaded, metadata, candidate_sha = live.load_scene_crossing_checkpoint(CANDIDATE)
    if not isinstance(loaded, live.SceneCrossingHistorySetDirectionalModel):
        raise TypeError("V57 candidate did not load as history-set directional model")
    if metadata["thresholds"] != frozen["source_thresholds"]:
        raise RuntimeError("V57 candidate changed frozen P065 thresholds")
    if float(metadata["architecture"]["peak_prominence"]) != float(frozen["source_peak_prominence"]):
        raise RuntimeError("V57 candidate changed frozen P065 peak prominence")
    parity = _parity(loaded, branch)
    runtime = live.SceneCrossingRuntime(checkpoint_path=CANDIDATE, run_id="v57-freeze-smoke")
    if not isinstance(runtime.model, live.SceneCrossingHistorySetDirectionalModel):
        raise TypeError("SceneCrossingRuntime did not initialize the V57 model")

    payload = {
        "schema_version": 1,
        "kind": "passage_temporal_set_exit_decoder_v2_runtime_freeze",
        "date": "2026-11-06",
        "status": "frozen_before_first_reviewed_real_replay",
        "candidate": {"path": str(CANDIDATE.relative_to(ROOT)), "sha256": candidate_sha},
        "source_p065": {"path": str(SOURCE.relative_to(ROOT)), "sha256": sha256_file(SOURCE)},
        "synthetic_freeze": {"path": str(SYNTHETIC_FREEZE.relative_to(ROOT)), "sha256": sha256_file(SYNTHETIC_FREEZE)},
        "synthetic_result": {"path": str(SYNTHETIC_RESULT.relative_to(ROOT)), "sha256": sha256_file(SYNTHETIC_RESULT)},
        "selected_branch": {"path": str(BRANCH.relative_to(ROOT)), "sha256": sha256_file(BRANCH)},
        "selected_epoch": int(result["selected_epoch"]),
        "selected_state_sha256": str(result["selected_state"]["sha256"]),
        "synthetic_acceptance": result["synthetic_acceptance"],
        "independent_dev_baseline": result["independent_dev_baseline"],
        "independent_dev_candidate": result["independent_dev_candidate"],
        "runtime_parity": parity,
        "runtime_contract": {
            "checkpoint_version": live.HISTORY_SET_CHECKPOINT_VERSION,
            "history_policy": live.HISTORY_SET_POLICY,
            "history_lags_steps": list(loaded.history_lags_steps),
            "history_slots_per_lag": int(loaded.history_slots_per_lag),
            "identity_input": "none",
            "production_checkpoint_changed": False,
        },
        "owner_sources": source_bindings(scored_runtime_only=True),
        "reviewed_real_manifest": {"path": str(REAL_MANIFEST.relative_to(ROOT)), "sha256": sha256_file(REAL_MANIFEST)},
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "next": "one_shot_reviewed_real_baseline_vs_candidate_on_frozen_manifest",
        "helper_sha256": sha256_file(Path(__file__)),
    }
    _write_json(FREEZE, payload)
    return payload


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
