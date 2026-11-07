"""Consumed-data information probe for lifecycle-aware exit representation relearning.

Recent hidden-state and post-hoc rescue trials show that frozen P065 exit state
does not robustly separate useful from harmful handoff candidates. This probe
changes the normal exit representation instead: add a causal anonymous
lifecycle sequence to the frozen P065 exit frame, then relearn only the exit
temporal stack/head plus that lifecycle path. Entry remains exact P065.

Only already-consumed hidden-verifier-v2 train/validation populations are used.
No independent dev or reviewed-real evidence is opened here.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import nn
import torch.nn.functional as F

from pipeline.passage import scene_crossing as live
from pipeline.passage.experiment.handoff_candidate_hidden_verifier_trial import run as trial
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.resource_policy import exclusive_heavy_job
from pipeline.passage.training.source_binding import sha256_file


ROOT = Path(__file__).resolve().parents[4]
DATE = "2026-11-08"
FREEZE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "lifecycle-exit-relearn-information-v1-freeze-20261108.json"
)
RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "lifecycle-exit-relearn-information-v1-result-20261108.json"
)
RUN_STATE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "lifecycle-exit-relearn-information-v1-run-state-20261108.json"
)

PROTOCOL = {
    "train_seed": 2026131501,
    "validation_seed": 2026131502,
    "model_seed": 2026132001,
    "epochs": 6,
    "batch_size": 4,
    "learning_rate": 0.0002,
    "source_preservation_weight": 1.0,
    "lifecycle_hidden_dim": 32,
    "lifecycle_dilations": [1, 2, 4, 8],
}


def _portable_sha256(path: Path) -> str:
    return hashlib.sha256(
        path.read_text(encoding="utf-8")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
        .encode("utf-8")
    ).hexdigest()


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(dict(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    json.loads(temporary.read_text(encoding="utf-8"))
    temporary.replace(path)


def _write_state(stage: str, **extra: Any) -> None:
    _write_json(
        RUN_STATE,
        {
            "schema_version": 1,
            "kind": "passage_lifecycle_exit_relearn_information_v1_run_state",
            "date": DATE,
            "stage": stage,
            "helper_sha256": _portable_sha256(Path(__file__)),
            **extra,
        },
    )


class LifecycleExitRelearnDirectionalModel(live.SceneCrossingDirectionalModel):
    """P065 entry plus lifecycle-aware relearned exit temporal representation."""

    def __init__(self) -> None:
        super().__init__()
        hidden = int(PROTOCOL["lifecycle_hidden_dim"])
        self.lifecycle_input = nn.Conv1d(
            live.LIFECYCLE_EVENT_DIM, hidden, kernel_size=1, bias=False
        )
        self.lifecycle_temporal = nn.ModuleList(
            [
                nn.Conv1d(
                    hidden,
                    hidden,
                    kernel_size=3,
                    dilation=int(dilation),
                    bias=False,
                )
                for dilation in PROTOCOL["lifecycle_dilations"]
            ]
        )
        self.lifecycle_output = nn.Linear(hidden, live.JOINT_DIM, bias=False)
        nn.init.zeros_(self.lifecycle_output.weight)

    def _lifecycle_hidden(
        self,
        lifecycle_events: torch.Tensor | None,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        if lifecycle_events is None:
            lifecycle_events = reference.new_zeros(
                (*reference.shape[:2], live.LIFECYCLE_EVENT_DIM)
            )
        if lifecycle_events.shape[-1] != live.LIFECYCLE_EVENT_DIM:
            raise ValueError(
                "lifecycle dim changed: "
                f"{lifecycle_events.shape[-1]} != {live.LIFECYCLE_EVENT_DIM}"
            )
        value = F.relu(self.lifecycle_input(lifecycle_events.transpose(1, 2)))
        for convolution, dilation in zip(
            self.lifecycle_temporal,
            PROTOCOL["lifecycle_dilations"],
            strict=True,
        ):
            current = convolution(F.pad(value, (2 * int(dilation), 0)))
            value = F.relu(value + current)
        return value.transpose(1, 2)

    def _exit_hidden(
        self,
        people: torch.Tensor,
        people_mask: torch.Tensor,
        camera_meta: torch.Tensor,
        lifecycle_events: torch.Tensor | None,
    ) -> torch.Tensor:
        frame = self.exit_expert._pool_frame(
            self.exit_expert.person(people), people_mask, camera_meta
        )
        lifecycle = self._lifecycle_hidden(lifecycle_events, people)
        frame = frame + self.lifecycle_output(lifecycle)
        hidden = frame.transpose(1, 2)
        for block in self.exit_expert.temporal:
            hidden = block(hidden)
        return hidden.transpose(1, 2)

    def forward(
        self,
        people: torch.Tensor,
        people_mask: torch.Tensor,
        camera_meta: torch.Tensor,
        lifecycle_events: torch.Tensor | None = None,
    ) -> torch.Tensor:
        entry_mask = people_mask
        if self.entry_excludes_retired_tracklets:
            entry_mask = people_mask & (people[..., live.BASE_PERSON_DIM] != -2.0)
        entry = live.SceneCrossingModel.forward(
            self, people, entry_mask, camera_meta, None
        )[..., 0, :]
        hidden = self._exit_hidden(
            people, people_mask, camera_meta, lifecycle_events
        )
        exit_logits = self.exit_expert.head(hidden).reshape(
            *hidden.shape[:-1], len(live.DIRECTIONS), len(live.EVENT_LANES)
        )[..., 1, :]
        return torch.stack((entry, exit_logits), dim=-2)


def _candidate_model(source: live.SceneCrossingDirectionalModel, seed: int):
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    model = LifecycleExitRelearnDirectionalModel()
    loaded = model.load_state_dict(source.state_dict(), strict=False)
    expected = {
        "lifecycle_input.weight",
        "lifecycle_output.weight",
        *{
            f"lifecycle_temporal.{index}.weight"
            for index in range(len(PROTOCOL["lifecycle_dilations"]))
        },
    }
    if set(loaded.missing_keys) != expected or loaded.unexpected_keys:
        raise RuntimeError(f"unexpected P065 load result: {loaded}")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.lifecycle_input.parameters():
        parameter.requires_grad_(True)
    for block in model.lifecycle_temporal:
        for parameter in block.parameters():
            parameter.requires_grad_(True)
    for parameter in model.lifecycle_output.parameters():
        parameter.requires_grad_(True)
    for parameter in model.exit_expert.temporal.parameters():
        parameter.requires_grad_(True)
    for parameter in model.exit_expert.head.parameters():
        parameter.requires_grad_(True)
    return model


def _runtime_lifecycle(example):
    if example.lifecycle_events is None:
        return example
    features_per_bucket = trial.population.pair.DISPERSION_FEATURES_PER_BUCKET
    shaped = example.lifecycle_events.reshape(
        -1,
        len(live.CAMERA_ROLES),
        len(live.LIFECYCLE_EVENT_KINDS),
        features_per_bucket,
    )
    packed = shaped[..., : live.LIFECYCLE_EVENT_FEATURES_PER_BUCKET].flatten(start_dim=1)
    return replace(example, lifecycle_events=packed)


def _runtime_lifecycle_rows(examples: Sequence[Any]):
    return [_runtime_lifecycle(example) for example in examples]


def _source_model():
    return trial._source_model()


@torch.inference_mode()
def _smoke() -> dict[str, Any]:
    source, _metadata, _digest = _source_model()
    model = _candidate_model(source, int(PROTOCOL["model_seed"])).eval()
    generator = torch.Generator().manual_seed(2026132090)
    people = torch.randn(
        2,
        48,
        len(live.CAMERA_ROLES),
        live.MAX_PEOPLE,
        live.PERSON_DIM,
        generator=generator,
    )
    mask = torch.rand(
        2,
        48,
        len(live.CAMERA_ROLES),
        live.MAX_PEOPLE,
        generator=generator,
    ) > 0.4
    camera = torch.randn(
        2, 48, len(live.CAMERA_ROLES), live.CAMERA_META_DIM, generator=generator
    )
    lifecycle = torch.randn(
        2, 48, live.LIFECYCLE_EVENT_DIM, generator=generator
    )
    baseline = source(people, mask, camera, None)
    initial = model(people, mask, camera, lifecycle)
    epoch0_error = float((initial - baseline).abs().max().item())
    future = lifecycle.clone()
    future[:, 30:] = torch.randn(
        future[:, 30:].shape, generator=generator
    )
    causal_error = float(
        (
            model(people, mask, camera, lifecycle)[:, :30]
            - model(people, mask, camera, future)[:, :30]
        )
        .abs()
        .max()
        .item()
    )
    trainable = [
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    ]
    if epoch0_error > 1e-6 or causal_error > 1e-6:
        raise RuntimeError(
            f"lifecycle relearn smoke failed epoch0={epoch0_error} causal={causal_error}"
        )
    return {
        "epoch0_max_abs_error_vs_P065": epoch0_error,
        "future_causality_max_abs_error": causal_error,
        "trainable_parameters": sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
        "trainable_parameter_names": trainable,
        "identity_values_used": False,
    }


def freeze() -> dict[str, Any]:
    if any(path.exists() for path in (FREEZE, RESULT, RUN_STATE)):
        raise RuntimeError("lifecycle relearn probe artifacts already exist")
    source, metadata, digest = _source_model()
    del source
    payload = {
        "schema_version": 1,
        "kind": "passage_lifecycle_exit_relearn_information_v1_freeze",
        "date": DATE,
        "status": "frozen_before_consumed_validation_architecture_probe",
        "question": (
            "Can relearning P065's normal exit temporal representation with causal anonymous "
            "lifecycle context move the settled-event frontier safely where frozen adapters "
            "and post-hoc hidden-state rescue failed?"
        ),
        "protocol": PROTOCOL,
        "data_policy": {
            "synthetic_only": True,
            "reuse_consumed_hidden_verifier_v2_train_validation": True,
            "independent_dev_opened": False,
            "reviewed_real_used": False,
            "fresh_candidate_selection": False,
        },
        "architecture": (
            "P065 entry exact and frozen. P065 exit person/set/frame encoder frozen. Add a "
            "24->32 causal lifecycle sequence branch with dilations 1/2/4/8 and zero-init "
            "32->96 frame injection. Relearn the exit temporal stack and exit head together "
            "with the lifecycle branch. Decoder, thresholds, support and settlement unchanged."
        ),
        "selection": (
            "Epoch zero is eligible. Use the existing safety-first normal-model selection key "
            "including broad and handoff-decoy FP/duplicate/wrong-direction debt, then recall."
        ),
        "stop_rule": (
            "If selected epoch is zero or the unchanged 9401 validation gate fails, close this "
            "architecture before any fresh seed. A passing consumed probe only authorizes a "
            "separately frozen fresh-seed trial."
        ),
        "source_p065": {
            "path": str(trial.SOURCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": digest,
        },
        "source_thresholds": metadata["thresholds"],
        "source_peak_prominence": float(metadata["architecture"]["peak_prominence"]),
        "validation_gate": trial.population.VALIDATION_GATE,
        "smoke": _smoke(),
        "production_action": "none_P065_retained",
        "helper_sha256": _portable_sha256(Path(__file__)),
    }
    _write_json(FREEZE, payload)
    return payload


def _require_freeze() -> dict[str, Any]:
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if frozen.get("helper_sha256") != _portable_sha256(Path(__file__)):
        raise RuntimeError("lifecycle relearn helper changed after freeze")
    if frozen.get("protocol") != PROTOCOL:
        raise RuntimeError("lifecycle relearn protocol changed after freeze")
    if frozen.get("source_p065", {}).get("sha256") != sha256_file(trial.SOURCE):
        raise RuntimeError("P065 changed after lifecycle relearn freeze")
    return frozen


def run() -> dict[str, Any]:
    frozen = _require_freeze()
    if any(path.exists() for path in (RESULT, RUN_STATE)):
        raise RuntimeError("lifecycle relearn result already exists")
    if not torch.cuda.is_available():
        raise RuntimeError("lifecycle relearn probe requires CUDA")
    device = torch.device("cuda")
    with exclusive_heavy_job(ROOT, action="lifecycle-exit-relearn-information-v1"):
        _write_state("loading_consumed_train_validation")
        train_broad, train_gap, train_decoy, _tp, _ta = trial.population._build_split(
            "hidden-verifier-v2-train",
            int(PROTOCOL["train_seed"]),
            trial.PROTOCOL["train"],
        )
        val_broad, val_gap, val_decoy, _vp, val_arms = trial.population._build_split(
            "hidden-verifier-v2-validation",
            int(PROTOCOL["validation_seed"]),
            trial.PROTOCOL["validation"],
        )
        source, metadata, source_digest = _source_model()
        thresholds = tuple(
            tuple(float(value) for value in row) for row in metadata["thresholds"]
        )
        prominence = float(metadata["architecture"]["peak_prominence"])

        train_original = [*train_broad, *train_gap, *train_decoy]
        train_fit_original, adaptation_stats = trial.population.pair._selective_training_examples(
            source,
            train_original,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        train_fit = _runtime_lifecycle_rows(train_fit_original)
        val_broad = _runtime_lifecycle_rows(val_broad)
        val_gap = _runtime_lifecycle_rows(val_gap)
        val_decoy = _runtime_lifecycle_rows(val_decoy)
        by_world = {example.world_id: example for example in val_gap}
        val_arms = {
            arm: [by_world[example.world_id] for example in rows]
            for arm, rows in val_arms.items()
        }

        baseline_bundle = trial.population.pair.parent.base._eval_bundle(
            source.to(device),
            val_broad,
            val_gap,
            val_arms,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        baseline_decoy = trial.population.pair.parent._eval_decoy(
            source,
            val_decoy,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        _write_state(
            "training",
            train_worlds=len(train_fit),
            validation_worlds=len(val_broad) + len(val_gap) + len(val_decoy),
            adaptation_stats=adaptation_stats,
        )
        model = _candidate_model(source, int(PROTOCOL["model_seed"]))
        model, selected_epoch, selected_loss, history = training.train_model(
            train_fit,
            [*val_broad, *val_gap, *val_decoy],
            model_seed=int(PROTOCOL["model_seed"]),
            epochs=int(PROTOCOL["epochs"]),
            batch_size=int(PROTOCOL["batch_size"]),
            learning_rate=float(PROTOCOL["learning_rate"]),
            device=device,
            initial_model=model,
            source_preservation_weight=float(PROTOCOL["source_preservation_weight"]),
            selection_key_fn=lambda candidate: trial.population.pair._budget_selection_key(
                candidate,
                val_broad,
                val_gap,
                val_arms,
                val_decoy,
                baseline_bundle=baseline_bundle,
                baseline_decoy=baseline_decoy,
                contract=trial.population.VALIDATION_GATE,
                thresholds=thresholds,
                prominence=prominence,
                device=device,
            ),
        )
        candidate_bundle = trial.population.pair.parent.base._eval_bundle(
            model,
            val_broad,
            val_gap,
            val_arms,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        candidate_decoy = trial.population.pair.parent._eval_decoy(
            model,
            val_decoy,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        gate = trial.population.pair.parent._gate(
            baseline_bundle,
            candidate_bundle,
            baseline_decoy,
            candidate_decoy,
            trial.population.VALIDATION_GATE,
        )
        payload = {
            "schema_version": 1,
            "kind": "passage_lifecycle_exit_relearn_information_v1_result",
            "date": DATE,
            "decision": (
                "supports_fresh_lifecycle_exit_relearn_trial"
                if int(selected_epoch) > 0 and gate["pass"]
                else "close_lifecycle_exit_relearn_architecture"
            ),
            "selected_epoch": int(selected_epoch),
            "selected_validation_loss": float(selected_loss),
            "training_history": history,
            "adaptation_stats": adaptation_stats,
            "validation_baseline": baseline_bundle,
            "validation_candidate": candidate_bundle,
            "validation_decoy_baseline": baseline_decoy,
            "validation_decoy_candidate": candidate_decoy,
            "validation_gate": gate,
            "source_p065_sha256": source_digest,
            "data_policy": frozen["data_policy"],
            "production_action": "none_P065_retained",
            "next_action": (
                "Freeze fresh train/validation/independent-dev seeds before any new generation."
                if int(selected_epoch) > 0 and gate["pass"]
                else "Do not tune this architecture on consumed validation; choose a distinct representation."
            ),
            "helper_sha256": _portable_sha256(Path(__file__)),
        }
        _write_json(RESULT, payload)
        _write_state("completed", decision=payload["decision"])
        return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    payload = freeze() if args.freeze else run()
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
