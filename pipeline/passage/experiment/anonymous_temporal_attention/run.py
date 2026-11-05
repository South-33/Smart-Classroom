"""Train an identity-free pre-pooling temporal attention exit challenger.

Each current person embedding attends to the anonymous same-camera person set
at several causal lags.  Person order, numeric tracker IDs, appearance and
cross-camera identity are absent.  A zero-initialized projection makes epoch 0
exactly P065 while allowing temporal multiplicity evidence to enter before the
frozen P065 anonymous pool.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping

from pipeline.passage.training.resource_policy import configure_development_environment

configure_development_environment()

import torch
from torch import nn

from pipeline.passage import scene_crossing as live
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.resource_policy import (
    exclusive_heavy_job,
    recommended_dataset_workers,
)
from pipeline.passage.training.source_binding import sha256_file


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/anonymous-temporal-attention-v2-freeze-20261106.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/anonymous-temporal-attention-v2-result-20261106.json"
RUN_STATE = ROOT / "pipeline/passage/benchmark/receipts/anonymous-temporal-attention-v2-run-state-20261106.json"
BRANCH = ROOT / "pipeline/passage/output/tmp/anonymous-temporal-attention-v2-20261106.pt"
SELECTED_STATE = ROOT / "pipeline/passage/output/tmp/anonymous-temporal-attention-v2-selected-20261106.pt"

PROTOCOL = {
    "train_seed": 2026122951,
    "validation_seed": 2026122952,
    "independent_dev_seed": 2026122953,
    "model_seed": 2026122954,
    "epochs": 8,
    "batch_size": 4,
    "learning_rate": 3e-4,
    "weight_decay": 1e-4,
    "training_device": "cuda",
    "attention_lags_steps": [1, 4, 8, 16, 32],
    "source_fps": [15.0, 20.0, 30.0],
    "decoder_policy": "exact_P065_thresholds_and_peak_prominence",
    "train": {
        "scale": 0.01,
        "multi_crossing": 32,
        "continuous_stream": 12,
        "local_multiplicity": 48,
        "handoff_robustness": 0,
        "dense_crowd": 96,
        "tangential_edge_transfer": 16,
    },
    "validation": {
        "scale": 0.005,
        "multi_crossing": 16,
        "continuous_stream": 6,
        "local_multiplicity": 24,
        "handoff_robustness": 0,
        "dense_crowd": 48,
        "tangential_edge_transfer": 8,
    },
    "independent_dev": {
        "scale": 0.005,
        "multi_crossing": 16,
        "continuous_stream": 6,
        "local_multiplicity": 24,
        "handoff_robustness": 0,
        "dense_crowd": 48,
        "tangential_edge_transfer": 8,
    },
}

SYNTHETIC_ACCEPTANCE = {
    "overall_error_reduction_min": 2,
    "dense_error_reduction_min": 2,
    "overall_precision_regression_max": 0.01,
    "overall_recall_regression_max": 0.0,
    "dense_fp_increase_max": 1,
    "local_error_increase_max": 1,
    "multi_error_increase_max": 1,
    "duplicate_increase_max": 1,
    "wrong_direction_increase_max": 1,
}

SOURCE_PATHS = (
    "pipeline/passage/scene_crossing.py",
    "pipeline/passage/features.py",
    "pipeline/passage/settlement.py",
    "pipeline/passage/training/crowded_worlds.py",
    "pipeline/passage/training/curriculum.py",
    "pipeline/passage/training/physical_worlds.py",
    "pipeline/passage/training/runtime_replay.py",
    "pipeline/passage/training/runtime_tape.py",
    "pipeline/passage/training/scene_crossing.py",
    "pipeline/passage/training/synthetic.py",
    "pipeline/passage/training/train.py",
    "pipeline/tracking/tracktrack.yaml",
)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(dict(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    json.loads(temporary.read_text(encoding="utf-8"))
    temporary.replace(path)


def _write_run_state(stage: str, **extra: Any) -> None:
    _write_json(
        RUN_STATE,
        {
            "schema_version": 1,
            "kind": "passage_anonymous_temporal_attention_v2_run_state",
            "date": "2026-11-06",
            "stage": stage,
            "helper_sha256": sha256_file(Path(__file__)),
            **{key: int(value) for key, value in PROTOCOL.items() if key.endswith("seed")},
            **extra,
        },
    )


class AnonymousTemporalAttentionModel(nn.Module):
    """Frozen P065 plus identity-free same-camera pre-pooling temporal context."""

    def __init__(self, source: live.SceneCrossingDirectionalModel) -> None:
        super().__init__()
        self.source = source
        self.source.requires_grad_(False)
        dim = live.PERSON_EMBED_DIM
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.project = nn.Linear(dim * len(PROTOCOL["attention_lags_steps"]), dim)
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def train(self, mode: bool = True):
        super().train(mode)
        self.source.eval()
        return self

    @staticmethod
    def _lagged(value: torch.Tensor, lag: int) -> torch.Tensor:
        result = torch.zeros_like(value)
        if lag < value.shape[1]:
            result[:, lag:] = value[:, :-lag]
        return result

    def _temporalize(
        self,
        encoded: torch.Tensor,
        people_mask: torch.Tensor,
    ) -> torch.Tensor:
        query = self.query(encoded)
        contexts = []
        scale = math.sqrt(float(encoded.shape[-1]))
        for lag_value in PROTOCOL["attention_lags_steps"]:
            lag = int(lag_value)
            history = self._lagged(encoded, lag)
            history_mask = self._lagged(people_mask, lag)
            keys = self.key(history)
            values = self.value(history) * history_mask.unsqueeze(-1)
            scores = torch.einsum("btcpd,btcqd->btcpq", query, keys) / scale
            scores = scores.masked_fill(~history_mask.unsqueeze(-2), -1e4)
            weights = torch.softmax(scores, dim=-1)
            context = torch.einsum("btcpq,btcqd->btcpd", weights, values)
            any_history = history_mask.any(dim=-1, keepdim=True).unsqueeze(-1)
            contexts.append(torch.where(any_history, context, torch.zeros_like(context)))
        residual = self.project(torch.cat(contexts, dim=-1))
        return encoded + residual * people_mask.unsqueeze(-1)

    def forward(self, people, people_mask, camera_meta, lifecycle_events=None):
        del lifecycle_events
        with torch.no_grad():
            entry = live.SceneCrossingModel.forward(
                self.source, people, people_mask, camera_meta
            )[..., 0, :]
            encoded = self.source.exit_expert.person(people)
        routed = self._temporalize(encoded, people_mask)
        frame = self.source.exit_expert._pool_frame(routed, people_mask, camera_meta)
        hidden = frame.transpose(1, 2)
        for block in self.source.exit_expert.temporal:
            hidden = block(hidden)
        hidden = hidden.transpose(1, 2)
        exit_logits = self.source.exit_expert.head(hidden).reshape(
            *hidden.shape[:-1], len(live.DIRECTIONS), len(live.EVENT_LANES)
        )[..., 1, :]
        return torch.stack((entry, exit_logits), dim=-2)


def _build_examples(split: str, seed: int, config: Mapping[str, Any]):
    return training.build_examples(
        split=split,
        scale=float(config["scale"]),
        seed=int(seed),
        multi_crossing=int(config["multi_crossing"]),
        continuous_stream=int(config["continuous_stream"]),
        local_multiplicity=int(config["local_multiplicity"]),
        handoff_robustness=int(config["handoff_robustness"]),
        dense_crowd=int(config["dense_crowd"]),
        tangential_edge_transfer=int(config["tangential_edge_transfer"]),
        source_fps_values=tuple(float(value) for value in PROTOCOL["source_fps"]),
        dataset_workers=recommended_dataset_workers(),
        supervision_policy=training.DEFAULT_SUPERVISION_POLICY,
    )


def _source_model() -> tuple[live.SceneCrossingDirectionalModel, dict[str, Any], str]:
    model, metadata, digest = live.load_scene_crossing_checkpoint(SOURCE)
    if not isinstance(model, live.SceneCrossingDirectionalModel):
        raise TypeError("anonymous attention requires directional P065")
    return model, metadata, digest


def _exit_zero_columns(model: live.SceneCrossingDirectionalModel) -> tuple[int, ...]:
    weight = model.exit_expert.person[0].weight.detach()
    return tuple(
        index for index in range(weight.shape[1])
        if float(weight[:, index].abs().max().item()) == 0.0
    )


def _family_error(metrics: Mapping[str, Any], family: str) -> int:
    row = (metrics.get("by_family") or {}).get(family) or {}
    return int(row.get("fp", 0)) + int(row.get("fn", 0))


def _selection_key(
    model: nn.Module,
    examples,
    *,
    thresholds: tuple[tuple[float, float], ...],
    prominence: float,
    device: torch.device,
) -> tuple[float, ...]:
    metrics = training.evaluate(
        model, examples, thresholds=thresholds, peak_prominence=prominence, device=device
    )
    confusion = metrics["confusion"]
    return (
        float(_family_error(metrics, "dense_crowd")),
        float(int(confusion["fp"]) + int(confusion["fn"])),
        float(confusion["fp"]),
        float(metrics["wrong_direction"]),
        float(metrics["duplicates"]),
        -float(metrics["f1"]),
    )


def _compact(metrics: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "confusion": dict(metrics["confusion"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1": float(metrics["f1"]),
        "duplicates": int(metrics["duplicates"]),
        "wrong_direction": int(metrics["wrong_direction"]),
        "by_family": {
            family: dict(row)
            for family, row in (metrics.get("by_family") or {}).items()
            if family in {"dense_crowd", "local_multiplicity", "multi_crossing", "tangential_edge_transfer"}
        },
    }


def _acceptance(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> dict[str, Any]:
    b = base["confusion"]
    c = candidate["confusion"]
    dense_b = (base.get("by_family") or {}).get("dense_crowd") or {}
    dense_c = (candidate.get("by_family") or {}).get("dense_crowd") or {}
    checks = {
        "overall_error_reduction": int(b["fp"]) + int(b["fn"]) - int(c["fp"]) - int(c["fn"]) >= int(SYNTHETIC_ACCEPTANCE["overall_error_reduction_min"]),
        "dense_error_reduction": int(dense_b.get("fp", 0)) + int(dense_b.get("fn", 0)) - int(dense_c.get("fp", 0)) - int(dense_c.get("fn", 0)) >= int(SYNTHETIC_ACCEPTANCE["dense_error_reduction_min"]),
        "overall_precision": float(candidate["precision"]) >= float(base["precision"]) - float(SYNTHETIC_ACCEPTANCE["overall_precision_regression_max"]),
        "overall_recall": float(candidate["recall"]) >= float(base["recall"]) - float(SYNTHETIC_ACCEPTANCE["overall_recall_regression_max"]),
        "dense_fp": int(dense_c.get("fp", 0)) <= int(dense_b.get("fp", 0)) + int(SYNTHETIC_ACCEPTANCE["dense_fp_increase_max"]),
        "local_error": _family_error(candidate, "local_multiplicity") <= _family_error(base, "local_multiplicity") + int(SYNTHETIC_ACCEPTANCE["local_error_increase_max"]),
        "multi_error": _family_error(candidate, "multi_crossing") <= _family_error(base, "multi_crossing") + int(SYNTHETIC_ACCEPTANCE["multi_error_increase_max"]),
        "duplicates": int(candidate["duplicates"]) <= int(base["duplicates"]) + int(SYNTHETIC_ACCEPTANCE["duplicate_increase_max"]),
        "wrong_direction": int(candidate["wrong_direction"]) <= int(base["wrong_direction"]) + int(SYNTHETIC_ACCEPTANCE["wrong_direction_increase_max"]),
    }
    return {"pass": all(checks.values()), "checks": checks}


def _technical_smoke() -> dict[str, Any]:
    source, metadata, _digest = _source_model()
    torch.manual_seed(2026122950)
    model = AnonymousTemporalAttentionModel(source).eval()
    batch, steps = 2, 40
    people = torch.randn(batch, steps, len(live.CAMERA_ROLES), live.MAX_PEOPLE, live.PERSON_DIM)
    mask = torch.rand(batch, steps, len(live.CAMERA_ROLES), live.MAX_PEOPLE) > 0.35
    meta = torch.randn(batch, steps, len(live.CAMERA_ROLES), live.CAMERA_META_DIM)
    with torch.inference_mode():
        base = source(people, mask, meta)
        candidate = model(people, mask, meta)
        epoch0 = float((candidate - base).abs().max().item())

        active_source, _active_meta, _active_digest = _source_model()
        torch.manual_seed(2026122955)
        active = AnonymousTemporalAttentionModel(active_source).eval()
        active.project.weight.normal_(mean=0.0, std=0.025)
        active.project.bias.normal_(mean=0.0, std=0.01)
        active_reference = active(people, mask, meta)
        active_delta = float((active_reference[..., 1, :] - base[..., 1, :]).abs().max().item())

        permutation = torch.empty_like(mask, dtype=torch.long)
        permuted_people = people.clone()
        permuted_mask = mask.clone()
        generator = torch.Generator().manual_seed(2026122956)
        for b in range(batch):
            for t in range(steps):
                for c in range(len(live.CAMERA_ROLES)):
                    order = torch.randperm(live.MAX_PEOPLE, generator=generator)
                    permutation[b, t, c] = order
                    permuted_people[b, t, c] = people[b, t, c, order]
                    permuted_mask[b, t, c] = mask[b, t, c, order]
        permuted = active(permuted_people, permuted_mask, meta)
        permutation_error = float((active_reference - permuted).abs().max().item())

        zero_columns = _exit_zero_columns(source)
        altered = people.clone()
        altered[..., list(zero_columns)] = torch.randn_like(altered[..., list(zero_columns)]) * 20.0
        altered_exit = active(altered, mask, meta)[..., 1, :]
        exclusion_error = float((active_reference[..., 1, :] - altered_exit).abs().max().item())

        future_changed = people.clone()
        future_changed[:, 20:] = torch.randn_like(future_changed[:, 20:]) * 25.0
        future_logits = active(future_changed, mask, meta)
        causal_error = float((active_reference[:, :20] - future_logits[:, :20]).abs().max().item())

    if (
        epoch0 > 1e-6
        or active_delta <= 1e-5
        or permutation_error > 3e-6
        or exclusion_error > 1e-6
        or causal_error > 1e-6
    ):
        raise RuntimeError(
            "anonymous attention smoke failed "
            f"epoch0={epoch0} active_delta={active_delta} permutation={permutation_error} "
            f"exclusions={exclusion_error} causal={causal_error}"
        )
    return {
        "epoch0_max_abs_error_vs_P065": epoch0,
        "active_branch_max_abs_delta_vs_P065_exit": active_delta,
        "person_permutation_max_abs_error": permutation_error,
        "excluded_exit_input_max_abs_error": exclusion_error,
        "future_causality_max_abs_error": causal_error,
        "exit_zero_columns": list(zero_columns),
        "thresholds": metadata["thresholds"],
        "identity_policy": "same-camera anonymous sets only; no track IDs, appearance, names or cross-camera linkage",
    }


def freeze() -> dict[str, Any]:
    if any(path.exists() for path in (FREEZE, RESULT, RUN_STATE, BRANCH, SELECTED_STATE)):
        raise RuntimeError("anonymous attention freeze/run artifacts already exist")
    source, metadata, digest = _source_model()
    payload = {
        "schema_version": 1,
        "kind": "passage_anonymous_temporal_attention_v2_freeze",
        "date": "2026-11-06",
        "status": "frozen_before_fresh_train_validation_or_independent_dev_generation",
        "question": "Can identity-free same-camera temporal attention before person pooling recover dense sequential exits without precision regression?",
        "protocol": PROTOCOL,
        "synthetic_acceptance": SYNTHETIC_ACCEPTANCE,
        "source_p065": {"path": str(SOURCE.relative_to(ROOT)), "sha256": digest},
        "decoder_contract": "P065 thresholds and peak prominence remain exact; no candidate calibration",
        "entry_contract": "P065 entry function remains exact and frozen",
        "input_contract": "attention sees only frozen P065 exit person embeddings; exact-zero exit raw input columns therefore remain excluded",
        "model_initialization_contract": "torch model_seed is applied before constructing query/key/value/project parameters and is reset by the shared trainer before optimization",
        "execution_device_contract": "Training and model selection require CUDA; CPU fallback is forbidden because device drift can change the selected candidate.",
        "selected_state_contract": "The selected adapter state is serialized and hashed before independent-dev generation so a later execution failure cannot change the candidate.",
        "identity_policy": "same-camera anonymous person sets at fixed causal lags; no numeric track ID, appearance/ReID, names or cross-camera identity",
        "technical_smoke": _technical_smoke(),
        "owner_sources": {path: sha256_file(ROOT / path) for path in SOURCE_PATHS},
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "helper_sha256": sha256_file(Path(__file__)),
        "source_thresholds": metadata["thresholds"],
        "source_peak_prominence": float(metadata["architecture"]["peak_prominence"]),
    }
    _write_json(FREEZE, payload)
    return payload


def _require_freeze() -> dict[str, Any]:
    if not FREEZE.is_file():
        raise FileNotFoundError("freeze anonymous attention protocol before science")
    payload = json.loads(FREEZE.read_text(encoding="utf-8"))
    if payload.get("helper_sha256") != sha256_file(Path(__file__)):
        raise RuntimeError("anonymous attention helper changed after freeze")
    if payload.get("owner_sources") != {path: sha256_file(ROOT / path) for path in SOURCE_PATHS}:
        raise RuntimeError("Passage owner sources changed after anonymous attention freeze")
    if payload.get("source_p065", {}).get("sha256") != sha256_file(SOURCE):
        raise RuntimeError("P065 changed after anonymous attention freeze")
    return payload


def run() -> dict[str, Any]:
    frozen = _require_freeze()
    if any(path.exists() for path in (RESULT, RUN_STATE, BRANCH, SELECTED_STATE)):
        raise RuntimeError("fresh anonymous attention artifacts already exist; do not reuse seeds")
    with exclusive_heavy_job(ROOT, action="anonymous-temporal-attention-v2"):
        _write_run_state("building_train")
        train = _build_examples("anonymous-attention-train-v2", PROTOCOL["train_seed"], PROTOCOL["train"])
        _write_run_state("building_validation", train_worlds=len(train))
        validation = _build_examples("anonymous-attention-validation-v2", PROTOCOL["validation_seed"], PROTOCOL["validation"])

        source, metadata, digest = _source_model()
        if digest != frozen["source_p065"]["sha256"]:
            raise RuntimeError("P065 changed during anonymous attention run")
        thresholds = tuple(tuple(float(value) for value in row) for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        torch.manual_seed(int(PROTOCOL["model_seed"]))
        model = AnonymousTemporalAttentionModel(source)
        trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
        if any(name.startswith("source.") for name in trainable):
            raise RuntimeError("anonymous attention unfroze P065")
        if not torch.cuda.is_available():
            raise RuntimeError("anonymous temporal attention V2 requires CUDA by frozen protocol")
        device = torch.device("cuda")
        _write_run_state(
            "training",
            train_worlds=len(train),
            validation_worlds=len(validation),
            trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        )
        model, selected_epoch, selected_loss, history = training.train_model(
            train,
            validation,
            model_seed=int(PROTOCOL["model_seed"]),
            epochs=int(PROTOCOL["epochs"]),
            batch_size=int(PROTOCOL["batch_size"]),
            learning_rate=float(PROTOCOL["learning_rate"]),
            device=device,
            initial_model=model,
            source_preservation_weight=0.0,
            selection_key_fn=lambda candidate: _selection_key(
                candidate,
                validation,
                thresholds=thresholds,
                prominence=prominence,
                device=device,
            ),
        )

        selected_runtime_key = list(_selection_key(
            model,
            validation,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        ))
        branch_state = {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
            if not name.startswith("source.")
        }
        SELECTED_STATE.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "kind": "anonymous_temporal_attention_v2_selected_state",
                "source_p065_sha256": digest,
                "protocol": PROTOCOL,
                "selected_epoch": int(selected_epoch),
                "selected_validation_loss": float(selected_loss),
                "selected_validation_runtime_key": selected_runtime_key,
                "state_dict": branch_state,
                "helper_sha256": sha256_file(Path(__file__)),
            },
            SELECTED_STATE,
        )
        selected_state_sha256 = sha256_file(SELECTED_STATE)

        _write_run_state(
            "building_independent_dev",
            selected_epoch=int(selected_epoch),
            selected_validation_runtime_key=selected_runtime_key,
            selected_state_sha256=selected_state_sha256,
        )
        independent = _build_examples(
            "anonymous-attention-independent-dev-v2",
            PROTOCOL["independent_dev_seed"],
            PROTOCOL["independent_dev"],
        )
        baseline_source, _meta, _sha = _source_model()
        baseline_source = baseline_source.to(device)
        baseline = _compact(training.evaluate(
            baseline_source, independent, thresholds=thresholds,
            peak_prominence=prominence, device=device,
        ))
        candidate = _compact(training.evaluate(
            model, independent, thresholds=thresholds,
            peak_prominence=prominence, device=device,
        ))
        acceptance = _acceptance(baseline, candidate)

        if acceptance["pass"]:
            BRANCH.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "kind": "anonymous_temporal_attention_v2_branch",
                    "source_p065_sha256": digest,
                    "protocol": PROTOCOL,
                    "selected_epoch": int(selected_epoch),
                    "state_dict": branch_state,
                    "selected_state_sha256": selected_state_sha256,
                },
                BRANCH,
            )

        result = {
            "schema_version": 1,
            "kind": "passage_anonymous_temporal_attention_v2_result",
            "date": "2026-11-06",
            "decision": (
                "integrate_runtime_and_freeze_before_reviewed_real"
                if acceptance["pass"]
                else "reject_before_reviewed_real"
            ),
            "selected_epoch": int(selected_epoch),
            "selected_validation_loss": float(selected_loss),
            "selected_validation_runtime_key": selected_runtime_key,
            "history": history,
            "independent_dev_baseline": baseline,
            "independent_dev_candidate": candidate,
            "synthetic_acceptance": acceptance,
            "technical_smoke": frozen["technical_smoke"],
            "trainable_parameter_names": trainable,
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "branch": (
                None
                if not acceptance["pass"]
                else {"path": str(BRANCH.relative_to(ROOT)), "sha256": sha256_file(BRANCH)}
            ),
            "selected_state": {
                "path": str(SELECTED_STATE.relative_to(ROOT)),
                "sha256": selected_state_sha256,
            },
            "reviewed_real_used": False,
            "production_action": "none_P065_retained",
            "seed_disposition": "train/validation/independent-dev/model seeds consumed; do not reuse",
            "helper_sha256": sha256_file(Path(__file__)),
        }
        _write_json(RESULT, result)
        _write_run_state("completed", decision=result["decision"], selected_epoch=int(selected_epoch))
        return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        print(json.dumps(_technical_smoke(), indent=2, sort_keys=True))
        return
    if args.freeze:
        print(json.dumps(freeze(), indent=2, sort_keys=True))
        return
    result = run()
    print(json.dumps({
        "decision": result["decision"],
        "selected_epoch": result["selected_epoch"],
        "synthetic_acceptance": result["synthetic_acceptance"],
        "result": str(RESULT),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
