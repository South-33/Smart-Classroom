"""Train the production scene-cardinality model on synthetic runtime windows only."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import random
import tempfile
import time
from typing import Any, Mapping, Sequence

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from smartcampus.passage.retirement_residual_runtime import PassageRetirementResidualRuntime
from smartcampus.passage.scene_cardinality import (
    ACTIVITY_PAD_TICKS,
    CHECKPOINT_VERSION,
    CONFIDENCE_THRESHOLD,
    COUNT_CLASSES,
    COUNT_SEMANTICS,
    FRAME_META_DIM,
    FUSION,
    MAX_PEOPLE,
    PERSON_DIM,
    RESCUE_POLICY,
    SAMPLE_HZ,
    TEMPORAL_NORMALIZATION,
    SceneCardinalityFrame,
    SceneCardinalityModel,
    crop_cardinality_activity,
)

from .curriculum import DEFAULT_COUNTS, build_curriculum
from .failure_reconstruction import load_family_specs
from .runtime_replay import replay_runtime_tape
from .synthetic_runtime_evaluation import _prepare_worlds, _truth_events
from .train import DEFAULT_START_OBSERVE_SECONDS


PASSAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PARENT_MODEL = PASSAGE_ROOT / "retirement_parent_seed20270421.pt"
DEFAULT_SHORT_MODEL = PASSAGE_ROOT / "retirement_short_start_seed20270421.pt"
DEFAULT_SCENE_BOUNDARY_MODEL = (
    PASSAGE_ROOT / "retirement_scene_boundary_lifecycle_v1_seed20261120.pt"
)


@dataclass(frozen=True, slots=True)
class CardinalityExample:
    episode_id: str
    family: str
    camera_role: str
    frames: tuple[SceneCardinalityFrame, ...]
    target_counts: tuple[int, int]
    raw_counts: tuple[int, int]


class CardinalityDataset(Dataset[CardinalityExample]):
    def __init__(self, examples: Sequence[CardinalityExample]) -> None:
        self.examples = tuple(examples)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> CardinalityExample:
        return self.examples[index]


def _collate(batch: Sequence[CardinalityExample]):
    if not batch:
        raise ValueError("cardinality batch must not be empty")
    max_steps = max(len(example.frames) for example in batch)
    people = torch.zeros(
        (len(batch), max_steps, MAX_PEOPLE, PERSON_DIM),
        dtype=torch.float32,
    )
    people_mask = torch.zeros(
        (len(batch), max_steps, MAX_PEOPLE),
        dtype=torch.bool,
    )
    frame_meta = torch.zeros(
        (len(batch), max_steps, FRAME_META_DIM),
        dtype=torch.float32,
    )
    valid = torch.zeros((len(batch), max_steps), dtype=torch.bool)
    lengths = torch.zeros(len(batch), dtype=torch.long)
    targets = torch.zeros((len(batch), 2), dtype=torch.long)
    for batch_index, example in enumerate(batch):
        length = len(example.frames)
        lengths[batch_index] = length
        valid[batch_index, :length] = True
        targets[batch_index] = torch.tensor(example.target_counts, dtype=torch.long)
        for step, frame in enumerate(example.frames):
            people[batch_index, step] = frame.people
            people_mask[batch_index, step] = frame.people_mask
            frame_meta[batch_index, step] = frame.frame_meta
    return people, people_mask, frame_meta, valid, lengths, targets


def _checkpoint_payload(
    model: SceneCardinalityModel,
    *,
    training: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "checkpoint_version": CHECKPOINT_VERSION,
        "rescue_policy": RESCUE_POLICY,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "architecture": {
            "camera_local": True,
            "anonymous_probability_fusion": True,
            "person_dim": PERSON_DIM,
            "max_people": MAX_PEOPLE,
            "frame_meta_dim": FRAME_META_DIM,
            "count_classes": COUNT_CLASSES,
            "count_semantics": list(COUNT_SEMANTICS),
            "sample_hz": SAMPLE_HZ,
            "activity_pad_ticks": ACTIVITY_PAD_TICKS,
            "fusion": FUSION,
            "temporal_normalization": TEMPORAL_NORMALIZATION,
        },
        "training": dict(training),
        "state_dict": model.state_dict(),
    }


def _write_noop_checkpoint(path: Path) -> None:
    model = SceneCardinalityModel()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    torch.save(
        _checkpoint_payload(
            model,
            training={
                "data_policy": "synthetic_only",
                "window_policy": "production_lifecycle",
                "purpose": "runtime_window_extraction_only",
            },
        ),
        path,
    )


def _episode_counts(truth_events, *, start_ms: float, close_ms: float) -> tuple[int, int]:
    counts: Counter[str] = Counter()
    for event in truth_events:
        if float(start_ms) - 1e-9 <= float(event.timestamp_ms) <= float(close_ms) + 1e-9:
            counts[str(event.direction)] += 1
    return int(counts.get("entry", 0)), int(counts.get("exit", 0))


def _examples_for_world(
    item,
    build,
    *,
    noop_cardinality_path: Path,
    parent_model: Path,
    short_model: Path,
    scene_boundary_model: Path,
) -> tuple[list[CardinalityExample], dict[str, int]]:
    if build.tape is None:
        raise RuntimeError("synthetic world did not retain its runtime tape")
    world_id = str(item.world.world_id)
    runtime = PassageRetirementResidualRuntime(
        parent_model_path=parent_model,
        retirement_start_model_path=short_model,
        scene_boundary_model_path=scene_boundary_model,
        scene_cardinality_model_path=noop_cardinality_path,
        run_id=world_id,
        candidate_id="synthetic-cardinality-window-extraction",
    )
    if runtime.scene_boundary is None:
        raise RuntimeError("cardinality training requires the production scene boundary runtime")
    truth = _truth_events(item)
    examples: list[CardinalityExample] = []
    seen_close_total = 0
    counters: Counter[str] = Counter()

    def on_advance(_timestamp_ms: float, snapshot: Mapping[str, Any]) -> None:
        nonlocal seen_close_total
        policy = snapshot.get("retirement_residual_policy") or {}
        scene_policy = policy.get("scene_boundary") if isinstance(policy, Mapping) else None
        if not isinstance(scene_policy, Mapping):
            return
        close_total = int(scene_policy.get("lifecycle_close_total", 0) or 0)
        added = close_total - seen_close_total
        if added < 0:
            raise RuntimeError("scene lifecycle close counter moved backwards")
        if added == 0:
            return
        recent = list(scene_policy.get("recent_lifecycle_episodes") or ())
        if added > len(recent):
            raise RuntimeError("scene lifecycle closed faster than the diagnostic window can expose")
        for episode_index, episode in enumerate(recent[-added:], start=close_total - added):
            start_ms = float(episode["start_ms"])
            close_ms = float(episode["close_ms"])
            by_role = runtime.scene_boundary.cardinality_frames(
                start_ms=start_ms,
                close_ms=close_ms,
            )
            counters["episodes"] += 1
            if by_role is None:
                counters["missing_two_camera_window"] += 1
                continue
            raw_counts = _episode_counts(truth, start_ms=start_ms, close_ms=close_ms)
            target_counts = tuple(min(COUNT_CLASSES - 1, value) for value in raw_counts)
            if any(value >= COUNT_CLASSES - 1 for value in raw_counts):
                counters["overflow_episodes"] += 1
            episode_id = f"{world_id}@{episode_index}:{start_ms:.3f}:{close_ms:.3f}"
            for camera_role in ("inside", "outside"):
                frames = crop_cardinality_activity(
                    by_role[camera_role],
                    pad_ticks=ACTIVITY_PAD_TICKS,
                )
                if not frames:
                    counters["empty_activity_window"] += 1
                    continue
                examples.append(
                    CardinalityExample(
                        episode_id=episode_id,
                        family=str(item.family),
                        camera_role=camera_role,
                        frames=tuple(frames),
                        target_counts=(int(target_counts[0]), int(target_counts[1])),
                        raw_counts=raw_counts,
                    )
                )
                counters["camera_examples"] += 1
        seen_close_total = close_total

    replay_runtime_tape(runtime, build.tape, on_advance=on_advance)
    counters["worlds"] += 1
    return examples, dict(counters)


def build_examples(
    *,
    seed: int,
    scale: float,
    split: str,
    dataset_workers: int,
    noop_cardinality_path: Path,
    parent_model: Path,
    short_model: Path,
    scene_boundary_model: Path,
    family_specs: Sequence[Mapping[str, Any]] = (),
    family_count: int = 0,
    multi_crossing_count: int = 0,
) -> tuple[list[CardinalityExample], dict[str, int]]:
    counts = DEFAULT_COUNTS.scaled(scale)
    if multi_crossing_count < 0:
        raise ValueError("multi_crossing_count must be non-negative")
    if multi_crossing_count:
        counts = replace(counts, multi_crossing=int(multi_crossing_count))
    items = build_curriculum(
        split=split,
        counts=counts,
        base_seed=seed,
        family_specs=family_specs,
        family_count=family_count if family_specs else 100,
    )
    prepared = _prepare_worlds(
        items,
        start_observe_seconds=DEFAULT_START_OBSERVE_SECONDS,
        dataset_workers=dataset_workers,
    )
    output: list[CardinalityExample] = []
    totals: Counter[str] = Counter()
    for index, (item, build) in enumerate(prepared, start=1):
        examples, counters = _examples_for_world(
            item,
            build,
            noop_cardinality_path=noop_cardinality_path,
            parent_model=parent_model,
            short_model=short_model,
            scene_boundary_model=scene_boundary_model,
        )
        output.extend(examples)
        totals.update(counters)
        if index % 25 == 0 or index == len(prepared):
            print(
                json.dumps(
                    {
                        "phase": "window_build",
                        "split": split,
                        "worlds": index,
                        "total_worlds": len(prepared),
                        "examples": len(output),
                        "episodes": int(totals.get("episodes", 0)),
                        "overflow_episodes": int(totals.get("overflow_episodes", 0)),
                    }
                ),
                flush=True,
            )
    return output, dict(totals)


def _class_weights(examples: Sequence[CardinalityExample]) -> torch.Tensor:
    weights = []
    total = max(1, len(examples))
    for direction in range(2):
        counts = Counter(example.target_counts[direction] for example in examples)
        weights.append(
            [
                min(6.0, (total / (COUNT_CLASSES * max(1, counts.get(cls, 0)))) ** 0.5)
                for cls in range(COUNT_CLASSES)
            ]
        )
    return torch.tensor(weights, dtype=torch.float32)


def train_model(
    examples: Sequence[CardinalityExample],
    *,
    seed: int,
    epochs: int,
    learning_rate: float,
    batch_size: int,
    device: torch.device,
) -> tuple[SceneCardinalityModel, list[dict[str, float]]]:
    if not examples:
        raise RuntimeError("synthetic cardinality training produced no examples")
    torch.manual_seed(seed)
    random.seed(seed)
    model = SceneCardinalityModel().to(device)
    weights = _class_weights(examples).to(device)
    loader = DataLoader(
        CardinalityDataset(examples),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=_collate,
        generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        losses: list[float] = []
        for people, people_mask, frame_meta, valid, lengths, targets in loader:
            logits = model(
                people.to(device),
                people_mask.to(device),
                frame_meta.to(device),
                valid.to(device),
                lengths.to(device),
            )
            targets = targets.to(device)
            loss = sum(
                F.cross_entropy(
                    logits[:, direction],
                    targets[:, direction],
                    weight=weights[direction],
                )
                for direction in range(2)
            ) / 2.0
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            losses.append(float(loss.item()))
        mean_loss = sum(losses) / max(1, len(losses))
        history.append({"epoch": float(epoch), "loss": mean_loss})
        if epoch == 1 or epoch == epochs or epoch % 4 == 0:
            print(
                json.dumps({"phase": "train", "epoch": epoch, "loss": mean_loss}),
                flush=True,
            )
    return model.eval(), history


@torch.inference_mode()
def evaluate_model(
    model: SceneCardinalityModel,
    examples: Sequence[CardinalityExample],
    *,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    if not examples:
        return {"episodes": 0, "exact": 0, "exact_accuracy": 0.0}
    loader = DataLoader(
        CardinalityDataset(examples),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=_collate,
    )
    role_probabilities: dict[tuple[str, str], torch.Tensor] = {}
    offset = 0
    for people, people_mask, frame_meta, valid, lengths, _targets in loader:
        logits = model(
            people.to(device),
            people_mask.to(device),
            frame_meta.to(device),
            valid.to(device),
            lengths.to(device),
        )
        probabilities = torch.softmax(logits, dim=-1).cpu()
        for row in probabilities:
            example = examples[offset]
            role_probabilities[(example.episode_id, example.camera_role)] = row
            offset += 1

    by_episode: dict[str, list[CardinalityExample]] = defaultdict(list)
    for example in examples:
        by_episode[example.episode_id].append(example)
    exact = 0
    direction_correct = [0, 0]
    overflow_episodes = 0
    by_family: dict[str, Counter[str]] = defaultdict(Counter)
    confidence: list[float] = []
    failures: list[dict[str, Any]] = []
    for episode_id, rows in sorted(by_episode.items()):
        reference = rows[0]
        role_rows = [
            role_probabilities[(episode_id, role)]
            for role in ("inside", "outside")
            if (episode_id, role) in role_probabilities
        ]
        if len(role_rows) != 2:
            continue
        fused = torch.stack(role_rows).clamp(min=1e-9).log().mean(dim=0).exp()
        predicted = tuple(int(value) for value in fused.argmax(dim=-1).tolist())
        is_exact = predicted == reference.target_counts
        exact += int(is_exact)
        overflow_episodes += int(
            any(value >= COUNT_CLASSES - 1 for value in reference.raw_counts)
        )
        family = by_family[reference.family]
        family["episodes"] += 1
        family["exact"] += int(is_exact)
        for direction in range(2):
            direction_correct[direction] += int(predicted[direction] == reference.target_counts[direction])
            confidence.append(float(fused[direction, predicted[direction]].item()))
        if not is_exact and len(failures) < 100:
            failures.append(
                {
                    "episode_id": episode_id,
                    "family": reference.family,
                    "raw_counts": list(reference.raw_counts),
                    "target_counts": list(reference.target_counts),
                    "predicted": list(predicted),
                    "confidence": [
                        float(fused[direction, predicted[direction]].item())
                        for direction in range(2)
                    ],
                }
            )
    episodes = len(by_episode)
    ordered_confidence = sorted(confidence)
    return {
        "episodes": episodes,
        "exact": exact,
        "exact_accuracy": exact / max(1, episodes),
        "direction_accuracy": [
            direction_correct[0] / max(1, episodes),
            direction_correct[1] / max(1, episodes),
        ],
        "overflow_episodes": overflow_episodes,
        "confidence": {
            "min": ordered_confidence[0] if ordered_confidence else None,
            "p50": ordered_confidence[len(ordered_confidence) // 2] if ordered_confidence else None,
            "max": ordered_confidence[-1] if ordered_confidence else None,
        },
        "by_family": {
            family: dict(sorted(values.items()))
            for family, values in sorted(by_family.items())
        },
        "failures": failures,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Train scene cardinality only on production-shaped synthetic runtime windows. "
            "Class 2 means two-or-more per direction."
        )
    )
    parser.add_argument("--train-seeds", type=int, nargs="+", default=[20261201, 20261202])
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=[20261203, 20261204])
    parser.add_argument("--train-scale", type=float, default=0.05)
    parser.add_argument("--eval-scale", type=float, default=0.02)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--dataset-workers", type=int, default=1)
    parser.add_argument("--device", default=None)
    parser.add_argument("--family-spec", type=Path, action="append", default=[])
    parser.add_argument("--family-count", type=int, default=0)
    parser.add_argument("--train-multi-crossing", type=int, default=0)
    parser.add_argument("--eval-multi-crossing", type=int, default=0)
    parser.add_argument("--parent-model", type=Path, default=DEFAULT_PARENT_MODEL)
    parser.add_argument("--short-model", type=Path, default=DEFAULT_SHORT_MODEL)
    parser.add_argument(
        "--scene-boundary-model",
        type=Path,
        default=DEFAULT_SCENE_BOUNDARY_MODEL,
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.dataset_workers < 1:
        parser.error("--dataset-workers must be positive")
    if args.train_scale <= 0.0 or args.eval_scale <= 0.0:
        parser.error("training and evaluation scale must be positive")
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch size must be positive")
    family_specs = load_family_specs(args.family_spec) if args.family_spec else []
    if family_specs and args.family_count < 1:
        parser.error("--family-count must be positive when --family-spec is used")
    device = torch.device(
        args.device if args.device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="passage-cardinality-") as temporary:
        noop_path = Path(temporary) / "window-extraction-cardinality.pt"
        _write_noop_checkpoint(noop_path)
        train_examples: list[CardinalityExample] = []
        train_build: dict[str, Any] = {}
        for seed in args.train_seeds:
            examples, counters = build_examples(
                seed=seed,
                scale=args.train_scale,
                split=f"cardinality-train-{seed}",
                dataset_workers=args.dataset_workers,
                noop_cardinality_path=noop_path,
                parent_model=args.parent_model,
                short_model=args.short_model,
                scene_boundary_model=args.scene_boundary_model,
                family_specs=family_specs,
                family_count=args.family_count,
                multi_crossing_count=args.train_multi_crossing,
            )
            train_examples.extend(examples)
            train_build[str(seed)] = counters
            print(
                json.dumps(
                    {
                        "phase": "train_build",
                        "seed": seed,
                        "examples": len(examples),
                        **counters,
                    }
                ),
                flush=True,
            )

        model, loss_history = train_model(
            train_examples,
            seed=int(args.train_seeds[0]),
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            batch_size=args.batch_size,
            device=device,
        )
        evaluations: dict[str, Any] = {}
        eval_build: dict[str, Any] = {}
        for seed in args.eval_seeds:
            examples, counters = build_examples(
                seed=seed,
                scale=args.eval_scale,
                split=f"cardinality-eval-{seed}",
                dataset_workers=args.dataset_workers,
                noop_cardinality_path=noop_path,
                parent_model=args.parent_model,
                short_model=args.short_model,
                scene_boundary_model=args.scene_boundary_model,
                family_specs=family_specs,
                family_count=args.family_count,
                multi_crossing_count=args.eval_multi_crossing,
            )
            eval_build[str(seed)] = counters
            metrics = evaluate_model(
                model,
                examples,
                batch_size=args.batch_size,
                device=device,
            )
            evaluations[str(seed)] = metrics
            print(
                json.dumps(
                    {
                        "phase": "eval",
                        "seed": seed,
                        "episodes": metrics["episodes"],
                        "exact_accuracy": metrics["exact_accuracy"],
                        "overflow_episodes": metrics["overflow_episodes"],
                    }
                ),
                flush=True,
            )

    training = {
        "data_policy": "synthetic_only",
        "window_policy": "production_lifecycle",
        "representation": "production_scene_boundary_cardinality_frames",
        "train_seeds": list(args.train_seeds),
        "train_scale": float(args.train_scale),
        "epochs": int(args.epochs),
        "learning_rate": float(args.learning_rate),
        "batch_size": int(args.batch_size),
        "reconstruction_case_ids": [str(spec["case_id"]) for spec in family_specs],
        "reconstruction_family_count": int(args.family_count) if family_specs else 0,
        "multi_crossing_worlds_per_seed": int(args.train_multi_crossing),
        "initialization": "scratch",
    }
    args.model.parent.mkdir(parents=True, exist_ok=True)
    torch.save(_checkpoint_payload(model.cpu(), training=training), args.model)
    report = {
        "schema_version": 1,
        "model": str(args.model),
        "model_sha256": _sha256(args.model),
        "checkpoint_version": CHECKPOINT_VERSION,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "count_semantics": list(COUNT_SEMANTICS),
        "training": training,
        "train_build": train_build,
        "train_examples": len(train_examples),
        "loss_history": loss_history,
        "evaluation_seeds": list(args.eval_seeds),
        "evaluation_scale": float(args.eval_scale),
        "evaluation_multi_crossing_worlds_per_seed": int(args.eval_multi_crossing),
        "eval_build": eval_build,
        "evaluations": evaluations,
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "phase": "done",
                "model": str(args.model),
                "model_sha256": report["model_sha256"],
                "report": str(args.report),
                "elapsed_seconds": report["elapsed_seconds"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
