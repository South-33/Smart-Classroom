"""Evaluate one existing Passage checkpoint on independent synthetic data."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Sequence

import torch

from .curriculum import DEFAULT_COUNTS
from .failure_reconstruction import load_family_specs
from .installed_evaluation import _load_checkpoint, _window_feature_summary
from .train import (
    DEFAULT_DATASET_WORKERS,
    DEFAULT_HISTORY_SECONDS,
    DEFAULT_START_OBSERVE_SECONDS,
    _batches,
    _build_or_load_dataset,
    _event_metrics,
    _model_logits,
    _predict_runtime,
    _sample_metrics,
    _sha256_file,
    _zero_curriculum_counts,
)


@torch.inference_mode()
def _negative_probability_diagnostics(model, samples, *, device: torch.device, batch_size: int):
    by_boundary: dict[str, list[dict[str, object]]] = {"start": [], "end": []}
    for batch in _batches(samples, batch_size=batch_size, shuffle_seed=None):
        probabilities = torch.softmax(_model_logits(model, batch, device=device), dim=-1)[
            :, 1
        ].cpu().tolist()
        for sample, probability in zip(batch, probabilities, strict=True):
            if sample.label != 0:
                continue
            by_boundary.setdefault(sample.boundary, []).append(
                {
                    "sample_id": sample.sample_id,
                    "family": sample.family,
                    "camera_role": sample.camera_role,
                    "boundary": sample.boundary,
                    "crossing_probability": float(probability),
                    "feature_summary": _window_feature_summary(sample.features),
                }
            )
    return {
        boundary: sorted(rows, key=lambda row: float(row["crossing_probability"]), reverse=True)[:10]
        for boundary, rows in by_boundary.items()
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="dev.ps1 validate passage evaluate-synthetic",
        description=(
            "Score an existing Passage checkpoint on independent generated synthetic "
            "worlds. Use this to prove a reconstructed real-failure family reproduces "
            "the model error before retraining."
        ),
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--scale", type=float, default=0.02)
    parser.add_argument("--family-spec", type=Path, action="append", default=[])
    parser.add_argument("--family-count", type=int, default=100)
    parser.add_argument("--base-seed", type=int, default=20260917)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--dataset-workers", type=int, default=DEFAULT_DATASET_WORKERS)
    parser.add_argument(
        "--start-observe-seconds",
        type=float,
        help=(
            "override checkpoint-bound target-track evidence before a start decision; "
            "legacy checkpoints imply 1.0 s"
        ),
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)

    if not math.isfinite(args.scale) or args.scale < 0.0:
        parser.error("--scale must be finite and non-negative")
    if args.family_count < 1:
        parser.error("--family-count must be positive")
    if args.batch_size < 1 or args.dataset_workers < 1:
        parser.error("--batch-size and --dataset-workers must be positive")

    started = time.perf_counter()
    family_specs = load_family_specs(args.family_spec)
    if args.scale == 0.0 and not family_specs:
        parser.error("--scale 0 requires at least one usable --family-spec")
    # Reject an invalid checkpoint before spending time generating a population.
    model, metadata = _load_checkpoint(args.model)
    checkpoint_start_observe_seconds = float(
        metadata.get("start_observe_seconds", DEFAULT_START_OBSERVE_SECONDS)
    )
    start_observe_seconds = (
        checkpoint_start_observe_seconds
        if args.start_observe_seconds is None
        else float(args.start_observe_seconds)
    )
    if not 0.1 <= start_observe_seconds <= DEFAULT_HISTORY_SECONDS:
        parser.error(
            f"--start-observe-seconds must be within 0.1..{DEFAULT_HISTORY_SECONDS}"
        )
    counts = (
        _zero_curriculum_counts()
        if args.scale == 0.0
        else DEFAULT_COUNTS.scaled(args.scale)
    )
    phase_started = time.perf_counter()
    dataset, cache_receipt = _build_or_load_dataset(
        cache_path=None,
        split="checkpoint-synthetic-eval",
        counts=counts,
        base_seed=args.base_seed,
        start_observe_seconds=start_observe_seconds,
        family_specs=family_specs,
        family_count=args.family_count,
        dataset_workers=args.dataset_workers,
    )
    dataset_seconds = time.perf_counter() - phase_started
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    model.to(device)
    model.eval()

    phase_started = time.perf_counter()
    sample_metrics, _labelled_rows = _sample_metrics(
        model,
        dataset.samples,
        device=device,
        batch_size=args.batch_size,
    )
    labelled_evaluation_seconds = time.perf_counter() - phase_started
    phase_started = time.perf_counter()
    runtime_rows = _predict_runtime(
        model,
        dataset.runtime_samples,
        device=device,
        batch_size=args.batch_size,
    )
    runtime_inference_seconds = time.perf_counter() - phase_started
    phase_started = time.perf_counter()
    event_metrics = _event_metrics(
        runtime_rows,
        truth_events=dataset.truth_event_rows,
        observable_event_keys=dataset.observable_event_keys,
    )
    event_scoring_seconds = time.perf_counter() - phase_started
    report = {
        "schema_version": 1,
        "mode": "passage-synthetic-checkpoint-evaluation",
        "model": {
            "path": str(args.model),
            "sha256": _sha256_file(args.model),
            "metadata": metadata,
            "device": str(device),
            "torch_version": torch.__version__,
            "cuda_build": torch.version.cuda,
        },
        "dataset": {
            "data_origin": "synthetic_only",
            "split": "checkpoint-synthetic-eval",
            "scale": args.scale,
            "base_seed": args.base_seed,
            "family_specs": family_specs,
            "family_count": args.family_count if family_specs else 0,
            "start_observe_seconds": start_observe_seconds,
            "checkpoint_start_observe_seconds": checkpoint_start_observe_seconds,
            "timing_override": args.start_observe_seconds is not None,
            "worlds": dataset.worlds,
            "truth_events": dataset.truth_events,
            "observable_truth_events": dataset.observable_truth_events,
            "observation_ceiling_recall": (
                dataset.observable_truth_events / dataset.truth_events
                if dataset.truth_events
                else 0.0
            ),
            "cache": cache_receipt,
        },
        "evaluation": {
            "lifecycle_sample": sample_metrics,
            "event": event_metrics,
            "highest_probability_negative_windows": _negative_probability_diagnostics(
                model,
                dataset.samples,
                device=device,
                batch_size=args.batch_size,
            ),
        },
        "timing_seconds": {
            "dataset": dataset_seconds,
            "labelled_evaluation": labelled_evaluation_seconds,
            "runtime_inference": runtime_inference_seconds,
            "event_scoring": event_scoring_seconds,
            "total": time.perf_counter() - started,
        },
    }
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "report": str(args.report.resolve()),
                    "worlds": dataset.worlds,
                    "truth_events": dataset.truth_events,
                    "observable_truth_events": dataset.observable_truth_events,
                    "event": {
                        key: value
                        for key, value in event_metrics.items()
                        if not isinstance(value, (list, dict))
                    },
                    "next": (
                        "Confirm the reconstructed family reproduces the intended failure "
                        "mechanism before retraining."
                    ),
                },
                indent=2,
            )
        )
    else:
        print(rendered)


if __name__ == "__main__":
    main()
