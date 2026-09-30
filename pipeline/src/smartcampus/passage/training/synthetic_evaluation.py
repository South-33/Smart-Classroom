"""Evaluate one existing Passage checkpoint on independent synthetic data."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time
from typing import Sequence

import torch

from .curriculum import DEFAULT_COUNTS, CurriculumCounts
from .failure_reconstruction import load_family_specs, validate_family_specs
from .installed_evaluation import _load_checkpoint, _window_feature_summary
from .source_binding import sha256_file
from .train import (
    DEFAULT_DATASET_WORKERS,
    DEFAULT_HISTORY_SECONDS,
    DEFAULT_START_OBSERVE_SECONDS,
    _batches,
    _build_or_load_dataset,
    _event_metrics,
    _labelled_window_oracle_event_metrics,
    _model_logits,
    _predict_runtime,
    _sample_metrics,
    _zero_curriculum_counts,
)


def _family_regressions(
    baseline: dict[str, object],
    candidate: dict[str, object],
) -> dict[str, dict[str, dict[str, int]]]:
    """Return families whose event TP/FP/FN became worse than the baseline."""

    baseline_families = baseline.get("by_family", {})
    candidate_families = candidate.get("by_family", {})
    if not isinstance(baseline_families, dict) or not isinstance(candidate_families, dict):
        raise ValueError("event metrics are missing by_family counts")
    regressions: dict[str, dict[str, dict[str, int]]] = {}
    for family in sorted(baseline_families.keys() | candidate_families.keys()):
        # Older reports omitted perfectly clean negative families. Their first
        # false event must still count as a regression.
        baseline_counts = baseline_families.get(family, {})
        if not isinstance(baseline_counts, dict):
            raise ValueError(f"invalid baseline family counts for {family!r}")
        candidate_counts = candidate_families.get(family, {})
        if not isinstance(candidate_counts, dict):
            raise ValueError(f"invalid candidate family counts for {family!r}")
        before = {key: int(baseline_counts.get(key, 0)) for key in ("tp", "fp", "fn")}
        after = {key: int(candidate_counts.get(key, 0)) for key in ("tp", "fp", "fn")}
        if after["tp"] < before["tp"] or after["fp"] > before["fp"] or after["fn"] > before["fn"]:
            regressions[str(family)] = {"baseline": before, "candidate": after}
    return regressions


def _load_dataset_recipe(path: Path) -> tuple[dict[str, object], dict[str, object]]:
    """Restore generation settings, never observations or labels from a report."""
    report = json.loads(path.read_text(encoding="utf-8-sig"))
    if report.get("mode") != "passage-synthetic-checkpoint-evaluation":
        raise ValueError("dataset recipe must come from an evaluate-synthetic report")
    recipe = dict(report["dataset"])
    if recipe.get("data_origin") != "synthetic_only" or recipe.get("split") != "checkpoint-synthetic-eval":
        raise ValueError("dataset recipe must use the synthetic checkpoint evaluation split")
    specs = recipe["family_specs"]
    if not isinstance(specs, list) or not all(isinstance(spec, dict) for spec in specs):
        raise ValueError("dataset recipe family_specs must be embedded objects")
    validate_family_specs(specs)
    if len({spec["case_id"] for spec in specs}) != len(specs):
        raise ValueError("dataset recipe family case_ids must be unique")
    for key in ("base_seed", "family_count"):
        if type(recipe[key]) is not int:
            raise ValueError(f"dataset recipe {key} must be an integer")
    if specs and recipe["family_count"] < 1:
        raise ValueError("dataset recipe family_count must be positive with families")
    if "counts" in recipe:
        values = recipe["counts"]
        if not isinstance(values, dict) or set(values) != set(asdict(CurriculumCounts())):
            raise ValueError("dataset recipe counts must specify every curriculum family")
        if any(type(value) is not int or value < 0 for value in values.values()):
            raise ValueError("dataset recipe counts must be non-negative integers")
    receipt = {
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
        "base_seed": recipe["base_seed"],
        "cache_sha256": recipe.get("cache", {}).get("sha256"),
        "counts_source": "embedded" if "counts" in recipe else "current_defaults_legacy_report",
        "note": "Uses current generator code; matching recipe alone does not prove identical observations.",
    }
    return recipe, receipt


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
    parser.add_argument(
        "--baseline-model",
        type=Path,
        help="score a baseline checkpoint on the exact same generated population",
    )
    parser.add_argument(
        "--require-no-family-regression",
        action="store_true",
        help="exit non-zero for lower TP, higher FP, or higher FN per family; this is not a readiness gate",
    )
    parser.add_argument(
        "--dataset-from-report", type=Path,
        help="reuse embedded synthetic settings from an evaluate-synthetic report; --base-seed may override",
    )
    parser.add_argument("--scale", type=float, help="base curriculum scale (default: 0.02)")
    parser.add_argument("--family-spec", type=Path, action="append", default=[])
    parser.add_argument("--family-count", type=int, help="worlds per reconstruction family (default: 100)")
    parser.add_argument("--base-seed", type=int, help="population seed (default: 20260917 or saved recipe)")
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

    recipe = None
    recipe_receipt = None
    if args.dataset_from_report is not None:
        if any(value is not None for value in (args.scale, args.family_count, args.start_observe_seconds)) or args.family_spec:
            parser.error("--dataset-from-report cannot be combined with scale, family, or observation-horizon overrides")
        try:
            recipe, recipe_receipt = _load_dataset_recipe(args.dataset_from_report)
            args.scale = float(recipe["scale"])
            args.family_count = int(recipe["family_count"]) if recipe["family_specs"] else 100
            args.start_observe_seconds = float(recipe["start_observe_seconds"])
            if args.base_seed is None:
                args.base_seed = recipe["base_seed"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(str(exc))
    else:
        args.scale = 0.02 if args.scale is None else args.scale
        args.family_count = 100 if args.family_count is None else args.family_count
        args.base_seed = 20260917 if args.base_seed is None else args.base_seed

    if not math.isfinite(args.scale) or args.scale < 0.0:
        parser.error("--scale must be finite and non-negative")
    if args.family_count < 1:
        parser.error("--family-count must be positive")
    if args.batch_size < 1 or args.dataset_workers < 1:
        parser.error("--batch-size and --dataset-workers must be positive")
    if args.require_no_family_regression and args.baseline_model is None:
        parser.error("--require-no-family-regression requires --baseline-model")

    started = time.perf_counter()
    family_specs = recipe["family_specs"] if recipe is not None else load_family_specs(args.family_spec)
    if args.scale == 0.0 and not family_specs:
        parser.error("--scale 0 requires at least one usable --family-spec")
    # Reject an invalid checkpoint before spending time generating a population.
    model, metadata = _load_checkpoint(args.model)
    baseline_model = None
    baseline_metadata = None
    if args.baseline_model is not None:
        baseline_model, baseline_metadata = _load_checkpoint(args.baseline_model)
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
    counts = CurriculumCounts(**recipe["counts"]) if recipe is not None and "counts" in recipe else (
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
    if recipe_receipt is not None:
        recipe_receipt["same_cached_observations"] = (
            recipe_receipt["cache_sha256"] is not None
            and recipe_receipt["cache_sha256"] == cache_receipt.get("sha256")
        )
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    model.to(device)
    model.eval()
    if baseline_model is not None:
        baseline_model.to(device)
        baseline_model.eval()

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
    phase_started = time.perf_counter()
    labelled_window_oracle_event_metrics = _labelled_window_oracle_event_metrics(dataset)
    oracle_scoring_seconds = time.perf_counter() - phase_started
    baseline_event_metrics = None
    baseline_sample_metrics = None
    comparison = None
    baseline_labelled_seconds = 0.0
    baseline_inference_seconds = 0.0
    baseline_scoring_seconds = 0.0
    if baseline_model is not None:
        phase_started = time.perf_counter()
        baseline_sample_metrics, _ = _sample_metrics(
            baseline_model,
            dataset.samples,
            device=device,
            batch_size=args.batch_size,
        )
        baseline_labelled_seconds = time.perf_counter() - phase_started
        phase_started = time.perf_counter()
        baseline_rows = _predict_runtime(
            baseline_model,
            dataset.runtime_samples,
            device=device,
            batch_size=args.batch_size,
        )
        baseline_inference_seconds = time.perf_counter() - phase_started
        phase_started = time.perf_counter()
        baseline_event_metrics = _event_metrics(
            baseline_rows,
            truth_events=dataset.truth_event_rows,
            observable_event_keys=dataset.observable_event_keys,
        )
        baseline_scoring_seconds = time.perf_counter() - phase_started
        regressions = _family_regressions(baseline_event_metrics, event_metrics)
        comparison = {
            "baseline_model": {
                "path": str(args.baseline_model),
                "sha256": sha256_file(args.baseline_model),
                "metadata": baseline_metadata,
            },
            "baseline_lifecycle_sample": baseline_sample_metrics,
            "baseline_event": baseline_event_metrics,
            "family_regressions": regressions,
            "no_family_regression": not regressions,
            "scope": "Relative comparison only. Inspect absolute errors; baseline errors are not an acceptance allowance.",
        }
    report = {
        "schema_version": 1,
        "mode": "passage-synthetic-checkpoint-evaluation",
        "model": {
            "path": str(args.model),
            "sha256": sha256_file(args.model),
            "metadata": metadata,
            "device": str(device),
            "torch_version": torch.__version__,
            "cuda_build": torch.version.cuda,
        },
        "dataset": {
            "data_origin": "synthetic_only",
            "split": "checkpoint-synthetic-eval",
            "scale": args.scale,
            "counts": asdict(counts),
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
            "recipe_source": recipe_receipt,
        },
        "evaluation": {
            "lifecycle_sample": sample_metrics,
            "event": event_metrics,
            "labelled_window_oracle_event": labelled_window_oracle_event_metrics,
            "highest_probability_negative_windows": _negative_probability_diagnostics(
                model,
                dataset.samples,
                device=device,
                batch_size=args.batch_size,
            ),
        },
        "comparison": comparison,
        "timing_seconds": {
            "dataset": dataset_seconds,
            "labelled_evaluation": labelled_evaluation_seconds,
            "runtime_inference": runtime_inference_seconds,
            "event_scoring": event_scoring_seconds,
            "labelled_window_oracle_event_scoring": oracle_scoring_seconds,
            "baseline_labelled_evaluation": baseline_labelled_seconds,
            "baseline_runtime_inference": baseline_inference_seconds,
            "baseline_event_scoring": baseline_scoring_seconds,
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
                        if not isinstance(value, (list, dict)) or key in {
                            "confusion", "false_event_evidence_by_boundary",
                        }
                    },
                    "comparison": (
                        None
                        if comparison is None
                        else {
                            "no_family_regression": comparison["no_family_regression"],
                            "family_regressions": comparison["family_regressions"],
                            "scope": comparison["scope"],
                        }
                    ),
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
    if (
        args.require_no_family_regression
        and comparison is not None
        and not comparison["no_family_regression"]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
