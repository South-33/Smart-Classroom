"""Replay one fixed, previously reviewed crowd diagnostic. No media or labels written."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Iterable, Sequence

from pipeline.passage.training.source_binding import (
    require_stable_source_binding,
    sha256_file,
    source_bindings,
)

_PASSAGE = Path(__file__).resolve().parents[1]
_PROFILE = Path(__file__).parent / "receipts" / "crowd-diagnostic-20261213.json"
_GROUPS = ("close", "negative", "single")
_METRICS = ("truth_events", "tp", "fp", "fn", "duplicates", "wrong_direction",
            "unlabelled_emitted_events", "ambiguous_emitted_events")
_Case = tuple[str, Path, Path]
_Errors = tuple[frozenset[str], int]


def _input_hash(cases: Iterable[_Case]) -> str:
    digest = hashlib.sha256()
    for _, label, trace in cases:
        for kind, file in (("label", label), ("receipt", trace / "report.json"),
                           ("A", trace / "camera_A.samples.jsonl.gz"),
                           ("B", trace / "camera_B.samples.jsonl.gz")):
            if not file.is_file():
                raise ValueError(f"Missing {kind} input; the diagnostic cannot substitute another clip")
            digest.update(f"{kind}:{sha256_file(file)};".encode())
    return digest.hexdigest()


def _resolve_cases(root: Path, profile: dict) -> list[_Case]:
    # Match file names first; only read the fifteen selected labels and trace pairs.
    labels = {
        hashlib.sha256(file.name.encode()).hexdigest(): file
        for file in (root / "labels").glob("passage_*_blind.json")
    }
    groups = profile["label_filename_sha256"]
    keys = [key for group in _GROUPS for key in groups[group]]
    if any(len(groups[group]) != 5 for group in _GROUPS) or len(set(keys)) != 15:
        raise ValueError("Expected five distinct sessions in each of the three groups")
    if set(keys).difference(labels):
        raise ValueError("Missing selected review label; use the original local --review-root")
    cases = []
    for group in _GROUPS:
        for key in groups[group]:
            label = labels[key]
            session = label.name.removeprefix("passage_").removesuffix("_blind.json")
            cases.append((group, label, root / "data" / "reviews" / session / "observations"))
    if _input_hash(cases) != profile["input_sha256"]:
        raise ValueError("Reviewed evidence changed; do not replace labels or refresh this receipt")
    return cases


def _paired_changes(before: list[_Errors], after: list[_Errors]) -> Counter:
    """Equal totals can hide a newly missed person or a duplicate in another clip."""
    changes = Counter()
    for (old_misses, old_fp), (new_misses, new_fp) in zip(before, after, strict=True):
        changes.update(
            recovered_truths=len(old_misses - new_misses),
            newly_missed_truths=len(new_misses - old_misses),
            added_fp_by_clip=max(new_fp - old_fp, 0),
            removed_fp_by_clip=max(old_fp - new_fp, 0),
        )
    return changes


def _score(cases: list[_Case], model: Path, sources: dict[str, str]) -> tuple[dict, list[_Errors]]:
    from pipeline.passage.benchmark.installed_evaluation import evaluate_installed_scene_crossing

    checkpoint = sha256_file(model)
    errors = []
    counts = {group: Counter() for group in _GROUPS}
    for group, label, trace in cases:
        result = evaluate_installed_scene_crossing(
            trace_dir=trace, ground_truth_path=label, model_path=model,
        )
        bindings = result["bindings"]
        if (
            not result["timing"]["cross_camera_timing_usable"]
            or bindings["model"]["sha256"] != checkpoint
            or bindings["runtime_source_sha256"] != sources
        ):
            raise RuntimeError("Scoring input or runtime changed; discard mixed results")
        metrics = result["metrics"]
        counts[group].update({key: metrics[key] for key in _METRICS})
        errors.append((frozenset(metrics["missed_truth_event_ids"]), metrics["fp"]))
    return {"model_sha256": checkpoint, "by_group": counts}, errors


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="dev.ps1 validate passage crowd-probe", description=__doc__)
    parser.add_argument("--review-root", type=Path, default=_PASSAGE / "review")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audit", action="store_true", help="Verify the 15 input bundles without loading models")
    mode.add_argument("--scene-crossing-model", type=Path, action="append",
                      help="Repeat for paired comparison; defaults to the frozen v6 and v7 checkpoints")
    args = parser.parse_args(argv)
    profile = json.loads(_PROFILE.read_text(encoding="utf-8"))
    cases = _resolve_cases(args.review_root, profile)
    summary = {
        "purpose": profile["purpose"],
        "sessions": len(cases),
        "input_sha256": profile["input_sha256"],
    }
    if not args.audit:
        from pipeline.passage.training.resource_policy import initialize_cpu_worker

        initialize_cpu_worker()
        sources = source_bindings(scored_runtime_only=True)
        summary["runtime_sha256"] = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
        models = args.scene_crossing_model or [_PASSAGE / f"tri_passage_v{v}.pt" for v in (6, 7)]
        baseline, errors = _score(cases, models[0], sources)
        results = [baseline]
        for model in models[1:]:
            result, new_errors = _score(cases, model, sources)
            result["vs_first"] = _paired_changes(errors, new_errors)
            results.append(result)
        summary["models"] = results
        require_stable_source_binding(sources, scored_runtime_only=True)
        if _input_hash(cases) != profile["input_sha256"]:
            raise RuntimeError("Reviewed evidence changed during replay; discard mixed results")
    print(json.dumps(summary, indent=2, sort_keys=True))
