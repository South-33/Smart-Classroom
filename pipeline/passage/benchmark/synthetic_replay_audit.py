"""Fast, fail-closed audit of saved synthetic paired Passage event replays.

This never runs a model, opens a camera or reads real school review data.
Physical truth is read only from the source freeze. Any saved actor-credit
summary is recomputed from raw emitted events, even on no-crossing controls.

Usage:
    python -m pipeline.passage.benchmark.synthetic_replay_audit \
        --source benchmark/receipts/frozen-sources.json \
        --gate benchmark/receipts/predeclared-gate.json \
        --result experiment/.../replay-part-1.json \
        --result experiment/.../replay-part-2.json
"""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Any

from pipeline.passage.benchmark.synthetic_actor_credit import (
    MATCH_TOLERANCE_MS,
    credit_events,
)

ROOT = Path(__file__).resolve().parents[3]
RENDERS = ROOT / "pipeline/passage/training/output/rendered-observation"
VALID_DIRECTIONS = frozenset(("entry", "exit"))
METRICS = ("tp", "fp", "fn")


class AuditFailure(ValueError):
    """Source, replay, event-credit or evaluation-selection contract failed."""


def _read(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise AuditFailure(f"{path} must contain a JSON object")
    return value, sha256(raw).hexdigest()


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise AuditFailure(reason)


def _validated_events(value: Any, *, scope: str, duration_ms: float) -> list[dict]:
    _require(isinstance(value, list), f"{scope}: events must be a list")
    events = []
    for index, row in enumerate(value):
        _require(isinstance(row, dict), f"{scope}: event {index} must be an object")
        _require(row.get("direction") in VALID_DIRECTIONS,
                 f"{scope}: invalid event direction")
        timestamp = row.get("timestamp_ms")
        _require(isinstance(timestamp, (int, float)) and not isinstance(timestamp, bool)
                 and math.isfinite(timestamp) and -1e-4 <= timestamp <= duration_ms + 1e-4,
                 f"{scope}: invalid event timestamp")
        events.append(row)
    return events


def _expected_source_rows(source: dict, selection: set[str]) -> dict[tuple[str, str], dict]:
    result = {}
    _require(source.get("kind") == "synthetic_doorway_flow_source_freeze_v1",
             "unsupported source freeze kind")
    for group in source.get("groups", ()):
        family = group["name"]
        if family not in selection:
            continue
        arms = group["arms"]
        _require(set(arms) == {"positive", "control"},
                 f"{family}: expected both physical arms")
        for arm, value in arms.items():
            _require(value["truth"] is None if arm == "control" else
                     isinstance(value["truth"], dict),
                     f"{family}/{arm}: expected true crossing and no-crossing control")
            physical_truth = [] if arm == "control" else [value["truth"]]
            if physical_truth:
                _require(physical_truth[0]["direction"] == group["direction"],
                         f"{family}: truth direction changed")
            key = (family, arm)
            _require(key not in result, f"{family}/{arm}: duplicate in frozen source")
            result[key] = {
                "manifest_sha256": value["manifest_sha256"],
                "rgb_sha256": value["frames_sha256"],
                "truth": physical_truth,
                "duration_ms": (int(value["source_frames"]) - 1) * 1000.0 / float(value["fps"]),
                "scene": value["scene"],
            }
    _require(result and {family for family, _ in result} == selection,
             "source freeze lacks one or more selected families")
    return result


def audit(
    source_path: Path,
    replay_paths: list[Path],
    *,
    gate_path: Path | None = None,
    families: set[str] | None = None,
    verify_pixels: bool = False,
) -> dict:
    """Recompute source-bound physical actor credit; never trust saved totals."""
    _require(bool(replay_paths), "at least one replay required")
    source, source_sha = _read(source_path)
    gate, gate_sha = _read(gate_path) if gate_path is not None else (None, None)
    selected = set(families or ())
    if gate is not None:
        _require(gate.get("previously_reviewed_synthetic_holdout_freeze_sha256") == source_sha,
                 "predeclared gate does not bind this source freeze")
        declared = set(gate.get("holdout_families") or ())
        _require(bool(declared), "gate has no predeclared held-out families")
        if selected:
            _require(selected == declared,
                     "requested families differ from predeclared gate")
        selected = declared
    if not selected:
        selected = {group["name"] for group in source.get("groups", ())}
    expected = _expected_source_rows(source, selected)

    if verify_pixels:
        from pipeline.passage.training.rendered_observation import (
            rendered_frame_set_sha256,
        )
        for key, frozen in expected.items():
            folder = RENDERS / frozen["scene"]
            manifest_path = folder / "render-manifest.json"
            raw = manifest_path.read_bytes()
            _require(sha256(raw).hexdigest() == frozen["manifest_sha256"],
                     f"{key}: source manifest changed")
            actual = rendered_frame_set_sha256(folder, json.loads(raw))
            _require(actual == frozen["rgb_sha256"],
                     f"{key}: decoded RGB source changed")

    seen: set[tuple[str, str]] = set()
    models: dict[str, str] = {}
    counts = {"original": Counter(), "challenger": Counter()}
    artifacts = []
    model_keys = None
    passage_checkpoints = set()
    for path in replay_paths:
        replay, replay_sha = _read(path)
        _require(replay.get("source_freeze_sha256") == source_sha,
                 f"{path}: replay not bound to frozen source")
        rows = replay.get("rows")
        _require(isinstance(rows, list) and rows,
                 f"{path}: replay has no physical rows")
        if "p065_checkpoint_sha256" in replay:
            checkpoint = replay["p065_checkpoint_sha256"]
            _require(isinstance(checkpoint, str) and len(checkpoint) == 64,
                     f"{path}: invalid Passage model checkpoint hash")
            passage_checkpoints.add(checkpoint)
        artifacts.append({"path": str(path), "sha256": replay_sha})
        file_counts = {"original": Counter(), "challenger": Counter()}
        for row in rows:
            key = row.get("family", replay.get("family")), row["arm"]
            _require(key in expected, f"{key}: unexpected family or arm")
            _require(key not in seen, f"{key}: duplicate physical scene")
            seen.add(key)
            source_record = expected[key]
            trial_keys = set(row).intersection({"original", "challenger", "oracle_visible_person"})
            _require("original" in trial_keys and len(trial_keys) == 2,
                     f"{key}: expected baseline and exactly one candidate")
            candidate = next(iter(trial_keys - {"original"}))
            if model_keys is None:
                model_keys = ("original", candidate)
            _require(model_keys == ("original", candidate),
                     "cannot mix different challenger types in one gate")
            for label, field in (("original", "original"), ("challenger", candidate)):
                trial = row[field]
                scope = f"{key}/{label}"
                _require(trial.get("synthetic_case") == key[0]
                         and trial.get("physical_arm") == key[1],
                         f"{scope}: scene identity changed")
                _require(trial.get("source_manifest_sha256") == source_record["manifest_sha256"]
                         and trial.get("source_rgb_sha256") == source_record["rgb_sha256"],
                         f"{scope}: source manifest or RGB hash changed")
                _require(trial.get("actor_truth") == source_record["truth"],
                         f"{scope}: physical truth changed")
                model_sha = trial.get("model_sha256")
                _require(isinstance(model_sha, str) and len(model_sha) == 64,
                         f"{scope}: model hash unavailable")
                envelope_name = (
                    "detector_baseline_sha256" if label == "original"
                    else "detector_challenger_sha256"
                )
                if envelope_name in replay:
                    _require(replay[envelope_name] == model_sha,
                             f"{scope}: model hash disagrees with replay envelope")
                if label in models:
                    _require(models[label] == model_sha,
                             f"{scope}: inconsistent model checkpoint across scenes")
                models[label] = model_sha
                events = _validated_events(
                    trial.get("events"),
                    scope=scope,
                    duration_ms=source_record["duration_ms"],
                )
                recomputed = credit_events(
                    events, source_record["truth"],
                    tolerance_ms=MATCH_TOLERANCE_MS,
                )
                _require(trial.get("actor_credit") == recomputed,
                         f"{scope}: stored actor credit differs from emitted events and physical truth")
                counts[label].update({name: recomputed[name] for name in METRICS})
                file_counts[label].update({name: recomputed[name] for name in METRICS})
        # A per-file total, when present, is also subject to verification.
        saved = replay.get("counts")
        if saved is not None:
            for key, label in (("original", "original"), (model_keys[1], "challenger")):
                _require(saved.get(key) == {metric: file_counts[label][metric] for metric in METRICS},
                         f"{path}: reported total for {key} is wrong")

    _require(seen == set(expected),
             f"missing physical arms: {sorted(set(expected) - seen)}")
    _require(len(passage_checkpoints) <= 1,
             "replay parts were scored using different Passage checkpoints")
    totals = {
        name: {metric: tally[metric] for metric in METRICS}
        for name, tally in counts.items()
    }
    _require(totals["original"]["tp"] + totals["original"]["fn"] ==
             totals["challenger"]["tp"] + totals["challenger"]["fn"],
             "different physical crossing populations")
    base = totals["original"]
    candidate = totals["challenger"]
    no_new_false = candidate["fp"] <= base["fp"]
    no_lost_true = candidate["tp"] >= base["tp"]
    recall_gain = candidate["tp"] > base["tp"]
    accepted = no_new_false and no_lost_true and recall_gain
    return {
        "kind": "source_bound_synthetic_replay_preservation_audit_v1",
        "source_freeze_sha256": source_sha,
        "predeclared_gate_sha256": gate_sha,
        "replays": artifacts,
        "families": sorted(selected),
        "paired_scenes": len(seen),
        "event_match_tolerance_ms": MATCH_TOLERANCE_MS,
        "models": models,
        "counts": totals,
        "preservation": {
            "no_new_false_events": no_new_false,
            "no_true_crossing_losses": no_lost_true,
            "at_least_one_new_true_crossing": recall_gain,
            "passed": accepted,
        },
        "reviewed_real_accuracy_claim_allowed": False,
        "note": "Synthetic physical-time event credit. Gate failure is not a claim about reviewed-real accuracy.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--gate", type=Path)
    parser.add_argument("--result", action="append", type=Path, required=True)
    parser.add_argument("--family", action="append", default=[])
    parser.add_argument("--verify-pixels", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(
        args.source, args.result, gate_path=args.gate,
        families=set(args.family), verify_pixels=args.verify_pixels,
    )
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        if args.output.exists():
            parser.error("output exists: immutable research results cannot be overwritten")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")


if __name__ == "__main__":
    main()
