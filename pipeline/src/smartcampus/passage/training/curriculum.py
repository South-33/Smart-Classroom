"""Active scalable synthetic curriculum for Passage model development.

This module is deliberately model-agnostic. It composes the existing physical
and crowded world generators into one deterministic train/holdout population
and reports coverage before any model is trained.

Runtime scope is fixed: Camera A + Camera B only. Synthetic actor IDs and truth
exist only to construct labels and diagnostics; they are never runtime inputs.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, fields
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .worlds import (
    CrowdedWorld,
    generate_archive_failure_family_worlds,
    generate_crowded_worlds,
    generate_continuous_stream_worlds,
    generate_handoff_robustness_worlds,
    generate_local_multiplicity_worlds,
    generate_mirrored_crowded_worlds,
    generate_multi_crossing_worlds,
    generate_reverse_edge_linger_worlds,
    generate_slow_passage_worlds,
    truth_for_crowded_world,
)
from .worlds import (
    World,
    generate_inside_edge_entry_worlds,
    generate_near_jamb_worlds,
    generate_worlds,
    truth_for_world,
)


WorldLike = World | CrowdedWorld


@dataclass(frozen=True, slots=True)
class CurriculumCounts:
    """World counts for one deterministic curriculum split."""

    ordinary: int = 1200
    crowded: int = 900
    mirrored_crowded: int = 900
    reverse_edge_negative: int = 300
    slow_out_and_back: int = 300
    archive_failure_per_pattern: int = 300
    near_jamb_transfer: int = 0
    inside_edge_entry_transfer: int = 0
    multi_crossing: int = 0
    continuous_stream: int = 0
    local_multiplicity: int = 0
    handoff_robustness: int = 0

    def scaled(self, factor: float) -> "CurriculumCounts":
        if factor <= 0.0:
            raise ValueError("scale factor must be positive")

        def scale(value: int) -> int:
            return max(1, int(round(value * factor)))

        return CurriculumCounts(
            ordinary=scale(self.ordinary),
            crowded=scale(self.crowded),
            mirrored_crowded=scale(self.mirrored_crowded),
            reverse_edge_negative=scale(self.reverse_edge_negative),
            slow_out_and_back=scale(self.slow_out_and_back),
            archive_failure_per_pattern=scale(self.archive_failure_per_pattern),
            near_jamb_transfer=(0 if self.near_jamb_transfer == 0 else scale(self.near_jamb_transfer)),
            inside_edge_entry_transfer=(
                0
                if self.inside_edge_entry_transfer == 0
                else scale(self.inside_edge_entry_transfer)
            ),
            multi_crossing=(0 if self.multi_crossing == 0 else scale(self.multi_crossing)),
            continuous_stream=(
                0 if self.continuous_stream == 0 else scale(self.continuous_stream)
            ),
            local_multiplicity=(
                0 if self.local_multiplicity == 0 else scale(self.local_multiplicity)
            ),
            handoff_robustness=(
                0 if self.handoff_robustness == 0 else scale(self.handoff_robustness)
            ),
        )


@dataclass(frozen=True, slots=True)
class CurriculumWorld:
    family: str
    world: WorldLike
    observation_options: Mapping[str, Any] | None = None


DEFAULT_COUNTS = CurriculumCounts()


def _family_split(split: str, family: str) -> str:
    # Family is part of the deterministic namespace so identical local indexes
    # in different generators can never share a seed/world id by accident.
    return f"{split}-{family}"


def build_curriculum(
    *,
    split: str,
    counts: CurriculumCounts = DEFAULT_COUNTS,
    base_seed: int = 20260916,
    family_specs: Sequence[Mapping[str, Any]] = (),
    family_count: int = 100,
) -> tuple[CurriculumWorld, ...]:
    """Build one deterministic, mixed two-camera synthetic population."""

    if not split.strip():
        raise ValueError("split must not be empty")
    for field in fields(counts):
        value = int(getattr(counts, field.name))
        if value < 0:
            raise ValueError(f"{field.name} must be non-negative")

    items: list[CurriculumWorld] = []

    def add(family: str, worlds: Sequence[WorldLike]) -> None:
        items.extend(CurriculumWorld(family=family, world=world) for world in worlds)

    if counts.ordinary:
        add(
            "ordinary",
            generate_worlds(
                counts.ordinary,
                split=_family_split(split, "ordinary"),
                base_seed=base_seed + 11,
            ),
        )
    if counts.crowded:
        add(
            "crowded",
            generate_crowded_worlds(
                counts.crowded,
                split=_family_split(split, "crowded"),
                base_seed=base_seed + 23,
            ),
        )
    if counts.mirrored_crowded:
        add(
            "mirrored_crowded",
            generate_mirrored_crowded_worlds(
                counts.mirrored_crowded,
                split=_family_split(split, "mirrored-crowded"),
                base_seed=base_seed + 29,
            ),
        )
    if counts.reverse_edge_negative:
        add(
            "reverse_edge_negative",
            generate_reverse_edge_linger_worlds(
                counts.reverse_edge_negative,
                split=_family_split(split, "reverse-edge-negative"),
                base_seed=base_seed + 37,
            ),
        )
    if counts.slow_out_and_back:
        add(
            "slow_out_and_back",
            generate_slow_passage_worlds(
                counts.slow_out_and_back,
                split=_family_split(split, "slow-out-and-back"),
                base_seed=base_seed + 41,
            ),
        )
    if counts.archive_failure_per_pattern:
        add(
            "archive_failure",
            generate_archive_failure_family_worlds(
                counts.archive_failure_per_pattern,
                split=_family_split(split, "archive-failure"),
                base_seed=base_seed + 53,
            ),
        )
    if counts.near_jamb_transfer:
        add(
            "near_jamb_transfer",
            generate_near_jamb_worlds(
                counts.near_jamb_transfer,
                split=_family_split(split, "near-jamb-transfer"),
                base_seed=base_seed + 61,
            ),
        )
    if counts.inside_edge_entry_transfer:
        add(
            "inside_edge_entry_transfer",
            generate_inside_edge_entry_worlds(
                counts.inside_edge_entry_transfer,
                split=_family_split(split, "inside-edge-entry-transfer"),
                base_seed=base_seed + 67,
            ),
        )
    if counts.multi_crossing:
        add(
            "multi_crossing",
            generate_multi_crossing_worlds(
                counts.multi_crossing,
                split=_family_split(split, "multi-crossing"),
                base_seed=base_seed + 71,
            ),
        )
    if counts.continuous_stream:
        add(
            "continuous_stream",
            generate_continuous_stream_worlds(
                counts.continuous_stream,
                split=_family_split(split, "continuous-stream"),
                base_seed=base_seed + 73,
            ),
        )
    if counts.local_multiplicity:
        add(
            "local_multiplicity",
            generate_local_multiplicity_worlds(
                counts.local_multiplicity,
                split=_family_split(split, "local-multiplicity"),
                base_seed=base_seed + 79,
            ),
        )
    if counts.handoff_robustness:
        add(
            "handoff_robustness",
            generate_handoff_robustness_worlds(
                counts.handoff_robustness,
                split=_family_split(split, "handoff-robustness"),
                base_seed=base_seed + 83,
            ),
        )

    from .failure_reconstruction import generate_family

    for spec in family_specs:
        items.extend(generate_family(spec, count=family_count, split=split, base_seed=base_seed))
    world_ids = [item.world.world_id for item in items]
    seeds = [(item.family, int(item.world.seed)) for item in items]
    if len(world_ids) != len(set(world_ids)):
        raise RuntimeError("synthetic curriculum produced duplicate world IDs")
    if len(seeds) != len(set(seeds)):
        raise RuntimeError("synthetic curriculum produced duplicate family/seed pairs")
    return tuple(items)


def _actors(world: WorldLike) -> tuple[Any, ...]:
    if isinstance(world, World):
        return (world.actor,)
    return tuple(world.actors)


def _truth(world: WorldLike) -> list[Any]:
    if isinstance(world, World):
        return truth_for_world(world)
    return truth_for_crowded_world(world)


def summarize_curriculum(items: Sequence[CurriculumWorld]) -> dict[str, Any]:
    if not items:
        raise ValueError("curriculum must not be empty")

    families: Counter[str] = Counter()
    scenarios: Counter[str] = Counter()
    directions: Counter[str] = Counter()
    truth_events = 0
    zero_truth_worlds = 0
    actor_count = 0
    x_values: list[float] = []
    heights: list[float] = []
    durations_ms: list[float] = []

    for item in items:
        families[item.family] += 1
        actors = _actors(item.world)
        actor_count += len(actors)
        for actor in actors:
            scenarios[str(actor.scenario)] += 1
            x_values.append(float(actor.x))
            heights.append(float(actor.height))
            durations_ms.append(float(actor.end_ms - actor.start_ms))
        truth = _truth(item.world)
        if not truth:
            zero_truth_worlds += 1
        for event in truth:
            truth_events += 1
            directions[str(event.direction)] += 1

    return {
        "scope": {
            "runtime_inputs": "two_fixed_jetson_cameras_only",
            "camera_roles": ["inside", "outside"],
            "labels_only": ["synthetic_actor_id", "synthetic_crossing_truth"],
            "learned_output_classes": ["not_crossing", "crossing"],
            "product_direction_mapping": {"A_to_B": "exit", "B_to_A": "entry"},
        },
        "worlds": len(items),
        "actors": actor_count,
        "truth_events": truth_events,
        "zero_truth_worlds": zero_truth_worlds,
        "families": dict(sorted(families.items())),
        "actor_scenarios": dict(sorted(scenarios.items())),
        "truth_directions": {
            "entry": int(directions.get("entry", 0)),
            "exit": int(directions.get("exit", 0)),
        },
        "continuous_ranges": {
            "x": [min(x_values), max(x_values)],
            "height_m": [min(heights), max(heights)],
            "actor_duration_ms": [min(durations_ms), max(durations_ms)],
        },
    }


def build_manifest(
    *,
    split: str,
    counts: CurriculumCounts = DEFAULT_COUNTS,
    base_seed: int = 20260916,
    family_specs: Sequence[Mapping[str, Any]] = (),
    family_count: int = 100,
) -> dict[str, Any]:
    items = build_curriculum(split=split, counts=counts, base_seed=base_seed,
                             family_specs=family_specs, family_count=family_count)
    return {
        "schema_version": 1,
        "purpose": "active two-camera synthetic passage training curriculum",
        "split": split,
        "base_seed": int(base_seed),
        "counts": asdict(counts),
        "reconstructed_family_count": family_count if family_specs else 0,
        "reconstructed_case_ids": [spec["case_id"] for spec in family_specs],
        "summary": summarize_curriculum(items),
        "rules": [
            "fixed two-camera Jetson product scope",
            "synthetic IDs and truth are labels/scorer diagnostics only",
            "train/holdout split namespaces must differ",
            "increase scale/diversity before hand-tuning production thresholds",
        ],
    }


def _counts_from_args(args: argparse.Namespace) -> CurriculumCounts:
    counts = DEFAULT_COUNTS.scaled(args.scale)
    overrides: Mapping[str, int | None] = {
        "ordinary": args.ordinary,
        "crowded": args.crowded,
        "mirrored_crowded": args.mirrored_crowded,
        "reverse_edge_negative": args.reverse_edge_negative,
        "slow_out_and_back": args.slow_out_and_back,
        "archive_failure_per_pattern": args.archive_failure_per_pattern,
        "near_jamb_transfer": args.near_jamb_transfer,
        "inside_edge_entry_transfer": args.inside_edge_entry_transfer,
        "multi_crossing": args.multi_crossing,
        "continuous_stream": args.continuous_stream,
        "local_multiplicity": args.local_multiplicity,
        "handoff_robustness": args.handoff_robustness,
    }
    values = asdict(counts)
    for key, value in overrides.items():
        if value is not None:
            if key in {
                "near_jamb_transfer",
                "inside_edge_entry_transfer",
                "multi_crossing",
                "continuous_stream",
                "local_multiplicity",
                "handoff_robustness",
            }:
                if value < 0:
                    raise SystemExit("--near-jamb-transfer must be non-negative")
            elif value <= 0:
                raise SystemExit(f"--{key.replace('_', '-')} must be positive")
            values[key] = int(value)
    return CurriculumCounts(**values)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True)
    parser.add_argument("--base-seed", type=int, default=20260916)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--ordinary", type=int)
    parser.add_argument("--crowded", type=int)
    parser.add_argument("--mirrored-crowded", type=int)
    parser.add_argument("--reverse-edge-negative", type=int)
    parser.add_argument("--slow-out-and-back", type=int)
    parser.add_argument("--near-jamb-transfer", type=int)
    parser.add_argument("--inside-edge-entry-transfer", type=int)
    parser.add_argument("--multi-crossing", type=int)
    parser.add_argument("--continuous-stream", type=int)
    parser.add_argument("--local-multiplicity", type=int)
    parser.add_argument("--handoff-robustness", type=int)
    parser.add_argument("--archive-failure-per-pattern", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--family-spec", type=Path, action="append", default=[], help="reconstruction JSON or folder of accumulated regression families")
    parser.add_argument("--family-count", type=int, default=100, help="worlds per reconstructed family in this split")
    args = parser.parse_args(argv)

    from .failure_reconstruction import load_family_specs

    manifest = build_manifest(
        split=args.split,
        counts=_counts_from_args(args),
        base_seed=args.base_seed,
        family_specs=load_family_specs(args.family_spec),
        family_count=args.family_count,
    )
    encoded = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(encoded, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")


if __name__ == "__main__":
    main()

