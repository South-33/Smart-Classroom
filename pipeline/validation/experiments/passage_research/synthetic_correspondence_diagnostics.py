"""Diagnose correspondence observability in a synthetic two-camera cache.

This is a data-quality tool, not a passage candidate. Synthetic actor identity
is read only from the labels file to measure how much correspondence evidence
survived detector/tracker simulation. Runtime observations remain the exact
production-safe cache payload.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from .synthetic_scene_event_model import CacheData, load_cache


def _percentile(values: Sequence[float], quantile: float) -> float | None:
    if not values:
        return None
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be in [0, 1]")
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _family(label_record: Mapping[str, Any]) -> str:
    return str(label_record.get("diagnostics", {}).get("family", "unknown"))


def analyze_correspondence_observability(cache: CacheData) -> dict[str, Any]:
    """Return label-only tracker-purity and two-camera observability ceilings."""

    label_boundary = cache.manifest.get("label_boundary", {})
    if label_boundary.get("track_observation_actor_labels") is not True:
        raise RuntimeError("cache does not contain labels-only track observation actor supervision")

    runtime_observations = 0
    labeled_observations = 0
    track_purities: list[float] = []
    actor_camera_fragment_counts: list[int] = []
    actor_switches = 0
    actor_continuations = 0
    truth_events = 0
    actor_observed_both = 0
    truth_bracketed = 0
    bracket_gaps_ms: list[float] = []
    truth_by_family: Counter[str] = Counter()
    both_by_family: Counter[str] = Counter()
    bracketed_by_family: Counter[str] = Counter()

    for runtime_record, label_record in zip(
        cache.runtime_records,
        cache.label_records,
        strict=True,
    ):
        runtime_rows = list(runtime_record["runtime"]["observations"])
        track_labels = list(label_record["labels"].get("track_observations", ()))
        runtime_observations += len(runtime_rows)
        labeled_observations += len(track_labels)

        runtime_keys = {
            (
                str(row["camera_role"]),
                int(row["local_track_id"]),
                int(row["frame_index"]),
            )
            for row in runtime_rows
        }
        label_keys = {
            (
                str(row["camera_role"]),
                int(row["local_track_id"]),
                int(row["frame_index"]),
            )
            for row in track_labels
        }
        if label_keys != runtime_keys:
            raise RuntimeError(
                f"track observation labels do not cover runtime observations for {runtime_record['sample_id']}"
            )

        by_track: dict[tuple[str, int], list[Mapping[str, Any]]] = defaultdict(list)
        actor_tracks: dict[tuple[str, str], set[int]] = defaultdict(set)
        actor_times: dict[tuple[str, str], list[float]] = defaultdict(list)
        for row in track_labels:
            role = str(row["camera_role"])
            track_id = int(row["local_track_id"])
            actor_id = str(row["actor_id"])
            by_track[(role, track_id)].append(row)
            actor_tracks[(actor_id, role)].add(track_id)
            actor_times[(actor_id, role)].append(float(row["timestamp_ms"]))

        for rows in by_track.values():
            ordered = sorted(rows, key=lambda row: int(row["frame_index"]))
            counts = Counter(str(row["actor_id"]) for row in ordered)
            majority = counts.most_common(1)[0][1]
            track_purities.append(majority / len(ordered))
            for previous, current in zip(ordered, ordered[1:]):
                if str(previous["actor_id"]) == str(current["actor_id"]):
                    actor_continuations += 1
                else:
                    actor_switches += 1

        actor_camera_fragment_counts.extend(len(track_ids) for track_ids in actor_tracks.values())

        family = _family(label_record)
        for event in label_record["labels"]["events"]:
            truth_events += 1
            truth_by_family[family] += 1
            actor_id = str(event["actor_id"])
            timestamp_ms = float(event["timestamp_ms"])
            if str(event["transfer"]) == "B_to_A":
                source_role, destination_role = "outside", "inside"
            elif str(event["transfer"]) == "A_to_B":
                source_role, destination_role = "inside", "outside"
            else:
                raise RuntimeError(f"unknown physical transfer: {event['transfer']!r}")

            source_times = sorted(actor_times.get((actor_id, source_role), ()))
            destination_times = sorted(actor_times.get((actor_id, destination_role), ()))
            if not source_times or not destination_times:
                continue
            actor_observed_both += 1
            both_by_family[family] += 1
            source_before = [value for value in source_times if value <= timestamp_ms]
            destination_after = [value for value in destination_times if value >= timestamp_ms]
            if not source_before or not destination_after:
                continue
            truth_bracketed += 1
            bracketed_by_family[family] += 1
            bracket_gaps_ms.append(destination_after[0] - source_before[-1])

    track_count = len(track_purities)
    actor_camera_count = len(actor_camera_fragment_counts)
    transition_count = actor_switches + actor_continuations
    families = sorted(truth_by_family)
    return {
        "schema_version": 1,
        "purpose": "labels-only correspondence observability diagnostic",
        "cache": {
            "split": cache.manifest["split"],
            "schema_version": cache.manifest["schema_version"],
            "worlds": len(cache.runtime_records),
            "runtime_content_sha256": cache.manifest["files"]["runtime"]["content_sha256"],
            "labels_content_sha256": cache.manifest["files"]["labels"]["content_sha256"],
            "track_assignment_method": label_boundary.get("track_assignment_method"),
        },
        "observation_labels": {
            "runtime_observations": runtime_observations,
            "labeled_observations": labeled_observations,
            "coverage": labeled_observations / runtime_observations if runtime_observations else 1.0,
        },
        "local_tracker_lineages": {
            "tracks": track_count,
            "perfect_purity_fraction": (
                sum(value == 1.0 for value in track_purities) / track_count if track_count else 1.0
            ),
            "impure_tracks": sum(value < 1.0 for value in track_purities),
            "purity": {
                "minimum": min(track_purities) if track_purities else None,
                "p05": _percentile(track_purities, 0.05),
                "median": _percentile(track_purities, 0.5),
            },
            "actor_switch_transitions": actor_switches,
            "actor_continuation_transitions": actor_continuations,
            "actor_switch_fraction": actor_switches / transition_count if transition_count else 0.0,
        },
        "actor_camera_fragmentation": {
            "actor_camera_pairs": actor_camera_count,
            "fragmented_fraction": (
                sum(value > 1 for value in actor_camera_fragment_counts) / actor_camera_count
                if actor_camera_count
                else 0.0
            ),
            "median_tracks_per_actor_camera": _percentile(actor_camera_fragment_counts, 0.5),
            "p95_tracks_per_actor_camera": _percentile(actor_camera_fragment_counts, 0.95),
            "maximum_tracks_per_actor_camera": (
                max(actor_camera_fragment_counts) if actor_camera_fragment_counts else 0
            ),
        },
        "truth_observability": {
            "truth_events": truth_events,
            "actor_observed_on_both_cameras": actor_observed_both,
            "actor_observed_on_both_fraction": (
                actor_observed_both / truth_events if truth_events else 1.0
            ),
            "source_before_and_destination_after_truth": truth_bracketed,
            "source_before_and_destination_after_fraction": (
                truth_bracketed / truth_events if truth_events else 1.0
            ),
            "bracket_gap_ms": {
                "p05": _percentile(bracket_gaps_ms, 0.05),
                "median": _percentile(bracket_gaps_ms, 0.5),
                "p95": _percentile(bracket_gaps_ms, 0.95),
                "maximum": max(bracket_gaps_ms) if bracket_gaps_ms else None,
            },
            "by_family": {
                family: {
                    "truth": truth_by_family[family],
                    "actor_observed_on_both_cameras": both_by_family[family],
                    "source_before_and_destination_after_truth": bracketed_by_family[family],
                }
                for family in families
            },
        },
        "interpretation": {
            "tracklet_only_recall_ceiling": (
                "The both-camera actor-observation fraction is an oracle ceiling for any formulation "
                "that requires a tracked observation of the same person on both cameras."
            ),
            "runtime_boundary": (
                "Synthetic actor identity is used only to measure this ceiling and is not a runtime feature."
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = analyze_correspondence_observability(load_cache(args.cache))
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
