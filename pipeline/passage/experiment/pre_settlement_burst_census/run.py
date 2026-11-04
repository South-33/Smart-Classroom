"""Synthetic-only census of pre-settlement P065 burst ownership.

The qualified close-event failure is concentrated in three nearby exits, while
fixed 750 ms wall-clock tiles split that sequence into mostly single-event
targets. This diagnostic asks a narrower structural question before any model
work: can the first frozen-P065 decoded exit peak open one causal, bounded burst
that owns the complete nearby physical-exit sequence?

Burst anchors use only frozen P065 decoder output before settlement. Physical
truth is scorer-only. No route matching, learned head, threshold search,
settlement change, production change, or reviewed-real value is used.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.training import scene_crossing as scene_training
from pipeline.passage.training.resource_policy import exclusive_heavy_job, lower_current_process_priority
from pipeline.passage.training.source_binding import (
    require_stable_source_binding,
    sha256_file,
    source_bindings,
)


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/pre-settlement-burst-census-freeze-20261104.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/pre-settlement-burst-census-20261104.json"

SEED = 2026117190
SCALE = 0.001
COUNTS = {
    "multi_crossing": 64,
    "continuous_stream": 24,
    "local_multiplicity": 64,
    "handoff_robustness": 8,
    "dense_crowd": 64,
    "tangential_edge_transfer": 16,
}
SOURCE_FPS = (15.0, 20.0, 30.0)
DATASET_WORKERS = 2

# 750 ms is the already-qualified close label boundary. The 1.5 s history and
# wait cover the known first-to-third triple-close span without using a global
# wall-clock tile. The same 1.5 s bounded wait was already studied elsewhere;
# this census changes ownership, not the delay by tuning it on this seed.
CLOSE_GAP_MS = 750.0
HISTORY_MS = 1500.0
WAIT_MS = 1500.0

GATE = {
    "close_clusters_min": 24,
    "triple_clusters_min": 8,
    "close_cluster_coverage_min": 0.85,
    "triple_cluster_coverage_min": 0.80,
    "local_close_cluster_coverage_min": 0.80,
    "multi_close_cluster_coverage_min": 0.80,
    "single_truth_bursts_min": 24,
    "multi_truth_bursts_min": 12,
    "failure": (
        "Stop before a learned burst model. Do not tune the 750 ms close gap, "
        "1.5 s history/wait, decoder thresholds/prominence, family counts, or seed."
    ),
}


def _decoded_exit_peaks(
    example,
    logits: torch.Tensor,
    *,
    thresholds: tuple[tuple[float, float], ...],
    peak_prominence: float,
) -> list[dict[str, Any]]:
    probabilities = torch.sigmoid(logits.detach().cpu()).tolist()
    decoders = tuple(
        live.SceneCrossingDecoder(
            thresholds[lane],
            peak_prominence=peak_prominence,
        )
        for lane in range(len(thresholds))
    )
    peaks: list[dict[str, Any]] = []
    for timestamp_ms, scores in zip(
        example.timestamps_ms.tolist(), probabilities, strict=True
    ):
        for lane_index, decoder in enumerate(decoders):
            lane_scores = tuple(float(row[lane_index]) for row in scores)
            for decoded in decoder.observe_probabilities(timestamp_ms, lane_scores):
                if decoded.direction != "exit":
                    continue
                peaks.append(
                    {
                        "lane": int(lane_index),
                        "evidence_ms": float(decoded.evidence_timestamp_ms),
                        "decision_ms": float(decoded.decision_timestamp_ms),
                        "confidence": float(decoded.confidence),
                    }
                )
    return sorted(
        peaks,
        key=lambda row: (
            float(row["decision_ms"]),
            float(row["evidence_ms"]),
            int(row["lane"]),
        ),
    )


def _bursts(peaks: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Create non-overlapping event-time ownership from causal peak anchors."""

    bursts: list[dict[str, Any]] = []
    index = 0
    previous_right = -float("inf")
    while index < len(peaks):
        anchor = peaks[index]
        decision_ms = float(anchor["decision_ms"])
        evidence_ms = float(anchor["evidence_ms"])
        deadline_ms = decision_ms + WAIT_MS
        grouped = []
        while index < len(peaks) and float(peaks[index]["decision_ms"]) <= deadline_ms + 1e-9:
            grouped.append(dict(peaks[index]))
            index += 1
        left_ms = max(previous_right, evidence_ms - HISTORY_MS)
        right_ms = evidence_ms + WAIT_MS
        bursts.append(
            {
                "anchor_evidence_ms": evidence_ms,
                "anchor_decision_ms": decision_ms,
                "readout_ms": deadline_ms,
                "left_ms": left_ms,
                "right_ms": right_ms,
                "decoded_peaks": grouped,
            }
        )
        previous_right = right_ms
    return bursts


def _exit_clusters(example) -> list[list[Any]]:
    exits = sorted(
        (truth for truth in example.truth_events if truth.direction == "exit"),
        key=lambda truth: float(truth.timestamp_ms),
    )
    clusters: list[list[Any]] = []
    for truth in exits:
        if not clusters:
            clusters.append([truth])
            continue
        gap = float(truth.timestamp_ms) - float(clusters[-1][-1].timestamp_ms)
        if gap <= CLOSE_GAP_MS + 1e-9:
            clusters[-1].append(truth)
        else:
            clusters.append([truth])
    return clusters


def _truths_for_burst(example, burst: Mapping[str, Any]) -> list[Any]:
    left = float(burst["left_ms"])
    right = float(burst["right_ms"])
    return sorted(
        (
            truth
            for truth in example.truth_events
            if truth.direction == "exit"
            and float(truth.timestamp_ms) > left + 1e-9
            and float(truth.timestamp_ms) <= right + 1e-9
        ),
        key=lambda truth: float(truth.timestamp_ms),
    )


def _cluster_owner(cluster: Sequence[Any], bursts: Sequence[Mapping[str, Any]]) -> int | None:
    start = float(cluster[0].timestamp_ms)
    end = float(cluster[-1].timestamp_ms)
    for index, burst in enumerate(bursts):
        if start > float(burst["left_ms"]) + 1e-9 and end <= float(burst["right_ms"]) + 1e-9:
            return index
    return None


def _fraction(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else numerator / denominator


def _run() -> dict[str, Any]:
    if RESULT.exists():
        raise FileExistsError(f"refusing to overwrite {RESULT}")
    if not FREEZE.is_file():
        raise FileNotFoundError(f"missing freeze: {FREEZE}")
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    current_helper = sha256_file(Path(__file__))
    if freeze.get("helper_sha256") != current_helper:
        raise RuntimeError("pre-settlement burst helper changed after freeze")
    if freeze.get("seed") != SEED or freeze.get("gate") != GATE:
        raise RuntimeError("pre-settlement burst protocol changed after freeze")

    owners = source_bindings(scored_runtime_only=True)
    if freeze.get("owner_sources") != owners:
        raise RuntimeError("Passage owner sources changed after burst freeze")

    lower_current_process_priority()
    with exclusive_heavy_job(ROOT, action="pre-settlement-burst-census"):
        examples = scene_training.build_examples(
            split="pre-settlement-burst-census",
            scale=SCALE,
            seed=SEED,
            multi_crossing=COUNTS["multi_crossing"],
            continuous_stream=COUNTS["continuous_stream"],
            local_multiplicity=COUNTS["local_multiplicity"],
            handoff_robustness=COUNTS["handoff_robustness"],
            dense_crowd=COUNTS["dense_crowd"],
            tangential_edge_transfer=COUNTS["tangential_edge_transfer"],
            dataset_workers=DATASET_WORKERS,
            source_fps_values=SOURCE_FPS,
        )
        model, _payload = scene_training._load_weights_for_decoder_recalibration(SOURCE)
        thresholds, peak_prominence = scene_training._decoder_settings_from_checkpoint(SOURCE)
        logits_rows = scene_training._logits_for_examples(
            model,
            examples,
            device=torch.device("cpu"),
        )
    require_stable_source_binding(owners, scored_runtime_only=True)

    burst_records: list[dict[str, Any]] = []
    cluster_records: list[dict[str, Any]] = []
    cluster_family_counts: dict[str, Counter[str]] = defaultdict(Counter)
    burst_truth_hist = Counter()
    for example, logits in zip(examples, logits_rows, strict=True):
        peaks = _decoded_exit_peaks(
            example,
            logits,
            thresholds=thresholds,
            peak_prominence=peak_prominence,
        )
        bursts = _bursts(peaks)
        for burst_index, burst in enumerate(bursts):
            truths = _truths_for_burst(example, burst)
            burst_truth_hist[len(truths)] += 1
            burst_records.append(
                {
                    "world_id": example.world_id,
                    "family": example.family,
                    "burst_index": burst_index,
                    "anchor_evidence_ms": float(burst["anchor_evidence_ms"]),
                    "anchor_decision_ms": float(burst["anchor_decision_ms"]),
                    "readout_ms": float(burst["readout_ms"]),
                    "left_ms": float(burst["left_ms"]),
                    "right_ms": float(burst["right_ms"]),
                    "decoded_peak_count": len(burst["decoded_peaks"]),
                    "truth_exit_count": len(truths),
                    "truth_timestamps_ms": [float(truth.timestamp_ms) for truth in truths],
                }
            )

        for cluster_index, cluster in enumerate(_exit_clusters(example)):
            if len(cluster) < 2:
                continue
            owner = _cluster_owner(cluster, bursts)
            size_name = "triple_plus" if len(cluster) >= 3 else "double"
            cluster_family_counts[example.family]["total"] += 1
            cluster_family_counts[example.family][size_name] += 1
            if owner is not None:
                cluster_family_counts[example.family]["covered"] += 1
                cluster_family_counts[example.family][f"{size_name}_covered"] += 1
            cluster_records.append(
                {
                    "world_id": example.world_id,
                    "family": example.family,
                    "cluster_index": cluster_index,
                    "size": len(cluster),
                    "start_ms": float(cluster[0].timestamp_ms),
                    "end_ms": float(cluster[-1].timestamp_ms),
                    "span_ms": float(cluster[-1].timestamp_ms) - float(cluster[0].timestamp_ms),
                    "covered_by_one_burst": owner is not None,
                    "owner_burst_index": owner,
                }
            )

    close_total = len(cluster_records)
    close_covered = sum(bool(row["covered_by_one_burst"]) for row in cluster_records)
    triple_rows = [row for row in cluster_records if int(row["size"]) >= 3]
    triple_covered = sum(bool(row["covered_by_one_burst"]) for row in triple_rows)
    family_summary: dict[str, Any] = {}
    for family, counts in sorted(cluster_family_counts.items()):
        total = int(counts["total"])
        covered = int(counts["covered"])
        triples = int(counts["triple_plus"])
        triple_family_covered = int(counts["triple_plus_covered"])
        family_summary[family] = {
            "close_clusters": total,
            "covered": covered,
            "coverage": _fraction(covered, total),
            "triple_plus_clusters": triples,
            "triple_plus_covered": triple_family_covered,
            "triple_plus_coverage": _fraction(triple_family_covered, triples),
        }

    single_bursts = int(burst_truth_hist.get(1, 0))
    multi_bursts = int(sum(count for size, count in burst_truth_hist.items() if size >= 2))
    checks = {
        "close_population": close_total >= int(GATE["close_clusters_min"]),
        "triple_population": len(triple_rows) >= int(GATE["triple_clusters_min"]),
        "close_coverage": (_fraction(close_covered, close_total) or 0.0)
        >= float(GATE["close_cluster_coverage_min"]),
        "triple_coverage": (_fraction(triple_covered, len(triple_rows)) or 0.0)
        >= float(GATE["triple_cluster_coverage_min"]),
        "local_close_coverage": float(
            family_summary.get("local_multiplicity", {}).get("coverage") or 0.0
        ) >= float(GATE["local_close_cluster_coverage_min"]),
        "multi_close_coverage": float(
            family_summary.get("multi_crossing", {}).get("coverage") or 0.0
        ) >= float(GATE["multi_close_cluster_coverage_min"]),
        "single_burst_population": single_bursts >= int(GATE["single_truth_bursts_min"]),
        "multi_burst_population": multi_bursts >= int(GATE["multi_truth_bursts_min"]),
    }
    result = {
        "schema_version": 1,
        "kind": "passage_pre_settlement_burst_census",
        "date": "2026-11-04",
        "decision": "burst_anchor_information_pass" if all(checks.values()) else "burst_anchor_information_reject",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "question": freeze["question"],
        "seed": SEED,
        "counts": COUNTS,
        "source_fps": SOURCE_FPS,
        "close_gap_ms": CLOSE_GAP_MS,
        "history_ms": HISTORY_MS,
        "wait_ms": WAIT_MS,
        "gate": GATE,
        "checks": checks,
        "summary": {
            "worlds": len(examples),
            "decoded_exit_peaks": sum(int(row["decoded_peak_count"]) for row in burst_records),
            "bursts": len(burst_records),
            "burst_truth_count_histogram": {str(k): int(v) for k, v in sorted(burst_truth_hist.items())},
            "single_truth_bursts": single_bursts,
            "multi_truth_bursts": multi_bursts,
            "close_clusters": close_total,
            "close_clusters_covered": close_covered,
            "close_cluster_coverage": _fraction(close_covered, close_total),
            "triple_plus_clusters": len(triple_rows),
            "triple_plus_clusters_covered": triple_covered,
            "triple_plus_cluster_coverage": _fraction(triple_covered, len(triple_rows)),
        },
        "by_family": family_summary,
        "cluster_records": cluster_records,
        "burst_records": burst_records,
        "bindings": {
            "helper_sha256": current_helper,
            "source_p065_sha256": sha256_file(SOURCE),
            "owner_sources": owners,
        },
        "policy": (
            "Diagnosis only. Burst anchors are frozen-P065 decoded exit peaks before support "
            "settlement. Physical truth is scorer-only. This result cannot authorize threshold "
            "tuning, route matching, a learned head, runtime changes, holdout, or reviewed-real replay."
        ),
    }
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main() -> None:
    result = _run()
    print(
        json.dumps(
            {
                "result": str(RESULT),
                "decision": result["decision"],
                "checks": result["checks"],
                "summary": result["summary"],
                "by_family": result["by_family"],
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
