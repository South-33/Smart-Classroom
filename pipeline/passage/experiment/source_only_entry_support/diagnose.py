"""Information probe for source-only settlement of unsupported entry proposals.

P065 occasionally decodes a strong entry proposal that later expires because
the destination camera never contributes an arrival edge. This probe reuses
only already-consumed synthetic populations and asks whether a very strict
source-only fallback is event-safe enough to justify a fresh trial.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.experiment.handoff_candidate_hidden_verifier_trial import run as trial
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.runtime_replay import settled_events_from_snapshot
from pipeline.passage.training.resource_policy import exclusive_heavy_job
from pipeline.passage.training.source_binding import sha256_file


ROOT = Path(__file__).resolve().parents[4]
DATE = "2026-11-08"
FREEZE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "source-only-entry-support-information-v1-freeze-20261108.json"
)
RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "source-only-entry-support-information-v1-result-20261108.json"
)
FRESH_DIAGNOSTIC = ROOT / (
    "pipeline/passage/benchmark/receipts/fresh-trigger-diagnostic-p065-20261108.json"
)

RULES = (
    "source_departure_no_destination",
    "endpoint_source_no_destination",
)
PROTOCOL = {
    "train_seed": 2026131501,
    "validation_seed": 2026131502,
    "train_config": trial.PROTOCOL["train"],
    "validation_config": trial.PROTOCOL["validation"],
    "split_prefix": "hidden-verifier-v2",
}


def _portable_sha256(path: Path) -> str:
    return hashlib.sha256(
        path.read_text(encoding="utf-8")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
        .encode("utf-8")
    ).hexdigest()


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(dict(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    json.loads(temporary.read_text(encoding="utf-8"))
    temporary.replace(path)


def freeze() -> dict[str, Any]:
    if FREEZE.exists() or RESULT.exists():
        raise RuntimeError("source-only entry support artifacts already exist")
    source, metadata, digest = trial._source_model()
    del source
    payload = {
        "schema_version": 1,
        "kind": "passage_source_only_entry_support_information_v1_freeze",
        "date": DATE,
        "status": "frozen_before_consumed_synthetic_information_probe",
        "question": (
            "When P065 already decodes an entry but normal settlement expires for missing "
            "destination support, can a production-compatible unconsumed source departure "
            "safely authorize the event if no destination arrival exists at all?"
        ),
        "data_policy": {
            "synthetic_only": True,
            "reuse_consumed_hidden_verifier_v2_train_validation": True,
            "fresh_seed_opened": False,
            "independent_dev_opened": False,
            "reviewed_real_used_for_parameter_selection": False,
            "reviewed_real_used_for_mechanism_selection": True,
        },
        "mechanism_evidence": {
            "path": str(FRESH_DIAGNOSTIC.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(FRESH_DIAGNOSTIC),
            "role": "mechanism selection only; no score, timing, or geometry threshold selected from real data",
        },
        "protocol": PROTOCOL,
        "rules": [
            {
                "id": "source_departure_no_destination",
                "rule": (
                    "At expiry of an already-decoded entry proposal, require at least one "
                    "still-unconsumed outside departure in the production source window, "
                    "the newest departure to pass the existing entry-source motion veto, "
                    "and zero still-unconsumed inside arrivals in the complete production "
                    "destination window. Emit one entry and consume only that source edge."
                ),
            },
            {
                "id": "endpoint_source_no_destination",
                "rule": (
                    "Same as source_departure_no_destination, and additionally require the "
                    "selected source departure to carry one unambiguous endpoint lifecycle snapshot."
                ),
            },
        ],
        "selection_order": list(RULES),
        "selection": (
            "Evaluate rules in declared order. Select the first rule that passes every frozen "
            "train and validation safety check. No numeric threshold or timing search."
        ),
        "acceptance": {
            "train_tp_gain_min": 1,
            "validation_tp_gain_min": 1,
            "combined_tp_gain_min": 3,
            "fp_increase_max": 0,
            "duplicate_increase_max": 0,
            "wrong_direction_increase_max": 0,
            "per_family_fp_increase_max": 0,
        },
        "source_p065": {
            "path": str(trial.SOURCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": digest,
        },
        "source_thresholds": metadata["thresholds"],
        "source_peak_prominence": float(metadata["architecture"]["peak_prominence"]),
        "production_action": "none_P065_retained",
        "helper_sha256": _portable_sha256(Path(__file__)),
    }
    _write_json(FREEZE, payload)
    return payload


def _require_freeze() -> dict[str, Any]:
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if frozen.get("helper_sha256") != _portable_sha256(Path(__file__)):
        raise RuntimeError("source-only entry helper changed after freeze")
    if frozen.get("protocol") != PROTOCOL:
        raise RuntimeError("source-only entry protocol changed after freeze")
    if tuple(frozen.get("selection_order", ())) != RULES:
        raise RuntimeError("source-only entry rule order changed after freeze")
    if frozen.get("mechanism_evidence", {}).get("sha256") != sha256_file(FRESH_DIAGNOSTIC):
        raise RuntimeError("fresh mechanism evidence changed after freeze")
    if frozen.get("source_p065", {}).get("sha256") != sha256_file(trial.SOURCE):
        raise RuntimeError("P065 changed after source-only entry freeze")
    return frozen


class SourceOnlyEntrySettlement(live.SceneCrossingSettlement):
    """Production settlement plus an optional strict entry-only expiry fallback."""

    def __init__(self, *, rule: str | None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.rule = rule
        self.source_only_candidates: list[dict[str, Any]] = []
        self.source_only_emitted = 0

    def _available_edges(
        self,
        edges: Sequence[tuple[int, float, int]],
        *,
        direction: str,
        lower_ms: float,
        upper_ms: float,
    ) -> list[tuple[float, int]]:
        direction_index = live.DIRECTIONS.index(direction)
        consumed = self._consumed_support_edge_count[direction_index]
        output: list[tuple[float, int]] = []
        for edge_id, timestamp_ms, capacity in edges:
            if not (lower_ms - 1e-9 <= timestamp_ms <= upper_ms + 1e-9):
                continue
            remaining = int(capacity) - int(consumed.get(int(edge_id), 0))
            if remaining > 0:
                output.append((float(timestamp_ms), int(edge_id)))
        return output

    def _source_only_entry_edge(self, decoded) -> tuple[float, int, bool] | None:
        evidence_ms = float(decoded.evidence_timestamp_ms)
        start_ms = evidence_ms - live.EVENT_SUPPORT_LOOKBACK_MS
        end_ms = evidence_ms + live.EVENT_SUPPORT_MAX_DELAY_MS
        source_role, destination_role = self._support_roles("entry")
        role_slack_ms = (
            live.EVENT_SUPPORT_ROLE_SLACK_MS + live.EVENT_SUPPORT_ROLE_QUANTIZATION_MS
        )
        source_upper_ms = min(end_ms, evidence_ms + role_slack_ms)
        destination_lower_ms = max(start_ms, evidence_ms - role_slack_ms)

        destination_events = self._available_edges(
            self._support_arrival_edges[destination_role],
            direction="entry",
            lower_ms=destination_lower_ms,
            upper_ms=end_ms,
        )
        if destination_events:
            return None

        source_events = self._available_edges(
            self._support_departure_edges[source_role],
            direction="entry",
            lower_ms=start_ms,
            upper_ms=source_upper_ms,
        )
        masked = False
        if not source_events:
            source_events = self._available_edges(
                self._masked_replacement_departure_edges[source_role],
                direction="entry",
                lower_ms=start_ms,
                upper_ms=source_upper_ms,
            )
            masked = bool(source_events)
        if not source_events:
            return None

        # Production pairing deliberately does not reach behind a newer source
        # departure that fails the entry motion veto. Preserve that rule.
        source_ms, source_edge_id = max(source_events, key=lambda item: item[0])
        if not self._source_support_motion_compatible(
            direction="entry", source_edge_id=source_edge_id
        ):
            return None
        if evidence_ms - source_ms > live.EVENT_SUPPORT_MAX_DELAY_MS + 1e-9:
            prior = any(
                int(edge_id) != int(source_edge_id)
                and source_ms - live.EVENT_SUPPORT_EXTENDED_SOURCE_STABILITY_MS - 1e-9
                <= departure_ms
                < source_ms - 1e-9
                for edge_id, departure_ms, _capacity in self._support_departure_edges[
                    source_role
                ]
            )
            if prior:
                return None
        return source_ms, source_edge_id, masked

    def _record_support_decision(
        self,
        *,
        status: str,
        lane_index: int,
        decoded,
        now_ms: float,
        support_pair=None,
    ) -> None:
        if status == "expired" and decoded.direction == "entry":
            candidate = self._source_only_entry_edge(decoded)
            if candidate is not None:
                source_ms, source_edge_id, masked = candidate
                endpoint_backed = int(source_edge_id) in self._support_edge_endpoint
                row = {
                    "lane": live.EVENT_LANES[int(lane_index)],
                    "confidence": float(decoded.confidence),
                    "evidence_timestamp_ms": float(decoded.evidence_timestamp_ms),
                    "observed_at_ms": float(now_ms),
                    "source_departure_ms": float(source_ms),
                    "source_edge_id": int(source_edge_id),
                    "source_endpoint_backed": bool(endpoint_backed),
                    "source_masked_replacement": bool(masked),
                }
                self.source_only_candidates.append(row)
                eligible = self.rule == "source_departure_no_destination" or (
                    self.rule == "endpoint_source_no_destination" and endpoint_backed
                )
                if eligible:
                    self._emit_decoded(
                        lane_index=lane_index,
                        decoded=decoded,
                        emitted_at_ms=now_ms,
                    )
                    direction_index = live.DIRECTIONS.index("entry")
                    consumed = self._consumed_support_edge_count[direction_index]
                    consumed[int(source_edge_id)] = int(
                        consumed.get(int(source_edge_id), 0)
                    ) + 1
                    self.source_only_emitted += 1
        super()._record_support_decision(
            status=status,
            lane_index=lane_index,
            decoded=decoded,
            now_ms=now_ms,
            support_pair=support_pair,
        )


def _replay_one(
    example,
    logits: torch.Tensor,
    *,
    thresholds,
    prominence: float,
    rule: str | None,
):
    frames = training._calibration_frames(example)
    probabilities = torch.sigmoid(logits.detach().cpu()).tolist()
    settlement = SourceOnlyEntrySettlement(
        rule=rule,
        run_id=example.world_id,
        thresholds=thresholds,
        peak_prominence=prominence,
    )
    for index, (frame, scores) in enumerate(zip(frames, probabilities, strict=True)):
        if example.endpoint_edges:
            settlement._record_support_endpoint_lifecycle(example.endpoint_edges[index])
        settlement.settle_frame(frame, scores)
    if frames:
        settlement.flush(frames[-1].timestamp_ms + settlement.settle_ms)
    events = tuple(
        settled_events_from_snapshot(
            {"events": list(settlement._events)}, stream_id=example.world_id
        )
    )
    return events, settlement.source_only_candidates, settlement.source_only_emitted


def _score_split(
    examples: Sequence[Any],
    logits_rows: Sequence[torch.Tensor],
    *,
    thresholds,
    prominence: float,
    rule: str | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    events = []
    truth = []
    observable = set()
    family_by_stream: dict[str, str] = {}
    candidates: list[dict[str, Any]] = []
    emitted = 0
    for example, logits in zip(examples, logits_rows, strict=True):
        row_events, row_candidates, row_emitted = _replay_one(
            example,
            logits,
            thresholds=thresholds,
            prominence=prominence,
            rule=rule,
        )
        events.extend(row_events)
        for candidate in row_candidates:
            candidates.append(
                {
                    **candidate,
                    "world_id": str(example.world_id),
                    "family": str(example.family),
                }
            )
        emitted += int(row_emitted)
        truth.extend(example.truth_events)
        observable.update(example.observable_event_keys)
        family_by_stream[str(example.world_id)] = str(example.family)
    metrics = training._score_settled_events(
        events,
        truth_events=truth,
        observable_event_keys=observable,
        family_by_stream=family_by_stream,
        event_association_ms=training.DEFAULT_EVENT_ASSOCIATION_MS,
    )
    stats = {
        "source_only_candidates": len(candidates),
        "source_only_emitted": emitted,
        "endpoint_backed_candidates": sum(
            bool(row["source_endpoint_backed"]) for row in candidates
        ),
        "masked_replacement_candidates": sum(
            bool(row["source_masked_replacement"]) for row in candidates
        ),
        "candidate_families": dict(
            sorted(Counter(str(row["family"]) for row in candidates).items())
        ),
        "candidate_rows": candidates,
    }
    return metrics, stats


def _split_bundle(name: str, seed: int, config: Mapping[str, Any], source, device):
    broad, gap, decoy, _patterns, _arms = trial.population._build_split(
        name, seed, config
    )
    examples = [*broad, *gap, *decoy]
    logits = training._logits_for_examples(source, examples, device=device)
    return examples, logits


def _delta(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> dict[str, int]:
    return {
        "tp": int(candidate["confusion"]["tp"]) - int(base["confusion"]["tp"]),
        "fp": int(candidate["confusion"]["fp"]) - int(base["confusion"]["fp"]),
        "fn": int(candidate["confusion"]["fn"]) - int(base["confusion"]["fn"]),
        "duplicates": int(candidate["duplicates"]) - int(base["duplicates"]),
        "wrong_direction": int(candidate["wrong_direction"])
        - int(base["wrong_direction"]),
    }


def _gate(
    train_base: Mapping[str, Any],
    train_candidate: Mapping[str, Any],
    validation_base: Mapping[str, Any],
    validation_candidate: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> dict[str, Any]:
    train_delta = _delta(train_base, train_candidate)
    validation_delta = _delta(validation_base, validation_candidate)
    families = sorted(
        set(train_base["by_family"])
        | set(train_candidate["by_family"])
        | set(validation_base["by_family"])
        | set(validation_candidate["by_family"])
    )
    family_fp_ok = all(
        int(train_candidate["by_family"].get(family, {}).get("fp", 0))
        <= int(train_base["by_family"].get(family, {}).get("fp", 0))
        and int(validation_candidate["by_family"].get(family, {}).get("fp", 0))
        <= int(validation_base["by_family"].get(family, {}).get("fp", 0))
        for family in families
    )
    checks = {
        "train_tp_gain": train_delta["tp"] >= int(contract["train_tp_gain_min"]),
        "validation_tp_gain": validation_delta["tp"]
        >= int(contract["validation_tp_gain_min"]),
        "combined_tp_gain": train_delta["tp"] + validation_delta["tp"]
        >= int(contract["combined_tp_gain_min"]),
        "train_fp": train_delta["fp"] <= int(contract["fp_increase_max"]),
        "validation_fp": validation_delta["fp"] <= int(contract["fp_increase_max"]),
        "train_duplicates": train_delta["duplicates"]
        <= int(contract["duplicate_increase_max"]),
        "validation_duplicates": validation_delta["duplicates"]
        <= int(contract["duplicate_increase_max"]),
        "train_wrong_direction": train_delta["wrong_direction"]
        <= int(contract["wrong_direction_increase_max"]),
        "validation_wrong_direction": validation_delta["wrong_direction"]
        <= int(contract["wrong_direction_increase_max"]),
        "per_family_fp": family_fp_ok,
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "train_delta": train_delta,
        "validation_delta": validation_delta,
    }


def run() -> dict[str, Any]:
    frozen = _require_freeze()
    if RESULT.exists():
        raise RuntimeError("source-only entry result already exists")
    if not torch.cuda.is_available():
        raise RuntimeError("source-only entry probe requires CUDA")
    with exclusive_heavy_job(ROOT, action="source-only-entry-support-information-v1"):
        source, metadata, digest = trial._source_model()
        device = torch.device("cuda")
        source = source.to(device).eval()
        thresholds = tuple(
            tuple(float(value) for value in row) for row in metadata["thresholds"]
        )
        prominence = float(metadata["architecture"]["peak_prominence"])
        train_examples, train_logits = _split_bundle(
            "hidden-verifier-v2-train",
            int(PROTOCOL["train_seed"]),
            PROTOCOL["train_config"],
            source,
            device,
        )
        validation_examples, validation_logits = _split_bundle(
            "hidden-verifier-v2-validation",
            int(PROTOCOL["validation_seed"]),
            PROTOCOL["validation_config"],
            source,
            device,
        )
        train_base, train_base_stats = _score_split(
            train_examples,
            train_logits,
            thresholds=thresholds,
            prominence=prominence,
            rule=None,
        )
        validation_base, validation_base_stats = _score_split(
            validation_examples,
            validation_logits,
            thresholds=thresholds,
            prominence=prominence,
            rule=None,
        )
        results: dict[str, Any] = {}
        selected = None
        for rule in RULES:
            train_candidate, train_stats = _score_split(
                train_examples,
                train_logits,
                thresholds=thresholds,
                prominence=prominence,
                rule=rule,
            )
            validation_candidate, validation_stats = _score_split(
                validation_examples,
                validation_logits,
                thresholds=thresholds,
                prominence=prominence,
                rule=rule,
            )
            gate = _gate(
                train_base,
                train_candidate,
                validation_base,
                validation_candidate,
                frozen["acceptance"],
            )
            results[rule] = {
                "gate": gate,
                "train_candidate_stats": train_stats,
                "validation_candidate_stats": validation_stats,
                "train_candidate": train_candidate,
                "validation_candidate": validation_candidate,
            }
            if selected is None and gate["pass"]:
                selected = rule
        payload = {
            "schema_version": 1,
            "kind": "passage_source_only_entry_support_information_v1_result",
            "date": DATE,
            "decision": (
                "supports_fresh_source_only_entry_trial"
                if selected is not None
                else "close_source_only_entry_support_mechanism"
            ),
            "selected_rule": selected,
            "data_policy": frozen["data_policy"],
            "train_baseline": train_base,
            "validation_baseline": validation_base,
            "train_baseline_candidate_stats": train_base_stats,
            "validation_baseline_candidate_stats": validation_base_stats,
            "rules": results,
            "source_p065_sha256": digest,
            "production_action": "none_P065_retained",
            "next_action": (
                "Freeze fresh train/validation/independent-dev synthetic populations before implementing runtime fallback."
                if selected is not None
                else "Do not add source-only entry settlement; choose a different mechanism."
            ),
            "helper_sha256": _portable_sha256(Path(__file__)),
        }
        _write_json(RESULT, payload)
        return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    payload = freeze() if args.freeze else run()
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
