"""Frozen V2 passage-candidate transfer on synthetic crowded worlds.

V2 deliberately does not reuse the V1 camera-local PersonViT identity layer.
Raw production SFSORT IDs define local endpoint continuity.  PersonViT remains
pair-specific correspondence evidence, with a longer bounded source history.
The transition detector below implements the frozen one-second state-specific
endpoint envelopes from ``candidate_rawtrack_envelope_history_v2.json``.
"""

from __future__ import annotations

import argparse
from collections import deque
import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from smartcampus.passage.logic import HandoffZone, MotionEvidence, PassagePolicy, TrackObservation

from .candidate_transfer_eval import _direction_slice
from .crowded_harness import (
    _wilson_upper,
    _tracker_args,
    generate_crowded_detection_stream,
    generate_crowded_worlds,
    geometry_calibration,
    installed_research_cameras,
    passage_policy,
    run_crowded_world,
    score_crowded_results,
)
from .physical_harness import Scene, calibrated_observation_stress_v2


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _metrics(observation: TrackObservation) -> tuple[float, float, float]:
    width, height = observation.frame_size
    x1, y1, x2, y2 = observation.bbox
    center_x = (x1 + x2) * 0.5 / max(1.0, float(width))
    foot_y = y2 / max(1.0, float(height))
    box_height = max(0.0, float(y2 - y1)) / max(1.0, float(height))
    return center_x, foot_y, box_height


@dataclass(slots=True)
class _EnvelopeTrack:
    first: TrackObservation
    last: TrackObservation
    observations: int = 1
    start_window: list[TrackObservation] = field(default_factory=list)
    tail_window: deque[TrackObservation] = field(default_factory=deque)
    emerged: bool = False


class EndpointEnvelopeTransitionDetector:
    """Research-only causal raw-track endpoint detector for frozen V2."""

    def __init__(
        self,
        *,
        history_window_ms: float,
        missing_after_ms: float,
        minimum_observations: int,
        emerge_min_height: float,
        emerge_min_foot_y: float,
        inside_approach_min_height: float,
        inside_approach_min_foot_y: float,
        outside_approach_min_height: float,
        outside_approach_min_foot_y: float,
        outside_approach_min_center_x: float,
        fallback_zones: Mapping[str, HandoffZone] | None = None,
    ) -> None:
        self.history_window_ms = float(history_window_ms)
        self.missing_after_ms = float(missing_after_ms)
        self.minimum_observations = int(minimum_observations)
        self.emerge_min_height = float(emerge_min_height)
        self.emerge_min_foot_y = float(emerge_min_foot_y)
        self.inside_approach_min_height = float(inside_approach_min_height)
        self.inside_approach_min_foot_y = float(inside_approach_min_foot_y)
        self.outside_approach_min_height = float(outside_approach_min_height)
        self.outside_approach_min_foot_y = float(outside_approach_min_foot_y)
        self.outside_approach_min_center_x = float(outside_approach_min_center_x)
        self.fallback_zones = None if fallback_zones is None else dict(fallback_zones)
        self._tracks: dict[tuple[str, int], _EnvelopeTrack] = {}

    @staticmethod
    def _evidence(
        observation: TrackObservation,
        *,
        state: str,
        timestamp_ms: float,
        observations: int,
        max_height: float,
    ) -> MotionEvidence:
        confidence = min(
            0.98,
            0.72 + min(0.16, max_height * 0.16) + min(0.10, observations / 100.0),
        )
        return MotionEvidence(
            slot_id=observation.slot_id,
            camera_role=observation.camera_role,
            track_id=observation.track_id,
            timestamp_ms=float(timestamp_ms),
            state=state,  # type: ignore[arg-type]
            confidence=confidence,
            doorway_position=None,
            identity_label=observation.identity_label,
            identity_confident=observation.identity_confident,
        )

    def _emerge_candidate(self, local: _EnvelopeTrack) -> MotionEvidence | None:
        if local.emerged or local.observations < self.minimum_observations:
            return None
        metrics = [(_metrics(item), item) for item in local.start_window]
        qualifying = [
            (values, item)
            for values, item in metrics
            if values[2] >= self.emerge_min_height and values[1] >= self.emerge_min_foot_y
        ]
        geometry_qualifying: list[tuple[tuple[float, float, float], TrackObservation]] = []
        if self.fallback_zones is not None:
            geometry_qualifying = [
                (_metrics(item), item)
                for item in local.start_window
                if item.timestamp_ms - local.first.timestamp_ms <= self.missing_after_ms
                and self.fallback_zones[item.camera_role].contains(item)
            ]
        if qualifying:
            _values, representative = max(qualifying, key=lambda pair: pair[0][2])
            evidence_timestamp = local.first.timestamp_ms
        elif geometry_qualifying:
            _values, representative = geometry_qualifying[0]
            evidence_timestamp = representative.timestamp_ms
        else:
            return None
        local.emerged = True
        max_height = max(values[2] for values, _item in metrics)
        return self._evidence(
            representative,
            state="emerge_handoff",
            timestamp_ms=evidence_timestamp,
            observations=local.observations,
            max_height=max_height,
        )

    def _approach_candidate(self, local: _EnvelopeTrack) -> MotionEvidence | None:
        if local.observations < self.minimum_observations:
            return None
        metrics = [(_metrics(item), item) for item in local.tail_window]
        if not metrics:
            return None
        if local.last.camera_role == "inside":
            qualifying = [
                (values, item)
                for values, item in metrics
                if values[2] >= self.inside_approach_min_height
                and values[1] >= self.inside_approach_min_foot_y
            ]
        else:
            qualifying = [
                (values, item)
                for values, item in metrics
                if values[2] >= self.outside_approach_min_height
                and values[1] >= self.outside_approach_min_foot_y
                and values[0] >= self.outside_approach_min_center_x
            ]
        if qualifying:
            _values, representative = max(qualifying, key=lambda pair: pair[0][2])
        elif (
            self.fallback_zones is not None
            and self.fallback_zones[local.last.camera_role].contains(local.last)
        ):
            representative = local.last
        else:
            return None
        max_height = max(values[2] for values, _item in metrics)
        return self._evidence(
            representative,
            state="approach_handoff",
            timestamp_ms=local.last.timestamp_ms,
            observations=local.observations,
            max_height=max_height,
        )

    def observe(
        self,
        observations: Iterable[TrackObservation],
        *,
        timestamp_ms: float,
        observed_slots: Iterable[str] | None = None,
    ) -> tuple[MotionEvidence, ...]:
        prepared = list(observations)
        active = {(item.slot_id, item.track_id) for item in prepared}
        observed = None if observed_slots is None else set(observed_slots)
        emitted = self._finish_missing(active, timestamp_ms, observed_slots=observed)
        for observation in prepared:
            key = (observation.slot_id, observation.track_id)
            local = self._tracks.get(key)
            if local is None:
                local = _EnvelopeTrack(first=observation, last=observation)
                local.start_window.append(observation)
                local.tail_window.append(observation)
                self._tracks[key] = local
            else:
                local.last = observation
                local.observations += 1
                if observation.timestamp_ms - local.first.timestamp_ms <= self.history_window_ms:
                    local.start_window.append(observation)
                local.tail_window.append(observation)
                while (
                    local.tail_window
                    and observation.timestamp_ms - local.tail_window[0].timestamp_ms
                    > self.history_window_ms
                ):
                    local.tail_window.popleft()
            candidate = self._emerge_candidate(local)
            if candidate is not None:
                emitted.append(candidate)
        emitted.sort(key=lambda item: item.timestamp_ms)
        return tuple(emitted)

    def _finish_missing(
        self,
        active: set[tuple[str, int]],
        timestamp_ms: float,
        *,
        force: bool = False,
        observed_slots: set[str] | None = None,
    ) -> list[MotionEvidence]:
        emitted: list[MotionEvidence] = []
        for key, local in list(self._tracks.items()):
            if key in active:
                continue
            if not force and observed_slots is not None and key[0] not in observed_slots:
                continue
            if not force and timestamp_ms - local.last.timestamp_ms < self.missing_after_ms:
                continue
            self._tracks.pop(key, None)
            candidate = self._approach_candidate(local)
            if candidate is not None:
                emitted.append(candidate)
        return emitted

    def flush(self, timestamp_ms: float) -> tuple[MotionEvidence, ...]:
        emitted = self._finish_missing(set(), timestamp_ms, force=True)
        emitted.sort(key=lambda item: item.timestamp_ms)
        return tuple(emitted)


def _load_identity_slice(path: Path, *, start: int, stop_inclusive: int) -> tuple[np.ndarray, dict[str, Any]]:
    payload = np.load(path)
    embeddings = np.asarray(payload["embeddings"], dtype=np.float32)
    if (
        embeddings.ndim != 4
        or embeddings.shape[1] != 2
        or embeddings.shape[2] < 2
        or embeddings.shape[3] != 384
    ):
        raise RuntimeError(f"unexpected appearance cache shape {embeddings.shape}")
    selected = embeddings[start : stop_inclusive + 1]
    if len(selected) != stop_inclusive - start + 1:
        raise RuntimeError("appearance identity slice is incomplete")
    ids = None
    if "ids" in payload.files:
        ids = [str(value) for value in payload["ids"][start : stop_inclusive + 1]]
    elif "person_ids" in payload.files:
        ids = [int(value) for value in payload["person_ids"][start : stop_inclusive + 1]]
    return selected, {
        "path": str(path),
        "sha256": _sha256(path),
        "source_shape": list(embeddings.shape),
        "slice": [start, stop_inclusive],
        "selected_shape": list(selected.shape),
        "ids": ids,
    }


def _policy_from_candidate(base: PassagePolicy, candidate: Mapping[str, Any]) -> PassagePolicy:
    pairing = candidate["passage_pairing"]
    return dataclasses.replace(
        base,
        minimum_transition_ms=float(pairing["minimum_transition_ms"]),
        maximum_transition_ms=float(pairing["maximum_transition_ms"]),
        maximum_lateral_delta=float(pairing["maximum_lateral_delta"]),
        minimum_confidence=float(pairing["minimum_confidence"]),
        pending_ttl_ms=float(pairing["pending_ttl_ms"]),
    )


def _transition_from_candidate(
    candidate: Mapping[str, Any],
    *,
    fallback_zones: Mapping[str, HandoffZone] | None = None,
) -> EndpointEnvelopeTransitionDetector:
    endpoint = candidate["endpoint_detector"]
    emerge = endpoint["emerge_any_role"]
    inside = endpoint["inside_approach"]
    outside = endpoint["outside_approach"]
    return EndpointEnvelopeTransitionDetector(
        history_window_ms=float(endpoint["history_window_ms"]),
        missing_after_ms=float(endpoint["missing_after_ms"]),
        minimum_observations=int(endpoint["minimum_observations"]),
        emerge_min_height=float(emerge["minimum_max_box_height"]),
        emerge_min_foot_y=float(emerge["minimum_max_foot_y"]),
        inside_approach_min_height=float(inside["minimum_max_box_height"]),
        inside_approach_min_foot_y=float(inside["minimum_max_foot_y"]),
        outside_approach_min_height=float(outside["minimum_max_box_height"]),
        outside_approach_min_foot_y=float(outside["minimum_max_foot_y"]),
        outside_approach_min_center_x=float(outside["minimum_max_center_x"]),
        fallback_zones=fallback_zones,
    )


def evaluate(
    *,
    candidate_path: Path,
    transfer_plan_path: Path,
    config_path: Path,
    tracker_path: Path,
) -> dict[str, Any]:
    candidate = json.loads(candidate_path.read_text(encoding="utf-8-sig"))
    plan = json.loads(transfer_plan_path.read_text(encoding="utf-8-sig"))
    if not candidate.get("do_not_tune_on_transfer"):
        raise RuntimeError("candidate is not frozen for transfer")
    if str(plan["candidate"]["candidate_id"]) != str(candidate["candidate_id"]):
        raise RuntimeError("transfer plan candidate mismatch")

    appearance_plan = plan["appearance_cache"]
    start, stop = [int(value) for value in appearance_plan["identity_indices"]]
    embeddings, appearance_provenance = _load_identity_slice(
        Path(appearance_plan["path"]), start=start, stop_inclusive=stop
    )
    crowded_plan = plan["crowded"]
    count = int(crowded_plan["count"])
    if len(embeddings) < count * 2:
        raise RuntimeError(f"{count} crowded worlds require {count * 2} identities")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    cameras = installed_research_cameras()
    scene = Scene()
    calibration = geometry_calibration(cameras, scene)
    policy = _policy_from_candidate(passage_policy(config), candidate)
    tracker_args = _tracker_args(tracker_path)
    split = str(crowded_plan["split"])
    worlds = generate_crowded_worlds(count, split=split)
    stress = calibrated_observation_stress_v2()
    pairing = candidate["passage_pairing"]
    appearance = candidate["appearance_gallery"]

    results: list[dict[str, Any]] = []
    stream_manifest: list[dict[str, Any]] = []
    for world_index, world in enumerate(worlds):
        bank = {
            actor.actor_id: {
                "outside": embeddings[world_index * 2 + actor_index, 0],
                "inside": embeddings[world_index * 2 + actor_index, 1],
            }
            for actor_index, actor in enumerate(world.actors)
        }
        stream = generate_crowded_detection_stream(
            world,
            cameras=cameras,
            scene=scene,
            stress_profile=stress,
        )
        stream_manifest.append(
            {
                "world_id": world.world_id,
                "digest_sha256": stream["digest_sha256"],
                "max_simultaneous_detections": stream["max_simultaneous_detections"],
                "occlusion_drops": stream["occlusion_drops"],
                "stress": stream.get("stress"),
            }
        )
        results.append(
            run_crowded_world(
                world,
                cameras=cameras,
                zones=calibration.zones,
                doorway_lines=None,
                policy=policy,
                tracker_args=tracker_args,
                detection_stream=stream,
                synthetic_appearance_bank=bank,
                stabilize_local_appearance=False,
                transition_detector=_transition_from_candidate(candidate),
                passage_appearance_match_threshold=float(pairing["personvit_match_threshold"]),
                passage_appearance_top_k=int(pairing["personvit_top_k"]),
                passage_appearance_weight=float(pairing["appearance_weight"]),
                # Synthetic worlds are shorter than the frozen 10-second source
                # history.  A large size cap therefore implements the same
                # bounded-history semantics without evicting in-world samples.
                passage_appearance_gallery_size=1000,
                passage_appearance_novelty_similarity=float(appearance["novelty_similarity"]),
                passage_decision_delay_ms=float(pairing["decision_delay_ms"]),
                passage_reject_active_source=bool(pairing["reject_active_source"]),
            )
        )

    score = score_crowded_results(results)
    predictions = score["matched_events"] + score["false_events"]
    false_upper = None if predictions == 0 else _wilson_upper(score["false_events"], predictions)
    compact_score = {
        key: value
        for key, value in score.items()
        if key != "world_scores"
    }
    compact_score["false_event_wilson_upper95"] = false_upper
    checks = {
        "recall": compact_score["recall"] >= float(crowded_plan["required_recall"]),
        "precision": compact_score["precision"] >= float(crowded_plan["required_precision"]),
        "wrong_actor_pairs": compact_score["wrong_actor_pair_events"]
        == int(crowded_plan["required_wrong_actor_pairs"]),
        "false_event_wilson_upper95": false_upper is not None
        and false_upper <= float(crowded_plan["required_false_event_wilson_upper95"]),
    }
    return {
        "schema_version": 1,
        "purpose": "frozen V2 synthetic crowded transfer; no candidate tuning permitted",
        "candidate": {
            "path": str(candidate_path),
            "sha256": _sha256(candidate_path),
            "candidate_id": candidate["candidate_id"],
            "parameters": candidate,
        },
        "transfer_plan": {
            "path": str(transfer_plan_path),
            "sha256": _sha256(transfer_plan_path),
        },
        "appearance_cache": appearance_provenance,
        "split": {"name": split, "count": count, "base_seed": 20260906},
        "observation_stress": "calibrated_v2",
        "score": compact_score,
        "by_direction": {
            "entry": _direction_slice(score, "entry"),
            "exit": _direction_slice(score, "exit"),
        },
        "acceptance_checks": checks,
        "pass": all(checks.values()),
        "streams": stream_manifest,
        "world_scores": score["world_scores"],
        "fidelity_limits": [
            "This is a synthetic checkpoint after V2 was designed from Sep-4 real development data.",
            "iLIDS PersonViT embeddings are measured appearance transfer data, not installed-camera certification.",
            "The calibrated observation profile approximates limited real detector/tracker traces.",
            "Synthetic worlds are shorter than the ten-second source appearance-history bound.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--candidate",
        type=Path,
        default=Path("output/experiments/passage_research/candidate_rawtrack_envelope_history_v2.json"),
    )
    parser.add_argument(
        "--plan",
        type=Path,
        default=Path("output/experiments/passage_research/candidate_v2_synthetic_transfer_plan.json"),
    )
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument(
        "--tracker",
        type=Path,
        default=Path("pipeline/src/smartcampus/person/sfsort.yaml"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/experiments/passage_research/candidate_v2_crowded_transfer_96.json"),
    )
    args = parser.parse_args()
    report = evaluate(
        candidate_path=args.candidate,
        transfer_plan_path=args.plan,
        config_path=args.config,
        tracker_path=args.tracker,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "score": report["score"],
                "by_direction": report["by_direction"],
                "acceptance_checks": report["acceptance_checks"],
                "pass": report["pass"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
