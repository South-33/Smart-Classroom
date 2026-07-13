from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import random
import sys
import time


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from smartcampus.entry_reconciler import (  # noqa: E402
    CONFIRMED,
    EXPIRED,
    REJECTED,
    DoorEntryReconciler,
    EntryHypothesis,
    PresenceObservation,
    ReconcilerConfig,
)


@dataclass(slots=True)
class Scenario:
    scenario_id: str
    kind: str
    truth_entry: bool
    confirmable_truth: bool
    hypothesis: EntryHypothesis
    observations: list[PresenceObservation]
    expire_at_ms: float | None = None


@dataclass(slots=True)
class Action:
    timestamp_ms: float
    kind: str
    scenario: Scenario
    payload: object | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark pending doorway entry reconciliation policy.")
    parser.add_argument("--count", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=113)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "output" / "entry_reconciler_benchmark" / "report.json")
    parser.add_argument("--identity-count", type=int, default=5_000)
    parser.add_argument("--door-count", type=int, default=24)
    parser.add_argument("--timeline-hours", type=float, default=12.0)
    parser.add_argument("--hard-fraction", type=float, default=0.35)
    parser.add_argument("--confirmation-window-minutes", type=float, default=120.0)
    parser.add_argument("--inside-confirm-window-minutes", type=float, default=1.0)
    parser.add_argument("--medium-inside-confirm-window-seconds", type=float, default=45.0)
    parser.add_argument("--inside-presence-stale-seconds", type=float, default=60.0)
    parser.add_argument("--settlement-window-minutes", type=float, default=10.0)
    parser.add_argument("--min-confirmable-confidence", type=float, default=0.45)
    parser.add_argument("--strong-pending-confidence", type=float, default=0.80)
    parser.add_argument("--match-recency-weight", type=float, default=0.88)
    parser.add_argument("--anonymous-confirm-window-seconds", type=float, default=30.0)
    parser.add_argument("--anonymous-min-confidence", type=float, default=0.45)
    parser.add_argument("--anonymous-match-penalty", type=float, default=0.04)
    parser.add_argument("--disable-anonymous-handoff", action="store_true")
    parser.add_argument("--allow-direct-confirmation", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ReconcilerConfig(
        confirmation_window_ms=args.confirmation_window_minutes * 60_000.0,
        inside_confirm_window_ms=args.inside_confirm_window_minutes * 60_000.0,
        medium_inside_confirm_window_ms=args.medium_inside_confirm_window_seconds * 1000.0,
        inside_presence_stale_ms=args.inside_presence_stale_seconds * 1000.0,
        provisional_settlement_ms=args.settlement_window_minutes * 60_000.0,
        min_confirmable_pending_confidence=args.min_confirmable_confidence,
        strong_pending_confidence=args.strong_pending_confidence,
        match_recency_weight=args.match_recency_weight,
        allow_anonymous_handoff=not bool(args.disable_anonymous_handoff),
        anonymous_confirm_window_ms=args.anonymous_confirm_window_seconds * 1000.0,
        anonymous_min_confidence=args.anonymous_min_confidence,
        anonymous_match_penalty=args.anonymous_match_penalty,
        allow_direct_confirmation=bool(args.allow_direct_confirmation),
    )
    report = run_benchmark(
        count=args.count,
        seed=args.seed,
        config=config,
        identity_count=args.identity_count,
        door_count=args.door_count,
        timeline_hours=args.timeline_hours,
        hard_fraction=args.hard_fraction,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        "benchmarked "
        f"{report['scenario_count']} scenarios | precision={report['confirmed_entry_precision']} "
        f"confirmable_recall={report['confirmable_entry_recall']} "
        f"unknown_rate={report['unknown_rate']} report={args.output}"
    )


def run_benchmark(
    *,
    count: int,
    seed: int,
    config: ReconcilerConfig | None = None,
    identity_count: int = 5_000,
    door_count: int = 24,
    timeline_hours: float = 12.0,
    hard_fraction: float = 0.35,
) -> dict:
    started = time.perf_counter()
    rng = random.Random(seed)
    config = config or ReconcilerConfig()
    reconciler = DoorEntryReconciler(config)
    scenarios = [
        _generate_scenario(
            rng,
            index,
            identity_count=max(2, identity_count),
            door_count=max(1, door_count),
            timeline_hours=max(0.25, timeline_hours),
            hard_fraction=max(0.0, min(1.0, hard_fraction)),
        )
        for index in range(count)
    ]
    event_truth: dict[str, bool] = {}
    scenario_by_event: dict[str, str] = {}
    kind_by_event: dict[str, str] = {}
    for action in _scenario_actions(scenarios):
        if action.kind == "hypothesis":
            event = reconciler.add_entry_hypothesis(action.payload)  # type: ignore[arg-type]
            if event is None:
                continue
            if event.event_id in event_truth:
                event_truth[event.event_id] = event_truth[event.event_id] or action.scenario.truth_entry
            else:
                event_truth[event.event_id] = action.scenario.truth_entry
                scenario_by_event[event.event_id] = action.scenario.scenario_id
                kind_by_event[event.event_id] = action.scenario.kind
        elif action.kind == "observation":
            reconciler.observe_presence(action.payload)  # type: ignore[arg-type]
        elif action.kind == "expire":
            reconciler.expire_stale(action.timestamp_ms)
    last_action_ms = max((action.timestamp_ms for action in _scenario_actions(scenarios)), default=0.0)
    reconciler.expire_stale(last_action_ms + config.confirmation_window_ms + config.provisional_settlement_ms + 1.0)

    status_counts = Counter(event.status for event in reconciler.events.values())
    confirmed = [event for event in reconciler.events.values() if event.status == CONFIRMED]
    rejected = [event for event in reconciler.events.values() if event.status == REJECTED]
    confirmed_true = sum(1 for event in confirmed if event_truth.get(event.event_id) is True)
    confirmed_false = sum(1 for event in confirmed if event_truth.get(event.event_id) is False)
    rejected_true = sum(1 for event in rejected if event_truth.get(event.event_id) is True)
    rejected_false = sum(1 for event in rejected if event_truth.get(event.event_id) is False)
    confirmable_truth_count = sum(1 for scenario in scenarios if scenario.confirmable_truth)
    eligible_confirmable_truth_count = sum(
        1
        for scenario in scenarios
        if scenario.confirmable_truth and scenario.hypothesis.confidence >= config.min_confirmable_pending_confidence
    )
    true_entry_count = sum(1 for scenario in scenarios if scenario.truth_entry)
    unknown_count = sum(1 for event in reconciler.events.values() if event.status not in {CONFIRMED, REJECTED})
    false_confirm_kinds = Counter(kind_by_event[event.event_id] for event in confirmed if event_truth.get(event.event_id) is False)
    elapsed = time.perf_counter() - started
    return {
        "scenario_count": count,
        "seed": seed,
        "identity_count": identity_count,
        "door_count": door_count,
        "timeline_hours": timeline_hours,
        "hard_fraction": hard_fraction,
        "config": {
            "confirmation_window_ms": config.confirmation_window_ms,
            "inside_confirm_window_ms": config.inside_confirm_window_ms,
            "medium_inside_confirm_window_ms": config.medium_inside_confirm_window_ms,
            "inside_presence_stale_ms": config.inside_presence_stale_ms,
            "provisional_settlement_ms": config.provisional_settlement_ms,
            "min_confirmable_pending_confidence": config.min_confirmable_pending_confidence,
            "strong_pending_confidence": config.strong_pending_confidence,
            "match_recency_weight": config.match_recency_weight,
            "allow_anonymous_handoff": config.allow_anonymous_handoff,
            "anonymous_confirm_window_ms": config.anonymous_confirm_window_ms,
            "anonymous_min_confidence": config.anonymous_min_confidence,
            "anonymous_match_penalty": config.anonymous_match_penalty,
            "allow_direct_confirmation": config.allow_direct_confirmation,
        },
        "elapsed_seconds": round(elapsed, 4),
        "scenarios_per_second": round(count / max(elapsed, 1e-9), 2),
        "confirmed_entry_precision": _ratio(confirmed_true, confirmed_true + confirmed_false),
        "confirmed_true": confirmed_true,
        "confirmed_false": confirmed_false,
        "rejected_true": rejected_true,
        "rejected_false": rejected_false,
        "decided_classification_accuracy": _ratio(confirmed_true + rejected_false, len(confirmed) + len(rejected)),
        "decided_coverage": _ratio(len(confirmed) + len(rejected), len(reconciler.events)),
        "confirmable_entry_recall": _ratio(confirmed_true, confirmable_truth_count),
        "eligible_confirmable_entry_recall": _ratio(confirmed_true, eligible_confirmable_truth_count),
        "eligible_confirmable_truth_count": eligible_confirmable_truth_count,
        "overall_entry_recall": _ratio(confirmed_true, true_entry_count),
        "unknown_rate": _ratio(unknown_count, len(reconciler.events)),
        "status_counts": dict(sorted(status_counts.items())),
        "scenario_kind_counts": dict(sorted(Counter(scenario.kind for scenario in scenarios).items())),
        "false_confirm_kinds": dict(sorted(false_confirm_kinds.items())),
        "sample_false_confirmed_event_ids": [
            {"event_id": event.event_id, "scenario_id": scenario_by_event[event.event_id], "kind": kind_by_event[event.event_id]}
            for event in confirmed
            if event_truth.get(event.event_id) is False
        ][:10],
    }


def _generate_scenario(
    rng: random.Random,
    index: int,
    *,
    identity_count: int,
    door_count: int,
    timeline_hours: float,
    hard_fraction: float,
) -> Scenario:
    if rng.random() < hard_fraction:
        return _generate_hard_scenario(
            rng,
            index,
            identity_count=identity_count,
            door_count=door_count,
            timeline_hours=timeline_hours,
        )
    kind_roll = rng.random()
    identity_number = rng.randrange(1, identity_count + 1)
    identity = f"student:{identity_number:04d}"
    label = identity.split(":", 1)[1]
    room_id = f"room-{rng.randrange(1, door_count + 1):03d}"
    created_at_ms = rng.uniform(0.0, timeline_hours * 60 * 60 * 1000.0)
    scenario_id = f"scenario-{index:06d}"
    base = {
        "camera_id": f"{room_id}:outside_cam",
        "track_id": index + 1,
        "timestamp_ms": created_at_ms,
        "frame_index": index * 10,
        "identity_key": identity,
        "label": label,
    }
    if kind_roll < 0.38:
        confidence = rng.uniform(0.46, 0.82)
        hypothesis = EntryHypothesis(**base, confidence=confidence, evidence="entry-like partial doorway track")
        observation = _inside_observation(identity, label, created_at_ms + rng.uniform(1_500.0, 45_000.0), index, room_id=room_id)
        return Scenario(scenario_id, "true_pending_confirmed_inside", True, True, hypothesis, [observation])
    if kind_roll < 0.53:
        confidence = rng.uniform(0.82, 0.99)
        hypothesis = EntryHypothesis(**base, confidence=confidence, evidence="strong doorway entry evidence")
        observation = _inside_observation(identity, label, created_at_ms + rng.uniform(1_000.0, 20_000.0), index, room_id=room_id)
        return Scenario(scenario_id, "true_strong_then_inside", True, True, hypothesis, [observation])
    if kind_roll < 0.65:
        guest_base = dict(base)
        guest_base["identity_key"] = None
        guest_base["label"] = "Guest"
        hypothesis = EntryHypothesis(**guest_base, confidence=rng.uniform(0.46, 0.75), evidence="unidentified partial entry")
        observation = _inside_observation(identity, label, created_at_ms + rng.uniform(5_000.0, 45_000.0), index, room_id=room_id)
        return Scenario(scenario_id, "true_unidentified_abstain", True, False, hypothesis, [observation], created_at_ms + 130 * 60_000.0)
    if kind_roll < 0.78:
        hypothesis = EntryHypothesis(**base, confidence=rng.uniform(0.25, 0.44), evidence="weak near-camera walk-by")
        observation = _inside_observation(
            identity,
            label,
            created_at_ms + rng.uniform(20_000.0, 80 * 60_000.0),
            index,
            room_id=room_id,
            doorway_arrival=False,
        )
        return Scenario(scenario_id, "false_weak_same_identity_later_inside", False, False, hypothesis, [observation])
    if kind_roll < 0.88:
        hypothesis = EntryHypothesis(**base, confidence=rng.uniform(0.46, 0.76), evidence="wrong identity later inside")
        other_identity = _other_identity(identity_number, identity_count, rng)
        observation = _inside_observation(
            other_identity,
            other_identity.split(":", 1)[1],
            created_at_ms + rng.uniform(20_000.0, 80 * 60_000.0),
            index,
            room_id=room_id,
            doorway_arrival=False,
        )
        return Scenario(scenario_id, "false_different_identity_inside", False, False, hypothesis, [observation])
    if kind_roll < 0.96:
        hypothesis = EntryHypothesis(**base, confidence=rng.uniform(0.46, 0.76), evidence="outside side return after no-entry")
        observation = PresenceObservation(
            camera_id=f"{room_id}:outside_cam",
            camera_role="outside_cam",
            timestamp_ms=created_at_ms + rng.uniform(2_000.0, 8 * 60_000.0),
            frame_index=(index * 10) + 4,
            confidence=rng.uniform(0.80, 0.98),
            identity_key=identity,
            label=label,
            track_id=index + 20_000,
            evidence="same identity still outside shortly after pending doorway hypothesis",
        )
        return Scenario(scenario_id, "false_rejected_by_outside", False, False, hypothesis, [observation])
    hypothesis = EntryHypothesis(**base, confidence=rng.uniform(0.46, 0.78), evidence="true pending but no later inside evidence")
    return Scenario(scenario_id, "true_expired_no_inside_observation", True, False, hypothesis, [], created_at_ms + 130 * 60_000.0)


def _generate_hard_scenario(
    rng: random.Random,
    index: int,
    *,
    identity_count: int,
    door_count: int,
    timeline_hours: float,
) -> Scenario:
    identity_number = rng.randrange(1, identity_count + 1)
    identity = f"student:{identity_number:04d}"
    label = identity.split(":", 1)[1]
    room_id = f"room-{rng.randrange(1, door_count + 1):03d}"
    created_at_ms = rng.uniform(0.0, timeline_hours * 60 * 60 * 1000.0)
    scenario_id = f"scenario-{index:06d}"
    base = {
        "camera_id": f"{room_id}:outside_cam",
        "track_id": index + 1,
        "timestamp_ms": created_at_ms,
        "frame_index": index * 10,
        "identity_key": identity,
        "label": label,
    }
    kind_roll = rng.random()

    if kind_roll < 0.24:
        hypothesis = EntryHypothesis(**base, confidence=rng.uniform(0.45, 0.82), evidence="crowded same-identity duplicate doorway episode")
        duplicate = PresenceObservation(
            camera_id=f"{room_id}:outside_cam",
            camera_role="outside_cam",
            timestamp_ms=created_at_ms + rng.uniform(8_000.0, 45_000.0),
            frame_index=(index * 10) + 3,
            confidence=0.30,
            identity_key=identity,
            label=label,
            track_id=index + 30_000,
            evidence="synthetic duplicate marker; add_entry_hypothesis carries the duplicate in a later action",
        )
        inside = _inside_observation(identity, label, created_at_ms + rng.uniform(15_000.0, 50_000.0), index, room_id=room_id)
        # The extra outside observation is intentionally low confidence so it does not reject;
        # this hard case stresses nearby same-identity episode merging through random overlap.
        return Scenario(scenario_id, "hard_duplicate_same_identity_entry", True, True, hypothesis, [inside])

    if kind_roll < 0.46:
        guest_base = dict(base)
        guest_base["identity_key"] = None
        guest_base["label"] = "Guest"
        hypothesis = EntryHypothesis(**guest_base, confidence=rng.uniform(0.45, 0.78), evidence="anonymous doorway body with inside identity handoff")
        inside = _inside_observation(identity, label, created_at_ms + rng.uniform(2_000.0, 25_000.0), index, room_id=room_id)
        return Scenario(scenario_id, "hard_anonymous_handoff_entry", True, True, hypothesis, [inside])

    if kind_roll < 0.62:
        hypothesis = EntryHypothesis(**base, confidence=rng.uniform(0.45, 0.78), evidence="same identity already inside before outside false approach")
        previous_inside = _inside_observation(
            identity,
            label,
            created_at_ms - rng.uniform(5_000.0, 45_000.0),
            index,
            room_id=room_id,
        )
        later_inside = _inside_observation(
            identity,
            label,
            created_at_ms + rng.uniform(5_000.0, 35_000.0),
            index,
            room_id=room_id,
        )
        return Scenario(scenario_id, "hard_already_inside_false", False, False, hypothesis, [previous_inside, later_inside])

    if kind_roll < 0.78:
        other_identity = _other_identity(identity_number, identity_count, rng)
        other_label = other_identity.split(":", 1)[1]
        hypothesis = EntryHypothesis(**base, confidence=rng.uniform(0.45, 0.78), evidence="wrong identified body near another doorway arrival")
        inside = _inside_observation(
            other_identity,
            other_label,
            created_at_ms + rng.uniform(2_000.0, 30_000.0),
            index,
            room_id=room_id,
            doorway_arrival=True,
        )
        return Scenario(scenario_id, "hard_wrong_identity_near_arrival", False, False, hypothesis, [inside])

    if kind_roll < 0.90:
        hypothesis = EntryHypothesis(**base, confidence=rng.uniform(0.45, 0.78), evidence="provisional entry contradicted by outside return")
        inside = _inside_observation(identity, label, created_at_ms + rng.uniform(2_000.0, 20_000.0), index, room_id=room_id)
        outside = PresenceObservation(
            camera_id=f"{room_id}:outside_cam",
            camera_role="outside_cam",
            timestamp_ms=inside.timestamp_ms + rng.uniform(2_000.0, 25_000.0),
            frame_index=(index * 10) + 9,
            confidence=rng.uniform(0.80, 0.98),
            identity_key=identity,
            label=label,
            track_id=index + 20_000,
            evidence="same identity returned to outside during provisional window",
        )
        return Scenario(scenario_id, "hard_contradicted_provisional_false", False, False, hypothesis, [inside, outside])

    hypothesis = EntryHypothesis(**base, confidence=rng.uniform(0.45, 0.78), evidence="same identity enters another room nearby")
    other_room = f"room-{((int(room_id.rsplit('-', 1)[1]) % door_count) + 1):03d}"
    inside = _inside_observation(
        identity,
        label,
        created_at_ms + rng.uniform(2_000.0, 30_000.0),
        index,
        room_id=other_room,
    )
    return Scenario(scenario_id, "hard_cross_room_false", False, False, hypothesis, [inside])


def _inside_observation(
    identity: str,
    label: str,
    timestamp_ms: float,
    index: int,
    *,
    room_id: str,
    doorway_arrival: bool = True,
) -> PresenceObservation:
    return PresenceObservation(
        camera_id=f"{room_id}:inside_cam",
        camera_role="inside_cam",
        timestamp_ms=timestamp_ms,
        frame_index=(index * 10) + 6,
        confidence=0.92,
        identity_key=identity,
        label=label,
        track_id=index + 10_000,
        evidence="inside camera accepted same identity",
        doorway_arrival=doorway_arrival,
    )


def _other_identity(identity_number: int, identity_count: int, rng: random.Random) -> str:
    if identity_count <= 1:
        return f"student:{identity_number:04d}"
    other = rng.randrange(1, identity_count)
    if other >= identity_number:
        other += 1
    return f"student:{other:04d}"


def _scenario_actions(scenarios: list[Scenario]) -> list[Action]:
    actions: list[Action] = []
    for scenario in scenarios:
        actions.append(Action(scenario.hypothesis.timestamp_ms, "hypothesis", scenario, scenario.hypothesis))
        for observation in scenario.observations:
            actions.append(Action(observation.timestamp_ms, "observation", scenario, observation))
        if scenario.expire_at_ms is not None:
            actions.append(Action(scenario.expire_at_ms, "expire", scenario))
    action_order = {"hypothesis": 0, "observation": 1, "expire": 2}
    return sorted(actions, key=lambda action: (action.timestamp_ms, action_order[action.kind]))


def _ratio(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return round(float(numerator) / float(denominator), 6)


if __name__ == "__main__":
    main()
