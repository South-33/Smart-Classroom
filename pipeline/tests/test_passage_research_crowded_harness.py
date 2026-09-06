from __future__ import annotations

import numpy as np

from pipeline.validation.experiments.passage_research.crowded_harness import (
    _AppearancePassageReconciler,
    _AppearanceTrackletStabilizer,
    _CrossCameraAppearanceResolver,
    _DelayedDisappearanceTransitionDetector,
    _release_delayed_emergence_evidence,
    _assign_track_actors,
    generate_crowded_detection_stream,
    generate_crowded_worlds,
    truth_for_crowded_world,
)
from pipeline.validation.experiments.passage_research.physical_harness import (
    Scene,
    installed_research_cameras,
    modest_observation_stress,
)
from smartcampus.passage.logic import (
    HandoffTransitionDetector,
    HandoffZone,
    MotionEvidence,
    PassagePolicy,
    TrackObservation,
)


def test_crowded_world_patterns_have_expected_physical_truth_counts() -> None:
    worlds = generate_crowded_worlds(6, split="crowd_test")

    assert [world.pattern for world in worlds] == [
        "opposite_close",
        "double_entry_close",
        "entry_hall_passby",
        "exit_inside_passby",
        "dual_passby_negative",
        "entry_retreat_close",
    ]
    assert [len(truth_for_crowded_world(world)) for world in worlds] == [2, 2, 1, 1, 0, 1]


def test_crowded_detection_stream_is_deterministic_and_contains_overlap_pressure() -> None:
    world = generate_crowded_worlds(6, split="crowd_stream_test")[5]
    cameras = installed_research_cameras()
    scene = Scene()

    first = generate_crowded_detection_stream(world, cameras=cameras, scene=scene)
    second = generate_crowded_detection_stream(world, cameras=cameras, scene=scene)

    assert first["digest_sha256"] == second["digest_sha256"]
    assert max(first["max_simultaneous_detections"].values()) >= 2
    assert sum(first["occlusion_drops"].values()) > 0


def test_crowded_detection_stress_is_deterministic_and_changes_observations() -> None:
    world = generate_crowded_worlds(6, split="crowd_stress_test")[5]
    cameras = installed_research_cameras()
    scene = Scene()
    profile = modest_observation_stress()

    ideal = generate_crowded_detection_stream(world, cameras=cameras, scene=scene)
    first = generate_crowded_detection_stream(
        world, cameras=cameras, scene=scene, stress_profile=profile
    )
    second = generate_crowded_detection_stream(
        world, cameras=cameras, scene=scene, stress_profile=profile
    )

    assert first["digest_sha256"] == second["digest_sha256"]
    assert first["digest_sha256"] != ideal["digest_sha256"]
    assert sum(first["stress_drops"].values()) > 0


def test_actor_assignment_updates_only_on_clear_reciprocal_match() -> None:
    tracked = np.asarray(
        [
            [10.0, 10.0, 50.0, 90.0, 3.0],
            [110.0, 10.0, 150.0, 90.0, 4.0],
        ],
        dtype=np.float32,
    )
    detections = np.asarray(
        [
            [11.0, 10.0, 51.0, 90.0, 0.9, 0.0],
            [109.0, 10.0, 149.0, 90.0, 0.9, 0.0],
        ],
        dtype=np.float32,
    )

    assigned = _assign_track_actors(
        tracked,
        detections,
        ["actor-a", "actor-b"],
        {},
    )

    assert assigned == {3: "actor-a", 4: "actor-b"}


def test_actor_assignment_preserves_previous_identity_when_current_overlap_is_ambiguous() -> None:
    tracked = np.asarray([[40.0, 10.0, 100.0, 90.0, 7.0]], dtype=np.float32)
    detections = np.asarray(
        [
            [35.0, 10.0, 95.0, 90.0, 0.9, 0.0],
            [45.0, 10.0, 105.0, 90.0, 0.9, 0.0],
        ],
        dtype=np.float32,
    )

    assigned = _assign_track_actors(
        tracked,
        detections,
        ["actor-a", "actor-b"],
        {7: "actor-a"},
    )

    assert assigned == {7: "actor-a"}


def test_appearance_tracklet_stabilizer_stitches_similar_new_raw_id_and_forks_mismatch() -> None:
    stabilizer = _AppearanceTrackletStabilizer(
        match_threshold=0.8,
        continuation_threshold=0.7,
        minimum_margin=0.05,
        stitch_window_ms=500.0,
        raw_trust_gap_ms=80.0,
        id_base=100,
    )
    person_a = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
    near_a = np.asarray([0.98, 0.1, 0.0], dtype=np.float32)
    person_b = np.asarray([0.0, 1.0, 0.0], dtype=np.float32)

    first = stabilizer.assign(raw_track_id=1, embedding=person_a, timestamp_ms=0.0, occupied=set())
    stitched = stabilizer.assign(raw_track_id=2, embedding=near_a, timestamp_ms=120.0, occupied=set())
    forked = stabilizer.assign(raw_track_id=2, embedding=person_b, timestamp_ms=153.0, occupied=set())

    assert first == stitched
    assert forked != stitched


def test_cross_camera_appearance_resolver_links_only_clear_opposite_camera_match() -> None:
    resolver = _CrossCameraAppearanceResolver(
        match_threshold=0.8,
        minimum_margin=0.05,
        window_ms=1000.0,
    )
    person_a = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
    near_a = np.asarray([0.98, 0.1, 0.0], dtype=np.float32)
    person_b = np.asarray([0.0, 1.0, 0.0], dtype=np.float32)

    inside_label = resolver.assign(
        role="inside", local_identity=10, embedding=person_a, timestamp_ms=0.0
    )
    outside_match = resolver.assign(
        role="outside", local_identity=20, embedding=near_a, timestamp_ms=100.0
    )
    outside_other = resolver.assign(
        role="outside", local_identity=21, embedding=person_b, timestamp_ms=150.0
    )

    assert outside_match == inside_label
    assert outside_other != inside_label


def test_cross_camera_appearance_resolver_requires_margin_between_candidates() -> None:
    resolver = _CrossCameraAppearanceResolver(
        match_threshold=0.7,
        minimum_margin=0.1,
        window_ms=1000.0,
    )
    resolver.assign(
        role="inside",
        local_identity=10,
        embedding=np.asarray([1.0, 0.0], dtype=np.float32),
        timestamp_ms=0.0,
    )
    resolver.assign(
        role="inside",
        local_identity=11,
        embedding=np.asarray([0.98, 0.2], dtype=np.float32),
        timestamp_ms=0.0,
    )
    outside_label = resolver.assign(
        role="outside",
        local_identity=20,
        embedding=np.asarray([0.99, 0.1], dtype=np.float32),
        timestamp_ms=100.0,
    )

    assert outside_label not in {
        resolver.states[("inside", 10)].label,
        resolver.states[("inside", 11)].label,
    }


def test_cross_camera_appearance_resolver_does_not_reuse_linked_pair_as_bridge() -> None:
    resolver = _CrossCameraAppearanceResolver(
        match_threshold=0.8,
        minimum_margin=0.0,
        window_ms=1000.0,
    )
    inside_a = resolver.assign(
        role="inside",
        local_identity=10,
        embedding=np.asarray([1.0, 0.0], dtype=np.float32),
        timestamp_ms=0.0,
    )
    outside_a = resolver.assign(
        role="outside",
        local_identity=20,
        embedding=np.asarray([0.99, 0.05], dtype=np.float32),
        timestamp_ms=100.0,
    )
    inside_b = resolver.assign(
        role="inside",
        local_identity=11,
        embedding=np.asarray([0.98, 0.10], dtype=np.float32),
        timestamp_ms=150.0,
    )

    assert outside_a == inside_a
    assert inside_b != inside_a


def _outside_observation(timestamp_ms: float, frame_index: int) -> TrackObservation:
    return TrackObservation(
        slot_id="B",
        camera_role="outside",
        track_id=9,
        timestamp_ms=timestamp_ms,
        frame_index=frame_index,
        bbox=(30, 20, 70, 100),
        frame_size=(100, 100),
    )


def _wide_zones() -> dict[str, HandoffZone]:
    return {
        role: HandoffZone(
            minimum_x=0.0,
            maximum_x=1.0,
            minimum_foot_y=0.0,
            maximum_foot_y=1.05,
            minimum_box_height=0.1,
        )
        for role in ("inside", "outside")
    }


def test_delayed_disappearance_matches_production_at_220_ms() -> None:
    production = HandoffTransitionDetector(_wide_zones())
    delayed = _DelayedDisappearanceTransitionDetector(
        _wide_zones(),
        disappearance_after_ms=220.0,
    )
    batches = [
        (0.0, [_outside_observation(0.0, 0)]),
        (40.0, [_outside_observation(40.0, 1)]),
        (80.0, [_outside_observation(80.0, 2)]),
        (310.0, []),
    ]

    production_events = []
    delayed_events = []
    for timestamp_ms, observations in batches:
        production_events.extend(
            production.observe(observations, timestamp_ms=timestamp_ms, observed_slots=("B",))
        )
        delayed_events.extend(
            delayed.observe(observations, timestamp_ms=timestamp_ms, observed_slots=("B",))
        )

    assert delayed_events == production_events
    assert [event.state for event in delayed_events] == ["emerge_handoff", "approach_handoff"]


def test_delayed_disappearance_does_not_retire_track_that_returns_within_hold() -> None:
    delayed = _DelayedDisappearanceTransitionDetector(
        _wide_zones(),
        disappearance_after_ms=500.0,
    )
    emitted = []
    for timestamp_ms, observations in [
        (0.0, [_outside_observation(0.0, 0)]),
        (40.0, [_outside_observation(40.0, 1)]),
        (80.0, [_outside_observation(80.0, 2)]),
        (310.0, []),
        (400.0, [_outside_observation(400.0, 3)]),
    ]:
        emitted.extend(
            delayed.observe(observations, timestamp_ms=timestamp_ms, observed_slots=("B",))
        )

    assert [event.state for event in emitted] == ["emerge_handoff"]


def test_delayed_emergence_preserves_capture_timestamp() -> None:
    evidence = MotionEvidence(
        slot_id="A",
        camera_role="inside",
        track_id=3,
        timestamp_ms=1000.0,
        state="emerge_handoff",
        confidence=0.9,
    )
    pending: list[tuple[float, MotionEvidence]] = []

    assert _release_delayed_emergence_evidence(
        [evidence], now_ms=1000.0, delay_ms=200.0, pending=pending
    ) == []
    assert pending == [(1200.0, evidence)]
    assert _release_delayed_emergence_evidence(
        (), now_ms=1199.0, delay_ms=200.0, pending=pending
    ) == []

    released = _release_delayed_emergence_evidence(
        (), now_ms=1200.0, delay_ms=200.0, pending=pending
    )
    assert released == [evidence]
    assert released[0].timestamp_ms == 1000.0
    assert pending == []


def test_appearance_reconciler_can_reject_source_that_is_visibly_active_again() -> None:
    source = MotionEvidence(
        slot_id="B",
        camera_role="outside",
        track_id=7,
        timestamp_ms=1000.0,
        state="approach_handoff",
        confidence=0.9,
    )
    arrival = MotionEvidence(
        slot_id="A",
        camera_role="inside",
        track_id=9,
        timestamp_ms=1600.0,
        state="emerge_handoff",
        confidence=0.9,
    )
    vector = np.asarray([1.0, 0.0], dtype=np.float32)
    reconciler = _AppearancePassageReconciler(
        PassagePolicy(),
        galleries={("B", 7): [vector], ("A", 9): [vector]},
        match_threshold=0.5,
        top_k=1,
        appearance_weight=1.0,
        reject_active_source=True,
    )

    assert reconciler._pair_cost("entry", source, arrival) is not None
    reconciler.active_track_keys = {("B", 7)}
    assert reconciler._pair_cost("entry", source, arrival) is None
