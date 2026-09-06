from __future__ import annotations

from dataclasses import replace

import numpy as np

from pipeline.validation.experiments.passage_research.crowded_harness import (
    _AppearancePassageReconciler,
    _AppearanceTrackletStabilizer,
    _CrossCameraAppearanceResolver,
    _DelayedDisappearanceTransitionDetector,
    _release_delayed_emergence_evidence,
    _assign_track_actors,
    generate_archive_failure_family_worlds,
    generate_crowded_detection_stream,
    generate_crowded_worlds,
    generate_slow_passage_worlds,
    generate_reverse_edge_linger_worlds,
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
    PassageEvent,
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




def test_archive_failure_family_truth_is_separate_and_multi_occurrence_aware() -> None:
    worlds = generate_archive_failure_family_worlds(2, split="archive_failure_test")

    assert [world.pattern for world in worlds] == [
        "edge_linger_pair_negative",
        "edge_linger_pair_negative",
        "exit_return_entry",
        "exit_return_entry",
    ]
    assert [len(truth_for_crowded_world(world)) for world in worlds] == [0, 0, 2, 2]
    for world in worlds[2:]:
        truth = truth_for_crowded_world(world)
        assert [(item.occurrence, item.direction) for item in truth] == [
            (0, "exit"),
            (1, "entry"),
        ]
        assert truth[0].timestamp_ms < truth[1].timestamp_ms


def test_reverse_edge_linger_family_has_no_crossing_truth() -> None:
    worlds = generate_reverse_edge_linger_worlds(3, split="reverse_edge_test")
    assert len(worlds) == 3
    for world in worlds:
        assert world.pattern == "reverse_edge_linger_pair_negative"
        assert truth_for_crowded_world(world) == []
        assert [actor.scenario for actor in world.actors] == [
            "outside_edge_linger",
            "inside_edge_linger",
        ]


def test_slow_passage_family_has_exit_then_entry_truth() -> None:
    worlds = generate_slow_passage_worlds(3, split="slow_passage_test")
    assert len(worlds) == 3
    for world in worlds:
        truth = truth_for_crowded_world(world)
        assert [item.direction for item in truth] == ["exit", "entry"]
        assert world.actors[0].end_ms - world.actors[0].start_ms >= 19_000.0


def test_archive_failure_family_streams_are_deterministic_and_noisy() -> None:
    worlds = generate_archive_failure_family_worlds(2, split="archive_failure_stream_test")
    cameras = installed_research_cameras()
    scene = Scene()

    for world in worlds:
        first = generate_crowded_detection_stream(world, cameras=cameras, scene=scene)
        second = generate_crowded_detection_stream(world, cameras=cameras, scene=scene)
        assert first["digest_sha256"] == second["digest_sha256"]
        assert any(len(frame["inside"]["rows"]) for frame in first["frames"])
        assert any(len(frame["outside"]["rows"]) for frame in first["frames"])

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


def test_appearance_reconciler_can_reject_arrival_lineage_seen_before_departure() -> None:
    source = MotionEvidence(
        slot_id="A",
        camera_role="inside",
        track_id=7,
        timestamp_ms=1600.0,
        state="approach_handoff",
        confidence=0.9,
    )
    arrival = MotionEvidence(
        slot_id="B",
        camera_role="outside",
        track_id=9,
        timestamp_ms=1800.0,
        state="emerge_handoff",
        confidence=0.9,
    )
    vector = np.asarray([1.0, 0.0], dtype=np.float32)
    reconciler = _AppearancePassageReconciler(
        PassagePolicy(),
        galleries={("A", 7): [vector], ("B", 9): [vector]},
        match_threshold=0.5,
        top_k=1,
        appearance_weight=1.0,
        reject_preexisting_arrival_lineage=True,
    )
    reconciler.track_lineages[("B", 9)] = 42

    reconciler.lineage_first_seen_ms[("B", 42)] = 1700.0
    assert reconciler._pair_cost("exit", source, arrival) is not None

    reconciler.lineage_first_seen_ms[("B", 42)] = 1400.0
    assert reconciler._pair_cost("exit", source, arrival) is None


def test_appearance_reconciler_can_apply_exit_only_minimum_transition() -> None:
    vector = np.asarray([1.0, 0.0], dtype=np.float32)
    source = MotionEvidence(
        slot_id="A",
        camera_role="inside",
        track_id=7,
        timestamp_ms=1000.0,
        state="approach_handoff",
        confidence=0.9,
    )
    quick_arrival = MotionEvidence(
        slot_id="B",
        camera_role="outside",
        track_id=9,
        timestamp_ms=1265.0,
        state="emerge_handoff",
        confidence=0.9,
    )
    reconciler = _AppearancePassageReconciler(
        PassagePolicy(),
        galleries={("A", 7): [vector], ("B", 9): [vector]},
        match_threshold=0.5,
        top_k=1,
        appearance_weight=1.0,
        minimum_exit_transition_ms=300.0,
    )

    assert reconciler._pair_cost("exit", source, quick_arrival) is None
    entry_source = replace(
        source,
        slot_id="B",
        camera_role="outside",
    )
    entry_arrival = replace(
        quick_arrival,
        slot_id="A",
        camera_role="inside",
    )
    reconciler.galleries[("B", 7)] = [vector]
    reconciler.galleries[("A", 9)] = [vector]
    assert reconciler._pair_cost("entry", entry_source, entry_arrival) is not None



def test_appearance_pair_diagnostics_are_opt_in_and_do_not_change_pair_cost() -> None:
    source = MotionEvidence(
        slot_id="A",
        camera_role="inside",
        track_id=7,
        timestamp_ms=1000.0,
        state="approach_handoff",
        confidence=0.9,
    )
    arrival = MotionEvidence(
        slot_id="B",
        camera_role="outside",
        track_id=9,
        timestamp_ms=1600.0,
        state="emerge_handoff",
        confidence=0.9,
    )
    source_vector = np.asarray([1.0, 0.0], dtype=np.float32)
    arrival_vector = np.asarray([0.8, 0.6], dtype=np.float32)
    galleries = {("A", 7): [source_vector], ("B", 9): [arrival_vector]}
    plain = _AppearancePassageReconciler(
        PassagePolicy(),
        galleries=galleries,
        match_threshold=0.5,
        top_k=1,
        appearance_weight=1.0,
    )
    diagnostic = _AppearancePassageReconciler(
        PassagePolicy(),
        galleries=galleries,
        match_threshold=0.5,
        top_k=1,
        appearance_weight=1.0,
        capture_pair_diagnostics=True,
    )

    plain_cost = plain._pair_cost("exit", source, arrival)
    diagnostic_cost = diagnostic._pair_cost("exit", source, arrival)

    assert plain_cost == diagnostic_cost
    assert plain.pair_diagnostics == []
    assert len(diagnostic.pair_diagnostics) == 1
    payload = diagnostic.pair_diagnostics[0]
    assert payload["reason"] == "accepted"
    assert payload["appearance_score"] == np.float32(0.8)
    assert payload["gap_ms"] == 600.0
    assert payload["approach_gallery_size"] == 1
    assert payload["emerge_gallery_size"] == 1


def test_appearance_pair_diagnostics_record_rejection_reason() -> None:
    source = MotionEvidence(
        slot_id="A",
        camera_role="inside",
        track_id=7,
        timestamp_ms=1000.0,
        state="approach_handoff",
        confidence=0.9,
    )
    arrival = MotionEvidence(
        slot_id="B",
        camera_role="outside",
        track_id=9,
        timestamp_ms=1600.0,
        state="emerge_handoff",
        confidence=0.9,
    )
    source_vector = np.asarray([1.0, 0.0], dtype=np.float32)
    arrival_vector = np.asarray([0.4, 0.9165151], dtype=np.float32)
    reconciler = _AppearancePassageReconciler(
        PassagePolicy(),
        galleries={("A", 7): [source_vector], ("B", 9): [arrival_vector]},
        match_threshold=0.5,
        top_k=1,
        appearance_weight=1.0,
        capture_pair_diagnostics=True,
    )

    assert reconciler._pair_cost("exit", source, arrival) is None
    assert reconciler.pair_diagnostics[-1]["reason"] == "appearance_below_threshold"
    assert abs(float(reconciler.pair_diagnostics[-1]["appearance_score"]) - 0.4) < 1e-6


def test_physical_exit_gate_can_override_exit_appearance_floor_without_affecting_entry() -> None:
    feature_names = [
        "base_cost",
        "gap_s",
        "source_selected_toward_edge_widths",
        "source_selected_toward_step_fraction",
        "source_selected_motion_is_stable",
        "source_stable_span_s",
        "source_raw_span_s",
        "source_endpoint_aspect",
        "source_confidence",
        "arrival_confidence",
    ]
    always_accept = {
        "feature_names": feature_names,
        "weights": [10.0] + [0.0] * len(feature_names),
        "mean": [0.0] * len(feature_names),
        "scale": [1.0] * len(feature_names),
    }
    source = MotionEvidence(
        slot_id="A",
        camera_role="inside",
        track_id=7,
        timestamp_ms=1000.0,
        state="approach_handoff",
        confidence=0.9,
    )
    arrival = MotionEvidence(
        slot_id="B",
        camera_role="outside",
        track_id=9,
        timestamp_ms=1600.0,
        state="emerge_handoff",
        confidence=0.9,
    )
    source_vector = np.asarray([1.0, 0.0], dtype=np.float32)
    low_similarity = np.asarray([0.4, 0.9165151], dtype=np.float32)
    reconciler = _AppearancePassageReconciler(
        PassagePolicy(),
        galleries={("A", 7): [source_vector], ("B", 9): [low_similarity]},
        match_threshold=0.5,
        top_k=1,
        appearance_weight=1.0,
        physical_exit_gate_model=always_accept,
        physical_exit_gate_threshold=0.2,
        capture_pair_diagnostics=True,
    )

    assert reconciler._pair_cost("exit", source, arrival) is not None
    assert reconciler.pair_diagnostics[-1]["physical_exit_gate"]["score"] > 0.99

    entry_source = replace(source, slot_id="B", camera_role="outside")
    entry_arrival = replace(arrival, slot_id="A", camera_role="inside")
    reconciler.galleries[("B", 7)] = [source_vector]
    reconciler.galleries[("A", 9)] = [low_similarity]
    assert reconciler._pair_cost("entry", entry_source, entry_arrival) is None
    assert reconciler.pair_diagnostics[-1]["reason"] == "appearance_below_threshold"


def test_physical_exit_gate_rejection_is_fail_closed_and_diagnostic() -> None:
    feature_names = [
        "base_cost",
        "gap_s",
        "source_selected_toward_edge_widths",
        "source_selected_toward_step_fraction",
        "source_selected_motion_is_stable",
        "source_stable_span_s",
        "source_raw_span_s",
        "source_endpoint_aspect",
        "source_confidence",
        "arrival_confidence",
    ]
    always_reject = {
        "feature_names": feature_names,
        "weights": [-10.0] + [0.0] * len(feature_names),
        "mean": [0.0] * len(feature_names),
        "scale": [1.0] * len(feature_names),
    }
    source = MotionEvidence(
        slot_id="A",
        camera_role="inside",
        track_id=7,
        timestamp_ms=1000.0,
        state="approach_handoff",
        confidence=0.9,
    )
    arrival = MotionEvidence(
        slot_id="B",
        camera_role="outside",
        track_id=9,
        timestamp_ms=1600.0,
        state="emerge_handoff",
        confidence=0.9,
    )
    vector = np.asarray([1.0, 0.0], dtype=np.float32)
    reconciler = _AppearancePassageReconciler(
        PassagePolicy(),
        galleries={("A", 7): [vector], ("B", 9): [vector]},
        match_threshold=0.5,
        top_k=1,
        appearance_weight=1.0,
        physical_exit_gate_model=always_reject,
        physical_exit_gate_threshold=0.2,
        capture_pair_diagnostics=True,
    )

    assert reconciler._pair_cost("exit", source, arrival) is None
    payload = reconciler.pair_diagnostics[-1]
    assert payload["reason"] == "physical_exit_below_threshold"
    assert payload["physical_exit_gate"]["score"] < 0.01


def test_physical_entry_gate_can_relax_but_not_remove_entry_appearance_floor() -> None:
    feature_names = [
        "base_cost",
        "gap_s",
        "source_selected_toward_edge_widths",
        "source_selected_toward_step_fraction",
        "source_selected_motion_is_stable",
        "source_stable_span_s",
        "source_raw_span_s",
        "source_endpoint_aspect",
        "source_confidence",
        "arrival_confidence",
    ]
    always_accept = {
        "feature_names": feature_names,
        "weights": [10.0] + [0.0] * len(feature_names),
        "mean": [0.0] * len(feature_names),
        "scale": [1.0] * len(feature_names),
    }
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
    source_vector = np.asarray([1.0, 0.0], dtype=np.float32)
    low_similarity = np.asarray([0.4, 0.9165151], dtype=np.float32)
    reconciler = _AppearancePassageReconciler(
        PassagePolicy(),
        galleries={("B", 7): [source_vector], ("A", 9): [low_similarity]},
        match_threshold=0.5,
        top_k=1,
        appearance_weight=1.0,
        physical_entry_gate_model=always_accept,
        physical_entry_gate_threshold=0.2,
        physical_entry_gate_appearance_threshold=0.35,
        capture_pair_diagnostics=True,
    )

    assert reconciler._pair_cost("entry", source, arrival) is not None
    assert reconciler.pair_diagnostics[-1]["physical_entry_gate"]["score"] > 0.99

    exit_source = replace(source, slot_id="A", camera_role="inside")
    exit_arrival = replace(arrival, slot_id="B", camera_role="outside")
    reconciler.galleries[("A", 7)] = [source_vector]
    reconciler.galleries[("B", 9)] = [low_similarity]
    assert reconciler._pair_cost("exit", exit_source, exit_arrival) is None
    assert reconciler.pair_diagnostics[-1]["reason"] == "appearance_below_threshold"

    stricter = _AppearancePassageReconciler(
        PassagePolicy(),
        galleries={("B", 7): [source_vector], ("A", 9): [low_similarity]},
        match_threshold=0.5,
        top_k=1,
        appearance_weight=1.0,
        physical_entry_gate_model=always_accept,
        physical_entry_gate_threshold=0.2,
        physical_entry_gate_appearance_threshold=0.45,
        capture_pair_diagnostics=True,
    )
    assert stricter._pair_cost("entry", source, arrival) is None
    assert stricter.pair_diagnostics[-1]["reason"] == "physical_entry_appearance_below_threshold"


def test_physical_entry_gate_rejection_is_fail_closed_and_diagnostic() -> None:
    feature_names = [
        "base_cost",
        "gap_s",
        "source_selected_toward_edge_widths",
        "source_selected_toward_step_fraction",
        "source_selected_motion_is_stable",
        "source_stable_span_s",
        "source_raw_span_s",
        "source_endpoint_aspect",
        "source_confidence",
        "arrival_confidence",
    ]
    always_reject = {
        "feature_names": feature_names,
        "weights": [-10.0] + [0.0] * len(feature_names),
        "mean": [0.0] * len(feature_names),
        "scale": [1.0] * len(feature_names),
    }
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
        physical_entry_gate_model=always_reject,
        physical_entry_gate_threshold=0.2,
        capture_pair_diagnostics=True,
    )

    assert reconciler._pair_cost("entry", source, arrival) is None
    payload = reconciler.pair_diagnostics[-1]
    assert payload["reason"] == "physical_entry_below_threshold"
    assert payload["physical_entry_gate"]["score"] < 0.01


def test_research_entry_minimum_transition_rejects_only_too_fast_entry() -> None:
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
        timestamp_ms=1150.0,
        state="emerge_handoff",
        confidence=0.9,
    )
    vector = np.asarray([1.0, 0.0], dtype=np.float32)
    reconciler = _AppearancePassageReconciler(
        PassagePolicy(enabled=True),
        galleries={("B", 7): [vector], ("A", 9): [vector]},
        match_threshold=0.5,
        top_k=1,
        appearance_weight=1.0,
        minimum_entry_transition_ms=200.0,
        capture_pair_diagnostics=True,
    )

    assert reconciler._pair_cost("entry", source, arrival) is None
    assert reconciler.pair_diagnostics[-1]["reason"] == "entry_minimum_transition"

    exit_source = replace(source, slot_id="A", camera_role="inside")
    exit_arrival = replace(arrival, slot_id="B", camera_role="outside")
    reconciler.galleries[("A", 7)] = [vector]
    reconciler.galleries[("B", 9)] = [vector]
    assert reconciler._pair_cost("exit", exit_source, exit_arrival) is not None


def test_research_entry_maximum_transition_can_extend_entry_without_extending_exit() -> None:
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
        timestamp_ms=3900.0,
        state="emerge_handoff",
        confidence=0.9,
    )
    vector = np.asarray([1.0, 0.0], dtype=np.float32)
    policy = PassagePolicy(enabled=True, maximum_transition_ms=2600.0)
    reconciler = _AppearancePassageReconciler(
        policy,
        galleries={("B", 7): [vector], ("A", 9): [vector]},
        match_threshold=0.5,
        top_k=1,
        appearance_weight=1.0,
        maximum_entry_transition_ms=3000.0,
    )

    assert reconciler._pair_cost("entry", source, arrival) is not None

    exit_source = replace(source, slot_id="A", camera_role="inside")
    exit_arrival = replace(arrival, slot_id="B", camera_role="outside")
    reconciler.galleries[("A", 7)] = [vector]
    reconciler.galleries[("B", 9)] = [vector]
    assert reconciler._pair_cost("exit", exit_source, exit_arrival) is None



def test_active_arrival_veto_can_ignore_lineage_that_predates_entry_source_departure() -> None:
    source_vector = np.asarray([1.0, 0.0], dtype=np.float32)
    arrival_vector = np.asarray([0.8, 0.6], dtype=np.float32)
    competitor_vector = np.asarray([0.9, 0.4358899], dtype=np.float32)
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
    reconciler = _AppearancePassageReconciler(
        PassagePolicy(enabled=True),
        galleries={
            ("B", 7): [source_vector],
            ("A", 9): [arrival_vector],
            ("A", 10): [competitor_vector],
        },
        match_threshold=0.5,
        top_k=1,
        appearance_weight=1.0,
        defer_better_active_arrival=True,
        ignore_preexisting_active_arrival_for_entry=True,
        capture_pair_diagnostics=True,
    )
    reconciler.track_lineages.update({("B", 7): 3, ("A", 9): 4, ("A", 10): 5})
    reconciler.active_track_keys = {("A", 10)}

    reconciler.lineage_first_seen_ms[("A", 5)] = 900.0
    assert reconciler._pair_cost("entry", source, arrival) is not None
    assert reconciler.pair_diagnostics[-1]["competitors"][0]["ignored_preexisting"] is True

    reconciler.lineage_first_seen_ms[("A", 5)] = 1100.0
    assert reconciler._pair_cost("entry", source, arrival) is None
    assert reconciler.pair_diagnostics[-1]["reason"] == "better_active_arrival"

    exit_source = replace(source, slot_id="A", camera_role="inside")
    exit_arrival = replace(arrival, slot_id="B", camera_role="outside")
    reconciler.galleries[("A", 7)] = [source_vector]
    reconciler.galleries[("B", 9)] = [arrival_vector]
    reconciler.galleries[("B", 10)] = [competitor_vector]
    reconciler.track_lineages.update({("A", 7): 3, ("B", 9): 4, ("B", 10): 5})
    reconciler.active_track_keys = {("B", 10)}
    reconciler.lineage_first_seen_ms[("B", 5)] = 900.0
    assert reconciler._pair_cost("exit", exit_source, exit_arrival) is None
    assert reconciler.pair_diagnostics[-1]["reason"] == "better_active_arrival"


def test_research_entry_lineage_pair_dedup_rejects_repeated_stable_fragments() -> None:
    vector = np.asarray([1.0, 0.0], dtype=np.float32)
    other_vector = np.asarray([0.0, 1.0], dtype=np.float32)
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
    replacement_source = replace(source, track_id=8, timestamp_ms=1000.0)
    replacement_arrival = replace(arrival, track_id=10, timestamp_ms=1800.0)
    reconciler = _AppearancePassageReconciler(
        PassagePolicy(enabled=True),
        galleries={
            ("B", 7): [vector],
            ("A", 9): [vector],
            ("B", 8): [vector],
            ("A", 10): [vector],
        },
        match_threshold=0.5,
        top_k=1,
        appearance_weight=1.0,
        entry_lineage_pair_dedup_ms=500.0,
        entry_lineage_source_repeat_ms=50.0,
        entry_lineage_source_similarity_threshold=0.6,
        capture_pair_diagnostics=True,
    )
    reconciler.track_lineages.update(
        {
            ("B", 7): 3,
            ("B", 8): 3,
            ("A", 9): 4,
            ("A", 10): 4,
        }
    )
    reconciler._record_event(
        PassageEvent(
            event_id="first-entry",
            direction="entry",
            status="confirmed",
            timestamp_ms=1600.0,
            identity_label=None,
            confidence=0.9,
            reason="test",
            source=source,
            arrival=arrival,
        )
    )

    assert reconciler._pair_cost("entry", replacement_source, replacement_arrival) is None
    assert reconciler.pair_diagnostics[-1]["reason"] == "entry_consumed_lineage_pair"
    assert abs(float(reconciler.pair_diagnostics[-1]["entry_dedup_source_similarity"]) - 1.0) < 1e-6

    reconciler.galleries[("B", 8)] = [other_vector]
    reconciler.galleries[("A", 10)] = [other_vector]
    assert reconciler._pair_cost("entry", replacement_source, replacement_arrival) is not None
    assert abs(float(reconciler.pair_diagnostics[-1]["entry_dedup_source_similarity"])) < 1e-6

    distinct_source = replace(replacement_source, timestamp_ms=1100.0)
    assert reconciler._pair_cost("entry", distinct_source, replacement_arrival) is not None

    later_arrival = replace(replacement_arrival, timestamp_ms=2200.0)
    assert reconciler._pair_cost("entry", replacement_source, later_arrival) is not None


def test_research_exit_lineage_overlap_dedup_requires_same_appearance_and_overlap() -> None:
    vector = np.asarray([1.0, 0.0], dtype=np.float32)
    other_vector = np.asarray([0.0, 1.0], dtype=np.float32)
    source = MotionEvidence(
        slot_id="A",
        camera_role="inside",
        track_id=7,
        timestamp_ms=1000.0,
        state="approach_handoff",
        confidence=0.9,
    )
    arrival = MotionEvidence(
        slot_id="B",
        camera_role="outside",
        track_id=9,
        timestamp_ms=1800.0,
        state="emerge_handoff",
        confidence=0.9,
    )
    replacement_source = replace(source, track_id=8, timestamp_ms=1400.0)
    replacement_arrival = replace(arrival, track_id=10, timestamp_ms=2100.0)
    reconciler = _AppearancePassageReconciler(
        PassagePolicy(enabled=True),
        galleries={
            ("A", 7): [vector],
            ("B", 9): [vector],
            ("A", 8): [vector],
            ("B", 10): [vector],
        },
        match_threshold=0.5,
        top_k=1,
        appearance_weight=1.0,
        exit_lineage_overlap_dedup_source_similarity_threshold=0.5,
        capture_pair_diagnostics=True,
    )
    reconciler.track_lineages.update(
        {
            ("A", 7): 3,
            ("A", 8): 3,
            ("B", 9): 4,
            ("B", 10): 4,
        }
    )
    reconciler._record_event(
        PassageEvent(
            event_id="first-exit",
            direction="exit",
            status="confirmed",
            timestamp_ms=1800.0,
            identity_label=None,
            confidence=0.9,
            reason="test",
            source=source,
            arrival=arrival,
        )
    )

    assert reconciler._pair_cost("exit", replacement_source, replacement_arrival) is None
    assert reconciler.pair_diagnostics[-1]["reason"] == "exit_consumed_lineage_overlap"

    reconciler.galleries[("A", 8)] = [other_vector]
    reconciler.galleries[("B", 10)] = [other_vector]
    assert reconciler._pair_cost("exit", replacement_source, replacement_arrival) is not None

    reconciler.galleries[("A", 8)] = [vector]
    reconciler.galleries[("B", 10)] = [vector]
    later_source = replace(replacement_source, timestamp_ms=1900.0)
    later_arrival = replace(replacement_arrival, timestamp_ms=2500.0)
    assert reconciler._pair_cost("exit", later_source, later_arrival) is not None
