from __future__ import annotations

import pytest

from smartcampus.continuity import (
    ContinuityBodyEndpoint,
    ContinuityBodyRelation,
    ContinuitySource,
    ContinuityTrack,
    ContinuityUpdate,
)
from smartcampus.passage.features import (
    BODY_RELATION_FEATURE_SCHEMA_VERSION,
    BODY_RELATION_FEATURES,
    LIFECYCLE_EVENT_KINDS,
    LIFECYCLE_FEATURE_SCHEMA_VERSION,
    LIFECYCLE_FEATURES,
    SCENE_FEATURE_SCHEMA_VERSION,
    SceneCamera,
    SceneBodyRelationFeatureConfig,
    SceneFeatureConfig,
    SceneFeaturePacker,
    SceneFeatureSample,
    SceneFeatureStream,
    SceneFrame,
    SceneLifecycleFeatureConfig,
    scene_frame_from_continuity,
)


def _index(config: SceneFeatureConfig, name: str) -> int:
    return config.feature_names.index(name)


def _track(*, role: str = "inside", continuity_id: str = "c1", visible: bool = True) -> ContinuityTrack:
    return ContinuityTrack(
        continuity_id=continuity_id,
        slot_id="A" if role == "inside" else "B",
        camera_role=role,  # type: ignore[arg-type]
        raw_track_id=1,
        frame_index=3,
        timestamp_ms=100.0,
        last_observed_at_ms=100.0,
        visible=visible,
        missing_ms=0.0 if visible else 50.0,
        bbox=(100, 200, 300, 600),
        center_x=0.2,
        center_y=0.4,
        box_width=0.2,
        box_height=0.4,
        foot_y=0.6,
        velocity_x_per_s=0.5,
        velocity_y_per_s=-0.25,
        scale_change_per_s=0.0,
        age_ms=100.0,
        observations=4,
        tracker_confidence=0.8,
        association_stage="high",
        association_cost=0.2,
        association_margin=0.1,
        association_reciprocal=True,
    )


def _body_endpoint(
    *,
    continuity_id: str,
    slot_id: str,
    embedding_age_ms: float,
    observation_age_ms: float,
    embedding_samples: int,
) -> ContinuityBodyEndpoint:
    return ContinuityBodyEndpoint(
        continuity_id=continuity_id,
        slot_id=slot_id,
        embedding_age_ms=embedding_age_ms,
        observation_age_ms=observation_age_ms,
        embedding_samples=embedding_samples,
        center_x=0.2,
        center_y=0.4,
        box_width=0.2,
        box_height=0.4,
        foot_y=0.6,
        velocity_x_per_s=0.5,
        velocity_y_per_s=-0.25,
        scale_change_per_s=0.1,
        age_ms=500.0,
        tracker_confidence=0.8,
        association_cost=0.2,
        association_margin=0.1,
        association_reciprocal=True,
    )


def test_feature_contract_distinguishes_healthy_empty_from_missing_camera() -> None:
    config = SceneFeatureConfig(grid_rows=1, grid_cols=1)
    packer = SceneFeaturePacker(config)
    paired_empty = ContinuityUpdate(
        sources=(
            ContinuitySource("A", "inside", 1, 100.0),
            ContinuitySource("B", "outside", 1, 100.0),
        ),
        tracks=(),
    )
    missing_outside = ContinuityUpdate(
        sources=(ContinuitySource("A", "inside", 2, 200.0),),
        tracks=(),
    )

    healthy = packer.pack(scene_frame_from_continuity(paired_empty))
    missing = packer.pack(scene_frame_from_continuity(missing_outside))

    assert len(healthy) == config.feature_count
    assert healthy != missing
    outside_observed = _index(config, "outside.global.source_observed")
    assert healthy[outside_observed] == 1.0
    assert missing[outside_observed] == 0.0


def test_feature_contract_uses_source_skew_without_pixels_or_identity() -> None:
    config = SceneFeatureConfig(grid_rows=1, grid_cols=1, source_age_scale_ms=100.0)
    update = ContinuityUpdate(
        sources=(
            ContinuitySource("A", "inside", 1, 100.0),
            ContinuitySource("B", "outside", 1, 130.0),
        ),
        tracks=(_track(),),
    )
    features = SceneFeaturePacker(config).pack(scene_frame_from_continuity(update))
    inside_age_index = _index(config, "inside.global.source_age")
    outside_age_index = _index(config, "outside.global.source_age")
    assert features[inside_age_index] == pytest.approx(0.3)
    assert features[outside_age_index] == 0.0


def test_feature_contract_keeps_retained_missing_track_geometry_separate() -> None:
    config = SceneFeatureConfig(
        grid_rows=1,
        grid_cols=1,
        count_scale=4.0,
        missing_age_scale_ms=2_000.0,
    )
    update = ContinuityUpdate(
        sources=(
            ContinuitySource("A", "inside", 1, 100.0),
            ContinuitySource("B", "outside", 1, 100.0),
        ),
        tracks=(_track(visible=False),),
    )
    features = SceneFeaturePacker(config).pack(scene_frame_from_continuity(update))
    assert features[_index(config, "inside.visible.r0c0.count")] == 0.0
    assert features[_index(config, "inside.missing.r0c0.count")] == pytest.approx(0.25)
    assert features[_index(config, "inside.missing.r0c0.foot_y")] == pytest.approx(0.6)
    assert features[_index(config, "inside.missing.r0c0.missing_age")] == pytest.approx(0.025)
    assert features[_index(config, "inside.global.missing_count")] == pytest.approx(0.25)


def test_feature_contract_carries_physical_continuity_state() -> None:
    config = SceneFeatureConfig(
        grid_rows=1,
        grid_cols=1,
        velocity_scale_per_second=2.0,
        scale_change_scale_per_second=2.0,
        track_age_scale_ms=1_000.0,
    )
    base = _track()
    track = ContinuityTrack(
        **{
            field: getattr(base, field)
            for field in base.__dataclass_fields__
            if field not in {"scale_change_per_s", "age_ms", "association_cost"}
        },
        scale_change_per_s=0.5,
        age_ms=250.0,
        association_cost=0.4,
    )
    update = ContinuityUpdate(
        sources=(ContinuitySource("A", "inside", 1, 100.0),),
        tracks=(track,),
    )
    features = SceneFeaturePacker(config).pack(scene_frame_from_continuity(update))
    assert features[_index(config, "inside.visible.r0c0.foot_y")] == pytest.approx(0.6)
    assert features[_index(config, "inside.visible.r0c0.scale_change")] == pytest.approx(0.25)
    assert features[_index(config, "inside.visible.r0c0.track_age")] == pytest.approx(0.25)
    assert features[_index(config, "inside.visible.r0c0.association_cost")] == pytest.approx(0.4)


def test_feature_contract_encodes_birth_then_loss_from_shared_continuity_key() -> None:
    config = SceneFeatureConfig(grid_rows=1, grid_cols=1, count_scale=4.0)
    packer = SceneFeaturePacker(config)
    source_pair = (
        ContinuitySource("A", "inside", 1, 100.0),
        ContinuitySource("B", "outside", 1, 100.0),
    )
    present = packer.pack(
        scene_frame_from_continuity(ContinuityUpdate(sources=source_pair, tracks=(_track(),)))
    )
    absent = packer.pack(
        scene_frame_from_continuity(ContinuityUpdate(sources=source_pair, tracks=()))
    )
    assert present[_index(config, "inside.global.birth_count")] == pytest.approx(0.25)
    assert absent[_index(config, "inside.global.loss_count")] == pytest.approx(0.25)


def test_feature_stream_samples_before_birth_loss_state_changes() -> None:
    config = SceneFeatureConfig(grid_rows=1, grid_cols=1, count_scale=4.0)
    stream = SceneFeatureStream(sample_hz=10.0, history_ms=200.0, config=config)
    empty = SceneFrame(
        timestamp_ms=0.0,
        cameras=(
            SceneCamera("inside", True, 0.0),
            SceneCamera("outside", True, 0.0),
        ),
    )
    present = SceneFrame(
        timestamp_ms=50.0,
        cameras=(
            SceneCamera(
                "inside",
                True,
                0.0,
                tracks=(
                    # This appears between model ticks and must still be a
                    # birth when the next sampled frame arrives.
                    scene_frame_from_continuity(
                        ContinuityUpdate(
                            sources=(ContinuitySource("A", "inside", 1, 50.0),),
                            tracks=(_track(),),
                        ),
                        timestamp_ms=50.0,
                    ).cameras[0].tracks[0],
                ),
            ),
            SceneCamera("outside", True, 0.0),
        ),
    )
    due = SceneFrame(timestamp_ms=100.0, cameras=present.cameras)

    assert stream.observe(empty) is not None
    assert stream.observe(present) is None
    sampled = stream.observe(due)
    assert sampled is not None
    assert sampled.values[_index(config, "inside.global.birth_count")] == pytest.approx(0.25)


def test_feature_stream_is_bounded_and_zero_pads_history() -> None:
    config = SceneFeatureConfig(grid_rows=1, grid_cols=1)
    stream = SceneFeatureStream(sample_hz=10.0, history_ms=200.0, config=config)
    cameras = (
        SceneCamera("inside", True, 0.0),
        SceneCamera("outside", True, 0.0),
    )
    assert stream.history_steps == 3
    stream.observe(SceneFrame(timestamp_ms=0.0, cameras=cameras))
    padded = stream.padded_history()
    assert len(padded) == 3
    assert padded[0] == (0.0,) * config.feature_count
    assert padded[1] == (0.0,) * config.feature_count

    for timestamp_ms in (100.0, 200.0, 300.0, 400.0):
        stream.observe(SceneFrame(timestamp_ms=timestamp_ms, cameras=cameras))
    assert len(stream.samples) == 3
    assert [sample.timestamp_ms for sample in stream.samples] == [200.0, 300.0, 400.0]


def test_scene_feature_sample_allows_absent_optional_body_evidence() -> None:
    sample = SceneFeatureSample(timestamp_ms=100.0, values=(0.25, 0.75))

    assert sample.body_relation_values == ()
    assert sample.body_relation_mask == ()
    assert sample.lifecycle_values == ()
    assert sample.lifecycle_mask == ()


def test_missing_camera_age_is_explicitly_stale() -> None:
    config = SceneFeatureConfig(grid_rows=1, grid_cols=1, source_age_scale_ms=100.0)
    frame = scene_frame_from_continuity(
        ContinuityUpdate(
            sources=(ContinuitySource("A", "inside", 1, 100.0),),
            tracks=(),
        ),
        timestamp_ms=250.0,
    )
    features = SceneFeaturePacker(config).pack(frame)
    assert features[_index(config, "inside.global.source_age")] == 1.0
    assert features[_index(config, "outside.global.source_age")] == 1.0


def test_feature_schema_names_are_stable_unique_and_complete() -> None:
    config = SceneFeatureConfig()
    assert SCENE_FEATURE_SCHEMA_VERSION == 2
    assert len(config.feature_names) == config.feature_count
    assert len(set(config.feature_names)) == config.feature_count
    assert config.feature_count == 686
    assert BODY_RELATION_FEATURE_SCHEMA_VERSION == 1
    assert len(BODY_RELATION_FEATURES) == 33
    assert LIFECYCLE_FEATURE_SCHEMA_VERSION == 1
    assert LIFECYCLE_EVENT_KINDS == ("bootstrap", "appeared", "disappeared", "reappeared")
    assert len(LIFECYCLE_FEATURES) == 20


def test_lifecycle_stream_distinguishes_bootstrap_appearance_loss_and_reappearance() -> None:
    config = SceneFeatureConfig(grid_rows=1, grid_cols=1)
    lifecycle = SceneLifecycleFeatureConfig(max_events=2)
    stream = SceneFeatureStream(
        sample_hz=10.0,
        history_ms=400.0,
        config=config,
        lifecycle_config=lifecycle,
    )
    sources = (
        ContinuitySource("A", "inside", 1, 0.0),
        ContinuitySource("B", "outside", 1, 0.0),
    )

    bootstrap = stream.observe(
        scene_frame_from_continuity(
            ContinuityUpdate(sources=sources, tracks=(_track(continuity_id="preexisting"),)),
            timestamp_ms=0.0,
        )
    )
    assert bootstrap is not None
    assert bootstrap.lifecycle_mask == (True, False)
    assert bootstrap.lifecycle_values[0][LIFECYCLE_FEATURES.index("kind.bootstrap")] == 1.0

    appeared = stream.observe(
        scene_frame_from_continuity(
            ContinuityUpdate(
                sources=sources,
                tracks=(
                    _track(continuity_id="preexisting"),
                    _track(continuity_id="new-person"),
                ),
            ),
            timestamp_ms=100.0,
        )
    )
    assert appeared is not None
    assert appeared.lifecycle_mask == (True, False)
    assert appeared.lifecycle_values[0][LIFECYCLE_FEATURES.index("kind.appeared")] == 1.0

    disappeared = stream.observe(
        scene_frame_from_continuity(
            ContinuityUpdate(
                sources=sources,
                tracks=(
                    _track(continuity_id="preexisting"),
                    _track(continuity_id="new-person", visible=False),
                ),
            ),
            timestamp_ms=200.0,
        )
    )
    assert disappeared is not None
    assert disappeared.lifecycle_values[0][LIFECYCLE_FEATURES.index("kind.disappeared")] == 1.0

    reappeared = stream.observe(
        scene_frame_from_continuity(
            ContinuityUpdate(
                sources=sources,
                tracks=(
                    _track(continuity_id="preexisting"),
                    _track(continuity_id="new-person"),
                ),
            ),
            timestamp_ms=300.0,
        )
    )
    assert reappeared is not None
    assert reappeared.lifecycle_values[0][LIFECYCLE_FEATURES.index("kind.reappeared")] == 1.0
    assert reappeared.lifecycle_values[0][LIFECYCLE_FEATURES.index("role.inside")] == 1.0

    values, masks = stream.padded_lifecycle_history()
    assert len(values) == stream.history_steps
    assert len(masks) == stream.history_steps
    assert masks[-1] == (True, False)


def test_lifecycle_stream_does_not_invent_loss_when_camera_is_unobserved() -> None:
    stream = SceneFeatureStream(
        sample_hz=10.0,
        history_ms=300.0,
        config=SceneFeatureConfig(grid_rows=1, grid_cols=1),
        lifecycle_config=SceneLifecycleFeatureConfig(max_events=2),
    )
    track = _track(continuity_id="inside-1")
    first = scene_frame_from_continuity(
        ContinuityUpdate(
            sources=(
                ContinuitySource("A", "inside", 1, 0.0),
                ContinuitySource("B", "outside", 1, 0.0),
            ),
            tracks=(track,),
        ),
        timestamp_ms=0.0,
    )
    missing_inside_source = scene_frame_from_continuity(
        ContinuityUpdate(
            sources=(ContinuitySource("B", "outside", 2, 100.0),),
            tracks=(),
        ),
        timestamp_ms=100.0,
    )
    observed_again = scene_frame_from_continuity(
        ContinuityUpdate(
            sources=(
                ContinuitySource("A", "inside", 3, 200.0),
                ContinuitySource("B", "outside", 3, 200.0),
            ),
            tracks=(track,),
        ),
        timestamp_ms=200.0,
    )

    assert stream.observe(first) is not None
    middle = stream.observe(missing_inside_source)
    assert middle is not None
    assert middle.lifecycle_mask == (False, False)
    final = stream.observe(observed_again)
    assert final is not None
    assert final.lifecycle_mask == (False, False)


def test_lifecycle_numeric_rows_do_not_encode_continuity_keys() -> None:
    def appearance_row(continuity_id: str) -> tuple[float, ...]:
        stream = SceneFeatureStream(
            sample_hz=10.0,
            history_ms=200.0,
            config=SceneFeatureConfig(grid_rows=1, grid_cols=1),
            lifecycle_config=SceneLifecycleFeatureConfig(max_events=1),
        )
        empty = scene_frame_from_continuity(
            ContinuityUpdate(
                sources=(
                    ContinuitySource("A", "inside", 1, 0.0),
                    ContinuitySource("B", "outside", 1, 0.0),
                ),
                tracks=(),
            ),
            timestamp_ms=0.0,
        )
        present = scene_frame_from_continuity(
            ContinuityUpdate(
                sources=(
                    ContinuitySource("A", "inside", 2, 100.0),
                    ContinuitySource("B", "outside", 2, 100.0),
                ),
                tracks=(_track(continuity_id=continuity_id),),
            ),
            timestamp_ms=100.0,
        )
        assert stream.observe(empty) is not None
        sample = stream.observe(present)
        assert sample is not None
        return sample.lifecycle_values[0]

    assert appearance_row("alpha") == appearance_row("completely-different-id")


def test_body_relations_share_the_feature_clock_without_changing_feature_v2_bytes() -> None:
    config = SceneFeatureConfig(grid_rows=1, grid_cols=1)
    sources = (
        ContinuitySource("A", "inside", 1, 100.0),
        ContinuitySource("B", "outside", 1, 100.0),
    )
    tracks = (
        _track(role="inside", continuity_id="inside-1"),
        _track(role="outside", continuity_id="outside-1"),
    )
    plain = ContinuityUpdate(sources=sources, tracks=tracks)
    relation = ContinuityBodyRelation(
        inside=_body_endpoint(
            continuity_id="inside-1",
            slot_id="A",
            embedding_age_ms=25.0,
            observation_age_ms=30.0,
            embedding_samples=3,
        ),
        outside=_body_endpoint(
            continuity_id="outside-1",
            slot_id="B",
            embedding_age_ms=10.0,
            observation_age_ms=15.0,
            embedding_samples=2,
        ),
        similarity=0.91,
    )
    with_relation = ContinuityUpdate(
        sources=sources,
        tracks=tracks,
        body_relations=(relation,),
    )

    plain_frame = scene_frame_from_continuity(plain)
    relation_frame = scene_frame_from_continuity(with_relation)
    assert SceneFeaturePacker(config).pack(plain_frame) == SceneFeaturePacker(config).pack(
        relation_frame
    )
    assert len(relation_frame.body_relations) == 1
    scene_relation = relation_frame.body_relations[0]
    assert scene_relation.inside_key == ("A", "inside-1")
    assert scene_relation.outside_key == ("B", "outside-1")
    assert scene_relation.similarity == pytest.approx(0.91)

    relation_config = SceneBodyRelationFeatureConfig(
        max_relations=2,
        evidence_age_scale_ms=100.0,
        track_age_scale_ms=1_000.0,
        embedding_sample_scale=5.0,
    )
    stream = SceneFeatureStream(
        sample_hz=15.0,
        history_ms=100.0,
        config=config,
        body_relation_config=relation_config,
    )
    sample = stream.observe(relation_frame)
    assert sample is not None
    assert sample.body_relation_mask == (True, False)
    assert len(sample.body_relation_values) == 2
    assert len(sample.body_relation_values[0]) == len(BODY_RELATION_FEATURES)
    assert sample.body_relation_values[0][0] == pytest.approx(0.91)
    assert sample.body_relation_values[0][1] == pytest.approx(0.25)
    assert sample.body_relation_values[0][2] == pytest.approx(0.30)
    assert sample.body_relation_values[0][3] == pytest.approx(0.6)

    relation_history, relation_masks = stream.padded_body_relation_history()
    assert len(relation_history) == stream.history_steps
    assert len(relation_masks) == stream.history_steps
    assert relation_masks[-1] == (True, False)
    assert all(not value for row in relation_masks[:-1] for value in row)


def test_visible_only_schema_drops_tracker_memory_without_dropping_camera_health() -> None:
    config = SceneFeatureConfig(grid_rows=1, grid_cols=1, include_track_memory=False)
    assert config.feature_count == 32
    assert "inside.visible.r0c0.velocity_x" in config.feature_names
    assert "outside.global.source_observed" in config.feature_names
    assert not any(".missing." in name for name in config.feature_names)
    assert not any(name.endswith(".birth_count") for name in config.feature_names)
    assert not any(name.endswith(".loss_count") for name in config.feature_names)


def test_visible_only_packer_ignores_retained_missing_tracklets() -> None:
    config = SceneFeatureConfig(
        grid_rows=1,
        grid_cols=1,
        count_scale=4.0,
        include_track_memory=False,
    )
    update = ContinuityUpdate(
        sources=(
            ContinuitySource("A", "inside", 1, 100.0),
            ContinuitySource("B", "outside", 1, 100.0),
        ),
        tracks=(_track(visible=False),),
    )
    features = SceneFeaturePacker(config).pack(scene_frame_from_continuity(update))
    assert features[_index(config, "inside.visible.r0c0.count")] == 0.0
    assert features[_index(config, "inside.global.visible_count")] == 0.0
    assert features[_index(config, "inside.global.source_observed")] == 1.0
