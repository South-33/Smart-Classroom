from pipeline.validation.experiments.passage_research.synthetic_curriculum import (
    CurriculumCounts,
    build_curriculum,
    build_manifest,
    summarize_curriculum,
)


def _small_counts() -> CurriculumCounts:
    return CurriculumCounts(
        ordinary=10,
        crowded=6,
        mirrored_crowded=6,
        reverse_edge_negative=3,
        slow_out_and_back=3,
        archive_failure_per_pattern=2,
    )


def test_curriculum_is_deterministic_and_family_namespaces_are_unique():
    first = build_curriculum(split="unit-train", counts=_small_counts(), base_seed=77)
    second = build_curriculum(split="unit-train", counts=_small_counts(), base_seed=77)
    assert [(item.family, item.world.world_id, item.world.seed) for item in first] == [
        (item.family, item.world.world_id, item.world.seed) for item in second
    ]
    assert len({item.world.world_id for item in first}) == len(first)


def test_curriculum_contains_entry_exit_and_hard_no_event_worlds():
    items = build_curriculum(split="unit-coverage", counts=_small_counts(), base_seed=88)
    summary = summarize_curriculum(items)
    assert summary["truth_directions"]["entry"] > 0
    assert summary["truth_directions"]["exit"] > 0
    assert summary["truth_directions"]["entry"] == summary["truth_directions"]["exit"]
    assert summary["zero_truth_worlds"] > 0
    assert summary["families"] == {
        "archive_failure": 4,
        "crowded": 6,
        "mirrored_crowded": 6,
        "ordinary": 10,
        "reverse_edge_negative": 3,
        "slow_out_and_back": 3,
    }


def test_near_jamb_family_is_opt_in_and_balanced() -> None:
    counts = _small_counts()
    with_near_jamb = CurriculumCounts(
        ordinary=counts.ordinary,
        crowded=counts.crowded,
        mirrored_crowded=counts.mirrored_crowded,
        reverse_edge_negative=counts.reverse_edge_negative,
        slow_out_and_back=counts.slow_out_and_back,
        archive_failure_per_pattern=counts.archive_failure_per_pattern,
        near_jamb_transfer=8,
    )
    baseline = summarize_curriculum(
        build_curriculum(split="unit-near-jamb-off", counts=counts, base_seed=89)
    )
    enabled = summarize_curriculum(
        build_curriculum(split="unit-near-jamb-on", counts=with_near_jamb, base_seed=89)
    )

    assert "near_jamb_transfer" not in baseline["families"]
    assert enabled["families"]["near_jamb_transfer"] == 8
    assert enabled["actor_scenarios"]["near_jamb_entry"] == 4
    assert enabled["actor_scenarios"]["near_jamb_exit"] == 4
    assert enabled["truth_directions"]["entry"] == enabled["truth_directions"]["exit"]


def test_inside_edge_entry_family_is_opt_in_and_entry_only() -> None:
    counts = _small_counts()
    enabled_counts = CurriculumCounts(
        ordinary=counts.ordinary,
        crowded=counts.crowded,
        mirrored_crowded=counts.mirrored_crowded,
        reverse_edge_negative=counts.reverse_edge_negative,
        slow_out_and_back=counts.slow_out_and_back,
        archive_failure_per_pattern=counts.archive_failure_per_pattern,
        inside_edge_entry_transfer=8,
    )
    baseline = summarize_curriculum(
        build_curriculum(split="unit-edge-entry-off", counts=counts, base_seed=90)
    )
    enabled = summarize_curriculum(
        build_curriculum(split="unit-edge-entry-on", counts=enabled_counts, base_seed=90)
    )

    assert "inside_edge_entry_transfer" not in baseline["families"]
    assert enabled["families"]["inside_edge_entry_transfer"] == 8
    assert enabled["actor_scenarios"]["inside_edge_entry_left"] == 4
    assert enabled["actor_scenarios"]["inside_edge_entry_right"] == 4
    assert enabled["truth_directions"]["entry"] == baseline["truth_directions"]["entry"] + 8


def test_manifest_locks_two_camera_runtime_scope_and_label_boundary():
    manifest = build_manifest(split="unit-manifest", counts=_small_counts(), base_seed=99)
    scope = manifest["summary"]["scope"]
    assert scope["runtime_inputs"] == "two_fixed_jetson_cameras_only"
    assert scope["camera_roles"] == ["inside", "outside"]
    assert scope["learned_output_classes"] == ["no_transfer", "A_to_B", "B_to_A"]
    assert scope["product_direction_mapping"] == {"A_to_B": "exit", "B_to_A": "entry"}
    assert "synthetic_actor_id" in scope["labels_only"]
    assert "synthetic_crossing_truth" in scope["labels_only"]


def test_different_split_names_produce_disjoint_world_ids_and_seeds():
    train = build_curriculum(split="unit-train-a", counts=_small_counts(), base_seed=101)
    holdout = build_curriculum(split="unit-holdout-b", counts=_small_counts(), base_seed=101)
    assert {item.world.world_id for item in train}.isdisjoint(
        {item.world.world_id for item in holdout}
    )
    assert {(item.family, item.world.seed) for item in train}.isdisjoint(
        {(item.family, item.world.seed) for item in holdout}
    )
