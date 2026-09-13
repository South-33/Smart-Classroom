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
