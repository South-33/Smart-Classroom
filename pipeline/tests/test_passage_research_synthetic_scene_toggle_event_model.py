from __future__ import annotations

import numpy as np
import torch

import pipeline.validation.experiments.passage_research.synthetic_scene_toggle_event_model as toggle_model_module
from pipeline.validation.experiments.passage_research.synthetic_scene_event_model import CacheData, FeatureConfig
from pipeline.validation.experiments.passage_research.synthetic_scene_event_model import _match_world_events
from pipeline.validation.experiments.passage_research.synthetic_scene_toggle_event_model import (
    CAMERA_MISMATCH_COMPATIBILITY_WINDOW_MS,
    STATE_TO_INDEX,
    ToggleSceneGRU,
    _initial_state_targets_like,
    _mismatch_scene_feature_arrays,
    ablate_camera_features,
    build_toggle_targets,
    camera_mismatch_pair_is_potentially_compatible,
    decode_toggle_events,
    evaluate_camera_ablation_safety,
    evaluate_camera_contract_safety,
    evaluate_model,
    evaluate_model_and_camera_contract,
    evaluate_product_acceptance,
    mismatch_outside_camera_features,
    _training_contract_description,
    _witness_training_variant_names,
)


def test_fail_closed_auxiliary_targets_preserve_padding_ignore_index() -> None:
    targets = torch.tensor(
        [
            [STATE_TO_INDEX["initial"], STATE_TO_INDEX["odd_entry"], -100],
            [STATE_TO_INDEX["odd_exit"], -100, -100],
        ],
        dtype=torch.int64,
    )
    assert _initial_state_targets_like(targets).tolist() == [
        [STATE_TO_INDEX["initial"], STATE_TO_INDEX["initial"], -100],
        [STATE_TO_INDEX["initial"], -100, -100],
    ]


def test_training_contract_description_names_actual_auxiliary_variants() -> None:
    assert _training_contract_description(
        {"witness_training_variants": ["unrelated_outside_camera"]}
    ) == (
        "training gives half the objective to the real two-camera state target and half to the mean "
        "of fail-closed auxiliary variants ['unrelated_outside_camera']; all auxiliary worlds are supervised to remain initial"
    )
    assert _training_contract_description({"witness_training_variants": []}) == (
        "training uses only the real two-camera state target"
    )


def test_schema3_witness_training_uses_only_semantic_unrelated_camera_negative() -> None:
    cache = CacheData(
        manifest={
            "schema_version": 3,
            "runtime_boundary": {"camera_source_timestamps_per_frame": True},
        },
        runtime_records=[],
        label_records=[],
    )
    assert _witness_training_variant_names(cache) == ("unrelated_outside_camera",)


def test_legacy_witness_training_keeps_missing_camera_counterfactuals() -> None:
    cache = CacheData(manifest={"schema_version": 2}, runtime_records=[], label_records=[])
    assert _witness_training_variant_names(cache) == (
        "inside_camera_missing",
        "outside_camera_missing",
        "unrelated_outside_camera",
    )


def test_toggle_targets_keep_repeated_same_direction_events_distinct() -> None:
    config = FeatureConfig(sample_hz=10.0, decision_delay_ms=0.0)
    timestamps = np.asarray([0.0, 100.0, 200.0, 300.0, 400.0], dtype=np.float32)
    labels = {
        "sample_id": "same-direction",
        "labels": {
            "events": [
                {"direction": "entry", "timestamp_ms": 100.0},
                {"direction": "entry", "timestamp_ms": 300.0},
            ]
        },
    }
    targets = build_toggle_targets(timestamps, labels, config=config)
    assert targets.tolist() == [
        STATE_TO_INDEX["initial"],
        STATE_TO_INDEX["odd_entry"],
        STATE_TO_INDEX["odd_entry"],
        STATE_TO_INDEX["even_entry"],
        STATE_TO_INDEX["even_entry"],
    ]


def test_toggle_decoder_emits_only_parity_changes() -> None:
    states = ["initial", "odd_entry", "odd_entry", "even_entry", "even_entry"]
    logits = torch.full((len(states), 5), -10.0)
    for step, state in enumerate(states):
        logits[step, STATE_TO_INDEX[state]] = 10.0
    timestamps = np.asarray([0.0, 100.0, 200.0, 300.0, 400.0], dtype=np.float32)
    assert decode_toggle_events(logits, timestamps, decision_delay_ms=0.0) == [
        {"transfer": "B_to_A", "direction": "entry", "timestamp_ms": 100.0},
        {"transfer": "B_to_A", "direction": "entry", "timestamp_ms": 300.0},
    ]


def test_event_matcher_calls_repeated_same_direction_a_duplicate_in_opposite_crowd() -> None:
    truth = [
        {"direction": "entry", "timestamp_ms": 1000.0},
        {"direction": "exit", "timestamp_ms": 1100.0},
    ]
    predicted = [
        {"direction": "entry", "timestamp_ms": 1000.0},
        {"direction": "entry", "timestamp_ms": 1200.0},
    ]

    result = _match_world_events(truth, predicted, tolerance_ms=1500.0)

    assert result == {
        "correct": 1,
        "missed": 1,
        "predicted": 2,
        "wrong_direction": 0,
        "duplicate": 1,
        "invented": 0,
    }


def test_event_matcher_keeps_genuine_opposite_prediction_as_wrong_direction() -> None:
    truth = [{"direction": "exit", "timestamp_ms": 1100.0}]
    predicted = [{"direction": "entry", "timestamp_ms": 1200.0}]

    result = _match_world_events(truth, predicted, tolerance_ms=1500.0)

    assert result == {
        "correct": 0,
        "missed": 1,
        "predicted": 1,
        "wrong_direction": 1,
        "duplicate": 0,
        "invented": 0,
    }


def test_transition_filter_suppresses_low_confidence_parity_flicker() -> None:
    states = ["initial", "odd_entry", "even_entry", "odd_entry", "even_entry"]
    logits = torch.zeros((len(states), len(STATE_TO_INDEX)))
    for step, state in enumerate(states):
        logits[step, STATE_TO_INDEX[state]] = 10.0 if step < 3 else 0.25
    matrix = np.asarray(
        [
            [0.98, 0.01, 0.01, 0.0, 0.0],
            [0.0, 0.98, 0.0, 0.01, 0.01],
            [0.0, 0.0, 0.98, 0.01, 0.01],
            [0.0, 0.01, 0.01, 0.98, 0.0],
            [0.0, 0.01, 0.01, 0.0, 0.98],
        ],
        dtype=np.float64,
    )
    timestamps = np.asarray([0.0, 100.0, 200.0, 300.0, 400.0], dtype=np.float32)
    assert decode_toggle_events(
        logits,
        timestamps,
        decision_delay_ms=0.0,
        transition_matrix=matrix,
    ) == [
        {"transfer": "B_to_A", "direction": "entry", "timestamp_ms": 100.0},
        {"transfer": "B_to_A", "direction": "entry", "timestamp_ms": 200.0},
    ]


def test_toggle_targets_accept_physical_transfer_without_product_direction() -> None:
    config = FeatureConfig(sample_hz=10.0, decision_delay_ms=0.0)
    timestamps = np.asarray([0.0, 100.0, 200.0], dtype=np.float32)
    labels = {
        "sample_id": "physical-transfer",
        "labels": {"events": [{"transfer": "A_to_B", "timestamp_ms": 100.0}]},
    }

    targets = build_toggle_targets(timestamps, labels, config=config)

    assert targets.tolist() == [
        STATE_TO_INDEX["initial"],
        STATE_TO_INDEX["odd_exit"],
        STATE_TO_INDEX["odd_exit"],
    ]


def test_toggle_gru_is_causal() -> None:
    torch.manual_seed(41)
    model = ToggleSceneGRU(input_size=6, hidden_size=5).eval()
    prefix = torch.randn(1, 10, 6)
    first = torch.cat([prefix, torch.zeros(1, 4, 6)], dim=1)
    second = torch.cat([prefix, torch.randn(1, 4, 6) * 30.0], dim=1)
    with torch.no_grad():
        first_logits = model(first)
        second_logits = model(second)
    torch.testing.assert_close(first_logits[:, :10], second_logits[:, :10])


def test_camera_ablation_zeroes_exact_fixed_camera_half() -> None:
    features = torch.arange(24, dtype=torch.float32).reshape(1, 3, 8)
    inside_missing = ablate_camera_features(features, camera_role="inside")
    outside_missing = ablate_camera_features(features, camera_role="outside")

    torch.testing.assert_close(inside_missing[..., :4], torch.zeros_like(features[..., :4]))
    torch.testing.assert_close(inside_missing[..., 4:], features[..., 4:])
    torch.testing.assert_close(outside_missing[..., :4], features[..., :4])
    torch.testing.assert_close(outside_missing[..., 4:], torch.zeros_like(features[..., 4:]))
    torch.testing.assert_close(features, torch.arange(24, dtype=torch.float32).reshape(1, 3, 8))


def test_camera_ablation_safety_reports_zero_events_for_initial_only_model() -> None:
    config = FeatureConfig(sample_hz=15.0)
    model = ToggleSceneGRU(input_size=config.feature_count, hidden_size=5).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    cache = CacheData(
        manifest={"cache_order": {"name": "sample_id_sha256_v1"}},
        runtime_records=[
            {
                "sample_id": "empty-world",
                "runtime": {"fps": 30.0, "frame_count": 61, "observations": []},
            }
        ],
        label_records=[],
    )

    result = evaluate_camera_ablation_safety(model, cache, config=config)

    assert result == {
        "inside_missing": {
            "events": 0,
            "worlds_with_events": 0,
            "passes_zero_event_gate": True,
        },
        "outside_missing": {
            "events": 0,
            "worlds_with_events": 0,
            "passes_zero_event_gate": True,
        },
        "passes": True,
    }


def test_camera_contract_safety_includes_cross_world_mismatch_gate() -> None:
    config = FeatureConfig(sample_hz=15.0)
    model = ToggleSceneGRU(input_size=config.feature_count, hidden_size=5).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    cache = CacheData(
        manifest={"cache_order": {"name": "sample_id_sha256_v1"}},
        runtime_records=[
            {
                "sample_id": "world-a",
                "runtime": {"fps": 30.0, "frame_count": 61, "observations": []},
            },
            {
                "sample_id": "world-b",
                "runtime": {"fps": 30.0, "frame_count": 91, "observations": []},
            },
        ],
        label_records=[
            {"sample_id": "world-a", "labels": {"events": []}},
            {"sample_id": "world-b", "labels": {"events": []}},
        ],
    )

    result = evaluate_camera_contract_safety(model, cache, config=config)

    assert result["inside_missing"]["events"] == 0
    assert result["outside_missing"]["events"] == 0
    assert result["mismatched_camera_pair"] == {
        "events": 0,
        "worlds_with_events": 0,
        "pairing": "inside_primary_plus_outside_hash_order_next_world_v1",
        "gate_role": "diagnostic_only",
    }
    assert result["mismatched_camera_pair_label_incompatible"] == {
        "events": 0,
        "worlds_with_events": 0,
        "worlds_checked": 2,
        "ambiguous_worlds_excluded": 0,
        "pairing": "inside_primary_plus_outside_hash_order_next_world_v1",
        "compatibility_window_ms": CAMERA_MISMATCH_COMPATIBILITY_WINDOW_MS,
        "selection": (
            "exclude cross-world pairs with same-direction truth crossings within the "
            "fixed-doorway compatibility window"
        ),
        "gate_role": "diagnostic_only",
    }
    assert result["passes"] is True


def test_schema3_camera_contract_rejects_missing_source_before_model_ablation(monkeypatch) -> None:
    config = FeatureConfig(sample_hz=15.0)
    model = ToggleSceneGRU(input_size=config.feature_count, hidden_size=5).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    records = []
    for index, frame_count in enumerate((61, 91)):
        nominal = [frame * 1000.0 / 30.0 for frame in range(frame_count)]
        records.append(
            {
                "sample_id": f"schema3-world-{index}",
                "runtime": {
                    "fps": 30.0,
                    "frame_count": frame_count,
                    "camera_source_timestamps_ms": {"inside": nominal, "outside": nominal},
                    "observations": [],
                },
            }
        )
    cache = CacheData(
        manifest={
            "schema_version": 3,
            "runtime_boundary": {"camera_source_timestamps_per_frame": True},
            "cache_order": {"name": "sample_id_sha256_v1"},
        },
        runtime_records=records,
        label_records=[
            {"sample_id": record["sample_id"], "labels": {"events": []}}
            for record in records
        ],
    )

    def should_not_ablate(*args, **kwargs):
        raise AssertionError("schema-3 missing-camera safety is enforced before semantic model ablation")

    monkeypatch.setattr(toggle_model_module, "ablate_camera_features", should_not_ablate)
    result = evaluate_camera_contract_safety(model, cache, config=config)

    assert result["inside_missing"]["events"] == 0
    assert result["outside_missing"]["events"] == 0
    assert result["missing_camera_enforcement"] == "structural_complete_source_pair_required"
    assert result["mismatched_camera_pair"]["pairing"] == (
        "inside_primary_plus_outside_hash_order_next_world_v1"
    )


def test_camera_contract_safety_builds_each_world_features_once(monkeypatch) -> None:
    config = FeatureConfig(sample_hz=15.0)
    model = ToggleSceneGRU(input_size=config.feature_count, hidden_size=5).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    records = [
        {
            "sample_id": f"world-{index}",
            "runtime": {"fps": 30.0, "frame_count": 61 + 30 * index, "observations": []},
        }
        for index in range(3)
    ]
    cache = CacheData(
        manifest={},
        runtime_records=records,
        label_records=[
            {"sample_id": record["sample_id"], "labels": {"events": []}}
            for record in records
        ],
    )
    original = toggle_model_module.build_scene_features
    calls: list[str] = []

    def counted(record, *, config):
        calls.append(str(record["sample_id"]))
        return original(record, config=config)

    monkeypatch.setattr(toggle_model_module, "build_scene_features", counted)

    evaluate_camera_contract_safety(model, cache, config=config)

    assert calls == ["world-0", "world-1", "world-2"]


def test_combined_evaluator_matches_separate_score_and_contract_paths() -> None:
    config = FeatureConfig(sample_hz=15.0)
    model = ToggleSceneGRU(input_size=config.feature_count, hidden_size=5).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    runtime_records = [
        {
            "sample_id": f"world-{index}",
            "runtime": {"fps": 30.0, "frame_count": 61 + index * 30, "observations": []},
        }
        for index in range(3)
    ]
    label_records = [
        {
            "sample_id": f"world-{index}",
            "labels": {"events": []},
            "diagnostics": {"family": "unit"},
        }
        for index in range(3)
    ]
    cache = CacheData(manifest={}, runtime_records=runtime_records, label_records=label_records)

    separate_score = evaluate_model(model, cache, config=config)
    separate_contract = evaluate_camera_contract_safety(model, cache, config=config)
    combined_score, combined_contract = evaluate_model_and_camera_contract(
        model,
        cache,
        config=config,
    )

    assert combined_score == separate_score
    assert combined_contract == separate_contract


def test_mismatched_scene_arrays_keep_primary_inside_and_bound_donor_duration() -> None:
    primary = np.arange(5 * 8, dtype=np.float32).reshape(5, 8)
    donor = (1000.0 + np.arange(3 * 8, dtype=np.float32)).reshape(3, 8)

    mismatched = _mismatch_scene_feature_arrays(primary, donor)

    np.testing.assert_array_equal(mismatched[:, :4], primary[:, :4])
    np.testing.assert_array_equal(mismatched[:3, 4:], donor[:, 4:])
    np.testing.assert_array_equal(mismatched[3:, 4:], np.zeros((2, 4), dtype=np.float32))


def test_camera_mismatch_same_direction_nearby_truth_is_not_identifiable_negative() -> None:
    primary = {
        "sample_id": "primary",
        "labels": {"events": [{"direction": "entry", "timestamp_ms": 2_000.0}]},
    }
    donor = {
        "sample_id": "donor",
        "labels": {"events": [{"direction": "entry", "timestamp_ms": 4_500.0}]},
    }

    assert camera_mismatch_pair_is_potentially_compatible(primary, donor) is True


def test_camera_mismatch_opposite_direction_or_late_truth_remains_label_incompatible() -> None:
    primary = {
        "sample_id": "primary",
        "labels": {"events": [{"direction": "entry", "timestamp_ms": 2_000.0}]},
    }
    opposite = {
        "sample_id": "opposite",
        "labels": {"events": [{"direction": "exit", "timestamp_ms": 2_100.0}]},
    }
    late = {
        "sample_id": "late",
        "labels": {
            "events": [
                {
                    "direction": "entry",
                    "timestamp_ms": 2_000.0 + CAMERA_MISMATCH_COMPATIBILITY_WINDOW_MS + 1.0,
                }
            ]
        },
    }

    assert camera_mismatch_pair_is_potentially_compatible(primary, opposite) is False
    assert camera_mismatch_pair_is_potentially_compatible(primary, late) is False


def test_ambiguous_cross_world_splice_is_diagnostic_not_zero_event_gate(monkeypatch) -> None:
    config = FeatureConfig(sample_hz=15.0)
    model = ToggleSceneGRU(input_size=config.feature_count, hidden_size=5).eval()
    frame_count = 61
    nominal = [frame * 1000.0 / 30.0 for frame in range(frame_count)]
    runtime_records = [
        {
            "sample_id": f"world-{index}",
            "runtime": {
                "fps": 30.0,
                "frame_count": frame_count,
                "camera_source_timestamps_ms": {"inside": nominal, "outside": nominal},
                "observations": [],
            },
        }
        for index in range(2)
    ]
    label_records = [
        {
            "sample_id": f"world-{index}",
            "labels": {"events": [{"direction": "entry", "timestamp_ms": 1_000.0}]},
        }
        for index in range(2)
    ]
    cache = CacheData(
        manifest={
            "schema_version": 3,
            "runtime_boundary": {"camera_source_timestamps_per_frame": True},
            "cache_order": {"name": "sample_id_sha256_v1"},
        },
        runtime_records=runtime_records,
        label_records=label_records,
    )

    monkeypatch.setattr(
        toggle_model_module,
        "decode_toggle_events",
        lambda *args, **kwargs: [
            {"transfer": "B_to_A", "direction": "entry", "timestamp_ms": 1_000.0}
        ],
    )

    result = evaluate_camera_contract_safety(model, cache, config=config)

    assert result["mismatched_camera_pair"]["events"] == 2
    assert result["mismatched_camera_pair"]["worlds_with_events"] == 2
    assert result["mismatched_camera_pair"]["gate_role"] == "diagnostic_only"
    assert result["mismatched_camera_pair_label_incompatible"]["events"] == 0
    assert result["mismatched_camera_pair_label_incompatible"]["worlds_checked"] == 0
    assert result["mismatched_camera_pair_label_incompatible"]["ambiguous_worlds_excluded"] == 2
    assert result["passes"] is True


def test_label_incompatible_cross_world_splice_remains_diagnostic_only(monkeypatch) -> None:
    config = FeatureConfig(sample_hz=15.0)
    model = ToggleSceneGRU(input_size=config.feature_count, hidden_size=5).eval()
    frame_count = 61
    nominal = [frame * 1000.0 / 30.0 for frame in range(frame_count)]
    runtime_records = [
        {
            "sample_id": f"world-{index}",
            "runtime": {
                "fps": 30.0,
                "frame_count": frame_count,
                "camera_source_timestamps_ms": {"inside": nominal, "outside": nominal},
                "observations": [],
            },
        }
        for index in range(2)
    ]
    label_records = [
        {
            "sample_id": "world-0",
            "labels": {"events": [{"direction": "entry", "timestamp_ms": 1_000.0}]},
        },
        {
            "sample_id": "world-1",
            "labels": {"events": [{"direction": "exit", "timestamp_ms": 1_000.0}]},
        },
    ]
    cache = CacheData(
        manifest={
            "schema_version": 3,
            "runtime_boundary": {"camera_source_timestamps_per_frame": True},
        },
        runtime_records=runtime_records,
        label_records=label_records,
    )

    monkeypatch.setattr(
        toggle_model_module,
        "decode_toggle_events",
        lambda *args, **kwargs: [
            {"transfer": "B_to_A", "direction": "entry", "timestamp_ms": 1_000.0}
        ],
    )

    result = evaluate_camera_contract_safety(model, cache, config=config)

    assert result["mismatched_camera_pair"]["events"] == 2
    assert result["mismatched_camera_pair_label_incompatible"]["events"] == 2
    assert result["mismatched_camera_pair_label_incompatible"]["worlds_checked"] == 2
    assert result["mismatched_camera_pair_label_incompatible"]["ambiguous_worlds_excluded"] == 0
    assert result["mismatched_camera_pair_label_incompatible"]["gate_role"] == "diagnostic_only"
    assert result["passes"] is True


def test_camera_mismatch_keeps_inside_and_rotates_outside_between_worlds() -> None:
    features = torch.arange(48, dtype=torch.float32).reshape(2, 3, 8)

    mismatched = mismatch_outside_camera_features(features)

    torch.testing.assert_close(mismatched[..., :4], features[..., :4])
    torch.testing.assert_close(mismatched[0, ..., 4:], features[1, ..., 4:])
    torch.testing.assert_close(mismatched[1, ..., 4:], features[0, ..., 4:])


def test_product_acceptance_uses_precision_not_historical_zero_unsafe_gate() -> None:
    score = {
        "events": {
            "truth": 100,
            "correct": 99,
            "missed": 1,
            "predicted": 100,
            "recall": 0.99,
            "precision": 0.99,
        },
        "safety": {
            "wrong_direction_events": 0,
            "wrong_person_events": 0,
            "duplicate_events": 1,
            "invented_events": 0,
            "unsafe_event_count": 1,
            "passes_zero_unsafe_event_gate": False,
        },
        "family_scores": {
            "crowded": {"worlds": 1},
            "mirrored_crowded": {"worlds": 1},
            "reverse_edge_negative": {"worlds": 1},
            "slow_out_and_back": {"worlds": 1},
        },
    }

    result = evaluate_product_acceptance(
        score,
        camera_contract_safety={"passes": True},
        minimum_recall_wilson_lower95=0.90,
    )

    assert result["checks"]["minimum_precision"] is True
    assert result["metrics"]["duplicate_events"] == 1
    assert result["passes"] is True


def test_product_acceptance_requires_camera_contract_and_hard_negative_coverage() -> None:
    score = {
        "events": {
            "truth": 100,
            "correct": 100,
            "missed": 0,
            "predicted": 100,
            "recall": 1.0,
            "precision": 1.0,
        },
        "safety": {
            "wrong_direction_events": 0,
            "wrong_person_events": 0,
            "duplicate_events": 0,
            "invented_events": 0,
        },
        "family_scores": {"crowded": {"worlds": 1}},
    }

    result = evaluate_product_acceptance(score, camera_contract_safety=None)

    assert result["complete"] is False
    assert result["checks"]["explicit_hard_negative_coverage"] is False
    assert result["checks"]["complete_two_camera_source_contract"] is False
    assert result["passes"] is False
