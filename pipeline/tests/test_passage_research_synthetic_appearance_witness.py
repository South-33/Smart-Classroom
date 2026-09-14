from __future__ import annotations

import numpy as np

from pipeline.validation.experiments.passage_research.synthetic_appearance_sidecar import (
    AppearanceSidecar,
)
from pipeline.validation.experiments.passage_research.synthetic_appearance_witness import (
    AppearanceWitnessConfig,
    WITNESS_FEATURE_NAMES,
    build_mismatched_witness_sequence,
    build_witness_sequence,
)


def _sidecar(
    *,
    sample_ids: tuple[str, ...],
    rows: list[tuple[int, str, int, int, float, list[float]]],
) -> AppearanceSidecar:
    ordered = sorted(rows, key=lambda row: (row[0], row[4], row[1], row[2]))
    offsets = [0]
    flattened: list[tuple[int, str, int, int, float, list[float]]] = []
    for sample_index in range(len(sample_ids)):
        flattened.extend(row for row in ordered if row[0] == sample_index)
        offsets.append(len(flattened))
    role_code = {"inside": 0, "outside": 1}
    return AppearanceSidecar(
        sample_ids=sample_ids,
        offsets=np.asarray(offsets, dtype=np.int64),
        slot_codes=np.asarray([role_code[row[1]] for row in flattened], dtype=np.uint8),
        local_track_ids=np.asarray([row[2] for row in flattened], dtype=np.int32),
        frame_indices=np.asarray([row[3] for row in flattened], dtype=np.int32),
        timestamps_ms=np.asarray([row[4] for row in flattened], dtype=np.float32),
        embeddings=np.asarray([row[5] for row in flattened], dtype=np.float32),
        manifest={},
    )


def _feature_index(name: str) -> int:
    return WITNESS_FEATURE_NAMES.index(name)


def test_witness_is_causal_and_does_not_require_both_cameras() -> None:
    sidecar = _sidecar(
        sample_ids=("world",),
        rows=[
            (0, "inside", 1, 0, 100.0, [1.0, 0.0]),
            (0, "outside", 2, 0, 200.0, [1.0, 0.0]),
        ],
    )
    features = build_witness_sequence(
        sidecar,
        0,
        np.asarray([50.0, 150.0, 250.0], dtype=np.float32),
        config=AppearanceWitnessConfig(),
    )
    inside_count = _feature_index("inside_track_count")
    outside_count = _feature_index("outside_track_count")
    best = _feature_index("best_cross_gallery_cosine")
    assert features[0, inside_count] == 0.0
    assert features[0, outside_count] == 0.0
    assert features[1, inside_count] > 0.0
    assert features[1, outside_count] == 0.0
    assert features[1, best] == 0.0
    assert features[2, best] == 1.0


def test_witness_is_invariant_to_shared_embedding_basis_rotation() -> None:
    rows = [
        (0, "inside", 1, 0, 0.0, [1.0, 0.0]),
        (0, "inside", 1, 1, 100.0, [0.8, 0.6]),
        (0, "outside", 2, 0, 0.0, [0.6, 0.8]),
        (0, "outside", 2, 1, 100.0, [0.0, 1.0]),
    ]
    rotated_rows = [
        (sample, role, track, frame, timestamp, [-vector[1], vector[0]])
        for sample, role, track, frame, timestamp, vector in rows
    ]
    timestamps = np.asarray([0.0, 100.0], dtype=np.float32)
    first = build_witness_sequence(
        _sidecar(sample_ids=("world",), rows=rows),
        0,
        timestamps,
        config=AppearanceWitnessConfig(),
    )
    rotated = build_witness_sequence(
        _sidecar(sample_ids=("world",), rows=rotated_rows),
        0,
        timestamps,
        config=AppearanceWitnessConfig(),
    )
    np.testing.assert_allclose(first, rotated, atol=1e-6)


def test_witness_is_permutation_invariant_across_tracks() -> None:
    rows = [
        (0, "inside", 1, 0, 0.0, [1.0, 0.0]),
        (0, "inside", 7, 0, 0.0, [0.0, 1.0]),
        (0, "outside", 2, 0, 0.0, [0.9, 0.1]),
        (0, "outside", 8, 0, 0.0, [0.2, 0.8]),
    ]
    renamed = [
        (sample, role, 100 - track, frame, timestamp, vector)
        for sample, role, track, frame, timestamp, vector in reversed(rows)
    ]
    timestamps = np.asarray([0.0], dtype=np.float32)
    first = build_witness_sequence(
        _sidecar(sample_ids=("world",), rows=rows),
        0,
        timestamps,
        config=AppearanceWitnessConfig(),
    )
    second = build_witness_sequence(
        _sidecar(sample_ids=("world",), rows=renamed),
        0,
        timestamps,
        config=AppearanceWitnessConfig(),
    )
    np.testing.assert_allclose(first, second, atol=1e-6)


def test_mismatch_replaces_outside_appearance_and_clears_after_donor_end() -> None:
    sidecar = _sidecar(
        sample_ids=("primary", "donor"),
        rows=[
            (0, "inside", 1, 0, 0.0, [1.0, 0.0]),
            (0, "outside", 2, 0, 0.0, [1.0, 0.0]),
            (1, "outside", 3, 0, 0.0, [0.0, 1.0]),
        ],
    )
    primary_times = np.asarray([0.0, 100.0, 200.0], dtype=np.float32)
    donor_times = np.asarray([0.0, 100.0], dtype=np.float32)
    normal = build_witness_sequence(
        sidecar,
        0,
        primary_times,
        config=AppearanceWitnessConfig(),
    )
    mismatch = build_mismatched_witness_sequence(
        sidecar,
        0,
        1,
        primary_times,
        donor_times,
        config=AppearanceWitnessConfig(),
    )
    best = _feature_index("best_cross_gallery_cosine")
    outside_count = _feature_index("outside_track_count")
    assert normal[0, best] == 1.0
    assert mismatch[0, best] == 0.0
    assert mismatch[1, outside_count] > 0.0
    assert mismatch[2, outside_count] == 0.0
