from types import SimpleNamespace

import torch

from pipeline.passage.experiment.anonymous_scene_cardinality.run import (
    WINDOW_MS,
    scene_counts,
    scene_features,
    veto_events,
)
from pipeline.passage.settlement import SettledEvent


def _scene(people=None):
    if people is None:
        people = torch.zeros((4, 2, 8, 93), dtype=torch.float32)
    mask = torch.zeros((4, 2, 8), dtype=torch.bool)
    return SimpleNamespace(
        people=people,
        people_mask=mask,
        camera_meta=torch.zeros((4, 2, 4)),
        timestamps_ms=torch.tensor((0, 1000, 2000, 3500), dtype=torch.float64),
        truth_events=(),
    )


def test_count_target_has_explicit_zero_one_and_two():
    scene = _scene()
    scene.truth_events = (
        SimpleNamespace(direction="exit", timestamp_ms=500.0),
        SimpleNamespace(direction="exit", timestamp_ms=1500.0),
    )
    counts = scene_counts(scene)
    assert counts[:, 1].tolist() == [0, 1, 2, 1]
    assert counts[:, 0].tolist() == [0, 0, 0, 0]


def test_occupancy_envelope_is_invariant_to_duplicate_track_tokens():
    scene = _scene()
    scene.people_mask[:, 0, 0] = True
    scene.people[:, 0, 0, :4] = torch.tensor((0.4, 0.6, 0.2, 0.4))
    p065 = torch.zeros((4, 2, 2))
    before = scene_features(scene, p065)
    scene.people_mask[:, 0, 1] = True
    scene.people[:, 0, 1, :4] = scene.people[:, 0, 0, :4]
    after = scene_features(scene, p065)
    assert torch.equal(before, after)


def test_cardinality_veto_keeps_one_event_and_rejects_excess():
    scene = _scene()
    events = [
        SettledEvent("world", "exit", 1000, ("a",), (500,), "single"),
        SettledEvent("world", "exit", 2000, ("b",), (1800,), "single"),
    ]
    probabilities = torch.zeros((4, 2, 4))
    probabilities[:, 1, 1] = 0.96
    probabilities[:, 1, 0] = 0.02
    kept, removed = veto_events(events, scene, probabilities, confidence=0.95)
    assert len(kept) == len(removed) == 1
    assert kept[0].evidence_ids == ("a",)
    assert removed[0].evidence_ids == ("b",)
    assert WINDOW_MS > events[1].emitted_at_ms - events[0].emitted_at_ms
