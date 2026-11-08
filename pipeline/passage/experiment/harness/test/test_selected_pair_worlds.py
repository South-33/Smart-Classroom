"""A selected-only replay must not materialize or accept unrelated worlds."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from pipeline.passage.experiment.harness import selected_pair_worlds as selected
from pipeline.passage.training.runtime_tape import RuntimeTape


def test_unknown_and_unsafe_world_names_fail_before_generation():
    for name in ('census-v1-validation', 'person-pair-census-v1-train-unknown-10',
                 'person-pair-census-v1-train:echo_surprise'):
        with pytest.raises(ValueError):
            selected.select_consumed_training_cases([name])


def test_no_duplicate_or_empty_selection():
    with pytest.raises(ValueError):
        selected.select_consumed_training_cases([])
    with pytest.raises(ValueError):
        selected.select_consumed_training_cases(['person-pair-census-v1-train-a'] * 2)


def test_selected_only_builds_requested_broad_world(monkeypatch):
    world_a = SimpleNamespace(world_id='person-pair-census-v1-train-multi_crossing-0')
    world_b = SimpleNamespace(world_id='person-pair-census-v1-train-multi_crossing-1')
    monkeypatch.setattr(selected, 'generate_local_multiplicity_worlds', lambda *a, **kw: [])
    monkeypatch.setattr(selected, 'generate_multi_crossing_worlds',
                        lambda *a, **kw: [world_a, world_b])
    monkeypatch.setattr(selected, 'generate_dense_crowd_worlds', lambda *a, **kw: [])
    monkeypatch.setattr(selected, 'generate_continuous_stream_worlds', lambda *a, **kw: [])
    built = []

    def build(item, **kwargs):
        built.append(item.world.world_id)
        return SimpleNamespace(tape=object(), observable_event_keys=[], scorer_labels=())

    monkeypatch.setattr(selected, 'samples_for_world', build)
    results = selected.select_consumed_training_cases([world_b.world_id])
    assert built == [world_b.world_id]
    assert [selected.case_key(case) for case, _ in results] == [world_b.world_id]


def test_selected_local_clean_and_ghost_share_one_built_physical_world(monkeypatch):
    world = SimpleNamespace(
        world_id='person-pair-census-v1-train-0013',
        pattern='local_double_exit', actors=(),
    )
    monkeypatch.setattr(selected, 'generate_local_multiplicity_worlds',
                        lambda *a, **kw: [world])
    monkeypatch.setattr(selected, 'generate_multi_crossing_worlds', lambda *a, **kw: [])
    monkeypatch.setattr(selected, 'generate_dense_crowd_worlds', lambda *a, **kw: [])
    monkeypatch.setattr(selected, 'generate_continuous_stream_worlds', lambda *a, **kw: [])
    monkeypatch.setattr(selected, '_truth_events', lambda item: [
        SimpleNamespace(actor_id='person-a', direction='exit'),
    ])
    tape = RuntimeTape(observations=())
    constructed = []

    def build(item, **kw):
        constructed.append(item.world.world_id)
        return SimpleNamespace(tape=tape, scorer_labels=(
            {'actor_id': 'person-a', 'camera_role': 'outside'},
        ), observable_event_keys=())

    monkeypatch.setattr(selected, 'samples_for_world', build)
    monkeypatch.setattr(selected.echo, '_inject', lambda *a, **kw: (
        tape, {'ghost_frames': 2},
    ))
    cases = selected.select_consumed_training_cases([
        f'{world.world_id}:echo_clean', f'{world.world_id}:echo_ghost',
    ])
    assert constructed == [world.world_id]
    assert [selected.case_key(case) for case, _ in cases] == [
        f'{world.world_id}:echo_clean', f'{world.world_id}:echo_ghost',
    ]
