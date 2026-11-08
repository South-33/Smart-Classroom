"""Build selected, previously consumed Passage person-pair training worlds.

The original census always materializes every world before filtering. Focused
audits often need only 2-12 of its hundreds of cases. Filter *worlds* first,
then build the runtime tape. Preserve original seeds, ordering, echo injection,
hidden training labels, and the clean/ghost physical-world relationship.

This helper is restricted to the original consumed train population. It never
generates development, validation, independent, real footage, or a new split.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Any

from pipeline.passage.experiment.causal_token_echo import run as births
from pipeline.passage.experiment.post_crossing_detector_echo import run as echo
from pipeline.passage.experiment.person_pair_utility import probe
from pipeline.passage.training.crowded_worlds import (
    generate_continuous_stream_worlds, generate_dense_crowd_worlds,
    generate_local_multiplicity_worlds, generate_multi_crossing_worlds,
)
from pipeline.passage.training.curriculum import CurriculumWorld
from pipeline.passage.training.train import _truth_events, samples_for_world


def case_key(case) -> str:
    """Match the already-frozen case ID, including the paired intervention arm."""
    world = str(case.item.world.world_id)
    if case.family.startswith('echo_'):
        return f'{world}:echo_{case.family.rsplit("_", 1)[-1]}'
    return world


def select_consumed_training_cases(requested: Collection[str]) -> list[tuple[Any, Any]]:
    """Resolve exactly the requested cases, without materializing other tapes.

    Unknown names and ambiguous/duplicate names fail closed. The result is in
    original generator order, not order given by the requesting experiment.
    """
    names = tuple(requested)
    if not names or len(set(names)) != len(names) or any(
        type(name) is not str or not name.startswith('person-pair-census-v1-train')
        for name in names
    ):
        raise ValueError('require unique, previously consumed training world IDs')
    remaining = set(names)
    local: dict[str, set[str]] = {}
    broad: set[str] = set()
    for name in remaining:
        world, sep, arm = name.partition(':echo_')
        if sep:
            if arm not in ('clean', 'ghost') or any(
                world.startswith(f'person-pair-census-v1-train-{family}-')
                for family in ('multi_crossing', 'dense_crowd', 'continuous_stream')
            ):
                raise ValueError(f'unsupported local intervention arm: {name}')
            local.setdefault(world, set()).add(arm)
        else:
            if not name.startswith(tuple(
                f'person-pair-census-v1-train-{family}-'
                for family in ('multi_crossing', 'dense_crowd', 'continuous_stream')
            )):
                raise ValueError(f'unsupported broad training family: {name}')
            broad.add(name)

    output: list[tuple[Any, Any]] = []
    for world in generate_local_multiplicity_worlds(
        probe.PROTOCOL['train_worlds'],
        split='person-pair-census-v1-train',
        base_seed=probe.PROTOCOL['train_seed'],
    ):
        if world.world_id not in local:
            continue
        if world.pattern not in births.PATTERNS:
            raise ValueError(f'requested local pattern not in original census: {world.pattern}')
        item = CurriculumWorld(family=world.pattern, world=world)
        built = samples_for_world(item, retain_scorer_labels=True, start_observe_seconds=1.0)
        if built.tape is None:
            raise RuntimeError('missing selected source tape')
        actor = next((event.actor_id for event in _truth_events(item)
                      if event.direction == 'exit'), None)
        if actor is None:
            actor = next((person.actor_id for person in world.actors
                          if person.scenario == 'inside_passby'), None)
        if actor is None:
            raise RuntimeError('original local source actor missing')
        destination = actor
        if not any(label.get('actor_id') == actor and label.get('camera_role') == 'outside'
                   for label in built.scorer_labels):
            destination = next((person.actor_id for person in world.actors
                                if person.scenario == 'hall_passby'), '')
        # Original census excludes *both* arms when this intervention cannot
        # be reconstructed, including if only the clean arm was requested.
        injected, meta = echo._inject(
            built.tape, built.scorer_labels, actor=actor,
            destination_actor=destination, echo_frames=2,
            destination_rebirth=False,
        )
        if int(meta.get('ghost_frames', 0)) != 2:
            raise RuntimeError('requested original intervention was not eligible')
        observable = frozenset(built.observable_event_keys)
        for arm, tape in (('clean', built.tape), ('ghost', injected)):
            if arm in local[world.world_id]:
                output.append((births.Case(
                    item, tape, observable, f'echo_{world.pattern}_{arm}',
                ), built.scorer_labels))

    for offset, (family, generator, count) in enumerate((
        ('multi_crossing', generate_multi_crossing_worlds,
         probe.PROTOCOL['multi_crossing_worlds']),
        ('dense_crowd', generate_dense_crowd_worlds,
         probe.PROTOCOL['dense_crowd_worlds']),
        ('continuous_stream', generate_continuous_stream_worlds,
         probe.PROTOCOL['continuous_stream_worlds']),
    )):
        for world in generator(
            count, split=f'person-pair-census-v1-train-{family}',
            base_seed=probe.PROTOCOL['broad_seed'] + 101 * offset,
        ):
            if world.world_id not in broad:
                continue
            item = CurriculumWorld(family=family, world=world)
            built = samples_for_world(
                item, retain_scorer_labels=True, start_observe_seconds=1.0,
            )
            if built.tape is None:
                raise RuntimeError('missing selected broad source tape')
            output.append((births.Case(item, built.tape,
                                       frozenset(built.observable_event_keys),
                                       family), built.scorer_labels))
    result_keys = [case_key(case) for case, _ in output]
    if len(result_keys) != len(names) or set(result_keys) != remaining:
        raise RuntimeError(f'missing selected training world IDs: {sorted(remaining - set(result_keys))}')
    return output
