"""Corrected, separately frozen actor-credit training population.

V3's immutable protocol used an impossible local scenario name. Preserve that
failed run and freeze distinct v4 synthetic training seeds. Reuse unchanged
P065 replay and offline actor-credit scoring from v3, but select the real
``local_double_exit`` world generator pattern before model inference.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any, Iterator

import torch

from pipeline.passage.experiment.auxiliary_relation_event_path import run as source
from pipeline.passage.experiment.causal_token_echo import run as births
from pipeline.passage.experiment.harness.person_credit_gate import (
    PersonCreditContract, audit_person_credit_rows,
)
from pipeline.passage.experiment.person_pair_utility import actor_credit_v3 as v3
from pipeline.passage.experiment.person_pair_utility import probe
from pipeline.passage.experiment.post_crossing_detector_echo import run as echo
from pipeline.passage.training.crowded_worlds import (
    generate_local_multiplicity_worlds, generate_multi_crossing_worlds,
)
from pipeline.passage.training.curriculum import CurriculumWorld
from pipeline.passage.training.resource_policy import (
    configure_development_environment, exclusive_heavy_job, lower_current_process_priority,
)
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.train import _truth_events, samples_for_world


ROOT = probe.ROOT
FREEZE = ROOT / 'pipeline/passage/benchmark/receipts/person-pair-actor-credit-v4-train-freeze-20261108.json'
RESULT = ROOT / 'pipeline/passage/benchmark/receipts/person-pair-actor-credit-v4-train-result-20261108.json'
DATA = ROOT / 'pipeline/passage/experiment/person_pair_utility/output/actor-credit-v4-train-pairs.json'
CREDIT = ROOT / 'pipeline/passage/experiment/person_pair_utility/output/actor-credit-v4-train-offline-credit.json'
PREFIX = 'person-pair-credit-v4-train'
CONTRACT = PersonCreditContract(training_world_prefix=PREFIX)

PROTOCOL = {
    'v3_failure': 'v3_frozen_local_pattern_local_double_exit_only_does_not_exist',
    'training_only': True,
    'world_prefix': PREFIX,
    'local_generator_world_count': 960,
    'local_split': f'{PREFIX}-local',
    'local_seed': 2026141601,
    'local_select_predata_pattern': 'local_double_exit',
    'local_arms': ['clean', 'ghost'],
    'ghost_frames': 2,
    'destination_rebirth': False,
    'multi_generator_world_count': 256,
    'multi_split': f'{PREFIX}-multi_crossing',
    'multi_seed': 2026141602,
    'p065': 'unchanged_frozen_P065',
    'causal_proposals_and_event_utility': 'unchanged_v3_all_pairs_and_P065_replay',
    'offline_actor_credit': 'unchanged_v3_canonical_actor_identity_match',
    'pretraining_gate': {
        'min_actor_correct_pairs': CONTRACT.minimum_correct_actor_pairs,
        'min_actor_correct_physical_worlds': CONTRACT.minimum_correct_actor_worlds,
        'min_actor_correct_close_double_worlds': CONTRACT.minimum_correct_close_double_worlds,
        'min_multi_person_negative_worlds': CONTRACT.minimum_multi_person_negative_worlds,
        'no_unresolved_credit': True,
    },
    'model_training_if_gate_fails': 'forbidden',
    'validation_generated': False, 'independent_generated': False,
    'production_action': 'none_P065_retained',
}


def _sources() -> dict[str, Path]:
    return {
        'runner': Path(__file__),
        'unchanged_v3_pair_scorer': Path(v3.__file__),
        'v3_frozen_source': v3.FREEZE,
        **{name: path for name, path in v3._sources().items() if name != 'runner'},
    }


def freeze() -> dict[str, Any]:
    if any(path.exists() for path in (FREEZE, RESULT, DATA, CREDIT)):
        raise RuntimeError('v4 already frozen or generated')
    payload = {
        'schema_version': 1, 'kind': 'passage_person_pair_actor_credit_v4_train_freeze',
        'date': '2026-11-08', 'protocol': PROTOCOL,
        'sources': {name: sha256_file(path) for name, path in _sources().items()},
        'question': ('Does a NEW correctly selected local-double-exit and '
                     'multi-person training population pass the immutable '
                     'physical actor-credit coverage gate?'),
        'production_action': 'none_P065_retained',
    }
    probe._write(FREEZE, payload)
    return payload


def _verify() -> None:
    frozen = json.loads(FREEZE.read_text(encoding='utf-8'))
    if frozen['protocol'] != PROTOCOL or any(
        frozen['sources'].get(name) != sha256_file(path)
        for name, path in _sources().items()
    ):
        raise RuntimeError('frozen v4 training source or protocol changed')


def _cases() -> Iterator[tuple[births.Case, Any]]:
    for world in generate_local_multiplicity_worlds(
        PROTOCOL['local_generator_world_count'],
        split=PROTOCOL['local_split'], base_seed=PROTOCOL['local_seed'],
    ):
        if world.pattern != PROTOCOL['local_select_predata_pattern']:
            continue
        item = CurriculumWorld(family=world.pattern, world=world)
        built = samples_for_world(item, retain_scorer_labels=True,
                                  start_observe_seconds=1.0)
        if built.tape is None:
            raise RuntimeError('missing selected local source tape')
        actor = next((event.actor_id for event in _truth_events(item)
                      if event.direction == 'exit'), None)
        if actor is None:
            raise RuntimeError('selected close-double world has no exit')
        destination = actor
        if not any(label.get('actor_id') == actor and label.get('camera_role') == 'outside'
                   for label in built.scorer_labels):
            destination = next((person.actor_id for person in world.actors
                                if person.scenario == 'hall_passby'), '')
        injected, metadata = echo._inject(
            built.tape, built.scorer_labels, actor=actor,
            destination_actor=destination, echo_frames=PROTOCOL['ghost_frames'],
            destination_rebirth=PROTOCOL['destination_rebirth'],
        )
        if int(metadata.get('ghost_frames', 0)) != PROTOCOL['ghost_frames']:
            continue
        observable = frozenset(built.observable_event_keys)
        for arm, tape in (('clean', built.tape), ('ghost', injected)):
            yield (births.Case(item, tape, observable, f'echo_{world.pattern}_{arm}'),
                   built.scorer_labels)
    for world in generate_multi_crossing_worlds(
        PROTOCOL['multi_generator_world_count'],
        split=PROTOCOL['multi_split'], base_seed=PROTOCOL['multi_seed'],
    ):
        item = CurriculumWorld(family='multi_crossing', world=world)
        built = samples_for_world(item, retain_scorer_labels=True,
                                  start_observe_seconds=1.0)
        if built.tape is None:
            raise RuntimeError('missing selected multi-person source tape')
        yield (births.Case(item, built.tape,
                           frozenset(built.observable_event_keys), 'multi_crossing'),
               built.scorer_labels)


def run() -> dict[str, Any]:
    _verify()
    if any(path.exists() for path in (RESULT, DATA, CREDIT)):
        raise RuntimeError('v4 training population already generated')
    configure_development_environment()
    lower_current_process_priority()
    with exclusive_heavy_job(ROOT, action='person-pair-actor-credit-v4-new-train'):
        torch.set_num_threads(1)
        model, meta, digest = source._source_model()
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device).eval().requires_grad_(False)
        thresholds = tuple(tuple(float(value) for value in line)
                           for line in meta['thresholds'])
        prominence = float(meta['architecture']['peak_prominence'])
        rows: list[dict[str, Any]] = []
        credits: list[dict[str, Any]] = []
        physical_worlds: set[str] = set()
        by_family, by_arm = Counter(), Counter()
        for index, (case, labels) in enumerate(_cases(), start=1):
            world_id = str(case.item.world.world_id)
            if world_id not in physical_worlds:
                physical_worlds.add(world_id)
                by_family[case.item.family] += 1
            new_rows, new_credits = v3._one_case(
                case, labels, model, device, thresholds, prominence,
            )
            rows.extend(new_rows)
            credits.extend(new_credits)
            by_arm[case.family] += 1
            if index % 32 == 0:
                print(json.dumps({
                    'phase': 'actor_correct_v4_training_progress',
                    'cases': index, 'physical_worlds': len(physical_worlds),
                    'close_double_physical_worlds': by_family['local_double_exit'],
                    'pairs': len(rows), 'canonical_positives': len(credits),
                    'device': device.type,
                }), flush=True)
        if by_family['local_double_exit'] == 0 or not rows or not credits:
            raise RuntimeError('v4 failed to select the required physical training cases')
        gate, targets = audit_person_credit_rows(rows, credits, contract=CONTRACT)
        if sum(targets) != gate['counts']['verified_correct_actor_pairs']:
            raise RuntimeError('verified actor credits do not match the derived train labels')
        probe._write(DATA, {
            'schema_version': 1, 'train_only': True,
            'freeze_sha256': sha256_file(FREEZE), 'rows': rows,
        })
        probe._write(CREDIT, {
            'schema_version': 1, 'train_only': True,
            'freeze_sha256': sha256_file(FREEZE), 'credit_rows': credits,
            'offline_actor_truth_only_not_model_features': True,
        })
        payload = {
            'schema_version': 1,
            'kind': 'passage_person_pair_actor_credit_v4_train_result',
            'date': '2026-11-08', 'freeze_sha256': sha256_file(FREEZE),
            'source_p065_sha256': digest,
            'distinct_physical_worlds': len(physical_worlds),
            'worlds_by_family': dict(sorted(by_family.items())),
            'cases_by_arm': dict(sorted(by_arm.items())),
            'gate': gate,
            'train_data_sha256': sha256_file(DATA),
            'offline_credit_sha256': sha256_file(CREDIT),
            'decision': ('qualified_new_training_population_no_model_yet'
                         if gate['qualified_for_training'] else
                         'new_training_population_underpowered_do_not_train'),
            'validation_generated': False, 'independent_generated': False,
            'production_action': 'none_P065_retained',
        }
        probe._write(RESULT, payload)
        _verify()
        return payload


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--freeze', action='store_true')
    group.add_argument('--run', action='store_true')
    args = parser.parse_args()
    print(json.dumps(freeze() if args.freeze else run(), indent=2), flush=True)
