"""Audit whether a canonically useful synthetic rescue credits its own person.

The canonical event scorer matches anonymously by direction/time. A physical
source/destination pair can be internally consistent yet add a model TP by
matching the *wrong* person's missing crossing. Rebuild only the 23 previously
consumed putative-positive pairs and audit their actor match after unchanged
P065 replay. Actor IDs never enter the P065 model or any rescue features.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any, Mapping

import torch

from pipeline.passage.experiment.auxiliary_relation_event_path import run as source
from pipeline.passage.experiment.causal_token_echo import run as births
from pipeline.passage.experiment.post_crossing_detector_echo import run as echo
from pipeline.passage.experiment.person_pair_utility import (
    all_pairs, audit, fit, probe, trajectory,
)
from pipeline.passage.experiment.support_pair_rescue import run as prior
from pipeline.passage.settlement import SettledEvent
from pipeline.passage.training import scene_crossing as scoring
from pipeline.passage.training.crowded_worlds import (
    generate_local_multiplicity_worlds, generate_multi_crossing_worlds,
)
from pipeline.passage.training.curriculum import CurriculumWorld
from pipeline.passage.training.resource_policy import (
    configure_development_environment, exclusive_heavy_job, lower_current_process_priority,
)
from pipeline.passage.training.runtime_replay import settled_events_from_snapshot
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.train import _match_events_to_truth, _truth_events, samples_for_world


ROOT = probe.ROOT
FREEZE = ROOT / 'pipeline/passage/benchmark/receipts/person-pair-actor-credit-v2-freeze-20261108.json'
RESULT = ROOT / 'pipeline/passage/benchmark/receipts/person-pair-actor-credit-v2-result-20261108.json'
PROTOCOL = {
    'v1_invalid_without_results': 'matcher_was_imported_from_scene_crossing_instead_of_train',
    'selection': 'only_original_strict_positives_in_consumed_train_v1_no_new_data',
    'reconstruction': 'generate_selected_worlds_only_from_original_fixed_world_seed_streams',
    'model': 'unchanged_P065',
    'counterfactual_event': 'frozen_all_pairs_event_utility_add_one_exit_at_first_available_plus_1500ms',
    'test': 'actual_canonical_new_event_assigned_truth_actor_equals_source_and_destination_actor',
    'offline_label_nearest_tolerance_ms': 175.0,
    'event_matcher': 'unchanged_canonical_3000ms_anonymous_direction_time_matcher',
    'world_grouping': 'clean_and_ghost_arms_share_same_physical_world',
    'require_replay_reproduce_original_strict_utility': True,
    'actor_labels_runtime_available': False,
    'validation_generated': False, 'independent_generated': False,
    'production_action': 'none_P065_retained',
}


def _sources():
    return {
        'runner': Path(__file__),
        'all_pairs_training': all_pairs.DATA,
        'trajectory_training': trajectory.DATA,
        'scorer': ROOT / 'pipeline/passage/training/train.py',
        'p065_checkpoint': source.SOURCE,
        'original_census': Path(probe.__file__),
        'original_pairs': Path(all_pairs.__file__),
        'echo_injector': Path(echo.__file__),
        'crowd_worlds': ROOT / 'pipeline/passage/training/crowded_worlds.py',
    }


def freeze():
    if FREEZE.exists() or RESULT.exists():
        raise RuntimeError('actor-credit audit already frozen or run')
    trajectory._verify()
    receipt = {
        'schema_version': 1, 'kind': 'passage_person_pair_actor_credit_v2_freeze',
        'date': '2026-11-08', 'protocol': PROTOCOL,
        'question': ('Do all 23 supposedly useful physical person pairs actually '
                     'add a TP for that *same* physical person, or are anonymous '
                     'event matches leaking another person into the utility label?'),
        'sources': {key: sha256_file(value) for key, value in _sources().items()},
    }
    probe._write(FREEZE, receipt)
    return receipt


def _verify():
    trajectory._verify()
    frozen = json.loads(FREEZE.read_text(encoding='utf-8'))
    if frozen['protocol'] != PROTOCOL or any(
        frozen['sources'].get(key) != sha256_file(value)
        for key, value in _sources().items()
    ):
        raise RuntimeError('actor-credit audit differs from frozen code/data')


def classify_actor_credit(source_actor: str | None, destination_actor: str | None,
                          scored_truth_actor: str | None) -> str:
    if source_actor is None or destination_actor is None or scored_truth_actor is None:
        return 'unresolved_missing_actor_or_canonical_match'
    if source_actor != destination_actor:
        return 'bad_physical_pair_annotation'
    if source_actor == scored_truth_actor:
        return 'same_person_correct_event_credit'
    return 'different_person_wrong_event_credit'


def _case_key(case) -> str:
    base = str(case.item.world.world_id)
    return (f'{base}:echo_{case.family.rsplit("_", 1)[-1]}'
            if case.family.startswith('echo_') else base)


def _selected_cases(by_world: Mapping[str, list[dict]]):
    """Build only requested pre-existing worlds; never resample their seeds."""
    selected = []
    selected_local = {name.partition(':echo_')[0] for name in by_world if ':echo_' in name}
    selected_multi = {name for name in by_world if ':echo_' not in name}
    if any(not name.startswith('person-pair-census-v1-train-multi_crossing-')
           for name in selected_multi):
        raise RuntimeError('unexpected family in strict actor credit population')
    for world in generate_local_multiplicity_worlds(
        probe.PROTOCOL['train_worlds'], split='person-pair-census-v1-train',
        base_seed=probe.PROTOCOL['train_seed'],
    ):
        if world.world_id not in selected_local:
            continue
        if world.pattern not in births.PATTERNS:
            raise RuntimeError('selected local world is not a census pattern')
        item = CurriculumWorld(family=world.pattern, world=world)
        built = samples_for_world(item, retain_scorer_labels=True, start_observe_seconds=1.0)
        if built.tape is None:
            raise RuntimeError('missing selected local source tape')
        actor = next((event.actor_id for event in _truth_events(item) if event.direction == 'exit'), None)
        if actor is None:
            actor = next((person.actor_id for person in world.actors
                          if person.scenario == 'inside_passby'), None)
        if actor is None:
            raise RuntimeError('local census source actor missing')
        destination = actor
        if not any(row.get('actor_id') == actor and row.get('camera_role') == 'outside'
                   for row in built.scorer_labels):
            destination = next((person.actor_id for person in world.actors
                                if person.scenario == 'hall_passby'), '')
        injected, metadata = echo._inject(
            built.tape, built.scorer_labels, actor=actor,
            destination_actor=destination, echo_frames=2, destination_rebirth=False,
        )
        if int(metadata.get('ghost_frames', 0)) != 2:
            raise RuntimeError('original local injected echo cannot be rebuilt')
        observable = frozenset(built.observable_event_keys)
        for arm, tape in (('clean', built.tape), ('ghost', injected)):
            if f'{world.world_id}:echo_{arm}' in by_world:
                selected.append((births.Case(item, tape, observable,
                                             f'echo_{world.pattern}_{arm}'), built.scorer_labels))
    for world in generate_multi_crossing_worlds(
        probe.PROTOCOL['multi_crossing_worlds'],
        split='person-pair-census-v1-train-multi_crossing',
        base_seed=probe.PROTOCOL['broad_seed'],
    ):
        if world.world_id not in selected_multi:
            continue
        item = CurriculumWorld(family='multi_crossing', world=world)
        built = samples_for_world(item, retain_scorer_labels=True, start_observe_seconds=1.0)
        if built.tape is None:
            raise RuntimeError('missing selected multi-crossing source tape')
        selected.append((births.Case(item, built.tape,
                                    frozenset(built.observable_event_keys),
                                    'multi_crossing'), built.scorer_labels))
    if len(selected) != len(by_world) or { _case_key(case) for case, _ in selected } != set(by_world):
        raise RuntimeError('cannot reproduce exact frozen strict-positive world selection')
    return selected


def _added_event(row: Mapping[str, Any], world_id: str) -> SettledEvent:
    return SettledEvent(
        stream_id=world_id, direction='exit',
        emitted_at_ms=float(row['first_available_ms']) + all_pairs.PROTOCOL['candidate_event_delay_ms'],
        evidence_ids=(f'hypothesis:{row["source_edge_id"]}:{row["destination_edge_id"]}',),
        evidence_timestamps_ms=(float(row['event_time_ms']),),
        settlement='paired',
    )


def run():
    _verify()
    if RESULT.exists():
        raise RuntimeError('actor-credit audit already run')
    configure_development_environment()
    lower_current_process_priority()
    with exclusive_heavy_job(ROOT, action='person-pair-actor-credit-v1'):
        torch.set_num_threads(1)
        data = json.loads(trajectory.DATA.read_text(encoding='utf-8'))
        if data.get('train_only') is not True or data['freeze_sha256'] != sha256_file(trajectory.FREEZE):
            raise RuntimeError('actor-credit data not bound to consumed training')
        positive = [row for row in data['rows'] if fit.strict_label(row)]
        if len(positive) != 23:
            raise RuntimeError('strict positive training population changed')
        by_world: dict[str, list[dict]] = defaultdict(list)
        for row in positive:
            by_world[row['world_id']].append(row)
        selected = _selected_cases(by_world)
        examples = [prior._arm_truth(births._model_example(case, case.tape))
                    for case, _ in selected]
        model, meta, _digest = source._source_model()
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device).eval().requires_grad_(False)
        logits = scoring._logits_for_examples(model, examples, device=device)
        thresholds = tuple(tuple(float(v) for v in row) for row in meta['thresholds'])
        prominence = float(meta['architecture']['peak_prominence'])
        tallies = Counter()
        by_family = Counter()
        credited_worlds = set()
        for (case, labels), example, prediction in zip(selected, examples, logits, strict=True):
            owner = all_pairs.AllPairs(run_id=example.world_id, thresholds=thresholds,
                                       peak_prominence=prominence)
            frames = scoring._calibration_frames(example)
            for index, (frame, probabilities) in enumerate(zip(
                frames, torch.sigmoid(prediction).tolist(), strict=True
            )):
                if example.endpoint_edges:
                    owner._record_support_endpoint_lifecycle(example.endpoint_edges[index])
                owner.settle_frame(frame, probabilities)
            if frames:
                owner.flush(float(frames[-1].timestamp_ms) + owner.settle_ms)
            events = settled_events_from_snapshot({'events': owner._events}, stream_id=example.world_id)
            baseline = all_pairs._score(events, example)
            for row in by_world[example.world_id]:
                key = int(row['source_edge_id']), int(row['destination_edge_id'])
                observed = owner.rows.get(key)
                if observed is None or abs(float(observed['first_available_ms']) - float(row['first_available_ms'])) > 1e-4:
                    raise RuntimeError('replay does not match frozen strict-positive pair')
                candidate = _added_event(row, example.world_id)
                metric = all_pairs._score((*events, candidate), example)
                if (metric['confusion']['tp'] - baseline['confusion']['tp'] != 1
                    or metric['confusion']['fp'] - baseline['confusion']['fp'] != 0):
                    raise RuntimeError('counterfactual event scoring changed')
                matched, _a, _b = _match_events_to_truth(
                    (*events, candidate), example.truth_events,
                    event_association_ms=scoring.DEFAULT_EVENT_ASSOCIATION_MS,
                )
                truth_actor = next((example.truth_events[truth_i].actor_id
                                    for event_i, truth_i in matched if event_i == len(events)), None)
                source_actor = probe._actor_at_snapshot(
                    labels, slot_id=row['source_slot_id'],
                    track_id=int(row['source_track_id']),
                    timestamp_ms=float(row['src_snapshot_time_ms']),
                    tolerance_ms=PROTOCOL['offline_label_nearest_tolerance_ms'],
                )
                destination_actor = probe._actor_at_snapshot(
                    labels, slot_id=row['destination_slot_id'],
                    track_id=int(row['destination_track_id']),
                    timestamp_ms=float(row['dst_snapshot_time_ms']),
                    tolerance_ms=PROTOCOL['offline_label_nearest_tolerance_ms'],
                )
                label = classify_actor_credit(source_actor, destination_actor, truth_actor)
                tallies[label] += 1
                by_family[f'{row["family"]}:{label}'] += 1
                if label == 'same_person_correct_event_credit':
                    credited_worlds.add(audit.physical_world_id(example.world_id))
        payload = {
            'schema_version': 1, 'kind': 'passage_person_pair_actor_credit_v2_result',
            'date': '2026-11-08', 'freeze_sha256': sha256_file(FREEZE),
            'worlds_replayed': len(selected), 'strict_pairs_audited': len(positive),
            'actor_credit_classification': dict(sorted(tallies.items())),
            'by_family': dict(sorted(by_family.items())),
            'true_actor_credited_physical_worlds': len(credited_worlds),
            'interpretation': ('Canonical event time matching is not proof of physical '
                               'person ownership; this offline actor-credit audit '
                               'must not feed hidden actor IDs to runtime or P065.'),
            'decision': 'diagnose_training_label_integrity_only_no_model_promotion',
            'validation_generated': False, 'independent_generated': False,
            'production_action': 'none_P065_retained',
        }
        probe._write(RESULT, payload)
        return payload


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--freeze', action='store_true')
    group.add_argument('--run', action='store_true')
    args = parser.parse_args()
    print(json.dumps(freeze() if args.freeze else run(), indent=2), flush=True)
