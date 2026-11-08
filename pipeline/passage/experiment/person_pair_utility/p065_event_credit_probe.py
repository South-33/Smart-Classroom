"""Read-only P065 event ownership audit on fixed synthetic training worlds.

Earlier pair models saw only counts/ages of existing P065 events. P065 already
publishes runtime-visible source/arrival track evidence for a supported event.
This audit determines how often those two tracks belong to the truth actor
credited by the canonical anonymous matcher. Actor IDs are used solely in the
offline audit, never inference or future runtime features.

The cohort is fixed by *generator indices*, before any P065 outcomes: first
72 v4 local training worlds (only physical double exits, both intervention
arms when source-eligible) and first 18 v4 multi-crossing training worlds.
No new synthetic train/validation/independent world or real truth is created.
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
    actor_credit_v4 as v4, all_pairs, probe,
)
from pipeline.passage.experiment.support_pair_rescue import run as prior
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
from pipeline.passage.training.train import (
    _match_events_to_truth, _truth_events, samples_for_world,
)


ROOT = probe.ROOT
FREEZE = ROOT / 'pipeline/passage/benchmark/receipts/p065-event-person-credit-v1-freeze-20261108.json'
RESULT = ROOT / 'pipeline/passage/benchmark/receipts/p065-event-person-credit-v1-result-20261108.json'

PROTOCOL = {
    'data': 'only_unchanged_v4_frozen_synthetic_training_worlds',
    'local_generator_prefix_count': 72,
    'local_predata_pattern': 'local_double_exit',
    'arms': ['clean', 'ghost'],
    'multi_generator_prefix_count': 18,
    'event_source': 'P065_original_source_and_arrival_track_evidence',
    'actor_label_method': 'nearest_unambiguous_offline_175ms_scorer_tracks',
    'canonical_match': 'unchanged_P065_direction_time_3000ms',
    'parity': 'require_exact_v4_training_pair_ids_and_first_available_ms',
    'selection': 'fixed_generator_prefix_not_selected_by_any_model_result',
    'read_only': True,
    'validation_generated': False, 'independent_generated': False,
    'production_action': 'none_P065_retained',
}


def _sources() -> dict[str, Path]:
    return {
        'runner': Path(__file__),
        'v4_generator': Path(v4.__file__),
        'v4_freeze': v4.FREEZE,
        'v4_data': v4.DATA,
        'p065_model': source.SOURCE,
        'p065_settler': ROOT / 'pipeline/passage/scene_crossing.py',
        'all_pair_replay': Path(all_pairs.__file__),
        'synthetic_labels': Path(probe.__file__),
        'original_scorer': ROOT / 'pipeline/passage/training/train.py',
        'echo_injector': Path(echo.__file__),
    }


def freeze() -> dict[str, Any]:
    if FREEZE.exists() or RESULT.exists():
        raise RuntimeError('P065 event person-credit probe already frozen or run')
    payload = {
        'schema_version': 1, 'kind': 'passage_p065_event_person_credit_v1_freeze',
        'date': '2026-11-08',
        'question': ('Does existing P065 source/arrival event evidence identify '
                     'the actual person whose crossing its anonymous time scorer credits?'),
        'protocol': PROTOCOL,
        'sources': {name: sha256_file(path) for name, path in _sources().items()},
        'production_action': 'none_P065_retained',
    }
    probe._write(FREEZE, payload)
    return payload


def _verify() -> None:
    receipt = json.loads(FREEZE.read_text(encoding='utf-8'))
    if receipt['protocol'] != PROTOCOL or any(
        receipt['sources'].get(name) != sha256_file(path)
        for name, path in _sources().items()
    ):
        raise RuntimeError('P065 event person-credit probe changed its frozen inputs')


def classify_event_actor_credit(source_actor: str | None,
                                arrival_actor: str | None,
                                canonically_matched_actor: str | None) -> str:
    if canonically_matched_actor is None:
        return 'anonymous_unmatched_event'
    if source_actor is None or arrival_actor is None:
        return 'missing_or_ambiguous_support_actor'
    if source_actor != arrival_actor:
        return 'cross_person_support_tracks'
    if source_actor != canonically_matched_actor:
        return 'wrong_person_canonical_credit'
    return 'supported_same_person_true_event'


def _cases():
    for world in generate_local_multiplicity_worlds(
        PROTOCOL['local_generator_prefix_count'], split=v4.PROTOCOL['local_split'],
        base_seed=v4.PROTOCOL['local_seed'],
    ):
        if world.pattern != PROTOCOL['local_predata_pattern']:
            continue
        item = CurriculumWorld(family=world.pattern, world=world)
        built = samples_for_world(item, retain_scorer_labels=True,
                                  start_observe_seconds=1.0)
        if built.tape is None:
            raise RuntimeError('missing local source tape')
        actor = next((event.actor_id for event in _truth_events(item)
                      if event.direction == 'exit'), None)
        if actor is None:
            raise RuntimeError('local double exit without a physical exit')
        destination = actor
        if not any(row.get('actor_id') == actor and row.get('camera_role') == 'outside'
                   for row in built.scorer_labels):
            destination = next((person.actor_id for person in world.actors
                                if person.scenario == 'hall_passby'), '')
        ghost, meta = echo._inject(
            built.tape, built.scorer_labels, actor=actor,
            destination_actor=destination, echo_frames=v4.PROTOCOL['ghost_frames'],
            destination_rebirth=v4.PROTOCOL['destination_rebirth'],
        )
        if int(meta.get('ghost_frames', 0)) != v4.PROTOCOL['ghost_frames']:
            continue
        observable = frozenset(built.observable_event_keys)
        for arm, tape in (('clean', built.tape), ('ghost', ghost)):
            yield births.Case(item, tape, observable,
                              f'echo_{world.pattern}_{arm}'), built.scorer_labels
    for world in generate_multi_crossing_worlds(
        PROTOCOL['multi_generator_prefix_count'], split=v4.PROTOCOL['multi_split'],
        base_seed=v4.PROTOCOL['multi_seed'],
    ):
        item = CurriculumWorld(family='multi_crossing', world=world)
        built = samples_for_world(item, retain_scorer_labels=True,
                                  start_observe_seconds=1.0)
        if built.tape is None:
            raise RuntimeError('missing multi-person source tape')
        yield births.Case(item, built.tape,
                          frozenset(built.observable_event_keys), 'multi_crossing'), built.scorer_labels


def _supported_actor(endpoint: Mapping[str, Any] | None, labels) -> str | None:
    if endpoint is None or not all(
        field in endpoint for field in ('slot_id', 'track_id', 'evidence_timestamp_ms')
    ):
        return None
    return probe._actor_at_snapshot(
        labels, slot_id=str(endpoint['slot_id']),
        track_id=int(endpoint['track_id']),
        timestamp_ms=float(endpoint['evidence_timestamp_ms']),
        tolerance_ms=175.0,
    )


def _one_case(case, labels, model, device, thresholds, prominence, expected_rows):
    example = prior._arm_truth(births._model_example(case, case.tape))
    prediction = scoring._logits_for_examples(model, [example], device=device)[0]
    owner = all_pairs.AllPairs(run_id=example.world_id,
                               thresholds=thresholds, peak_prominence=prominence)
    frames = scoring._calibration_frames(example)
    for index, (frame, probabilities) in enumerate(
        zip(frames, torch.sigmoid(prediction).tolist(), strict=True)
    ):
        if example.endpoint_edges:
            owner._record_support_endpoint_lifecycle(example.endpoint_edges[index])
        owner.settle_frame(frame, probabilities)
    if frames:
        owner.flush(float(frames[-1].timestamp_ms) + owner.settle_ms)
    # v4 stores only scenes with at least one candidate pair. An entirely
    # empty pair graph is valid and must still contribute P065 event evidence.
    original_rows = expected_rows.get(example.world_id, {})
    if set(original_rows) != set(owner.rows) or any(
        abs(float(original_rows[key]) - float(owner.rows[key]['first_available_ms'])) > 1e-4
        for key in original_rows
    ):
        raise RuntimeError('P065 event replay differs from frozen v4 pair tape')
    events = settled_events_from_snapshot({'events': list(owner._events)},
                                          stream_id=example.world_id)
    match, _unmatched_events, _unmatched_truths = _match_events_to_truth(
        events, example.truth_events,
        event_association_ms=scoring.DEFAULT_EVENT_ASSOCIATION_MS,
    )
    truth_by_event = {event_index: example.truth_events[truth_index].actor_id
                      for event_index, truth_index in match}
    counts = Counter()
    complete_supported = 0
    for index, payload in enumerate(owner._events):
        source_actor = _supported_actor(payload.get('source'), labels)
        arrival_actor = _supported_actor(payload.get('arrival'), labels)
        if source_actor is not None and arrival_actor is not None:
            complete_supported += 1
        outcome = classify_event_actor_credit(
            source_actor, arrival_actor, truth_by_event.get(index),
        )
        counts[outcome] += 1
    return {
        'case_id': example.world_id,
        'family': example.family,
        'truth_crossings': len(example.truth_events),
        'baseline_events': len(events),
        'baseline_canonical_truth_matches': len(match),
        'events_with_both_support_actors_resolved': complete_supported,
        'actor_credit_outcomes': dict(sorted(counts.items())),
    }


def run() -> dict[str, Any]:
    _verify()
    if RESULT.exists():
        raise RuntimeError('P065 person-credit event probe already run')
    configure_development_environment()
    lower_current_process_priority()
    with exclusive_heavy_job(ROOT, action='p065-event-person-credit-v1'):
        torch.set_num_threads(1)
        data = json.loads(v4.DATA.read_text(encoding='utf-8'))
        if data.get('train_only') is not True or data['freeze_sha256'] != sha256_file(v4.FREEZE):
            raise RuntimeError('not the original frozen v4 training data')
        by_world: dict[str, dict[tuple[int, int], float]] = defaultdict(dict)
        for row in data['rows']:
            by_world[row['world_id']][
                (int(row['source_edge_id']), int(row['destination_edge_id']))
            ] = float(row['first_available_ms'])
        model, meta, digest = source._source_model()
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device).eval().requires_grad_(False)
        thresholds = tuple(tuple(float(v) for v in row) for row in meta['thresholds'])
        prominence = float(meta['architecture']['peak_prominence'])
        details = []
        for case, labels in _cases():
            details.append(_one_case(case, labels, model, device,
                                     thresholds, prominence, by_world))
        totals = Counter()
        by_family: dict[str, Counter] = defaultdict(Counter)
        for row in details:
            for key in ('truth_crossings', 'baseline_events',
                        'baseline_canonical_truth_matches',
                        'events_with_both_support_actors_resolved'):
                totals[key] += row[key]
                by_family[row['family']][key] += row[key]
            for name, value in row['actor_credit_outcomes'].items():
                totals[name] += value
                by_family[row['family']][name] += value
        if not details or totals['baseline_events'] != sum(
            totals[name] for name in (
                'anonymous_unmatched_event', 'missing_or_ambiguous_support_actor',
                'cross_person_support_tracks', 'wrong_person_canonical_credit',
                'supported_same_person_true_event',
            )
        ):
            raise RuntimeError('P065 event accounting is incomplete')
        result = {
            'schema_version': 1, 'kind': 'passage_p065_event_person_credit_v1_result',
            'date': '2026-11-08', 'freeze_sha256': sha256_file(FREEZE),
            'source_p065_sha256': digest,
            'worlds_replayed': len(details),
            'summary': dict(sorted(totals.items())),
            'by_family': {family: dict(sorted(value.items()))
                          for family, value in sorted(by_family.items())},
            'cases': details,
            'interpretation': ('Existing P065 event source/arrival payload is a '
                               'runtime-causal candidate for explicit event '
                               'ownership. Anonymous canonical time matches '
                               'must not be treated as identity proof.'),
            'no_new_validation_or_independent': True,
            'production_action': 'none_P065_retained',
        }
        probe._write(RESULT, result)
        _verify()
        return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--freeze', action='store_true')
    actions.add_argument('--run', action='store_true')
    args = parser.parse_args()
    print(json.dumps(freeze() if args.freeze else run(), indent=2), flush=True)
