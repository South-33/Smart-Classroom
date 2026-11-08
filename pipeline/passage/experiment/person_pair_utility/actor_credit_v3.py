"""New training-only Passage pair population with correct person-event credit.

P065 is a frozen, unchanged teacher. Build independent synthetic *training*
worlds with close double exits and confusable multi-person crossings. Observe
causal support edges before P065 ownership vetoes. Assign a counterfactual
extra event's canonical match to the *same* physical person as its edges using
offline truth only. Refuse classifier training until the predeclared person-
credit gate passes. Never open validation/independent or run on the Jetson.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any, Iterator, Mapping

import torch

from pipeline.passage.experiment.auxiliary_relation_event_path import run as source
from pipeline.passage.experiment.causal_token_echo import run as births
from pipeline.passage.experiment.harness.person_credit_gate import (
    PersonCreditContract, audit_person_credit_rows,
)
from pipeline.passage.experiment.post_crossing_detector_echo import run as echo
from pipeline.passage.experiment.person_pair_utility import (
    all_pairs, audit, fit, probe,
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
from pipeline.passage.training.train import (
    _match_events_to_truth, _truth_events, samples_for_world,
)


ROOT = probe.ROOT
FREEZE = ROOT / 'pipeline/passage/benchmark/receipts/person-pair-actor-credit-v3-train-freeze-20261108.json'
RESULT = ROOT / 'pipeline/passage/benchmark/receipts/person-pair-actor-credit-v3-train-result-20261108.json'
DATA = ROOT / 'pipeline/passage/experiment/person_pair_utility/output/actor-credit-v3-train-pairs.json'
CREDIT = ROOT / 'pipeline/passage/experiment/person_pair_utility/output/actor-credit-v3-train-offline-credit.json'
TRAIN_PREFIX = 'person-pair-credit-v3-train'

CONTRACT = PersonCreditContract(training_world_prefix=TRAIN_PREFIX)
PROTOCOL = {
    'source': 'fresh_synthetic_training_only_no_prior_training_validation_or_independent_worlds',
    'world_prefix': TRAIN_PREFIX,
    'local_generator_world_count': 960,
    'local_split': f'{TRAIN_PREFIX}-local',
    'local_seed': 2026141501,
    'local_select_predata_pattern': 'local_double_exit_only',
    'local_arms': ['clean', 'ghost'],
    'ghost_frames': 2,
    'destination_rebirth': False,
    'multi_generator_world_count': 256,
    'multi_split': f'{TRAIN_PREFIX}-multi_crossing',
    'multi_seed': 2026141502,
    'p065': 'original_frozen_P065_unmodified',
    'pair_proposals': 'all_birth_backed_causal_support_pairs_before_P065_consumption_veto',
    'counterfactual': 'one_additional_exit_at_first_available_plus_1500ms_per_pair',
    'credit': 'canonical_new_true_positive_must_match_source_and_destination_physical_actor',
    'credit_tolerance_ms': 175.0,
    'strict_positive_definition': 'fit.strict_label_followed_by_actor_credit_gate',
    'minimum_verified_actor_pairs': CONTRACT.minimum_correct_actor_pairs,
    'minimum_actor_worlds': CONTRACT.minimum_correct_actor_worlds,
    'minimum_close_double_worlds': CONTRACT.minimum_correct_close_double_worlds,
    'minimum_multi_person_negative_worlds': CONTRACT.minimum_multi_person_negative_worlds,
    'no_unresolved_actor_credit': True,
    'real_video_used': False,
    'validation_generated': False,
    'independent_generated': False,
    'training_if_gate_fails': 'forbidden',
    'production_action': 'none_P065_retained',
}


def _sources() -> dict[str, Path]:
    return {
        'runner': Path(__file__),
        'p065_checkpoint': source.SOURCE,
        'p065_runtime': ROOT / 'pipeline/passage/scene_crossing.py',
        'all_pairs': Path(all_pairs.__file__),
        'offline_actor_labeler': Path(probe.__file__),
        'strict_label': Path(fit.__file__),
        'pretraining_gate': ROOT / 'pipeline/passage/experiment/harness/person_credit_gate.py',
        'world_generator': ROOT / 'pipeline/passage/training/crowded_worlds.py',
        'synthetic_features': ROOT / 'pipeline/passage/training/train.py',
        'runtime_tape': ROOT / 'pipeline/passage/training/runtime_tape.py',
        'p065_inputs': ROOT / 'pipeline/passage/training/scene_crossing.py',
        'echo_injection': Path(echo.__file__),
        'case_conversion': Path(births.__file__),
        'arm_truth': Path(prior.__file__),
    }


def freeze() -> dict[str, Any]:
    if any(path.exists() for path in (FREEZE, RESULT, DATA, CREDIT)):
        raise RuntimeError('actor-credit v3 population already frozen or generated')
    payload = {
        'schema_version': 1,
        'kind': 'passage_person_pair_actor_credit_v3_train_freeze',
        'date': '2026-11-08',
        'question': ('Can a NEW fixed training population supply enough correctly '
                     'credited extra exits, including close doubles, for a future '
                     'person-instance event model?'),
        'protocol': PROTOCOL,
        'sources': {name: sha256_file(path) for name, path in _sources().items()},
        'consumed_data_excluded': True,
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
        raise RuntimeError('frozen v3 training source or protocol changed')


def _cases() -> Iterator[tuple[births.Case, Any]]:
    """Fixed predata physical-world selection, never filtered by P065 output."""
    for world in generate_local_multiplicity_worlds(
        PROTOCOL['local_generator_world_count'],
        split=PROTOCOL['local_split'],
        base_seed=PROTOCOL['local_seed'],
    ):
        if world.pattern != PROTOCOL['local_select_predata_pattern']:
            continue
        item = CurriculumWorld(family=world.pattern, world=world)
        built = samples_for_world(item, retain_scorer_labels=True,
                                  start_observe_seconds=1.0)
        if built.tape is None:
            raise RuntimeError('missing fixed synthetic close-double source tape')
        actor = next((event.actor_id for event in _truth_events(item)
                      if event.direction == 'exit'), None)
        if actor is None:
            raise RuntimeError('close double world has no exit truth')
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
        # Intervention-eligibility is based only on source detector labels,
        # never whether P065 found a crossing or a rescue helped the score.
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
            raise RuntimeError('missing fixed synthetic multi-person source tape')
        yield (births.Case(item, built.tape,
                           frozenset(built.observable_event_keys), 'multi_crossing'),
               built.scorer_labels)


def _counterfactual_event(row: Mapping[str, Any], world_id: str) -> SettledEvent:
    return SettledEvent(
        stream_id=world_id, direction='exit',
        emitted_at_ms=float(row['first_available_ms']) + all_pairs.PROTOCOL['candidate_event_delay_ms'],
        evidence_ids=(f'hypothesis:{row["source_edge_id"]}:{row["destination_edge_id"]}',),
        evidence_timestamps_ms=(float(row['event_time_ms']),),
        settlement='paired',
    )


def _credit(annotated: Mapping[str, Any], labels: Any, events: tuple,
            example: scoring.SceneCrossingExample) -> dict[str, Any]:
    """Read hidden actor truth only *after* canonical counterfactual scoring."""
    candidate = _counterfactual_event(annotated, example.world_id)
    matches, _unused_events, _unused_truths = _match_events_to_truth(
        (*events, candidate), example.truth_events,
        event_association_ms=scoring.DEFAULT_EVENT_ASSOCIATION_MS,
    )
    credited = next((example.truth_events[truth_index].actor_id
                     for event_index, truth_index in matches
                     if event_index == len(events)), None)
    tolerance = PROTOCOL['credit_tolerance_ms']
    source_actor = probe._actor_at_snapshot(
        labels, slot_id=annotated['source_slot_id'],
        track_id=int(annotated['source_track_id']),
        timestamp_ms=float(annotated['src_snapshot_time_ms']), tolerance_ms=tolerance,
    )
    destination_actor = probe._actor_at_snapshot(
        labels, slot_id=annotated['destination_slot_id'],
        track_id=int(annotated['destination_track_id']),
        timestamp_ms=float(annotated['dst_snapshot_time_ms']), tolerance_ms=tolerance,
    )
    return {
        'world_id': example.world_id,
        'source_edge_id': int(annotated['source_edge_id']),
        'destination_edge_id': int(annotated['destination_edge_id']),
        'source_actor_id': source_actor,
        'destination_actor_id': destination_actor,
        'matched_truth_actor_id': credited,
    }


def _one_case(case: births.Case, labels, model, device, thresholds, prominence):
    example = prior._arm_truth(births._model_example(case, case.tape))
    prediction = scoring._logits_for_examples(model, [example], device=device)[0]
    owner = all_pairs.AllPairs(run_id=example.world_id, thresholds=thresholds,
                               peak_prominence=prominence)
    frames = scoring._calibration_frames(example)
    for index, (frame, probability) in enumerate(
        zip(frames, torch.sigmoid(prediction).tolist(), strict=True)
    ):
        if example.endpoint_edges:
            owner._record_support_endpoint_lifecycle(example.endpoint_edges[index])
        owner.settle_frame(frame, probability)
    if frames:
        owner.flush(float(frames[-1].timestamp_ms) + owner.settle_ms)
    events = settled_events_from_snapshot({'events': list(owner._events)},
                                          stream_id=example.world_id)
    baseline = all_pairs._score(events, example)
    rows = []
    credits = []
    for row in owner.rows.values():
        annotated = probe._annotate(row, labels, example.truth_events)
        annotated['already_p065_supported_pair'] = (
            row['source_edge_id'], row['destination_edge_id']
        ) in owner.p065_supported_pairs
        delta, useful = all_pairs._event_utility(annotated, events, example, baseline)
        annotated.update(world_id=example.world_id, family=example.family,
                         event_delta=delta, event_utility_positive=useful)
        rows.append(annotated)
        if fit.strict_label(annotated):
            credits.append(_credit(annotated, labels, events, example))
    return rows, credits


def run() -> dict[str, Any]:
    _verify()
    if any(path.exists() for path in (RESULT, DATA, CREDIT)):
        raise RuntimeError('v3 training population already generated')
    configure_development_environment()
    lower_current_process_priority()
    with exclusive_heavy_job(ROOT, action='person-pair-actor-credit-v3-new-train'):
        torch.set_num_threads(1)
        model, meta, digest = source._source_model()
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device).eval().requires_grad_(False)
        thresholds = tuple(tuple(float(value) for value in line)
                           for line in meta['thresholds'])
        prominence = float(meta['architecture']['peak_prominence'])
        rows: list[dict[str, Any]] = []
        credits: list[dict[str, Any]] = []
        world_ids: set[str] = set()
        world_families = Counter()
        by_arm = Counter()
        for index, (case, labels) in enumerate(_cases(), start=1):
            if case.item.world.world_id not in world_ids:
                world_ids.add(case.item.world.world_id)
                world_families[case.item.family] += 1
            sample_rows, sample_credit = _one_case(
                case, labels, model, device, thresholds, prominence,
            )
            rows.extend(sample_rows)
            credits.extend(sample_credit)
            by_arm[case.family] += 1
            if index % 32 == 0:
                print(json.dumps({
                    'phase': 'new_actor_credit_training_progress',
                    'completed_cases': index, 'distinct_worlds': len(world_ids),
                    'pairs': len(rows), 'canonical_positive_pairs': len(credits),
                    'device': device.type,
                }), flush=True)
        if not rows or not credits:
            raise RuntimeError('new training population has no pair supervision')
        report, labels = audit_person_credit_rows(rows, credits, contract=CONTRACT)
        if sum(labels) != report['counts']['verified_correct_actor_pairs']:
            raise RuntimeError('actor-correct train targets do not match credit report')
        probe._write(DATA, {
            'schema_version': 1, 'train_only': True,
            'freeze_sha256': sha256_file(FREEZE), 'rows': rows,
        })
        probe._write(CREDIT, {
            'schema_version': 1, 'train_only': True,
            'freeze_sha256': sha256_file(FREEZE), 'credit_rows': credits,
            'offline_truth_only_do_not_use_as_features': True,
        })
        result = {
            'schema_version': 1,
            'kind': 'passage_person_pair_actor_credit_v3_train_result',
            'date': '2026-11-08', 'freeze_sha256': sha256_file(FREEZE),
            'p065_source_sha256': digest,
            'new_physical_worlds': len(world_ids),
            'worlds_by_family': dict(sorted(world_families.items())),
            'cases_by_arm': dict(sorted(by_arm.items())),
            'gate': report,
            'train_data_sha256': sha256_file(DATA),
            'offline_credit_sha256': sha256_file(CREDIT),
            'decision': ('qualified_new_training_population_no_model_yet'
                         if report['qualified_for_training'] else
                         'new_training_population_underpowered_do_not_train'),
            'no_validation_or_independent_opened': True,
            'production_action': 'none_P065_retained',
            'limitation': ('This is new synthetic TRAIN supervision only; neither '
                           'model precision nor real recall is verified.'),
        }
        probe._write(RESULT, result)
        _verify()
        return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--freeze', action='store_true')
    group.add_argument('--run', action='store_true')
    args = parser.parse_args()
    print(json.dumps(freeze() if args.freeze else run(), indent=2), flush=True)
