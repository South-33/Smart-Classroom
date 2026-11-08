"""Measure causal P065 event ownership before adding physical pair rescues.

This probe keeps P065 completely unchanged. It observes the actual support
edges and track IDs attached to *already emitted* exit events, then asks
whether the stored candidate pair was owned at its prospective rescue time.
Offline synthetic truth is used only to classify the result after the replay.

The purpose is a failure-mechanism test on consumed training worlds, not a
posthoc approval rule, classifier threshold search, or real accuracy claim.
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
from pipeline.passage.experiment.person_pair_utility import (
    all_pairs, audit, dual_task, fit, probe, trajectory,
)
from pipeline.passage.experiment.support_pair_rescue import run as prior
from pipeline.passage.training import scene_crossing as scoring
from pipeline.passage.training.resource_policy import (
    configure_development_environment, exclusive_heavy_job, lower_current_process_priority,
)
from pipeline.passage.training.source_binding import sha256_file


ROOT = probe.ROOT
FREEZE = ROOT / 'pipeline/passage/benchmark/receipts/person-pair-event-ownership-v1-freeze-20261108.json'
RESULT = ROOT / 'pipeline/passage/benchmark/receipts/person-pair-event-ownership-v1-result-20261108.json'
PROTOCOL = {
    'population': 'all_719_previously_consumed_training_candidate_pairs',
    'first_available': 'frozen_all_pairs_original_observation',
    'decision_delay_ms': 1500.0,
    'ownership_lookback_ms': 1800.0,
    'ownership_event_direction': 'exit_only',
    'event_availability': 'actual_P065_emitted_at_ms_at_or_before_pair_decision',
    'edge_ownership': 'same_source_or_destination_edge_id_in_emitted_P065_support',
    'track_ownership': 'same_camera_slot_and_local_track_id_on_same_side_and_close_event_time',
    'timestamp_alone_not_ownership': True,
    'replay': 'unchanged_P065_logits_and_all_pairs_runtime_settlement',
    'posthoc': 'classify_all_candidate_and_fixed_rejected_dual_task_selected_rows_by_strict_physical_truth',
    'reject_on_positive_ownership_conflict': True,
    'validation_generated': False, 'independent_generated': False,
    'deployment': 'none_keep_P065',
}


def _sources() -> dict[str, Path]:
    return {
        'runner': Path(__file__),
        'all_pairs_source': Path(all_pairs.__file__),
        'all_pairs_training': all_pairs.DATA,
        'dual_task_source': Path(dual_task.__file__),
        'dual_task_freeze': dual_task.FREEZE,
        'dual_task_result': dual_task.RESULT,
        'trajectory_training': trajectory.DATA,
        'world_generator': Path(probe.__file__),
        'source_checkpoint': source.SOURCE,
        'p065_scene_runtime': ROOT / 'pipeline/passage/scene_crossing.py',
    }


def freeze() -> dict[str, Any]:
    if FREEZE.exists() or RESULT.exists():
        raise RuntimeError('event ownership probe already frozen or run')
    dual_task._verify()
    receipt = {
        'schema_version': 1, 'kind': 'passage_person_pair_event_ownership_v1_freeze',
        'date': '2026-11-08', 'protocol': PROTOCOL,
        'question': ('When P065 has actually emitted a supported exit at the proposed rescue '
                     'decision time, does same-edge or same-track event ownership reject '
                     'duplicate pair proposals without hiding distinct close-double exits?'),
        'training_only': True,
        'sources': {name: sha256_file(path) for name, path in _sources().items()},
        'production_action': 'none_P065_retained',
    }
    probe._write(FREEZE, receipt)
    return receipt


def _verify() -> None:
    dual_task._verify()
    receipt = json.loads(FREEZE.read_text(encoding='utf-8'))
    if receipt['protocol'] != PROTOCOL or any(
        receipt['sources'].get(name) != sha256_file(path)
        for name, path in _sources().items()
    ):
        raise RuntimeError('event ownership probe differs from frozen inputs')


class EventLedger(all_pairs.AllPairs):
    """Listen to real P065 emissions; no decoder, support or event changes."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.event_ledger: list[dict[str, Any]] = []

    def _emit_decoded(self, **kwargs) -> None:
        super()._emit_decoded(**kwargs)
        decoded = kwargs['decoded']
        if decoded.direction != 'exit':
            return
        pair = kwargs.get('support_pair')
        source = destination = None
        if pair is not None:
            lifecycle = self._support_edge_lifecycle

            def endpoint(edge_id: int) -> dict[str, Any]:
                record = lifecycle.get(int(edge_id))
                return {
                    'edge_id': int(edge_id),
                    'slot_id': str(record.slot_id) if record else None,
                    'track_id': int(record.local_track_id) if record else None,
                }

            source, destination = endpoint(pair[1]), endpoint(pair[3])
        event = self._events[-1]
        self.event_ledger.append({
            'emitted_at_ms': float(event['emitted_at_ms']),
            'timestamp_ms': float(event['timestamp_ms']),
            'source': source, 'destination': destination,
        })


def _edge_match(row: Mapping[str, Any], event: Mapping[str, Any]) -> bool:
    return any(
        event.get(side) and int(event[side]['edge_id']) == int(row[field])
        for side, field in (('source', 'source_edge_id'),
                            ('destination', 'destination_edge_id'))
    )


def _track_match(row: Mapping[str, Any], event: Mapping[str, Any]) -> bool:
    return any(
        event.get(side)
        and event[side].get('slot_id') == row[slot_field]
        and event[side].get('track_id') == row[track_field]
        for side, slot_field, track_field in (
            ('source', 'source_slot_id', 'source_track_id'),
            ('destination', 'destination_slot_id', 'destination_track_id'),
        )
    )


def owner_at_decision(row: Mapping[str, Any], ledger: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Only emitted events can own a candidate. Time alone never establishes identity."""
    decision_ms = float(row['first_available_ms']) + PROTOCOL['decision_delay_ms']
    plausible = [
        event for event in ledger
        if float(event['emitted_at_ms']) <= decision_ms + 1e-6
        and abs(float(event['timestamp_ms']) - float(row['event_time_ms']))
        <= PROTOCOL['ownership_lookback_ms']
    ]
    edge = any(_edge_match(row, event) for event in plausible)
    track = any(_track_match(row, event) for event in plausible)
    return {
        'owned_same_edge': edge,
        'owned_same_track': track,
        'owned_same_edge_or_track': edge or track,
        'near_p065_exit_count': len(plausible),
        'decision_ms': decision_ms,
    }


def _case_id(case) -> str:
    base = str(case.item.world.world_id)
    return f'{base}:echo_{case.family.rsplit("_", 1)[-1]}' if case.family.startswith('echo_') else base


def _replay_ledgers(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    by_world: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_world[str(row['world_id'])].append(row)
    cases, _population = probe._cases()
    selected = [(case, labels) for case, labels in cases if _case_id(case) in by_world]
    if len(selected) != len(by_world):
        raise RuntimeError('cannot reproduce all frozen training worlds')
    examples = [prior._arm_truth(births._model_example(case, case.tape))
                for case, _labels in selected]
    model, meta, _digest = source._source_model()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device).eval().requires_grad_(False)
    logits = scoring._logits_for_examples(model, examples, device=device)
    thresholds = tuple(tuple(float(v) for v in row) for row in meta['thresholds'])
    prominence = float(meta['architecture']['peak_prominence'])
    ledgers: dict[str, list[dict[str, Any]]] = {}
    for (case, _labels), example, prediction in zip(selected, examples, logits, strict=True):
        owner = EventLedger(run_id=example.world_id, thresholds=thresholds,
                            peak_prominence=prominence)
        frames = scoring._calibration_frames(example)
        for index, (frame, probabilities) in enumerate(
            zip(frames, torch.sigmoid(prediction).tolist(), strict=True)
        ):
            if example.endpoint_edges:
                owner._record_support_endpoint_lifecycle(example.endpoint_edges[index])
            owner.settle_frame(frame, probabilities)
        if frames:
            owner.flush(float(frames[-1].timestamp_ms) + owner.settle_ms)
        # Verify replay actually produces identical candidate edge identities;
        # a changed simulator or runtime invalidates the ownership analysis.
        for row in by_world[example.world_id]:
            key = int(row['source_edge_id']), int(row['destination_edge_id'])
            observed = owner.rows.get(key)
            if observed is None or abs(float(observed['first_available_ms'])
                                       - float(row['first_available_ms'])) > 1e-4:
                raise RuntimeError('P065 replay cannot match a frozen candidate')
        ledgers[example.world_id] = owner.event_ledger
    return ledgers


def _fixed_dual_selected(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Reproduce, but do not refit or retune, rejected dual-task selections."""
    original = json.loads(dual_task.RESULT.read_text(encoding='utf-8'))
    x = torch.tensor([row['trajectory_features'] for row in rows], dtype=torch.float32)
    identity = torch.tensor([float(row['ownership'] == 'same_actor') for row in rows])
    target = torch.tensor([float(fit.strict_label(row)) for row in rows])
    folds = fit.assign_folds(rows)
    captured: list[int] = []
    saved = trajectory._choose_one_to_one

    def record(items, scores):
        selected = saved(items, scores)
        captured.extend(selected)
        return selected

    trajectory._choose_one_to_one = record
    try:
        for seed_row in original['evaluations']:
            for frozen_fold in seed_row['folds']:
                check = dual_task._one_fold(rows, x, identity, target, folds,
                                            holdout=frozen_fold['fold'],
                                            seed=seed_row['seed'])
                if check != frozen_fold:
                    raise RuntimeError('dual task selection cannot be reproduced')
    finally:
        trajectory._choose_one_to_one = saved
    return [rows[index] for index in captured]


def summarize(rows: list[dict[str, Any]], ledgers) -> dict[str, Any]:
    counts = Counter()
    family = Counter()
    for row in rows:
        owned = owner_at_decision(row, ledgers[str(row['world_id'])])
        if fit.strict_label(row):
            category = 'strict_extra_exit'
        elif row['ownership'] == 'different_actors':
            category = 'different_person_pair'
        elif row['physical_exit'] is True:
            category = 'same_person_exit_not_additional'
        else:
            category = 'same_person_no_physical_exit'
        counts[f'{category}:count'] += 1
        for gate in ('owned_same_edge', 'owned_same_track', 'owned_same_edge_or_track'):
            counts[f'{category}:{gate}'] += int(owned[gate])
        if category == 'strict_extra_exit':
            family[f'{row["family"]}:total'] += 1
            family[f'{row["family"]}:wrongly_owned_by_track'] += int(owned['owned_same_edge_or_track'])
    return {'counts': dict(sorted(counts.items())), 'protected_true_exit_family': dict(sorted(family.items()))}


def run() -> dict[str, Any]:
    _verify()
    if RESULT.exists():
        raise RuntimeError('ownership probe already run')
    configure_development_environment()
    lower_current_process_priority()
    with exclusive_heavy_job(ROOT, action='person-pair-event-ownership-v1'):
        torch.set_num_threads(1)
        data = json.loads(trajectory.DATA.read_text(encoding='utf-8'))
        if data.get('train_only') is not True or data['freeze_sha256'] != sha256_file(trajectory.FREEZE):
            raise RuntimeError('training pair source not bound')
        rows = data['rows']
        ledgers = _replay_ledgers(rows)
        picked = _fixed_dual_selected(rows)
        receipt = {
            'schema_version': 1, 'kind': 'passage_person_pair_event_ownership_v1_result',
            'date': '2026-11-08', 'freeze_sha256': sha256_file(FREEZE),
            'training_data_sha256': sha256_file(trajectory.DATA),
            'worlds_replayed': len(ledgers),
            'all_frozen_training_pairs': summarize(rows, ledgers),
            'original_rejected_dual_task_selected_pairs': summarize(picked, ledgers),
            'selected_count': len(picked),
            'event_sources': 'P065_neural_runtime_unmodified_support_events',
            'interpretation_limit': ('Only exact edge or camera-local track-ID ownership with '
                                     'P065 events published by the candidate decision can be '
                                     'detected. No synthetic actor labels used in ownership.'),
            'decision': 'training_only_ownership_diagnostic_not_model_promotion',
            'validation_generated': False, 'independent_generated': False,
            'production_action': 'none_P065_retained',
        }
        probe._write(RESULT, receipt)
        return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--freeze', action='store_true')
    group.add_argument('--run', action='store_true')
    args = parser.parse_args()
    print(json.dumps(freeze() if args.freeze else run(), indent=2), flush=True)
