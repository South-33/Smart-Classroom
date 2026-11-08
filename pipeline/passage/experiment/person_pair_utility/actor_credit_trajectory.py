"""One fixed trajectory-representation trial on the new actor-correct data.

The new endpoint ranker failed with false proposals. Keep its exact grouped
folds, optimizer, seeds, positive definitions and thresholding; only replace
the 19 endpoint features with the previously preregistered causal 750 ms
destination continuation, 1.5 s source history and anonymous pose geometry.
This is still synthetic training screening, never a deployment result.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any, Mapping

import torch

from pipeline.passage.experiment.harness.person_credit_gate import audit_person_credit_rows
from pipeline.passage.experiment.person_pair_utility import (
    actor_credit_ranker as baseline, actor_credit_v4 as v4,
    probe, trajectory,
)
from pipeline.passage.training.resource_policy import (
    configure_development_environment, exclusive_heavy_job, lower_current_process_priority,
)
from pipeline.passage.training.source_binding import sha256_file


ROOT = probe.ROOT
FREEZE = ROOT / 'pipeline/passage/benchmark/receipts/person-pair-actor-credit-trajectory-v1-freeze-20261108.json'
RESULT = ROOT / 'pipeline/passage/benchmark/receipts/person-pair-actor-credit-trajectory-v1-result-20261108.json'
DATA = ROOT / 'pipeline/passage/experiment/person_pair_utility/output/actor-credit-v4-trajectory-features.json'

PROTOCOL = {
    'population': 'identical_frozen_v4_qualified_synthetic_train_worlds',
    'hypothesis': 'fixed_trajectory_appearance_and_track_persistence_may_separate_close_people',
    'causal_features': list(trajectory.FEATURE_NAMES),
    'source_history_ms': 1500.0,
    'destination_continuation_ms': 750.0,
    'trajectory_source': 'original_rejected_trajectory_features_unchanged',
    'comparison': 'endpoint_ranker_v1_same_seed_world_folds_optimizer_eligibility_gate',
    'seeds': list(baseline.PROTOCOL['seeds']),
    'folds': baseline.PROTOCOL['folds'],
    'steps': baseline.PROTOCOL['steps'],
    'learning_rate': baseline.PROTOCOL['learning_rate'],
    'weight_decay': baseline.PROTOCOL['weight_decay'],
    'model': baseline.PROTOCOL['model'],
    'threshold': baseline.PROTOCOL['decision_threshold'],
    'selected_false_pairs_per_seed_max': baseline.PROTOCOL['selected_false_pairs_per_seed_max'],
    'selected_actor_correct_true_pairs_per_seed_min': baseline.PROTOCOL['selected_actor_correct_true_pairs_per_seed_min'],
    'selected_distinct_true_physical_worlds_per_seed_min': baseline.PROTOCOL['selected_distinct_true_physical_worlds_per_seed_min'],
    'selected_close_double_pairs_per_seed_min': baseline.PROTOCOL['selected_close_double_pairs_per_seed_min'],
    'passing_seeds_min': baseline.PROTOCOL['passing_seeds_min'],
    'new_validation_or_independent_generated': False,
    'deployment': 'none_P065_retained',
}


def _sources() -> dict[str, Path]:
    return {
        'runner': Path(__file__),
        'v4_freeze': v4.FREEZE,
        'v4_training_result': v4.RESULT,
        'v4_raw_training_pairs': v4.DATA,
        'v4_offline_credit': v4.CREDIT,
        'v4_world_generator': Path(v4.__file__),
        'trajectory_feature_source': Path(trajectory.__file__),
        'endpoint_comparison_runner': Path(baseline.__file__),
        'endpoint_comparison_freeze': baseline.FREEZE,
        'endpoint_comparison_result': baseline.RESULT,
        'pretraining_gate': ROOT / 'pipeline/passage/experiment/harness/person_credit_gate.py',
        'p065_checkpoint': ROOT / 'pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt',
    }


def freeze() -> dict[str, Any]:
    if any(path.exists() for path in (FREEZE, RESULT, DATA)):
        raise RuntimeError('trajectory representation trial already frozen or generated')
    if json.loads(v4.RESULT.read_text(encoding='utf-8'))['gate']['qualified_for_training'] is not True:
        raise RuntimeError('v4 training population was not qualified')
    if json.loads(baseline.RESULT.read_text(encoding='utf-8'))['decision'] != 'reject_actor_correct_pair_ranker_before_validation':
        raise RuntimeError('source endpoint failure is not the expected baseline')
    payload = {
        'schema_version': 1,
        'kind': 'passage_actor_credit_trajectory_v1_freeze',
        'date': '2026-11-08',
        'protocol': PROTOCOL,
        'question': ('Do fixed causal trajectory and pose features improve '
                     'cross-person event utility after correcting source event labels?'),
        'sources': {name: sha256_file(path) for name, path in _sources().items()},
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
        raise RuntimeError('frozen causal trajectory representation or data changed')


def _case_world_id(case) -> str:
    base = str(case.item.world.world_id)
    return (f'{base}:echo_{case.family.rsplit("_", 1)[-1]}'
            if case.family.startswith('echo_') else base)


def _features(rows: list[dict]) -> list[list[float]]:
    """Rebuild only frozen training tapes. No model scoring or labels read."""
    by_world: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_world[row['world_id']].append(row)
    computed: dict[tuple[str, int, int], list[float]] = {}
    visited: set[str] = set()
    cases = 0
    for case, _unused_labels in v4._cases():
        world_id = _case_world_id(case)
        if world_id not in by_world:
            continue
        if world_id in visited:
            raise RuntimeError('duplicate train world in fixed physical generator')
        visited.add(world_id)
        tracks = trajectory._tracks(case.tape)
        for row in by_world[world_id]:
            key = (world_id, int(row['source_edge_id']), int(row['destination_edge_id']))
            if key in computed:
                raise RuntimeError('duplicate source/destination pair in new cohort')
            computed[key] = trajectory.causal_trajectory_features(row, tracks)
        cases += 1
        if cases % 48 == 0:
            print(json.dumps({'phase': 'causal_trajectory_train_features',
                              'cases': cases, 'rows': len(computed)}), flush=True)
    if set(by_world) != visited or len(computed) != len(rows):
        raise RuntimeError('not all frozen v4 training pairs were reconstructed')
    return [computed[(row['world_id'], int(row['source_edge_id']),
                      int(row['destination_edge_id']))] for row in rows]


def run() -> dict[str, Any]:
    _verify()
    if RESULT.exists() or DATA.exists():
        raise RuntimeError('trajectory trial already run')
    configure_development_environment()
    lower_current_process_priority()
    with exclusive_heavy_job(ROOT, action='actor-credit-v4-causal-trajectory'):
        torch.set_num_threads(1)
        data = json.loads(v4.DATA.read_text(encoding='utf-8'))
        credit = json.loads(v4.CREDIT.read_text(encoding='utf-8'))
        if (data.get('train_only') is not True
                or credit.get('train_only') is not True
                or data['freeze_sha256'] != sha256_file(v4.FREEZE)
                or credit['freeze_sha256'] != sha256_file(v4.FREEZE)):
            raise RuntimeError('v4 training data are not frozen/bound')
        rows = data['rows']
        gate, labels = audit_person_credit_rows(rows, credit['credit_rows'],
                                                contract=v4.CONTRACT)
        if gate != json.loads(v4.RESULT.read_text(encoding='utf-8'))['gate']:
            raise RuntimeError('offline actor-credit gate no longer reproduces')
        if not gate['qualified_for_training']:
            raise RuntimeError('missing qualified actor-credit training supervision')
        vectors = _features(rows)
        if len(vectors) != len(rows):
            raise RuntimeError('trajectory training feature count mismatch')
        probe._write(DATA, {
            'schema_version': 1, 'train_only': True,
            'freeze_sha256': sha256_file(FREEZE),
            'source_train_sha256': sha256_file(v4.DATA),
            'feature_names': list(trajectory.FEATURE_NAMES),
            'feature_vectors': vectors,
        })
        x = torch.tensor(vectors, dtype=torch.float32)
        identity = torch.tensor([
            1.0 if row['ownership'] == 'same_actor' else
            0.0 if row['ownership'] == 'different_actors' else -1.0
            for row in rows
        ], dtype=torch.float32)
        target = torch.tensor(labels, dtype=torch.float32)
        eligible_mask = torch.tensor([baseline.eligible(row) for row in rows],
                                     dtype=torch.bool)
        folds = baseline.grouped_folds(rows, labels)
        evaluations = []
        for seed in PROTOCOL['seeds']:
            fold_rows = [baseline._one_fold(
                rows, x, identity, target, eligible_mask, folds,
                holdout=fold, seed=seed,
            ) for fold in range(PROTOCOL['folds'])]
            summary = baseline._gate(fold_rows)
            evaluations.append({'seed': seed, 'folds': fold_rows, 'summary': summary})
            print(json.dumps({'phase': 'causal_trajectory_train_seed',
                              'seed': seed, **summary}), flush=True)
        passes = sum(entry['summary']['pass'] for entry in evaluations)
        payload = {
            'schema_version': 1,
            'kind': 'passage_actor_credit_trajectory_v1_result',
            'date': '2026-11-08', 'freeze_sha256': sha256_file(FREEZE),
            'source_train_sha256': sha256_file(v4.DATA),
            'source_credit_sha256': sha256_file(v4.CREDIT),
            'trajectory_data_sha256': sha256_file(DATA),
            'qualified_training_population': gate['counts'],
            'model_seeds': evaluations,
            'passing_seeds': passes,
            'decision': ('supports_new_frozen_validation_not_deployment'
                         if passes >= PROTOCOL['passing_seeds_min'] else
                         'reject_causal_trajectory_ranker_before_validation'),
            'limitations': ('Same v4 synthetic TRAIN world folds as endpoint '
                            'baseline. No event-level joint replay, fresh '
                            'validation, independent, or blind real video.'),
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
