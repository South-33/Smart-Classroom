"""Small training-only, grouped feasibility screen for person-pair utility.

Train on the pre-existing consumed all-hypotheses training rows only. Split
entire synthetic physical worlds between internal fit/calibration and holdout,
including both clean and echo arms in the same fold. Internal holdout is NOT
fresh validation or independent evidence. Never deploy from this experiment.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn

from pipeline.passage.experiment.person_pair_utility import all_pairs, all_pairs_audit, audit, probe
from pipeline.passage.training.resource_policy import exclusive_heavy_job
from pipeline.passage.training.source_binding import sha256_file

ROOT = probe.ROOT
FREEZE = ROOT / 'pipeline/passage/benchmark/receipts/person-pair-world-grouped-utility-v1-freeze-20261108.json'
RESULT = ROOT / 'pipeline/passage/benchmark/receipts/person-pair-world-grouped-utility-v1-result-20261108.json'

FEATURE_NAMES = (
    'gap_ms', 'source_cx', 'source_cy', 'source_height', 'source_vx',
    'source_vh', 'source_confidence', 'source_observed_span_ms',
    'destination_cx', 'destination_cy', 'destination_height',
    'destination_confidence', 'destination_observed_span_ms',
    'competing_source_count', 'competing_destination_count',
    'prior_p065_exit_count_3s', 'nearest_p065_exit_age_ms',
    'inside_count', 'outside_count',
)

PROTOCOL = {
    'population': 'already_consumed_all_pairs_training_data_only',
    'fit_scope': 'only_first_available_unconsumed_source_and_destination_pairs_with_known_offline_ownership',
    'strict_label': 'canonical_additional_TP_no_FP_no_duplicate_and_same_physical_actor_exit_no_endpoint_reuse',
    'causal_feature_names': list(FEATURE_NAMES),
    'missing_prior_exit_age_sentinel_ms': 4000.0,
    'folds': 3, 'grouping': 'physical_world_including_both_clean_and_echo_arms',
    'fold_assignment': 'train_only_stratified_positive_worlds_and_negative_worlds_sha256_sorted_round_robin',
    'model_types': ['linear', 'mlp8'],
    'model_seeds': [2026141201, 2026141202, 2026141203],
    'steps': 400, 'learning_rates': {'linear': 0.015, 'mlp8': 0.005},
    'weight_decay': 0.01,
    'standardization': 'train_fold_mean_std_clip_6',
    'positive_weight': 'train_fold_n_negative_div_train_fold_n_positive',
    'threshold': 'strictly_above_largest_train_fold_negative_probability',
    'minimum_crossfit_true_exit_pairs': 3,
    'minimum_crossfit_distinct_physical_worlds': 3,
    'minimum_crossfit_close_double_exit_pairs': 1,
    'minimum_passing_seeds': 2,
    'holdout_fp_allowance': 0,
    'holdout_near_duplicate_window_ms': 1800.0,
    'no_model_promotion_without_fresh_validation_and_independent_real_review': True,
    'validation_generated': False, 'independent_generated': False,
}


def _sources() -> dict[str, Path]:
    return {
        'runner': Path(__file__),
        'training_data': all_pairs.DATA,
        'all_pairs_result': all_pairs.RESULT,
        'all_pairs_strict_audit': all_pairs_audit.AUDIT,
        'p065_checkpoint': ROOT / 'pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt',
    }


def freeze() -> dict[str, Any]:
    if FREEZE.exists() or RESULT.exists():
        raise RuntimeError('grouped utility screen already frozen or run')
    all_pairs._verify()
    payload = {
        'schema_version': 1, 'kind': 'passage_person_pair_world_grouped_utility_v1_freeze',
        'date': '2026-11-08', 'protocol': PROTOCOL,
        'purpose': 'A tiny supervised ranking feasibility screen; no P065 events are suppressed.',
        'gate': ('At least two of three model seeds must select three or more strict physical new TPs '
                 'including a close-double-exit TP, with zero unseen negative selections and '
                 'zero near-time competing proposals; only then consider a new frozen fresh trial.'),
        'sources': {name: sha256_file(path) for name, path in _sources().items()},
        'production_action': 'none_P065_retained',
    }
    probe._write(FREEZE, payload)
    return payload


def _verify() -> None:
    all_pairs._verify()
    frozen = json.loads(FREEZE.read_text(encoding='utf-8'))
    if frozen['protocol'] != PROTOCOL or any(
        frozen['sources'].get(name) != sha256_file(path)
        for name, path in _sources().items()
    ):
        raise RuntimeError('frozen grouped utility protocol/source changed')


def strict_label(row: Mapping[str, Any]) -> bool:
    return (
        row['event_utility_positive'] is True
        and row['physical_exit'] is True
        and not row['already_p065_supported_pair']
        and not row['p065_source_consumed']
        and not row['p065_destination_consumed']
    )


def _stable_order(world: str) -> str:
    return hashlib.sha256(f'person-pair-utility-v1:{world}'.encode('utf-8')).hexdigest()


def assign_folds(rows: list[dict]) -> dict[str, int]:
    """Deterministic stratification on this *consumed train population only*."""
    by_world: dict[str, bool] = {}
    for row in rows:
        world = audit.physical_world_id(row['world_id'])
        by_world[world] = by_world.get(world, False) or strict_label(row)
    folds: dict[str, int] = {}
    for is_positive in (True, False):
        worlds = sorted((w for w, p in by_world.items() if p == is_positive),
                        key=lambda w: (_stable_order(w), w))
        for i, world in enumerate(worlds):
            folds[world] = i % PROTOCOL['folds']
    return folds


def causal_features(row: Mapping[str, Any]) -> list[float]:
    values = []
    for name in FEATURE_NAMES:
        value = row[name]
        if name == 'nearest_p065_exit_age_ms' and value is None:
            value = PROTOCOL['missing_prior_exit_age_sentinel_ms']
        values.append(float(value))
    if not all(torch.isfinite(torch.tensor(values)).tolist()):
        raise ValueError('non-finite causal pair features')
    return values


def _model(name: str, seed: int):
    torch.manual_seed(seed)
    if name == 'linear':
        return nn.Linear(len(FEATURE_NAMES), 1)
    if name == 'mlp8':
        return nn.Sequential(nn.Linear(len(FEATURE_NAMES), 8), nn.GELU(), nn.Linear(8, 1))
    raise ValueError(f'unknown model type {name}')


def _one_fold(rows, x, labels, assignments, *, fold: int, model_name: str, seed: int):
    train_ids = [i for i, r in enumerate(rows) if assignments[audit.physical_world_id(r['world_id'])] != fold]
    held_ids = [i for i, r in enumerate(rows) if assignments[audit.physical_world_id(r['world_id'])] == fold]
    train = torch.tensor(train_ids, dtype=torch.long)
    held = torch.tensor(held_ids, dtype=torch.long)
    train_positive = int(labels[train].sum().item())
    train_negative = int(len(train) - train_positive)
    if not train_positive or not train_negative or not len(held):
        raise RuntimeError('grouped train partition lacks positive/negative coverage')
    mean, std = x[train].mean(0), x[train].std(0).clamp_min(1e-4)
    scaled_train = ((x[train] - mean) / std).clamp(-6.0, 6.0)
    scaled_held = ((x[held] - mean) / std).clamp(-6.0, 6.0)
    network = _model(model_name, seed + fold)
    optimizer = torch.optim.Adam(network.parameters(), lr=PROTOCOL['learning_rates'][model_name],
                                 weight_decay=PROTOCOL['weight_decay'])
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([train_negative / train_positive]))
    for _ in range(PROTOCOL['steps']):
        optimizer.zero_grad()
        loss = criterion(network(scaled_train).view(-1, 1), labels[train].view(-1, 1))
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        train_scores = torch.sigmoid(network(scaled_train).flatten())
        held_scores = torch.sigmoid(network(scaled_held).flatten())
    max_negative = float(train_scores[labels[train] == 0].max().item())
    threshold = max_negative + 1e-6
    selected = [int(held[i]) for i, score in enumerate(held_scores)
                if float(score) > threshold]
    selected_positive = [i for i in selected if strict_label(rows[i])]
    selected_wrong = [i for i in selected if not strict_label(rows[i])]
    duplicate_risks = 0
    for index, left in enumerate(selected):
        for right in selected[index + 1:]:
            if rows[left]['world_id'] != rows[right]['world_id']:
                continue
            if (abs(rows[left]['event_time_ms'] - rows[right]['event_time_ms'])
                    <= PROTOCOL['holdout_near_duplicate_window_ms']):
                duplicate_risks += 1
    return {
        'fold': fold, 'training_rows': len(train_ids), 'heldout_rows': len(held_ids),
        'train_positive': train_positive, 'heldout_positive': int(labels[held].sum().item()),
        'train_max_negative_score': max_negative, 'threshold': threshold,
        'true_additional_exit_pairs': len(selected_positive),
        'false_positive_pair_selections': len(selected_wrong),
        'close_double_exit_pairs': sum(rows[i]['family'].startswith('echo_local_double_exit')
                                       for i in selected_positive),
        'near_duplicate_pair_conflicts': duplicate_risks,
        'selected_physical_worlds': len({audit.physical_world_id(rows[i]['world_id']) for i in selected_positive}),
    }


def _aggregate(folds: list[dict]) -> dict:
    totals = {
        'true_additional_exit_pairs': sum(r['true_additional_exit_pairs'] for r in folds),
        'distinct_true_exit_physical_worlds': sum(r['selected_physical_worlds'] for r in folds),
        'false_positive_pair_selections': sum(r['false_positive_pair_selections'] for r in folds),
        'close_double_exit_pairs': sum(r['close_double_exit_pairs'] for r in folds),
        'near_duplicate_pair_conflicts': sum(r['near_duplicate_pair_conflicts'] for r in folds),
    }
    totals['pass'] = (
        totals['true_additional_exit_pairs'] >= PROTOCOL['minimum_crossfit_true_exit_pairs']
        and totals['distinct_true_exit_physical_worlds'] >= PROTOCOL['minimum_crossfit_distinct_physical_worlds']
        and totals['close_double_exit_pairs'] >= PROTOCOL['minimum_crossfit_close_double_exit_pairs']
        and totals['false_positive_pair_selections'] <= PROTOCOL['holdout_fp_allowance']
        and totals['near_duplicate_pair_conflicts'] == 0
    )
    return totals


def run() -> dict[str, Any]:
    _verify()
    if RESULT.exists():
        raise RuntimeError('grouped utility screen already completed')
    with exclusive_heavy_job(ROOT, action='person-pair-world-grouped-utility-v1'):
        torch.set_num_threads(1)
        data = json.loads(all_pairs.DATA.read_text(encoding='utf-8'))
        rows = [row for row in data['rows']
                if row['ownership'] != 'unknown'
                and not row['p065_source_consumed'] and not row['p065_destination_consumed']]
        if not rows:
            raise RuntimeError('no available physical pair training rows')
        assignments = assign_folds(rows)
        x = torch.tensor([causal_features(row) for row in rows], dtype=torch.float32)
        labels = torch.tensor([float(strict_label(row)) for row in rows], dtype=torch.float32)
        models: dict[str, Any] = {}
        for model_name in PROTOCOL['model_types']:
            evaluations = []
            for seed in PROTOCOL['model_seeds']:
                folds = [_one_fold(rows, x, labels, assignments,
                                   fold=fold, model_name=model_name, seed=seed)
                         for fold in range(PROTOCOL['folds'])]
                evaluations.append({'seed': seed, 'folds': folds, 'summary': _aggregate(folds)})
            models[model_name] = {
                'evaluations': evaluations,
                'passing_seeds': sum(run['summary']['pass'] for run in evaluations),
            }
        passing_models = [name for name in PROTOCOL['model_types']
                          if models[name]['passing_seeds'] >= PROTOCOL['minimum_passing_seeds']]
        positive_worlds = {audit.physical_world_id(row['world_id'])
                           for row in rows if strict_label(row)}
        result = {
            'schema_version': 1,
            'kind': 'passage_person_pair_world_grouped_utility_v1_result',
            'date': '2026-11-08', 'freeze_sha256': sha256_file(FREEZE),
            'training_data_sha256': sha256_file(all_pairs.DATA),
            'population': {
                'eligible_training_rows': len(rows),
                'strict_additional_event_positives': int(labels.sum().item()),
                'distinct_physical_worlds': len(assignments),
                'fold_positive_worlds': dict(Counter(assignments[world]
                                                     for world in positive_worlds)),
            },
            'models': models,
            'decision': ('supports_new_frozen_learned_trial_not_deployment' if passing_models
                         else 'reject_learned_pair_utility_before_fresh_validation'),
            'passing_models': passing_models,
            'validation_generated': False, 'independent_generated': False,
            'reviewed_real_used': False,
            'production_action': 'none_P065_retained',
            'next_action': ('Frozen independent-world synthetic validation and real blind review required; '
                            'crossfit is training-only and does not prove aggregate event-level safety.'
                            if passing_models else
                            'Do not open new validation. Improve multi-person person-matching evidence and '
                            'genuine second-exit utility, rather than tuning the heldout train thresholds.'),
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
    print(json.dumps(freeze() if args.freeze else run(), indent=2))
