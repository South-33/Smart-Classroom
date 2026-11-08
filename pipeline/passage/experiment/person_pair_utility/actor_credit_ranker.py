"""Frozen training-only dual-head pair ranker using actor-correct supervision.

The previous two-head classifier learned from 23 canonical positives, seven
of which credited the wrong person. This tests the same small causal model on
the NEW v4 training population, after verifying all original positives with
the independent physical actor-credit gate. Grouped holdouts are internal
training screening, not validation, independent proof or a deployment gate.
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

from pipeline.passage.experiment.harness.person_credit_gate import (
    audit_person_credit_rows,
)
from pipeline.passage.experiment.person_pair_utility import (
    actor_credit_v4 as v4, audit, dual_task, fit, probe, trajectory,
)
from pipeline.passage.training.resource_policy import (
    configure_development_environment, exclusive_heavy_job, lower_current_process_priority,
)
from pipeline.passage.training.source_binding import sha256_file


ROOT = probe.ROOT
FREEZE = ROOT / 'pipeline/passage/benchmark/receipts/person-pair-actor-credit-ranker-v1-freeze-20261108.json'
RESULT = ROOT / 'pipeline/passage/benchmark/receipts/person-pair-actor-credit-ranker-v1-result-20261108.json'

PROTOCOL = {
    'input_population': 'only_new_frozen_v4_synthetic_training_worlds',
    'pretraining_gate': 'must_pass_exact_v4_offline_actor_credit_gate',
    'features': list(fit.FEATURE_NAMES),
    'features_never_include_synthetic_actor_labels': True,
    'person_target': 'offline_same_actor_vs_different_actors_ignore_unknown_identity_in_identity_loss',
    'utility_target': 'canonical_additional_exit_and_verified_same_physical_credited_actor',
    'conditional_utility_loss': 'training_known_same_person_rows_only',
    'model': 'shared_32_16_GELU_two_head_P065_add_only_candidate',
    'joint_probability': 'sigmoid(person_logit)*sigmoid(utility_given_person_logit)',
    'eligibility': 'source_and_destination_not_yet_consumed_by_P065_at_first_available',
    'folds': 3,
    'grouping': 'physical_world_clean_ghost_together',
    'fold_stratification': 'actor_correct_close_double_positive_then_other_actor_correct_positive_then_negative',
    'fold_order': 'sha256_sorted_round_robin_separately_for_each_stratum',
    'seeds': [2026141801, 2026141802, 2026141803],
    'steps': 550,
    'learning_rate': 0.003,
    'weight_decay': 0.01,
    'normalization': 'train_fold_mean_std_min_1e-4_clip_6',
    'loss_weights': 'training_known_neg_over_positive_per_head',
    'decision_threshold': 'train_fold_max_joint_score_of_all_non_actor_correct_eligible_pairs_plus_1e-6',
    'selection': 'highest_score_one_to_one_source_and_destination_support_edge_per_case_arm',
    'timestamp_only_duplicate_veto': False,
    'selected_false_pairs_per_seed_max': 0,
    'selected_actor_correct_true_pairs_per_seed_min': 3,
    'selected_distinct_true_physical_worlds_per_seed_min': 3,
    'selected_close_double_pairs_per_seed_min': 1,
    'passing_seeds_min': 2,
    'heldout_unknown_selected_counts_as_false': True,
    'validation_generated': False,
    'independent_generated': False,
    'save_checkpoint_or_deploy': False,
    'production_action': 'none_P065_retained',
}


def _sources() -> dict[str, Path]:
    return {
        'runner': Path(__file__),
        'v4_training_freeze': v4.FREEZE,
        'v4_training_result': v4.RESULT,
        'v4_training_pairs': v4.DATA,
        'offline_actor_credit': v4.CREDIT,
        'original_feature_schema': Path(fit.__file__),
        'two_head_model': Path(dual_task.__file__),
        'one_to_one_matcher': Path(trajectory.__file__),
        'pretraining_gate': ROOT / 'pipeline/passage/experiment/harness/person_credit_gate.py',
        'physical_world_grouping': Path(audit.__file__),
        'p065_checkpoint': ROOT / 'pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt',
    }


def freeze() -> dict[str, Any]:
    if FREEZE.exists() or RESULT.exists():
        raise RuntimeError('actor-credit ranker already frozen or screened')
    recorded = json.loads(v4.RESULT.read_text(encoding='utf-8'))
    if recorded.get('gate', {}).get('qualified_for_training') is not True:
        raise RuntimeError('new v4 actor-credit training gate must pass first')
    if recorded.get('freeze_sha256') != sha256_file(v4.FREEZE):
        raise RuntimeError('unbound v4 training input')
    payload = {
        'schema_version': 1,
        'kind': 'passage_person_pair_actor_credit_ranker_v1_freeze',
        'date': '2026-11-08', 'protocol': PROTOCOL,
        'question': ('Does correcting wrong-person utility supervision and '
                     'adding close-double-exit physical worlds make a conservative '
                     'two-head add-only ranker safe in internal grouped screening?'),
        'sources': {name: sha256_file(path) for name, path in _sources().items()},
        'deployment': 'not_permitted_without_new_frozen_validation_and_real_blind_review',
    }
    probe._write(FREEZE, payload)
    return payload


def _verify() -> None:
    frozen = json.loads(FREEZE.read_text(encoding='utf-8'))
    if frozen['protocol'] != PROTOCOL or any(
        frozen['sources'].get(name) != sha256_file(path)
        for name, path in _sources().items()
    ):
        raise RuntimeError('ranker protocol or source differs from frozen inputs')


def grouped_folds(rows: list[dict], credits: list[bool]) -> dict[str, int]:
    if len(rows) != len(credits) or not rows:
        raise ValueError('aligned physical actor-credit labels required')
    world_rank: dict[str, int] = {}
    for row, credited in zip(rows, credits, strict=True):
        physical = audit.physical_world_id(row['world_id'])
        tier = (2 if credited and row['family'].startswith('echo_local_double_exit_')
                else 1 if credited else 0)
        world_rank[physical] = max(tier, world_rank.get(physical, 0))
    folds: dict[str, int] = {}
    for tier in (2, 1, 0):
        names = sorted(
            (name for name, level in world_rank.items() if level == tier),
            key=lambda name: (hashlib.sha256(
                f'actor-credit-ranker-v1:{name}'.encode('utf-8')).hexdigest(), name),
        )
        for index, name in enumerate(names):
            folds[name] = index % PROTOCOL['folds']
    return folds


def eligible(row: Mapping[str, Any]) -> bool:
    """Runtime causal flags only. No truth actor, world label or simulator ID."""
    return not row['p065_source_consumed'] and not row['p065_destination_consumed']


def _one_fold(rows, features, identity, target, eligible_mask,
              folds, *, holdout: int, seed: int) -> dict[str, Any]:
    train = torch.tensor([index for index, row in enumerate(rows)
                          if folds[audit.physical_world_id(row['world_id'])] != holdout],
                         dtype=torch.long)
    held = torch.tensor([index for index, row in enumerate(rows)
                         if folds[audit.physical_world_id(row['world_id'])] == holdout],
                        dtype=torch.long)
    known_identity = train[identity[train] >= 0]
    same_person = train[identity[train] == 1]
    correct_positives = int(target[same_person].sum())
    identity_positives = int((identity[known_identity] == 1).sum())
    if (not len(held) or not correct_positives or correct_positives >= len(same_person)
            or not identity_positives or identity_positives >= len(known_identity)):
        raise RuntimeError('one training fold lacks physical negative/positive supervision')
    mean = features[train].mean(0)
    std = features[train].std(0).clamp_min(1e-4)
    scaled = ((features - mean) / std).clamp(-6.0, 6.0)
    torch.manual_seed(seed + holdout)
    model = dual_task.TwoHead(features.shape[1])
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=PROTOCOL['learning_rate'],
                                 weight_decay=PROTOCOL['weight_decay'])
    person_loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([
        (len(known_identity) - identity_positives) / identity_positives,
    ]))
    event_loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([
        (len(same_person) - correct_positives) / correct_positives,
    ]))
    for _ in range(PROTOCOL['steps']):
        optimizer.zero_grad()
        person_logits, _ = model(scaled[known_identity])
        _, event_logits = model(scaled[same_person])
        loss = person_loss(person_logits, identity[known_identity])
        loss = loss + event_loss(event_logits, target[same_person])
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        p_train, u_train = model(scaled[train])
        p_held, u_held = model(scaled[held])
        train_scores = dual_task.joint_probability(p_train, u_train)
        held_scores = dual_task.joint_probability(p_held, u_held)
    negative_train = (target[train] == 0) & eligible_mask[train]
    if not bool(negative_train.any()):
        raise RuntimeError('train fold lacks eligible hard negatives')
    boundary = float(train_scores[negative_train].max()) + 1e-6
    proposals = [(int(held[i]), float(score)) for i, score in enumerate(held_scores)
                 if eligible_mask[held[i]] and float(score) > boundary]
    selected = trajectory._choose_one_to_one(rows, proposals)
    true = [index for index in selected if bool(target[index])]
    false = [index for index in selected if not bool(target[index])]
    return {
        'fold': holdout, 'train_pairs': len(train), 'holdout_pairs': len(held),
        'train_correct_positive_pairs': correct_positives,
        'holdout_correct_positive_pairs': int(target[held].sum()),
        'train_identity_positive_pairs': identity_positives,
        'selected_proposals': len(selected),
        'true_actor_correct_exit_pairs': len(true),
        'false_or_unresolved_pair_selections': len(false),
        'selected_true_distinct_physical_worlds': len({
            audit.physical_world_id(rows[index]['world_id']) for index in true
        }),
        'selected_close_double_exit_pairs': sum(
            rows[index]['family'].startswith('echo_local_double_exit_') for index in true
        ),
        'train_only_threshold': boundary,
    }


def _gate(outcomes: list[dict[str, Any]]) -> dict[str, Any]:
    keys = ('true_actor_correct_exit_pairs', 'false_or_unresolved_pair_selections',
            'selected_close_double_exit_pairs')
    totals = {key: sum(int(outcome[key]) for outcome in outcomes) for key in keys}
    # Physical world IDs are not persisted from each fold, so the sum of
    # within-fold unique counts is exact: each world belongs to one fold.
    totals['selected_true_distinct_physical_worlds'] = sum(
        int(outcome['selected_true_distinct_physical_worlds']) for outcome in outcomes
    )
    totals['pass'] = (
        totals['true_actor_correct_exit_pairs'] >= PROTOCOL['selected_actor_correct_true_pairs_per_seed_min']
        and totals['selected_true_distinct_physical_worlds'] >= PROTOCOL['selected_distinct_true_physical_worlds_per_seed_min']
        and totals['selected_close_double_exit_pairs'] >= PROTOCOL['selected_close_double_pairs_per_seed_min']
        and totals['false_or_unresolved_pair_selections'] <= PROTOCOL['selected_false_pairs_per_seed_max']
    )
    return totals


def run() -> dict[str, Any]:
    _verify()
    if RESULT.exists():
        raise RuntimeError('ranker already screened')
    configure_development_environment()
    lower_current_process_priority()
    with exclusive_heavy_job(ROOT, action='person-pair-actor-credit-ranker-v1'):
        torch.set_num_threads(1)
        data = json.loads(v4.DATA.read_text(encoding='utf-8'))
        offline = json.loads(v4.CREDIT.read_text(encoding='utf-8'))
        if (data.get('train_only') is not True
                or offline.get('train_only') is not True
                or data['freeze_sha256'] != sha256_file(v4.FREEZE)
                or offline['freeze_sha256'] != sha256_file(v4.FREEZE)):
            raise RuntimeError('training and offline credit sources not bound to v4')
        rows = data['rows']
        gate, corrected_labels = audit_person_credit_rows(
            rows, offline['credit_rows'], contract=v4.CONTRACT,
        )
        if gate != json.loads(v4.RESULT.read_text(encoding='utf-8'))['gate']:
            raise RuntimeError('recorded actor-credit gate does not reproduce')
        if gate['qualified_for_training'] is not True:
            raise RuntimeError('pretraining actor-credit gate is not qualified')
        x = torch.tensor([fit.causal_features(row) for row in rows], dtype=torch.float32)
        identity = torch.tensor([
            1.0 if row['ownership'] == 'same_actor' else
            0.0 if row['ownership'] == 'different_actors' else -1.0
            for row in rows
        ], dtype=torch.float32)
        target = torch.tensor(corrected_labels, dtype=torch.float32)
        if bool(((target > 0) & (identity != 1)).any()):
            raise RuntimeError('actor-credited event target contradicts physical person label')
        eligible_mask = torch.tensor([eligible(row) for row in rows], dtype=torch.bool)
        folds = grouped_folds(rows, corrected_labels)
        evaluations = []
        for seed in PROTOCOL['seeds']:
            outcomes = [_one_fold(
                rows, x, identity, target, eligible_mask, folds,
                holdout=fold, seed=seed,
            ) for fold in range(PROTOCOL['folds'])]
            evaluations.append({'seed': seed, 'folds': outcomes,
                                'summary': _gate(outcomes)})
            print(json.dumps({'phase': 'actor_correct_ranker_seed',
                              'seed': seed, **evaluations[-1]['summary']}), flush=True)
        passing = sum(entry['summary']['pass'] for entry in evaluations)
        payload = {
            'schema_version': 1,
            'kind': 'passage_person_pair_actor_credit_ranker_v1_result',
            'date': '2026-11-08', 'freeze_sha256': sha256_file(FREEZE),
            'training_data_sha256': sha256_file(v4.DATA),
            'offline_credit_sha256': sha256_file(v4.CREDIT),
            'population': gate['counts'],
            'evaluations': evaluations, 'passing_seeds': passing,
            'decision': ('supports_a_new_frozen_validation_trial_no_deployment'
                         if passing >= PROTOCOL['passing_seeds_min'] else
                         'reject_actor_correct_pair_ranker_before_validation'),
            'limitation': ('Internal grouped synthetic TRAIN heldouts only. '
                           'No joint full-event replay, independent data or '
                           'blind-reviewed real school accuracy proof.'),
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
