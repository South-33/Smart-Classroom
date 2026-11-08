"""Training-only person identity + extra-event utility feasibility experiment.

P065 is unchanged. A pair's physical correspondence is a richer supervised
signal than its rare opportunity to add an event. Learn those two questions
separately with a shared small causal representation, then require the joint
answer to beat a training-fold-only zero-negative threshold. The holdout is
consumed training-world internal screening, never fresh validation evidence.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import torch
from torch import nn

from pipeline.passage.experiment.person_pair_utility import audit, fit, probe, trajectory
from pipeline.passage.training.resource_policy import (
    configure_development_environment, exclusive_heavy_job, lower_current_process_priority,
)
from pipeline.passage.training.source_binding import sha256_file


ROOT = probe.ROOT
FREEZE = ROOT / 'pipeline/passage/benchmark/receipts/person-pair-dual-task-v1-freeze-20261108.json'
RESULT = ROOT / 'pipeline/passage/benchmark/receipts/person-pair-dual-task-v1-result-20261108.json'

PROTOCOL = {
    'population': 'only_previously_consumed_trajectory_train_v1',
    'features': list(trajectory.FEATURE_NAMES),
    'physical_person_target': 'offline_same_actor_vs_different_actors',
    'event_target': 'strict_extra_TP_no_new_FP_on_unconsumed_physical_pair',
    'event_loss_scope': 'training_same_actor_rows_only',
    'shared_layers': [32, 16],
    'heads': ['same_actor_logit', 'event_utility_given_same_actor_logit'],
    'final_probability': 'sigmoid(same_actor)*sigmoid(event_utility_given_same_actor)',
    'train_group': 'physical_world_id_keeping_echo_clean_and_ghost_together',
    'fold_assignment': 'reuse_already_consumed_training_fold_split',
    'folds': 3,
    'seeds': [2026141401, 2026141402, 2026141403],
    'training_steps': 550,
    'learning_rate': 0.004,
    'weight_decay': 0.01,
    'loss_balance': 'identity_BCE_plus_conditional_event_BCE',
    'positive_weights': 'each_target_neg_over_pos_on_train_fold_only',
    'normalization': 'training_fold_mean_std_min_1e-4_clip_6',
    'decision_threshold': 'train_fold_max_joint_negative_probability_plus_1e-6',
    'assignment': 'highest_joint_score_greedy_one_to_one_endpoints',
    'near_duplicate_window_ms': 1800.0,
    'minimum_true_extra_exit_pairs': 3,
    'minimum_true_extra_exit_worlds': 3,
    'minimum_close_double_exit_pairs': 1,
    'max_false_event_pairs': 0,
    'max_near_duplicate_conflicts': 0,
    'min_passing_seeds': 2,
    'validation_generated': False,
    'independent_generated': False,
    'deployment': 'none_keep_P065',
}


def _sources():
    return {
        'runner': Path(__file__),
        'trajectory_training_data': trajectory.DATA,
        'trajectory_result': trajectory.RESULT,
        'trajectory_source': Path(trajectory.__file__),
        'training_world_split': Path(fit.__file__),
        'checkpoint': ROOT / 'pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt',
    }


def freeze():
    if FREEZE.exists() or RESULT.exists():
        raise RuntimeError('dual-task experiment already frozen or run')
    trajectory._verify()
    receipt = {
        'schema_version': 1, 'kind': 'passage_person_pair_dual_task_v1_freeze',
        'date': '2026-11-08', 'protocol': PROTOCOL,
        'question': ('Can dense physical-correspondence supervision improve the rare '
                     'extra-crossing event decision without crowd false positives or lost close exits?'),
        'sources': {name: sha256_file(path) for name, path in _sources().items()},
        'production_action': 'none_P065_retained',
    }
    probe._write(FREEZE, receipt)
    return receipt


def _verify():
    trajectory._verify()
    frozen = json.loads(FREEZE.read_text(encoding='utf-8'))
    if frozen['protocol'] != PROTOCOL or any(
        frozen['sources'].get(name) != sha256_file(path) for name, path in _sources().items()
    ):
        raise RuntimeError('frozen dual-task protocol or source changed')


class TwoHead(nn.Module):
    def __init__(self, n_features: int):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(n_features, 32), nn.GELU(),
            nn.Linear(32, 16), nn.GELU(),
        )
        self.person = nn.Linear(16, 1)
        self.extra = nn.Linear(16, 1)

    def forward(self, x):
        state = self.shared(x)
        return self.person(state).flatten(), self.extra(state).flatten()


def joint_probability(person_logits, event_logits):
    return person_logits.sigmoid() * event_logits.sigmoid()


def _one_fold(rows, x, identity, target, assignments, *, holdout, seed):
    train = torch.tensor([i for i, row in enumerate(rows)
                          if assignments[audit.physical_world_id(row['world_id'])] != holdout],
                         dtype=torch.long)
    held = torch.tensor([i for i, row in enumerate(rows)
                         if assignments[audit.physical_world_id(row['world_id'])] == holdout],
                        dtype=torch.long)
    known_person_train = train[identity[train] == 1]
    identity_pos = int(identity[train].sum())
    extra_pos = int(target[known_person_train].sum())
    if not identity_pos or not extra_pos or extra_pos >= len(known_person_train) or not len(held):
        raise RuntimeError('train fold has insufficient identity or event coverage')
    mean, sd = x[train].mean(0), x[train].std(0).clamp_min(1e-4)
    normalized = ((x - mean) / sd).clamp(-6.0, 6.0)
    torch.manual_seed(seed + holdout)
    model = TwoHead(x.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=PROTOCOL['learning_rate'],
                                 weight_decay=PROTOCOL['weight_decay'])
    same_loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(
        [(len(train) - identity_pos) / identity_pos]))
    useful_loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(
        [(len(known_person_train) - extra_pos) / extra_pos]))
    for _ in range(PROTOCOL['training_steps']):
        optimizer.zero_grad()
        p, u = model(normalized[train])
        loss = same_loss(p, identity[train])
        # Compute a separate conditional event target only on physically
        # matched persons. Synthetic identities never enter model features.
        _, u_known = model(normalized[known_person_train])
        loss = loss + useful_loss(u_known, target[known_person_train])
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        p_train, u_train = model(normalized[train])
        p_held, u_held = model(normalized[held])
        train_scores = joint_probability(p_train, u_train)
        held_scores = joint_probability(p_held, u_held)
    boundary = float(train_scores[target[train] == 0].max()) + 1e-6
    proposed = [(int(held[i]), float(score)) for i, score in enumerate(held_scores)
                if float(score) > boundary]
    selected = trajectory._choose_one_to_one(rows, proposed)
    positive = [i for i in selected if fit.strict_label(rows[i])]
    negative = [i for i in selected if not fit.strict_label(rows[i])]
    collisions = 0
    for pos, first in enumerate(selected):
        for second in selected[pos + 1:]:
            if (rows[first]['world_id'] == rows[second]['world_id']
                    and abs(rows[first]['event_time_ms'] - rows[second]['event_time_ms'])
                    <= PROTOCOL['near_duplicate_window_ms']):
                collisions += 1
    return {
        'fold': holdout, 'train_rows': len(train), 'holdout_rows': len(held),
        'train_same_person': identity_pos, 'train_extra_events': extra_pos,
        'holdout_same_person': int(identity[held].sum()),
        'holdout_extra_events': int(target[held].sum()),
        'threshold': boundary, 'proposed_before_assignment': len(proposed),
        'selected_after_assignment': len(selected),
        'true_extra_exit_pairs': len(positive), 'false_event_pairs': len(negative),
        'true_exit_worlds': len({audit.physical_world_id(rows[i]['world_id']) for i in positive}),
        'close_double_exit_pairs': sum(rows[i]['family'].startswith('echo_local_double_exit')
                                       for i in positive),
        'near_duplicate_conflicts': collisions,
    }


def _gate(outcomes):
    columns = ('true_extra_exit_pairs', 'false_event_pairs', 'true_exit_worlds',
               'close_double_exit_pairs', 'near_duplicate_conflicts')
    totals = {key: sum(row[key] for row in outcomes) for key in columns}
    return {**totals, 'pass': (
        totals['true_extra_exit_pairs'] >= PROTOCOL['minimum_true_extra_exit_pairs']
        and totals['true_exit_worlds'] >= PROTOCOL['minimum_true_extra_exit_worlds']
        and totals['close_double_exit_pairs'] >= PROTOCOL['minimum_close_double_exit_pairs']
        and totals['false_event_pairs'] <= PROTOCOL['max_false_event_pairs']
        and totals['near_duplicate_conflicts'] <= PROTOCOL['max_near_duplicate_conflicts']
    )}


def run():
    _verify()
    if RESULT.exists():
        raise RuntimeError('dual-task experiment already run')
    configure_development_environment()
    lower_current_process_priority()
    with exclusive_heavy_job(ROOT, action='person-pair-dual-task-v1'):
        torch.set_num_threads(1)
        data = json.loads(trajectory.DATA.read_text(encoding='utf-8'))
        if data.get('train_only') is not True or data['freeze_sha256'] != sha256_file(trajectory.FREEZE):
            raise RuntimeError('unbound or non-training trajectory population')
        rows = data['rows']
        if any(row['ownership'] not in ('same_actor', 'different_actors') for row in rows):
            raise RuntimeError('cannot train from ambiguous person labels')
        x = torch.tensor([row['trajectory_features'] for row in rows], dtype=torch.float32)
        identity = torch.tensor([float(row['ownership'] == 'same_actor') for row in rows])
        target = torch.tensor([float(fit.strict_label(row)) for row in rows])
        if torch.any(target > identity):
            raise RuntimeError('a useful physical crossing must have the same actor')
        assignments = fit.assign_folds(rows)
        evaluations = []
        for seed in PROTOCOL['seeds']:
            outcomes = [_one_fold(rows, x, identity, target, assignments,
                                  holdout=fold, seed=seed)
                        for fold in range(PROTOCOL['folds'])]
            evaluations.append({'seed': seed, 'folds': outcomes, 'summary': _gate(outcomes)})
        pass_count = sum(item['summary']['pass'] for item in evaluations)
        receipt = {
            'schema_version': 1, 'kind': 'passage_person_pair_dual_task_v1_result',
            'date': '2026-11-08', 'freeze_sha256': sha256_file(FREEZE),
            'train_data_sha256': sha256_file(trajectory.DATA),
            'population': {
                'pairs': len(rows), 'same_person_pairs': int(identity.sum()),
                'different_person_pairs': int(len(rows) - identity.sum()),
                'strict_extra_event_positives': int(target.sum()),
                'distinct_physical_worlds': len(assignments),
            },
            'evaluations': evaluations, 'passing_seeds': pass_count,
            'decision': ('supports_new_frozen_trial_not_deployment'
                         if pass_count >= PROTOCOL['min_passing_seeds']
                         else 'reject_dual_task_before_fresh_validation'),
            'validation_generated': False, 'independent_generated': False,
            'production_action': 'none_P065_retained',
            'limitation': ('Only previously consumed synthetic training worlds were screened. '
                           'Even passing would require frozen new validation, event-level '
                           'joint replay, and real blind review before deployment.'),
        }
        probe._write(RESULT, receipt)
        _verify()
        return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--freeze', action='store_true')
    choice.add_argument('--run', action='store_true')
    args = parser.parse_args()
    print(json.dumps(freeze() if args.freeze else run(), indent=2), flush=True)
