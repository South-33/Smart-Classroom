"""Posthoc classification of fixed, rejected dual-task train-fold mistakes.

This deliberately repeats the *unchanged* frozen model and its fixed seeds.
It captures selected training-only holdout pair indices for error attribution;
it neither changes thresholds nor selects a candidate for validation.
"""

from __future__ import annotations

from collections import Counter
import json

import torch

from pipeline.passage.experiment.person_pair_utility import (
    audit, dual_task, fit, probe, trajectory,
)
from pipeline.passage.training.resource_policy import exclusive_heavy_job
from pipeline.passage.training.source_binding import sha256_file

RECEIPT = probe.ROOT / 'pipeline/passage/benchmark/receipts/person-pair-dual-task-v1-false-pair-audit-20261108.json'


def mistake_kind(row: dict) -> str:
    if fit.strict_label(row):
        return 'strict_new_physical_exit'
    if row['ownership'] == 'different_actors':
        return 'different_person_pair'
    if row['ownership'] != 'same_actor':
        raise ValueError('unexpected unknown ownership')
    if row['physical_exit'] is not True:
        return 'same_person_without_matching_exit'
    if row['already_p065_supported_pair'] or row['p065_source_consumed'] or row['p065_destination_consumed']:
        return 'already_supported_or_consumed_by_p065'
    return 'same_person_exit_already_matched_or_event_not_useful'


def run() -> dict:
    dual_task._verify()
    if RECEIPT.exists():
        raise RuntimeError('posthoc error attribution already recorded')
    with exclusive_heavy_job(probe.ROOT, action='person-pair-dual-task-v1-posthoc-audit'):
        torch.set_num_threads(1)
        data = json.loads(trajectory.DATA.read_text(encoding='utf-8'))
        original = json.loads(dual_task.RESULT.read_text(encoding='utf-8'))
        if original['freeze_sha256'] != sha256_file(dual_task.FREEZE):
            raise RuntimeError('result is not bound to the frozen protocol')
        rows = data['rows']
        x = torch.tensor([row['trajectory_features'] for row in rows], dtype=torch.float32)
        identity = torch.tensor([float(row['ownership'] == 'same_actor') for row in rows])
        target = torch.tensor([float(fit.strict_label(row)) for row in rows])
        assignments = fit.assign_folds(rows)
        capture = []
        original_choose = trajectory._choose_one_to_one

        def record_selection(candidates, scores):
            chosen = original_choose(candidates, scores)
            capture.append(chosen)
            return chosen

        trajectory._choose_one_to_one = record_selection
        try:
            for evaluation in original['evaluations']:
                for frozen_fold in evaluation['folds']:
                    measured = dual_task._one_fold(
                        rows, x, identity, target, assignments,
                        holdout=frozen_fold['fold'], seed=evaluation['seed'],
                    )
                    if measured != frozen_fold:
                        raise RuntimeError('fixed-seed replay differs from frozen rejection result')
        finally:
            trajectory._choose_one_to_one = original_choose
        selected = [rows[index] for chosen in capture for index in chosen]
        mistakes = [row for row in selected if not fit.strict_label(row)]
        total = Counter(mistake_kind(row) for row in selected)
        per_family = Counter(row['family'] for row in mistakes)
        per_kind_and_family = Counter(f'{mistake_kind(row)}:{row["family"]}' for row in mistakes)
        receipt = {
            'schema_version': 1, 'kind': 'passage_person_pair_dual_task_v1_posthoc_error_audit',
            'date': '2026-11-08', 'data_scope': 'already_consumed_training_holdout_only',
            'frozen_dual_task_sha256': sha256_file(dual_task.FREEZE),
            'frozen_result_sha256': sha256_file(dual_task.RESULT),
            'train_data_sha256': sha256_file(trajectory.DATA),
            'fixed_replay_equal': True,
            'seeds': list(dual_task.PROTOCOL['seeds']),
            'heldout_fold_evaluations': len(capture),
            'selected_pair_count_across_seeds': len(selected),
            'selected_by_kind': dict(sorted(total.items())),
            'false_pair_by_family': dict(sorted(per_family.items())),
            'false_pair_by_kind_and_family': dict(sorted(per_kind_and_family.items())),
            'decision': 'posthoc_diagnosis_only_no_threshold_or_model_selection',
            'production_action': 'none_P065_retained',
            'fresh_validation_generated': False, 'independent_generated': False,
        }
        probe._write(RECEIPT, receipt)
        return receipt


if __name__ == '__main__':
    print(json.dumps(run(), indent=2), flush=True)
