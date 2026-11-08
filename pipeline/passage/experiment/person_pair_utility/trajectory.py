"""Causal trajectory continuation for physical pair utility, train-only.

The frozen all-pair census observed each destination only at its birth. This
probe delays a *new* optional event by 750 ms, so it can use bounded destination
track persistence, source track history and anonymous pose geometry. The
synthetic actor and event labels are joined strictly after feature extraction.

The original P065 output is never suppressed, independent and validation sets
are never opened, and no classifier is saved for production use.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import nn

from pipeline.passage.experiment.person_pair_utility import all_pairs, audit, fit, probe
from pipeline.passage.training.resource_policy import (
    configure_development_environment, exclusive_heavy_job, lower_current_process_priority,
)
from pipeline.passage.training.runtime_tape import RUNTIME_OBSERVATION_KEYS
from pipeline.passage.training.source_binding import sha256_file


ROOT = probe.ROOT
FREEZE = ROOT / 'pipeline/passage/benchmark/receipts/person-pair-trajectory-v1-freeze-20261108.json'
RESULT = ROOT / 'pipeline/passage/benchmark/receipts/person-pair-trajectory-v1-result-20261108.json'
DATA = ROOT / 'pipeline/passage/experiment/person_pair_utility/output/trajectory-train-v1.json'

SOURCE_FEATURES = (
    'source_history_span_ms', 'source_history_count',
    'source_history_dx', 'source_history_dy', 'source_history_dh',
    'source_history_x_speed', 'source_history_h_speed', 'source_history_x_curvature',
    'source_history_confidence', 'source_history_bbox_width',
    'source_history_pose_confidence', 'source_history_shoulder_width',
    'source_history_hip_width', 'source_history_torso_length',
)
DEST_FEATURES = (
    'destination_history_span_ms', 'destination_history_count',
    'destination_history_dx', 'destination_history_dy', 'destination_history_dh',
    'destination_history_x_speed', 'destination_history_h_speed',
    'destination_history_x_curvature', 'destination_history_confidence',
    'destination_history_bbox_width',
    'destination_history_pose_confidence', 'destination_history_shoulder_width',
    'destination_history_hip_width', 'destination_history_torso_length',
)
PAIR_FEATURES = (
    'log_destination_source_height_ratio',
    'abs_source_destination_shoulder_ratio_difference',
    'abs_source_destination_hip_ratio_difference',
    'abs_source_destination_torso_ratio_difference',
    'destination_history_time_to_last_observation_ms',
)
FEATURE_NAMES = (*fit.FEATURE_NAMES, *SOURCE_FEATURES, *DEST_FEATURES, *PAIR_FEATURES)

PROTOCOL = {
    'population': 'recreate_only_previously_frozen_person_pair_census_v1_train_worlds',
    'pair_rows_source': 'frozen_all_pair_hypotheses_v1_train_only',
    'source_lookback_ms': 1500.0,
    'destination_continuation_ms': 750.0,
    'destination_causal_cutoff': 'first_pair_available_ms_plus_750',
    'source_causal_cutoff': 'original_source_endpoint_snapshot_time',
    'feature_names': list(FEATURE_NAMES),
    'pose_keypoints': 'COCO_17_normalized_bone_lengths_with_visibility_gate_0_35',
    'missing_pose_value': 0.0,
    'model': 'Linear(N,16)+GELU+Linear(16,1)',
    'model_seeds': [2026141301, 2026141302, 2026141303],
    'folds': 3,
    'physical_world_grouping': 'same_fixed_grouped_folds_as_consumed_fit_v1',
    'learning_rate': 0.005, 'weight_decay': 0.01, 'steps': 500,
    'positive_weight': 'training_fold_neg_over_pos',
    'normalization': 'training_fold_mean_std_clamp_6',
    'threshold': 'train_fold_max_negative_plus_1e-6_no_holdout_tuning',
    'assignment': 'highest_scoring_one_to_one_source_destination_per_world',
    'strict_target': 'unchanged_frozen_all_pair_physical_person_and_counterfactual_event_utility',
    'minimum_selected_true_pairs': 3,
    'minimum_distinct_positive_worlds': 3,
    'minimum_selected_close_double_exit_pairs': 1,
    'maximum_false_positive_selections': 0,
    'minimum_passing_seeds': 2,
    'validation_generated': False, 'independent_generated': False,
}


def _sources() -> dict[str, Path]:
    return {
        'runner': Path(__file__), 'prior_world_generation': Path(probe.__file__),
        'source_census_freeze': probe.FREEZE,
        'source_pair_data': all_pairs.DATA,
        'source_pair_result': all_pairs.RESULT,
        'prior_fit': Path(fit.__file__),
        'runtime_observation': ROOT / 'pipeline/passage/training/runtime_tape.py',
    }


def freeze() -> dict[str, Any]:
    if any(path.exists() for path in (FREEZE, RESULT, DATA)):
        raise RuntimeError('trajectory experiment already frozen or run')
    probe._verify()
    payload = {
        'schema_version': 1, 'kind': 'passage_person_pair_trajectory_v1_freeze',
        'date': '2026-11-08', 'protocol': PROTOCOL,
        'question': ('Does a 750 ms causal destination continuation, plus source track history '
                     'and anonymous pose geometry, distinguish extra true exits from confusable '
                     'crowd pairings with zero false-positive debt?'),
        'training_only': True, 'production_action': 'none_P065_retained',
        'sources': {name: sha256_file(path) for name, path in _sources().items()},
    }
    probe._write(FREEZE, payload)
    return payload


def _verify() -> None:
    probe._verify()
    frozen = json.loads(FREEZE.read_text(encoding='utf-8'))
    if frozen['protocol'] != PROTOCOL or any(
        frozen['sources'].get(name) != sha256_file(path)
        for name, path in _sources().items()
    ):
        raise RuntimeError('frozen trajectory experiment protocol or source changed')


def _profile(row: Mapping[str, Any]) -> tuple[float, float, float, float, float, tuple[float, ...]]:
    """Only runtime-visible geometry; no simulator actor information."""
    left, top, right, bottom = (float(value) for value in row['bbox'])
    frame_w, frame_h = (float(value) for value in row['frame_size'])
    x, y = 0.5 * (left + right) / frame_w, 0.5 * (top + bottom) / frame_h
    height, width = (bottom - top) / frame_h, (right - left) / frame_w
    points = row.get('pose_keypoints') or []

    def length(a: int, b: int) -> float:
        if len(points) <= max(a, b) or min(float(points[a][2]), float(points[b][2])) < 0.35:
            return 0.0
        return math.hypot(float(points[a][0]) - float(points[b][0]),
                          float(points[a][1]) - float(points[b][1])) / max(bottom - top, 1.0)

    pose_mean = (sum(float(p[2]) >= 0.35 for p in points) / 17.0 if len(points) == 17 else 0.0)
    shoulder = length(5, 6)
    hip = length(11, 12)
    torso = (0.5 * (length(5, 11) + length(6, 12))
             if shoulder > 0.0 and hip > 0.0 else 0.0)
    return (x, y, height, width, float(row['detection_confidence']),
            (pose_mean, shoulder, hip, torso))


def _trace(rows: Sequence[Mapping[str, Any]], *, cutoff_ms: float,
           window_start_ms: float) -> dict[str, float]:
    """Explicit time filter prevents observations after decision-time leakage."""
    eligible = [r for r in rows if window_start_ms - 1e-7 <= float(r['timestamp_ms'])
                <= cutoff_ms + 1e-7]
    if not eligible:
        return dict(span_ms=0.0, count=0.0, dx=0.0, dy=0.0, dh=0.0,
                    x_speed=0.0, h_speed=0.0, x_curvature=0.0,
                    confidence=0.0, bbox_width=0.0,
                    pose_confidence=0.0, shoulder_width=0.0, hip_width=0.0,
                    torso_length=0.0, last_ms=-1.0, height=0.0)
    values = [_profile(row) for row in eligible]
    start_ms, end_ms = float(eligible[0]['timestamp_ms']), float(eligible[-1]['timestamp_ms'])
    span_ms = end_ms - start_ms
    dx, dy, dh = (values[-1][j] - values[0][j] for j in range(3))
    speed_scale = 1000.0 / span_ms if span_ms > 1e-6 else 0.0
    curvature = 0.0
    if len(values) >= 3:
        midpoint = len(values) // 2
        # Middle-point deviation from a straight path in normalized image x.
        fraction = (float(eligible[midpoint]['timestamp_ms']) - start_ms) / max(span_ms, 1.0)
        curvature = values[midpoint][0] - (values[0][0] + dx * fraction)
    mean = lambda seq: sum(seq) / len(seq)
    return {
        'span_ms': span_ms, 'count': float(len(values)), 'dx': dx,
        'dy': dy, 'dh': dh, 'x_speed': dx * speed_scale,
        'h_speed': dh * speed_scale, 'x_curvature': curvature,
        'confidence': mean([v[4] for v in values]),
        'bbox_width': mean([v[3] for v in values]),
        'pose_confidence': mean([v[5][0] for v in values]),
        'shoulder_width': mean([v[5][1] for v in values]),
        'hip_width': mean([v[5][2] for v in values]),
        'torso_length': mean([v[5][3] for v in values]),
        'last_ms': end_ms, 'height': values[-1][2],
    }


def causal_trajectory_features(row: Mapping[str, Any], observations: Mapping[tuple[str, int], Sequence[Mapping[str, Any]]]) -> list[float]:
    """Compute a runtime-portable feature vector without reading actor truth."""
    source_time = float(row['src_snapshot_time_ms'])
    first_available = float(row['first_available_ms'])
    destination_time = float(row['dst_snapshot_time_ms'])
    cutoff = first_available + PROTOCOL['destination_continuation_ms']
    source_trace = _trace(
        observations.get((str(row['source_slot_id']), int(row['source_track_id'])), ()),
        cutoff_ms=source_time,
        window_start_ms=source_time - PROTOCOL['source_lookback_ms'],
    )
    dest_trace = _trace(
        observations.get((str(row['destination_slot_id']), int(row['destination_track_id'])), ()),
        cutoff_ms=cutoff,
        window_start_ms=destination_time,
    )
    input_values = fit.causal_features(row)
    for trace in (source_trace, dest_trace):
        input_values.extend(trace[name] for name in (
            'span_ms', 'count', 'dx', 'dy', 'dh', 'x_speed', 'h_speed',
            'x_curvature', 'confidence', 'bbox_width', 'pose_confidence',
            'shoulder_width', 'hip_width', 'torso_length',
        ))
    input_values.extend([
        math.log(max(dest_trace['height'], 0.01) / max(source_trace['height'], 0.01)),
        abs(source_trace['shoulder_width'] - dest_trace['shoulder_width']),
        abs(source_trace['hip_width'] - dest_trace['hip_width']),
        abs(source_trace['torso_length'] - dest_trace['torso_length']),
        (max(0.0, cutoff - dest_trace['last_ms']) if dest_trace['last_ms'] >= 0.0
         else PROTOCOL['destination_continuation_ms']),
    ])
    if len(input_values) != len(FEATURE_NAMES) or not all(math.isfinite(v) for v in input_values):
        raise RuntimeError('invalid causal trajectory feature vector')
    return input_values


def _tracks(tape) -> dict[tuple[str, int], list[Mapping[str, Any]]]:
    grouped: dict[tuple[str, int], list[Mapping[str, Any]]] = defaultdict(list)
    for row in tape.observations:
        if not set(row).issubset(RUNTIME_OBSERVATION_KEYS):
            raise RuntimeError('synthetic or non-runtime field leaked into tracker tape')
        grouped[str(row['slot_id']), int(row['local_track_id'])].append(row)
    for observations in grouped.values():
        observations.sort(key=lambda item: float(item['timestamp_ms']))
    return grouped


def extract_training() -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Replay frozen world seeds; reuse fixed pair labels without recomputation."""
    pair_data = json.loads(all_pairs.DATA.read_text(encoding='utf-8'))
    if pair_data['freeze_sha256'] != sha256_file(all_pairs.FREEZE) or pair_data.get('train_only') is not True:
        raise RuntimeError('all-pair data is not bound to training-only frozen source')
    by_world: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in pair_data['rows']:
        if row['ownership'] == 'unknown' or row['p065_source_consumed'] or row['p065_destination_consumed']:
            continue
        by_world[str(row['world_id'])].append(row)
    cases, population = probe._cases()
    expected_worlds: set[str] = set()
    output: list[dict[str, Any]] = []
    for case, _labels in cases:
        # Match P065's world-key rekeying without touching the neural model.
        base_id = str(case.item.world.world_id)
        world_id = (
            f'{base_id}:echo_{case.family.rsplit("_", 1)[-1]}'
            if case.family.startswith('echo_') else base_id
        )
        if world_id not in by_world:
            continue
        expected_worlds.add(world_id)
        observations = _tracks(case.tape)
        for row in by_world[world_id]:
            output.append({**row, 'trajectory_features': causal_trajectory_features(row, observations)})
    if expected_worlds != set(by_world):
        raise RuntimeError(f'world reconstruction mismatch: missing {len(set(by_world) - expected_worlds)} worlds')
    if len(output) != sum(len(rows) for rows in by_world.values()):
        raise RuntimeError('not all frozen training pairs were reconstructed')
    return output, population


def _model(seed: int) -> nn.Module:
    torch.manual_seed(seed)
    dimension = len(FEATURE_NAMES)
    return nn.Sequential(nn.Linear(dimension, 16), nn.GELU(), nn.Linear(16, 1))


def _choose_one_to_one(rows: list[dict], scored: Sequence[tuple[int, float]]) -> list[int]:
    chosen: list[int] = []
    used_sources: set[tuple[str, int]] = set()
    used_destinations: set[tuple[str, int]] = set()
    # A sampled local track can support at most one extra event per camera.
    for index, score in sorted(scored, key=lambda pair: (-pair[1], rows[pair[0]]['world_id'],
                                                          rows[pair[0]]['source_edge_id'],
                                                          rows[pair[0]]['destination_edge_id'])):
        row = rows[index]
        source = (row['world_id'], int(row['source_edge_id']))
        destination = (row['world_id'], int(row['destination_edge_id']))
        if source in used_sources or destination in used_destinations:
            continue
        used_sources.add(source)
        used_destinations.add(destination)
        chosen.append(index)
    return chosen


def _one_fold(rows, x, labels, folds, *, holdout: int, seed: int) -> dict[str, Any]:
    train_idx = [i for i, row in enumerate(rows) if folds[audit.physical_world_id(row['world_id'])] != holdout]
    held_idx = [i for i, row in enumerate(rows) if folds[audit.physical_world_id(row['world_id'])] == holdout]
    tr = torch.tensor(train_idx, dtype=torch.long)
    te = torch.tensor(held_idx, dtype=torch.long)
    pos = int(labels[tr].sum().item())
    neg = int(len(tr) - pos)
    if not pos or not neg or not len(te):
        raise RuntimeError('fold lacks positive/negative training observations')
    center = x[tr].mean(0)
    scale = x[tr].std(0).clamp_min(1e-4)
    train_x = ((x[tr] - center) / scale).clamp(-6, 6)
    test_x = ((x[te] - center) / scale).clamp(-6, 6)
    network = _model(seed + holdout)
    optimizer = torch.optim.Adam(network.parameters(), lr=PROTOCOL['learning_rate'],
                                 weight_decay=PROTOCOL['weight_decay'])
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / pos]))
    for _ in range(PROTOCOL['steps']):
        optimizer.zero_grad()
        error = criterion(network(train_x).flatten(), labels[tr])
        error.backward()
        optimizer.step()
    with torch.no_grad():
        train_score = torch.sigmoid(network(train_x).flatten())
        test_score = torch.sigmoid(network(test_x).flatten())
    boundary = float(train_score[labels[tr] == 0].max()) + 1e-6
    candidates = [(int(te[j]), float(score)) for j, score in enumerate(test_score)
                  if float(score) > boundary]
    selected = _choose_one_to_one(rows, candidates)
    good = [i for i in selected if fit.strict_label(rows[i])]
    wrong = [i for i in selected if not fit.strict_label(rows[i])]
    return {
        'fold': holdout, 'train_rows': len(tr), 'heldout_rows': len(te),
        'train_positive': pos, 'heldout_positive': int(labels[te].sum()),
        'threshold': boundary, 'proposed_before_assignment': len(candidates),
        'selected_after_assignment': len(selected),
        'true_extra_exit_pairs': len(good), 'false_positive_pair_selections': len(wrong),
        'distinct_true_physical_worlds': len({audit.physical_world_id(rows[i]['world_id']) for i in good}),
        'close_double_exit_pairs': sum(rows[i]['family'].startswith('echo_local_double_exit') for i in good),
    }


def _gate(folds: list[dict[str, Any]]) -> dict[str, Any]:
    totals = {
        'true_extra_exit_pairs': sum(row['true_extra_exit_pairs'] for row in folds),
        'false_positive_pair_selections': sum(row['false_positive_pair_selections'] for row in folds),
        'distinct_true_physical_worlds': sum(row['distinct_true_physical_worlds'] for row in folds),
        'close_double_exit_pairs': sum(row['close_double_exit_pairs'] for row in folds),
    }
    return {**totals, 'pass': (
        totals['true_extra_exit_pairs'] >= PROTOCOL['minimum_selected_true_pairs']
        and totals['distinct_true_physical_worlds'] >= PROTOCOL['minimum_distinct_positive_worlds']
        and totals['close_double_exit_pairs'] >= PROTOCOL['minimum_selected_close_double_exit_pairs']
        and totals['false_positive_pair_selections'] <= PROTOCOL['maximum_false_positive_selections']
    )}


def run() -> dict[str, Any]:
    _verify()
    if RESULT.exists() or DATA.exists():
        raise RuntimeError('trajectory experiment already run')
    configure_development_environment()
    lower_current_process_priority()
    with exclusive_heavy_job(ROOT, action='person-pair-trajectory-v1'):
        torch.set_num_threads(1)
        rows, population = extract_training()
        probe._write(DATA, {
            'schema_version': 1, 'train_only': True, 'freeze_sha256': sha256_file(FREEZE),
            'rows': rows, 'feature_names': list(FEATURE_NAMES),
        })
        x = torch.tensor([row['trajectory_features'] for row in rows], dtype=torch.float32)
        labels = torch.tensor([float(fit.strict_label(row)) for row in rows], dtype=torch.float32)
        folds = fit.assign_folds(rows)
        evaluations = []
        for seed in PROTOCOL['model_seeds']:
            outcomes = [_one_fold(rows, x, labels, folds, holdout=i, seed=seed)
                        for i in range(PROTOCOL['folds'])]
            evaluations.append({'seed': seed, 'folds': outcomes, 'summary': _gate(outcomes)})
        passing = sum(row['summary']['pass'] for row in evaluations)
        result = {
            'schema_version': 1, 'kind': 'passage_person_pair_trajectory_v1_result',
            'date': '2026-11-08', 'freeze_sha256': sha256_file(FREEZE),
            'training_data_sha256': sha256_file(DATA),
            'population': {
                'cases': population, 'pair_rows': len(rows),
                'strict_positive_pairs': int(labels.sum().item()),
                'distinct_physical_worlds': len(folds),
                'destination_continuation_observed_rows': sum(
                    row['trajectory_features'][FEATURE_NAMES.index('destination_history_span_ms')] > 0.0
                    for row in rows),
            },
            'evaluations': evaluations, 'passing_seeds': passing,
            'decision': ('supports_new_frozen_validation_trial_not_deployment'
                         if passing >= PROTOCOL['minimum_passing_seeds']
                         else 'reject_trajectory_pair_model_before_fresh_validation'),
            'validation_generated': False, 'independent_generated': False,
            'reviewed_real_used': False, 'production_action': 'none_P065_retained',
            'next_action': ('Even a passing internal train fold requires a separately frozen fresh '
                            'validation/independent gate and live incremental parity before any promotion.'
                            if passing >= PROTOCOL['minimum_passing_seeds']
                            else 'Causal 750 ms destination history is insufficient to establish safe '
                                 'person-level event utility; do not tune on these consumed folds.'),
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
