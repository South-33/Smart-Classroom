"""Training-only physical pairing census before P065's uniqueness/consumption veto.

Enumerate all time-plausible person-backed loss-to-birth pairs from unchanged
P065 runtime state. Offline synthetic actor IDs and counterfactual event utility
are attached after replay. Never use either as a runtime input.

This tests the *proposal bottleneck* found in the frozen v1 census. It reuses
the consumed v1 training worlds and does not generate validation/independent
data, select a deployment rule, or train on the Jetson.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any, Mapping

import torch

from pipeline.passage.experiment.auxiliary_relation_event_path import run as source
from pipeline.passage.experiment.causal_token_echo import run as births
from pipeline.passage.experiment.person_pair_utility import audit, probe
from pipeline.passage.experiment.support_pair_rescue import run as prior
from pipeline.passage.scene_crossing import SceneCrossingSettlement
from pipeline.passage.settlement import SettledEvent
from pipeline.passage.training import scene_crossing as scoring
from pipeline.passage.training.resource_policy import (
    configure_development_environment, exclusive_heavy_job, lower_current_process_priority,
)
from pipeline.passage.training.runtime_replay import settled_events_from_snapshot
from pipeline.passage.training.source_binding import sha256_file

ROOT = probe.ROOT
FREEZE = ROOT / 'pipeline/passage/benchmark/receipts/person-pair-all-hypotheses-v1-freeze-20261108.json'
RESULT = ROOT / 'pipeline/passage/benchmark/receipts/person-pair-all-hypotheses-v1-result-20261108.json'
DATA = ROOT / 'pipeline/passage/experiment/person_pair_utility/output/all-pairs-train-v1.json'

PROTOCOL = {
    'training_source': 'reuse_person_pair_utility_census_v1_frozen_train_worlds_only',
    'max_handoff_gap_ms': 2500.0,
    'source_min_observed_span_ms': 0.0,
    'destination_requires_birth_backed_arrival': True,
    'include_already_p065_consumed_and_competing_pairs': True,
    'candidate_event_delay_ms': 1500.0,
    'require_distinct_identity_positive_worlds': 20,
    'require_distinct_multi_person_negative_worlds': 20,
    'require_distinct_additional_tp_worlds': 10,
    'source_identity': 'nearest_unambiguous_synthetic_label_offline_only',
    'event_utility': 'single_candidate_added_to_unchanged_P065_events_and_canonical_matcher',
    'validation_generated': False, 'independent_generated': False,
}


def _sources() -> dict[str, Path]:
    return {
        'runner': Path(__file__), 'v1_probe': Path(probe.__file__),
        'v1_training_freeze': probe.FREEZE,
        'p065_checkpoint': source.SOURCE,
        'settlement': ROOT / 'pipeline/passage/scene_crossing.py',
        'scorer': ROOT / 'pipeline/passage/training/train.py',
    }


def freeze() -> dict[str, Any]:
    if any(path.exists() for path in (FREEZE, RESULT, DATA)):
        raise RuntimeError('all-pair hypothesis census already frozen or run')
    probe._verify()
    payload = {
        'schema_version': 1, 'kind': 'passage_person_pair_all_hypotheses_v1_freeze',
        'date': '2026-11-08', 'protocol': PROTOCOL,
        'question': 'Does P065 uniqueness/consumption remove the person-pair hard examples needed for safe learned physical event utility?',
        'population_policy': 'Reuse only already consumed v1 synthetic train worlds; no fresh validation or independent opened.',
        'training_gate': ('Stop without classifier unless identity-positive worlds, hard-negative worlds, '
                          'and missed-true-exit worlds independently satisfy the frozen minima.'),
        'sources': {name: sha256_file(path) for name, path in _sources().items()},
        'production_action': 'none_P065_retained',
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
        raise RuntimeError('frozen all-pair census source or protocol changed')


def candidate_pairs(source_edges, destination_edges, source_snapshots,
                    destination_birth_ids, *, max_gap_ms: float):
    """Pure causal pairing; retain competing edges instead of choosing the latest."""
    candidates = []
    for dest_id, dest_ms, _capacity in destination_edges:
        if dest_id not in destination_birth_ids or dest_id not in source_snapshots:
            continue
        for src_id, src_ms, _capacity in source_edges:
            if src_id not in source_snapshots or not 0.0 <= dest_ms - src_ms <= max_gap_ms:
                continue
            if source_snapshots[src_id].observed_span_ms < PROTOCOL['source_min_observed_span_ms']:
                continue
            candidates.append((int(src_id), int(dest_id), float(src_ms), float(dest_ms)))
    return candidates


class AllPairs(SceneCrossingSettlement):
    """P065 is unchanged; only observe already-formed physical edge hypotheses."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.rows: dict[tuple[int, int], dict[str, Any]] = {}
        self.p065_supported_pairs: set[tuple[int, int]] = set()

    def _emit_decoded(self, **kwargs) -> None:
        pair = kwargs.get('support_pair')
        if pair is not None and kwargs['decoded'].direction == 'exit':
            self.p065_supported_pairs.add((int(pair[1]), int(pair[3])))
        super()._emit_decoded(**kwargs)

    def settle_frame(self, frame, probabilities) -> None:
        super().settle_frame(frame, probabilities)
        now_ms = float(frame.timestamp_ms)
        snapshots = self._support_edge_endpoint
        lifecycle = self._support_edge_lifecycle
        pairs = candidate_pairs(
            self._support_departure_edges[0], self._support_arrival_edges[1],
            snapshots, self._birth_backed_arrival_edge_ids,
            max_gap_ms=PROTOCOL['max_handoff_gap_ms'],
        )
        sources_per_destination = Counter(dst for _src, dst, _a, _b in pairs)
        destinations_per_source = Counter(src for src, _dst, _a, _b in pairs)
        consumed = self._consumed_support_edge_count[1]
        event_ages = [now_ms - float(event['emitted_at_ms']) for event in self._events
                      if event['direction'] == 'exit' and 0 <= now_ms - float(event['emitted_at_ms']) <= 3000]
        count_at_frame = tuple(int(mask.sum().item()) for mask in frame.people_mask)
        for src_id, dst_id, src_ms, dst_ms in pairs:
            if (src_id, dst_id) in self.rows or src_id not in lifecycle or dst_id not in lifecycle:
                continue
            src, dst = snapshots[src_id], snapshots[dst_id]
            self.rows[(src_id, dst_id)] = {
                'source_edge_id': src_id, 'destination_edge_id': dst_id,
                'source_slot_id': lifecycle[src_id].slot_id,
                'source_track_id': int(lifecycle[src_id].local_track_id),
                'destination_slot_id': lifecycle[dst_id].slot_id,
                'destination_track_id': int(lifecycle[dst_id].local_track_id),
                'src_snapshot_time_ms': float(src.timestamp_ms),
                'dst_snapshot_time_ms': float(dst.timestamp_ms),
                'event_time_ms': 0.5 * (src_ms + dst_ms),
                'first_available_ms': now_ms,
                'gap_ms': dst_ms - src_ms,
                'source_cx': float(src.cx), 'source_cy': float(src.cy),
                'source_height': float(src.height), 'source_vx': float(src.vx_750),
                'source_vh': float(src.vh_750), 'source_confidence': float(src.confidence),
                'source_observed_span_ms': float(src.observed_span_ms),
                'destination_cx': float(dst.cx), 'destination_cy': float(dst.cy),
                'destination_height': float(dst.height),
                'destination_confidence': float(dst.confidence),
                'destination_observed_span_ms': float(dst.observed_span_ms),
                'competing_source_count': sources_per_destination[dst_id],
                'competing_destination_count': destinations_per_source[src_id],
                'p065_source_consumed': consumed.get(src_id, 0) > 0,
                'p065_destination_consumed': consumed.get(dst_id, 0) > 0,
                'prior_p065_exit_count_3s': len(event_ages),
                'nearest_p065_exit_age_ms': min(event_ages) if event_ages else None,
                'inside_count': count_at_frame[0],
                'outside_count': count_at_frame[1],
            }


def _score(events, example):
    return scoring._score_settled_events(
        events, truth_events=example.truth_events,
        observable_event_keys=example.observable_event_keys,
        family_by_stream={example.world_id: example.family},
        event_association_ms=scoring.DEFAULT_EVENT_ASSOCIATION_MS,
    )


def _event_utility(row, baseline_events, example, base_metric):
    # The hypothetical event is *only* constructed in the offline evaluator.
    # It never reaches P065 or the pair features.
    event = SettledEvent(
        stream_id=example.world_id, direction='exit',
        emitted_at_ms=float(row['first_available_ms']) + PROTOCOL['candidate_event_delay_ms'],
        evidence_ids=(f'hypothesis:{row["source_edge_id"]}:{row["destination_edge_id"]}',),
        evidence_timestamps_ms=(float(row['event_time_ms']),), settlement='paired',
    )
    metrics = _score((*baseline_events, event), example)
    base = base_metric['confusion']; changed = metrics['confusion']
    deltas = {
        'tp': int(changed['tp'] - base['tp']),
        'fp': int(changed['fp'] - base['fp']),
        'duplicates': int(metrics['duplicates'] - base_metric['duplicates']),
        'wrong_direction': int(metrics['wrong_direction'] - base_metric['wrong_direction']),
    }
    return deltas, bool(deltas['tp'] == 1 and deltas['fp'] == 0
                        and deltas['duplicates'] <= 0 and deltas['wrong_direction'] <= 0)


def summarize(rows: list[dict]) -> dict:
    positive_worlds = {audit.physical_world_id(r['world_id']) for r in rows
                       if r['physical_exit'] is True}
    multi_negative_worlds = {audit.physical_world_id(r['world_id']) for r in rows
                             if r['family'] == 'multi_crossing' and r['physical_exit'] is False}
    useful_worlds = {audit.physical_world_id(r['world_id']) for r in rows if r['event_utility_positive']}
    checks = {
        'identity_positive_worlds': len(positive_worlds) >= PROTOCOL['require_distinct_identity_positive_worlds'],
        'multi_person_negative_worlds': len(multi_negative_worlds) >= PROTOCOL['require_distinct_multi_person_negative_worlds'],
        'additional_tp_worlds': len(useful_worlds) >= PROTOCOL['require_distinct_additional_tp_worlds'],
    }
    return {
        'candidate_pairs': len(rows),
        'known_ownership': sum(r['ownership'] != 'unknown' for r in rows),
        'same_actor_exit_pairs': sum(r['physical_exit'] is True for r in rows),
        'distinct_same_actor_exit_worlds': len(positive_worlds),
        'different_actor_pairs': sum(r['ownership'] == 'different_actors' for r in rows),
        'distinct_multi_person_negative_worlds': len(multi_negative_worlds),
        'already_p065_supported_pairs': sum(r['already_p065_supported_pair'] for r in rows),
        'event_useful_additional_tp_pairs': sum(r['event_utility_positive'] for r in rows),
        'event_useful_distinct_worlds': len(useful_worlds),
        'by_family': dict(sorted(Counter(r['family'] for r in rows).items())),
        'checks': checks, 'sufficient_for_event_utility_trial': all(checks.values()),
    }


def run() -> dict[str, Any]:
    _verify()
    if RESULT.exists() or DATA.exists():
        raise RuntimeError('all-pair hypothesis census already completed')
    configure_development_environment()
    lower_current_process_priority()
    with exclusive_heavy_job(ROOT, action='person-pair-all-hypotheses-v1'):
        model, meta, digest = source._source_model()
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device).eval().requires_grad_(False)
        thresholds = tuple(tuple(float(v) for v in row) for row in meta['thresholds'])
        prominence = float(meta['architecture']['peak_prominence'])
        cases, population = probe._cases()
        examples = [prior._arm_truth(births._model_example(case, case.tape)) for case, _ in cases]
        logits = scoring._logits_for_examples(model, examples, device=device)
        rows = []
        for (case, labels), example, prediction in zip(cases, examples, logits, strict=True):
            owner = AllPairs(run_id=example.world_id, thresholds=thresholds, peak_prominence=prominence)
            frames = scoring._calibration_frames(example)
            for i, (frame, probs) in enumerate(zip(frames, torch.sigmoid(prediction).tolist(), strict=True)):
                if example.endpoint_edges:
                    owner._record_support_endpoint_lifecycle(example.endpoint_edges[i])
                owner.settle_frame(frame, probs)
            if frames:
                owner.flush(float(frames[-1].timestamp_ms) + owner.settle_ms)
            events = settled_events_from_snapshot({'events': list(owner._events)}, stream_id=example.world_id)
            baseline = _score(events, example)
            for row in owner.rows.values():
                annotated = probe._annotate(row, labels, example.truth_events)
                annotated['already_p065_supported_pair'] = (
                    row['source_edge_id'], row['destination_edge_id']) in owner.p065_supported_pairs
                delta, useful = _event_utility(annotated, events, example, baseline)
                annotated.update(world_id=example.world_id, family=example.family,
                                 event_delta=delta, event_utility_positive=useful)
                rows.append(annotated)
        summary = summarize(rows)
        probe._write(DATA, {'schema_version': 1, 'train_only': True,
                            'freeze_sha256': sha256_file(FREEZE), 'rows': rows})
        result = {
            'schema_version': 1, 'kind': 'passage_person_pair_all_hypotheses_v1_result',
            'date': '2026-11-08', 'freeze_sha256': sha256_file(FREEZE),
            'source_p065_sha256': digest, 'population': population,
            'summary': summary, 'train_data_sha256': sha256_file(DATA),
            'decision': ('supports_training_only_event_utility_trial' if summary['sufficient_for_event_utility_trial']
                         else 'insufficient_event_utility_supervision_do_not_train'),
            'independent_generated': False, 'validation_generated': False,
            'reviewed_real_used': False, 'production_action': 'none_P065_retained',
            'next_action': 'No model or deployment from synthetic-only information; collect diverse counterfactual event-utility positives before freezing a learned candidate.',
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
