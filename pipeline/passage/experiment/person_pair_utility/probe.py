"""Training-only census of causal person-pair evidence for a future rescue model.

No model is trained or promoted here. Synthetic actor ownership is read only
after P065 and the unmodified physical-pair sidecar have produced proposals.
This probes whether the *runtime-observable* pairs contain enough independent
positive and confusable negative cases to justify a learned utility trial.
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
from pipeline.passage.experiment.support_pair_rescue import run as prior
from pipeline.passage.training import scene_crossing as scoring
from pipeline.passage.training.crowded_worlds import (
    generate_continuous_stream_worlds, generate_dense_crowd_worlds,
    generate_local_multiplicity_worlds, generate_multi_crossing_worlds,
)
from pipeline.passage.training.curriculum import CurriculumWorld
from pipeline.passage.training.resource_policy import (
    configure_development_environment, exclusive_heavy_job, lower_current_process_priority,
)
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.train import _scorer_sources, _truth_events, samples_for_world

ROOT = Path(__file__).resolve().parents[4]
FREEZE = ROOT / 'pipeline/passage/benchmark/receipts/person-pair-utility-census-v1-freeze-20261108.json'
RESULT = ROOT / 'pipeline/passage/benchmark/receipts/person-pair-utility-census-v1-result-20261108.json'
DATA = ROOT / 'pipeline/passage/experiment/person_pair_utility/output/train-pairs-v1.json'

PROTOCOL = {
    'train_seed': 2026141101, 'train_worlds': 192,
    'broad_seed': 2026141111, 'multi_crossing_worlds': 64,
    'dense_crowd_worlds': 32, 'continuous_stream_worlds': 32,
    'local_arms': ['clean', 'ghost'],
    'rescue_delay_ms': 1500.0, 'min_source_span_ms': 500.0,
    'max_gap_ms': 1600.0,
    'minimum_distinct_positive_worlds_for_training': 20,
    'minimum_known_multi_person_negatives_for_training': 20,
    'label_tolerance_ms': 175.0,
    'independent_generated': False, 'validation_generated': False,
}


def _sources() -> dict[str, Path]:
    return {
        'probe': Path(__file__), 'p065_checkpoint': source.SOURCE,
        'source_model': Path(source.__file__),
        'physical_pair': Path(prior.__file__),
        'settlement': ROOT / 'pipeline/passage/scene_crossing.py',
        'synthetic_generation': ROOT / 'pipeline/passage/training/train.py',
        'crowded_worlds': ROOT / 'pipeline/passage/training/crowded_worlds.py',
        'echo_injector': Path(echo.__file__),
    }


def _write(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    source._write_json(path, payload)


def freeze() -> dict[str, Any]:
    if any(path.exists() for path in (FREEZE, RESULT, DATA)):
        raise RuntimeError('person-pair census already frozen or run')
    payload = {
        'schema_version': 1, 'kind': 'passage_person_pair_utility_census_v1_freeze',
        'date': '2026-11-08', 'protocol': PROTOCOL,
        'question': 'Do real causal physical-pair proposals include diverse actor-backed true exits and multi-person hard negatives sufficient to train a person-level model?',
        'scope': 'synthetic training-only feasibility; no classifier selection, validation, independent or Jetson change',
        'identity_policy': 'Offline synthetic actor labels only; no actor identity or truth passed into runtime settlement, model features, or P065.',
        'stop_rule': 'Do not train a candidate if fewer than 20 distinct physical-exit-positive worlds or fewer than 20 known multi-person negative pairs exist.',
        'sources': {name: sha256_file(path) for name, path in _sources().items()},
        'production_action': 'none_P065_retained',
    }
    _write(FREEZE, payload)
    return payload


def _verify() -> None:
    payload = json.loads(FREEZE.read_text(encoding='utf-8'))
    if payload['protocol'] != PROTOCOL or any(
        payload['sources'].get(name) != sha256_file(path)
        for name, path in _sources().items()
    ):
        raise RuntimeError('frozen person-pair census source or protocol changed')


def _actor_at_snapshot(labels, *, slot_id: str, track_id: int,
                       timestamp_ms: float, tolerance_ms: float) -> str | None:
    """Require unambiguous, nearby synthetic ownership; never infer missing labels."""
    near = [
        (abs(float(row['timestamp_ms']) - timestamp_ms), _scorer_sources(row))
        for row in labels
        if str(row['slot_id']) == slot_id and int(row['local_track_id']) == track_id
        and abs(float(row['timestamp_ms']) - timestamp_ms) <= tolerance_ms
    ]
    if not near:
        return None
    closest = min(distance for distance, _actors in near)
    owners = {actor for distance, actors in near
              if distance <= closest + 1e-4 for actor in actors}
    return next(iter(owners)) if len(owners) == 1 else None


class PairCensus(prior.PersonBackedExitRescue):
    """Observe valid sidecar pair candidates without altering any decisions."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._in_sidecar = False
        self._sample_counts = (0, 0)
        self.pairs: list[dict[str, Any]] = []

    def settle_frame(self, frame, probabilities) -> None:
        self._sample_counts = tuple(int(mask.sum().item()) for mask in frame.people_mask)
        super().settle_frame(frame, probabilities)

    def _try_rescue(self, now_ms: float) -> None:
        before = len(self.rescue_provenance)
        self._in_sidecar = True
        try:
            super()._try_rescue(now_ms)
        finally:
            self._in_sidecar = False
        emitted = {
            (int(row['source_edge_id']), int(row['destination_edge_id']))
            for row in self.rescue_provenance[before:]
        }
        for row in self.pairs:
            if row['emitted'] is None:
                row['emitted'] = (row['source_edge_id'], row['destination_edge_id']) in emitted

    def _cross_camera_support_pair(self, **kwargs: Any):
        pair = super()._cross_camera_support_pair(**kwargs)
        if not self._in_sidecar or pair is None:
            return pair
        source_edge, dest_edge = int(pair[1]), int(pair[3])
        source_snap = self._support_edge_endpoint.get(source_edge)
        dest_snap = self._support_edge_endpoint.get(dest_edge)
        source_life = self._support_edge_lifecycle.get(source_edge)
        dest_life = self._support_edge_lifecycle.get(dest_edge)
        if any(item is None for item in (source_snap, dest_snap, source_life, dest_life)):
            return pair
        now_ms = float(kwargs['now_ms'])
        prior_exit_ages = [now_ms - float(row['emitted_at_ms']) for row in self._events
                           if row['direction'] == 'exit' and 0 <= now_ms - float(row['emitted_at_ms']) <= 3000]
        self.pairs.append({
            'source_edge_id': source_edge, 'destination_edge_id': dest_edge,
            'source_slot_id': source_life.slot_id, 'source_track_id': int(source_life.local_track_id),
            'destination_slot_id': dest_life.slot_id, 'destination_track_id': int(dest_life.local_track_id),
            'src_snapshot_time_ms': float(source_snap.timestamp_ms),
            'dst_snapshot_time_ms': float(dest_snap.timestamp_ms),
            'event_time_ms': 0.5 * (float(pair[0]) + float(pair[2])),
            'gap_ms': float(pair[2]) - float(pair[0]),
            'source_cx': float(source_snap.cx), 'source_cy': float(source_snap.cy),
            'source_height': float(source_snap.height),
            'source_vx': float(source_snap.vx_750), 'source_vh': float(source_snap.vh_750),
            'source_confidence': float(source_snap.confidence),
            'source_observed_span_ms': float(source_snap.observed_span_ms),
            'destination_cx': float(dest_snap.cx), 'destination_cy': float(dest_snap.cy),
            'destination_height': float(dest_snap.height),
            'destination_confidence': float(dest_snap.confidence),
            'destination_observed_span_ms': float(dest_snap.observed_span_ms),
            'source_count': self._sample_counts[0],
            'destination_count': self._sample_counts[1],
            'prior_p065_exit_count_3s': len(prior_exit_ages),
            'nearest_p065_exit_age_ms': min(prior_exit_ages) if prior_exit_ages else None,
            'emitted': None,
        })
        return pair


def _cases():
    cases: list[tuple[Any, tuple[Mapping[str, Any], ...]]] = []
    counts = Counter()
    for world in generate_local_multiplicity_worlds(
        PROTOCOL['train_worlds'], split='person-pair-census-v1-train',
        base_seed=PROTOCOL['train_seed'],
    ):
        if world.pattern not in births.PATTERNS:
            continue
        item = CurriculumWorld(family=world.pattern, world=world)
        built = samples_for_world(item, retain_scorer_labels=True, start_observe_seconds=1.0)
        if built.tape is None:
            raise RuntimeError('missing synthetic source tape')
        actor = next((e.actor_id for e in _truth_events(item) if e.direction == 'exit'), None)
        if actor is None:
            actor = next((p.actor_id for p in world.actors if p.scenario == 'inside_passby'), None)
        if actor is None:
            raise RuntimeError('missing source actor for local multiplicity world')
        destination = actor
        if not any(row.get('actor_id') == actor and row.get('camera_role') == 'outside'
                   for row in built.scorer_labels):
            destination = next((p.actor_id for p in world.actors if p.scenario == 'hall_passby'), '')
        injected, meta = echo._inject(
            built.tape, built.scorer_labels, actor=actor,
            destination_actor=destination, echo_frames=2, destination_rebirth=False,
        )
        if int(meta.get('ghost_frames', 0)) != 2:
            continue
        observable = frozenset(built.observable_event_keys)
        cases.extend((
            (births.Case(item, built.tape, observable, f'echo_{world.pattern}_clean'), built.scorer_labels),
            (births.Case(item, injected, observable, f'echo_{world.pattern}_ghost'), built.scorer_labels),
        ))
        counts[world.pattern] += 1
    for offset, (family, generator, size) in enumerate((
        ('multi_crossing', generate_multi_crossing_worlds, PROTOCOL['multi_crossing_worlds']),
        ('dense_crowd', generate_dense_crowd_worlds, PROTOCOL['dense_crowd_worlds']),
        ('continuous_stream', generate_continuous_stream_worlds, PROTOCOL['continuous_stream_worlds']),
    )):
        for world in generator(size, split=f'person-pair-census-v1-train-{family}',
                               base_seed=PROTOCOL['broad_seed'] + 101 * offset):
            item = CurriculumWorld(family=family, world=world)
            built = samples_for_world(item, retain_scorer_labels=True, start_observe_seconds=1.0)
            if built.tape is None:
                raise RuntimeError('missing broad source tape')
            cases.append((births.Case(item, built.tape,
                                     frozenset(built.observable_event_keys), family), built.scorer_labels))
            counts[family] += 1
    return cases, dict(counts)


def _annotate(row: Mapping[str, Any], labels, truths) -> dict[str, Any]:
    fields = dict(row)
    s = _actor_at_snapshot(labels, slot_id=row['source_slot_id'],
                           track_id=row['source_track_id'],
                           timestamp_ms=row['src_snapshot_time_ms'],
                           tolerance_ms=PROTOCOL['label_tolerance_ms'])
    d = _actor_at_snapshot(labels, slot_id=row['destination_slot_id'],
                           track_id=row['destination_track_id'],
                           timestamp_ms=row['dst_snapshot_time_ms'],
                           tolerance_ms=PROTOCOL['label_tolerance_ms'])
    fields['ownership'] = ('unknown' if s is None or d is None else
                           'same_actor' if s == d else 'different_actors')
    fields['physical_exit'] = (
        s is not None and s == d and any(
            t.actor_id == s and t.direction == 'exit'
            and abs(float(t.timestamp_ms) - row['event_time_ms']) <= 1800
            for t in truths
        )
    ) if fields['ownership'] != 'unknown' else None
    return fields


def _census(rows: list[dict[str, Any]]) -> dict[str, Any]:
    emitted = [row for row in rows if row['emitted']]
    known = [row for row in emitted if row['ownership'] != 'unknown']
    positive_worlds = {row['world_id'] for row in known if row['physical_exit']}
    multi_negatives = [row for row in known if row['family'] == 'multi_crossing'
                       and row['physical_exit'] is False]
    counts = Counter((row['family'], str(row['ownership'])) for row in emitted)
    enough = (len(positive_worlds) >= PROTOCOL['minimum_distinct_positive_worlds_for_training']
              and len(multi_negatives) >= PROTOCOL['minimum_known_multi_person_negatives_for_training'])
    return {
        'emitted_pair_proposals': len(emitted),
        'known_ownership_proposals': len(known),
        'unknown_ownership_proposals': len(emitted) - len(known),
        'same_actor_pairs': sum(r['ownership'] == 'same_actor' for r in known),
        'different_actor_pairs': sum(r['ownership'] == 'different_actors' for r in known),
        'physical_exit_pairs': sum(r['physical_exit'] is True for r in known),
        'distinct_physical_exit_worlds': len(positive_worlds),
        'known_multi_person_negative_pairs': len(multi_negatives),
        'by_family_and_ownership': {f'{fam}:{ownership}': n for (fam, ownership), n in sorted(counts.items())},
        'sufficient_for_model_training': enough,
    }


def run() -> dict[str, Any]:
    _verify()
    if RESULT.exists() or DATA.exists():
        raise RuntimeError('person-pair census already completed')
    configure_development_environment()
    lower_current_process_priority()
    with exclusive_heavy_job(ROOT, action='person-pair-utility-census-v1'):
        model, metadata, digest = source._source_model()
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device).eval().requires_grad_(False)
        thresholds = tuple(tuple(float(v) for v in row) for row in metadata['thresholds'])
        prominence = float(metadata['architecture']['peak_prominence'])
        cases, population = _cases()
        examples = [prior._arm_truth(births._model_example(c, c.tape)) for c, _ in cases]
        logits = scoring._logits_for_examples(model, examples, device=device)
        observations = []
        for (case, labels), example, predictions in zip(cases, examples, logits, strict=True):
            owner = PairCensus(
                run_id=example.world_id, thresholds=thresholds, peak_prominence=prominence,
                delay_ms=PROTOCOL['rescue_delay_ms'],
                min_source_span_ms=PROTOCOL['min_source_span_ms'],
                max_gap_ms=PROTOCOL['max_gap_ms'],
            )
            frames = scoring._calibration_frames(example)
            for index, (frame, probs) in enumerate(zip(frames, torch.sigmoid(predictions).tolist(), strict=True)):
                if example.endpoint_edges:
                    owner._record_support_endpoint_lifecycle(example.endpoint_edges[index])
                owner.settle_frame(frame, probs)
            if frames:
                owner.flush(float(frames[-1].timestamp_ms) + owner.settle_ms)
            for row in owner.pairs:
                if not row['emitted']:
                    continue
                annotated = _annotate(row, labels, example.truth_events)
                annotated.update(world_id=example.world_id, family=example.family)
                observations.append(annotated)
        census = _census(observations)
        _write(DATA, {'schema_version': 1, 'train_only': True, 'rows': observations,
                      'source_p065_sha256': digest, 'freeze_sha256': sha256_file(FREEZE)})
        result = {
            'schema_version': 1, 'kind': 'passage_person_pair_utility_census_v1_result',
            'date': '2026-11-08', 'freeze_sha256': sha256_file(FREEZE),
            'source_p065_sha256': digest, 'population': population, 'census': census,
            'train_data_sha256': sha256_file(DATA),
            'decision': ('supports_training_only_person_pair_model' if census['sufficient_for_model_training']
                         else 'insufficient_supervision_do_not_train'),
            'independent_generated': False, 'validation_generated': False,
            'reviewed_real_used': False, 'production_action': 'none_P065_retained',
            'next_action': ('Train a small grouped, causal pair ranker before freezing new validation.'
                            if census['sufficient_for_model_training'] else
                            'Improve source/destination identity supervision and confusable physical-exit coverage, not fixed geometry thresholds.'),
        }
        _write(RESULT, result)
        _verify()
        return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--freeze', action='store_true')
    group.add_argument('--run', action='store_true')
    args = parser.parse_args()
    print(json.dumps(freeze() if args.freeze else run(), indent=2), flush=True)
