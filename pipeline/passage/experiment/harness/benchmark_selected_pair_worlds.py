"""Compare exact consumed-training selective replay with historical full replay.

No new training or validation population is generated. This is a harness
performance and feature-parity trial on 3 already-consumed cases: an unmodified
close double exit, its injected-echo counterpart, and a multi-person crossing.
"""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import torch

from pipeline.passage.experiment.auxiliary_relation_event_path import run as teacher
from pipeline.passage.experiment.causal_token_echo import run as births
from pipeline.passage.experiment.harness import selected_pair_worlds as selective
from pipeline.passage.experiment.person_pair_utility import fit, probe, trajectory
from pipeline.passage.training import scene_crossing as scoring
from pipeline.passage.training.resource_policy import (
    configure_development_environment, exclusive_heavy_job, lower_current_process_priority,
)
from pipeline.passage.training.source_binding import sha256_file


ROOT = probe.ROOT
RESULT = ROOT / 'pipeline/passage/benchmark/receipts/passage-harness-selected-replay-v1-20261108.json'
MINIMUM_REAL_SPEEDUP = 3.0


def _fingerprint(case, labels):
    # Include the complete runtime tape, not merely world/time identifiers.
    document = {
        'tape': asdict(case.tape), 'labels': labels,
        'family': case.family,
        'observable': sorted(case.observable),
        'world_id': selective.case_key(case),
    }
    payload = json.dumps(document, sort_keys=True, separators=(',', ':'), default=str)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def _selected_ids():
    data = json.loads(trajectory.DATA.read_text(encoding='utf-8'))
    if not data.get('train_only') or data['freeze_sha256'] != sha256_file(trajectory.FREEZE):
        raise RuntimeError('not frozen consumed training-only rows')
    strict = [row for row in data['rows'] if fit.strict_label(row)]
    clean = next(row['world_id'] for row in strict
                 if row['family'] == 'echo_local_double_exit_clean')
    multi = next(row['world_id'] for row in strict if row['family'] == 'multi_crossing')
    return [clean, clean.replace(':echo_clean', ':echo_ghost'), multi]


def run():
    if RESULT.exists():
        raise RuntimeError('already benchmarked the immutable harness comparison')
    configure_development_environment()
    lower_current_process_priority()
    with exclusive_heavy_job(ROOT, action='passage-selected-replay-harness-benchmark'):
        torch.set_num_threads(1)
        chosen = _selected_ids()
        print(json.dumps({'phase': 'selective_replay_start', 'requested': chosen}), flush=True)
        start = time.perf_counter()
        short = selective.select_consumed_training_cases(chosen)
        selected_seconds = time.perf_counter() - start
        if len(short) != 3:
            raise RuntimeError('selected builder returned an incorrect population')
        short_keys = [selective.case_key(case) for case, _ in short]
        short_hashes = {selective.case_key(case): _fingerprint(case, labels)
                        for case, labels in short}
        print(json.dumps({'phase': 'selective_replay_complete',
                          'cases': len(short), 'seconds': round(selected_seconds, 3)}), flush=True)

        print(json.dumps({'phase': 'historical_full_reference_replay_start'}), flush=True)
        start = time.perf_counter()
        all_cases, population = probe._cases()
        full_seconds = time.perf_counter() - start
        full_selected = {selective.case_key(case): (case, labels)
                         for case, labels in all_cases if selective.case_key(case) in set(chosen)}
        if len(full_selected) != len(chosen):
            raise RuntimeError('reference replay lacks selected cases')
        identical = all(
            short_hashes[key] == _fingerprint(*full_selected[key])
            and case.tape == full_selected[key][0].tape
            and labels == full_selected[key][1]
            for (case, labels), key in zip(short, short_keys, strict=True)
        )
        print(json.dumps({'phase': 'reference_replay_complete',
                          'full_cases': len(all_cases), 'seconds': round(full_seconds, 3),
                          'identical_runtime_and_offline_data': identical}), flush=True)
        if not identical:
            raise RuntimeError('selective training replay changed the reference data')

        # A second safeguard: the exact feature tensors and P065 event logits
        # must match, not just the original tracked observations.
        selected_examples = [births._model_example(case, case.tape) for case, _ in short]
        reference_examples = [births._model_example(full_selected[key][0], full_selected[key][0].tape)
                              for key in short_keys]
        tensor_keys = ('timestamps_ms', 'people', 'people_mask', 'camera_meta',
                       'event_labels', 'event_supervision_mask')
        tensors_equal = all(
            all(torch.equal(getattr(s, name), getattr(r, name)) for name in tensor_keys)
            and s.truth_events == r.truth_events
            and s.observable_event_keys == r.observable_event_keys
            and s.endpoint_edges == r.endpoint_edges
            for s, r in zip(selected_examples, reference_examples, strict=True)
        )
        if not tensors_equal:
            raise RuntimeError('Passage neural features differ from historical replay')
        model, _meta, _digest = teacher._source_model()
        logits_short = scoring._logits_for_examples(model, selected_examples, device=torch.device('cpu'))
        logits_full = scoring._logits_for_examples(model, reference_examples, device=torch.device('cpu'))
        logits_equal = all(torch.equal(a, b) for a, b in zip(logits_short, logits_full, strict=True))
        if not logits_equal:
            raise RuntimeError('P065 logits differ between selective and full replay')

        ratio = full_seconds / selected_seconds if selected_seconds > 0.0 else float('inf')
        if not ratio >= MINIMUM_REAL_SPEEDUP:
            raise RuntimeError(f'selective replay fails preregistered {MINIMUM_REAL_SPEEDUP}x gain: {ratio:.3f}')
        receipt = {
            'schema_version': 1, 'kind': 'passage_selected_replay_harness_benchmark',
            'date': '2026-11-08',
            'population': 'previously_consumed_person_pair_census_v1_training_only',
            'selected_world_ids': chosen, 'selected_case_count': len(short),
            'reference_case_count': len(all_cases),
            'reference_population': population,
            'selected_build_seconds': round(selected_seconds, 3),
            'full_reference_build_seconds': round(full_seconds, 3),
            'build_speedup': round(ratio, 2),
            'minimum_acceptable_speedup': MINIMUM_REAL_SPEEDUP,
            'runtime_tapes_and_hidden_labels_identical': identical,
            'neural_features_identical': tensors_equal,
            'p065_teacher_logits_identical': logits_equal,
            'selected_tape_sha256': short_hashes,
            'binding': {
                'selector_sha256': sha256_file(Path(selective.__file__)),
                'benchmark_sha256': sha256_file(Path(__file__)),
                'original_census_sha256': sha256_file(Path(probe.__file__)),
                'training_input_sha256': sha256_file(trajectory.DATA),
                'p065_checkpoint_sha256': sha256_file(teacher.SOURCE),
            },
            'decision': 'accept_harness_replay_speedup_identical_p065_evidence',
            'validation_generated': False, 'independent_generated': False,
            'production_action': 'none_P065_retained',
        }
        probe._write(RESULT, receipt)
        print(json.dumps(receipt, indent=2), flush=True)
        return receipt


if __name__ == '__main__':
    run()
