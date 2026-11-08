"""Conservative posthoc integrity audit of all-pair synthetic utility labels.

The canonical event matcher does not identify the person behind a predicted
event. A wrongly paired person can coincidentally match a missed truth event
in time. Such a score improvement is *not* a safe person-level rescue label.
This audit never relaxes the frozen v1 coverage gates or selects a classifier.
"""

from __future__ import annotations

import json

from pipeline.passage.experiment.person_pair_utility import all_pairs, audit, probe
from pipeline.passage.training.source_binding import sha256_file

AUDIT = probe.ROOT / 'pipeline/passage/benchmark/receipts/person-pair-all-hypotheses-v1-strict-audit-20261108.json'


def strict_coverage(rows: list[dict]) -> dict:
    match_without_person = [row for row in rows
                            if row['event_utility_positive'] and row['physical_exit'] is not True]
    physically_supported = [row for row in rows
                            if row['event_utility_positive'] and row['physical_exit'] is True]
    extra_safe = [row for row in physically_supported
                  if not row['already_p065_supported_pair']
                  and not row['p065_source_consumed']
                  and not row['p065_destination_consumed']]
    unique_worlds = {audit.physical_world_id(row['world_id']) for row in extra_safe}
    return {
        'event_matcher_positive_without_physical_same_person_exit': len(match_without_person),
        'event_matcher_positive_with_physical_same_person_exit': len(physically_supported),
        'strict_unconsumed_physically_valid_positive_pairs': len(extra_safe),
        'strict_positive_physical_worlds': len(unique_worlds),
        'minimum_distinct_true_extra_exit_worlds': all_pairs.PROTOCOL['require_distinct_additional_tp_worlds'],
        'strict_additional_event_utility_sufficient': (
            len(unique_worlds) >= all_pairs.PROTOCOL['require_distinct_additional_tp_worlds']),
    }


def run() -> dict:
    all_pairs._verify()
    if AUDIT.exists():
        raise RuntimeError('strict all-pair utility audit already exists')
    result = json.loads(all_pairs.RESULT.read_text(encoding='utf-8'))
    data = json.loads(all_pairs.DATA.read_text(encoding='utf-8'))
    if data.get('train_only') is not True or data.get('freeze_sha256') != sha256_file(all_pairs.FREEZE):
        raise RuntimeError('all-pair training data not bound to frozen protocol')
    if result.get('train_data_sha256') != sha256_file(all_pairs.DATA):
        raise RuntimeError('all-pair result not bound to training data')
    coverage = strict_coverage(data['rows'])
    payload = {
        'schema_version': 1,
        'kind': 'passage_person_pair_all_hypotheses_v1_strict_audit',
        'date': '2026-11-08', 'freeze_sha256': sha256_file(all_pairs.FREEZE),
        'result_sha256': sha256_file(all_pairs.RESULT),
        'train_data_sha256': sha256_file(all_pairs.DATA),
        'population': 'previously_consumed_training_only',
        'coverage': coverage,
        'decision': 'strict_positive_coverage_only_no_model_selection',
        'interpretation': ('An event-matcher improvement does not prove a correct person pair. '
                           'Only proposals with same-actor physical crossing, unconsumed source '
                           'and destination, and no P065-supported pair can count toward the '
                           'conservative positive training feasibility gate.'),
        'production_action': 'none_P065_retained',
        'validation_generated': False, 'independent_generated': False,
    }
    probe._write(AUDIT, payload)
    return payload


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
