"""Independent-scene accounting for the frozen training-only pair census.

The clean and injected-echo arms share one synthetic physical world. They must
not count as separate positive or hard-negative worlds when deciding whether
there is enough supervision to build a person-level model.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json

from pipeline.passage.experiment.person_pair_utility import probe
from pipeline.passage.training.source_binding import sha256_file

AUDIT = probe.ROOT / 'pipeline/passage/benchmark/receipts/person-pair-utility-census-v1-coverage-audit-20261108.json'


def physical_world_id(world_id: str) -> str:
    """Only two explicitly duplicated intervention arms belong to one world."""
    prefix, marker, arm = world_id.rpartition(':echo_')
    return prefix if marker and arm in ('clean', 'ghost') else world_id


def coverage(rows: list[dict]) -> dict:
    emitted = [r for r in rows if r.get('emitted') is True]
    positive_worlds = {physical_world_id(r['world_id']) for r in emitted
                       if r.get('physical_exit') is True}
    hard_negative_worlds = {physical_world_id(r['world_id']) for r in emitted
                            if r.get('family') == 'multi_crossing'
                            and r.get('physical_exit') is False}
    positive_by_arm = Counter(r['family'] for r in emitted if r.get('physical_exit') is True)
    by_world = defaultdict(set)
    for row in emitted:
        if row.get('physical_exit') is True:
            by_world[physical_world_id(row['world_id'])].add(row['family'])
    repeated_positive_worlds = sum(len(arms) > 1 for arms in by_world.values())
    checks = {
        'unique_positive_physical_worlds': (
            len(positive_worlds) >= probe.PROTOCOL['minimum_distinct_positive_worlds_for_training']),
        'multi_person_negative_pair_count': (
            sum(r.get('family') == 'multi_crossing' and r.get('physical_exit') is False
                for r in emitted) >= probe.PROTOCOL['minimum_known_multi_person_negatives_for_training']),
        'multi_person_negative_world_diversity': len(hard_negative_worlds) >= 20,
    }
    return {
        'physical_exit_positive_worlds': len(positive_worlds),
        'duplicated_positive_worlds_across_arms': repeated_positive_worlds,
        'multi_person_negative_physical_worlds': len(hard_negative_worlds),
        'physical_exit_pairs_by_arm': dict(sorted(positive_by_arm.items())),
        'checks': checks,
        'sufficient_for_identity_pretraining_only': all(checks.values()),
    }


def run() -> dict:
    probe._verify()
    if AUDIT.exists():
        raise RuntimeError('coverage audit already recorded')
    data = json.loads(probe.DATA.read_text(encoding='utf-8'))
    result = json.loads(probe.RESULT.read_text(encoding='utf-8'))
    if data.get('train_only') is not True or data.get('freeze_sha256') != sha256_file(probe.FREEZE):
        raise RuntimeError('census training data does not match frozen protocol')
    if result.get('train_data_sha256') != sha256_file(probe.DATA):
        raise RuntimeError('census result does not bind its data')
    report = coverage(data['rows'])
    payload = {
        'schema_version': 1, 'kind': 'passage_person_pair_utility_census_v1_coverage_audit',
        'date': '2026-11-08', 'freeze_sha256': sha256_file(probe.FREEZE),
        'result_sha256': sha256_file(probe.RESULT),
        'train_data_sha256': sha256_file(probe.DATA),
        'replay': 'python -m pipeline.passage.experiment.person_pair_utility.audit',
        'source_split': 'train_only', 'coverage': report,
        'decision': ('sufficient_for_identity_pretraining_only' if report['sufficient_for_identity_pretraining_only']
                     else 'insufficient_unique_supervision_do_not_train'),
        'limitation': ('Physical same-actor and crossing labels are not event-level utility labels; '
                       'a physically correct pair can still duplicate P065. Do not train a rescue event emitter '
                       'without counterfactual event-level labels and fresh frozen validation.'),
        'independent_generated': False, 'validation_generated': False,
        'production_action': 'none_P065_retained',
    }
    probe._write(AUDIT, payload)
    return payload


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
