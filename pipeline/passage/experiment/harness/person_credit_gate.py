"""Fail-closed, physical-person-credit gate before Passage rescue training.

An anonymous event matcher can call a source/destination pair useful when its
new event actually claims someone else's crossing. This preflight uses hidden
actor IDs only to verify offline training targets. It never passes identities
to the runtime feature extractor, classifier, or P065.

The caller must freeze the training population, source bindings, and thresholds
*before* constructing credit rows. An underpowered or invalid population is
rejected; do not extend the same consumed validation or independent cohorts.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from pipeline.passage.experiment.person_pair_utility import audit as world_audit, fit
from pipeline.passage.training.source_binding import sha256_file


@dataclass(frozen=True, slots=True)
class PersonCreditContract:
    """Preregister the required *distinct physical-world* training coverage."""

    minimum_correct_actor_worlds: int = 20
    minimum_correct_close_double_worlds: int = 4
    minimum_multi_person_negative_worlds: int = 20
    minimum_correct_actor_pairs: int = 25
    training_world_prefix: str = 'person-pair-census-v1-train'

    def __post_init__(self) -> None:
        if any(type(value) is not int or value <= 0 for value in (
            self.minimum_correct_actor_worlds,
            self.minimum_correct_close_double_worlds,
            self.minimum_multi_person_negative_worlds,
            self.minimum_correct_actor_pairs,
        )):
            raise ValueError('coverage thresholds must be positive integers')
        if type(self.training_world_prefix) is not str:
            raise ValueError('training world prefix must be a string')
        prefix = self.training_world_prefix.lower()
        if (len(prefix) < 8
            or 'train' not in prefix
            or any(forbidden in prefix for forbidden in (
                'val', 'dev', 'independent', 'test', 'holdout', 'review', 'real',
            ))):
            raise ValueError('credit contract must bind an explicit synthetic training prefix')


def pair_key(row: Mapping[str, Any], *, training_world_prefix: str = 'person-pair-census-v1-train') -> tuple[str, int, int]:
    world_id = row.get('world_id')
    if (type(world_id) is not str or not world_id.startswith(training_world_prefix)
        or not (world_id[len(training_world_prefix):].startswith(('-', ':'))
                or len(world_id) == len(training_world_prefix))):
        raise ValueError('person credit gate accepts frozen consumed training only')
    source, destination = row.get('source_edge_id'), row.get('destination_edge_id')
    if type(source) is not int or type(destination) is not int or source < 0 or destination < 0:
        raise ValueError('person pair must have immutable integer source/destination edge IDs')
    return world_id, source, destination


def _credit_value(entry: Mapping[str, Any]) -> str:
    """Classify actor evidence without exposing raw synthetic IDs in report."""
    source, destination, matched = (
        entry.get('source_actor_id'), entry.get('destination_actor_id'),
        entry.get('matched_truth_actor_id'),
    )
    if any(value is not None and (type(value) is not str or not value)
           for value in (source, destination, matched)):
        raise ValueError('malformed actor identity evidence')
    if source is None or destination is None or matched is None:
        return 'unresolved'
    if source != destination:
        return 'wrong_source_destination_person'
    return 'correct' if matched == source else 'wrong_event_person'


def audit_person_credit_rows(
    rows: Sequence[Mapping[str, Any]],
    credit_rows: Sequence[Mapping[str, Any]],
    *,
    contract: PersonCreditContract = PersonCreditContract(),
) -> tuple[dict[str, Any], list[bool]]:
    """Require proof for *every* canonical strict positive, with no duplicates.

    Return a report and actor-correct targets aligned with rows. The boolean
    targets alone may be passed to a training process; the credit manifest and
    raw actor IDs must stay with the offline training auditor.
    """
    if not rows:
        raise ValueError('training population cannot be empty')
    keys = [pair_key(row, training_world_prefix=contract.training_world_prefix) for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError('same person-pair candidate appears more than once')
    candidates = {key: row for key, row in zip(keys, rows, strict=True)}
    positive_keys = {key for key, row in candidates.items() if fit.strict_label(row)}
    credits: dict[tuple[str, int, int], str] = {}
    for entry in credit_rows:
        key = pair_key(entry, training_world_prefix=contract.training_world_prefix)
        if key in credits or key not in positive_keys:
            raise ValueError('duplicate, invented or non-positive actor-credit row')
        credits[key] = _credit_value(entry)
    missing = positive_keys - set(credits)
    if missing:
        raise ValueError(f'{len(missing)} original strict positives lack actor credit')
    valid = {key for key, value in credits.items() if value == 'correct'}
    wrong = Counter(credits.values())
    correct_worlds = {world_audit.physical_world_id(key[0]) for key in valid}
    close_worlds = {world_audit.physical_world_id(key[0]) for key in valid
                    if candidates[key]['family'].startswith('echo_local_double_exit_')}
    multi_negative_worlds = {world_audit.physical_world_id(key[0]) for key, row in candidates.items()
                             if row['family'] == 'multi_crossing'
                             and row['ownership'] == 'different_actors'}
    counts = {
        'all_training_pairs': len(rows),
        'original_strict_positive_pairs': len(positive_keys),
        'verified_correct_actor_pairs': len(valid),
        'wrong_event_actor_pairs': wrong['wrong_event_person'],
        'wrong_source_destination_actor_pairs': wrong['wrong_source_destination_person'],
        'unresolved_credit_pairs': wrong['unresolved'],
        'verified_correct_physical_worlds': len(correct_worlds),
        'verified_close_double_physical_worlds': len(close_worlds),
        'multi_person_negative_physical_worlds': len(multi_negative_worlds),
    }
    required = {
        'verified_correct_actor_pairs': contract.minimum_correct_actor_pairs,
        'verified_correct_physical_worlds': contract.minimum_correct_actor_worlds,
        'verified_close_double_physical_worlds': contract.minimum_correct_close_double_worlds,
        'multi_person_negative_physical_worlds': contract.minimum_multi_person_negative_worlds,
    }
    checks = {name: counts[name] >= limit for name, limit in required.items()}
    checks['all_positive_event_credit_resolved'] = counts['unresolved_credit_pairs'] == 0
    qualified = all(checks.values())
    report = {
        'schema_version': 1, 'kind': 'passage_person_pair_actor_credit_pretraining_gate',
        'population': 'frozen_training_only',
        'counts': counts, 'required': required,
        'checks': checks,
        'qualified_for_training': qualified,
        'decision': ('train_with_actor_corrected_targets_only' if qualified
                     else 'do_not_train_population_lacks_verified_physical_person_coverage'),
        'validation_opened': False, 'independent_opened': False,
        'production_action': 'none_P065_retained',
    }
    return report, [key in valid for key in keys]


class UnqualifiedActorCredit(RuntimeError):
    """A rescue classifier must not start training on unreliable utility labels."""


def require_actor_credit_pretraining(
    rows: Sequence[Mapping[str, Any]],
    credit_rows: Sequence[Mapping[str, Any]],
    *,
    contract: PersonCreditContract = PersonCreditContract(),
) -> tuple[dict[str, Any], list[bool]]:
    report, labels = audit_person_credit_rows(rows, credit_rows, contract=contract)
    if not report['qualified_for_training']:
        raise UnqualifiedActorCredit(json.dumps(report, sort_keys=True))
    return report, labels


def audit_legacy_frozen_credit_receipt(
    training_data: Mapping[str, Any], result: Mapping[str, Any],
    *, training_path: Path, freeze_path: Path, result_path: Path,
    contract: PersonCreditContract = PersonCreditContract(),
) -> dict[str, Any]:
    """Retrospective v2 audit, which contains aggregate evidence only.

    Legacy receipts do NOT include a verified per-candidate credit manifest;
    they cannot release training labels, even when sufficient counts exist.
    """
    if (training_data.get('train_only') is not True
            or result.get('kind') != 'passage_person_pair_actor_credit_v2_result'):
        raise ValueError('not an eligible legacy training-only actor-credit result')
    if result.get('freeze_sha256') != sha256_file(freeze_path):
        raise ValueError('actor-credit receipt does not bind its immutable freeze')
    freeze = json.loads(freeze_path.read_text(encoding='utf-8'))
    if (freeze.get('sources', {}).get('trajectory_training') != sha256_file(training_path)
            or freeze.get('schema_version') != 1):
        raise ValueError('training bytes changed since frozen actor-credit audit')
    rows = training_data.get('rows')
    if not isinstance(rows, list) or not rows:
        raise ValueError('legacy training rows missing')
    unique = [pair_key(row, training_world_prefix=contract.training_world_prefix) for row in rows]
    if len(set(unique)) != len(unique):
        raise ValueError('duplicated training candidates')
    positive = sum(bool(fit.strict_label(row)) for row in rows)
    classes = result.get('actor_credit_classification')
    if not isinstance(classes, Mapping) or set(classes) != {
        'same_person_correct_event_credit', 'different_person_wrong_event_credit',
    } or any(type(value) is not int or value < 0 for value in classes.values()):
        raise ValueError('incomplete legacy actor-credit classifications')
    if result.get('strict_pairs_audited') != positive or sum(classes.values()) != positive:
        raise ValueError('legacy result does not cover all original strict positives')
    correct_worlds = result.get('true_actor_credited_physical_worlds')
    if (type(correct_worlds) is not int or correct_worlds < 0
            or correct_worlds > classes['same_person_correct_event_credit']):
        raise ValueError('invalid physical-world diversity in credit receipt')
    hard_neg_worlds = {world_audit.physical_world_id(row['world_id']) for row in rows
                       if row['family'] == 'multi_crossing'
                       and row['ownership'] == 'different_actors'}
    # The historical result does not expose per-positive actor-credit keys.
    # For close exits, all three known double-exit positives were credited
    # correctly, but do not infer a new validated world census from this fact.
    counts = {
        'all_training_pairs': len(rows), 'original_strict_positive_pairs': positive,
        'verified_correct_actor_pairs': classes['same_person_correct_event_credit'],
        'wrong_event_actor_pairs': classes['different_person_wrong_event_credit'],
        'verified_correct_physical_worlds': correct_worlds,
        'multi_person_negative_physical_worlds': len(hard_neg_worlds),
    }
    required = {
        'verified_correct_actor_pairs': contract.minimum_correct_actor_pairs,
        'verified_correct_physical_worlds': contract.minimum_correct_actor_worlds,
        'multi_person_negative_physical_worlds': contract.minimum_multi_person_negative_worlds,
    }
    checks = {name: counts[name] >= minimum for name, minimum in required.items()}
    checks['verified_close_double_physical_worlds'] = False  # unavailable as per-row proof
    checks['complete_per_pair_actor_credit_manifest'] = False
    return {
        'schema_version': 1, 'kind': 'passage_person_pair_legacy_actor_credit_preflight',
        'population': 'already_consumed_training_only',
        'training_data_sha256': sha256_file(training_path),
        'actor_credit_result_sha256': sha256_file(result_path),
        'counts': counts, 'required': required, 'checks': checks,
        'qualified_for_training': False,
        'decision': 'reject_historical_training_wrong_actor_credit_and_underpowered_worlds',
        'reason': 'Aggregate historical credit cannot be used as per-row model labels',
        'validation_opened': False, 'independent_opened': False,
        'production_action': 'none_P065_retained',
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-data', type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--credit-rows', type=Path)
    group.add_argument('--legacy-credit-result', type=Path)
    parser.add_argument('--legacy-credit-freeze', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    data = json.loads(args.training_data.read_text(encoding='utf-8'))
    if data.get('train_only') is not True:
        raise ValueError('refuse non-training population')
    if args.credit_rows:
        credits = json.loads(args.credit_rows.read_text(encoding='utf-8'))
        if not isinstance(credits, list):
            raise ValueError('actor-credit rows must be a complete list')
        report, _targets = audit_person_credit_rows(data['rows'], credits)
        report['training_data_sha256'] = sha256_file(args.training_data)
        report['actor_credit_manifest_sha256'] = sha256_file(args.credit_rows)
    else:
        if args.legacy_credit_freeze is None:
            raise ValueError('legacy actor-credit freeze is required')
        result = json.loads(args.legacy_credit_result.read_text(encoding='utf-8'))
        report = audit_legacy_frozen_credit_receipt(
            data, result, training_path=args.training_data,
            freeze_path=args.legacy_credit_freeze,
            result_path=args.legacy_credit_result,
        )
    payload = json.dumps(report, indent=2, sort_keys=True) + '\n'
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding='utf-8')
    print(payload, end='')
    return 0 if report['qualified_for_training'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
