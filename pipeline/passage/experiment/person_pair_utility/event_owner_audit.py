"""Fail closed when causal P065 support ownership would hide real second exits.

Interpret the immutable training-only ownership replay without selecting a
threshold or changing P065. Repeated seed/fold rows are not independent people.
"""

from __future__ import annotations

import json

from pipeline.passage.experiment.person_pair_utility import event_owner_probe, probe
from pipeline.passage.training.source_binding import sha256_file


RESULT = probe.ROOT / 'pipeline/passage/benchmark/receipts/person-pair-event-ownership-v1-gate-audit-20261108.json'


def assess(ownership: dict, *, gate: str) -> dict:
    if gate not in ('owned_same_edge', 'owned_same_edge_or_track'):
        raise ValueError('unregistered ownership gate')
    values = ownership['counts']
    positives = int(values['strict_extra_exit:count'])
    false = sum(int(values[f'{category}:count']) for category in (
        'different_person_pair', 'same_person_exit_not_additional',
        'same_person_no_physical_exit',
    ) if f'{category}:count' in values)
    removed_true = int(values[f'strict_extra_exit:{gate}'])
    removed_false = sum(int(values.get(f'{category}:{gate}', 0)) for category in (
        'different_person_pair', 'same_person_exit_not_additional',
        'same_person_no_physical_exit',
    ))
    return {
        'gate': gate,
        'true_extra_exit_pairs_before': positives,
        'false_pair_selections_before': false,
        'true_extra_exit_pairs_suppressed': removed_true,
        'false_pair_selections_suppressed': removed_false,
        'remaining_true_extra_exit_pairs': positives - removed_true,
        'remaining_false_pair_selections': false - removed_false,
        'no_true_crossing_regression': removed_true == 0,
        'no_false_event_debt': false == removed_false,
        'safe_to_promote': removed_true == 0 and false == removed_false,
    }


def run() -> dict:
    event_owner_probe._verify()
    if RESULT.exists():
        raise RuntimeError('ownership gate already audited')
    result = json.loads(event_owner_probe.RESULT.read_text(encoding='utf-8'))
    if result['freeze_sha256'] != sha256_file(event_owner_probe.FREEZE):
        raise RuntimeError('ownership result not bound to frozen protocol')
    if result['selected_count'] != 60 or result['worlds_replayed'] != 146:
        raise RuntimeError('unexpected training-only ownership population')
    selected = result['original_rejected_dual_task_selected_pairs']
    gates = [assess(selected, gate=name) for name in (
        'owned_same_edge', 'owned_same_edge_or_track',
    )]
    if any(gate['safe_to_promote'] for gate in gates):
        raise RuntimeError('this audit only supports a rejection; new trial needs a prefreeze')
    payload = {
        'schema_version': 1, 'kind': 'passage_person_pair_event_ownership_v1_gate_audit',
        'date': '2026-11-08',
        'replay_result_sha256': sha256_file(event_owner_probe.RESULT),
        'repeated_internal_fold_selections': result['selected_count'],
        'gates': gates,
        'close_double_exit_selected_positive_lost_by_track_gate': (
            sum(int(value) for key, value in selected['protected_true_exit_family'].items()
                if key.startswith('echo_local_double_exit_')
                and key.endswith(':wrongly_owned_by_track'))),
        'decision': 'reject_p065_event_support_edge_and_track_veto_no_fresh_validation',
        'reason': ('Exact P065 support ownership and camera-local track ownership each '
                   'suppress genuine additional exits on consumed synthetic training. '
                   'Track ownership removes every selected protected close-double-exit '
                   'positive. A reliable event owner needs real person separation.'),
        'production_action': 'none_P065_retained',
        'validation_generated': False, 'independent_generated': False,
    }
    probe._write(RESULT, payload)
    return payload


if __name__ == '__main__':
    print(json.dumps(run(), indent=2), flush=True)
