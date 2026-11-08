from __future__ import annotations

from pipeline.passage.experiment.person_pair_utility import fit
from pipeline.passage.experiment.person_pair_utility import audit


def row(world, *, positive=False):
    return {
        'world_id': world, 'event_utility_positive': positive,
        'physical_exit': positive, 'already_p065_supported_pair': False,
        'p065_source_consumed': False, 'p065_destination_consumed': False,
    }


def test_internal_folds_keep_clean_echo_arms_in_same_physical_world():
    rows = [row(f'w{i}:echo_clean', positive=i < 6) for i in range(12)]
    rows += [row(f'w{i}:echo_ghost', positive=i < 6) for i in range(12)]
    folds = fit.assign_folds(rows)
    assert len(folds) == 12
    assert len({folds[f'w{i}'] for i in range(6)}) == 3
    assert all(folds[audit.physical_world_id(r['world_id'])] in (0, 1, 2)
               for r in rows)
    assert fit.assign_folds(list(reversed(rows))) == folds


def test_strict_label_rejects_false_matched_actor_and_consumed_support():
    good = row('w', positive=True)
    assert fit.strict_label(good)
    assert not fit.strict_label({**good, 'physical_exit': False})
    assert not fit.strict_label({**good, 'p065_destination_consumed': True})
    assert not fit.strict_label({**good, 'already_p065_supported_pair': True})


def test_only_causal_features_enter_model_and_missing_ledger_is_explicit():
    fields = {name: 0.5 for name in fit.FEATURE_NAMES}
    fields['nearest_p065_exit_age_ms'] = None
    fields.update(actor_id='synthetic-secret', physical_exit=True, world_id='w')
    values = fit.causal_features(fields)
    assert len(values) == len(fit.FEATURE_NAMES)
    assert values[fit.FEATURE_NAMES.index('nearest_p065_exit_age_ms')] == 4000.0
    assert 'actor_id' not in fit.FEATURE_NAMES
    assert 'world_id' not in fit.FEATURE_NAMES
    assert 'already_p065_supported_pair' not in fit.FEATURE_NAMES


def test_gate_rejects_any_heldout_false_positive_or_colliding_pair():
    def fold(*, tp, worlds, close, fp=0, collisions=0):
        return {'true_additional_exit_pairs': tp,
                'selected_physical_worlds': worlds,
                'close_double_exit_pairs': close,
                'false_positive_pair_selections': fp,
                'near_duplicate_pair_conflicts': collisions}
    good = [fold(tp=1, worlds=1, close=1), fold(tp=1, worlds=1, close=0),
            fold(tp=1, worlds=1, close=0)]
    assert fit._aggregate(good)['pass']
    assert not fit._aggregate(good[:-1] + [fold(tp=1, worlds=1, close=0, fp=1)])['pass']
    assert not fit._aggregate(good[:-1] + [fold(tp=1, worlds=1, close=0, collisions=1)])['pass']
    assert not fit._aggregate(good[:-1] + [fold(tp=1, worlds=0, close=0)])['pass']
