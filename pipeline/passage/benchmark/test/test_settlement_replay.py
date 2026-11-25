import hashlib
import json

import pytest

from pipeline.passage.benchmark.settlement_replay import load_consumed_episodes


def fixture(tmp_path):
    def write(name, payload):
        path = tmp_path / name
        raw = json.dumps(payload).encode()
        path.write_bytes(raw)
        return str(path), hashlib.sha256(raw).hexdigest()
    key = ['g', 'positive']
    spec, spec_hash = write('spec.json', {'actors': [{'actor_id': 'a', 'trajectory': {'samples': [{'position_m': [1., 2., 0.]}]}}]})
    plan, plan_hash = write('plan.json', {'rows': [dict(group='g', arm='positive', split='train', spec_path=spec, spec_sha256=spec_hash, events=[])]})
    obs, obs_hash = write('obs.json', {'cases': [dict(binding={'key': key}, observations=[])]})
    bindings = {'files': {plan: plan_hash, obs: obs_hash}}
    freeze, freeze_hash = write('freeze.json', dict(plan=plan, anonymous=obs, bindings=bindings))
    result, result_hash = write('result.json', dict(freeze_sha256=freeze_hash, bindings=bindings, cases=[dict(key=key, candidate={}, exact_scope={})]))
    receipt, receipt_hash = write('receipt.json', dict(kind='passage_presence_settlement_audit_v1_result', freeze_path=freeze, freeze_sha256=freeze_hash, result_path=result, result_sha256=result_hash))
    return receipt, receipt_hash, spec, key


def test_bound_consumed_case_exposes_distinct_scalar_and_vector_coordinates(tmp_path):
    receipt, digest, spec, key = fixture(tmp_path)
    case, = load_consumed_episodes(receipt, digest, [key])
    assert case.audit_root_y() == {'a': [2.]}
    assert case.audit_root_xy() == {'a': [[1., 2.]]}
    assert case.key == tuple(key)
    from pathlib import Path
    Path(spec).write_text('{}')
    with pytest.raises(ValueError, match='binding differs'):
        list(load_consumed_episodes(receipt, digest, [key]))


def test_scope_and_receipt_fail_closed(tmp_path):
    receipt, digest, _, key = fixture(tmp_path)
    for keys in ([], [key, key], [['g', 'validation']]):
        with pytest.raises(ValueError, match='distinct consumed training'):
            list(load_consumed_episodes(receipt, digest, keys))
    with pytest.raises(ValueError, match='binding differs'):
        list(load_consumed_episodes(receipt, 'wrong', [key]))
