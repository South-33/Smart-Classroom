import json
from types import SimpleNamespace

import pytest

from pipeline.passage.benchmark import mask_audit_evidence, verified_mask_scene
from pipeline.passage.benchmark.test.test_verified_mask_scene import setup_scene
from pipeline.passage.experiment.transfer_feasibility import mask_cohort
from pipeline.passage.training.source_binding import sha256_file


def fixture(tmp_path, monkeypatch, wrong_source=False, wrong_split=False):
    args = setup_scene(tmp_path)
    folder, source, obs, digest, model = args
    cache = tmp_path/'audit'
    credit, _, credit_path = mask_audit_evidence.evidence(*args, cache)
    files = {}

    def save(name, value):
        path = tmp_path/name
        path.write_text(json.dumps(value), encoding='utf-8')
        files[str(path)] = sha256_file(path)
        return str(path)

    spec = save('spec.json', dict(output_dir=str(folder)))
    scene = SimpleNamespace(key=('train-00','positive'), layout_sha256='layout', targets=(('entry',0),))
    monkeypatch.setattr(mask_cohort, 'ProductionCohort', lambda *args: SimpleNamespace(scenes=(scene,)))
    plan_row = dict(group=scene.key[0], arm=scene.key[1], split='train', layout_sha256='layout',
                    events=[dict(direction='entry',timestamp_ms=0)], spec_path=spec, spec_sha256=files[spec])
    acq_row = dict(group=scene.key[0], arm=scene.key[1], split='validation' if wrong_split else 'train',
                   source=dict(source_sha256='wrong' if wrong_source else source,spec_sha256=files[spec]),
                   observation_path=str(obs),observation_sha256=digest,model_sha256=model,frames=2,mask_rows=2)
    freeze = dict(manifest=save('manifest.json',dict(rows=[dict(key=scene.key,audit_binding=dict(source_sha256=source,spec_sha256=files[spec]))])),
                  plan=save('plan.json',dict(rows=[plan_row])),acquisition=save('acq.json',dict(rows=[acq_row])),
                  mask_audit=save('credit-map.json',dict(audit_cache_sha256={'train-00/positive':sha256_file(credit_path)},
                      bindings=dict(files={'pipeline/passage/benchmark/mask_observations.py':'producer'}))),bindings=dict(files=files))
    return freeze, cache, scene, credit, credit_path


def test_one_source_verification_and_separate_frozen_supervision(tmp_path, monkeypatch):
    freeze,cache,scene,credit,path=fixture(tmp_path,monkeypatch)
    cohort=mask_cohort.MaskCohort(freeze,cache)
    calls=[]
    original=verified_mask_scene.mask_observations.source_rows

    def counted(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(verified_mask_scene.mask_observations,'source_rows',counted)
    data=cohort.read(scene)
    assert 'credits' not in data and 'visible' not in data
    assert cohort.audit(scene,data)==credit
    assert calls==[1]
    path.write_bytes(b'changed')
    with pytest.raises(ValueError,match='audit digest'):
        cohort.audit(scene,data)


@pytest.mark.parametrize('wrong_source,wrong_split,error',[(True,False,'lineage'),(False,True,'scope')])
def test_reject_mismatched_scene_or_split(tmp_path,monkeypatch,wrong_source,wrong_split,error):
    freeze,cache,*_=fixture(tmp_path,monkeypatch,wrong_source,wrong_split)
    with pytest.raises(ValueError,match=error):
        mask_cohort.MaskCohort(freeze,cache)
