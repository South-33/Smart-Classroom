import json
from dataclasses import replace

import numpy as np
import pytest

from pipeline.passage.benchmark import mask_audit_evidence
from pipeline.passage.experiment.transfer_feasibility import motion_source
from pipeline.passage.experiment.transfer_feasibility.native_mask_cohort import NativeMaskCohort
from pipeline.passage.experiment.transfer_feasibility.test_motion_source import scene
from pipeline.passage.training.source_binding import sha256_file


def fixture(root, modes=(motion_source.DIRECT_ACTION,)):
    rows = []
    for i, mode in enumerate(modes):
        row, _, manifest = scene(root / str(i), mode)
        obs = row['observation_path']
        with np.load(obs, allow_pickle=False) as f:
            arrays = {k: f[k] for k in f.files}
        binding = json.loads(str(arrays['binding'].item()))
        binding.update(model_sha256='1'*64, producer_sha256='2'*64)
        arrays['binding'] = json.dumps(binding)
        np.savez_compressed(obs, **arrays)
        row['observation_sha256'] = sha256_file(obs)
        _, _, audit = mask_audit_evidence.evidence(
            manifest.parent, row['source_sha256'], obs,
            row['observation_sha256'], '1'*64, root/'credit')
        row.update(audit_path=audit, audit_sha256=sha256_file(audit),
                   layout_sha256='3'*64, cohort='fixture', events=[])
        for k in ('spec_path', 'observation_path', 'audit_path'):
            row[k] = row[k].relative_to(root).as_posix()
        rows.append(row)
    parent = root/'parent.json'
    parent.write_text('{}')
    path = root/'cohort.json'
    payload = dict(schema_version=1, scope='consumed_corrected_synthetic_training',
                   model_sha256='1'*64, producer_sha256='2'*64, fps=16,
                   parents={'parent.json':sha256_file(parent)}, scene_count=len(rows), rows=rows)
    path.write_text(json.dumps(payload))
    return path, payload


def test_bound_reads_and_separate_audit(tmp_path):
    path, payload = fixture(tmp_path)
    c = NativeMaskCohort(path, sha256_file(path), root=tmp_path)
    s, = c.scenes
    assert len(c.data_bindings()) == 5
    assert not hasattr(s, 'events')
    data = c.observations(s)
    assert 'credits' not in data
    assert len(c.audit(s, data)['credits']) == 2
    assert c.truth(s) == []
    with pytest.raises(ValueError, match='outside bound cohort'):
        c.observations(replace(s, cohort='other'))
    (tmp_path/payload['rows'][0]['audit_path']).write_bytes(b'changed')
    with pytest.raises(ValueError, match='audit digest'):
        c.audit(s, data)
    (s.source.folder/'inside.png').write_bytes(b'changed')
    with pytest.raises(ValueError, match='source binding'):
        c.observations(s)


def test_manifest_parent_and_key_drift(tmp_path):
    path, payload = fixture(tmp_path)
    with pytest.raises(ValueError, match='manifest digest'):
        NativeMaskCohort(path, '0'*64, root=tmp_path)
    parent = tmp_path/'parent.json'
    parent.write_text('changed')
    with pytest.raises(ValueError, match='parent digest'):
        NativeMaskCohort(path, sha256_file(path), root=tmp_path)
    parent.write_text('{}')
    payload['rows'].append(payload['rows'][0])
    payload['scene_count'] = 2
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match='duplicate cohort'):
        NativeMaskCohort(path, sha256_file(path), root=tmp_path)


def test_whole_cohort_admission(tmp_path, monkeypatch):
    path, _ = fixture(tmp_path, (motion_source.DIRECT_ACTION, 'old_nla'))
    monkeypatch.setattr(motion_source, 'read', lambda *_: pytest.fail('opened observations'))
    with pytest.raises(ValueError, match='1/2 motion sources'):
        NativeMaskCohort(path, sha256_file(path), root=tmp_path)
