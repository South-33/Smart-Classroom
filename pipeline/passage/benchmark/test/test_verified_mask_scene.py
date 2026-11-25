import json

import numpy as np
import pytest

from pipeline.passage.benchmark import mask_audit_evidence, mask_observations, verified_mask_scene
from pipeline.passage.benchmark.test.test_mask_audit_evidence import source
from pipeline.passage.training.source_binding import sha256_file


def setup_scene(tmp_path):
    folder, digest, path, _, model = source(tmp_path)
    with np.load(path, allow_pickle=False) as raw:
        arrays = {k: raw[k] for k in raw.files}
    binding = json.loads(str(arrays['binding'].item()))
    binding['producer_sha256'] = 'producer'
    arrays['binding'] = json.dumps(binding)
    np.savez_compressed(path, **arrays)
    return folder, digest, path, sha256_file(path), model


def test_single_verification_and_separate_frozen_credit(tmp_path, monkeypatch):
    args = setup_scene(tmp_path)
    credit, _, path = mask_audit_evidence.evidence(*args, tmp_path/'cache')
    calls = []
    original = mask_observations.source_rows

    def counted(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(mask_observations, 'source_rows', counted)
    data = verified_mask_scene.observations(*args, 'producer')
    assert calls == [1]
    assert len(data['masks']) == 2 and 'credits' not in data
    digest = sha256_file(path)
    assert verified_mask_scene.audit_paths(tmp_path/'cache')[digest] == path
    assert verified_mask_scene.frozen_credit(path, digest, data, args[3]) == credit
    assert calls == [1]
    with pytest.raises(ValueError, match='audit observation binding'):
        verified_mask_scene.frozen_credit(path, digest, data, 'different')
    path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='audit digest'):
        verified_mask_scene.frozen_credit(path, digest, data, args[3])


def test_reject_source_observation_and_producer_drift(tmp_path):
    args = setup_scene(tmp_path)
    with pytest.raises(ValueError, match='provenance'):
        verified_mask_scene.observations(*args, 'wrong')
    with pytest.raises(ValueError, match='observation binding'):
        verified_mask_scene.observations(*args[:3], 'wrong', args[4], 'producer')
    (args[0]/'inside-actor.png').write_bytes(b'changed')
    with pytest.raises(ValueError, match='source binding'):
        verified_mask_scene.observations(*args, 'producer')
