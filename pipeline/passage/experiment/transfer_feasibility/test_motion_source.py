import hashlib
import json

import pytest

from pipeline.passage.benchmark.test.test_verified_mask_scene import setup_scene
from pipeline.passage.experiment.transfer_feasibility import motion_source
from pipeline.passage.training.source_binding import sha256_file


def scene(tmp_path, mode):
    tmp_path.mkdir()
    folder, _, obs, _, model = setup_scene(tmp_path)
    spec = tmp_path/'spec.json'
    spec.write_text(json.dumps(dict(output_dir=str(folder),fps=16,duration_seconds=1,actors=[dict(actor_id='actor')])))
    path = folder/'render-manifest.json'
    m = json.loads(path.read_bytes());m.update(spec_sha256=sha256_file(spec),fps=16,duration_seconds=1,source_frames=17,
                                                actors=[dict(actor_id='actor',animation_phase_evaluation=mode)])
    raw = json.dumps(m).encode();path.write_bytes(raw)
    digest = hashlib.sha256(raw)
    for role in ('inside','outside'):
        for r in m['images']+m['actor_masks']:
            if r['role']==role:digest.update((folder/r['path']).read_bytes())
    import numpy as np
    with np.load(obs,allow_pickle=False) as f:arrays={k:f[k] for k in f.files}
    binding=json.loads(str(arrays['binding'].item()));binding['source_sha256']=digest.hexdigest();arrays['binding']=json.dumps(binding);np.savez_compressed(obs,**arrays)
    return dict(key=[tmp_path.name,'positive'],spec_path=spec,spec_sha256=sha256_file(spec),source_sha256=digest.hexdigest(),
                observation_path=obs,observation_sha256=sha256_file(obs)),model,path


@pytest.mark.parametrize('mode',['keyframed_strip_time_on_world_frame',None,'unknown'])
def test_reject_entire_incompatible_cohort_before_observations(tmp_path,monkeypatch,mode):
    good,_,_=scene(tmp_path/'good',motion_source.DIRECT_ACTION);bad,_,_=scene(tmp_path/'bad',mode)
    monkeypatch.setattr(motion_source.verified_mask_scene,'observations',lambda *_:pytest.fail('opened observations'))
    with pytest.raises(ValueError,match='1/2 motion sources'):
        motion_source.require_motion_sources([good,bad])


def test_read_retains_existing_verification_and_rejects_changes(tmp_path):
    row,model,manifest=scene(tmp_path/'good',motion_source.DIRECT_ACTION)
    source=motion_source.require_motion_sources([row])[tuple(row['key'])]
    data=motion_source.read(source,row,model,'producer')
    assert len(data['masks'])==2 and 'credits' not in data
    with pytest.raises(ValueError,match='admission differs'):
        motion_source.read(source,dict(row,source_sha256='wrong'),model,'producer')
    (source.folder/'inside.png').write_bytes(b'changed')
    with pytest.raises(ValueError,match='source binding'):
        motion_source.read(source,row,model,'producer')
    manifest.write_bytes(manifest.read_bytes()+b' ')
    with pytest.raises(ValueError,match='manifest changed'):
        motion_source.read(source,row,model,'producer')
