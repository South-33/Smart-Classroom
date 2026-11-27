import json

import pytest
import torch

from pipeline.passage.experiment.outcome_reward import inputs
from pipeline.passage.training.source_binding import sha256_file


def test_role_separation_ignores_relabelled_output_folders(tmp_path):
    camera=dict(origin=[0,0,0],forward=[0,1,0],hfov_deg=90)
    spec=dict(cameras=dict(inside=camera,outside=camera),actors=[dict(trajectory=dict(
        samples=[dict(timestamp_ms=0,actor_present=True,position_m=[2,-1,0])]))])
    def row(name,role):
        path=tmp_path/(name+'.json');value={**spec,'output_dir':name}
        path.write_text(json.dumps(value),encoding='utf8')
        return dict(group=name,role=role,spec_path=str(path),spec_sha256=sha256_file(path))
    with pytest.raises(ValueError,match='layout'):
        inputs.audit_roles([row('fit','fit')],[row('test','final_test')])


def test_declared_exclusions_reject_regrown_or_stale_fields():
    model=torch.nn.Linear(4,1,bias=False)
    with torch.no_grad():model.weight[:,1:3]=0
    assert torch.equal(inputs.input_mask(model,{'weight':[1,3]}),torch.tensor([1.,0.,0.,1.]))
    with pytest.raises(ValueError,match='missing'):
        inputs.input_mask(model,{'retired_layer':[1,3]})
    with pytest.raises(ValueError,match='columns'):
        inputs.input_mask(model,{'weight':[1,5]})
    with torch.no_grad():model.weight[:,1]=1
    with pytest.raises(ValueError,match='nonzero'):
        inputs.input_mask(model,{'weight':[1,3]})


def test_compute_guard_rejects_jetson_and_cpu_fallback(monkeypatch):
    monkeypatch.setattr(inputs,'is_jetson',lambda:True)
    with pytest.raises(RuntimeError,match='laptop'):inputs.laptop_device({})
    monkeypatch.setattr(inputs,'is_jetson',lambda:False)
    monkeypatch.setattr(inputs.platform,'system',lambda:'Windows')
    monkeypatch.setattr(inputs.torch.cuda,'is_available',lambda:False)
    with pytest.raises(RuntimeError,match='laptop'):inputs.laptop_device({})
