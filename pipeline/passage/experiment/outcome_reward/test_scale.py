import pytest

from pipeline.passage.experiment.outcome_reward import scale


def test_training_rejects_jetson_and_missing_laptop_cuda(monkeypatch):
    monkeypatch.setattr(scale,'is_jetson',lambda:True)
    with pytest.raises(RuntimeError,match='laptop'):scale.laptop_device({})
    monkeypatch.setattr(scale,'is_jetson',lambda:False)
    monkeypatch.setattr(scale.platform,'system',lambda:'Windows')
    monkeypatch.setattr(scale.torch.cuda,'is_available',lambda:False)
    with pytest.raises(RuntimeError,match='laptop'):scale.laptop_device({})


def test_precision_selection_keeps_safe_incumbent():
    safe=dict(probe=dict(tp=11,fp=0,fn=9),fit=dict(reward=-15))
    unsafe=dict(probe=dict(tp=17,fp=1,fn=3),fit=dict(reward=-5))
    improved=dict(probe=dict(tp=13,fp=0,fn=7),fit=dict(reward=-10))
    assert scale.selection_key(safe)>scale.selection_key(unsafe)
    assert scale.selection_key(improved)>scale.selection_key(safe)


def test_fp_pressure_changes_objective_without_rewarding_silence():
    hit=dict(tp=20,fp=1,fn=0)
    silence=dict(tp=0,fp=0,fn=20)
    assert scale.fitness(hit,5)==-5
    assert scale.fitness(hit,2)==-2
    assert scale.fitness(silence,5)==-20
    assert scale.fitness(dict(tp=7,fp=1,fn=13),5)>scale.fitness(silence,5)
