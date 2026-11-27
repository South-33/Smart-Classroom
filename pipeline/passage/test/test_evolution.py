import pytest
import torch

from pipeline.passage.training.evolution import (
    parameter_vector, restore_parameters, reward_weighted_step, seeded_noise,
)


def test_tied_rewards_keep_an_independent_finite_parent():
    parent = torch.tensor([1.,2.]); mask = torch.tensor([1.,0.])
    result = reward_weighted_step(parent,[0,0],[11,12],mask,.01)
    assert torch.equal(result,parent) and torch.isfinite(result).all()
    result[0] = 9
    assert parent[0] == 1


def test_reward_direction_and_declared_exclusions():
    parent = torch.zeros(4); mask = torch.tensor([1.,1.,0.,0.]); seeds = list(range(30))
    rewards = [float(seeded_noise(s,mask)[0]) for s in seeds]
    result = reward_weighted_step(parent,rewards,seeds,mask,.01)
    assert result[0] > 0 and torch.equal(result[2:],parent[2:])


def test_noise_is_independent_of_global_default_dtype():
    mask = torch.ones(8, dtype=torch.float32)
    expected = seeded_noise(11,mask)
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        assert torch.equal(seeded_noise(11,mask),expected)
    finally:
        torch.set_default_dtype(previous)


def test_restore_and_serialized_generation_resume_are_exact(tmp_path):
    model = torch.nn.Linear(3,1); parent = parameter_vector(model); mask = torch.ones_like(parent)
    first = reward_weighted_step(parent,[1,2,0],[11,12,13],mask,.01)
    expected = reward_weighted_step(first,[3,1,2],[21,22,23],mask,.01)
    restore_parameters(model,parent+.1*seeded_noise(99,mask)); restore_parameters(model,parent)
    assert torch.equal(parameter_vector(model),parent)
    path = tmp_path/'resume.pt'; torch.save(dict(parent=first,generation=1),path)
    restored = torch.load(path,weights_only=True)
    actual = reward_weighted_step(restored['parent'],[3,1,2],[21,22,23],mask,.01)
    assert torch.equal(expected,actual)


def test_invalid_inputs_fail_before_changing_parameters():
    model = torch.nn.Linear(3,1); before = parameter_vector(model)
    with pytest.raises(ValueError): restore_parameters(model,before[:-1])
    assert torch.equal(parameter_vector(model),before)
    for rewards,seeds in [([],[]),([float('nan')],[1]),([1],[1,2])]:
        with pytest.raises(ValueError):
            reward_weighted_step(before,rewards,seeds,torch.ones_like(before),.01)
