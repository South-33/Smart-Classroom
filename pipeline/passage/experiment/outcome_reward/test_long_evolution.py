from copy import deepcopy

import pytest
import torch

from pipeline.passage.experiment.outcome_reward.long_evolution import eligible, objective, search, fit_batch
from pipeline.passage.experiment.outcome_reward import long_evolution as job

from pipeline.passage.training import evolution



def counts(tp,fp,fn):
    return dict(tp=tp,fp=fp,fn=fn,negative_fp=0)


def test_balanced_cadence_reward_cannot_hide_total_failure_at15fps():
    metrics=dict(cadence={'8.0':counts(188,0,0),'15.0':counts(0,0,14)})
    assert objective(metrics,5)==-.5
    metrics['cadence']['15.0']=counts(14,1,0)
    assert objective(metrics,5)==-5/28


def test_development_gate_preserves_each_cadence_and_negatives():
    base=dict(tp=43,fp=4,fn=31,cadence={'8.0':counts(31,4,29),'15.0':counts(12,0,2)})
    candidate=dict(tp=50,fp=0,fn=24,negative_fp=0,
        cadence={'8.0':counts(38,0,22),'15.0':counts(12,0,2)})
    assert eligible(candidate,base)
    failed=deepcopy(candidate);failed['cadence']['15.0']=counts(0,0,14)
    assert not eligible(failed,base)
    failed=deepcopy(candidate);failed['negative_fp']=1
    assert not eligible(failed,base)


class ToyScorer:
    def __init__(self,model,fail_after=None):
        self.model=model;self.fit_calls=0;self.fail_after=fail_after

    def set_fit_batch(self,*args):return [0]

    def score(self,role):
        if role in ('fit','fit_batch'):
            self.fit_calls+=1
            if self.fit_calls==self.fail_after:raise RuntimeError('interrupted at generation boundary')
        missed=(float(self.model.weight.detach())-1.)**2
        row=counts(1.-missed,0,missed)
        return dict(**row,cadence={'8.0':row})


@pytest.mark.parametrize('method',['weighted','elite'])
def test_generations_use_updated_parent_and_resume_exactly(tmp_path,monkeypatch,method):
    def noise(seed,mask):return torch.full_like(mask,1. if seed%2==0 else -1.)
    monkeypatch.setattr(job,'noise',noise);monkeypatch.setattr(evolution,'seeded_noise',noise)
    arm=dict(name='test',method=method,seed=100,generations=3,population=2,sigmas=[.25],
             sigma_period=1,alpha_ratio=1.,restart_every=50)
    f=dict(fp_cost=5,seconds_per_arm=30,development_every=1,sampler_seed=5,batch_positive_families=2,batch_negative_families=1,input_exclusions={})
    baseline=dict(development=dict(tp=1,fp=0,fn=0,cadence={'8.0':counts(1,0,0)}))
    initial=torch.zeros(1);mask=torch.ones(1);metadata=dict(training={})
    def run(folder,fail_after=None):
        folder.mkdir(exist_ok=True);model=torch.nn.Linear(1,1,bias=False)
        scorer=ToyScorer(model,fail_after)
        return search(arm,f,folder,'a'*64,scorer,baseline,initial,metadata,mask)
    uninterrupted=run(tmp_path/'straight')
    with pytest.raises(RuntimeError,match='interrupted'):
        run(tmp_path/'resumed',fail_after=8)
    resumed=run(tmp_path/'resumed')
    first=torch.load(tmp_path/'straight/test-final.pt',weights_only=True)['state_dict']['weight']
    second=torch.load(tmp_path/'resumed/test-final.pt',weights_only=True)['state_dict']['weight']
    assert torch.equal(first,second)
    assert float(first)==.75  # Resetting every round would finish at .25.
    assert [r['fit_reward'] for r in uninterrupted['history']]==[r['fit_reward'] for r in resumed['history']]


def test_fit_batches_keep_families_together_and_exclude_development_and_test():
    cases=[]
    for rate in (8.,15.):
        for family in range(5):
            for arm in ('positive','retreat','counterflow'):
                cases.append(dict(role='fit',fps=rate,binding=dict(key=[f'{rate}-{family}',arm]),truth=[{}]))
        for family in range(2):
            cases.append(dict(role='fit',fps=rate,binding=dict(key=[f'{rate}-negative-{family}','negative']),truth=[]))
    end=len(cases)
    cases.extend([dict(role=role,fps=15.,binding=dict(key=[role,'positive']),truth=[{}])
                  for role in ('development','final_test')])
    selected=fit_batch(cases,9,2,1)
    assert selected==fit_batch(cases,9,2,1)
    assert all(i<end for i in selected)
    for rate in (8.,15.):
        part=[i for i in selected if cases[i]['fps']==rate]
        assert sum(bool(cases[i]['truth']) for i in part)==6
        assert sum(not cases[i]['truth'] for i in part)==1
    names={cases[i]['binding']['key'][0] for i in selected}
    assert all(i in selected for i,c in enumerate(cases[:end]) if c['binding']['key'][0] in names)


def test_elite_rejects_a_batch_gain_that_worsens_full_fit(tmp_path,monkeypatch):
    def noise(seed,mask):return torch.full_like(mask,1. if seed%2==0 else -1.)
    monkeypatch.setattr(job,'noise',noise)
    class ConflictingScorer(ToyScorer):
        def score(self,role):
            w=float(self.model.weight.detach());missed=(w-1.)**2 if role=='fit_batch' else w*w
            row=counts(1.-missed,0,missed)
            return dict(**row,cadence={'8.0':row})
    arm=dict(name='conflict',method='elite',seed=100,generations=3,population=2,sigmas=[.25],sigma_period=1)
    f=dict(fp_cost=5,seconds_per_arm=30,development_every=1,sampler_seed=5,batch_positive_families=2,batch_negative_families=1,input_exclusions={})
    base=dict(development=dict(tp=1,fp=0,fn=0,cadence={'8.0':counts(1,0,0)}))
    model=torch.nn.Linear(1,1,bias=False)
    search(arm,f,tmp_path,'b'*64,ConflictingScorer(model),base,torch.zeros(1),dict(training={}),torch.ones(1))
    state=torch.load(tmp_path/'conflict-final.pt',weights_only=True)['state_dict']['weight']
    assert float(state)==0.
