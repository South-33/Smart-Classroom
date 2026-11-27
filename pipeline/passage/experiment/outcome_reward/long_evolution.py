"""Long synthetic ES and best-mutant searches with mixed recording cadences."""
import argparse
from collections import defaultdict
from copy import deepcopy
import json
import os
import random
from pathlib import Path
import time

import torch

from pipeline.passage.benchmark.experiment_receipt import _check_inputs
from pipeline.passage.experiment.outcome_reward import inputs as data
from pipeline.passage.scene_crossing import load_scene_crossing_checkpoint
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.evolution import (
    parameter_vector as vector, restore_parameters as assign,
    seeded_noise as noise, reward_weighted_step as update,
)
from pipeline.passage.training.source_binding import sha256_file


def fit_batch(cases,seed,positive_families,negative_families):
    """Draw whole fit families; every population member gets the same batch."""
    pools=defaultdict(lambda:defaultdict(list))
    for i,case in enumerate(cases):
        if case['role']=='fit':pools[str(case['fps'])][case['binding']['key'][0]].append(i)
    rng=random.Random(seed);selected=[]
    for rate,families in sorted(pools.items()):
        positives=[name for name,indices in families.items() if any(cases[i]['truth'] for i in indices)]
        negatives=[name for name,indices in families.items() if not any(cases[i]['truth'] for i in indices)]
        if not positives or positive_families<1:raise ValueError('fit cadence needs positive families')
        names=rng.sample(sorted(positives),min(positive_families,len(positives)))
        names+=rng.sample(sorted(negatives),min(negative_families,len(negatives)))
        for name in names:selected.extend(families[name])
    return sorted(selected)


def summary(metrics):
    return {key:metrics[key] for key in ('tp','fp','fn')}


def objective(metrics,fp_cost):
    """Equal cadence weight, so the larger 8 FPS set cannot hide 15 FPS misses."""
    values=[]
    for row in metrics['cadence'].values():
        truths=row['tp']+row['fn']
        if not truths:raise ValueError('each fit cadence needs physical positive truth')
        values.append(-(row['fn']+fp_cost*row['fp'])/truths)
    return sum(values)/len(values)


def eligible(metrics,baseline):
    return (metrics['negative_fp']==0 and metrics['tp']>=baseline['tp']
        and metrics['fp']<=baseline['fp']
        and (metrics['tp']>=baseline['tp']+3 or metrics['fp']<=baseline['fp']-3)
        and all(metrics['cadence'][rate]['tp']>=row['tp']
                and metrics['cadence'][rate]['fp']<=row['fp']
                for rate,row in baseline['cadence'].items()))


def rank(metrics):
    return metrics['tp'],-metrics['fp'],-metrics['fn']


class Scorer:
    """Batch scenes of the same length; never pad or invent camera samples."""
    def __init__(self,model,cases,metadata,device):
        self.model=model;self.cases=cases
        self.examples,self.frames,self.steps=data.prepare_examples(cases)
        self.thresholds=tuple(tuple(x) for x in metadata['thresholds'])
        self.prominence=metadata['architecture']['peak_prominence']
        self.groups={role:[i for i,c in enumerate(cases) if c['role']==role]
                     for role in ('fit','development')}
        self.buckets={};self.inputs={};self.rates={}
        for role,indices in self.groups.items():
            buckets=defaultdict(list)
            for i in indices:
                buckets[len(self.examples[i].timestamps_ms)].append(i)
                self.rates[i]=str(cases[i]['fps'])
            self.buckets[role]=list(buckets.values())
            self.inputs[role]=[tuple(torch.stack([getattr(self.examples[i],name) for i in rows]).to(device)
                for name in ('people','people_mask','camera_meta','lifecycle_events'))
                for rows in self.buckets[role]]
        self.parity_checks=0

    def set_fit_batch(self,seed,positive_families,negative_families):
        indices=fit_batch(self.cases,seed,positive_families,negative_families);wanted=set(indices)
        self.groups['fit_batch']=indices;self.buckets['fit_batch']=[];self.inputs['fit_batch']=[]
        for bucket,inputs in zip(self.buckets['fit'],self.inputs['fit'],strict=True):
            positions=[j for j,i in enumerate(bucket) if i in wanted]
            if not positions:continue
            self.buckets['fit_batch'].append([bucket[j] for j in positions])
            self.inputs['fit_batch'].append(tuple(x[positions] for x in inputs))
        return indices

    def evaluate(self,indices,logits):
        raw=training._evaluate_logits([self.examples[i] for i in indices],logits,
            thresholds=self.thresholds,peak_prominence=self.prominence,
            frames_rows=[self.frames[i] for i in indices],support_steps_rows=[self.steps[i] for i in indices])
        result=summary(raw['confusion'])
        result['negative_fp']=sum(v['fp'] for v in raw['by_family'].values() if v['tp']+v['fn']==0)
        return result

    @torch.inference_mode()
    def score(self,role,verify=False):
        self.model.eval();values={}
        for indices,inputs in zip(self.buckets[role],self.inputs[role],strict=True):
            rows=self.model(*inputs).cpu().unbind()
            for i,row in zip(indices,rows,strict=True):values[i]=row
        if verify:
            for i in self.groups[role]:
                sequential=training._logits_for_examples(self.model,[self.examples[i]],
                                                               device=next(self.model.parameters()).device)[0]
                def events(row):
                    return training._events_for_logits(self.examples[i],row,
                        thresholds=self.thresholds,peak_prominence=self.prominence,
                        frames=self.frames[i],support_steps=self.steps[i])
                if events(values[i])!=events(sequential):raise ValueError('mixed-batch event parity differs')
                self.parity_checks+=1
        indices=self.groups[role];result=dict(cadence={})
        for rate in sorted({self.rates[i] for i in indices}):
            subset=[i for i in indices if self.rates[i]==rate]
            result['cadence'][rate]=self.evaluate(subset,[values[i] for i in subset])
        for key in ('tp','fp','fn','negative_fp'):
            result[key]=sum(row[key] for row in result['cadence'].values())
        return result


def save_model(path,metadata,model,freeze_sha,stage):
    payload=deepcopy(metadata);payload['state_dict']={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    payload['training']['long_evolution']=dict(freeze_sha256=freeze_sha,stage=stage,data_policy='synthetic_only')
    training._atomic_torch_save(payload,path)


def search(arm,f,out,freeze_sha,scorer,baseline,initial,metadata,mask):
    result_path=out/(arm['name']+'-result.json')
    if result_path.exists():
        result=json.loads(result_path.read_bytes())
        if result['freeze_sha256']!=freeze_sha:raise ValueError('completed search freeze differs')
        return result
    model=scorer.model;parent=initial.clone();assign(model,parent)
    fit=scorer.score('fit');parent_reward=objective(fit,f['fp_cost'])
    fit_best=parent.clone();fit_best_reward=parent_reward;best=None;history=[];elapsed=0.
    state_path=out/(arm['name']+'-resume.pt')
    if state_path.exists():
        state=torch.load(state_path,map_location=initial.device,weights_only=True)
        if state['freeze_sha256']!=freeze_sha:raise ValueError('generation freeze differs')
        parent,fit,fit_best,fit_best_reward,best,history,elapsed=(state[k] for k in
            ('parent','fit','fit_best','fit_best_reward','best','history','elapsed'))
        parent_reward=objective(fit,f['fp_cost'])
    started=time.monotonic()
    for generation in range(len(history),arm['generations']):
        if elapsed+time.monotonic()-started>=f['seconds_per_arm']:break
        start_parent=parent
        seeds=[arm['seed']+generation*1000+i for i in range(arm['population'])]
        batch=scorer.set_fit_batch(f['sampler_seed']+generation,
            f['batch_positive_families'],f['batch_negative_families'])
        assign(model,parent)
        batch_parent_reward=objective(scorer.score('fit_batch'),f['fp_cost'])
        rewards=[];child_best=None;child_best_reward=batch_parent_reward
        sigma=arm['sigmas'][(generation//arm['sigma_period'])%len(arm['sigmas'])]
        for member,seed in enumerate(seeds):
            member_sigma=sigma if arm['method']=='weighted' else arm['sigmas'][member%len(arm['sigmas'])]
            candidate=parent+member_sigma*noise(seed,mask);assign(model,candidate)
            metrics=scorer.score('fit_batch');value=objective(metrics,f['fp_cost']);rewards.append(value)
            if value>child_best_reward:child_best=candidate.clone();child_best_reward=value
        child_full=None;child_full_reward=None
        if child_best is not None:
            assign(model,child_best);child_full=scorer.score('fit')
            child_full_reward=objective(child_full,f['fp_cost'])
            if child_full_reward>fit_best_reward:fit_best=child_best.clone();fit_best_reward=child_full_reward
        if arm['method']=='weighted':
            parent=update(parent,rewards,seeds,mask,sigma*arm['alpha_ratio'])
            assign(model,parent);fit=scorer.score('fit');parent_reward=objective(fit,f['fp_cost'])
            if parent_reward>fit_best_reward:fit_best=parent.clone();fit_best_reward=parent_reward
            if (generation+1)%arm['restart_every']==0:
                parent=fit_best.clone();assign(model,parent);fit=scorer.score('fit')
                parent_reward=objective(fit,f['fp_cost'])
        elif child_full_reward is not None and child_full_reward>parent_reward:
            parent=child_best;fit=child_full;parent_reward=child_full_reward
        assign(model,parent)
        row=dict(generation=generation+1,fit=fit,fit_reward=parent_reward,best_fit_reward=fit_best_reward,
            rewards=rewards,reward_std=float(torch.tensor(rewards).std(unbiased=False)),batch_indices=batch,
            batch_parent_reward=batch_parent_reward,
            sigmas=[sigma] if arm['method']=='weighted' else arm['sigmas'])
        if (generation+1)%f['development_every']==0 or generation+1==arm['generations']:
            checks=[]
            for label,weights in [('parent',parent),('fit_best',fit_best)]:
                assign(model,weights);development=scorer.score('development')
                checks.append(dict(checkpoint=label,metrics=development))
                if eligible(development,baseline['development']) and (best is None or rank(development)>rank(best['development'])):
                    path=out/(arm['name']+'-best.pt');data.input_mask(model,f['input_exclusions'])
                    save_model(path,metadata,model,freeze_sha,dict(arm=arm['name'],generation=generation+1,checkpoint=label))
                    best=dict(generation=generation+1,checkpoint=label,development=development,
                              model_path=path.as_posix(),model_sha256=sha256_file(path))
            row['development']=checks
        row['parent_update_l2']=float(torch.linalg.vector_norm(parent-start_parent))
        history.append(row)
        training._atomic_torch_save(dict(freeze_sha256=freeze_sha,parent=parent,fit=fit,
            fit_best=fit_best,fit_best_reward=fit_best_reward,best=best,history=history,
            elapsed=elapsed+time.monotonic()-started),state_path)
        print(json.dumps(dict(phase='generation',arm=arm['name'],
            **{k:v for k,v in row.items() if k!='rewards'},best=best)),flush=True)
    assign(model,parent);data.input_mask(model,f['input_exclusions'])
    save_model(out/(arm['name']+'-final.pt'),metadata,model,freeze_sha,dict(arm=arm['name'],generation=len(history)))
    assign(model,fit_best)
    save_model(out/(arm['name']+'-fit-best.pt'),metadata,model,freeze_sha,dict(arm=arm['name'],selection='fit_reward_only'))
    result=dict(freeze_sha256=freeze_sha,arm=arm,best=best,history=history,
                seconds=elapsed+time.monotonic()-started)
    data.publish(result_path,result);return result


def run(freeze_path):
    f=json.loads(freeze_path.read_bytes());freeze_sha=sha256_file(freeze_path);_check_inputs(Path.cwd(),f)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    device,hardware=data.laptop_device(f['compute']);out=Path(f['result_path']).parent
    out.mkdir(parents=True,exist_ok=True)
    if Path(f['result_path']).exists():raise FileExistsError(f['result_path'])
    plan=json.loads(Path(f['source_plan']).read_bytes())
    role_audit=data.audit_roles(plan['rows'],json.loads(Path(f['final_plan']).read_bytes())['rows'])
    if f['phase']!='train':raise ValueError('source preparation is complete; this helper trains only')
    cases=json.loads(Path(f['prepared']).read_bytes())['rows']
    by_key={(r['group'],r['arm']):r for r in plan['rows']}
    if len(by_key)!=len(plan['rows']):raise ValueError('duplicate scene identity')
    if {tuple(c['binding']['key']) for c in cases}!=set(by_key):
        raise ValueError('prepared scene identities differ')
    for case in cases:
        row=by_key[tuple(case['binding']['key'])]
        if case['truth']!=row['events'] or case['role']!=row['role']:raise ValueError('prepared membership differs')
        # Acquisition qualified the pixels; this consumer reads bound tapes only.
        if sha256_file(Path(case['tape_path']))!=case['tape_sha256']:raise ValueError('fit tape differs')
    if len(cases)!=len(plan['rows']):raise ValueError('incomplete preparation')
    model,metadata,_=load_scene_crossing_checkpoint(f['model']);model=model.to(device).eval()
    initial=vector(model);mask=data.input_mask(model,f['input_exclusions'])
    scorer=Scorer(model,cases,metadata,device)
    baseline={}
    for name,path in [('p065',f['control']),('initial',f['model'])]:
        loaded,_,_=load_scene_crossing_checkpoint(path);scorer.model=loaded.to(device).eval()
        baseline[name]=dict(fit=scorer.score('fit',True),development=scorer.score('development',True))
    scorer.model=model
    print(json.dumps(dict(phase='baseline',baseline=baseline,compute=hardware)),flush=True)
    arms=[search(arm,f,out,freeze_sha,scorer,baseline['p065'],initial,metadata,mask) for arm in f['arms']]
    choices=[a['best'] for a in arms if a['best']]
    selected=max(choices,key=lambda r:rank(r['development'])) if choices else None
    if selected:
        loaded,_,_=load_scene_crossing_checkpoint(selected['model_path']);scorer.model=loaded.to(device)
        if scorer.score('development',True)!=selected['development']:raise ValueError('selected score differs')
        data.input_mask(scorer.model,f['input_exclusions'])
    result=dict(freeze_sha256=freeze_sha,bindings=f['bindings'],baseline=baseline,arms=arms,
        selected=selected,decision='development_gate_passed' if selected else 'no_development_winner',
        compute=hardware,model_device=str(next(scorer.model.parameters()).device),
        gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
        batched_sequential_scene_checks=scorer.parity_checks)
    result.update(role_audit=role_audit,limits=f['limits'])
    data.publish(Path(f['result_path']),result)
    print(json.dumps(dict(phase='complete',decision=result['decision'])),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze',type=Path,required=True)
    run(parser.parse_args().freeze)


if __name__=='__main__':main()
