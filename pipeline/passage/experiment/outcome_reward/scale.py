"""Small synthetic-only ES pilot through the existing settled-event scorer."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import time
import platform

import torch

from pipeline.passage.benchmark.settlement_trace import read_tape
from pipeline.passage.scene_crossing import load_scene_crossing_checkpoint
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.evolution import (
    parameter_vector as vector, restore_parameters as assign,
    seeded_noise as noise, reward_weighted_step as update,
)
from pipeline.runtime.jetson_performance import is_jetson
from pipeline.passage.training.runtime_replay import replay_runtime_tape, settled_events_from_snapshot
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.train import TruthEvent


def reward(metrics):
    """Count every missed truth and charge false events twice; no net counting."""
    c = metrics['confusion']
    return -float(c['fn'] + 2*c['fp'])


def prepare(cases):
    examples, frames, steps = [], [], []
    for case in cases:
        family, arm = case['binding']['key']
        world = family+'/'+arm
        tape = read_tape(Path(case['tape_path']), case['tape_sha256'])
        collector = training._FeatureCollector()
        replay_runtime_tape(collector, tape, flush_ms=0)
        ticks = torch.tensor([f.timestamp_ms for f in collector.frames], dtype=torch.float64)
        meta = torch.stack([f.camera_meta for f in collector.frames])
        truth = tuple(TruthEvent(world, family, r['actor_id'], r['direction'], r['timestamp_ms'])
                      for r in case['truth'])
        labels, supervision = training._supervision_for(ticks, meta, truth,
                                                       policy=training.DEFAULT_SUPERVISION_POLICY)
        example = training.SceneCrossingExample(
            world, family, ticks, torch.stack([f.people for f in collector.frames]),
            torch.stack([f.people_mask for f in collector.frames]), meta, labels, supervision,
            truth, frozenset(t.key for t in truth),
            torch.stack([f.lifecycle_events for f in collector.frames]),
            tuple(collector.endpoint_edges))
        examples.append(example)
        ff = training._calibration_frames(example)
        frames.append(ff)
        steps.append(training._calibration_support_steps(example, ff))
    return examples, frames, steps


def compact(metrics):
    return dict(**metrics['confusion'], duplicates=metrics['duplicates'],
                wrong_direction=metrics['wrong_direction'], reward=reward(metrics),
                by_family=metrics['by_family'])


def publish(path, payload):
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False)+'\n', encoding='utf8', newline='\n')
    temp.replace(path)


def laptop_device(expected):
    """Require the explicitly frozen local CUDA hardware, without CPU fallback."""
    if is_jetson() or platform.system() != 'Windows' or not torch.cuda.is_available():
        raise RuntimeError('this experiment requires the Windows laptop CUDA device')
    actual = dict(system=platform.system(), machine=platform.machine(),
                  device=torch.cuda.get_device_name(0),
                  vram_bytes=torch.cuda.get_device_properties(0).total_memory,
                  torch=str(torch.__version__), cuda=torch.version.cuda)
    if actual != expected:
        raise RuntimeError('laptop hardware/software differs from the frozen receipt')
    return torch.device('cuda:0'), actual


def exclusion_mask(model):
    masks = []
    for name, p in model.named_parameters():
        mask = torch.ones_like(p)
        if name == 'exit_expert.person.0.weight':
            if p[:,6:68].count_nonzero():
                raise ValueError('excluded exit fields differ')
            mask[:,6:68] = 0
        masks.append(mask.flatten())
    return torch.cat(masks)


class Scorer:
    """Batch equal-length scenes on GPU; retain the production CPU settlement."""
    def __init__(self, model, cases, fit_families, metadata, device):
        self.model, self.device = model, device
        self.examples, self.frames, self.steps = prepare(cases)
        self.thresholds = tuple(tuple(x) for x in metadata['thresholds'])
        self.prominence = metadata['architecture']['peak_prominence']
        fit = [i for i,c in enumerate(cases) if c['binding']['key'][0] in fit_families]
        self.groups = dict(fit=fit, probe=[i for i in range(len(cases)) if i not in fit])
        self.inputs = {}
        for group, indices in self.groups.items():
            self.inputs[group] = tuple(torch.stack([getattr(self.examples[i],name)
                for i in indices]).to(device) for name in
                ('people','people_mask','camera_meta','lifecycle_events'))
        self.parity_checks = 0

    def evaluate_logits(self, group, logits):
        indices = self.groups[group]
        return training._evaluate_logits([self.examples[i] for i in indices], logits,
            thresholds=self.thresholds, peak_prominence=self.prominence,
            frames_rows=[self.frames[i] for i in indices],
            support_steps_rows=[self.steps[i] for i in indices])

    @torch.inference_mode()
    def score(self, group, verify=False):
        self.model.eval()
        logits = list(self.model(*self.inputs[group]).cpu().unbind())
        if verify:
            indices = self.groups[group]
            sequential = training._logits_for_examples(self.model,
                [self.examples[i] for i in indices], device=self.device)
            for i,a,b in zip(indices,logits,sequential,strict=True):
                def events(row):
                    return training._events_for_logits(self.examples[i],row,
                        thresholds=self.thresholds,peak_prominence=self.prominence,
                        frames=self.frames[i],support_steps=self.steps[i])
                if events(a) != events(b):
                    raise ValueError('batched/sequential event decisions differ')
            self.parity_checks += len(indices)
        return compact(self.evaluate_logits(group,logits))


def fitness(row, fp_cost):
    return -float(row['fn']+fp_cost*row['fp'])


def selection_key(row):
    # Baseline is retained; no extra probe FP can displace a safe incumbent.
    return (-row['probe']['fp'], row['probe']['tp'], -row['probe']['fn'], row['fit']['reward'])


def checkpoint_model(path, metadata, model, freeze_sha, arm, generation):
    candidate = deepcopy(metadata)
    candidate['state_dict'] = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    candidate['training'] = dict(metadata['training'],outcome_reward_scale=dict(
        freeze_sha256=freeze_sha,arm=arm,generation=generation,data_policy='synthetic_only'))
    training._atomic_torch_save(candidate,path)


def run(freeze_path):
    f = json.loads(freeze_path.read_bytes()); freeze_sha = sha256_file(freeze_path)
    for name,digest in f['bindings']['files'].items():
        if sha256_file(Path(name)) != digest: raise ValueError('changed input: '+name)
    if sha256_file(Path(__file__)) != f['bindings']['helper_sha256']:
        raise ValueError('helper changed')
    out = Path(f['result_path']).parent; out.mkdir(parents=True,exist_ok=True)
    if Path(f['result_path']).exists(): raise FileExistsError(f['result_path'])
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    device,hardware = laptop_device(f['compute'])
    model,metadata,_ = load_scene_crossing_checkpoint(f['model'])
    model = model.to(device).eval()
    if next(model.parameters()).device != device or list(model.buffers()):
        raise ValueError('expected buffer-free model on the frozen CUDA device')
    initial = vector(model); mask = exclusion_mask(model)
    cases = json.loads(Path(f['control']).read_bytes())['cases']
    scorer = Scorer(model,cases,f['fit_families'],metadata,device)
    baseline = dict(fit=scorer.score('fit',True),probe=scorer.score('probe',True))
    # Complete baseline decisions must also match the original causal tapes.
    logits = training._logits_for_examples(model,scorer.examples,device=device)
    for i,(case,example) in enumerate(zip(cases,scorer.examples,strict=True)):
        actual = training._events_for_logits(example,logits[i],thresholds=scorer.thresholds,
            peak_prominence=scorer.prominence,frames=scorer.frames[i],support_steps=scorer.steps[i])
        if actual != settled_events_from_snapshot({'events':case['events']},stream_id=example.world_id):
            raise ValueError('frozen baseline decisions differ')
    print(json.dumps(dict(phase='baseline',compute=hardware,baseline=baseline)),flush=True)
    results = []
    for arm in f['arms']:
        path = out/(arm['name']+'-resume.pt'); result_path = out/(arm['name']+'-result.json')
        if result_path.exists():
            finished = json.loads(result_path.read_bytes())
            if finished['freeze_sha256'] != freeze_sha: raise ValueError('arm freeze differs')
            results.append(finished); continue
        parent = initial.clone(); history = []; first = 0; elapsed = 0.
        best = dict(generation=0,**baseline)
        if path.exists():
            state = torch.load(path,map_location=device,weights_only=True)
            if state['freeze_sha256'] != freeze_sha: raise ValueError('resume freeze differs')
            parent,history,first,elapsed,best = (state[k] for k in
                ('parent','history','generation','elapsed','best'))
        else:
            assign(model,parent)
            checkpoint_model(out/(arm['name']+'-best.pt'),metadata,model,freeze_sha,arm['name'],0)
        started = time.monotonic()
        for generation in range(first,arm['generations']):
            if elapsed+time.monotonic()-started >= f['max_seconds_per_arm']: break
            seeds = [f['seed']+generation*1000+i for i in range(arm['population'])]
            scores = []
            for seed in seeds:
                assign(model,parent+arm['sigma']*noise(seed,mask))
                scores.append(fitness(scorer.score('fit'),arm['fp_cost']))
            parent = update(parent,scores,seeds,mask,arm['alpha']); assign(model,parent)
            row = dict(generation=generation+1,rewards=scores,
                reward_std=float(torch.tensor(scores).std(unbiased=False)),fit=scorer.score('fit'))
            row['objective'] = fitness(row['fit'],arm['fp_cost'])
            if (generation+1)%f['probe_every']==0 or generation+1==arm['generations']:
                row['probe'] = scorer.score('probe',True)
                if row['fit']['fp']<=baseline['fit']['fp'] and selection_key(row)>selection_key(best):
                    best = {k:v for k,v in row.items() if k!='rewards'}
                    checkpoint_model(out/(arm['name']+'-best.pt'),metadata,model,
                                     freeze_sha,arm['name'],generation+1)
            history.append(row)
            training._atomic_torch_save(dict(freeze_sha256=freeze_sha,parent=parent.cpu(),
                history=history,generation=generation+1,elapsed=elapsed+time.monotonic()-started,
                best=best),path)
            print(json.dumps(dict(phase='generation',arm=arm['name'],
                **{k:v for k,v in row.items() if k!='rewards'},best_generation=best['generation'])),flush=True)
            if ('probe' in row and row['fit']['fp']==row['fit']['fn']==0
                    and row['probe']['fp']==row['probe']['fn']==0): break
        assign(model,parent)
        checkpoint_model(out/(arm['name']+'-final.pt'),metadata,model,freeze_sha,arm['name'],len(history))
        finished = dict(freeze_sha256=freeze_sha,arm=arm,best=best,history=history,
            seconds=elapsed+time.monotonic()-started,
            best_model=(out/(arm['name']+'-best.pt')).as_posix(),
            best_model_sha256=sha256_file(out/(arm['name']+'-best.pt')))
        publish(result_path,finished); results.append(finished)
    # One conventional control shares the maximum single-arm walltime budget.
    # It uses the same source, fixed decoder and source-field exclusions.
    import random
    assign(model,initial);model.train()
    p=dict(model.named_parameters())['exit_expert.person.0.weight']
    def masked(gradient):
        gradient=gradient.clone();gradient[:,6:68]=0;return gradient
    hook=p.register_hook(masked)
    opt=torch.optim.AdamW(model.parameters(),lr=f['adam_lr'],weight_decay=1e-4)
    weights=training._event_positive_weights([scorer.examples[i] for i in scorer.groups['fit']]).to(device)
    rng=random.Random(f['seed']);order=list(range(len(scorer.groups['fit'])));rng.shuffle(order)
    budget=max(r['seconds'] for r in results);start=time.monotonic();step=0;checks=[]
    next_check=budget/4
    while time.monotonic()-start<budget and step<f['adam_max_steps']:
        j=order[step%len(order)];example=scorer.examples[scorer.groups['fit'][j]]
        inputs=tuple(x[j:j+1] for x in scorer.inputs['fit'])
        logits=model(*inputs)[0]
        loss=training._event_focal_loss(logits,example.event_labels.to(device),
            positive_weights=weights,supervision_mask=example.event_supervision_mask.to(device))
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.0);opt.step();step+=1
        if step%len(order)==0:rng.shuffle(order)
        if time.monotonic()-start>=next_check:
            checks.append(dict(step=step,fit=scorer.score('fit'),probe=scorer.score('probe',True)))
            next_check+=budget/4;model.train()
            print(json.dumps(dict(phase='conventional',**checks[-1])),flush=True)
    checks.append(dict(step=step,fit=scorer.score('fit'),probe=scorer.score('probe',True)))
    hook.remove()
    if p[:,6:68].count_nonzero():raise ValueError('excluded fields regrew')
    checkpoint_model(out/'adam-final.pt',metadata,model,freeze_sha,'adam',step)
    passes=[r for r in results if r['best']['probe']['tp']>=baseline['probe']['tp']+2
            and r['best']['probe']['fp']<=baseline['probe']['fp']]
    result=dict(freeze_sha256=freeze_sha,bindings=f['bindings'],compute=hardware,
        model_device=str(next(model.parameters()).device),
        gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
        decision='diagnostic_gate_passed' if passes else 'no_diagnostic_winner',baseline=baseline,
        arms=results,adam=dict(checks=checks,seconds=time.monotonic()-start,steps=step,
                              capped=step==f['adam_max_steps']),
        batched_sequential_scene_checks=scorer.parity_checks,
        scope='Consumed synthetic search only; no independent or real confirmation.')
    publish(Path(f['result_path']),result);print(json.dumps(dict(phase='complete',decision=result['decision'])),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze',type=Path,required=True)
    run(parser.parse_args().freeze)


if __name__=='__main__':main()


