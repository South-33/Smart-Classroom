"""One frozen candidate versus P065 on preselected new rendered scene families."""
import argparse
import json
import os
from pathlib import Path
import platform

import torch

from pipeline.passage.benchmark.mask_observations import source_rows
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import validate_physical, source_digest
from pipeline.passage.scene_crossing import SceneCrossingRuntime
from pipeline.passage.training import rendered_observation as rendered
from pipeline.passage.training.actor_masks import validate_visible_actor_masks
from pipeline.passage.training.runtime_replay import replay_runtime_tape, settled_events_from_snapshot
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.train import TruthEvent, _match_events_to_truth
from pipeline.runtime.jetson_performance import is_jetson


def metrics(snapshot, truth, stream, tolerance):
    events = settled_events_from_snapshot(snapshot,stream_id=stream)
    targets = [TruthEvent(stream,stream.split('/')[0],r['actor_id'],r['direction'],r['timestamp_ms'])
               for r in truth]
    pairs,_,matched = _match_events_to_truth(events,targets,event_association_ms=tolerance)
    return dict(tp=len(pairs),fp=len(events)-len(pairs),fn=len(targets)-len(matched))


def qualifies(control,candidate,negative_fp,return_control,return_candidate):
    gain = candidate['tp']>=control['tp']+3
    ceiling = candidate['tp']>=27 and candidate['tp']>=control['tp'] and candidate['fp']==0
    return ((gain or ceiling) and candidate['fp']<=control['fp'] and negative_fp==0
            and return_candidate>=return_control)


def gate_impossible(cases, remaining):
    """Use optimistic remaining truth recovery; never spend past a failed gate."""
    tp = {name:sum(c['scores'][name]['canonical']['tp'] for c in cases)
          for name in ('p065','candidate')}
    possible = tp['candidate']+sum(len(row['events']) for row in remaining)
    if possible < tp['p065']+3 and possible < 27:
        return 'insufficient remaining truths for the minimum gain or ceiling'
    returns = {name:sum(c['scores'][name]['canonical']['tp'] for c in cases
                       if c['key'][1]=='return') for name in tp}
    if returns['candidate']+sum(len(r['events']) for r in remaining
                               if r['arm']=='return') < returns['p065']:
        return 'return preservation is unreachable'
    if any(c['key'][1]=='negative' and c['scores']['candidate']['canonical']['fp'] for c in cases):
        return 'standalone negative false-positive gate failed'
    return None


def publish(path,payload):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n',encoding='utf8',newline='\n')
    temp.replace(path)


def run(freeze_path):
    f=json.loads(freeze_path.read_bytes());freeze_sha=sha256_file(freeze_path)
    for name,digest in f['bindings']['files'].items():
        if sha256_file(Path(name))!=digest:raise ValueError('changed input: '+name)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    if is_jetson() or platform.system()!='Windows' or not torch.cuda.is_available():
        raise RuntimeError('fresh synthetic work requires the laptop CUDA environment')
    if torch.cuda.get_device_name(0)!=f['compute']['device']:raise RuntimeError('laptop GPU differs')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    plan=json.loads(Path(f['plan']).read_bytes());out=Path(f['result_path']).parent
    out.mkdir(parents=True,exist_ok=True)
    if Path(f['result_path']).exists():raise FileExistsError(f['result_path'])
    production,*_=rendered._model_paths();blender=rendered.discover_blender(None)
    cases=[];stop_reason=None
    for index,row in enumerate(plan['rows']):
        key=row['group']+'/'+row['arm'];checkpoint=out/(row['group']+'-'+row['arm']+'.json')
        spec_path=Path(row['spec_path']);spec=json.loads(spec_path.read_bytes())
        if sha256_file(spec_path)!=row['spec_sha256']:raise ValueError('spec differs')
        folder=Path(spec['output_dir']);manifest_path=folder/'render-manifest.json'
        if checkpoint.exists():
            done=json.loads(checkpoint.read_bytes())
            if done['freeze_sha256']!=freeze_sha:raise ValueError('case freeze differs')
            for name,digest in done['derived_bindings'].items():
                if sha256_file(Path(name))!=digest:raise ValueError('case bytes changed')
            source_rows(folder,done['source_sha256'])
            cases.append(done)
            stop_reason=gate_impossible(cases,plan['rows'][index+1:])
            if stop_reason:break
            continue
        if not manifest_path.exists():rendered._run_blender(blender,spec_path)
        manifest=json.loads(manifest_path.read_bytes())
        physical=validate_physical(row,spec,manifest)
        masks=validate_visible_actor_masks(folder,manifest);masks.pop('visible_boxes')
        source_sha=source_digest(folder,manifest);source_rows(folder,source_sha)
        tape,perception=rendered._production_tape(output_dir=folder,manifest=manifest,production=production)
        tape_path=out/(row['group']+'-'+row['arm']+'-tape.json');rendered._write_tape(tape_path,tape)
        scores={};events={}
        for name,path in f['models'].items():
            runtime=SceneCrossingRuntime(checkpoint_path=path,run_id=key)
            snapshot=replay_runtime_tape(runtime,tape)
            scores[name]=dict(canonical=metrics(snapshot,row['events'],key,3000),
                              tight500=metrics(snapshot,row['events'],key,500))
            events[name]=snapshot['events']
        done=dict(freeze_sha256=freeze_sha,key=[row['group'],row['arm']],truth=row['events'],
            physical=physical,masks=masks,source_sha256=source_sha,scores=scores,events=events,
            perception=perception,derived_bindings={str(manifest_path):sha256_file(manifest_path),
                                                   str(tape_path):sha256_file(tape_path)})
        publish(checkpoint,done);cases.append(done)
        print(json.dumps(dict(phase='fresh_scene',key=key,scores=scores)),flush=True)
        stop_reason=gate_impossible(cases,plan['rows'][index+1:])
        if stop_reason:break
    totals={name:{metric:{k:sum(c['scores'][name][metric][k] for c in cases)
                         for k in ('tp','fp','fn')} for metric in ('canonical','tight500')}
            for name in f['models']}
    negative_fp=sum(c['scores']['candidate']['canonical']['fp'] for c in cases if c['key'][1]=='negative')
    returns={name:sum(c['scores'][name]['canonical']['tp'] for c in cases if c['key'][1]=='return')
             for name in f['models']}
    passed=not stop_reason and qualifies(totals['p065']['canonical'],totals['candidate']['canonical'],negative_fp,
                     returns['p065'],returns['candidate'])
    result=dict(freeze_sha256=freeze_sha,bindings=f['bindings'],
        decision='unseen_synthetic_gate_passed' if passed else 'unseen_synthetic_gate_failed',
        totals=totals,negative_candidate_fp=negative_fp,return_tp=returns,cases=cases,
        limits=f['limits'],compute=f['compute'],stop_reason=stop_reason,
        completed_scenes=len(cases),planned_scenes=len(plan['rows']))
    publish(Path(f['result_path']),result)
    print(json.dumps(dict(phase='complete',decision=result['decision'],totals=totals)),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze',type=Path,required=True)
    run(parser.parse_args().freeze)


if __name__=='__main__':main()
