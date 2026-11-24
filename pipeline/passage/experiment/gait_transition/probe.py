"""Compare the existing distance-clock gait with a bounded idle blend."""
import json
import math
from pathlib import Path
import subprocess

import cv2

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import P, publish, read_bound
from pipeline.passage.training.inspection_view import coverage
from pipeline.passage.training.rendered_observation import discover_blender
from pipeline.passage.training.source_binding import sha256_file

OUT = Path(__file__).parent/'output/v1'
FREEZE = P/'benchmark/receipts/gait-transition-v1-freeze-20261125.json'
RESULT = OUT/'v1.json'


def foot_summary(rows, ticks):
    if [r['tick'] for r in rows] != list(range(len(rows))):
        raise ValueError('missing foot samples')
    chosen = [rows[t] for t in ticks]
    return {name:dict(head_z_range_m=[min(r['feet'][name]['head'][2] for r in chosen),
                                   max(r['feet'][name]['head'][2] for r in chosen)],
        head_xy_span_m=max(math.dist(a['feet'][name]['head'][:2],b['feet'][name]['head'][:2])
                          for a in chosen for b in chosen)) for name in ('foot_l','foot_r')}


def main():
    if RESULT.exists():
        raise FileExistsError(RESULT)
    f=json.loads(FREEZE.read_bytes()); b=f['bindings']
    if sha256_file(Path(__file__))!=b['helper_sha256']:
        raise ValueError('helper drift')
    for name,digest in b['files'].items():
        if sha256_file(Path(name))!=digest:
            raise ValueError(f'input drift: {name}')
    original=read_bound(Path(f['original_manifest_path']),f['original_manifest_sha256'])
    results={}
    for case in f['cases']:
        name=case['name']; spec=read_bound(Path(case['spec_path']),case['spec_sha256'])
        assert len(spec['actors'][1]['trajectory']['samples'])==len(original['samples'])
        folder=OUT/name
        folder.mkdir(parents=True,exist_ok=True)
        images=folder/'inspection'
        with (folder/'blender.log').open('wb') as log:
            subprocess.run([str(discover_blender()),'--background','--factory-startup','--python-exit-code','1',
                '--python',str(P/'training/inspection_view_blender.py'),'--','--renderer',str(Path(__file__).with_name('renderer_trial.py')),
                '--spec',case['spec_path'],'--output',str(images),'--actor','second'],stdout=log,stderr=subprocess.STDOUT,check=True)
        geometry=json.loads((images/'geometry.json').read_bytes()); manifest=json.loads((images/'intercepted-loop/render-manifest.json').read_bytes())
        assert geometry['source_spec_sha256']==case['spec_sha256'] and geometry['actor']=='second'
        count=len(original['samples']); rows=geometry['rows']; metrics=coverage(rows,count)
        assert len(manifest['samples'])==count and manifest['actors']==original['actors']
        root_error=0.
        for a,z in zip(manifest['samples'],original['samples'],strict=True):
            assert {k:v for k,v in a.items() if k!='actors'}=={k:v for k,v in z.items() if k!='actors'}
            for ar,zr in zip(a['actors'],z['actors'],strict=True):
                assert {k:v for k,v in ar.items() if k!='root_m'}=={k:v for k,v in zr.items() if k!='root_m'}
                root_error=max(root_error,math.dist(ar['root_m'][:2],zr['root_m'][:2]))
        assert root_error<=1e-4
        feet=json.loads((images/'intercepted-loop/feet.json').read_bytes())['second']
        assert len(feet['rows'])==count and len(feet['weights'])==count
        if name=='candidate':
            assert all(feet['weights'][t]==0 for t in (*range(25),*range(57,89)))
            assert all(feet['weights'][t]==1 for t in range(35,46))
        video=folder/'review.mp4'; writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),4.,(480,480))
        if not writer.isOpened():
            raise RuntimeError('video writer failed')
        try:
            for t in range(count):
                frame=cv2.imread(str(images/f'frame-{t:04d}.png'))
                if frame is None or frame.shape!=(480,480,3):
                    raise ValueError('missing inspection image')
                cv2.putText(frame,f'Inspection only | F {t:03d}',(12,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
                writer.write(frame)
        finally:
            writer.release()
        results[name]=dict(coverage=metrics,root_xy_error_m=root_error,geometry_sha256=sha256_file(images/'geometry.json'),
            foot_sha256=sha256_file(images/'intercepted-loop/feet.json'),review_path=video.as_posix(),review_sha256=sha256_file(video),
            stationary_start=foot_summary(feet['rows'],range(25)),stationary_end=foot_summary(feet['rows'],range(57,89)),
            turn=foot_summary(feet['rows'],range(35,46)),
            start_unique_meshes=len({rows[t]['mesh_sha256'] for t in range(25)}),
            end_unique_meshes=len({rows[t]['mesh_sha256'] for t in range(57,89)}),
            stationary_lowest_z_m=min(rows[t]['min_z_m'] for t in (*range(25),*range(57,89))))
        print(name,results[name],flush=True)
    publish(RESULT,dict(bindings=b,summary=results,decision='await_independent_gait_review'))


if __name__=='__main__':
    main()
