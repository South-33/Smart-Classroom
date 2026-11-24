"""Measure full-body evidence coverage using one corrected synthetic control."""
import json
from pathlib import Path
import subprocess
import time

import cv2

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import P, publish, read_bound
from pipeline.passage.training.rendered_observation import discover_blender
from pipeline.passage.training.source_binding import sha256_file

OUT = Path(__file__).parent/'output/v1'
FREEZE = P/'benchmark/receipts/inspection-view-workflow-v1-freeze-20261125.json'
RESULT = OUT/'v1.json'


def coverage(rows, count):
    if [r['tick'] for r in rows] != list(range(count)):
        raise ValueError('missing or unordered tick evidence')
    if any(r['vertex_count']<=0 or r['min_z_m']>r['max_z_m'] or r['min_image_margin']<=0 for r in rows):
        raise ValueError('invalid or clipped mesh')
    return dict(ticks=count,fully_in_frame=sum(r['min_image_margin']>0 for r in rows),
        min_image_margin=min(r['min_image_margin'] for r in rows),
        min_ground_relative_z_m=min(r['min_z_m'] for r in rows),
        max_ground_relative_lowest_z_m=max(r['min_z_m'] for r in rows))


def main():
    if RESULT.exists():
        raise FileExistsError(RESULT)
    f=json.loads(FREEZE.read_bytes()); b=f['bindings']
    if sha256_file(Path(__file__))!=b['helper_sha256']:
        raise ValueError('helper drift')
    for path,digest in b['files'].items():
        if sha256_file(Path(path))!=digest:
            raise ValueError(f'input drift: {path}')
    spec=read_bound(Path(f['spec_path']),f['spec_sha256'])
    count=round(spec['duration_seconds']*spec['fps'])+1
    OUT.mkdir(parents=True,exist_ok=True)
    images=OUT/'inspection'
    start=time.perf_counter()
    with (OUT/'blender.log').open('wb') as log:
        subprocess.run([str(discover_blender()),'--background','--factory-startup','--python-exit-code','1',
            '--python',str(Path(__file__).with_name('worker.py')),'--','--renderer',str(P/'training/rendered_observation_blender.py'),
            '--spec',f['spec_path'],'--output',str(images),'--actor',f['actor']],stdout=log,stderr=subprocess.STDOUT,check=True)
    geometry=json.loads((images/'geometry.json').read_bytes())
    if geometry['source_spec_sha256']!=f['spec_sha256'] or geometry['actor']!=f['actor']:
        raise ValueError('inspection source differs')
    metrics=coverage(geometry['rows'],count)
    manifest=json.loads((images/'intercepted-loop/render-manifest.json').read_bytes())
    original=read_bound(Path(f['original_manifest_path']),f['original_manifest_sha256'])
    if manifest['samples']!=original['samples'] or manifest['actors']!=original['actors']:
        raise ValueError('inspection altered render clock, phase or root')
    video=OUT/'review.mp4'
    writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),4.,(480,480))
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
    publish(RESULT,dict(bindings=b,summary=metrics,geometry_sha256=sha256_file(images/'geometry.json'),
        review_path=video.as_posix(),review_sha256=sha256_file(video),wall_seconds=time.perf_counter()-start,
        decision='await_independent_inspection_review'))
    print(metrics,flush=True)


if __name__=='__main__':
    main()
