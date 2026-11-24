"""Inspect the exact geometry-qualified schedule, preserving its contact evidence."""
import json
from pathlib import Path
import subprocess

import cv2

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import P,publish,read_bound
from pipeline.passage.training.inspection_view import coverage
from pipeline.passage.training.rendered_observation import discover_blender
from pipeline.passage.training.source_binding import sha256_file

OUT=Path(__file__).parent/'output/visual-v2'
FREEZE=P/'benchmark/receipts/contact-stepping-v2-visual-freeze-20261125.json'
RESULT=OUT/'v2.json'


def main():
    if RESULT.exists(): raise FileExistsError(RESULT)
    f=json.loads(FREEZE.read_bytes()); b=f['bindings']
    if sha256_file(Path(__file__))!=b['helper_sha256']: raise ValueError('helper drift')
    for name,digest in b['files'].items():
        if sha256_file(Path(name))!=digest: raise ValueError(f'input drift: {name}')
    spec=read_bound(Path(f['spec_path']),f['spec_sha256']); count=len(spec['actors'][1]['trajectory']['samples']); OUT.mkdir(parents=True,exist_ok=True); images=OUT/'inspection'
    with (OUT/'blender.log').open('wb') as log:
        subprocess.run([str(discover_blender()),'--background','--factory-startup','--python-exit-code','1','--python',str(P/'training/inspection_view_blender.py'),'--','--renderer',str(Path(__file__).with_name('reach_replay.py')),'--spec',f['spec_path'],'--output',str(images),'--actor','second'],stdout=log,stderr=subprocess.STDOUT,check=True)
    geom=images/'geometry.json'; g=json.loads(geom.read_bytes()); assert g['source_spec_sha256']==f['spec_sha256'] and g['actor']=='second'
    metrics=coverage(g['rows'],count); contacts=images/'intercepted-loop/contacts.json'
    assert json.loads(contacts.read_bytes())==read_bound(Path(f['contact_path']),f['contact_sha256']), 'contact replay differs'
    manifest=json.loads((images/'intercepted-loop/render-manifest.json').read_bytes()); original=read_bound(Path(f['manifest_path']),f['manifest_sha256'])
    assert manifest['samples']==original['samples'] and manifest['actors']==original['actors']
    video=OUT/'review.mp4'; writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),4.,(480,480))
    if not writer.isOpened(): raise RuntimeError('video writer failed')
    try:
        for t in range(count):
            frame=cv2.imread(str(images/f'frame-{t:04d}.png'))
            if frame is None or frame.shape!=(480,480,3): raise ValueError('missing inspection image')
            cv2.putText(frame,f'Inspection only | F {t:03d}',(12,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA); writer.write(frame)
    finally: writer.release()
    publish(RESULT,dict(bindings=b,coverage=metrics,geometry_sha256=sha256_file(geom),contact_sha256=sha256_file(contacts),contact_rows_exact=True,review_path=video.as_posix(),review_sha256=sha256_file(video),decision='await_independent_contact_gait_review'))


if __name__=='__main__': main()
