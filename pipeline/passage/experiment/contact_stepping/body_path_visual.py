"""Render inspection-only videos from the four distinct joint-qualified motion schedules."""
import json
from pathlib import Path
import subprocess

import cv2

from pipeline.passage.experiment.contact_stepping.joint_gate import finite,validate_manifest
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import P,publish,read_bound
from pipeline.passage.training.inspection_view import coverage
from pipeline.passage.training.rendered_observation import discover_blender
from pipeline.passage.training.source_binding import sha256_file as h

OUT=Path(__file__).parent/'output/body-paths-visual-v1'
FREEZE=P/'benchmark/receipts/contact-body-paths-visual-v1-freeze-20261125.json'
RESULT=OUT/'v1.json'


def inspect(case):
    folder=OUT/case['id']; images=folder/'inspection'; spec=read_bound(Path(case['spec_path']),case['spec_sha256'])
    actor=next(a for a in spec['actors'] if a['actor_id']==case['actor']); count=len(actor['trajectory']['samples'])
    with (folder/'blender.log').open('xb') as log:
        subprocess.run([str(discover_blender()),'--background','--factory-startup','--python-exit-code','1',
            '--python',str(P/'training/inspection_view_blender.py'),'--','--renderer',str(Path(__file__).with_name('reach_replay.py')),
            '--spec',case['spec_path'],'--output',str(images),'--actor',case['actor']],stdout=log,stderr=subprocess.STDOUT,check=True)
    geom=images/'geometry.json'; g=json.loads(geom.read_bytes()); assert finite(g) and g['source_spec_sha256']==case['spec_sha256'] and g['actor']==case['actor']
    metrics=coverage(g['rows'],count); contacts=images/'intercepted-loop/contacts.json'
    assert h(contacts)==case['contact_sha256'],'exact contact replay differs'
    manifest=json.loads((images/'intercepted-loop/render-manifest.json').read_bytes()); original=read_bound(Path(case['manifest_path']),case['manifest_sha256'])
    validate_manifest(manifest,original)
    expected=read_bound(Path(case['boundary_path']),case['boundary_sha256'])
    assert [(r['mesh_sha256'],r['vertex_count']) for r in g['rows']]==[(r['actors'][case['actor']]['mesh_sha256'],r['actors'][case['actor']]['vertex_count']) for r in expected if r['camera_index']==0], 'inspection mesh differs from joint geometry'
    video=folder/'review.mp4'; writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),4.,(480,480))
    if not writer.isOpened(): raise RuntimeError('video writer failed')
    try:
        for t in range(count):
            frame=cv2.imread(str(images/f'frame-{t:04d}.png'))
            if frame is None or frame.shape!=(480,480,3): raise ValueError('missing inspection image')
            cv2.putText(frame,f'Inspection only | F {t:03d}',(12,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA); writer.write(frame)
    finally: writer.release()
    return dict(spec_sha256=case['spec_sha256'],coverage=metrics,geometry_sha256=h(geom),contact_sha256=h(contacts),
        review_path=video.as_posix(),review_sha256=h(video),contact_rows_exact=True,joint_meshes_exact=True)


def main():
    if RESULT.exists(): raise FileExistsError(RESULT)
    f=json.loads(FREEZE.read_bytes()); b=f['bindings']
    if h(Path(__file__))!=b['helper_sha256']: raise ValueError('helper drift')
    for name,digest in b['files'].items():
        if h(Path(name))!=digest: raise ValueError(f'input drift: {name}')
    rows={}
    for case in f['cases']:
        folder=OUT/case['id']; checkpoint=folder/'result.json'
        if checkpoint.exists(): r=json.loads(checkpoint.read_bytes())
        else:
            r=inspect(case); publish(checkpoint,r)
        assert r['spec_sha256']==case['spec_sha256'] and r['contact_rows_exact'] and r['joint_meshes_exact'] and r['contact_sha256']==case['contact_sha256']
        assert h(Path(r['review_path']))==r['review_sha256'] and h(folder/'inspection/geometry.json')==r['geometry_sha256']
        assert h(folder/'inspection/intercepted-loop/contacts.json')==r['contact_sha256']
        g=json.loads((folder/'inspection/geometry.json').read_bytes()); expected=read_bound(Path(case['boundary_path']),case['boundary_sha256'])
        assert [(x['mesh_sha256'],x['vertex_count']) for x in g['rows']]==[(x['actors'][case['actor']]['mesh_sha256'],x['actors'][case['actor']]['vertex_count']) for x in expected if x['camera_index']==0]
        rows[case['id']]=r; print(case['id'],r,flush=True)
    publish(RESULT,dict(bindings=b,cases=rows,decision='await_independent_body_paths_review'))


if __name__=='__main__': main()
