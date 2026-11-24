"""Test the matched one-view arrival control without fitting or event scoring."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.benchmark.mask_observations import source_rows
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import (
    P, publish, read_bound, source_digest, validate_physical,
)
from pipeline.passage.training.actor_masks import validate_visible_actor_masks
from pipeline.passage.training.rendered_observation import discover_blender, _run_blender
from pipeline.passage.training.source_binding import sha256_file

OUT = Path(__file__).parent/'output'
FREEZE = P/'benchmark/receipts/one-view-arrival-alias-v1-freeze-20261125.json'
RESULT = OUT/'v1.json'


def compare_images(a, b):
    if a is None or b is None or a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError('missing or incompatible image')
    delta = np.abs(a.astype(np.int16)-b.astype(np.int16))
    changed = delta.any(axis=2) if delta.ndim==3 else delta!=0
    return dict(changed_pixels=int(changed.sum()),pixels=int(changed.size),
                max_abs=int(delta.max()),mean_abs=float(delta.mean()))


def compare_sources(folders, manifests):
    result = {}
    for field,mode,keys in [('images',cv2.IMREAD_COLOR,('role','source_frame')),
                            ('actor_masks',cv2.IMREAD_GRAYSCALE,('role','source_frame','actor_id'))]:
        rows = [{tuple(r[k] for k in keys):r['path'] for r in m[field]} for m in manifests]
        if any(len(r)!=len(m[field]) for r,m in zip(rows,manifests,strict=True)) or rows[0].keys()!=rows[1].keys():
            raise ValueError('source frame or actor membership differs')
        result[field] = []
        for key in sorted(rows[0]):
            images = [cv2.imread(str(folder/r[key]),mode) for folder,r in zip(folders,rows,strict=True)]
            result[field].append(dict(zip(keys,key,strict=True),**compare_images(*images)))
    return result


def main():
    if RESULT.exists():
        raise FileExistsError(RESULT)
    freeze = json.loads(FREEZE.read_bytes())
    binding = freeze['bindings']
    if sha256_file(Path(__file__))!=binding['helper_sha256']:
        raise ValueError('helper drift')
    for name,digest in binding['files'].items():
        if sha256_file(Path(name))!=digest:
            raise ValueError(f'input drift: {name}')
    draft = read_bound(Path(freeze['draft_receipt_path']),binding['draft_receipt_sha256'])
    positive = read_bound(Path(draft['source_spec_path']),draft['source_spec_sha256'])
    negative = read_bound(Path(draft['negative_spec_path']),draft['negative_spec_sha256'])
    folders = [Path(s['output_dir']) for s in (positive,negative)]
    source_rows(folders[0],draft['source_sha256'])
    if not (folders[1]/'render-manifest.json').exists():
        _run_blender(discover_blender(),Path(draft['negative_spec_path']))
    manifests = [json.loads((f/'render-manifest.json').read_bytes()) for f in folders]
    physical = validate_physical(dict(spec_sha256=draft['negative_spec_sha256'],events=draft['negative_events']),negative,manifests[1])
    masks = validate_visible_actor_masks(folders[1],manifests[1])
    boxes = masks.pop('visible_boxes')
    target_index = [a['actor_id'] for a in manifests[1]['actors']].index('first')
    target_visible = [b for b in boxes if b['actor_index']==target_index]
    rows = compare_sources(folders,manifests)
    target = [r for r in rows['actor_masks'] if r['actor_id']=='first']
    def summarize(items):
        return dict(rows=len(items),changed_rows=sum(r['changed_pixels']>0 for r in items),
                    changed_pixels=sum(r['changed_pixels'] for r in items),pixels=sum(r['pixels'] for r in items),
                    max_abs=max(r['max_abs'] for r in items),
                    mean_abs=float(np.average([r['mean_abs'] for r in items],weights=[r['pixels'] for r in items])))
    summary = {'rgb':summarize(rows['images']),'all_owned_masks':summarize(rows['actor_masks']),
               'target_owned_masks':summarize(target),
               'pre_first_visible_rgb':summarize([r for r in rows['images'] if r['source_frame']<draft['source_target_first_visible_frame']]),
               'pre_first_visible_target_masks':summarize([r for r in target if r['source_frame']<draft['source_target_first_visible_frame']]),
               'negative_target_first_visible_frame':min((r['source_frame'] for r in target_visible),default=None),
               'negative_target_visible_roles':sorted({r['role'] for r in target_visible})}
    exact_masks = summary['all_owned_masks']['changed_rows']==0
    exact_rgb = summary['rgb']['changed_rows']==0
    decision = ('exact_rgb_alias' if exact_rgb and exact_masks else 'exact_owned_mask_alias_rgb_differs' if exact_masks else 'owned_masks_differ_inspect_evidence')
    publish(RESULT,dict(bindings=binding,decision=decision,summary=summary,physical=physical,
                        negative_source_sha256=source_digest(folders[1],manifests[1]),
                        negative_mask_integrity=masks,rows=rows))
    print(json.dumps(dict(decision=decision,summary=summary)),flush=True)


if __name__=='__main__':
    main()
