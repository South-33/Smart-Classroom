"""Qualify one matched curved retreat/return source before any model fitting."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random

import cv2

from pipeline.passage.experiment.joint_diverse_curriculum import plan as curriculum
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import (
    P, OUT as DIVERSE_OUT, publish, read_bound, source_digest, validate_physical, verify_plan,
)
from pipeline.passage.training.actor_masks import validate_visible_actor_masks
from pipeline.passage.training.classroom_scene import reference_classroom
from pipeline.passage.training.crowd_motion import walkable_floor
from pipeline.passage.training.matched_curriculum_preflight import layout_digest, physical_events
from pipeline.passage.training.rendered_observation import discover_blender, _run_blender
from pipeline.passage.training.source_binding import sha256_file

OUT = Path(__file__).parent / 'output'
PLAN = OUT / 'plan.json'
FREEZE = P / 'benchmark/receipts/curved-return-qualification-v1-freeze-20261125.json'
RESULT = OUT / 'v1.json'
DRAFT_RECEIPT = P / 'benchmark/receipts/joint-return-training-draft-preflight-20261125.json'
GROUP = 'train-05-return'
RADIUS = .15
WALL_MARGIN = .01
ARMS = {'retreat': -.10, 'return-25cm': .25, 'return-45cm': .45}


def curved_path(*, center_x, side, sign, home, begin, end, peak):
    """Common straight endpoints, arc-length-timed semicircle, no heading flip."""
    xa, xb = center_x - side * RADIUS, center_x + side * RADIUS
    start_y = -sign * .5
    travel = abs(home - start_y) / 1.1 * 1000
    straight = peak - RADIUS + .5
    length = 2 * straight + math.pi * RADIUS
    def time(distance):
        return begin + (end - begin) * distance / length
    points = [(0., xa, home), (begin-travel, xa, home), (begin, xa, start_y),
              (time(straight), xa, sign*(peak-RADIUS))]
    for j in range(1, 33):
        angle = math.pi*j/32
        points.append((time(straight+RADIUS*angle), center_x-side*RADIUS*math.cos(angle),
                       sign*(peak-RADIUS+RADIUS*math.sin(angle))))
    points.extend([(end, xb, start_y), (end+travel, xb, home), (curriculum.DURATION, xb, home)])
    if any(b[0] <= a[0] for a, b in zip(points, points[1:])):
        raise ValueError('invalid path clock')
    return points


def heading_step(samples):
    angles = [math.atan2(s['heading_xy'][1], s['heading_xy'][0]) for s in samples]
    return max(abs(math.degrees(math.atan2(math.sin(b-a), math.cos(b-a))))
               for a, b in zip(angles, angles[1:]))


def prepare():
    if PLAN.exists():
        raise FileExistsError(PLAN)
    receipt, source_plan = verify_plan()
    draft_receipt = json.loads(DRAFT_RECEIPT.read_bytes())
    if draft_receipt['source_plan_sha256'] != receipt['plan_sha256']:
        raise ValueError('draft and source plan differ')
    draft = read_bound(DIVERSE_OUT/'return-draft-v1/plan.json', draft_receipt['draft_plan_sha256'])
    row = next(r for r in draft['rows'] if r['group']==GROUP and r['arm']=='retreat')
    original = read_bound(Path(row['spec_path']), row['spec_sha256'])
    source = next(r for r in source_plan['rows'] if r['group']=='train-05' and r['arm']=='retreat')
    if source['spec_sha256'] != row['original_spec_sha256'] or source['split'] != 'train':
        raise ValueError('unexpected original source membership')
    # Reproduce the original frozen generator, and check exact fixed actors and optics.
    i = 5
    seed = curriculum.SEED+i
    rng = random.Random(seed)
    direction = row['direction']
    sign = 1 if direction=='entry' else -1
    camera = curriculum.camera_settings(rng, i, 'train')
    gap = (0.,125.,450.,900.,-450.,-900.,1500.,-1500.)[(i//4+i%4)%8]
    middle = rng.uniform(4600,6400)
    t1 = middle-gap/2
    x1,x2 = rng.uniform(1.96,2.10),rng.uniform(2.62,2.77)
    if rng.randrange(2):
        x1,x2 = x2,x1
    h1,h2 = rng.uniform(1.35,1.88),rng.uniform(1.35,1.88)
    speed1 = rng.uniform(.9,1.5)
    rng.uniform(.9,1.5)
    first = curriculum.target('first',x1,h1,t1,speed1,direction)
    background = curriculum.nuisance(rng,i%5)
    scene,_ = reference_classroom()
    floor = walkable_floor(scene)
    door = scene.doorway_min_x,scene.doorway_max_x
    pad = curriculum.RADIUS+RADIUS+WALL_MARGIN+.000001
    cx = max(door[0]+pad,min(door[1]-pad,x2))
    side = 1 if x2>=x1 else -1
    begin,end = row['excursion_window_ms']
    home = -1.27 if sign==1 else 2.4
    planned = []
    for arm,peak in ARMS.items():
        points = curved_path(center_x=cx,side=side,sign=sign,home=home,begin=begin,end=end,peak=peak)
        actors = (first,curriculum.actor('second',h2,points),*background)
        clearance = curriculum.clearance(actors,floor)
        if clearance['min_wall_m'] < curriculum.RADIUS+WALL_MARGIN-1e-8:
            raise ValueError('insufficient positive wall margin')
        speed = max(math.hypot(b[1]-a[1],b[2]-a[2])*1000/(b[0]-a[0]) for a,b in zip(points,points[1:]))
        spec = curriculum.spec(GROUP,arm,actors,seed,camera)
        spec['output_dir'] = str((P/'training/output/rendered-observation/curved-return-qualification-v1'/GROUP/arm).resolve())
        spec['renderer'] = {'purpose':'curved_return_qualification_v1_training_only'}
        if (layout_digest(spec)!=row['layout_sha256'] or
                [a for a in spec['actors'] if a['actor_id']!='second']!=[a for a in original['actors'] if a['actor_id']!='second']):
            raise ValueError('fixed actors or optics differ')
        events = physical_events(spec,door)
        target = [e for e in events if e['actor_id']=='second']
        expected = [] if arm=='retreat' else [direction,'exit' if direction=='entry' else 'entry']
        if ([e['direction'] for e in target]!=expected or
                [e for e in events if e['actor_id']!='second']!=[e for e in row['events'] if e['actor_id']!='second']):
            raise ValueError('physical event contract differs')
        step = heading_step(spec['actors'][1]['trajectory']['samples'])
        gap_ms = target[1]['timestamp_ms']-target[0]['timestamp_ms'] if target else None
        if speed>1.5 or step>45 or (gap_ms is not None and not 0<gap_ms<1500):
            raise ValueError('physical turn qualification failed')
        planned.append((arm,spec,dict(group=GROUP,arm=arm,split='train',events=events,
                                      clearance=clearance,max_speed_m_s=speed,max_heading_step_deg=step,
                                      return_gap_ms=gap_ms)))
    # Common roots, heading and distance history before the excursion; fixed roots
    # and heading afterward. Phase may differ because actual path lengths differ.
    reference = planned[0][1]['actors'][1]['trajectory']['samples']
    for _,spec,_ in planned[1:]:
        for a,b in zip(reference,spec['actors'][1]['trajectory']['samples'],strict=True):
            if a['timestamp_ms']<begin and a!=b:
                raise ValueError('pre-excursion history differs')
            if a['timestamp_ms']>end and {k:v for k,v in a.items() if k!='path_distance_m'}!={k:v for k,v in b.items() if k!='path_distance_m'}:
                raise ValueError('post-excursion physical history differs')
    OUT.mkdir(parents=True,exist_ok=True)
    rows = []
    for arm,spec,row in planned:
        path = OUT/GROUP/arm/'render-spec.json'
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes((json.dumps(spec,sort_keys=True,indent=2)+'\n').encode())
        rows.append(dict(**row,spec_path=path.as_posix(),spec_sha256=sha256_file(path)))
    publish(PLAN,dict(group=GROUP,split='train',source_plan_sha256=receipt['plan_sha256'],
                      draft_plan_sha256=draft_receipt['draft_plan_sha256'],excursion_window_ms=[begin,end],rows=rows))
    print(json.dumps(rows,indent=2))


def render_one(row, blender):
    spec_path = Path(row['spec_path'])
    spec = read_bound(spec_path,row['spec_sha256'])
    folder = Path(spec['output_dir'])
    manifest_path = folder/'render-manifest.json'
    if not manifest_path.exists():
        _run_blender(blender,spec_path)
    manifest = json.loads(manifest_path.read_bytes())
    truth = validate_physical(row,spec,manifest)
    masks = validate_visible_actor_masks(folder,manifest)
    boxes = masks.pop('visible_boxes')
    actor_index = [a['actor_id'] for a in manifest['actors']].index('second')
    visible = {(b['role'],b['source_frame']) for b in boxes if b['actor_index']==actor_index}
    roles = ['B' if ('inside',i) in visible and ('outside',i) in visible else
             'I' if ('inside',i) in visible else 'O' if ('outside',i) in visible else '-'
             for i in range(manifest['source_frames'])]
    # Supply the actual synchronized pixels, without truth overlays, for gait review.
    video = spec_path.parent/'review.mp4'
    images = {(r['role'],r['source_frame']):folder/r['path'] for r in manifest['images']}
    writer = cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),4.,(640,240))
    if not writer.isOpened():
        raise RuntimeError('cannot create qualification video')
    try:
        for i in range(manifest['source_frames']):
            left = cv2.imread(str(images['outside',i]))
            right = cv2.imread(str(images['inside',i]))
            if left is None or right is None:
                raise ValueError('missing review pixels')
            writer.write(cv2.hconcat([left,right]))
    finally:
        writer.release()
    return dict(group=row['group'],arm=row['arm'],source_sha256=source_digest(folder,manifest),
                physical=truth,mask_integrity=masks,second_visible_roles=''.join(roles),
                review_path=video.as_posix(),review_sha256=sha256_file(video),render_seconds=manifest['total_seconds'])


def render():
    if RESULT.exists():
        raise FileExistsError(RESULT)
    freeze = json.loads(FREEZE.read_bytes())
    if sha256_file(Path(__file__))!=freeze['bindings']['helper_sha256']:
        raise ValueError('helper drift')
    for name,digest in freeze['bindings']['files'].items():
        if sha256_file(Path(name))!=digest:
            raise ValueError(f'input drift: {name}')
    plan = read_bound(PLAN,freeze['bindings']['plan_sha256'])
    if plan['group']!=GROUP or plan['split']!='train' or {r['arm'] for r in plan['rows']}!=ARMS.keys():
        raise ValueError('unexpected training source')
    blender = discover_blender()
    rows = []
    for row in plan['rows']:
        print(f"render {row['arm']}",flush=True)
        rows.append(render_one(row,blender))
        print(json.dumps(rows[-1]),flush=True)
    publish(RESULT,dict(bindings=freeze['bindings'],rows=rows,decision='await_visual_turn_qualification'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true')
    args = parser.parse_args()
    prepare() if args.prepare else render()
