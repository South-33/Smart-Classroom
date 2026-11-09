"""Compare frozen RGB person-detector variants with production TrackTrack/P065.

All test pairs are historical *synthetic* renders with immutable physical-actor
truth and verified RGB source hashes. The alternative pose-task detector is
exercised only through an isolated person-track factory; production's shared
detector/pose and PAD services are never altered.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from pipeline.passage.scene_crossing import SceneCrossingRuntime
from pipeline.passage.training import rendered_observation as ro
from pipeline.passage.training.runtime_replay import replay_runtime_tape
from pipeline.tracking.tracker import BatchedPersonTracker


REPO = Path(__file__).resolve().parents[4]
OUTPUT = Path(__file__).with_name('output')
RENDERS = REPO / 'pipeline/passage/training/output/rendered-observation'
RECEIPTS = REPO / 'pipeline/passage/benchmark/receipts'
PAIRS = {
    'crowded': (
        'rendered-crowded-close-edge-fidelity-v3-20261104.json',
        'rendered-crowded-close-edge-fidelity-v3-scientific-2026119251-',
    ),
    'body_clear': (
        'rendered-body-clear-tangential-requalification-v1-20261104.json',
        'rendered-body-clear-tangential-requalification-v1-scientific-',
    ),
}
MATCH_TOLERANCE_MS = 250.0
UNION_DUPLICATE_WINDOW_MS = 250.0
# Cross-model detections overlap more loosely than same-model NMS boxes.
# Chosen before fused-tracker replay, not tuned to its event outcomes.
FUSION_DUPLICATE_IOU = 0.65


def _person_rows(boxes) -> np.ndarray:
    cpu_boxes = boxes.cpu().numpy() if not isinstance(boxes, np.ndarray) else boxes
    data = cpu_boxes if isinstance(cpu_boxes, np.ndarray) else cpu_boxes.data
    return np.asarray(data, dtype=np.float32).reshape(-1, 6)


def merge_person_proposals(original: np.ndarray, alternative: np.ndarray,
                           *, duplicate_iou: float = FUSION_DUPLICATE_IOU,
                           prefer_pose: bool = False) -> np.ndarray:
    """Combine camera-local proposals, with declared same-actor box priority.

    This operates within one camera frame, before TrackTrack. It does not
    combine camera identities, motion tracks or settled Passage events.
    """
    combined = [row.copy() for row in original]
    for row in sorted(alternative, key=lambda value: -float(value[4])):
        overlaps = []
        for known in combined:
            left_top = np.maximum(row[:2], known[:2])
            right_bottom = np.minimum(row[2:4], known[2:4])
            intersection = float(np.prod(np.maximum(right_bottom - left_top, 0)))
            a_area = float(np.prod(np.maximum(row[2:4] - row[:2], 0)))
            b_area = float(np.prod(np.maximum(known[2:4] - known[:2], 0)))
            overlaps.append(intersection / max(a_area + b_area - intersection, 1e-9))
        if overlaps and max(overlaps) >= duplicate_iou:
            if prefer_pose:
                combined[int(np.argmax(overlaps))] = row.copy()
        else:
            combined.append(row.copy())
    return np.asarray(combined, dtype=np.float32).reshape(-1, 6)


def _fused_tracker(config, *, frame_rates, pose_weights: Path,
                   prefer_pose: bool = False):
    """Isolated offline second-detector probe using the production tracker."""
    from ultralytics import YOLO
    from ultralytics.engine.results import Boxes
    from pipeline.runtime.backends import create_person_tracker

    stack = create_person_tracker(config, frame_rates=frame_rates)
    # Production attaches a PoseEnricher; the detector belongs to its base.
    tracker = stack.base
    original_predict = tracker.predict_prepared_frames
    pose_model = YOLO(str(pose_weights), task='pose')

    def fused_predict(prepared_frames):
        originals = original_predict(prepared_frames)
        alternatives = pose_model.predict(
            prepared_frames,
            conf=tracker.tracking_confidence, classes=[0], max_det=50,
            imgsz=prepared_frames[0].shape[:2], verbose=False,
        )
        combined = []
        for frame, original, alternative in zip(
                prepared_frames, originals, alternatives, strict=True):
            merged = merge_person_proposals(
                _person_rows(original.boxes), _person_rows(alternative.boxes),
                prefer_pose=prefer_pose,
            )
            combined.append(SimpleNamespace(
                boxes=Boxes(merged, orig_shape=frame.shape[:2]),
                keypoints=None,
                names=original.names,
                auxiliary_rows=getattr(original, 'auxiliary_rows', np.empty((0, 6))),
                speed=getattr(original, 'speed', {}),
            ))
        return combined

    tracker.predict_prepared_frames = fused_predict
    return stack


def merge_detector_events(original: list[dict], pose: list[dict],
                          *, window_ms: float = UNION_DUPLICATE_WINDOW_MS) -> list[dict]:
    """Keep every P065 event; add only time-distinct pose-only events.

    This is an *offline synthetic-only* counterfactual, not a streaming
    implementation or any form of cross-camera identity matching. Separate
    physical people may cross inside the duplicate window; the method has
    to preserve such controls before it is a credible model candidate.
    """
    accepted = [dict(event) for event in original]
    for event in sorted(pose, key=lambda item: float(item['timestamp_ms'])):
        if any(
            earlier['direction'] == event['direction']
            and abs(float(earlier['timestamp_ms']) - float(event['timestamp_ms'])) <= window_ms
            for earlier in accepted
        ):
            continue
        accepted.append(dict(event))
    return sorted(accepted, key=lambda event: float(event['timestamp_ms']))


def credit_events(events: list[dict], physical_truth: list[dict],
                  *, tolerance_ms: float = MATCH_TOLERANCE_MS) -> dict:
    """Count actor-distinct truths only when event times separate enough.

    This is temporal actor credit on *synthetic* truth, not appearance matching
    or a cross-camera identity rule. Prefer fewer unsupported TPs to an
    ambiguous apparent recovery.
    """
    remaining = set(range(len(events)))
    matched = []
    for truth in sorted(physical_truth, key=lambda row: row['timestamp_ms']):
        candidates = sorted(
            (abs(float(events[i]['timestamp_ms']) - float(truth['timestamp_ms'])), i)
            for i in remaining if events[i]['direction'] == truth['direction']
        )
        if candidates and candidates[0][0] <= tolerance_ms:
            dt, i = candidates[0]
            remaining.remove(i)
            matched.append({
                'physical_actor': truth['actor_id'],
                'emitted_ms': float(events[i]['timestamp_ms']),
                'error_ms': round(dt, 3),
            })
    return {
        'tp': len(matched), 'fp': len(remaining),
        'fn': len(physical_truth) - len(matched),
        'matched_actors': matched,
        'missed_actors': [item['actor_id'] for item in physical_truth
                          if item['actor_id'] not in {m['physical_actor'] for m in matched}],
        'unmatched_events': [events[i] for i in sorted(remaining)],
    }


def _pose_tracker(config, *, frame_rates, pose_weights: Path):
    return BatchedPersonTracker(
        model_name=str(pose_weights),
        tracker_name=config.model.tracker,
        confidence=config.model.person_confidence,
        task='pose',
        detector_max_side=config.model.detector_max_side,
        detector_iou=config.model.detector_iou,
        stream_count=len(frame_rates),
        frame_rates=frame_rates,
    )


def _preflight_case(case: str) -> tuple[dict, dict]:
    receipt_name, prefix = PAIRS[case]
    receipt_path = RECEIPTS / receipt_name
    receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
    if not receipt['physical']['checks'].get('positive_truth_count'):
        raise AssertionError('positive physical-truth qualification missing')
    cases = {}
    for arm in ('positive', 'control'):
        folder = RENDERS / (prefix + arm)
        manifest_path = folder / 'render-manifest.json'
        manifest_bytes = manifest_path.read_bytes()
        if sha256(manifest_bytes).hexdigest() != receipt[arm]['manifest_sha256']:
            raise AssertionError(f'{case}/{arm} source manifest changed')
        manifest = json.loads(manifest_bytes)
        if ro.rendered_frame_set_sha256(folder, manifest) != receipt[arm]['frame_set_sha256']:
            raise AssertionError(f'{case}/{arm} source RGB pixels changed')
        cases[arm] = {
            'folder': folder,
            'manifest': manifest,
            'manifest_sha256': sha256(manifest_bytes).hexdigest(),
            'pixels_sha256': receipt[arm]['frame_set_sha256'],
            'truth': receipt['physical'][arm + '_truth'],
        }
    if not receipt['gate']['checks'].get('prebranch_pixels_exact'):
        raise AssertionError(f'{case} positive/control prebranch pixels differ')
    return receipt, cases


def _replay_one(production, passage: Path, pose: Path, *, case: str,
                arm: str, variant: str, weights: Path, sources: dict) -> dict:
    if variant == 'full_frame_pose_as_person_detector':
        factory = lambda config, *, frame_rates: _pose_tracker(
            config, frame_rates=frame_rates, pose_weights=pose,
        )
    elif variant == 'fused_before_tracktrack':
        factory = lambda config, *, frame_rates: _fused_tracker(
            config, frame_rates=frame_rates, pose_weights=pose,
        )
    elif variant == 'pose_priority_before_tracktrack':
        factory = lambda config, *, frame_rates: _fused_tracker(
            config, frame_rates=frame_rates, pose_weights=pose,
            prefer_pose=True,
        )
    else:
        factory = ro.create_person_tracker
    # Production tracker factory selection is only temporarily overridden
    # inside this separate offline Python process.
    with patch.object(ro, 'create_person_tracker', factory):
        tape, perception = ro._production_tape(
            output_dir=sources['folder'],
            manifest=sources['manifest'], production=production,
        )
    runtime = SceneCrossingRuntime(
        checkpoint_path=passage, run_id=f'probe-{case}-{variant}-{arm}',
    )
    snapshot = replay_runtime_tape(runtime, tape)
    events = [
        {'direction': str(event['direction']),
         'timestamp_ms': float(event['timestamp_ms'])}
        for event in (snapshot.get('events') or ())
    ]
    credited = credit_events(events, sources['truth'])
    row = {
        'synthetic_case': case,
        'physical_arm': arm,
        'model': variant,
        'model_sha256': sha256(weights.read_bytes()).hexdigest(),
        'source_rgb_sha256': sources['pixels_sha256'],
        'source_manifest_sha256': sources['manifest_sha256'],
        'actor_truth': sources['truth'],
        'events': events, 'actor_credit': credited,
        'observation_rows': perception['observation_count'],
        'inside_source_track_rows': sum(
            record['camera_role'] == 'inside'
            and 22 <= int(record['frame_index']) <= 41
            for record in tape.observations
        ),
        'perception_seconds': round(perception['seconds'], 3),
    }
    print(json.dumps({
        'case': case, 'arm': arm, 'variant': variant,
        'credit': credited, 'events': events,
    }), flush=True)
    del tape, runtime, perception
    torch.cuda.empty_cache()
    return row


def run(cases: tuple[str, ...], *, fused_only: bool = False,
        pose_priority: bool = False) -> dict:
    production, detector, pose, passage, tracker = ro._model_paths()
    results = []
    fusion_variant = ('pose_priority_before_tracktrack' if pose_priority
                      else 'fused_before_tracktrack')
    variants = (((fusion_variant, detector),) if fused_only else (
        ('p065_original_detector', detector),
        ('full_frame_pose_as_person_detector', pose),
    ))
    for case in cases:
        _, arms = _preflight_case(case)
        for variant, weights in variants:
            for arm, sources in arms.items():
                results.append(_replay_one(
                    production, passage, pose, case=case, arm=arm,
                    variant=variant, weights=weights, sources=sources,
                ))
    return {
        'kind': ('synthetic_frozen_RGB_pretracking_detector_fusion'
                 if fused_only else 'synthetic_frozen_camera_RGB_production_tracktrack_P065_model_swap'),
        'actor_credit_tolerance_ms': MATCH_TOLERANCE_MS,
        'fusion_duplicate_iou': FUSION_DUPLICATE_IOU if fused_only else None,
        'fusion_priority': ('pose' if pose_priority else 'original') if fused_only else None,
        'pose_model_sha256': sha256(pose.read_bytes()).hexdigest() if fused_only else None,
        'scope': 'offline_original_cameras_unchanged_Jetson_and_production_untouched',
        'caveat': ('Second detector fused only into the original camera-local tracker; no Jetson throughput proof or independent school accuracy.'
                   if fused_only else 'Pose-task person tracker is offline-only and does not emit production auxiliary TV/laptop/phone detector classes. Counts are selected synthetic actor-matched diagnostics, not real-school accuracy.'),
        'results': results,
    }


def run_frozen_scenes(freeze_path: Path, *, fused_only: bool = False,
                      pose_priority: bool = False, original_only: bool = False) -> dict:
    source_bytes = freeze_path.read_bytes()
    freeze = json.loads(source_bytes)
    if freeze.get('kind') != 'synthetic_unseen_scene_probe_predeclared':
        raise ValueError('source is not a predeclared synthetic scene freeze')
    production, detector, pose, passage, tracker = ro._model_paths()
    rows = []
    fusion_variant = ('pose_priority_before_tracktrack' if pose_priority
                      else 'fused_before_tracktrack')
    variants = (
        ((fusion_variant, detector),) if fused_only else
        (('p065_original_detector', detector),) if original_only else
        (('p065_original_detector', detector),
         ('full_frame_pose_as_person_detector', pose))
    )
    from pipeline.passage.training.rendered_observation import physical_crossing

    for scene in freeze['scenes']:
        name = scene['name']
        folder = RENDERS / name
        manifest_path = folder / 'render-manifest.json'
        manifest_bytes = manifest_path.read_bytes()
        if sha256(manifest_bytes).hexdigest() != scene['manifest_sha256']:
            raise AssertionError(f'{name} source manifest hash mismatch')
        manifest = json.loads(manifest_bytes)
        if ro.rendered_frame_set_sha256(folder, manifest) != scene['rgb_pixel_sha256']:
            raise AssertionError(f'{name} decoded RGB pixel hash mismatch')
        try:
            event = physical_crossing(manifest, scene['expected_direction'])
        except RuntimeError as exc:
            if scene['physical_truths'] != 0 or 'did not cross' not in str(exc):
                raise
            event = None
        if bool(event) != bool(scene['physical_truths']):
            raise AssertionError(f'{name} physical truth changed')
        truth = [] if event is None else [{
            'actor_id': 'single-physical-actor',
            'direction': event['direction'],
            'timestamp_ms': float(event['timestamp_ms']),
        }]
        if event is not None and abs(event['timestamp_ms'] - scene['crossing_ms']) > 1e-5:
            raise AssertionError(f'{name} crossing timing changed')
        sources = {
            'folder': folder,
            'manifest': manifest,
            'manifest_sha256': scene['manifest_sha256'],
            'pixels_sha256': scene['rgb_pixel_sha256'],
            'truth': truth,
        }
        for variant, weights in variants:
            rows.append(_replay_one(
                production, passage, pose, case=name, arm='single',
                variant=variant, weights=weights, sources=sources,
            ))

    if fused_only or original_only:
        return {
            'kind': ('frozen_synthetic_scene_camera_local_pretracking_detector_fusion'
                     if fused_only else 'frozen_synthetic_scene_original_P065_replay'),
            'source_freeze_sha256': sha256(source_bytes).hexdigest(),
            'fusion_duplicate_iou': FUSION_DUPLICATE_IOU if fused_only else None,
            'fusion_priority': ('pose' if pose_priority else 'original') if fused_only else None,
            'pose_model_sha256': sha256(pose.read_bytes()).hexdigest() if fused_only else None,
            'rows': rows,
            'production_action': 'none_P065_retained',
            'caveat': 'Previously consumed synthetic scenes, not independent school accuracy or Jetson throughput.',
        }

    union_results = []
    for scene in freeze['scenes']:
        name = scene['name']
        original = next(item for item in rows if item['synthetic_case'] == name
                        and item['model'] == 'p065_original_detector')
        pose = next(item for item in rows if item['synthetic_case'] == name
                    and item['model'] == 'full_frame_pose_as_person_detector')
        combined = merge_detector_events(original['events'], pose['events'])
        credit = credit_events(combined, original['actor_truth'])
        union_results.append({
            'scene': name,
            'truth_count': len(original['actor_truth']),
            'original_credit': original['actor_credit'],
            'pose_credit': pose['actor_credit'],
            'merged_events': combined,
            'merged_credit': credit,
            'added_pose_events': len(combined) - len(original['events']),
        })
        print(json.dumps({'union_scene': name,
                          'baseline': original['actor_credit'],
                          'merged': credit}), flush=True)
    return {
        'kind': 'frozen_independent_synthetic_scene_pose_event_union_preflight',
        'source_freeze_sha256': sha256(source_bytes).hexdigest(),
        'merge_window_ms': UNION_DUPLICATE_WINDOW_MS,
        'caveat': 'Selected already-existing synthetic renders, not real or independent blind accuracy; pose-task detector lacks production auxiliary classes; two complete pipelines have not been shown to meet Jetson throughput.',
        'rows': rows,
        'union_results': union_results,
        'production_action': 'none_P065_retained',
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=sorted(PAIRS), action='append')
    parser.add_argument('--scene-freeze', type=Path,
                        help='Predeclared synthetic source RGB scenes and offline event-union gate')
    parser.add_argument('--fused-only', action='store_true',
                        help='Offline camera-local detection fusion through one production tracker')
    parser.add_argument('--pose-priority', action='store_true',
                        help='Prefer pose boxes to overlapping original boxes in fusion')
    parser.add_argument('--original-only', action='store_true',
                        help='Replay only unchanged P065 on a frozen scene set')
    parser.add_argument('--output', type=Path, default=OUTPUT / 'detector-pose-frozen-replay.json')
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'output already exists: {args.output}')
    if args.scene_freeze and args.case:
        parser.error('scene-freeze and case are mutually exclusive')
    if args.pose_priority and not args.fused_only:
        parser.error('pose-priority requires fused-only')
    if args.original_only and (args.fused_only or args.case or not args.scene_freeze):
        parser.error('original-only requires scene-freeze without fusion or case')
    result = (run_frozen_scenes(args.scene_freeze, fused_only=args.fused_only,
                                pose_priority=args.pose_priority,
                                original_only=args.original_only) if args.scene_freeze
              else run(tuple(args.case or PAIRS), fused_only=args.fused_only,
                       pose_priority=args.pose_priority))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps({
        'result': str(args.output),
        'cases': len(result.get('results', result.get('union_results', result.get('rows', ())))),
    }), flush=True)


if __name__ == '__main__':
    main()
