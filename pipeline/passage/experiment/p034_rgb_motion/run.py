"""Offline P034 raw-RGB motion-information probe; never emits crossings.

Use the existing two-camera Blender renderer on independently constructed
true-entry/no-crossing physical worlds with identical P065 observations. A
simple, anonymous image-flow descriptor is measured in each camera without
person detection or cross-camera identity. A difference is only information
availability, not a fitted classifier, accurate model, or deployment gate.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.training.observation_aliases import (
    NEGATIVE, POSITIVE, PROJECTION_PHYSICAL_VARIANTS, observation_digest, paired_worlds,
    varied_projection_worlds,
)
from pipeline.passage.training.failure_reconstruction import generate_family, load_family_specs
from pipeline.passage.training.rendered_observation import (
    _run_blender,
    build_owned_world_render_spec,
    discover_blender,
    rendered_frame_set_sha256,
    slice_owned_world_render_spec,
)
from pipeline.passage.training.scene_crossing import _example_for_item


ROOT = Path('pipeline/passage')
OUTPUT_ROOT = ROOT / 'experiment/p034_rgb_motion/output'


def image_motion_descriptor(frames: list[np.ndarray]) -> dict[str, object]:
    """Tile-wise dense grayscale optical-flow magnitude, no learned weights.

    Full image and 3x3 tiles are analyzed. Global/near-door motion remains
    available for downstream checks; no frame threshold is used to decide if
    an entry/exit happened. This is deliberately invariant to actor IDs.
    """
    if len(frames) < 2:
        raise ValueError('at least two frames are required')
    gray = [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in frames]
    if len({frame.shape for frame in gray}) != 1:
        raise ValueError('frame shapes must agree')
    height, width = gray[0].shape
    if min(height, width) < 60:
        raise ValueError('frames too small for 3x3 motion map')
    tile_rows: list[list[float]] = []
    for prev, curr in zip(gray, gray[1:]):
        # Fixed thumbnail coordinates make source resolutions comparable.
        previous = cv2.resize(prev, (160, 90), interpolation=cv2.INTER_AREA)
        current = cv2.resize(curr, (160, 90), interpolation=cv2.INTER_AREA)
        flow = cv2.calcOpticalFlowFarneback(
            previous, current, None, pyr_scale=0.5, levels=2,
            winsize=13, iterations=2, poly_n=5, poly_sigma=1.2, flags=0,
        )
        magnitude = cv2.magnitude(flow[:, :, 0], flow[:, :, 1])
        tiles = []
        for row in range(3):
            for col in range(3):
                patch = magnitude[
                    row * magnitude.shape[0] // 3:(row + 1) * magnitude.shape[0] // 3,
                    col * magnitude.shape[1] // 3:(col + 1) * magnitude.shape[1] // 3,
                ]
                tiles.append(round(float(patch.mean()), 6))
        tile_rows.append(tiles)
    return {
        'flow_tile_mean_per_interval': tile_rows,
        'mean_flow_tile_energy': [
            round(float(np.mean([row[index] for row in tile_rows])), 6)
            for index in range(9)
        ],
    }


def _render_arm(*, arm: str, item, output_root: Path, fps: float,
                width: int, height: int, start_ms: float, end_ms: float,
                blender: Path, animation_phase_seed: int) -> dict[str, object]:
    output_dir = output_root / arm
    output_dir.mkdir(parents=True, exist_ok=False)
    full = build_owned_world_render_spec(
        output_dir=output_dir, actors=item.world.actors,
        fps=fps, width=width, height=height, clip='Walk_Loop',
        animation_phase_seed=animation_phase_seed, post_world_tail_ms=0.0,
    )
    spec = slice_owned_world_render_spec(
        full, output_dir=output_dir, world_start_ms=start_ms,
        world_end_ms=end_ms,
    )
    spec_path = output_dir / 'render-spec.json'
    spec_path.write_text(json.dumps(spec, indent=2) + '\n', encoding='utf-8')
    metrics = _run_blender(blender, spec_path)
    manifest_path = output_dir / 'render-manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    by_role: dict[str, object] = {}
    for role in ('inside', 'outside'):
        rows = sorted((row for row in manifest['images'] if row['role'] == role),
                      key=lambda row: int(row['source_frame']))
        frames = [cv2.imread(str(output_dir / row['path']), cv2.IMREAD_COLOR) for row in rows]
        if any(frame is None for frame in frames):
            raise RuntimeError('Blender produced unreadable frames')
        by_role[role] = image_motion_descriptor(frames)
    return {
        'render_spec_sha256': sha256(spec_path.read_bytes()).hexdigest(),
        'render_pixel_sha256': rendered_frame_set_sha256(output_dir, manifest),
        'render_seconds': metrics['wall_seconds'],
        'image_rows': len(manifest['images']),
        'roles': by_role,
    }


def _confounded_worlds(seed: int, *, inside_scenario: str = 'inside_passby'):
    if inside_scenario not in ('inside_passby', 'inside_camera_sweep_retreat_left'):
        raise ValueError('unsupported physical preservation control')
    positive, negative = load_family_specs((POSITIVE, NEGATIVE))
    negative = deepcopy(negative)
    negative['case_id'] = positive['case_id']
    mover = {
        'scenario': inside_scenario,
        'x': 2.20 if inside_scenario == 'inside_passby' else 2.83,
        'height_m': 1.72,
        'start_ms': 100.0, 'speed_m_s': 1.20, 'motion_style': 'normal',
    }
    for spec in (positive, negative):
        spec['synthetic_family']['generator']['actors'].append(deepcopy(mover))
    split = f'p034-rgb-independent-inside-mover-{seed}'
    return (
        next(generate_family(positive, count=1, split=split, base_seed=seed)),
        next(generate_family(negative, count=1, split=split, base_seed=seed)),
    )


def run(*, seed: int, output_root: Path,
        physical_variant_index: int | None = None,
        confound_inside_passby: bool = False,
        confound_inside_sweep: bool = False,
        animation_phase_seed: int | None = None) -> dict[str, object]:
    if confound_inside_passby or confound_inside_sweep:
        if physical_variant_index is not None:
            raise ValueError('inside control requires nominal physical pair')
        if confound_inside_passby and confound_inside_sweep:
            raise ValueError('choose one unrelated inside motion control')
        positive, negative = _confounded_worlds(
            seed, inside_scenario=('inside_camera_sweep_retreat_left'
                                   if confound_inside_sweep else 'inside_passby'),
        )
    elif physical_variant_index is None:
        positive, negative = next(paired_worlds(seed=seed, count=1))
    else:
        if not 0 <= physical_variant_index < len(PROJECTION_PHYSICAL_VARIANTS):
            raise ValueError('physical variant index outside fixed synthetic set')
        positive, negative = list(varied_projection_worlds(
            seed=seed, count=physical_variant_index + 1,
        ))[-1]
    p = _example_for_item(positive)
    n = _example_for_item(negative)
    alias = observation_digest(p) == observation_digest(n)
    if not (confound_inside_passby or confound_inside_sweep) and not alias:
        raise AssertionError('physical pair is not P065-input equivalent')
    if len(p.truth_events) != 1 or p.truth_events[0].direction != 'entry' or n.truth_events:
        raise AssertionError('P034 physical labels not respected')
    blender = discover_blender()
    common = {
        'output_root': output_root, 'fps': 15.0,
        'width': 640, 'height': 360, 'start_ms': 800.0,
        'end_ms': 1666.667, 'blender': blender,
        'animation_phase_seed': seed if animation_phase_seed is None else animation_phase_seed,
    }
    result = {
        'kind': 'p034_rendered_rgb_anonymous_motion_information_probe',
        'source': 'independent_synthetic_true_entry_and_no_crossing_pair',
        'seed': seed, 'p065_observations_identical': alias,
        'animation_phase_seed': common['animation_phase_seed'],
        'added_ordinary_inside_passby_to_both_arms': confound_inside_passby,
        'added_inside_edge_sweep_to_both_arms': confound_inside_sweep,
        'physical_variant_index': physical_variant_index,
        'physical_x_height_speed': (
            PROJECTION_PHYSICAL_VARIANTS[physical_variant_index]
            if physical_variant_index is not None else None
        ),
        'physical_truths': {'entry': 1, 'no_crossing': 0},
        'camera_and_pixels': 'matched existing Blender camera scene 640x360 15fps; 3x3 grayscale Farneback flow',
        'time_window_ms': [common['start_ms'], common['end_ms']],
        'arms': {
            'entry': _render_arm(arm='entry', item=positive, **common),
            'no_crossing': _render_arm(arm='no_crossing', item=negative, **common),
        },
        'production_action': 'none_P065_retained',
    }
    for role in ('inside', 'outside'):
        a = result['arms']['entry']['roles'][role]['mean_flow_tile_energy']
        b = result['arms']['no_crossing']['roles'][role]['mean_flow_tile_energy']
        result.setdefault('flow_disagreement_by_role', {})[role] = {
            'max_tile_energy_abs_difference': round(max(abs(x - y) for x, y in zip(a, b)), 6),
            'l1_tile_energy_difference': round(sum(abs(x - y) for x, y in zip(a, b)), 6),
        }
    path = output_root / 'result.json'
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=2026110937)
    parser.add_argument('--physical-variant-index', type=int,
                        help='Choose one of the eight predefined alternate physical crossing paths')
    parser.add_argument('--confound-inside-passby', action='store_true',
                        help='Add identical physical same-side movement to both arms; test a naive flow veto')
    parser.add_argument('--confound-inside-sweep', action='store_true',
                        help='Add matched near-jamb inside-only sweep, a strict real-entry preservation control')
    parser.add_argument('--animation-phase-seed', type=int,
                        help='Override seeded gait phase, e.g. reproduce earlier fixed-phase development runs')
    parser.add_argument('--output-root', type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()
    if args.output_root.exists():
        parser.error('Refuse to overwrite an existing paired RGB probe')
    result = run(seed=args.seed, output_root=args.output_root,
                 physical_variant_index=args.physical_variant_index,
                 confound_inside_passby=args.confound_inside_passby,
                 confound_inside_sweep=args.confound_inside_sweep,
                 animation_phase_seed=args.animation_phase_seed)
    print(json.dumps({
        'result': str(args.output_root / 'result.json'),
        'flow_disagreement_by_role': result['flow_disagreement_by_role'],
    }), flush=True)


if __name__ == '__main__':
    main()
