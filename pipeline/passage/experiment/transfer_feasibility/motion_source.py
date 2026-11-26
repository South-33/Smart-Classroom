"""Admit motion sources before opening observations or supervision.

The renderer declaration is a necessary compatibility check, not proof of
natural gait or the exact renderer revision. Bind that revision in the source
receipt. Existing source-byte verification remains mandatory on each read.
"""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

from pipeline.passage.benchmark import verified_mask_scene
from pipeline.passage.training.source_binding import sha256_file


DIRECT_ACTION = 'direct_action_sampled_bone_basis_on_world_frame'


@dataclass(frozen=True)
class SourceAdmission:
    key: tuple[str, str]
    folder: Path
    spec_sha256: str
    source_sha256: str
    manifest_sha256: str
    modes: tuple[str, ...]
    fps: float


def inspect(row):
    """Metadata-only preflight; no RGB, mask observations or actor labels read."""
    raw = Path(row['spec_path']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != row['spec_sha256']:
        raise ValueError('motion source specification digest differs')
    spec = json.loads(raw)
    folder = Path(spec['output_dir'])
    raw = (folder/'render-manifest.json').read_bytes()
    manifest = json.loads(raw)
    if manifest.get('spec_sha256') != row['spec_sha256']:
        raise ValueError('motion manifest specification differs')
    ids = [a['actor_id'] for a in spec['actors']]
    actors = manifest['actors']
    if not ids or len(set(ids)) != len(ids) or [a['actor_id'] for a in actors] != ids:
        raise ValueError('motion manifest actors differ')
    fps = float(spec['fps'])
    duration = float(spec['duration_seconds'])
    if (not math.isfinite(fps) or fps <= 0 or not math.isfinite(duration) or duration <= 0
            or manifest['fps'] != fps or manifest['duration_seconds'] != duration
            or manifest['source_frames'] != round(fps*duration)+1):
        raise ValueError('motion manifest clock differs')
    modes = tuple(sorted({a.get('animation_phase_evaluation') or 'undeclared' for a in actors}))
    return SourceAdmission(tuple(row['key']), folder, row['spec_sha256'], row['source_sha256'],
                           hashlib.sha256(raw).hexdigest(), modes, fps)


def require_motion_sources(rows):
    """Fail the whole cohort before starting feature extraction on any scene."""
    sources = [inspect(row) for row in rows]
    if not sources or len({s.key for s in sources}) != len(sources):
        raise ValueError('motion source scope empty or duplicated')
    rejected = [s for s in sources if s.modes != (DIRECT_ACTION,)]
    if rejected:
        details = '; '.join(f'{"/".join(s.key)}: {", ".join(s.modes)}' for s in rejected[:4])
        raise ValueError(f'incompatible animation mechanism in {len(rejected)}/{len(sources)} motion sources: {details}')
    return {s.key: s for s in sources}


def read(source, row, model_sha256, producer_sha256):
    """Keep admitted metadata bound to the original verified observation read."""
    if (source.modes != (DIRECT_ACTION,) or source.key != tuple(row['key'])
            or source.spec_sha256 != row['spec_sha256'] or source.source_sha256 != row['source_sha256']):
        raise ValueError('motion source admission differs')
    manifest = source.folder/'render-manifest.json'
    if sha256_file(manifest) != source.manifest_sha256:
        raise ValueError('motion source manifest changed after admission')
    data = verified_mask_scene.observations(source.folder, source.source_sha256,
                                          Path(row['observation_path']), row['observation_sha256'],
                                          model_sha256, producer_sha256)
    if sha256_file(manifest) != source.manifest_sha256:
        raise ValueError('motion source manifest changed during read')
    return data
