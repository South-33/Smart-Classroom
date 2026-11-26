"""Receipt-indexed corrected synthetic mask cohort.

The manifest is an immutable index, not a new observation cache. The existing
motion-source admission and source-byte checks remain the only read path.
"""
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

from pipeline.passage.benchmark.verified_mask_scene import frozen_credit
from pipeline.passage.experiment.transfer_feasibility import motion_source
from pipeline.passage.training.source_binding import sha256_file


_PATH_DIGESTS = (('spec_path', 'spec_sha256'),
                 ('observation_path', 'observation_sha256'),
                 ('audit_path', 'audit_sha256'))


def _path(root, name):
    if not isinstance(name, str) or not name or '\\' in name:
        raise ValueError('expected repo-relative POSIX path')
    path = (root / name).resolve()
    if path.relative_to(root).as_posix() != name:
        raise ValueError('noncanonical cohort path: ' + name)
    return path


def _check_digest(value):
    if not isinstance(value, str) or not re.fullmatch('[0-9a-f]{64}', value):
        raise ValueError('invalid cohort digest')


@dataclass(frozen=True)
class Scene:
    key: tuple[str, str]
    cohort: str
    layout_sha256: str
    source: motion_source.SourceAdmission


class NativeMaskCohort:
    """Explicit consumed synthetic scope; no actor credit on Scene or observations."""

    def __init__(self, path, expected_sha256, *, root=None):
        root = Path(root or Path.cwd()).resolve()
        path = Path(path).resolve()
        name = path.relative_to(root).as_posix()
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected_sha256:
            raise ValueError('cohort manifest digest differs')
        manifest = json.loads(raw)
        if manifest['schema_version'] != 1 or manifest['scope'] != 'consumed_corrected_synthetic_training':
            raise ValueError('unexpected cohort scope')
        self.model_sha256 = manifest['model_sha256']
        self.producer_sha256 = manifest['producer_sha256']
        _check_digest(self.model_sha256)
        _check_digest(self.producer_sha256)
        self._bindings = {name: expected_sha256}

        def bind(name, digest):
            path = _path(root, name)
            _check_digest(digest)
            if name in self._bindings and self._bindings[name] != digest:
                raise ValueError('conflicting cohort binding: ' + name)
            self._bindings[name] = digest
            return path

        if not manifest['parents']:
            raise ValueError('cohort provenance missing')
        for name, digest in manifest['parents'].items():
            if sha256_file(bind(name, digest)) != digest:
                raise ValueError('cohort parent digest differs: ' + name)
        rows = {}
        for row in manifest['rows']:
            key = tuple(row['key'])
            if len(key) != 2 or not all(isinstance(k, str) and k for k in key) or key in rows:
                raise ValueError('invalid or duplicate cohort scene key')
            _check_digest(row['layout_sha256'])
            _check_digest(row['source_sha256'])
            if not isinstance(row['cohort'], str) or not row['cohort']:
                raise ValueError('missing source family')
            resolved = dict(row)
            for path_key, digest_key in _PATH_DIGESTS:
                resolved[path_key] = bind(row[path_key], row[digest_key])
            rows[key] = resolved
        if not rows or len(rows) != manifest['scene_count']:
            raise ValueError('cohort extent differs')
        # Fail the complete cohort before any observation or supervision read.
        sources = motion_source.require_motion_sources(list(rows.values()))
        if any(s.fps != manifest['fps'] for s in sources.values()):
            raise ValueError('cohort cadence differs')
        self._rows = rows
        self.scenes = tuple(Scene(key, row['cohort'], row['layout_sha256'], sources[key])
                            for key, row in rows.items())
        self._scenes = {s.key: s for s in self.scenes}

    def data_bindings(self):
        """Explicit freeze inputs, not a replacement for seal or source verification."""
        return dict(self._bindings)

    def _row(self, scene):
        if self._scenes.get(scene.key) != scene:
            raise ValueError('scene is outside bound cohort')
        return self._rows[scene.key]

    def observations(self, scene):
        return motion_source.read(scene.source, self._row(scene),
                                  self.model_sha256, self.producer_sha256)

    def audit(self, scene, data):
        row = self._row(scene)
        return frozen_credit(row['audit_path'], row['audit_sha256'], data, row['observation_sha256'])

    def truth(self, scene):
        """Synthetic supervision only. Keep this outside feature construction."""
        return deepcopy(self._row(scene)['events'])

