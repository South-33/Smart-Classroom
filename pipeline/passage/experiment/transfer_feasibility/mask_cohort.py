"""Receipt-bound masks for the consumed synthetic training cohort.

Use the already frozen mask credit map, not a second source verification or
new audit cache. Actor credit and physical truth have explicit accessors.
"""
from pathlib import Path

from pipeline.passage.benchmark import verified_mask_scene
from pipeline.passage.experiment.transfer_feasibility.production_cohort import (
    ProductionCohort, bound_json, unique_index,
)


class MaskCohort:
    def __init__(self, freeze, cache=None):
        files = freeze['bindings']['files']

        def load(key):
            path = freeze[key]
            return bound_json(path, files[path])

        self.cohort = ProductionCohort(freeze['manifest'], files[freeze['manifest']])
        self.scenes = self.cohort.scenes
        manifest = unique_index(load('manifest')['rows'], lambda r: tuple(r['key']))

        def training_rows(key):
            return unique_index((r for r in load(key)['rows'] if r['split'] == 'train'),
                                lambda r: (r['group'], r['arm']))

        self._plan = training_rows('plan')
        self._acquisition = training_rows('acquisition')
        audit = load('mask_audit')
        self._credit = {tuple(k.split('/')): v for k, v in audit['audit_cache_sha256'].items()}
        self._producer = audit['bindings']['files']['pipeline/passage/benchmark/mask_observations.py']
        keys = {s.key for s in self.scenes}
        if not keys == set(manifest) == set(self._plan) == set(self._acquisition) == set(self._credit):
            raise ValueError('mask training scope differs')
        for s in self.scenes:
            plan, acq = self._plan[s.key], self._acquisition[s.key]
            source = manifest[s.key]['audit_binding']
            if (plan['layout_sha256'] != s.layout_sha256
                    or tuple((e['direction'], e['timestamp_ms']) for e in plan['events']) != s.targets):
                raise ValueError('mask scene specification differs')
            if (plan['spec_sha256'] != source['spec_sha256']
                    or acq['source']['spec_sha256'] != source['spec_sha256']
                    or acq['source']['source_sha256'] != source['source_sha256']):
                raise ValueError('mask scene lineage differs')
        self._paths = verified_mask_scene.audit_paths() if cache is None else verified_mask_scene.audit_paths(cache)
        if not set(self._credit.values()) <= self._paths.keys():
            raise ValueError('missing frozen mask audit evidence')
        self._scenes = {s.key: s for s in self.scenes}

    def _check(self, scene):
        if self._scenes.get(scene.key) != scene:
            raise ValueError('mask scene provenance differs')

    def spec(self, scene):
        """Privileged synthetic geometry/truth, separate from mask features."""
        self._check(scene)
        row = self._plan[scene.key]
        return bound_json(row['spec_path'], row['spec_sha256'])

    def read(self, scene):
        """Verify the rendered source and original packed observation once."""
        self._check(scene)
        row = self._acquisition[scene.key]
        data = verified_mask_scene.observations(
            Path(self.spec(scene)['output_dir']), row['source']['source_sha256'],
            Path(row['observation_path']), row['observation_sha256'], row['model_sha256'], self._producer)
        if len(data['rows']) != row['frames'] or len(data['masks']) != row['mask_rows']:
            raise ValueError('mask observation extent differs')
        return data

    def audit(self, scene, data):
        """Read exact historical credit only after anonymous feature generation."""
        self._check(scene)
        row = self._acquisition[scene.key]
        if (data['binding']['source_sha256'] != row['source']['source_sha256']
                or data['binding']['model_sha256'] != row['model_sha256']):
            raise ValueError('mask observation scene differs')
        digest = self._credit[scene.key]
        return verified_mask_scene.frozen_credit(self._paths[digest], digest, data, row['observation_sha256'])
