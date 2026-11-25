"""Single-pass source verification for anonymous mask experiments.

Keep observations and frozen synthetic actor credit separate. A caller can
reuse the returned packed masks for grouping, shape features and scoring
without reopening every rendered image for each consumer.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from pipeline.passage.benchmark import mask_observations, mask_audit_evidence
from pipeline.passage.training.source_binding import sha256_file


def observations(folder, source_sha256, path, observation_sha256, model_sha256, producer_sha256):
    """Verify the original source once and retain all anonymous observations."""
    frames, source = mask_observations.source_rows(folder, source_sha256)
    if sha256_file(path) != observation_sha256:
        raise ValueError('observation binding mismatch')
    with np.load(path, allow_pickle=False) as raw:
        binding = json.loads(str(raw['binding'].item()))
    expected = dict(source_sha256=source, model_sha256=model_sha256, producer_sha256=producer_sha256)
    if any(binding.get(k) != v for k, v in expected.items()):
        raise ValueError('observation provenance mismatch')
    return mask_observations.read_cache(path, binding, frames)


def audit_paths(cache=mask_audit_evidence.CACHE):
    """Resolve historical cache paths by their receipt-bound content hashes."""
    return {sha256_file(path): path for path in sorted(Path(cache).glob('*.json'))}


def frozen_credit(path, expected_sha256, data, observation_sha256):
    """Read previously frozen synthetic audit truth only for supervision/scoring.

    The caller must bind the expected digest from an accepted receipt and
    enforce its synthetic split policy. Never send credit to anonymous grouping.
    """
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError('frozen audit digest mismatch')
    payload = json.loads(raw)
    binding = payload['binding']
    expected = dict(source_sha256=data['binding']['source_sha256'],
                    model_sha256=data['binding']['model_sha256'],
                    observation_sha256=observation_sha256)
    if any(binding.get(k) != v for k, v in expected.items()):
        raise ValueError('audit observation binding mismatch')
    result = payload['evidence']
    if hashlib.sha256(mask_audit_evidence.canonical(result)).hexdigest() != payload['evidence_sha256']:
        raise ValueError('audit evidence digest mismatch')
    if len(result['credits']) != len(data['masks']):
        raise ValueError('audit observation coverage mismatch')
    return result
