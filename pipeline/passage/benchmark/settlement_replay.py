"""Bound, consumed synthetic settlement inputs for diagnostic and smoke tests.

Never use this loader as runtime perception or on fresh evaluation footage.
Observations contain audit credit; restrict inference to anonymous fields.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path


def _read(path, digest):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f'consumed replay binding differs: {path}')
    return json.loads(raw)


def _index(rows, key):
    result = {}
    for row in rows:
        k = key(row)
        if k in result:
            raise ValueError(f'duplicate replay key: {k}')
        result[k] = row
    return result


@dataclass
class ConsumedEpisode:
    key: tuple[str, str]
    partitions: dict
    observations: list
    spec: dict
    events: list

    def audit_root_y(self):
        """Scalar doorway-normal positions; not 2D vectors."""
        return {a['actor_id']: [s['position_m'][1] for s in a['trajectory']['samples']]
                for a in self.spec['actors']}

    def audit_root_xy(self):
        """Two-dimensional floor positions; not scalar ranges."""
        return {a['actor_id']: [s['position_m'][:2] for s in a['trajectory']['samples']]
                for a in self.spec['actors']}


def load_consumed_episodes(receipt_path: Path, receipt_sha256: str, keys):
    """Load selected cases from the presence-settlement diagnostic lineage.

    Verify receipt, prior freeze/result, plan, observations and each selected
    spec. Require training membership and exact selected-key coverage. Does
    not verify rendered pixels: those need the existing source reader.
    """
    receipt = _read(receipt_path, receipt_sha256)
    if receipt['kind'] != 'passage_presence_settlement_audit_v1_result':
        raise ValueError('expected consumed presence-settlement receipt')
    freeze = _read(receipt['freeze_path'], receipt['freeze_sha256'])
    prior = _read(receipt['result_path'], receipt['result_sha256'])
    if prior['freeze_sha256'] != receipt['freeze_sha256'] or prior['bindings'] != freeze['bindings']:
        raise ValueError('settlement replay provenance differs')
    files = freeze['bindings']['files']
    plan = _read(freeze['plan'], files[freeze['plan']])
    anonymous = _read(freeze['anonymous'], files[freeze['anonymous']])
    cases = _index(prior['cases'], lambda r: tuple(r['key']))
    plans = _index((r for r in plan['rows'] if r['split'] == 'train'), lambda r: (r['group'], r['arm']))
    observations = _index(anonymous['cases'], lambda r: tuple(r['binding']['key']))
    wanted = [tuple(k) for k in keys]
    if not wanted or len(wanted) != len(set(wanted)) or not set(wanted) <= cases.keys() & plans.keys() & observations.keys():
        raise ValueError('selected cases must be distinct consumed training keys')
    for key in wanted:
        row = plans[key]
        spec = _read(row['spec_path'], row['spec_sha256'])
        yield ConsumedEpisode(key, {arm: cases[key][arm] for arm in ('candidate', 'exact_scope')},
                              observations[key]['observations'], spec, row['events'])
