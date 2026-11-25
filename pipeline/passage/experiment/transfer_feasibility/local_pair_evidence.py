"""Read frozen local-pair decisions without decoding masks or refitting models.

The pair rows and neighborhood indices are observable. ``labels`` and the
``incorrect`` query are synthetic audit evidence only, not model inputs.
"""
from __future__ import annotations

import hashlib
import io
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def bound_bytes(path: Path, sha256: str) -> bytes:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"frozen evidence drift: {path}")
    return data


@dataclass
class PairEvidence:
    key: tuple[str, str]
    pairs: np.ndarray
    features: np.ndarray
    labels: np.ndarray
    area: np.ndarray
    groups: list[list[int]]
    duplicates: list[list[int]]

    def __post_init__(self):
        self.retained = {i for group in self.groups for i in group}
        dropped = [i for i, _ in self.duplicates]
        if sorted([i for g in self.groups for i in g] + dropped) != list(range(len(self.area))):
            raise ValueError(f"partition coverage: {self.key}")
        if any(j not in self.retained for _, j in self.duplicates):
            raise ValueError(f"duplicate representative: {self.key}")
        if self.pairs.shape != (len(self.labels), 3) or self.features.shape != (len(self.labels), 42):
            raise ValueError(f"pair cache shape: {self.key}")
        self.by_edge = {}
        self.incident = defaultdict(list)
        for row, (i, j, gap) in enumerate(self.pairs.tolist()):
            if (i, j) in self.by_edge or i == j or not (0 <= i < len(self.area) and 0 <= j < len(self.area)) or gap not in (0, 1, 2):
                raise ValueError(f"invalid pair: {self.key} {(i, j, gap)}")
            self.by_edge[i, j] = row
            self.incident[i].append(row)
            self.incident[j].append(row)
        self.selected = {self.by_edge[i, j] for g in self.groups for i, j in zip(g, g[1:])}
        if any(self.pairs[r, 2] == 0 for r in self.selected):
            raise ValueError(f"selected duplicate as continuation: {self.key}")

    def neighborhood(self, row: int) -> list[int]:
        """All pair rows touching either endpoint, including dropped masks.

        Query again at neighboring endpoints for longer local history. Preserve
        the original pair order and do not consult credit or selected groups.
        """
        i, j, _ = self.pairs[row]
        return sorted(set(self.incident[int(i)]) | set(self.incident[int(j)]))

    def incorrect(self) -> list[int]:
        return sorted(r for r in self.selected if self.labels[r] != 1)

    def correct_alternatives(self, row: int) -> tuple[list[int], list[int]]:
        """Audit-only retained same-owner outgoing and incoming alternatives."""
        i, j, _ = self.pairs[row]
        outgoing, incoming = [], []
        for r in self.neighborhood(row):
            a, b, gap = self.pairs[r]
            if r == row or not gap or self.labels[r] != 1 or a not in self.retained or b not in self.retained:
                continue
            if a == i:
                outgoing.append(int(b))
            if b == j:
                incoming.append(int(a))
        return outgoing, incoming


def load_evidence(receipt_path: Path):
    """Yield each receipt-bound scene once, preserving the result's case order."""
    receipt = json.loads(receipt_path.read_bytes())
    result = json.loads(bound_bytes(Path(receipt['result_path']), receipt['result_sha256']))
    caches = {Path(c['path']).stem: c for c in receipt['feature_cache']}
    keys = ['-'.join(c['key']) for c in result['cases']]
    if len(caches) != len(receipt['feature_cache']) or len(set(keys)) != len(keys) or set(keys) != set(caches):
        raise ValueError('pair cache scope differs from frozen result')
    for case, key in zip(result['cases'], keys, strict=True):
        cache = caches[key]
        with np.load(io.BytesIO(bound_bytes(Path(cache['path']), cache['sha256'])), allow_pickle=False) as z:
            if json.loads(str(z['binding'].item()))['freeze'] != receipt['freeze_sha256']:
                raise ValueError(f'pair cache freeze differs: {key}')
            yield PairEvidence(tuple(case['key']), z['pairs'], z['x'], z['y'], z['area'],
                               case['candidate']['groups'], case['duplicates'])


def temporal_logit_census(scene, logits, selected):
    """Audit-only wrong links, eligible true candidates and local score ranks."""
    temporal = scene.pairs[:,2]>0
    full = dict(zip(map(tuple,scene.pairs[temporal,:2].tolist()),map(float,logits),strict=True))
    true = {e for e in full if set(e)<=scene.retained and scene.labels[scene.by_edge[e]]==1}
    wrong = sorted(set(map(tuple,selected))-true)
    rows = []
    for i,j in wrong:
        alt = sorted(e for e in true if e[0]==i or e[1]==j)
        rows.append(dict(edge=[i,j],logit=full[i,j],alternatives=[dict(edge=e,logit=full[e]) for e in alt],
                         any_positive=any(full[e]>=0 for e in alt),any_higher=any(full[e]>full[i,j] for e in alt)))
    return dict(true_candidates=len(true),true_eligible=sum(full[e]>=0 for e in true),wrong=rows)
