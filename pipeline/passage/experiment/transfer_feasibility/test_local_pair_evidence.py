import hashlib
import json

import numpy as np
import pytest

from pipeline.passage.experiment.transfer_feasibility.local_pair_evidence import PairEvidence, load_evidence, temporal_logit_census


def test_neighborhood_retains_dropped_masks_and_does_not_use_credit():
    # Wrong selected 0->2, correct retained alternatives 0->3 and 1->2.
    pairs = np.array([[0, 1, 0], [0, 2, 1], [0, 3, 1], [1, 2, 1],
                      [2, 3, 0], [2, 4, 1], [1, 4, 2], [4, 5, 0], [0, 5, 2]])
    evidence = PairEvidence(('train-00', 'positive'), pairs, np.zeros((9, 42)),
                            np.array([0, 0, 1, 1, 0, -1, 1, 1, 1]), np.ones(6),
                            [[0, 2], [1], [3], [4]], [[5, 4]])
    assert evidence.incorrect() == [1]
    assert evidence.neighborhood(1) == [0, 1, 2, 3, 4, 5, 8]
    assert evidence.correct_alternatives(1) == ([3], [1])
    evidence.labels[:] = -1
    assert evidence.neighborhood(1) == [0, 1, 2, 3, 4, 5, 8]
    assert evidence.correct_alternatives(1) == ([], [])


def test_load_rejects_modified_cache(tmp_path):
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    cache = tmp_path / 'train-00-positive.npz'
    np.savez_compressed(cache, pairs=np.array([[0, 1, 1]]), x=np.zeros((1, 42)),
                        y=np.array([1]), area=np.ones(2), binding=json.dumps({'freeze': 'frozen'}))
    result = tmp_path / 'result.json'
    result.write_text(json.dumps({'cases': [{'key': ['train-00', 'positive'],
                                           'candidate': {'groups': [[0, 1]]}, 'duplicates': []}]}))
    receipt = tmp_path / 'receipt.json'
    receipt.write_text(json.dumps({'result_path': str(result), 'result_sha256': digest(result),
                                   'feature_cache': [{'path': str(cache), 'sha256': digest(cache)}],
                                   'freeze_sha256': 'frozen'}))
    scene, = load_evidence(receipt)
    assert scene.selected == {0}
    assert scene.incorrect() == []
    cache.write_bytes(cache.read_bytes() + b'drift')
    with pytest.raises(ValueError, match='frozen evidence drift'):
        list(load_evidence(receipt))


def test_partition_must_cover_every_observation():
    with pytest.raises(ValueError, match='partition coverage'):
        PairEvidence(('train-00', 'positive'), np.array([[0, 1, 1]]), np.zeros((1, 42)),
                     np.array([1]), np.ones(2), [[0]], [])


def test_logit_census_distinguishes_ineligible_and_lower_scored_true_links():
    pairs=np.array([[0,2,1],[0,3,1],[1,2,1],[1,3,1]])
    scene=PairEvidence(('train-00','positive'),pairs,np.zeros((4,42)),np.array([0,1,1,0]),
                       np.ones(4),[[0,2],[1,3]],[])
    result=temporal_logit_census(scene,np.array([2.,-1.,1.,3.]),[(0,2),(1,3)])
    assert result['true_candidates']==2
    assert result['true_eligible']==1
    assert all(w['any_positive'] and not w['any_higher'] for w in result['wrong'])
