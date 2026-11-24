import json
import numpy as np
import pytest

from pipeline.passage.benchmark.endpoint_fragment_inputs import frozen_observations, pure_fragment_inputs
from pipeline.passage.benchmark.mask_observations import pack
from pipeline.passage.training.source_binding import sha256_file


def fixture(tmp_path):
    mask = pack(np.ones((4, 4), dtype=bool))
    obs = tmp_path / "obs.npz"
    np.savez_compressed(obs, binding=json.dumps({"source": "fixture"}), shape=[4, 4],
                        offsets=[0, 2, 3], masks=np.stack([mask]*3),
                        boxes=np.zeros((3, 4), np.float32), confidence=np.ones(3, np.float32))
    partition = tmp_path / "partition.json"
    partition.write_text(json.dumps(dict(binding=dict(observation_sha256=sha256_file(obs),
        frames=[["inside", 0, 0.0], ["inside", 1, 125.0]], offsets=[0, 2, 3]),
        groups=[[0, 2], [1]])))
    return obs, partition


def test_frozen_replay_and_separate_targets(tmp_path):
    obs, part = fixture(tmp_path)
    data, groups = frozen_observations(obs, sha256_file(obs), part, sha256_file(part))
    evidence = dict(credits=[["a", 1.0], ["b", 1.0], ["a", 1.0]],
                    arms=dict(runtime=dict(groups=groups), oracle_split=dict(
                    groups=groups, owner_targets={"0": [[["inside", "a"], 1, 2]]})))
    tracks, targets = pure_fragment_inputs(data, groups, evidence)
    assert targets == [1, 0]
    assert all(set(t) == {"role", "timestamps_ms", "features"} for t in tracks)
    assert tracks[0]["timestamps_ms"].tolist() == [0, 125]
    evidence["arms"]["oracle_split"]["owner_targets"]["0"][0][2] = 1
    with pytest.raises(ValueError, match="inconsistent"):
        pure_fragment_inputs(data, groups, evidence)


def test_frozen_hash_mismatch(tmp_path):
    obs, part = fixture(tmp_path)
    with pytest.raises(ValueError, match="evidence binding"):
        frozen_observations(obs, sha256_file(obs), part, "0"*64)
    with pytest.raises(ValueError, match="observation binding"):
        frozen_observations(obs, "0"*64, part, sha256_file(part))


def test_split_must_remain_pure_and_local(tmp_path):
    obs, part = fixture(tmp_path)
    data, groups = frozen_observations(obs, sha256_file(obs), part, sha256_file(part))
    evidence = dict(credits=[["a", 1.0], ["b", 1.0], ["b", 1.0]],
                    arms=dict(runtime=dict(groups=groups), oracle_split=dict(
                    groups=groups, owner_targets={})))
    with pytest.raises(ValueError, match="not pure"):
        pure_fragment_inputs(data, groups, evidence)
    evidence["arms"]["oracle_split"]["groups"] = [[0], [1, 2]]
    with pytest.raises(ValueError, match="separate runtime"):
        pure_fragment_inputs(data, groups, evidence)
