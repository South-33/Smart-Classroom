import numpy as np
import pytest
from pipeline.passage.benchmark.mask_partitions import partition, validate_partition
from pipeline.passage.training.source_binding import sha256_file


def sample():
    return dict(rows=[dict(role=role, source_frame=i, timestamp_ms=i*125)
                     for role in ("inside", "outside") for i in range(2)],
                offsets=np.array([0, 2, 3, 4, 5]), masks=np.zeros((5, 2), np.uint8))


def test_roundtrip_and_algorithm_binding(tmp_path):
    data = sample()
    source = tmp_path / "source.npz"
    source.write_bytes(b"verified source")
    digest = sha256_file(source)
    calls = []
    def build(_):
        calls.append(1)
        return [[0, 2], [1], [3, 4]]
    cache = tmp_path / "cache"
    a, hit, path = partition(data, source, digest, {"revision": "one"}, build, cache)
    assert not hit
    b, hit, again = partition(data, source, digest, {"revision": "one"}, build, cache)
    assert hit and a == b and again == path and calls == [1]
    _, hit, other = partition(data, source, digest, {"revision": "two"}, build, cache)
    assert not hit and other != path
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="binding"):
        partition(data, source, digest, {"revision": "one"}, build, cache)


@pytest.mark.parametrize("groups, message", [
    ([[0, 2], [1], [3]], "partition"),
    ([[0, 2], [1], [3, 4, 4]], "partition"),
    ([[0, 1, 2], [3, 4]], "timestamps"),
    ([[2, 0], [1], [3, 4]], "timestamps"),
    ([[0, 3], [1, 2], [4]], "camera"),
])
def test_invalid_groups(groups, message):
    with pytest.raises(ValueError, match=message):
        validate_partition(sample(), groups)
