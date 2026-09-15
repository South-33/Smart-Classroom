from __future__ import annotations

import json

import numpy as np

from pipeline.validation.experiments.passage_research import real_recording_v8_replay as replay


def test_build_embedding_cache_for_trace_uses_trace_observation_keys(
    tmp_path, monkeypatch
) -> None:
    session_path = tmp_path / "session"
    session_path.mkdir()
    model_path = tmp_path / "personvit.onnx"
    model_path.write_bytes(b"fake-personvit-model")
    trace_path = tmp_path / "tracker.jsonl"
    trace_path.write_text(
        "\n".join(
            json.dumps(row)
            for row in (
                {
                    "sample_index": 4,
                    "tracks": {
                        "A": {
                            "frame_index": 11,
                            "frame_size": [100, 50],
                            "timestamp_ms": 266.667,
                            "tracks": [
                                {"track_id": 7, "bbox": [10, 5, 30, 45]},
                                {"track_id": 8, "bbox": [40, 10, 70, 40]},
                            ],
                        },
                        "B": {"frame_size": [100, 50], "tracks": []},
                    },
                },
                {
                    "sample_index": 5,
                    "tracks": {
                        "A": {"frame_size": [100, 50], "tracks": []},
                        "B": {
                            "frame_index": 12,
                            "frame_size": [100, 50],
                            "timestamp_ms": 333.334,
                            "tracks": [{"track_id": 3, "bbox": [20, 0, 80, 50]}],
                        },
                    },
                },
            )
        )
        + "\n",
        encoding="utf-8",
    )
    cache_path = tmp_path / "cache.npz"

    video_instances = []

    class FakeVideoReader:
        def __init__(self) -> None:
            self.calls: list[tuple[object, str, int]] = []
            self.closed = False
            video_instances.append(self)

        def frame(self, path, slot: str, sample_index: int) -> np.ndarray:
            self.calls.append((path, slot, sample_index))
            value = 10 if slot == "A" else 20
            return np.full((100, 200, 3), value, dtype=np.uint8)

        def close(self) -> None:
            self.closed = True

    encoder_instances = []

    class FakeSession:
        def __init__(self) -> None:
            self.batch_sizes: list[int] = []

        def run(self, output_names, feed):
            assert output_names == ["embeddings"]
            batch = np.asarray(feed["images"], dtype=np.float32)
            self.batch_sizes.append(int(batch.shape[0]))
            rows = []
            for index in range(batch.shape[0]):
                row = np.zeros(384, dtype=np.float32)
                row[index % 384] = float(index + 1)
                rows.append(row)
            return [np.asarray(rows, dtype=np.float32)]

    class FakeEncoder:
        input_width = 32
        input_height = 64

        def __init__(self, path) -> None:
            assert path == model_path
            self.session = FakeSession()
            encoder_instances.append(self)

        @staticmethod
        def _crop(frame: np.ndarray, detection: np.ndarray) -> np.ndarray:
            center_x, center_y, width, height = [float(value) for value in detection]
            x1 = max(0, int(round(center_x - width * 0.5)))
            y1 = max(0, int(round(center_y - height * 0.5)))
            x2 = min(frame.shape[1], int(round(center_x + width * 0.5)))
            y2 = min(frame.shape[0], int(round(center_y + height * 0.5)))
            return frame[y1:y2, x1:x2]

    monkeypatch.setattr(replay, "_VideoReader", FakeVideoReader)
    monkeypatch.setattr(replay, "PersonViTEncoder", FakeEncoder)

    report = replay.build_embedding_cache_for_trace(
        trace_path=trace_path,
        session_path=session_path,
        session_id="spent-session",
        model_path=model_path,
        cache_path=cache_path,
        batch_size=2,
    )

    payload = np.load(cache_path)
    keys = [str(value) for value in payload["keys"]]
    assert keys == [
        replay._embedding_key("spent-session", 4, "A", 7, 266.667),
        replay._embedding_key("spent-session", 4, "A", 8, 266.667),
        replay._embedding_key("spent-session", 5, "B", 3, 333.334),
    ]
    embeddings = np.asarray(payload["embeddings"], dtype=np.float32)
    assert embeddings.shape == (3, 384)
    np.testing.assert_allclose(np.linalg.norm(embeddings, axis=1), np.ones(3), atol=1e-6)
    assert report["keys"] == 3
    assert report["trace_rows"] == 2
    assert report["inference_calls"] == 2
    assert report["session_id"] == "spent-session"
    assert encoder_instances[0].session.batch_sizes == [2, 1]
    assert video_instances[0].calls == [
        (session_path, "A", 11),
        (session_path, "B", 12),
    ]
    assert video_instances[0].closed is True
