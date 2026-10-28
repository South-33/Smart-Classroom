from types import SimpleNamespace

import numpy as np

from pipeline.runtime.inference_batch import (
    PRODUCTION_BATCH_EXECUTION_CONTRACT,
    build_model_batch_contract,
    build_model_batch_input_manifest,
    capture_model_batch_input_metadata,
    finalize_model_batch_input_manifest,
    process_model_batch,
    validate_model_batch_contract,
)


class _Tracker:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def track_frames(self, frames, *, stream_indices):
        self.events.append(f"track:{len(frames)}:{list(stream_indices)}")
        return [SimpleNamespace(person_tracks=[]) for _ in frames]


class _Pipeline:
    def __init__(self, events: list[str], candidates: int) -> None:
        self.events = events
        self.candidates = candidates

    def prepare(self, frame, tracks, *, frame_index, timestamp_ms):
        self.events.append(f"prepare:{frame_index}:{timestamp_ms}")
        prepared = SimpleNamespace(candidates=[])
        prepared.candidates = [SimpleNamespace(detection=object()) for _ in range(self.candidates)]
        return prepared

    def resolve(self, prepared, observations):
        self.events.append(f"resolve:{len(observations)}")
        return ["snapshot"]



class _Embedder:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def embed_detections_batch(self, detections):
        self.events.append(f"embed:{len(detections)}")
        return [object() for _ in detections]


def test_shared_batch_path_preserves_production_order_and_cross_stream_batching() -> None:
    events: list[str] = []
    result = process_model_batch(
        _Tracker(events),
        [np.zeros((2, 2, 3), dtype=np.uint8), np.zeros((2, 2, 3), dtype=np.uint8)],
        [0, 1],
        [_Pipeline(events, 1), _Pipeline(events, 2)],
        _Embedder(events),
        [10, 10],
        [100.0, 100.0],
    )

    assert events == [
        "track:2:[0, 1]",
        "prepare:10:100.0",
        "prepare:10:100.0",
        "embed:3",
        "resolve:1",
        "resolve:2",
    ]
    assert len(result.tracked) == 2
    assert [len(item.candidates) for item in result.prepared] == [1, 2]
    assert len(result.snapshots) == 2


def test_shared_batch_path_reuses_prefetched_detector_results() -> None:
    events: list[str] = []
    prefetched = [object(), object()]

    class PrefetchedTracker:
        def track_frames(
            self, frames, *, stream_indices, detector_frames=None, detector_results=None
        ):
            assert detector_frames is not None
            assert detector_results == prefetched
            events.append("prefetched")
            return [SimpleNamespace(person_tracks=[]) for _ in frames]

    process_model_batch(
        PrefetchedTracker(),
        [np.zeros((2, 2, 3), dtype=np.uint8), np.zeros((2, 2, 3), dtype=np.uint8)],
        [0, 1],
        [_Pipeline(events, 0), _Pipeline(events, 0)],
        _Embedder(events),
        [5, 5],
        [50.0, 50.0],
        detector_frames=[
            np.zeros((32, 32, 3), dtype=np.uint8),
            np.zeros((32, 32, 3), dtype=np.uint8),
        ],
        detector_results=prefetched,
    )

    assert events == ["prefetched", "prepare:5:50.0", "prepare:5:50.0"]


def test_shared_batch_path_does_not_call_embedder_for_empty_candidate_batch() -> None:
    events: list[str] = []
    process_model_batch(
        _Tracker(events),
        [np.zeros((2, 2, 3), dtype=np.uint8)],
        [0],
        [_Pipeline(events, 0)],
        _Embedder(events),
        [1],
        [10.0],
    )

    assert events == [
        "track:1:[0]",
        "prepare:1:10.0",
    ]


def test_capture_context_reuses_unpadded_detector_pixels():
    events = []

    class Tracker(_Tracker):
        def track_frames(self, frames, *, stream_indices, detector_frames=None):
            return super().track_frames(frames, stream_indices=stream_indices)

    class Collector(_Pipeline):
        collection_interval = staticmethod(lambda *_: 0.)

        def prepare(self, frame, tracks, *, context_frame, **kwargs):
            self.scene = context_frame.copy()
            return super().prepare(frame, tracks, **kwargs)

    collector = Collector(events, 0)
    detector = np.zeros((8, 8, 3), dtype=np.uint8)
    detector[2:6] = 71
    process_model_batch(Tracker(events), [np.zeros((4, 8, 3), dtype=np.uint8)], [0],
                        [collector], _Embedder(events), [5], [50.], detector_frames=[detector])
    assert collector.scene.shape == (4, 8, 3)
    assert np.all(collector.scene == 71)


def test_dark_stream_skips_detector_and_recognition_without_blocking_peer() -> None:
    events: list[str] = []
    result = process_model_batch(
        _Tracker(events),
        [np.zeros((2, 2, 3), dtype=np.uint8), np.full((2, 2, 3), 80, dtype=np.uint8)],
        [0, 1],
        [_Pipeline(events, 1), _Pipeline(events, 1)],
        _Embedder(events),
        [1, 1],
        [10.0, 10.0],
        inference_enabled=[False, True],
    )

    assert events == ["track:1:[1]", "prepare:1:10.0", "embed:1", "resolve:1"]
    assert result.tracked[0].person_tracks == []
    assert result.tracked[0].tracker_active_ids == ()
    assert result.tracked[0].tracker_lost_ids == ()
    assert result.tracked[0].detection_rows is None
    assert result.tracked[0].detection_frame_shape is None
    assert result.prepared[0].tracks == []
    assert result.snapshots[0] == []
    assert len(result.prepared[1].candidates) == 1



def test_model_batch_contract_records_adapter_and_exact_input_shape() -> None:
    contract = build_model_batch_contract(
        adapter_name="offline-replay",
        stream_order=("A", "B"),
        stream_indices=(0, 1),
        frame_rates=(30.0, 30.0),
        face_path_mode="pose",
        config_sha256="config",
        adapter_source_sha256="adapter",
        shared_module_sha256="shared",
        warmup_policy="warmup",
        reset_policy="reset",
        synchronization_policy="sync",
    )
    validate_model_batch_contract(
        contract,
        expected_adapter="offline-replay",
        expected_stream_order=("A", "B"),
    )
    assert contract["contract_id"] == PRODUCTION_BATCH_EXECUTION_CONTRACT
    assert contract["contract_ok"] is True

    manifest = build_model_batch_input_manifest(
        frames=[
            np.zeros((4, 6, 3), dtype=np.uint8),
            np.zeros((4, 6, 3), dtype=np.uint8),
        ],
        stream_indices=(0, 1),
        stream_order=("A", "B"),
        frame_indices=(12, 13),
        timestamps_ms=(400.0, 433.3),
        frame_rates=(30.0, 30.0),
    )
    assert manifest["pixel_format"] == "BGR/uint8/HWC"
    assert manifest["frame_specs"] == [
        {"shape": [4, 6, 3], "dtype": "uint8", "contiguous": True, "pixel_format": "BGR/uint8/HWC"},
        {"shape": [4, 6, 3], "dtype": "uint8", "contiguous": True, "pixel_format": "BGR/uint8/HWC"},
    ]
    assert isinstance(manifest["input_digest"], str)

    next_manifest = build_model_batch_input_manifest(
        frames=[
            np.zeros((4, 6, 3), dtype=np.uint8),
            np.zeros((4, 6, 3), dtype=np.uint8),
        ],
        stream_indices=(0, 1),
        stream_order=("A", "B"),
        frame_indices=(14, 15),
        timestamps_ms=(466.6, 499.9),
        frame_rates=(30.0, 30.0),
    )
    assert next_manifest["frame_specs"] == manifest["frame_specs"]
    assert next_manifest["frame_indices"] == [14, 15]
    assert next_manifest["timestamps_ms"] == [466.6, 499.9]
    assert next_manifest["input_digest"] != manifest["input_digest"]


def test_live_batch_metadata_is_hashed_only_when_status_finalizes_it() -> None:
    metadata = capture_model_batch_input_metadata(
        frames=[np.zeros((4, 6, 3), dtype=np.uint8)],
        stream_indices=(0,),
        stream_order=("A",),
        frame_indices=(12,),
        timestamps_ms=(400.0,),
        frame_rates=(30.0,),
    )

    assert "input_digest" not in metadata
    assert not any(isinstance(value, np.ndarray) for value in metadata.values())

    manifest = finalize_model_batch_input_manifest(metadata)

    assert manifest["frame_indices"] == [12]
    assert isinstance(manifest["input_digest"], str)
    assert "input_digest" not in metadata


def test_live_batch_metadata_reports_mixed_bgr_and_yuyv_sources() -> None:
    metadata = capture_model_batch_input_metadata(
        frames=[
            np.zeros((4, 6, 3), dtype=np.uint8),
            np.zeros((4, 6, 2), dtype=np.uint8),
        ],
        stream_indices=(0, 1),
        stream_order=("A", "B"),
        frame_indices=(1, 2),
        timestamps_ms=(10.0, 10.0),
        frame_rates=(30.0, 30.0),
    )

    assert metadata["pixel_format"] == "mixed"
    assert [spec["pixel_format"] for spec in metadata["frame_specs"]] == [
        "BGR/uint8/HWC",
        "YUYV/uint8/HWC2",
    ]
    assert not any(isinstance(value, np.ndarray) for value in metadata.values())
