import numpy as np

from smartcampus.edge.motion import FEATURE_SIZE, TrackFeatureBuffer
from smartcampus.edge.passage import TrackObservation
from tools.train_passage_motion import evaluation_report, fit_temperature


def _observation(timestamp_ms: float, *, track_id: int = 1) -> TrackObservation:
    return TrackObservation(
        slot_id="A",
        camera_role="inside",
        track_id=track_id,
        timestamp_ms=timestamp_ms,
        frame_index=int(timestamp_ms),
        bbox=(100, 100, 220, 500),
        frame_size=(1920, 1080),
    )


def test_resampled_features_mark_missing_observations_explicitly() -> None:
    buffer = TrackFeatureBuffer(sequence_seconds=1.0, sample_hz=4.0)

    window = buffer.observe(_observation(1_000.0))

    assert window.shape == (4, FEATURE_SIZE)
    assert window[-1, -1] == 1.0
    assert window[:-1, -1].sum() == 0.0


def test_long_gap_resets_a_reused_tracker_id_history() -> None:
    buffer = TrackFeatureBuffer(sequence_seconds=1.0, sample_hz=4.0)
    buffer.observe(_observation(1_000.0))

    window = buffer.observe(_observation(3_100.0))

    assert window[:, -1].sum() == 1.0


def test_inactive_track_history_is_pruned_during_a_quiet_long_run() -> None:
    buffer = TrackFeatureBuffer(sequence_seconds=1.0, sample_hz=4.0)
    buffer.observe(_observation(1_000.0))
    buffer.observe(_observation(8_000.0, track_id=2))

    assert set(buffer._items) == {("A", 2)}


def test_held_out_report_includes_class_metrics_and_calibration() -> None:
    logits = np.asarray(
        [
            [5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    labels = np.asarray([0, 1], dtype=np.int64)

    temperature = fit_temperature(logits, labels)
    report = evaluation_report(logits, labels, temperature=temperature)

    assert 0.0 < temperature <= 4.0
    assert report["accuracy"] == 1.0
    assert report["classes"]["approach_handoff"]["recall"] == 1.0
    assert report["confusion_matrix_labels"][0] == "approach_handoff"
