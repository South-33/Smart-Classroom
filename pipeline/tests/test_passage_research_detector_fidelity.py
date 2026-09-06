from __future__ import annotations

import json
from pathlib import Path

from pipeline.validation.experiments.passage_research.live_detector_calibration import (
    analyze_live_capture,
)
from pipeline.validation.experiments.passage_research.observation_fidelity_probe import (
    observation_stress_profile,
)
from pipeline.validation.experiments.passage_research.physical_harness import (
    calibrated_observation_stress_v1,
    calibrated_observation_stress_v2,
    modest_observation_stress,
)


def test_calibrated_profile_is_separate_from_legacy_modest_profile() -> None:
    modest = modest_observation_stress()
    calibrated = calibrated_observation_stress_v1()

    assert modest.name == "modest_visibility_scale_burst_v1"
    assert modest.low_confidence_probability == 0.0
    assert calibrated.name == "real_detector_trace_calibrated_v1"
    assert calibrated.max_burst_frames == 1
    assert calibrated.maximum_confidence_penalty == 0.0
    assert 0.0 < calibrated.low_confidence_probability < 0.30
    assert 0.05 <= calibrated.low_confidence_minimum < calibrated.low_confidence_maximum < 0.30
    assert calibrated.difficult_confidence_regime_probability == 0.40
    assert calibrated.low_confidence_max_burst_frames == 7
    assert calibrated.low_confidence_continue_probability == 0.50
    assert observation_stress_profile("modest") == modest
    assert observation_stress_profile("calibrated_v1") == calibrated

    calibrated_v2 = calibrated_observation_stress_v2()
    assert calibrated_v2.name == "real_detector_trace_calibrated_v2"
    assert calibrated_v2.low_confidence_recovery_frames == 1
    assert calibrated_v2.base_dropout_probability == calibrated.base_dropout_probability
    assert calibrated_v2.difficult_confidence_regime_probability == calibrated.difficult_confidence_regime_probability
    assert observation_stress_profile("calibrated_v2") == calibrated_v2


def _sample(box: list[float]) -> dict[str, object]:
    return {
        "tracks": {
            "A": {
                "frame_size": [1920, 1080],
                "tracks": [{"track_id": 7, "bbox": box}],
            }
        }
    }


def test_live_calibration_reports_low_tier_dropout_scale_and_temporal_metrics(tmp_path: Path) -> None:
    detections_path = tmp_path / "detections.json"
    samples_path = tmp_path / "samples.jsonl"
    detector = {
        "confidence": 0.001,
        "native_fps": 15.0,
        "model": "fixture",
        "frames": {
            "0": [[100.0, 100.0, 200.0, 300.0, 0.20, 0.0]],
            "1": [[101.0, 100.0, 201.0, 300.0, 0.80, 0.0]],
            "2": [],
        },
    }
    detections_path.write_text(json.dumps(detector), encoding="utf-8")
    tracker_box = [200.0, 200.0, 400.0, 600.0]
    samples_path.write_text(
        "\n".join(json.dumps(_sample(tracker_box)) for _ in range(3)) + "\n",
        encoding="utf-8",
    )

    report = analyze_live_capture(
        detections_path=detections_path,
        samples_path=samples_path,
        slot="A",
        minimum_iou=0.35,
        minimum_raw_confidence=0.05,
    )

    assert report["slot"] == "A"
    assert report["tracker_frames_with_person"] == 3
    assert report["supported_tracker_frames"] == 2
    assert report["support_rate"] == 2 / 3
    assert report["confidence_tiers"] == {
        "below_low_0.05": 0,
        "low_0.05_to_0.30": 1,
        "high_ge_0.30": 1,
    }
    assert report["supported_scale_counts"]["medium_0.20_0.45"] == 2
    assert report["missing_burst_frames"]["max"] == 1.0
    assert report["width_fraction"]["count"] == 2
    assert report["temporal_change_per_frame"]["absolute_confidence_change"]["count"] == 1
