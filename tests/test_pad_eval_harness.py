from __future__ import annotations

import json
import importlib.util
from pathlib import Path
import sys

import numpy as np


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_MODULE_PATH = _PROJECT_ROOT / "tools" / "evaluate_pad_models.py"
_SPEC = importlib.util.spec_from_file_location("evaluate_pad_models", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)

FixtureSpec = _MODULE.FixtureSpec
Prediction = _MODULE.Prediction
_apply_stress = _MODULE._apply_stress
_build_evaluation_cases = _MODULE._build_evaluation_cases
_load_fixture_manifest = _MODULE._load_fixture_manifest
_summarize_predictions = _MODULE._summarize_predictions


def test_load_fixture_manifest_parses_labels_and_tags(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "version": 1,
                "fixtures": [
                    {
                        "file": "sample.png",
                        "label": "live",
                        "scenario": "webcam_real_dim",
                        "pose": "frontal",
                        "tags": ["local", "dim"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    fixtures = _load_fixture_manifest(manifest_path)

    assert fixtures == [
        FixtureSpec(
            file="sample.png",
            label="live",
            scenario="webcam_real_dim",
            pose="frontal",
            tags=("local", "dim"),
        )
    ]
    assert fixtures[0].expected_live is True


def test_summarize_predictions_breaks_down_by_scenario_and_pose() -> None:
    fixtures = [
        FixtureSpec(
            file="front.png",
            label="live",
            scenario="webcam_real_dim",
            pose="frontal",
            lighting="dim",
            capture="laptop_webcam",
            tags=("local", "webcam"),
        ),
        FixtureSpec(
            file="side.png",
            label="live",
            scenario="webcam_real_dim",
            pose="profile",
            lighting="dim",
            capture="laptop_webcam",
            tags=("local", "webcam", "profile"),
        ),
        FixtureSpec(
            file="phone.png",
            label="spoof",
            scenario="phone_replay",
            pose="frontal",
            lighting="dim",
            capture="laptop_webcam",
            attack_type="phone_replay",
            tags=("local", "spoof"),
        ),
    ]
    predictions = [
        Prediction(
            runner="FaceNox(smartcampus)",
            image_name="front.png",
            expected_live=True,
            predicted_live=True,
            live_score=0.8,
            raw_output=[0.2, 0.8],
            threshold=0.55,
            latency_ms=2.0,
            details={},
        ),
        Prediction(
            runner="FaceNox(smartcampus)",
            image_name="side.png",
            expected_live=True,
            predicted_live=False,
            live_score=0.1,
            raw_output=[0.9, 0.1],
            threshold=0.55,
            latency_ms=4.0,
            details={},
        ),
        Prediction(
            runner="FaceNox(smartcampus)",
            image_name="phone.png",
            expected_live=False,
            predicted_live=False,
            live_score=0.02,
            raw_output=[0.98, 0.02],
            threshold=0.55,
            latency_ms=6.0,
            details={},
        ),
    ]

    summary = _summarize_predictions(fixtures, predictions)

    runner = summary["FaceNox(smartcampus)"]
    assert runner["overall"]["correct"] == 2
    assert runner["overall"]["total"] == 3
    assert runner["overall"]["accuracy"] == 2 / 3
    assert runner["overall"]["live_false_reject_rate"] == 0.5
    assert runner["overall"]["spoof_false_accept_rate"] == 0.0
    assert runner["overall"]["latency_ms_avg"] == 4.0
    scenario = runner["by_field"]["scenario"]["webcam_real_dim"]
    assert scenario["correct"] == 1
    assert scenario["total"] == 2
    assert scenario["accuracy"] == 0.5
    assert scenario["live_false_reject_rate"] == 0.5
    profile = runner["by_field"]["pose"]["profile"]
    assert profile["correct"] == 0
    assert profile["total"] == 1
    assert profile["accuracy"] == 0.0
    assert profile["live_false_reject_rate"] == 1.0
    phone = runner["by_field"]["attack_type"]["phone_replay"]
    assert phone["correct"] == 1
    assert phone["total"] == 1
    assert phone["accuracy"] == 1.0
    assert phone["spoof_false_accept_rate"] == 0.0
    assert runner["incorrect"] == [
        {
            "file": "side.png",
            "expected": "live",
            "predicted": "spoof",
            "live_score": 0.1,
            "scenario": "webcam_real_dim",
            "pose": "profile",
            "lighting": "dim",
            "capture": "laptop_webcam",
            "attack_type": None,
            "tags": ["local", "webcam", "profile"],
        }
    ]


def test_build_evaluation_cases_adds_synthetic_fixture_metadata() -> None:
    fixture = FixtureSpec(
        file="front.png",
        label="live",
        scenario="webcam_real_dim",
        lighting="dim",
        tags=("local", "webcam"),
    )
    image = np.full((8, 8, 3), 120, dtype=np.uint8)

    cases = _build_evaluation_cases(fixture, image, ["low-light", "compression"])

    assert [case.fixture.file for case in cases] == [
        "front.png",
        "front.png::low-light",
        "front.png::compression",
    ]
    assert cases[0].stress is None
    assert cases[1].stress == "low-light"
    assert cases[1].fixture.scenario == "webcam_real_dim__low-light"
    assert cases[1].fixture.lighting == "low-light"
    assert "synthetic" in cases[1].fixture.tags
    assert "stress:low-light" in cases[1].fixture.tags
    assert cases[2].fixture.lighting == "dim"


def test_apply_stress_is_deterministic_and_preserves_shape() -> None:
    image = np.arange(12 * 10 * 3, dtype=np.uint8).reshape(12, 10, 3)

    first = _apply_stress(image, "low-light-noise")
    second = _apply_stress(image, "low-light-noise")

    assert first.shape == image.shape
    assert first.dtype == np.uint8
    assert np.array_equal(first, second)
    assert not np.array_equal(first, image)
