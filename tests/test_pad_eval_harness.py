from __future__ import annotations

import json
import importlib.util
from pathlib import Path
import sys


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_MODULE_PATH = _PROJECT_ROOT / "tools" / "evaluate_pad_models.py"
_SPEC = importlib.util.spec_from_file_location("evaluate_pad_models", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)

FixtureSpec = _MODULE.FixtureSpec
Prediction = _MODULE.Prediction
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
            details={},
        ),
    ]

    summary = _summarize_predictions(fixtures, predictions)

    runner = summary["FaceNox(smartcampus)"]
    assert runner["overall"] == {"correct": 2, "total": 3, "accuracy": 2 / 3}
    assert runner["by_field"]["scenario"]["webcam_real_dim"] == {
        "correct": 1,
        "total": 2,
        "accuracy": 0.5,
    }
    assert runner["by_field"]["pose"]["profile"] == {
        "correct": 0,
        "total": 1,
        "accuracy": 0.0,
    }
    assert runner["by_field"]["attack_type"]["phone_replay"] == {
        "correct": 1,
        "total": 1,
        "accuracy": 1.0,
    }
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
