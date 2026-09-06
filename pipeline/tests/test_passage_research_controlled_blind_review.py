from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from pipeline.validation.experiments.passage_research.controlled_blind_review import (
    build_controlled_review_selection,
    build_truth_template,
    materialize_blind_media,
)


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _write_capture(tmp_path: Path) -> tuple[Path, Path, Path]:
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(
        json.dumps(
            {
                "plan_id": "controlled-v6",
                "truth_protocol": {
                    "capture_plan_binding_required": True,
                    "capture_deployment_binding_required": True,
                    "capture_deployment_dependency_names": ["production_config"],
                },
                "frozen_dependencies": {
                    "production_config": {"path": "config.json", "sha256": "a" * 64},
                },
            }
        ),
        encoding="utf-8",
    )
    plan_sha = _sha(plan_path.read_bytes())
    media = tmp_path / "media"
    session = media / "s1"
    session.mkdir(parents=True)
    review_files = {
        "camera_a.mp4": b"a-video",
        "camera_b.mp4": b"b-video",
        "timing.jsonl": b'{"sample_index":0}\n',
    }
    frozen_files = {}
    for name, payload in review_files.items():
        path = session / name
        path.write_bytes(payload)
        frozen_files[name] = {
            "present": True,
            "bytes": len(payload),
            "sha256": _sha(payload),
        }
    frozen_files["samples.jsonl"] = {
        "present": True,
        "bytes": 999,
        "sha256": "1" * 64,
    }
    frozen_files["manifest.json"] = {
        "present": True,
        "bytes": 999,
        "sha256": "2" * 64,
    }
    capture_path = tmp_path / "capture.json"
    capture_path.write_text(
        json.dumps(
            {
                "capture_id": "capture-1",
                "acceptance_plan_id": "controlled-v6",
                "acceptance_plan_sha256": plan_sha,
                "deployed_dependencies": {
                    "production_config": {"path": "config.json", "sha256": "a" * 64}
                },
                "capture_started_at_utc": "2026-09-07T00:00:00+00:00",
                "capture_stopped_at_utc": "2026-09-07T00:00:10+00:00",
                "capture_valid_for_review": True,
                "review_inputs_only": ["camera_a.mp4", "camera_b.mp4", "timing.jsonl"],
                "sessions": [
                    {
                        "session_id": "s1",
                        "started_at": "2026-09-07T00:00:00+00:00",
                        "finished_at": "2026-09-07T00:00:10+00:00",
                        "target_fps": 15.0,
                        "files": frozen_files,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return plan_path, capture_path, media


def test_controlled_review_selection_strips_forbidden_capture_files(tmp_path: Path) -> None:
    plan_path, capture_path, _media = _write_capture(tmp_path)
    output = tmp_path / "selection.json"

    selection = build_controlled_review_selection(
        acceptance_plan_path=plan_path,
        capture_manifest_path=capture_path,
        output_path=output,
    )

    files = selection["selected_media"][0]["files"]
    assert set(files) == {"camera_a.mp4", "camera_b.mp4", "timing.jsonl"}
    assert selection["acceptance_plan"]["sha256"] == _sha(plan_path.read_bytes())
    assert selection["controlled_capture"]["capture_manifest_sha256"] == _sha(
        capture_path.read_bytes()
    )
    serialized = output.read_text(encoding="utf-8")
    assert "samples.jsonl" not in serialized
    assert "manifest.json" not in serialized


def test_truth_template_starts_unfrozen_and_bound_to_selection(tmp_path: Path) -> None:
    plan_path, capture_path, _media = _write_capture(tmp_path)
    selection_path = tmp_path / "selection.json"
    build_controlled_review_selection(
        acceptance_plan_path=plan_path,
        capture_manifest_path=capture_path,
        output_path=selection_path,
    )

    template = build_truth_template(selection_path, tmp_path / "truth.json")

    assert template["acceptance_plan_id"] == "controlled-v6"
    assert template["capture_id"] == "capture-1"
    assert template["frozen_before_candidate_replay"] is False
    assert template["candidate_blind_review"] is False
    assert template["review_passes_completed"] == 0
    assert template["completed_bouts"] == []
    assert template["completed_repetitions_by_bout"] == {}


def test_blind_media_materialization_contains_only_review_inputs(tmp_path: Path) -> None:
    plan_path, capture_path, media = _write_capture(tmp_path)
    selection_path = tmp_path / "selection.json"
    selection = build_controlled_review_selection(
        acceptance_plan_path=plan_path,
        capture_manifest_path=capture_path,
        output_path=selection_path,
    )
    output = tmp_path / "blind-media"

    verification = materialize_blind_media(
        selection,
        media_root=media,
        output_root=output,
    )

    assert verification["passed"] is True
    assert {path.name for path in (output / "s1").iterdir()} == {
        "camera_a.mp4",
        "camera_b.mp4",
        "timing.jsonl",
    }


def test_controlled_review_selection_rejects_nonblind_manifest(tmp_path: Path) -> None:
    plan_path, capture_path, _media = _write_capture(tmp_path)
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    capture["review_inputs_only"].append("samples.jsonl")
    capture_path.write_text(json.dumps(capture), encoding="utf-8")

    with pytest.raises(RuntimeError, match="blind-review boundary"):
        build_controlled_review_selection(
            acceptance_plan_path=plan_path,
            capture_manifest_path=capture_path,
            output_path=tmp_path / "selection.json",
        )


def test_controlled_review_selection_rejects_capture_from_different_plan(tmp_path: Path) -> None:
    plan_path, capture_path, _media = _write_capture(tmp_path)
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    capture["acceptance_plan_sha256"] = "0" * 64
    capture_path.write_text(json.dumps(capture), encoding="utf-8")

    with pytest.raises(RuntimeError, match="acceptance-plan bytes"):
        build_controlled_review_selection(
            acceptance_plan_path=plan_path,
            capture_manifest_path=capture_path,
            output_path=tmp_path / "selection.json",
        )


def test_controlled_review_selection_rejects_different_deployed_runtime(tmp_path: Path) -> None:
    plan_path, capture_path, _media = _write_capture(tmp_path)
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    capture["deployed_dependencies"]["production_config"]["sha256"] = "b" * 64
    capture_path.write_text(json.dumps(capture), encoding="utf-8")

    with pytest.raises(RuntimeError, match="deployed dependency SHA256 mismatch"):
        build_controlled_review_selection(
            acceptance_plan_path=plan_path,
            capture_manifest_path=capture_path,
            output_path=tmp_path / "selection.json",
        )
