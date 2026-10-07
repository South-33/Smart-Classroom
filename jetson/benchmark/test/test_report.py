from pathlib import Path

import jetson.benchmark.report as report


def test_recording_policy_reads_effective_preflight_settings(tmp_path: Path) -> None:
    assert report._recording_policy(tmp_path) is None
    (tmp_path / "recording-preflight.json").write_text(
        '{"free_bytes": 99, "settings": {"event_fps": 9, '
        '"origins": {"event_fps": "environment:SMARTCAMPUS_RECORDING_EVENT_FPS"}}}',
        encoding="utf-8",
    )

    assert report._recording_policy(tmp_path) == {
        "event_fps": 9,
        "origins": {
            "event_fps": "environment:SMARTCAMPUS_RECORDING_EVENT_FPS"
        },
    }


def test_compare_reports_recording_policy_change_without_rejecting_trial(
    monkeypatch,
) -> None:
    common = {
        "scenario_sha256": "same",
        "coverage_complete": True,
        "provenance": {
            "complete": True,
            "source": {"digest_sha256": "source"},
            "artifacts": {"digest_sha256": "artifacts"},
        },
        "scope": "full-device synthetic scene",
        "semantic_replacements": [],
        "omitted": [],
        "added_costs": [],
        "settings": {"recording": {"event_fps": 15}},
        "service_settings": {},
        "software": {},
        "phases": {},
    }
    reference = {**common, "run": "reference", "recording_policy": {"event_fps": 15}}
    candidate = {**common, "run": "candidate", "recording_policy": {"event_fps": 9}}

    monkeypatch.setattr(
        report,
        "summarize",
        lambda root: (
            reference if root.name == "reference" else candidate,
            [],
            [],
        ),
    )

    comparison = report.compare_runs(Path("reference"), Path("candidate"))

    assert comparison["comparable"]
    assert comparison["changed_inputs"]["recording_policy"] == {
        "reference": {"event_fps": 15},
        "candidate": {"event_fps": 9},
    }
