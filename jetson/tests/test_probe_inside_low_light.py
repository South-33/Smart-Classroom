from __future__ import annotations

import pytest

from jetson.services.probe_inside_low_light import (
    SignalPolicy,
    _restore_engine_health,
    _signal_policy,
    assert_probe_window,
    choose_smallest_observable_shutter,
    summarize_signal_samples,
)


POLICY = SignalPolicy(
    minimum_luma=24.0,
    minimum_contrast=16.0,
    maximum_consecutive_insufficient_frames=2,
)


def _status(
    *,
    active: bool = False,
    next_seconds: float | None = 300.0,
    interval_seconds: float = 900.0,
) -> dict:
    return {
        "validation_audit": {
            "active": active,
            "next_seconds": next_seconds,
            "interval_seconds": interval_seconds,
            "missed_count": 0,
            "reset_count": 0,
            "schedule_persisted": True,
        }
    }


def test_probe_guard_requires_idle_audit_and_margin() -> None:
    assert assert_probe_window(
        _status(next_seconds=240), minimum_audit_margin_seconds=180
    )["next_seconds"] == 240
    assert (
        assert_probe_window(
            _status(next_seconds=None, interval_seconds=0),
            minimum_audit_margin_seconds=180,
        )["guard_state"]
        == "audit_schedule_paused"
    )

    with pytest.raises(RuntimeError, match="audit is active"):
        assert_probe_window(_status(active=True), minimum_audit_margin_seconds=180)
    with pytest.raises(RuntimeError, match="too close"):
        assert_probe_window(
            _status(next_seconds=179.9), minimum_audit_margin_seconds=180
        )
    with pytest.raises(RuntimeError, match="did not publish"):
        assert_probe_window(
            _status(next_seconds=None, interval_seconds=900),
            minimum_audit_margin_seconds=180,
        )


def test_probe_guard_reads_public_flat_schedule_reset_counter() -> None:
    flat = {
        "validation_audit_active": False,
        "next_validation_audit_seconds": None,
        "validation_audit_interval_seconds": 0.0,
        "validation_audit_missed_count": 4,
        "validation_audit_schedule_reset_count": 7,
        "validation_audit_schedule_persisted": True,
    }

    audit = assert_probe_window(flat, minimum_audit_margin_seconds=180)

    assert audit["missed_count"] == 4
    assert audit["reset_count"] == 7
    assert audit["guard_state"] == "audit_schedule_paused"


def test_signal_summary_uses_same_consecutive_resume_rule_as_saved_media() -> None:
    samples = [
        (25.0, 8.0),
        (23.0, 8.0),
        (23.0, 8.0),
        (25.0, 8.0),
    ]
    row = summarize_signal_samples(
        requested_shutter=225,
        readback_shutter=225,
        readback_gain=100,
        samples=samples,
        timestamps=[0.0, 0.033, 0.066, 0.099],
        policy=POLICY,
    )

    assert row["signal_sufficient_frame_count"] == 2
    assert row["longest_consecutive_insufficient_frames"] == 2
    assert row["sample_observable_for_absence"] is True

    failed = summarize_signal_samples(
        requested_shutter=200,
        readback_shutter=200,
        readback_gain=100,
        samples=[(23.0, 8.0)] * 3,
        timestamps=[0.0, 0.033, 0.066],
        policy=POLICY,
    )
    assert failed["longest_consecutive_insufficient_frames"] == 3
    assert failed["sample_observable_for_absence"] is False


def test_smallest_observable_shutter_also_requires_fresh_frame_rate() -> None:
    rows = [
        {"readback_shutter": 200, "sample_observable_for_absence": False, "fresh_fps": 30.0},
        {"readback_shutter": 225, "sample_observable_for_absence": True, "fresh_fps": 28.5},
        {"readback_shutter": 250, "sample_observable_for_absence": True, "fresh_fps": 29.9},
        {"readback_shutter": 313, "sample_observable_for_absence": True, "fresh_fps": 29.8},
    ]

    assert choose_smallest_observable_shutter(rows, minimum_fresh_fps=29.0) == 250


def test_probe_signal_policy_loads_production_engine_gate() -> None:
    policy = _signal_policy()

    assert policy.minimum_luma == 24.0
    assert policy.minimum_contrast == 16.0
    assert policy.maximum_consecutive_insufficient_frames == 2


def test_engine_restore_retries_once_after_degraded_restart(monkeypatch: pytest.MonkeyPatch) -> None:
    actions: list[tuple[str, str]] = []
    checks = iter([(False, "AdaFace runtime is pytorch"), (True, "Production runtime: PASS")])
    monkeypatch.setattr(
        "jetson.services.probe_inside_low_light._service_active",
        lambda _name: True,
    )
    monkeypatch.setattr(
        "jetson.services.probe_inside_low_light._service_action",
        lambda action, name: actions.append((action, name)),
    )
    monkeypatch.setattr(
        "jetson.services.probe_inside_low_light._check_production_runtime",
        lambda *, wait_seconds: next(checks),
    )
    monkeypatch.setattr(
        "jetson.services.probe_inside_low_light._verify_live_passage_profile",
        lambda: {
            "candidate_id": "production",
            "profile_sha256": "sha",
            "mode": "v32_personvit",
        },
    )

    result = _restore_engine_health(wait_seconds=45.0)

    assert result["attempts"] == 2
    assert result["recovery_restart"] is True
    assert result["passage_profile"]["mode"] == "v32_personvit"
    assert actions == [("restart", "smartcampus-engine.service")]


def test_engine_restore_retries_when_runtime_is_healthy_but_passage_profile_is_wrong(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    actions: list[tuple[str, str]] = []
    profiles = iter(
        [
            RuntimeError("restored passage candidate mismatch"),
            {
                "candidate_id": "production",
                "profile_sha256": "sha",
                "mode": "v32_personvit",
            },
        ]
    )
    monkeypatch.setattr(
        "jetson.services.probe_inside_low_light._service_active", lambda _name: True
    )
    monkeypatch.setattr(
        "jetson.services.probe_inside_low_light._service_action",
        lambda action, name: actions.append((action, name)),
    )
    monkeypatch.setattr(
        "jetson.services.probe_inside_low_light._check_production_runtime",
        lambda *, wait_seconds: (True, "Production runtime: PASS"),
    )

    def verify():
        value = next(profiles)
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(
        "jetson.services.probe_inside_low_light._verify_live_passage_profile", verify
    )

    result = _restore_engine_health(wait_seconds=45.0)

    assert result["attempts"] == 2
    assert "candidate mismatch" in result["first_failure"]
    assert actions == [("restart", "smartcampus-engine.service")]
