from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import numpy as np
import pytest

from smartcampus.passage.logic import HandoffZone
from smartcampus.passage.v30_profile import V30_CANDIDATE_ID, V30_MODEL_SHA256
from smartcampus.passage.v30_runtime import V30PassageRuntime, V30Track

from pipeline.validation.experiments.passage_research.controlled_v30_replay import (
    _selected_embedding_keys,
    production_v30_runtime_config,
    replay_unit_v30,
    validate_v30_candidate_binding,
)
from pipeline.validation.experiments.passage_research.real_recording_candidate_replay import (
    ReplayUnit,
    Session,
)
from pipeline.validation.experiments.passage_research.real_recording_v8_replay import (
    _embedding_key,
)


def _zones() -> dict[str, HandoffZone]:
    return {
        "inside": HandoffZone(0.0, 1.0, 0.0, 1.05, 0.0),
        "outside": HandoffZone(0.0, 1.0, 0.0, 1.05, 0.0),
    }


def _track(track_id: int, timestamp_ms: float) -> dict:
    return {
        "track_id": track_id,
        "frame_index": int(round(timestamp_ms)),
        "timestamp_ms": timestamp_ms,
        "bbox": [700, 300, 1100, 1060],
        "pose_keypoints": None,
        "doorway_recording_relevant": True,
        "is_known": False,
        "decision_status": "unknown",
        "decision_label": None,
    }


def _cycle(sample_index: int, timestamp_ms: float, tracks: list[dict]):
    from types import SimpleNamespace

    return SimpleNamespace(
        session_id="s1",
        sample_index=sample_index,
        row={
            "tracks": {
                "A": {
                    "matched": True,
                    "frame_size": [1920, 1080],
                    "tracks": tracks,
                },
                "B": {
                    "matched": True,
                    "frame_size": [1920, 1080],
                    "tracks": [],
                },
            }
        },
    )


def test_v30_scheduler_obeys_100ms_embedding_cadence() -> None:
    runtime = V30PassageRuntime(zones=_zones(), shadow_only=False, run_id="test")
    vector = np.ones(384, dtype=np.float32)
    vector /= np.linalg.norm(vector)

    first = _cycle(0, 1000.0, [_track(1, 1000.0)])
    selected, due = _selected_embedding_keys(runtime, first)
    assert due == 1
    assert [int(item[1]["track_id"]) for item in selected] == [1]
    runtime.observe_cycle(
        [
            V30Track(
                slot_id="A",
                camera_role="inside",
                raw_track_id=1,
                timestamp_ms=1000.0,
                frame_index=1,
                bbox=(700, 300, 1100, 1060),
                frame_size=(1920, 1080),
                embedding=vector,
            )
        ],
        timestamp_ms=1000.0,
        observed_slots={"A", "B"},
    )

    not_due = _cycle(1, 1066.667, [_track(1, 1066.667)])
    selected, due = _selected_embedding_keys(runtime, not_due)
    assert due == 0
    assert selected == []

    due_again = _cycle(2, 1133.334, [_track(1, 1133.334)])
    selected, due = _selected_embedding_keys(runtime, due_again)
    assert due == 1
    assert [int(item[1]["track_id"]) for item in selected] == [1]


def test_v30_runtime_research_profile_is_explicit_and_does_not_mutate_production() -> None:
    from copy import deepcopy
    from smartcampus.passage.production_profile import (
        PRODUCTION_PASSAGE_CANDIDATE_ID,
        PRODUCTION_PASSAGE_PROFILE_SHA256,
    )
    from smartcampus.passage.v30_profile import V30_PROFILE

    profile = deepcopy(V30_PROFILE)
    profile["physical_entry_gate"]["appearance_override_physical_threshold"] = 0.85
    historical_threshold = V30_PROFILE["physical_entry_gate"].get(
        "appearance_override_physical_threshold"
    )

    research = V30PassageRuntime(
        zones=_zones(),
        shadow_only=False,
        run_id="research-test",
        research_profile=profile,
        research_candidate_id="research-v31",
    )
    production = V30PassageRuntime(zones=_zones(), shadow_only=False, run_id="production-test")

    assert research.candidate_id == "research-v31"
    assert research.snapshot()["profile_sha256"] is None
    assert research.reconciler.physical_entry_gate_appearance_override_threshold == 0.85
    assert production.candidate_id == PRODUCTION_PASSAGE_CANDIDATE_ID
    assert production.snapshot()["profile_sha256"] == PRODUCTION_PASSAGE_PROFILE_SHA256
    assert (
        production.reconciler.physical_entry_gate_appearance_override_threshold
        == 0.85
    )
    assert (
        V30_PROFILE["physical_entry_gate"].get("appearance_override_physical_threshold")
        == historical_threshold
    )

    with pytest.raises(ValueError, match="supplied together"):
        V30PassageRuntime(
            zones=_zones(),
            shadow_only=False,
            research_profile=profile,
        )


def test_v30_scheduler_mirrors_production_batch_cap_and_order() -> None:
    runtime = V30PassageRuntime(zones=_zones(), shadow_only=False, run_id="test")
    cycle = _cycle(0, 1000.0, [_track(track_id, 1000.0) for track_id in range(10)])

    selected, due = _selected_embedding_keys(runtime, cycle)

    assert due == 10
    assert runtime.max_embed_batch == 8
    assert [int(item[1]["track_id"]) for item in selected] == list(range(8))


def test_v30_runtime_expires_old_appearance_gallery_entries() -> None:
    runtime = V30PassageRuntime(zones=_zones(), shadow_only=False, run_id="test")
    first = np.zeros(384, dtype=np.float32)
    first[0] = 1.0
    second = np.zeros(384, dtype=np.float32)
    second[1] = 1.0

    key = ("A", 2_000_001)
    runtime._append_gallery(key, 1_000.0, first)
    runtime._append_gallery(key, 5_000.0, second)
    assert len(runtime.galleries[key]) == 2

    runtime._prune(11_001.0)
    assert len(runtime.galleries[key]) == 1
    assert np.array_equal(runtime.galleries[key][0], second)

    runtime._prune(15_001.0)
    assert key not in runtime.galleries
    assert key not in runtime.gallery_entries


def test_v30_runtime_timestamp_history_stays_bounded() -> None:
    runtime = V30PassageRuntime(zones=_zones(), shadow_only=False, run_id="test")
    vector = np.ones(384, dtype=np.float32)
    vector /= np.linalg.norm(vector)

    for frame_index in range(1_200):
        timestamp_ms = frame_index * (1000.0 / 30.0)
        runtime.observe_cycle(
            [
                V30Track(
                    slot_id="A",
                    camera_role="inside",
                    raw_track_id=1,
                    timestamp_ms=timestamp_ms,
                    frame_index=frame_index,
                    bbox=(700, 300, 1100, 1060),
                    frame_size=(1920, 1080),
                    embedding=vector if frame_index % 3 == 0 else None,
                )
            ],
            timestamp_ms=timestamp_ms,
            observed_slots={"A", "B"},
        )

    # Ten seconds of 30 FPS history plus one boundary row is enough for every
    # timestamp-indexed mapping. Long process uptime must not grow these maps.
    assert len(runtime.stable_raw_at_timestamp) <= 302
    assert len(runtime.raw_stable_at_timestamp) <= 302
    assert len(runtime.generation_at_timestamp) <= 302
    assert len(runtime.observation_payloads) <= 62
    assert len(runtime.galleries) <= 2


def test_replay_unit_requires_cache_only_when_embedding_is_due(tmp_path: Path) -> None:
    session_path = tmp_path / "s1"
    session_path.mkdir()
    start = datetime(2026, 9, 7, tzinfo=timezone.utc)
    timestamps = [1000.0, 1066.667, 1133.334]
    rows = []
    for index, timestamp_ms in enumerate(timestamps):
        captured_ns = int(round(timestamp_ms * 1_000_000.0))
        rows.append(
            {
                "sample_index": index,
                "A": {"frame_index": index, "captured_at_ns": captured_ns},
                "B": {"frame_index": index, "captured_at_ns": captured_ns},
                "tracks": {
                    "A": {
                        "matched": True,
                        "frame_size": [1920, 1080],
                        "tracks": [_track(1, timestamp_ms)],
                    },
                    "B": {
                        "matched": True,
                        "frame_size": [1920, 1080],
                        "tracks": [],
                    },
                },
            }
        )
    (session_path / "samples.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )
    session = Session(
        session_id="s1",
        path=session_path,
        manifest={"target_fps": 15.0},
        group_id="g1",
        started_at=start,
        finished_at=start + timedelta(seconds=1),
        fps=15.0,
    )
    unit = ReplayUnit(
        unit_id="u1",
        group_id="g1",
        window_start=start,
        window_end=start + timedelta(seconds=1),
        positive_truth_ids=(),
        negative_session_ids=("s1",),
    )
    vector = np.ones(384, dtype=np.float32)
    vector /= np.linalg.norm(vector)
    cache = {
        _embedding_key("s1", 0, "A", 1, timestamps[0]): vector,
        _embedding_key("s1", 2, "A", 1, timestamps[2]): vector,
    }

    report = replay_unit_v30(
        unit,
        group_sessions=[session],
        replay_plan={
            "replay_scoring": {"maximum_allowed_clock_offset_span_ms": 250.0}
        },
        runtime_config={
            "zones": _zones(),
            "shadow_only": False,
            "candidate_id": V30_CANDIDATE_ID,
            "model_sha256": V30_MODEL_SHA256,
        },
        embedding_cache=cache,
    )

    assert report["replay_implementation"] == "production_v30_runtime_saved_track_observations"
    assert report["cycle_count"] == 3
    assert report["embedding_schedule"]["interval_ms"] == pytest.approx(100.0)
    assert report["embedding_schedule"]["due_total"] == 2
    assert report["embedding_schedule"]["selected_total"] == 2
    assert report["embedding_schedule"]["cache_hits"] == 2


def test_frozen_v30_binding_requires_explicit_passage_enabled_config(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="production passage is disabled"):
        production_v30_runtime_config(Path("config.json"))

    payload = json.loads(Path("config.json").read_text(encoding="utf-8"))
    payload["passage"]["enabled"] = True
    payload["passage"]["shadow_only"] = False
    # Frozen V30/V32 explicitly owns PersonViT when replayed. Root production
    # keeps learned ReID off, so historical passage tests must opt into both.
    payload["body_reid"]["enabled"] = True
    fallback_config = tmp_path / "v30-fallback-config.json"
    fallback_config.write_text(json.dumps(payload), encoding="utf-8")

    runtime_config = production_v30_runtime_config(fallback_config)
    assert runtime_config["candidate_id"] == V30_CANDIDATE_ID
    assert runtime_config["model_sha256"] == V30_MODEL_SHA256
    assert set(runtime_config["zones"]) == {"inside", "outside"}

    validate_v30_candidate_binding(
        {
            "candidate_id": V30_CANDIDATE_ID,
            "local_appearance": {"model_sha256": V30_MODEL_SHA256},
        }
    )
    with pytest.raises(RuntimeError, match="not production V30"):
        validate_v30_candidate_binding({"candidate_id": "v20"})
