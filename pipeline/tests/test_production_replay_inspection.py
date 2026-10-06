from pipeline.validation.inspect_production_replay import _build_payload, _html


def _pair(pair_index: int, time_ms: float) -> dict[str, object]:
    return {
        "record_type": "pair",
        "pair_index": pair_index,
        "capture_positions": [
            {"frame": pair_index - 1, "time_ms": time_ms},
            {"frame": pair_index - 1, "time_ms": time_ms},
        ],
        "streams": [],
    }


def _identity(
    *,
    stream: int,
    pair_index: int,
    track_id: int,
    label: str,
) -> dict[str, object]:
    return {
        "stream": stream,
        "pair_index": pair_index,
        "track_id": track_id,
        "decision_status": "accepted",
        "decision_label": label,
        "decision_score": 0.82,
    }


def _event() -> dict[str, object]:
    return {
        "event_id": "passage-1",
        "direction": "entry",
        "status": "confirmed",
        "timestamp_ms": 1_000.0,
        "identity_label": None,
        "confidence": 0.9,
        "source": {
            "slot_id": "B",
            "camera_role": "outside",
            "track_id": 15,
            "timestamp_ms": 900.0,
        },
        "arrival": {
            "slot_id": "A",
            "camera_role": "inside",
            "track_id": 16,
            "timestamp_ms": 1_000.0,
        },
    }


def _payload(timeline: list[dict[str, object]]) -> dict[str, object]:
    return _build_payload(
        full_report={
            "identity_outcomes": {"identity_timeline": timeline},
            "input_videos": [
                {"duration_seconds": 2.0},
                {"duration_seconds": 2.0},
            ],
        },
        pair_rows=[_pair(28, 900.0), _pair(29, 966.667), _pair(30, 1_000.0)],
        passage_report={"confirmed_events": [_event()]},
    )


def test_replay_inspector_attaches_one_unique_nearby_accepted_identity() -> None:
    payload = _payload(
        [
            _identity(stream=1, pair_index=28, track_id=11, label="Phanith"),
            _identity(stream=0, pair_index=30, track_id=12, label="Phanith"),
        ]
    )

    event = payload["events"][0]
    assert event["identity_label"] == "Phanith"
    assert event["identity_resolution"]["status"] == "attached"
    assert event["identity_resolution"]["method"] == "unique_nearby_accepted_face"
    assert payload["identity_fusion"]["attached_events"] == 1


def test_replay_inspector_leaves_event_unresolved_when_nearby_faces_conflict() -> None:
    payload = _payload(
        [
            _identity(stream=1, pair_index=28, track_id=11, label="Jane"),
            _identity(stream=0, pair_index=30, track_id=12, label="John"),
        ]
    )

    event = payload["events"][0]
    assert event["identity_label"] is None
    assert event["identity_resolution"]["status"] == "unresolved"
    assert event["identity_resolution"]["candidate_labels"] == ["Jane", "John"]
    assert payload["identity_fusion"]["unresolved_events"] == 1


def test_replay_inspector_coalesces_scrubbing_and_avoids_canvas_reallocation() -> None:
    html = _html(_payload([]), video_a="a.mp4", video_b="b.mp4")

    assert 'preload="auto"' in html
    assert ".videos { display:grid; grid-template-columns:repeat(2,minmax(0,1fr));" in html
    assert "#35d04f" in html and "#ff3b30" in html
    assert "ID: " in html
    assert "fontSize=Math.max(28,sw/52)" in html
    assert "SCRUB_SEEK_INTERVAL_MS=90" in html
    assert "requestAnimationFrame(paintScrubTarget)" in html
    assert "setTimeout(applyScrubSeek,SCRUB_SEEK_INTERVAL_MS)" in html
    assert "if(canvas.width!==w)canvas.width=w" in html
    assert "if(canvas.height!==h)canvas.height=h" in html
    assert "Math.min(window.devicePixelRatio||1,1.5)" in html
    assert "ctx.setTransform(w/sw,0,0,h/sh,0,0)" in html
    assert "PLAYBACK_RATE_LIMIT=0.01" in html
    assert "PLAYBACK_HARD_SEEK_DRIFT=0.35" in html
    assert "setTimeout(done,500)" not in html
    assert "while(true)" not in html
