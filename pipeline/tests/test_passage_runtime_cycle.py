from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from smartcampus.continuity import ContinuityOwner, ContinuityStream
from smartcampus.passage.runtime_cycle import PassageCycleStream, service_passage_cycle
from smartcampus.types import PersonTrack


def _snapshot(track_id: int, *, accepted: bool) -> SimpleNamespace:
    return SimpleNamespace(
        track_id=track_id,
        timestamp_ms=1000.0 + track_id,
        frame_index=track_id,
        bbox=(10, 20, 30, 60),
        is_known=accepted,
        decision_status="accepted" if accepted else "unknown",
        decision_label="Alice" if accepted else None,
    )


def test_shared_passage_cycle_bounds_personvit_and_builds_v30_tracks() -> None:
    class Decision:
        def __init__(self, tier: float) -> None:
            self.priority = (tier, 0.0)

    class FakeRuntime:
        max_embed_batch = 1

        def __init__(self) -> None:
            self.recorded = None
            self.observed = None
            self.retained = None

        def embedding_schedule_decision(self, slot_id, track_id, timestamp_ms, **kwargs):
            return Decision(0.0 if slot_id == "B" else 1.0)

        def record_embedding_batch(self, decisions, *, eligible_count):
            self.recorded = (list(decisions), eligible_count)

        def observe_cycle(self, tracks, *, timestamp_ms, observed_slots):
            self.observed = (list(tracks), timestamp_ms, set(observed_slots))
            return ()

        def retain_identity_links(self, active_keys, *, timestamp_ms, observed_slots):
            self.retained = (set(active_keys), timestamp_ms, set(observed_slots))

    class FakePersonViT:
        last_inference_ms = 0.75

        @staticmethod
        def crop(frame, bbox):
            return (frame, bbox)

        def embed_crops(self, crops):
            assert len(crops) == 1
            self.last_inference_ms = 0.75
            return [np.array([1.0, 0.0], dtype=np.float32)]

    runtime = FakeRuntime()
    streams = [
        PassageCycleStream(
            slot_id="A",
            camera_role="inside",
            frame=np.zeros((100, 100, 3), dtype=np.uint8),
            snapshots=(_snapshot(1, accepted=True),),
            captured_at=1.0,
        ),
        PassageCycleStream(
            slot_id="B",
            camera_role="outside",
            frame=np.zeros((100, 100, 3), dtype=np.uint8),
            snapshots=(_snapshot(2, accepted=False),),
            captured_at=1.1,
        ),
    ]

    continuity = ContinuityOwner(run_id="cycle-test")
    continuity.observe(
        (
            ContinuityStream(
                slot_id="A",
                camera_role="inside",
                frame_index=1,
                timestamp_ms=1001.0,
                frame_size=(100, 100),
                tracks=(
                    PersonTrack(
                        track_id=1,
                        bbox=(10, 20, 30, 60),
                        confidence=0.9,
                    ),
                ),
            ),
            ContinuityStream(
                slot_id="B",
                camera_role="outside",
                frame_index=2,
                timestamp_ms=1002.0,
                frame_size=(100, 100),
                tracks=(
                    PersonTrack(
                        track_id=2,
                        bbox=(10, 20, 30, 60),
                        confidence=0.9,
                    ),
                ),
            ),
        )
    )
    inside_id = continuity.continuity_id_for_raw("A", 1)
    assert inside_id is not None
    assert continuity.record_body_embedding(
        inside_id,
        timestamp_ms=1001.0,
        embedding=np.array([1.0, 0.0], dtype=np.float32),
    )

    result = service_passage_cycle(
        runtime,
        FakePersonViT(),
        streams,
        continuity=continuity,
    )

    assert result.personvit_batch_size == 1
    assert result.personvit_eligible_count == 2
    assert result.personvit_ms == 0.75
    assert result.shared_body_embeddings_published == 1
    assert runtime.recorded is not None and runtime.recorded[1] == 2
    tracks, timestamp_ms, observed_slots = runtime.observed
    assert timestamp_ms == 1100.0
    assert observed_slots == {"A", "B"}
    assert [(track.slot_id, track.raw_track_id) for track in tracks] == [("A", 1), ("B", 2)]
    assert tracks[0].identity_label == "Alice"
    assert tracks[0].embedding is None
    assert tracks[1].identity_label is None
    assert tracks[1].embedding is not None
    assert runtime.retained[0] == {("A", 1), ("B", 2)}
    shared_relations = continuity.body_relations(timestamp_ms=1100.0)
    assert len(shared_relations) == 1
    assert shared_relations[0].similarity == 1.0
