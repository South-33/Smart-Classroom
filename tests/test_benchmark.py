from __future__ import annotations

from dataclasses import dataclass
import time

import cv2
import numpy as np

from smartcampus.benchmark import BenchmarkCaseRecord, BenchmarkManager, BenchmarkSuiteRecord
from smartcampus.config import load_config_payload
from smartcampus.identity import EnrollmentStore


@dataclass
class FakeRecord:
    job_id: str
    status: str
    output_video_name: str | None
    input_source_name: str


class FakeJobManager:
    def __init__(self) -> None:
        self.records: dict[str, FakeRecord] = {}
        self.calls = 0

    def create_video_job(self, video_path, config, config_payload, enrollment_store):
        self.calls += 1
        record = FakeRecord(
            job_id=f"job-{self.calls}",
            status="completed",
            output_video_name="annotated.mp4",
            input_source_name=video_path.name
        )
        self.records[record.job_id] = record
        return record

    def get(self, job_id: str):
        return self.records.get(job_id)

    def read_events(self, record):
        return [{"direction": "entry"}]

    def get_analysis(self, record):
        return {
            "threshold": 0.5,
            "event_count": 1,
            "event_directions": ["entry"],
            "tracks": [
                {
                    "track_id": 1,
                    "final_label": "South",
                    "final_is_known": True,
                    "usable_samples": 4,
                    "best_candidate_label": "South",
                    "best_candidate_score": 0.81,
                    "first_threshold_timestamp_ms": 300.0
                }
            ]
        }


def create_test_video(path, frame_count: int = 6) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (96, 72))
    try:
        for index in range(frame_count):
            frame = np.full((72, 96, 3), 40 + index * 10, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


def test_event_view_variant_and_suite_matrix(tmp_path) -> None:
    fake_jobs = FakeJobManager()
    manager = BenchmarkManager(tmp_path / "benchmarks", fake_jobs)
    source_video = tmp_path / "source.mp4"
    create_test_video(source_video)

    event = manager.create_event("entry-01", "paired doorway event")
    view = manager.add_view(
        event_id=event["id"],
        source_path=source_video,
        original_name="inside.mp4",
        label="inside main",
        camera_role="inside_cam",
        expected_direction="entry"
    )

    variants = manager.create_variants_for_view(view["id"], ["low-light"])
    assert len(variants) == 1
    assert variants[0]["source_kind"] == "synthetic"

    suite = manager.create_suite(
        name="doorway compare",
        event_ids=[event["id"]],
        preset_ids=["p1", "p2"],
        stress_preset_ids=["low-light"],
        preset_lookup=lambda preset_id: {
            "id": preset_id,
            "label": preset_id.upper(),
            "config": {
                "model": {
                    "preset_id": preset_id,
                    "preset_label": preset_id.upper(),
                    "yolo_model": "yolo11n.pt",
                    "tracker": "bytetrack.yaml",
                    "person_confidence": 0.3,
                    "face_backend": "insightface",
                    "face_det_size": [640, 640],
                    "face_providers": ["CPUExecutionProvider"],
                    "opencv_face_detector": None,
                    "opencv_face_recognizer": None
                },
                "doorway": {"axis": "x", "outside_max": 0.4, "inside_min": 0.6, "stable_frames": 3},
                "face": {
                    "min_face_size": 70,
                    "min_det_score": 0.6,
                    "min_blur_score": 60,
                    "match_threshold": 0.5,
                    "min_track_face_hits": 2,
                    "max_face_checks_per_track": None,
                    "face_check_interval": 3
                }
            }
        },
        config_loader=load_config_payload,
        store_for_config=lambda config: EnrollmentStore([], embedding_backend="insightface-buffalo_l")
    )

    deadline = time.time() + 2.0
    while time.time() < deadline:
        current = manager.get_suite(suite["id"])
        if current is not None and current["status"] in {"completed", "failed"}:
            break
        time.sleep(0.05)

    current = manager.get_suite(suite["id"])
    assert current is not None
    assert current["status"] == "completed"
    assert current["progress"]["total_cases"] == 4
    assert all(case["result"] is not None for case in current["cases"])


def test_case_review_persists(tmp_path) -> None:
    manager = BenchmarkManager(tmp_path / "benchmarks", FakeJobManager())
    event = manager.create_event("entry-02")
    source_video = tmp_path / "source.mp4"
    create_test_video(source_video)
    view = manager.add_view(event["id"], source_video, "inside.mp4", "inside", "inside_cam", "entry")

    manager.suites["suite-1"] = BenchmarkSuiteRecord(
        id="suite-1",
        name="suite",
        event_ids=[event["id"]],
        preset_ids=["p1"],
        stress_preset_ids=[],
        case_ids=["case-1"]
    )
    manager.cases["case-1"] = BenchmarkCaseRecord(
        id="case-1",
        event_id=event["id"],
        view_id=view["id"],
        preset_id="p1",
        preset_label="P1"
    )

    updated = manager.update_case_review("case-1", True, False, True, "good identity, bad direction")

    assert updated["review"]["identity_correct"] is True
    assert updated["review"]["direction_correct"] is False
    assert updated["review"]["usable_for_prod"] is True
