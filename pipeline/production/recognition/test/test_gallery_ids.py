from __future__ import annotations

from pipeline.production.recognition.gallery_ids import candidate_encounter_id


def test_candidate_encounter_id_is_stable_and_backend_scoped() -> None:
    first = candidate_encounter_id("run", "A", 7, 100, "adaface-rgb-v1")
    assert first == candidate_encounter_id("run", "A", 7, 100, "adaface-rgb-v1")
    assert len(first) == 16
    assert first != candidate_encounter_id("run", "A", 7, 101, "adaface-rgb-v1")
    assert first != candidate_encounter_id("run", "B", 7, 100, "adaface-rgb-v1")
    assert first != candidate_encounter_id("run", "A", 7, 100, "adaface-other-v1")


def test_candidate_encounter_id_handles_missing_epoch_without_names() -> None:
    identifier = candidate_encounter_id("private-run", "A", 79, None, "backend-private")
    assert len(identifier) == 16
    assert "private-run" not in identifier
    assert "backend-private" not in identifier
