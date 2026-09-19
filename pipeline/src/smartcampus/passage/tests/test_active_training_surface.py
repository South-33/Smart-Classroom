from __future__ import annotations

from pathlib import Path
import pytest


TRAINING_ROOT = Path(__file__).parents[1] / "training"
ALLOWED_COMPATIBILITY_SEAMS = {"worlds.py", "timing.py"}
LEGACY_NAMESPACE = "pipeline.validation.experiments.passage_research"


def test_active_training_only_uses_declared_legacy_compatibility_seams() -> None:
    offenders: list[str] = []
    for path in TRAINING_ROOT.glob("*.py"):
        if path.name in ALLOWED_COMPATIBILITY_SEAMS:
            continue
        if LEGACY_NAMESPACE in path.read_text(encoding="utf-8"):
            offenders.append(path.name)

    assert offenders == []


def test_compatibility_seams_explain_how_to_migrate_them() -> None:
    for name in ALLOWED_COMPATIBILITY_SEAMS:
        text = (TRAINING_ROOT / name).read_text(encoding="utf-8")
        assert "legacy" in text.lower()
        assert "migrate" in text.lower()


def test_real_supervision_is_not_an_active_training_option():
    from smartcampus.passage.training.train import main

    with pytest.raises(SystemExit) as error:
        main(["--installed-development-manifest", "real.json"])
    assert error.value.code == 2
