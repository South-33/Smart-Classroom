"""Never open a reserved clip without a model and source freeze."""

from pathlib import Path

import pytest
import torch

from pipeline.passage.experiment.local_motion_transfer.quiet_burst_gate import (
    _load_candidate, score,
)


def test_result_cannot_be_overwritten_even_when_inputs_are_missing(tmp_path):
    output = tmp_path/"existing.json"
    output.write_text("frozen", encoding="utf-8")
    with pytest.raises(FileExistsError, match="already exists"):
        score(Path("missing-plan"), Path("missing-RGB"), tmp_path,
              tmp_path/"missing-model", output)


def test_unfrozen_candidate_metadata_never_loads_model_weights(tmp_path):
    stem = tmp_path/"candidate"
    stem.with_suffix(".json").write_text("{}", encoding="utf-8")
    plan = tmp_path/"plan.json"
    plan.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="not independently frozen"):
        _load_candidate(stem, plan, torch.device("cpu"))
