import json

import pytest
import torch

from pipeline.passage.experiment.local_motion_transfer.fine_motion_gate import (
    _load_frozen, score,
)


def test_gate_cannot_overwrite_a_previous_result(tmp_path):
    out = tmp_path / "receipt.json"
    out.write_text("old", encoding="utf-8")
    with pytest.raises(FileExistsError, match="immutable"):
        score(tmp_path / "absent-plan", tmp_path / "absent-source",
              tmp_path / "coarse", tmp_path / "fine", tmp_path / "model", out)


def test_invalid_candidate_does_not_open_rgb(tmp_path):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"cases": []}), encoding="utf-8")
    stem = tmp_path / "model"
    stem.with_suffix(".json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="not frozen"):
        _load_frozen(stem, plan, torch.device("cpu"))
