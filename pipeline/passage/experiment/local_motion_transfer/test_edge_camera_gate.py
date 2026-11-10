import json

import pytest
import torch

from pipeline.passage.experiment.local_motion_transfer.edge_camera_gate import (
    _frozen_candidate, score,
)


def test_weight_source_cannot_be_changed_after_fit(tmp_path):
    changed_plan = tmp_path / "changed.json"
    changed_plan.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="not frozen"):
        _frozen_candidate(changed_plan, torch.device("cpu"))


def test_independent_evaluation_is_immutable(tmp_path):
    output = tmp_path / "existing.json"
    output.write_text(json.dumps({"already_scored": True}), encoding="utf-8")
    with pytest.raises(FileExistsError):
        score(tmp_path / "plan", tmp_path / "source",
              tmp_path / "coarse", tmp_path / "fine", output)
