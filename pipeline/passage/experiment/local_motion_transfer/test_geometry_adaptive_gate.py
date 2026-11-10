import json

import pytest
import torch

from pipeline.passage.experiment.local_motion_transfer.geometry_adaptive_gate import (
    load_new_models, score,
)


def test_frozen_new_model_rejects_uncommitted_plan(tmp_path):
    plan = tmp_path / "invalid.json"
    plan.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="frozen"):
        load_new_models(plan, torch.device("cpu"))


def test_independent_gate_never_overwrites_result(tmp_path):
    result = tmp_path / "result.json"
    result.write_text(json.dumps({"immutable": True}), encoding="utf-8")
    with pytest.raises(FileExistsError):
        score(tmp_path / "missing-plan", tmp_path / "missing-source",
              tmp_path / "coarse", tmp_path / "fine", result)
