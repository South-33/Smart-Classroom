"""Never read reserved RGB when the count model lacks a valid freeze."""

from pathlib import Path

import pytest

from pipeline.passage.experiment.local_motion_transfer.count_stream_gate import score


def test_missing_immutable_result_is_checked_before_opening_any_source(tmp_path):
    receipt = tmp_path / "result.json"
    receipt.write_text("previous final result", encoding="utf-8")
    with pytest.raises(FileExistsError, match="immutable"):
        score(Path("missing-plan"), Path("missing-source"), tmp_path / "absent",
              Path("missing-model"), receipt)
