from __future__ import annotations

import pytest


def test_real_supervision_is_not_an_active_training_option():
    from smartcampus.passage.training.train import main

    with pytest.raises(SystemExit) as error:
        main(["--installed-development-manifest", "real.json"])
    assert error.value.code == 2
