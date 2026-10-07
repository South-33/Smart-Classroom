from __future__ import annotations

from types import SimpleNamespace

import pytest

from pipeline.passage.training import __main__ as cli


def test_real_supervision_is_not_an_active_training_option():
    from pipeline.passage.training.scene_crossing import main

    with pytest.raises(SystemExit) as error:
        main(["--installed-development-manifest", "real.json"])
    assert error.value.code == 2




def test_bench_and_train_lazy_import_only_requested_module(monkeypatch):
    calls = []
    forwarded = []

    def load(name, *, package):
        calls.append((name, package))
        return SimpleNamespace(main=forwarded.append)

    monkeypatch.setattr(cli, "import_module", load)
    cli.main(["bench", "--audit"])
    cli.main(["train", "--help"])
    assert calls == [
        (".installed_benchmark", "pipeline.passage.training"),
        (".scene_crossing", "pipeline.passage.training"),
    ]
    assert forwarded == [["--audit"], ["--help"]]
