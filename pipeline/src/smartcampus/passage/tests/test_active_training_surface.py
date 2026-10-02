from __future__ import annotations

from types import SimpleNamespace

import pytest

from smartcampus.passage.training import __main__ as cli


def test_real_supervision_is_not_an_active_training_option():
    from smartcampus.passage.training.scene_crossing import main

    with pytest.raises(SystemExit) as error:
        main(["--installed-development-manifest", "real.json"])
    assert error.value.code == 2


def test_public_passage_cli_is_small_and_product_oriented(capsys):
    with pytest.raises(SystemExit) as error:
        cli.main(["--help"])
    assert error.value.code == 0
    output = capsys.readouterr().out
    assert "{status,bench,train}" in output
    for command in ("status", "bench", "train"):
        assert command in output
    for retired in ("research", "authorize-train", "reconstruct", "train-cardinality"):
        assert retired not in output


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
        (".installed_benchmark", "smartcampus.passage.training"),
        (".scene_crossing", "smartcampus.passage.training"),
    ]
    assert forwarded == [["--audit"], ["--help"]]


def test_review_and_label_use_video_harness_without_model_import(monkeypatch):
    imported = []
    video_calls = []
    monkeypatch.setattr(cli, "import_module", lambda *args, **kwargs: imported.append((args, kwargs)))
    monkeypatch.setattr(cli, "_run_video", video_calls.append)

    cli.main(["review", "catalog", "--root", "recordings"])
    cli.main(["label", "--review", "r.json", "--output", "truth.json"])

    assert imported == []
    assert video_calls == [
        ["catalog", "--root", "recordings"],
        ["promote-passage", "--review", "r.json", "--output", "truth.json"],
    ]


def test_video_uses_video_native_harness_without_model_import(monkeypatch):
    imported = []
    calls = []
    monkeypatch.setattr(cli, "import_module", lambda *args, **kwargs: imported.append((args, kwargs)))
    monkeypatch.setattr(cli, "_run_video_native", calls.append)

    cli.main(["video", "inventory", "--root", "output/passage/video_reviews"])

    assert imported == []
    assert calls == [["inventory", "--root", "output/passage/video_reviews"]]
