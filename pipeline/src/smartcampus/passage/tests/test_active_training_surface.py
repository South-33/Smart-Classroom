from __future__ import annotations

import pytest

from smartcampus.passage.training import __main__ as cli


def test_real_supervision_is_not_an_active_training_option():
    from smartcampus.passage.training.train import main

    with pytest.raises(SystemExit) as error:
        main(["--installed-development-manifest", "real.json"])
    assert error.value.code == 2


@pytest.mark.parametrize("args", [[], ["--help"]])
def test_command_discovery_does_not_load_models(monkeypatch, capsys, args):
    def unexpected_import(*args, **kwargs):
        pytest.fail("Command discovery must not import a training/evaluation module")

    monkeypatch.setattr(cli, "import_module", unexpected_import)
    if args:
        with pytest.raises(SystemExit) as error:
            cli.main(args)
        assert error.value.code == 0
    else:
        cli.main(args)
    output = capsys.readouterr().out
    assert "train-scene-crossing" in output
    assert "evaluate-runtime-matrix" in output


@pytest.mark.parametrize("action", cli.COMMANDS)
def test_domain_arguments_are_forwarded_to_only_the_requested_command(monkeypatch, action):
    from importlib.util import find_spec
    from types import SimpleNamespace

    module_name, _ = cli.COMMANDS[action]
    package = "smartcampus.passage.training"
    assert find_spec(f"{package}.{module_name}") is not None
    calls = []
    forwarded = []

    def load(name, *, package):
        calls.append((name, package))
        return SimpleNamespace(main=forwarded.append)

    monkeypatch.setattr(cli, "import_module", load)
    arguments = ["--help", "--report", "output/a path/report.json"]
    cli.main([action, *arguments])
    assert calls == [(f".{module_name}", package)]
    assert forwarded == [arguments]


def test_status_help_does_not_build_the_synthetic_status(monkeypatch):
    from smartcampus.passage.training import development_status

    def unexpected_build():
        pytest.fail("Status help must not load the synthetic generator")

    monkeypatch.setattr(development_status, "build_status", unexpected_build)
    with pytest.raises(SystemExit) as error:
        cli.main(["status", "--help"])
    assert error.value.code == 0
