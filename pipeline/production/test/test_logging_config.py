from __future__ import annotations

from types import SimpleNamespace

from pipeline.production import logging_config


def test_preload_onnxruntime_keeps_native_errors_but_suppresses_later_warnings(monkeypatch) -> None:
    severities: list[int] = []
    fake_ort = SimpleNamespace(
        set_default_logger_severity=lambda value: severities.append(value),
    )
    monkeypatch.setattr(
        logging_config.importlib,
        "import_module",
        lambda name: fake_ort if name == "onnxruntime" else None,
    )

    loaded = logging_config.preload_onnxruntime()

    assert loaded is fake_ort
    assert severities == [3]
