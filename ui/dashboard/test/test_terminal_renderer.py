from __future__ import annotations

import sys

from ui.dashboard.terminal import app as terminal_app


def test_terminal_renderer_defaults_to_gl_with_raster_fallback_available(
    monkeypatch,
) -> None:
    monkeypatch.delenv("SMARTCAMPUS_TERMINAL_RENDERER", raising=False)
    monkeypatch.setattr(sys, "argv", ["smartcampus-terminal"])

    args = terminal_app.parse_args()

    assert args.renderer == "gl"
    assert terminal_app.TerminalView is not None
    assert terminal_app.OpenGLTerminalView is not None


def test_terminal_renderer_environment_can_force_raster(monkeypatch) -> None:
    monkeypatch.setenv("SMARTCAMPUS_TERMINAL_RENDERER", "raster")
    monkeypatch.setattr(sys, "argv", ["smartcampus-terminal"])

    args = terminal_app.parse_args()

    assert args.renderer == "raster"
