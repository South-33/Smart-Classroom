from __future__ import annotations

import sys

from ui.dashboard.terminal import app as terminal_app


def test_terminal_renderer_environment_can_select_gl_for_diagnosis(monkeypatch) -> None:
    monkeypatch.setenv("SMARTCAMPUS_TERMINAL_RENDERER", "gl")
    monkeypatch.setattr(sys, "argv", ["smartcampus-terminal"])

    args = terminal_app.parse_args()

    assert args.renderer == "gl"
