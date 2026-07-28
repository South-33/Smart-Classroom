"""Compatibility entry point for the detached SmartCampus operator client."""
from __future__ import annotations

from pathlib import Path

from .edge.operator import run_operator


ROOT_DIR = Path(__file__).resolve().parents[2]


def resolve_desktop_config_path(value: str | Path | None = None) -> Path:
    """Resolve the production config used by command-line compatibility tools."""
    return (
        ROOT_DIR / ".codex" / "jetson_production_config.json"
        if value is None
        else Path(value).expanduser().resolve()
    )


def main() -> None:
    raise SystemExit(run_operator())


if __name__ == "__main__":
    main()
